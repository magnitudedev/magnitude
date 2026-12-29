//! Numerical parity tests for Inkling 2 kernels:
//! - `block_attn_res_mix` (Block Attention Residuals)
//! - `rms_concat` & `message_gate_mix` (Cross-Pass Message Controllers)
//! - `causal_short_conv` (static + per-head dynamic taps, decode/verify/prefill)
//! - `head_l2_clip` (optional scale, L2 clip, and global `tau` log-scaling)
//! - `attention_rel_bias` (in-kernel relative-position bias, static & dynamic
//!   per-token sinks, output gate, decode/verify/prefill + KV cache append)
//! - SITU softcapped activation in `dense_expand` (`activation = 3`)

mod common;
mod declared;
mod versions_common;

use magnitude_kernels::{
    attention_decode, attention_rel_bias, block_attn_res_mix, block_attn_res_mix_norm,
    causal_short_conv, dense_expand, head_l2_clip, inkling_head_prep, message_gate_mix,
    message_gate_mix_norm, project_rows, project_segments, rms_concat, rms_concat_project,
    rnn_markov_gate, situ_limit_word, vision_norm,
};
use seismic::{BackendName, Charges, Device, Element, NativeSpecialization, Tensor};
use versions_common::{slab_arenas, Arena};

fn devices() -> Vec<Device> {
    use BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = Charges::tally(device);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_host(&charges, Element::f32(), shape, &bytes).unwrap()
}

fn i32_tensor(device: &Device, shape: &[u64], values: &[i32]) -> Tensor {
    let charges = Charges::tally(device);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_host(&charges, Element::i32(), shape, &bytes).unwrap()
}

fn read_f32(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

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

fn call_checking_cuda_shared_bytes(
    device: &Device,
    label: &str,
    expected_shared_bytes: u64,
    f: impl FnOnce() -> Tensor,
) -> Tensor {
    let trace = (device.backend() == BackendName::Cuda)
        .then(|| device.trace_submissions(seismic::TraceDetail::Launches).unwrap());
    let out = f();
    if let Some(trace) = trace {
        let subs = trace.collect().unwrap();
        let mut checked = 0usize;
        for sub in &subs {
            for l in &sub.launches {
                if let Some(geom) = &l.geometry {
                    checked += 1;
                    assert_eq!(
                        geom.shared_bytes, expected_shared_bytes,
                        "{label}: expected CUDA shared_bytes={expected_shared_bytes}, got {}",
                        geom.shared_bytes
                    );
                }
            }
        }
        assert!(checked > 0, "{label}: expected at least one CUDA launch with geometry");
    }
    out
}

#[test]
fn block_attn_res_mix_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &block_attn_res_mix::native_entry(),
            &NativeSpecialization::new(),
        )
        .unwrap();
        for &(s, m, h, q, norm_v) in &[
            (5usize, 1usize, 128usize, 1usize, 1i32),
            (4, 3, 256, 3, 1),
            (3, 2, 128, 2, 0),
            // Wave 9A: 1-CTA-per-row shared-Q + SMEM 1-pass / 2-pass fallback coverage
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
                        let sq: f64 = sources[base..base + h].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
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
            let out = kernel
                .call(&charges, block_attn_res_mix::Args {
                    sources: &src_t,
                    queries: &q_t,
                    epsilon: eps,
                    scale,
                    normalize_values: norm_v,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("block_attn_res_mix({:?}, S={s}, M={m}, H={h}, Q={q}, norm_v={norm_v})", device.backend()),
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
        let concat_k = declared::prepared(
            &device,
            &rms_concat::native_entry_with(rms_concat::Elements { A: Element::f32() }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let mix_k = declared::prepared(
            &device,
            &message_gate_mix::native_entry_with(message_gate_mix::Elements {
                A: Element::f32(),
                W: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let mix_fused_bf16 = declared::prepared(
            &device,
            &message_gate_mix::native_entry_with(message_gate_mix::Elements {
                A: Element::bf16(),
                W: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let mix_fused_mixed = declared::prepared(
            &device,
            &message_gate_mix::native_entry_with(message_gate_mix::Elements {
                A: Element::bf16(),
                W: Element::f16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        let (m, h) = (3usize, 128usize);
        let eps = 1e-6f32;
        let dest = pattern(m * h, 21, 3.0);
        let msg = pattern(m * h, 23, 2.5);
        let gain = pattern(m * h, 29, 1.5);
        let forget = pattern(m * h, 31, 1.5);

        let mut exp_concat = vec![0.0f32; m * 2 * h];
        let mut exp_mix = vec![0.0f32; m * h];
        for row in 0..m {
            let sq_a: f64 = dest[row * h..(row + 1) * h].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let sq_b: f64 = msg[row * h..(row + 1) * h].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv_a = 1.0 / (sq_a / h as f64 + f64::from(eps)).sqrt();
            let inv_b = 1.0 / (sq_b / h as f64 + f64::from(eps)).sqrt();
            for i in 0..h {
                exp_concat[row * 2 * h + i] = (f64::from(dest[row * h + i]) * inv_a) as f32;
                exp_concat[row * 2 * h + h + i] = (f64::from(msg[row * h + i]) * inv_b) as f32;
                let tf = f64::from(forget[row * h + i]).tanh();
                let tg = f64::from(gain[row * h + i]).tanh();
                exp_mix[row * h + i] =
                    ((1.0 - tf) * f64::from(dest[row * h + i]) + tg * f64::from(msg[row * h + i])) as f32;
            }
        }

        let dest_t = f32_tensor(&device, &[m as u64, h as u64], &dest);
        let msg_t = f32_tensor(&device, &[m as u64, h as u64], &msg);
        let gain_t = f32_tensor(&device, &[m as u64, h as u64], &gain);
        let forget_t = f32_tensor(&device, &[m as u64, h as u64], &forget);

        let dest_3d = f32_tensor(&device, &[1, m as u64, h as u64], &dest);
        let msg_3d = f32_tensor(&device, &[1, m as u64, h as u64], &msg);
        let cat_out = concat_k
            .call(&charges, rms_concat::Args { a: &dest_3d, b: &msg_3d, epsilon: eps })
            .unwrap()
            .value;
        assert_close("rms_concat(Q=1)", &read_f32(&cat_out), &exp_concat, 1e-5, 1e-5);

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
                    let sq_a: f64 = a3[off_a..off_a + h3].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let sq_b: f64 = b3[off_b..off_b + h3].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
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
            let cat3_out = concat_k
                .call(&charges, rms_concat::Args { a: &a3_t, b: &b3_t, epsilon: eps })
                .unwrap()
                .value;
            assert_close(&format!("rms_concat(QA={qa},Q=3,M=8)"), &read_f32(&cat3_out), &exp_cat3, 1e-5, 1e-5);
        }

        let empty_low_f32 = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
        let empty_w_f32 = Tensor::from_host(&charges, Element::f32(), &[0, 0], &[]).unwrap();
        let mix_out = mix_k
            .call(&charges, message_gate_mix::Args {
                dest: &dest_t,
                msg: &msg_t,
                gain: &gain_t,
                forget: &forget_t,
                low: &empty_low_f32,
                w_gain: &empty_w_f32,
                w_forget: &empty_w_f32,
            })
            .unwrap()
            .value;
        assert_close("message_gate_mix", &read_f32(&mix_out), &exp_mix, 1e-5, 1e-5);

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
                    exp_fused[row * fh + i] =
                        ((1.0 - tf) * f64::from(f_dest[row * fh + i]) + tg * f64::from(f_msg[row * fh + i])) as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let expected_shared = if fk % 16 == 0 { 49152 } else { 0 };
            let label = format!("message_gate_mix_fused({:?}, M={fm}, H={fh}, K={fk})", device.backend());
            let out_fused = call_checking_cuda_shared_bytes(&device, &label, expected_shared, || {
                mix_fused_bf16
                    .call(&charges, message_gate_mix::Args {
                        dest: &f_dest_t,
                        msg: &f_msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &f_low_t,
                        w_gain: &f_wg_t,
                        w_forget: &f_wf_t,
                    })
                    .unwrap()
                    .value
            });
            assert_close(
                &label,
                &read_f32(&out_fused),
                &exp_fused,
                2e-2,
                2e-2,
            );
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
                        + gv.tanh() * f64::from(f_msg[row * fh + i])) as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let f_low_t = f32_tensor(&device, &[fm as u64, fk as u64], &f_low);
            let f_wg_t = f32_tensor(&device, &[fh as u64, fk as u64], &f_wg);
            let f_wf_t = f32_tensor(&device, &[fh as u64, fk as u64], &f_wf);
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let label = format!("message_gate_mix_fused_f32({:?}, M={fm}, H={fh}, K={fk})", device.backend());
            let out_f32 = call_checking_cuda_shared_bytes(&device, &label, 0, || {
                mix_k
                    .call(&charges, message_gate_mix::Args {
                        dest: &f_dest_t,
                        msg: &f_msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &f_low_t,
                        w_gain: &f_wg_t,
                        w_forget: &f_wf_t,
                    })
                    .unwrap()
                    .value
            });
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
                        + gv.tanh() * f64::from(w_msg[row * wh + i])) as f32;
                }
            }
            let w_dest_t = f32_tensor(&device, &[wm as u64, wh as u64], &w_dest);
            let w_msg_t = f32_tensor(&device, &[wm as u64, wh as u64], &w_msg);
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[wm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[wm as u64, 0], &[]).unwrap();
            let label = format!("message_gate_mix_fused_wide_k(M={wm}, H={wh}, K={wk})");
            let out_wide = call_checking_cuda_shared_bytes(&device, &label, 49152, || {
                mix_fused_bf16
                    .call(&charges, message_gate_mix::Args {
                        dest: &w_dest_t,
                        msg: &w_msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &w_low_t,
                        w_gain: &w_wg_t,
                        w_forget: &w_wf_t,
                    })
                    .unwrap()
                    .value
            });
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
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let tf = (-1.0f64).tanh();
            let tg = 1.0f64.tanh();
            let exp_mixed: Vec<f32> = m_dest
                .iter()
                .zip(m_msg.iter())
                .map(|(&d, &m)| ((1.0 - tf) * f64::from(d) + tg * f64::from(m)) as f32)
                .collect();
            let label = format!("message_gate_mix_mixed_range({:?})", device.backend());
            let out_mixed = call_checking_cuda_shared_bytes(&device, &label, 0, || {
                mix_fused_mixed
                    .call(&charges, message_gate_mix::Args {
                        dest: &m_dest_t,
                        msg: &m_msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &m_low_t,
                        w_gain: &m_wg_t,
                        w_forget: &m_wf_t,
                    })
                    .unwrap()
                    .value
            });
            assert_close(
                &label,
                &read_f32(&out_mixed),
                &exp_mixed,
                1e-5,
                1e-5,
            );
        }

        // Same-type F16 fused MMA path (`A = F16, W = F16`) at ragged M=17, H=130, K=128.
        {
            let mix_fused_f16 = declared::prepared(
                &device,
                &message_gate_mix::native_entry_with(message_gate_mix::Elements {
                    A: Element::f16(),
                    W: Element::f16(),
                }),
                &NativeSpecialization::new(),
            )
            .unwrap();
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
                    exp_f16[row * fh + i] =
                        ((1.0 - tf) * f64::from(f_dest[row * fh + i]) + tg * f64::from(f_msg[row * fh + i])) as f32;
                }
            }
            let f_dest_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_dest);
            let f_msg_t = f32_tensor(&device, &[fm as u64, fh as u64], &f_msg);
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[fm as u64, 0], &[]).unwrap();
            let out_f16 = mix_fused_f16
                .call(&charges, message_gate_mix::Args {
                    dest: &f_dest_t,
                    msg: &f_msg_t,
                    gain: &empty_g,
                    forget: &empty_f,
                    low: &f_low_t,
                    w_gain: &f_wg_t,
                    w_forget: &f_wf_t,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("message_gate_mix_fused_f16({:?}, M={fm}, H={fh}, K={fk})", device.backend()),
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
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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

            let segments = vec![0i32, m as i32, m as i32, m as i32];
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
                            dyn_sum = dyn_taps[(row * hd + head) * c + (c - 1 - tap)].mul_add(val, dyn_sum);
                        }
                    }
                    exp_out[row * ch + channel] = (input[row * ch + channel] + static_sum + dyn_sum) * residual_scale;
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
            let dyn_t = f32_tensor(&device, &[m as u64, hd as u64, c as u64], &dyn_taps);
            let seg_t = i32_tensor(&device, &[2, 2], &segments);
            let stop_t = i32_tensor(&device, &[1], &stop);
            let pb_t = i32_tensor(&device, &[1], &previous_bank);
            let pt_t = i32_tensor(&device, &[1], &previous_tape);
            let fb_t = i32_tensor(&device, &[1], &following_bank);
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

            kernel
                .call(&charges, causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: &dyn_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &fb_t,
                    window: &mut win_slab,
                    output: &mut out,
                    residual_scale,
                    slab_banks: slab_banks as u32,
                    accumulate: 0,
                })
                .unwrap();

            assert_close(
                &format!("causal_short_conv({:?}, M={m}, HD={hd})", device.backend()),
                &read_f32(&out),
                &exp_out,
                1e-5,
                1e-5,
            );
            let got_win = read_f32(&win_slab);
            assert_close(
                &format!("causal_short_conv_win({:?}, M={m}, HD={hd})", device.backend()),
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
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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

            let segments = vec![0i32, active_rows as i32, active_rows as i32, active_rows as i32];
            let stop = vec![active_rows as i32];
            let previous_bank = vec![1i32];
            let previous_tape = vec![0i32];
            let following_bank = vec![2i32];

            let in_t = f32_tensor(&device, &[m as u64, ch as u64], &input);
            let conv_t = f32_tensor(&device, &[ch as u64, c as u64], &conv);
            let dyn_t = f32_tensor(&device, &[m as u64, hd as u64, c as u64], &dyn_taps);
            let seg_t = i32_tensor(&device, &[2, 2], &segments);
            let stop_t = i32_tensor(&device, &[1], &stop);
            let pb_t = i32_tensor(&device, &[1], &previous_bank);
            let pt_t = i32_tensor(&device, &[1], &previous_tape);
            let fb_t = i32_tensor(&device, &[1], &following_bank);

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

            kernel
                .call(&charges, causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: &dyn_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &fb_t,
                    window: &mut win_base,
                    output: &mut base_out,
                    residual_scale,
                    slab_banks: slab_banks as u32,
                    accumulate: 0,
                })
                .unwrap();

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

            kernel
                .call(&charges, causal_short_conv::Args {
                    input: &in_t,
                    convolution: &conv_t,
                    dynamic_taps: &dyn_t,
                    segments: &seg_t,
                    stop: &stop_t,
                    previous_bank: &pb_t,
                    previous_tape: &pt_t,
                    following_bank: &fb_t,
                    window: &mut win_fused,
                    output: &mut fused_out,
                    residual_scale,
                    slab_banks: slab_banks as u32,
                    accumulate: 1,
                })
                .unwrap();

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
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: Element::bf16(),
                Y: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        let (m, ch, banks, t, slab_banks) = (14usize, 13usize, 6usize, 2usize, 2u64);
        let segments = vec![2i32, 6, 8, 11, 11, 11];
        let stop = vec![4i32, 3];
        let previous_bank = vec![1i32, 2];
        let previous_tape = vec![0i32, 0];
        let following_bank = vec![3i32, 4];

        for &(c, accumulate) in &[(4usize, 0i32), (4usize, 1i32), (3usize, 0i32), (3usize, 1i32)] {
            let win_rows = c - 1 + t;
            let input: Vec<f32> = pattern(m * ch, 83, 1.5).into_iter().map(bf16_round).collect();
            let conv = pattern(ch * c, 89, 0.5);
            let dyn_taps = Vec::<f32>::new();
            let mut window = vec![0.0f32; banks * win_rows * ch];
            let hist1 = pattern((c - 1) * ch, 97, 1.0);
            let hist2 = pattern((c - 1) * ch, 101, 1.0);
            window[win_rows * ch..win_rows * ch + (c - 1) * ch].copy_from_slice(&hist1);
            window[2 * win_rows * ch..2 * win_rows * ch + (c - 1) * ch].copy_from_slice(&hist2);

            let out_init: Vec<f32> = pattern((m + 1) * ch, 107, 1.25).into_iter().map(bf16_round).collect();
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
            let dyn_t = f32_tensor(&device, &[m as u64, 0, c as u64], &dyn_taps);
            let seg_t = i32_tensor(&device, &[3, 2], &segments);
            let stop_t = i32_tensor(&device, &[2], &stop);
            let pb_t = i32_tensor(&device, &[2], &previous_bank);
            let pt_t = i32_tensor(&device, &[2], &previous_tape);
            let fb_t = i32_tensor(&device, &[2], &following_bank);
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

            kernel
                .call(
                    &charges,
                    causal_short_conv::Args {
                        input: &in_t,
                        convolution: &conv_t,
                        dynamic_taps: &dyn_t,
                        segments: &seg_t,
                        stop: &stop_t,
                        previous_bank: &pb_t,
                        previous_tape: &pt_t,
                        following_bank: &fb_t,
                        window: &mut win_slab,
                        output: &mut out,
                        residual_scale: 0.5f32,
                        slab_banks: slab_banks as u32,
                        accumulate,
                    },
                )
                .unwrap();

            let got_backing = read_bf16(&out_backing);
            assert_close(
                &format!("causal_short_conv_offset_bf16_sentinel({:?}, C={c}, acc={accumulate})", device.backend()),
                &got_backing[..ch],
                &out_init[..ch],
                0.0,
                0.0,
            );
            assert_close(
                &format!("causal_short_conv_offset_bf16_gap({:?}, C={c}, acc={accumulate})", device.backend()),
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
        let kernel = declared::prepared(
            &device,
            &head_l2_clip::native_entry_with(head_l2_clip::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        for &(m, h, w, sc, threshold, log_floor, log_alpha) in &[
            (2usize, 6usize, 128usize, 1usize, 22.627417f32, 8192.0f32, 0.1f32),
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
            let s_t = f32_tensor(&device, &[sc as u64, w as u64], &scale);
            let c_t = i32_tensor(&device, &[m as u64, 4], &coords);
            let out = kernel
                .call(&charges, head_l2_clip::Args {
                    x: &x_t,
                    scale: &s_t,
                    coordinates: &c_t,
                    threshold,
                    epsilon: eps,
                    log_floor,
                    log_alpha,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("head_l2_clip({:?}, W={w}, SC={sc}, alpha={log_alpha})", device.backend()),
                &read_f32(&out),
                &expected,
                1e-5,
                1e-5,
            );
        }
    }
}

#[test]
fn attention_rel_bias_and_dynamic_sink_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
                            let dot: f64 = query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w]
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

            let q_t = f32_tensor(&device, &[m as u64, q_heads as u64, w as u64], &query);
            let g_t = f32_tensor(&device, &[m as u64, q_heads as u64, u as u64], &gate);
            let k_t = f32_tensor(&device, &[m as u64, kv as u64, w as u64], &key);
            let v_t = f32_tensor(&device, &[m as u64, kv as u64, w as u64], &value);
            let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, ext as u64], &rel_bias);
            let rq_t = f32_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
            let rp_t = f32_tensor(&device, &[0, 0], &[]);
            let sk_t = f32_tensor(&device, &[sk as u64, q_heads as u64], &sinks);
            let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
            let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
            let dst_t = i32_tensor(&device, &[m as u64], &destinations);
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

            let trace = if m > 16 && device.backend() == BackendName::Cuda {
                Some(device.trace_submissions(seismic::TraceDetail::Launches).unwrap())
            } else {
                None
            };
            let out = kernel
                .call(&charges, attention_rel_bias::Args {
                    query: &q_t,
                    gate: &g_t,
                    key: &k_t,
                    value: &v_t,
                    rel_bias: &rb_t,
                    rel_query: &rq_t,
                    rel_proj: &rp_t,
                    sinks: &sk_t,
                    visible: &vis_t,
                    fresh: &fr_t,
                    destinations: &dst_t,
                    history_key: &mut hk_slab,
                    history_value: &mut hv_slab,
                    scale,
                    gate_function: 0,
                    slab_rows: slab_rows as u32,
                })
                .unwrap()
                .value;
            if let Some(trace) = trace {
                let subs = trace.collect().unwrap();
                let mut checked = 0usize;
                for sub in &subs {
                    for l in &sub.launches {
                        if let Some(geom) = &l.geometry {
                            checked += 1;
                            assert_eq!(
                                geom.shared_bytes, 0,
                                "CUDA F32 attention_rel_bias prefill should reserve 0 B shared_bytes, got {}",
                                geom.shared_bytes
                            );
                        }
                    }
                }
                assert!(checked > 0, "expected at least one CUDA attention_rel_bias prefill launch with geometry");
            }

            assert_close(
                &format!("attention_rel_bias({:?}, M={m}, SK={sk}, U={u})", device.backend()),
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
        let charges = Charges::tally(&device);
        let kernel_f32 = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let kernel_bf16 = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
            let query: Vec<f32> = pattern(m * q_heads * w, 131, 0.7).into_iter().map(round).collect();
            let gate: Vec<f32> = pattern(m * q_heads * u, 137, 1.1).into_iter().map(round).collect();
            let key: Vec<f32> = pattern(m * kv * w, 139, 0.7).into_iter().map(round).collect();
            let value: Vec<f32> = pattern(m * kv * w, 149, 0.7).into_iter().map(round).collect();
            let rel_query: Vec<f32> = pattern(m * q_heads * dr, 151, 0.5).into_iter().map(round).collect();
            let rel_proj: Vec<f32> = pattern(re * dr, 157, 0.4).into_iter().map(round).collect();
            let sinks = pattern(sk * q_heads, 163, 1.0);
            let mut h_key = vec![0.0f32; t_cap * kv * w];
            let mut h_val = vec![0.0f32; t_cap * kv * w];
            let hk_init: Vec<f32> = pattern(hist_len * kv * w, 167, 0.7).into_iter().map(round).collect();
            let hv_init: Vec<f32> = pattern(hist_len * kv * w, 173, 0.7).into_iter().map(round).collect();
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
                            let dot: f64 = query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w]
                                .iter()
                                .zip(k_slice)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let d = (total_keys - 1) - o;
                            let mut s = dot * f64::from(scale);
                            if d < re {
                                let rb: f64 = rel_query[(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr]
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

            let elem = if use_bf16 { Element::bf16() } else { Element::f32() };
            let make_act = |shape: &[u64], vals: &[f32]| -> Tensor {
                if use_bf16 {
                    bf16_tensor(&device, shape, vals)
                } else {
                    f32_tensor(&device, shape, vals)
                }
            };
            let q_t = make_act(&[m as u64, q_heads as u64, w as u64], &query);
            let g_t = make_act(&[m as u64, q_heads as u64, u as u64], &gate);
            let k_t = make_act(&[m as u64, kv as u64, w as u64], &key);
            let v_t = make_act(&[m as u64, kv as u64, w as u64], &value);
            let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
            let rq_t = make_act(&[m as u64, q_heads as u64, dr as u64], &rel_query);
            let rp_t = make_act(&[re as u64, dr as u64], &rel_proj);
            let sk_t = f32_tensor(&device, &[sk as u64, q_heads as u64], &sinks);
            let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
            let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
            let dst_t = i32_tensor(&device, &[m as u64], &destinations);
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

            let kernel = if use_bf16 { &kernel_bf16 } else { &kernel_f32 };
            let out = kernel
                .call(&charges, attention_rel_bias::Args {
                    query: &q_t,
                    gate: &g_t,
                    key: &k_t,
                    value: &v_t,
                    rel_bias: &rb_t,
                    rel_query: &rq_t,
                    rel_proj: &rp_t,
                    sinks: &sk_t,
                    visible: &vis_t,
                    fresh: &fr_t,
                    destinations: &dst_t,
                    history_key: &mut hk_slab,
                    history_value: &mut hv_slab,
                    scale,
                    gate_function: gate_fn,
                    slab_rows: slab_rows as u32,
                })
                .unwrap()
                .value;

            let got = if use_bf16 { read_bf16(&out) } else { read_f32(&out) };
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
            let got_hk = if use_bf16 { read_bf16(&hk_slab) } else { read_f32(&hk_slab) };
            assert_close(
                &format!("attention_rel_bias_otf_append_k({:?}, M={m}, bf16={use_bf16})", device.backend()),
                &got_hk[hist_len * kv * w..(hist_len + m) * kv * w],
                &key,
                1e-5,
                1e-5,
            );
        }
    }
}

fn bf16_round(v: f32) -> f32 {
    seismic_lang::registry::bf16_round(v)
}

fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = Charges::tally(device);
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| ((bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    Tensor::from_host(&charges, Element::bf16(), shape, &bytes).unwrap()
}

fn f16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    let charges = Charges::tally(device);
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| seismic_lang::registry::f16_bits(*v).to_le_bytes())
        .collect();
    Tensor::from_host(&charges, Element::f16(), shape, &bytes).unwrap()
}

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect()
}

fn read_f16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|b| seismic_lang::registry::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

#[test]
fn situ_activation_in_dense_expand_parity() {
    let gate_cap = 4.0f32;
    let up_cap = 25.0f32;
    let lb = situ_limit_word(gate_cap, up_cap);
    let (m, h, f) = (2usize, 256usize, 256usize);
    let eps = 1e-6f32;

    let residual = pattern(m * h, 107, 4.0);
    let norm = vec![1.0f32; h];
    let gate_w: Vec<f32> = pattern(f * h, 109, 1.5).into_iter().map(bf16_round).collect();
    let up_w: Vec<f32> = pattern(f * h, 113, 2.5).into_iter().map(bf16_round).collect();
    let out_rows: Vec<i32> = (0..m as i32).collect();

    // Reference in F64: SITU(g, u) = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
    let mut expected = vec![0.0f32; m * f];
    for row in 0..m {
        let sq: f64 = residual[row * h..(row + 1) * h].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (sq / h as f64 + f64::from(eps)).sqrt();
        let normed: Vec<f64> = residual[row * h..(row + 1) * h]
            .iter()
            .map(|&v| f64::from(bf16_round((f64::from(v) * inv) as f32)))
            .collect();
        for col in 0..f {
            let g_sum: f64 = normed.iter().zip(&gate_w[col * h..(col + 1) * h]).map(|(&x, &w)| x * f64::from(w)).sum();
            let u_sum: f64 = normed.iter().zip(&up_w[col * h..(col + 1) * h]).map(|(&x, &w)| x * f64::from(w)).sum();
            let g = f64::from(bf16_round(g_sum as f32));
            let u = f64::from(bf16_round(u_sum as f32));
            let gc = f64::from(gate_cap);
            let uc = f64::from(up_cap);
            let sig = 1.0 / (1.0 + (-g).exp());
            expected[row * f + col] = bf16_round(((gc * (g / gc).tanh()) * sig * (uc * (u / uc).tanh())) as f32);
        }
    }

    for device in devices() {
        let charges = Charges::tally(&device);
        let mut spec = NativeSpecialization::new();
        if device.backend() != BackendName::Cpu {
            for (name, val) in [
                ("H", h as u64),
                ("PT", 1),
                ("NM", h as u64),
                ("F", f as u64),
                ("GS", 0),
                ("US", 0),
                ("LB", lb),
                ("RHT", 0),
            ] {
                spec = spec.with_static(name, val);
            }
            if device.backend() == BackendName::Metal {
                spec = spec.with_static("GB", 0).with_static("UB", 0);
            }
        } else {
            spec = spec.with_static("GS", 0).with_static("US", 0).with_static("RHT", 0);
        }
        let kernel = declared::prepared(
            &device,
            &dense_expand::native_entry_with(dense_expand::Elements {
                A: Element::bf16(),
                NW: Element::f32(),
                GW: Element::bf16(),
                UW: Element::bf16(),
            }),
            &spec,
        )
        .unwrap();

        let res_t = f32_tensor(&device, &[m as u64, h as u64], &residual);
        let norm_t = f32_tensor(&device, &[h as u64], &norm);
        let gw_t = bf16_tensor(&device, &[f as u64, h as u64], &gate_w);
        let uw_t = bf16_tensor(&device, &[f as u64, h as u64], &up_w);
        let or_t = i32_tensor(&device, &[m as u64], &out_rows);
        let empty_f32 = f32_tensor(&device, &[0], &[]);
        let glu_limit = i32_tensor(&device, &[0, lb], &[]);

        let out = kernel
            .call(&charges, dense_expand::Args {
                residual: &res_t,
                norm: &norm_t,
                gate_weight: &gw_t,
                up_weight: &uw_t,
                out_rows: &or_t,
                eps,
                activation: 3,
                gate_scale: &empty_f32,
                up_scale: &empty_f32,
                gate_bound: &empty_f32,
                up_bound: &empty_f32,
                glu_limit: &glu_limit,
                rht: &i32_tensor(&device, &[0, 0], &[]),
            })
            .unwrap()
            .value;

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
        let kernel_bf16 = declared::prepared(
            &device,
            &rnn_markov_gate::native_entry_with(rnn_markov_gate::Elements { A: Element::bf16() }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let kernel_f32 = declared::prepared(
            &device,
            &rnn_markov_gate::native_entry_with(rnn_markov_gate::Elements { A: Element::f32() }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
            let bf_t = f32_tensor(&device, &[s as u64, (3 * r) as u64], &base_frnn);
            let bx_t = f32_tensor(&device, &[s as u64, (3 * r) as u64], &base_x);
            let hh_t = f32_tensor(&device, &[s as u64, (3 * r) as u64], &he_h);
            let he_t = f32_tensor(&device, &[s as u64, (3 * r) as u64], &he_e);

            let out_bf16 = kernel_bf16
                .call(
                    &charges,
                    rnn_markov_gate::Args {
                        h_prev: &hp_t,
                        base_frnn: &bf_t,
                        base_x: &bx_t,
                        he_h: &hh_t,
                        he_e: &he_t,
                    },
                )
                .unwrap();
            assert_close(
                &format!("rnn_markov_gate.h_next({:?}, S={s}, R={r})", device.backend()),
                &read_f32(&out_bf16.r0),
                &exp_h_next,
                1e-5,
                1e-5,
            );
            assert_close(
                &format!("rnn_markov_gate.h_next_bf16({:?}, S={s}, R={r})", device.backend()),
                &read_bf16(&out_bf16.r1),
                &exp_h_next,
                1e-2,
                1e-2,
            );
            assert_close(
                &format!("rnn_markov_gate.latent_bf16({:?}, S={s}, R={r})", device.backend()),
                &read_bf16(&out_bf16.r2),
                &exp_latent,
                1e-2,
                1e-2,
            );

            let out_f32 = kernel_f32
                .call(
                    &charges,
                    rnn_markov_gate::Args {
                        h_prev: &hp_t,
                        base_frnn: &bf_t,
                        base_x: &bx_t,
                        he_h: &hh_t,
                        he_e: &he_t,
                    },
                )
                .unwrap();
            assert_close(
                &format!("rnn_markov_gate.h_next_f32({:?}, S={s}, R={r})", device.backend()),
                &read_f32(&out_f32.r1),
                &exp_h_next,
                1e-5,
                1e-5,
            );
            assert_close(
                &format!("rnn_markov_gate.latent_f32({:?}, S={s}, R={r})", device.backend()),
                &read_f32(&out_f32.r2),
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
        let fused_k = declared::prepared(
            &device,
            &inkling_head_prep::native_entry_with(inkling_head_prep::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let clip_k = declared::prepared(
            &device,
            &head_l2_clip::native_entry_with(head_l2_clip::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        let (hq, hk, w) = (6usize, 2usize, 128usize);
        let vn_k = declared::prepared(
            &device,
            &vision_norm::native_entry_with(vision_norm::Elements {
                NWE: Element::f32(),
                NBE: Element::f32(),
                Y: Element::f32(),
            }),
            &NativeSpecialization::new()
                .with_static("G", hk as u64)
                .with_static("H", w as u64)
                .with_static("NW", 0)
                .with_static("NB", 0)
                .with_static("NO", 0),
        )
        .unwrap();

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
                coords[row * 4] = if row % 2 == 0 { 100 + row as i32 } else { 32767 + row as i32 * 500 };
            }

            let q_t = f32_tensor(&device, &[m as u64, hq as u64, w as u64], &q);
            let qs_t = f32_tensor(&device, &[sq as u64, w as u64], &q_scale);
            let k_t = f32_tensor(&device, &[m as u64, hk as u64, w as u64], &k);
            let ks_t = f32_tensor(&device, &[sk as u64, w as u64], &k_scale);
            let v_t = f32_tensor(&device, &[m as u64, hv as u64, w as u64], &v);
            let r_t = f32_tensor(&device, &[m as u64, hr as u64, dr as u64], &r);
            let rs_t = f32_tensor(&device, &[sr as u64, dr as u64], &r_scale);
            let c_t = i32_tensor(&device, &[m as u64, 4], &coords);

            let fused = fused_k
                .call(
                    &charges,
                    inkling_head_prep::Args {
                        q: &q_t,
                        q_scale: &qs_t,
                        k: &k_t,
                        k_scale: &ks_t,
                        v: &v_t,
                        r: &r_t,
                        r_scale: &rs_t,
                        coordinates: &c_t,
                        q_threshold,
                        q_epsilon: q_eps,
                        k_threshold,
                        k_epsilon: k_eps,
                        v_epsilon: v_eps,
                        r_threshold,
                        r_epsilon: r_eps,
                        log_floor,
                        log_alpha,
                    },
                )
                .unwrap();

            // Reference: separate head_l2_clip (Q, K, R) + vision_norm (V)
            let ref_q = clip_k
                .call(
                    &charges,
                    head_l2_clip::Args {
                        x: &q_t,
                        scale: &qs_t,
                        coordinates: &c_t,
                        threshold: q_threshold,
                        epsilon: q_eps,
                        log_floor,
                        log_alpha,
                    },
                )
                .unwrap()
                .value;
            let ref_k = clip_k
                .call(
                    &charges,
                    head_l2_clip::Args {
                        x: &k_t,
                        scale: &ks_t,
                        coordinates: &c_t,
                        threshold: k_threshold,
                        epsilon: k_eps,
                        log_floor: 1.0,
                        log_alpha: 0.0,
                    },
                )
                .unwrap()
                .value;
            let ew = f32_tensor(&device, &[0, w as u64], &[]);
            let eb = f32_tensor(&device, &[0, w as u64], &[]);
            let eo = i32_tensor(&device, &[0, (m * hv) as u64], &[]);
            let ref_v = vn_k
                .call(
                    &charges,
                    vision_norm::Args {
                        source: &v_t,
                        weight: &ew,
                        bias: &eb,
                        order: &eo,
                        epsilon: v_eps,
                        centered: 0,
                        interleave: 0,
                        activation: 0,
                    },
                )
                .unwrap()
                .value;

            let tag = format!(
                "inkling_head_prep({:?}, M={m}, HR={hr}, SQ={sq}, SK={sk}, SR={sr}, alpha={log_alpha})",
                device.backend()
            );
            assert_close(&format!("{tag}.q"), &read_f32(&fused.r0), &read_f32(&ref_q), 1e-5, 1e-5);
            assert_close(&format!("{tag}.k"), &read_f32(&fused.r1), &read_f32(&ref_k), 1e-5, 1e-5);
            assert_close(&format!("{tag}.v"), &read_f32(&fused.r2), &read_f32(&ref_v), 1e-5, 1e-5);
            if hr > 0 {
                let ref_r = clip_k
                    .call(
                        &charges,
                        head_l2_clip::Args {
                            x: &r_t,
                            scale: &rs_t,
                            coordinates: &c_t,
                            threshold: r_threshold,
                            epsilon: r_eps,
                            log_floor,
                            log_alpha,
                        },
                    )
                    .unwrap()
                    .value;
                assert_close(&format!("{tag}.r"), &read_f32(&fused.r3), &read_f32(&ref_r), 1e-5, 1e-5);
            }
        }
    }
}

fn read_bf16_or_f32(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::f32() {
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    } else if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect()
    } else {
        panic!("unexpected element {:?}", tensor.element());
    }
}

#[test]
fn project_segments_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        for &(m, k, n0, n1, n2, n3, y_elem, use_scales) in &[
            (1usize, 128usize, 64usize, 64usize, 0usize, 0usize, Element::f32(), false),
            (8, 128, 64, 64, 0, 0, Element::f32(), true),
            (1, 128, 128, 64, 32, 0, Element::bf16(), false),
            (8, 128, 128, 64, 32, 0, Element::bf16(), true),
        ] {
            let ws0 = u64::from(use_scales);
            let ws1 = u64::from(use_scales);
            let ws2 = u64::from(use_scales && n2 > 0);
            let ws3 = u64::from(use_scales && n3 > 0);
            let seg_spec = NativeSpecialization::new()
                .with_static("K", k as u64)
                .with_static("N0", n0 as u64)
                .with_static("N1", n1 as u64)
                .with_static("N2", n2 as u64)
                .with_static("N3", n3 as u64)
                .with_static("WS0", ws0)
                .with_static("WS1", ws1)
                .with_static("WS2", ws2)
                .with_static("WS3", ws3)
                .with_static("WB0", 0)
                .with_static("WB1", 0)
                .with_static("WB2", 0)
                .with_static("WB3", 0);
            let seg_k = declared::prepared(
                &device,
                &project_segments::native_entry_with(project_segments::Elements {
                    A: Element::bf16(),
                    W0: Element::bf16(),
                    W1: Element::bf16(),
                    W2: Element::bf16(),
                    W3: Element::bf16(),
                    Y: y_elem,
                }),
                &seg_spec,
            )
            .unwrap();

            let src_t = bf16_tensor(&device, &[m as u64, k as u64], &pattern(m * k, 101, 1.0));
            let w0_t = bf16_tensor(&device, &[n0 as u64, k as u64], &pattern(n0 * k, 201, 0.5));
            let w1_t = bf16_tensor(&device, &[n1 as u64, k as u64], &pattern(n1 * k, 202, 0.5));
            let w2_t = bf16_tensor(&device, &[n2 as u64, k as u64], &pattern(n2 * k, 203, 0.5));
            let w3_t = bf16_tensor(&device, &[n3 as u64, k as u64], &pattern(n3 * k, 204, 0.5));
            let s0_t = if ws0 != 0 {
                f32_tensor(&device, &[1], &[0.75])
            } else {
                f32_tensor(&device, &[0], &[])
            };
            let s1_t = if ws1 != 0 {
                f32_tensor(&device, &[1], &[1.25])
            } else {
                f32_tensor(&device, &[0], &[])
            };
            let s2_t = if ws2 != 0 {
                f32_tensor(&device, &[1], &[0.5])
            } else {
                f32_tensor(&device, &[0], &[])
            };
            let s3_t = if ws3 != 0 {
                f32_tensor(&device, &[1], &[1.5])
            } else {
                f32_tensor(&device, &[0], &[])
            };
            let empty_b = f32_tensor(&device, &[0], &[]);

            let seg_out = seg_k
                .call(
                    &charges,
                    project_segments::Args {
                        source: &src_t,
                        w0: &w0_t,
                        w1: &w1_t,
                        w2: &w2_t,
                        w3: &w3_t,
                        w0_scale: &s0_t,
                        w1_scale: &s1_t,
                        w2_scale: &s2_t,
                        w3_scale: &s3_t,
                        w0_bound: &empty_b,
                        w1_bound: &empty_b,
                        w2_bound: &empty_b,
                        w3_bound: &empty_b,
                    },
                )
                .unwrap();

            let check_seg = |idx: usize, n: usize, w: &Tensor, s: &Tensor, ws: u64, got: &Tensor| {
                if n == 0 {
                    return;
                }
                let row_spec = NativeSpecialization::new()
                    .with_static("G", 1)
                    .with_static("K", k as u64)
                    .with_static("N", n as u64)
                    .with_static("WS", ws)
                    .with_static("WB", 0)
                    .with_static("RHT", 0);
                let row_k = declared::prepared(
                    &device,
                    &project_rows::native_entry_with(project_rows::Elements {
                        A: Element::bf16(),
                        W: Element::bf16(),
                        Y: y_elem,
                    }),
                    &row_spec,
                )
                .unwrap();
                let ref_out = row_k
                    .call(
                        &charges,
                        project_rows::Args {
                            source: &src_t,
                            weight: w,
                            weight_scale: s,
                            weight_bound: &empty_b,
                            rht: &i32_tensor(&device, &[0, 0], &[]),
                        },
                    )
                    .unwrap()
                    .value;
                let tag = format!(
                    "project_segments({:?}, M={m}, N=[{n0},{n1},{n2},{n3}], Y={y_elem:?}, scaled={use_scales}).seg{idx}",
                    device.backend()
                );
                let tol = if y_elem == Element::bf16() { 1e-2 } else { 1e-4 };
                assert_close(&tag, &read_bf16_or_f32(got), &read_bf16_or_f32(&ref_out), tol, tol);
            };
            check_seg(0, n0, &w0_t, &s0_t, ws0, &seg_out.r0);
            check_seg(1, n1, &w1_t, &s1_t, ws1, &seg_out.r1);
            check_seg(2, n2, &w2_t, &s2_t, ws2, &seg_out.r2);
            check_seg(3, n3, &w3_t, &s3_t, ws3, &seg_out.r3);
        }
    }
}

#[test]
fn attention_rel_bias_verify_shared_kv_parity_and_bench() {
    let (m, k_hist, kv, g, w, dr, re) = (8usize, 4096usize, 8usize, 3usize, 128usize, 16usize, 1024usize);
    let q_heads = kv * g;
    let sk = m;
    let u = w;
    let slab_rows = 256u64;
    let t_cap = (k_hist + m + 16).next_multiple_of(slab_rows as usize);
    let scale = 1.0f32 / (w as f32).sqrt();

    let query: Vec<f32> = pattern(m * q_heads * w, 211, 0.7).into_iter().map(bf16_round).collect();
    let gate: Vec<f32> = pattern(m * q_heads * u, 223, 1.1).into_iter().map(bf16_round).collect();
    let key: Vec<f32> = pattern(m * kv * w, 227, 0.7).into_iter().map(bf16_round).collect();
    let value: Vec<f32> = pattern(m * kv * w, 229, 0.7).into_iter().map(bf16_round).collect();
    let rel_query: Vec<f32> = pattern(m * q_heads * dr, 233, 0.5).into_iter().map(bf16_round).collect();
    let rel_proj: Vec<f32> = pattern(re * dr, 239, 0.4).into_iter().map(bf16_round).collect();
    let sinks = pattern(sk * q_heads, 241, 1.0);
    let mut h_key = vec![0.0f32; t_cap * kv * w];
    let mut h_val = vec![0.0f32; t_cap * kv * w];
    let hk_init: Vec<f32> = pattern(k_hist * kv * w, 251, 0.7).into_iter().map(bf16_round).collect();
    let hv_init: Vec<f32> = pattern(k_hist * kv * w, 257, 0.7).into_iter().map(bf16_round).collect();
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
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        let q_t = bf16_tensor(&device, &[m as u64, q_heads as u64, w as u64], &query);
        let g_t = bf16_tensor(&device, &[m as u64, q_heads as u64, u as u64], &gate);
        let k_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &key);
        let v_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &value);
        let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
        let rq_t = bf16_tensor(&device, &[m as u64, q_heads as u64, dr as u64], &rel_query);
        let rp_t = bf16_tensor(&device, &[re as u64, dr as u64], &rel_proj);
        let sk_t = f32_tensor(&device, &[sk as u64, q_heads as u64], &sinks);
        let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
        let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
        let dst_t = i32_tensor(&device, &[m as u64], &destinations);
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

        let out = kernel
            .call(&charges, attention_rel_bias::Args {
                query: &q_t,
                gate: &g_t,
                key: &k_t,
                value: &v_t,
                rel_bias: &rb_t,
                rel_query: &rq_t,
                rel_proj: &rp_t,
                sinks: &sk_t,
                visible: &vis_t,
                fresh: &fr_t,
                destinations: &dst_t,
                history_key: &mut hk_slab,
                history_value: &mut hv_slab,
                scale,
                gate_function: 0,
                slab_rows: slab_rows as u32,
            })
            .unwrap()
            .value;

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

        // Local Metal timing comparison on full-context M=8 (and M=1 floor) at K_hist=4096, KV=8, G=3, W=128
        if device.backend() == BackendName::Metal {
            let mut bench_shape = |bm: usize, bk: usize, label: &str| {
                let mut b_vis = vec![0i32; bm * 2];
                let mut b_fr = vec![0i32; bm * 2];
                let mut b_dst = vec![0i32; bm];
                for row in 0..bm {
                    b_vis[row * 2] = 0;
                    b_vis[row * 2 + 1] = bk as i32;
                    b_fr[row * 2] = 0;
                    b_fr[row * 2 + 1] = (row + 1) as i32;
                    b_dst[row] = (k_hist + row) as i32;
                }
                let bq = bf16_tensor(&device, &[bm as u64, q_heads as u64, w as u64], &query[..bm * q_heads * w]);
                let bg = bf16_tensor(&device, &[bm as u64, q_heads as u64, u as u64], &gate[..bm * q_heads * u]);
                let bk_t = bf16_tensor(&device, &[bm as u64, kv as u64, w as u64], &key[..bm * kv * w]);
                let bv_t = bf16_tensor(&device, &[bm as u64, kv as u64, w as u64], &value[..bm * kv * w]);
                let brb = f32_tensor(&device, &[bm as u64, q_heads as u64, 0], &[]);
                let brq = bf16_tensor(&device, &[bm as u64, q_heads as u64, dr as u64], &rel_query[..bm * q_heads * dr]);
                let bsk = f32_tensor(&device, &[bm as u64, q_heads as u64], &sinks[..bm * q_heads]);
                let bvis = i32_tensor(&device, &[bm as u64, 1, 2], &b_vis);
                let bfr = i32_tensor(&device, &[bm as u64, 2], &b_fr);
                let bdst = i32_tensor(&device, &[bm as u64], &b_dst);

                // Warmup + sync
                let mut last = None;
                for _ in 0..5 {
                    last = Some(
                        kernel
                            .call(&charges, attention_rel_bias::Args {
                                query: &bq,
                                gate: &bg,
                                key: &bk_t,
                                value: &bv_t,
                                rel_bias: &brb,
                                rel_query: &brq,
                                rel_proj: &rp_t,
                                sinks: &bsk,
                                visible: &bvis,
                                fresh: &bfr,
                                destinations: &bdst,
                                history_key: &mut hk_slab,
                                history_value: &mut hv_slab,
                                scale,
                                gate_function: 0,
                                slab_rows: slab_rows as u32,
                            })
                            .unwrap()
                            .value,
                    );
                }
                let _ = last.unwrap().read_to_host().unwrap();

                // Timed batch (pipelined GPU queue, single sync at end)
                let iters = 40usize;
                let started = std::time::Instant::now();
                let mut last_out = None;
                for _ in 0..iters {
                    last_out = Some(
                        kernel
                            .call(&charges, attention_rel_bias::Args {
                                query: &bq,
                                gate: &bg,
                                key: &bk_t,
                                value: &bv_t,
                                rel_bias: &brb,
                                rel_query: &brq,
                                rel_proj: &rp_t,
                                sinks: &bsk,
                                visible: &bvis,
                                fresh: &bfr,
                                destinations: &bdst,
                                history_key: &mut hk_slab,
                                history_value: &mut hv_slab,
                                scale,
                                gate_function: 0,
                                slab_rows: slab_rows as u32,
                            })
                            .unwrap()
                            .value,
                    );
                }
                let _ = last_out.unwrap().read_to_host().unwrap();
                let us_per_call = started.elapsed().as_secs_f64() * 1e6 / iters as f64;
                println!(
                    "verify_shared_kv_bench(Metal, {label}, M={bm}, K_hist={bk}, KV={kv}, G={g}, W={w}, DR={dr}, RE={re}, {iters} iters): {us_per_call:.1} us/call"
                );
            };
            bench_shape(1, k_hist, "M=1 floor");
            bench_shape(8, 64, "M=8 K=64 overhead");
            bench_shape(8, k_hist, "M=8 K=4096");
        }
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

    let query: Vec<f32> = pattern(m * q_heads * w, 307, 0.7).into_iter().map(bf16_round).collect();
    let gate: Vec<f32> = pattern(m * q_heads * u, 311, 1.1).into_iter().map(bf16_round).collect();
    let key: Vec<f32> = pattern(m * kv * w, 313, 0.7).into_iter().map(bf16_round).collect();
    let value: Vec<f32> = pattern(m * kv * w, 317, 0.7).into_iter().map(bf16_round).collect();
    let rel_query: Vec<f32> = pattern(m * q_heads * dr, 331, 0.5).into_iter().map(bf16_round).collect();
    let rel_proj: Vec<f32> = pattern(re * dr, 337, 0.4).into_iter().map(bf16_round).collect();
    let sinks = pattern(sk * q_heads, 347, 1.0);

    // Populate [0..64) and [128..192) with finite values and poison [64..128) with NaN.
    let mut h_key = vec![f32::NAN; t_cap * kv * w];
    let mut h_val = vec![f32::NAN; t_cap * kv * w];
    let seg0_k: Vec<f32> = pattern(64 * kv * w, 349, 0.7).into_iter().map(bf16_round).collect();
    let seg0_v: Vec<f32> = pattern(64 * kv * w, 353, 0.7).into_iter().map(bf16_round).collect();
    let seg1_k: Vec<f32> = pattern(64 * kv * w, 359, 0.7).into_iter().map(bf16_round).collect();
    let seg1_v: Vec<f32> = pattern(64 * kv * w, 367, 0.7).into_iter().map(bf16_round).collect();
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
                    let dot: f64 = q_slice.iter().zip(k_slice).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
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
        let charges = Charges::tally(&device);
        let kernel = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        let q_t = bf16_tensor(&device, &[m as u64, q_heads as u64, w as u64], &query);
        let g_t = bf16_tensor(&device, &[m as u64, q_heads as u64, u as u64], &gate);
        let k_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &key);
        let v_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &value);
        let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
        let rq_t = bf16_tensor(&device, &[m as u64, q_heads as u64, dr as u64], &rel_query);
        let rp_t = bf16_tensor(&device, &[re as u64, dr as u64], &rel_proj);
        let sk_t = f32_tensor(&device, &[sk as u64, q_heads as u64], &sinks);
        let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
        let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
        let dst_t = i32_tensor(&device, &[m as u64], &destinations);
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

        let out = kernel
            .call(&charges, attention_rel_bias::Args {
                query: &q_t,
                gate: &g_t,
                key: &k_t,
                value: &v_t,
                rel_bias: &rb_t,
                rel_query: &rq_t,
                rel_proj: &rp_t,
                sinks: &sk_t,
                visible: &vis_t,
                fresh: &fr_t,
                destinations: &dst_t,
                history_key: &mut hk_slab,
                history_value: &mut hv_slab,
                scale,
                gate_function: 0,
                slab_rows: slab_rows as u32,
            })
            .unwrap()
            .value;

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

#[test]
fn message_gate_mix_norm_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let k_bf16 = declared::prepared(
            &device,
            &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                NW: Element::bf16(),
                A: Element::bf16(),
                W: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let k_f32 = declared::prepared(
            &device,
            &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                NW: Element::f32(),
                A: Element::f32(),
                W: Element::f32(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let k_norm_f32_bf16 = declared::prepared(
            &device,
            &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                NW: Element::f32(),
                A: Element::bf16(),
                W: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let k_norm_mixed = declared::prepared(
            &device,
            &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                NW: Element::bf16(),
                A: Element::bf16(),
                W: Element::f16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
            let empty_low_f32 = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let empty_w_f32 = Tensor::from_host(&charges, Element::f32(), &[0, 0], &[]).unwrap();
            let empty_low_bf16 = Tensor::from_host(&charges, Element::bf16(), &[m as u64, 0], &[]).unwrap();
            let empty_w_bf16 = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
            let norm_f32_t = f32_tensor(&device, &[1, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[1, h as u64], &norm);

            let out_f32 = k_f32
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gain_t,
                    forget: &forget_t,
                    low: &empty_low_f32,
                    w_gain: &empty_w_f32,
                    w_forget: &empty_w_f32,
                    norm: &norm_f32_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("message_gate_mix_norm_f32({:?}, Q=1, M={m}, H={h})", device.backend()),
                &read_f32(&out_f32),
                &exp_f32,
                1e-5,
                1e-5,
            );

            let out_bf16 = k_bf16
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gain_t,
                    forget: &forget_t,
                    low: &empty_low_bf16,
                    w_gain: &empty_w_bf16,
                    w_forget: &empty_w_bf16,
                    norm: &norm_bf16_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("message_gate_mix_norm_bf16({:?}, Q=1, M={m}, H={h})", device.backend()),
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
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let empty_low_f32 = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let empty_w_f32 = Tensor::from_host(&charges, Element::f32(), &[0, 0], &[]).unwrap();
            let empty_low_bf16 = Tensor::from_host(&charges, Element::bf16(), &[m as u64, 0], &[]).unwrap();
            let empty_w_bf16 = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
            let norm_f32_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[ng as u64, h as u64], &norm);

            let out_f32 = k_f32
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gf_t,
                    forget: &empty_f,
                    low: &empty_low_f32,
                    w_gain: &empty_w_f32,
                    w_forget: &empty_w_f32,
                    norm: &norm_f32_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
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

            let out_bf16 = k_bf16
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gf_t,
                    forget: &empty_f,
                    low: &empty_low_bf16,
                    w_gain: &empty_w_bf16,
                    w_forget: &empty_w_bf16,
                    norm: &norm_bf16_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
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
                (wg_t, wf_t, wg_q, wf_q)
            } else {
                let w_gf = pattern(q_dim * 2 * h * k, 313, 0.2);
                let w_gf_t = bf16_tensor(&device, &[(q_dim * 2 * h) as u64, k as u64], &w_gf);
                let wf_empty = Tensor::from_host(&charges, Element::bf16(), &[0, k as u64], &[]).unwrap();
                let w_gf_q = read_bf16(&w_gf_t);
                (w_gf_t, wf_empty, w_gf_q, Vec::new())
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
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let norm_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let expected_shared = if k % 16 == 0 && h <= 2560 { 95232 } else { 256 };
            let label = format!(
                "message_gate_mix_norm_fused({:?}, Q={q_dim}, QD={qd}, M={m}, NG={ng}, H={h}, K={k})",
                device.backend()
            );
            let out_fused = call_checking_cuda_shared_bytes(&device, &label, expected_shared, || {
                k_norm_f32_bf16
                    .call(&charges, message_gate_mix_norm::Args {
                        dest: &dest_t,
                        msg: &msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &low_t,
                        w_gain: &w_gain_t,
                        w_forget: &w_forget_t,
                        norm: &norm_t,
                        epsilon: eps,
                    })
                    .unwrap()
                    .value
            });
            assert_close(
                &label,
                &read_bf16(&out_fused),
                &exp_f32,
                2e-2,
                2e-2,
            );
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
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let low_t = bf16_tensor(&device, &[mm as u64, mk as u64], &low);
            let wg_t = f16_tensor(&device, &[mh as u64, mk as u64], &wg);
            let wf_t = f16_tensor(&device, &[mh as u64, mk as u64], &wf);
            let norm_t = bf16_tensor(&device, &[1, mh as u64], &norm);
            let label = format!("message_gate_mix_norm_mixed_range({:?})", device.backend());
            let out_mixed = call_checking_cuda_shared_bytes(&device, &label, 256, || {
                k_norm_mixed
                    .call(&charges, message_gate_mix_norm::Args {
                        dest: &dest_t,
                        msg: &msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &low_t,
                        w_gain: &wg_t,
                        w_forget: &wf_t,
                        norm: &norm_t,
                        epsilon: eps,
                    })
                    .unwrap()
                    .value
            });
            assert_close(
                &label,
                &read_bf16(&out_mixed),
                &exp_mixed,
                2e-2,
                2e-2,
            );
        }

        // Same-type F16 fused MMA path (`NW = F16, A = F16, W = F16`) at M=17, H=130, K=128.
        {
            let k_norm_f16 = declared::prepared(
                &device,
                &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                    NW: Element::f16(),
                    A: Element::f16(),
                    W: Element::f16(),
                }),
                &NativeSpecialization::new(),
            )
            .unwrap();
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
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let out_f16 = k_norm_f16
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &empty_g,
                    forget: &empty_f,
                    low: &low_t,
                    w_gain: &wg_t,
                    w_forget: &wf_t,
                    norm: &norm_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
            assert_close(
                &format!("message_gate_mix_norm_fused_f16({:?}, M={mm}, H={mh}, K={mk})", device.backend()),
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
            let empty_g = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[mm as u64, 0], &[]).unwrap();
            let low_t = f32_tensor(&device, &[mm as u64, mk as u64], &low);
            let wg_t = f32_tensor(&device, &[mh as u64, mk as u64], &wg);
            let wf_t = f32_tensor(&device, &[mh as u64, mk as u64], &wf);
            let norm_t = f32_tensor(&device, &[1, mh as u64], &norm);
            let label = format!("message_gate_mix_norm_fused_f32({:?}, M={mm}, H={mh}, K={mk})", device.backend());
            let out_f32 = call_checking_cuda_shared_bytes(&device, &label, 256, || {
                k_f32
                    .call(&charges, message_gate_mix_norm::Args {
                        dest: &dest_t,
                        msg: &msg_t,
                        gain: &empty_g,
                        forget: &empty_f,
                        low: &low_t,
                        w_gain: &wg_t,
                        w_forget: &wf_t,
                        norm: &norm_t,
                        epsilon: eps,
                    })
                    .unwrap()
                    .value
            });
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
                assert!(low_t.strides()[0] > 65536, "expected low.stride0 > 65536, got {:?}", low_t.strides());
                let low_q = read_bf16(&low_t);
                let (w_gain_t, w_forget_t, wg_q, wf_q) = if q_dim == 1 {
                    let wg = pattern(h * k, 523, 0.05);
                    let wf = pattern(h * k, 541, 0.05);
                    let wg_t = bf16_tensor(&device, &[h as u64, k as u64], &wg);
                    let wf_t = bf16_tensor(&device, &[h as u64, k as u64], &wf);
                    let wg_q = read_bf16(&wg_t);
                    let wf_q = read_bf16(&wf_t);
                    (wg_t, wf_t, wg_q, wf_q)
                } else {
                    let w_gf = pattern(q_dim * 2 * h * k, 523, 0.2);
                    let w_gf_t = bf16_tensor(&device, &[(q_dim * 2 * h) as u64, k as u64], &w_gf);
                    let wf_empty = Tensor::from_host(&charges, Element::bf16(), &[0, k as u64], &[]).unwrap();
                    let w_gf_q = read_bf16(&w_gf_t);
                    (w_gf_t, wf_empty, w_gf_q, Vec::new())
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
                let empty_g = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                let empty_f = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                let norm_t = f32_tensor(&device, &[1, h as u64], &norm);
                let label = format!(
                    "message_gate_mix_norm_wide(Q={q_dim}, M={m}, H={h}, K={k}, low_s0={})",
                    low_t.strides()[0]
                );
                let out_wide = call_checking_cuda_shared_bytes(&device, &label, 95232, || {
                    k_norm_f32_bf16
                        .call(&charges, message_gate_mix_norm::Args {
                            dest: &dest_t,
                            msg: &msg_t,
                            gain: &empty_g,
                            forget: &empty_f,
                            low: &low_t,
                            w_gain: &w_gain_t,
                            w_forget: &w_forget_t,
                            norm: &norm_t,
                            epsilon: eps,
                        })
                        .unwrap()
                        .value
                });
                assert_close(&label, &read_bf16(&out_wide), &exp_wide, 2e-2, 2e-2);
            }
        }
    }
}

/// Wave 11B: Per-32 W8A8 `s8` IMMA (`m16n8k32.s32.s8.s8.s32`) for `Dense<BF16>`
/// prefill (`project_rows` + `project_segments`) at an actual Inkling 2 shape
/// (`K = 2304, N = 2304`, `M = 48 / 1024`) plus `M = 1 / 8` decode/verify
/// bit-exactness check, all-zero blocks/rows, and extreme BF16 scales.
#[test]
fn cuda_dense_bf16_int8_imma_prefill() {
    for device in devices() {
        if device.backend() != BackendName::Cuda {
            continue;
        }
        let charges = Charges::tally(&device);
        let (k, n) = (2304usize, 2304usize);
        let empty_f = f32_tensor(&device, &[0], &[]);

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

        let row_spec_ref = NativeSpecialization::new()
            .with_static("G", 1)
            .with_static("K", k as u64)
            .with_static("N", n as u64)
            .with_static("WS", 0)
            .with_static("WB", 0)
            .with_static("RHT", 0)
            .with_param("INT8", 0);
        let row_spec_s8 = row_spec_ref.clone().with_param("INT8", 1);

        let row_entry = project_rows::native_entry_with(project_rows::Elements {
            A: Element::bf16(),
            W: Element::bf16(),
            Y: Element::f32(),
        });
        let row_k_ref = declared::prepared(&device, &row_entry, &row_spec_ref).unwrap();
        let row_k_s8 = declared::prepared(&device, &row_entry, &row_spec_s8).unwrap();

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
            let no_rht = i32_tensor(&device, &[0, 0], &[]);
            let make_args = || project_rows::Args {
                source: &x_t,
                weight: &w_t,
                weight_scale: &empty_f,
                weight_bound: &empty_f,
                rht: &no_rht,
            };
            let ref_out = read_f32(&row_k_ref.call(&charges, make_args()).unwrap().value);
            let s8_out = read_f32(&row_k_s8.call(&charges, make_args()).unwrap().value);
            assert_eq!(s8_out.len(), ref_out.len());

            if m <= 16 {
                // M <= VERIFY_ROWS: decode/verify GEMV path must be bit-for-bit untouched.
                for (i, (&a, &e)) in s8_out.iter().zip(ref_out.iter()).enumerate() {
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
                    let a = s8_out[idx];
                    let e = ref_out[idx];
                    assert!(a.is_finite(), "project_rows M={m} non-finite at ({r},{c}): {a}");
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
                "project_rows(M={m}, K={k}, N={n}) W8A8 RMS rel err {rms_rel:.5} >= 0.015 (max_abs={max_abs_err:.4}, max_r={max_alpha_ratio:.2})"
            );
            assert!(
                max_alpha_ratio <= 8.0,
                "project_rows(M={m}, K={k}, N={n}) W8A8 max r={max_alpha_ratio:.2} > alpha=8.0"
            );

            // End-to-end timing comparison (full stage + GEMM + epilogue) at M=1024
            if m == 1024 {
                let iters = 10usize;
                for _ in 0..3 {
                    let _ = row_k_ref.call(&charges, make_args()).unwrap();
                    let _ = row_k_s8.call(&charges, make_args()).unwrap();
                }
                let _ = read_f32(&row_k_ref.call(&charges, make_args()).unwrap().value);
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = row_k_ref.call(&charges, make_args()).unwrap();
                }
                let _ = read_f32(&row_k_ref.call(&charges, make_args()).unwrap().value);
                let ref_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters + 1) as f64;

                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = row_k_s8.call(&charges, make_args()).unwrap();
                }
                let _ = read_f32(&row_k_s8.call(&charges, make_args()).unwrap().value);
                let s8_ms = t1.elapsed().as_secs_f64() * 1e3 / (iters + 1) as f64;
                eprintln!(
                    "Wave11B project_rows(M={m}, K={k}, N={n}) BF16={ref_ms:.3}ms vs W8A8_s8={s8_ms:.3}ms ({:.2}x) rms_rel={rms_rel:.5} max_r={max_alpha_ratio:.2}",
                    ref_ms / s8_ms
                );
            }
        }

        // Segmented prefill (`project_segments`, 2-way BF16 at M=8 verify and M=1024 prefill)
        let w1_vals = pattern(n * k, 709, 0.5);
        let w1_t = bf16_tensor(&device, &[n as u64, k as u64], &w1_vals);
        let empty_w = bf16_tensor(&device, &[0, k as u64], &[]);
        let seg_spec_ref = NativeSpecialization::new()
            .with_static("K", k as u64)
            .with_static("N0", n as u64)
            .with_static("N1", n as u64)
            .with_static("N2", 0)
            .with_static("N3", 0)
            .with_static("WS0", 0)
            .with_static("WS1", 0)
            .with_static("WS2", 0)
            .with_static("WS3", 0)
            .with_static("WB0", 0)
            .with_static("WB1", 0)
            .with_static("WB2", 0)
            .with_static("WB3", 0)
            .with_param("INT8", 0);
        let seg_spec_s8 = seg_spec_ref.clone().with_param("INT8", 1);
        let seg_entry = project_segments::native_entry_with(project_segments::Elements {
            A: Element::bf16(),
            W0: Element::bf16(),
            W1: Element::bf16(),
            W2: Element::bf16(),
            W3: Element::bf16(),
            Y: Element::f32(),
        });
        let seg_k_ref = declared::prepared(&device, &seg_entry, &seg_spec_ref).unwrap();
        let seg_k_s8 = declared::prepared(&device, &seg_entry, &seg_spec_s8).unwrap();

        for &m in &[8usize, 1024] {
            let x_vals = pattern(m * k, 911 + m as u32, 0.7);
            let x_t = bf16_tensor(&device, &[m as u64, k as u64], &x_vals);
            let make_seg_args = || project_segments::Args {
                source: &x_t,
                w0: &w_t,
                w1: &w1_t,
                w2: &empty_w,
                w3: &empty_w,
                w0_scale: &empty_f,
                w1_scale: &empty_f,
                w2_scale: &empty_f,
                w3_scale: &empty_f,
                w0_bound: &empty_f,
                w1_bound: &empty_f,
                w2_bound: &empty_f,
                w3_bound: &empty_f,
            };
            let ref_out = seg_k_ref.call(&charges, make_seg_args()).unwrap();
            let s8_out = seg_k_s8.call(&charges, make_seg_args()).unwrap();
            for (seg_idx, (got_t, exp_t)) in
                [(&s8_out.r0, &ref_out.r0), (&s8_out.r1, &ref_out.r1)].into_iter().enumerate()
            {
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
                    assert!(a.is_finite(), "project_segments.seg{seg_idx} M={m} non-finite at {i}: {a}");
                    let d = (a - e) as f64;
                    sum_sq_err += d * d;
                    sum_sq_ref += (e as f64) * (e as f64);
                }
                let rms_rel = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                assert!(
                    rms_rel < 0.015,
                    "project_segments.seg{seg_idx}(M={m}, K={k}, N={n}) W8A8 RMS rel err {rms_rel:.5} >= 0.015"
                );
            }
        }
    }
}

/// Focused Metal parity test for Inkling 2's `Q+Gate+RelQuery` segmented BF16 projection
/// (`K=2304, N0=3072, N1=3072, N2=384, N3=0`) across the `MATRIX_FROM=5` boundary (`M=4, 5, 8`),
/// comparing `MATRIX_FROM=5, BATCH_SIMDGROUPS=8, BATCH_ROWS=1, BATCH_PARTS=2` against `MATRIX_FROM=9`
/// over 5 consecutive calls to catch non-determinism or races.
#[test]
fn metal_project_segments_matrix_from_5_parity() {
    use seismic_lang::{lattice::RoundingCells, types::DType};

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let (k, n0, n1, n2, n3) = (2304usize, 3072usize, 3072usize, 384usize, 0usize);

    for device in devices() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let charges = Charges::tally(&device);
        let entry = project_segments::native_entry_with(project_segments::Elements {
            A: Element::bf16(),
            W0: Element::bf16(),
            W1: Element::bf16(),
            W2: Element::bf16(),
            W3: Element::bf16(),
            Y: Element::bf16(),
        });
        let base_spec = NativeSpecialization::new()
            .with_static("K", k as u64)
            .with_static("N0", n0 as u64)
            .with_static("N1", n1 as u64)
            .with_static("N2", n2 as u64)
            .with_static("N3", n3 as u64)
            .with_static("WS0", 0)
            .with_static("WS1", 0)
            .with_static("WS2", 0)
            .with_static("WS3", 0)
            .with_static("WB0", 0)
            .with_static("WB1", 0)
            .with_static("WB2", 0)
            .with_static("WB3", 0);

        let ref_spec = base_spec.clone().with_param("MATRIX_FROM", 9);
        let cand_spec = base_spec.with_param("MATRIX_FROM", 5);

        let k_ref = declared::prepared(&device, &entry, &ref_spec).unwrap();
        let k_cand = declared::prepared(&device, &entry, &cand_spec).unwrap();

        let w0_t = bf16_tensor(&device, &[n0 as u64, k as u64], &pattern(n0 * k, 301, 0.5));
        let w1_t = bf16_tensor(&device, &[n1 as u64, k as u64], &pattern(n1 * k, 307, 0.5));
        let w2_t = bf16_tensor(&device, &[n2 as u64, k as u64], &pattern(n2 * k, 311, 0.5));
        let w3_t = bf16_tensor(&device, &[0, k as u64], &[]);
        let empty_f = f32_tensor(&device, &[0], &[]);

        for &m in &[4usize, 5, 8] {
            let src_t = bf16_tensor(&device, &[m as u64, k as u64], &pattern(m * k, 401 + m as u32, 1.0));
            let make_args = || project_segments::Args {
                source: &src_t,
                w0: &w0_t,
                w1: &w1_t,
                w2: &w2_t,
                w3: &w3_t,
                w0_scale: &empty_f,
                w1_scale: &empty_f,
                w2_scale: &empty_f,
                w3_scale: &empty_f,
                w0_bound: &empty_f,
                w1_bound: &empty_f,
                w2_bound: &empty_f,
                w3_bound: &empty_f,
            };

            let ref_out = k_ref.call(&charges, make_args()).unwrap();
            let ref_bytes: [Vec<u8>; 3] = [
                ref_out.r0.read_to_host().unwrap(),
                ref_out.r1.read_to_host().unwrap(),
                ref_out.r2.read_to_host().unwrap(),
            ];
            let seg_ns = [n0, n1, n2];
            for (seg_idx, (bytes, &n)) in ref_bytes.iter().zip(seg_ns.iter()).enumerate() {
                assert_eq!(bytes.len(), m * n * 2, "M={m} seg{seg_idx} ref byte len mismatch");
            }

            let mut worst_max_abs = [0.0f64; 3];
            let mut worst_r_bf16 = [0.0f64; 3];
            for rep in 0..5usize {
                let cand_out = k_cand.call(&charges, make_args()).unwrap();
                let cand_bytes: [Vec<u8>; 3] = [
                    cand_out.r0.read_to_host().unwrap(),
                    cand_out.r1.read_to_host().unwrap(),
                    cand_out.r2.read_to_host().unwrap(),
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

/// Focused Metal parity test for Inkling 2 DFlash 2 `attention_decode` (`F=1`, bidirectional
/// `visible` + `fresh` spans) with exact statics
/// `KV=8, G=4, P=64, S=0, I=0, U=0, F=1, NQ=1, N=1, NV=0, SK=0, RA=0, RT=0, RO=0, VK=0, KR=0, AB=0, KS=0`,
/// comparing `MATRIX=1` (`SPAN=32, SIMDS=4, SLICES=1, PARTS=8, KEYS=16, TOKENS=1, HEADS=4`)
/// against `MATRIX=0` across `M=1, 8` and 5 consecutive calls.
#[test]
fn metal_attention_decode_f1_matrix_1_parity() {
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
        let entry = attention_decode::native_entry_with(attention_decode::Elements {
            A: Element::bf16(),
        });
        let base_spec = NativeSpecialization::new()
            .with_static("KV", kv as u64)
            .with_static("G", g as u64)
            .with_static("P", p as u64)
            .with_static("S", s as u64)
            .with_static("I", 0)
            .with_static("U", 0)
            .with_static("F", 1)
            .with_static("NQ", 1)
            .with_static("N", 1)
            .with_static("NV", 0)
            .with_static("SK", 0)
            .with_static("RA", 0)
            .with_static("RT", 0)
            .with_static("RO", 0)
            .with_static("VK", 0)
            .with_static("KR", 0)
            .with_static("AB", 0)
            .with_static("KS", 0)
            .with_param("SPAN", 32)
            .with_param("SIMDS", 4)
            .with_param("SLICES", 1)
            .with_param("PARTS", 8)
            .with_param("KEYS", 16)
            .with_param("TOKENS", 1)
            .with_param("HEADS", 4);

        let ref_spec = base_spec.clone().with_param("MATRIX", 0);
        let cand_spec = base_spec.with_param("MATRIX", 1);

        let k_ref = declared::prepared(&device, &entry, &ref_spec).unwrap();
        let k_cand = declared::prepared(&device, &entry, &cand_spec).unwrap();

        let q_norm_t = f32_tensor(&device, &[1, w as u64], &pattern(w, 501, 1.2));
        let k_norm_t = f32_tensor(&device, &[1, w as u64], &pattern(w, 503, 1.2));
        let empty_v_norm = f32_tensor(&device, &[0, w as u64], &[]);
        let empty_sinks = f32_tensor(&device, &[0, q_heads as u64], &[]);
        let rot_comp_t = i32_tensor(&device, &[p as u64], &vec![0i32; p]);
        let rot_freq_vals: Vec<f32> = (0..p)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / w as f32))
            .collect();
        let rot_freq_t = f32_tensor(&device, &[p as u64], &rot_freq_vals);
        let rot_amp_t = f32_tensor(&device, &[p as u64], &vec![1.0f32; p]);
        let form_t = Tensor::from_host(&charges, Element::i32(), &[0, 0, 0, 0, 0, 0, 0], &[]).unwrap();
        let selected_t = bf16_tensor(&device, &[0, kv as u64, w as u64], &[]);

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
                &[m as u64, q_heads as u64, w as u64],
                &pattern(m * q_heads * w, 601 + seed_tag, 0.8),
            );
            let gate_t = bf16_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
            let key_t = bf16_tensor(
                &device,
                &[1, m as u64, (kv * w) as u64],
                &pattern(m * kv * w, 613 + seed_tag, 0.8),
            );
            let val_t = bf16_tensor(
                &device,
                &[1, m as u64, (kv * w) as u64],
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
            let visible_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
            let fresh_t = i32_tensor(&device, &[m as u64, 2], &fresh);
            let dest_t = i32_tensor(&device, &[m as u64], &destinations);
            let sel_rows_t = i32_tensor(&device, &[m as u64, 0], &[]);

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

            let ref_out = k_ref
                .call(
                    &charges,
                    attention_decode::Args {
                        query: &query_t,
                        gate: &gate_t,
                        key: &key_t,
                        value: &val_t,
                        query_norm: &q_norm_t,
                        key_norm: &k_norm_t,
                        value_norm: &empty_v_norm,
                        sinks: &empty_sinks,
                        rotary_components: &rot_comp_t,
                        rotary_frequencies: &rot_freq_t,
                        rotary_amplitudes: &rot_amp_t,
                        coordinates: &coords_t,
                        visible: &visible_t,
                        fresh: &fresh_t,
                        destinations: &dest_t,
                        selected_rows: &sel_rows_t,
                        selected: &selected_t,
                        history_key: &mut hk_ref,
                        history_value: &mut hv_ref,
                        form: &form_t,
                        epsilon: eps,
                        scale,
                        gate_function: 0,
                        slab_rows: slab_rows as u32,
                        selected_slab_rows: 1,
                        key_block: 0,
                        key_element: 0,
                        key_scale: 0,
                        key_amax_floor: 0.0,
                    },
                )
                .unwrap()
                .value;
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
                let cand_out = k_cand
                    .call(
                        &charges,
                        attention_decode::Args {
                            query: &query_t,
                            gate: &gate_t,
                            key: &key_t,
                            value: &val_t,
                            query_norm: &q_norm_t,
                            key_norm: &k_norm_t,
                            value_norm: &empty_v_norm,
                            sinks: &empty_sinks,
                            rotary_components: &rot_comp_t,
                            rotary_frequencies: &rot_freq_t,
                            rotary_amplitudes: &rot_amp_t,
                            coordinates: &coords_t,
                            visible: &visible_t,
                            fresh: &fresh_t,
                            destinations: &dest_t,
                            selected_rows: &sel_rows_t,
                            selected: &selected_t,
                            history_key: &mut hk_cand,
                            history_value: &mut hv_cand,
                            form: &form_t,
                            epsilon: eps,
                            scale,
                            gate_function: 0,
                            slab_rows: slab_rows as u32,
                            selected_slab_rows: 1,
                            key_block: 0,
                            key_element: 0,
                            key_scale: 0,
                            key_amax_floor: 0.0,
                        },
                    )
                    .unwrap()
                    .value;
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
                        "attention_decode M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep} elem={elem_idx} ref non-finite: {r_val} (bits=0x{r_u16:04x})"
                    );
                    assert!(
                        c_val.is_finite(),
                        "attention_decode M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep} elem={elem_idx} cand non-finite: {c_val} (bits=0x{c_u16:04x}, ref={r_val})"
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
                    "metal_attention_decode_f1_matrix_1_parity M={m} T={t_cap} vis=[{vis_lo},{vis_hi}] rep={rep}: r_bf16={r_bf16:.4} > 8.0 (max_abs_err={max_abs_err:.6})"
                );
            }

            eprintln!(
                "metal_attention_decode_f1_matrix_1_parity M={m} T={t_cap} vis=[{vis_lo},{vis_hi}]: worst_max_abs={worst_max_abs:.6}, worst_r_bf16={worst_r_bf16:.4} (5 reps)"
            );
        }
    }
}

/// Adversarial parity test on Apple M5 Pro Metal for every non-default
/// `project_rows` and `project_segments` specialization selected by Wave 14 in
/// `aff8ad` / `e0f647` (grouped `G=3` `MATRIX_FROM=9`/`2`, `TILED=1`/`2`,
/// `LANES=8` on `N=200058`, and `project_segments` `MATRIX_FROM=2`/`5`,
/// `TILED=1`), checked against `default_specialization` across 5 repetitions
/// under production `RoundingCells(BF16)` (`r_bf16 <= 8.0`, zero NaN/Inf).
#[test]
fn metal_wave14_block_attn_res_winners_parity() {
    use seismic_lang::{lattice::RoundingCells, types::DType};
    let cells = RoundingCells::of(DType::BF16).unwrap();

    for device in devices() {
        if device.backend() != BackendName::Metal {
            continue;
        }
        let charges = Charges::tally(&device);
        let empty_f32 = f32_tensor(&device, &[0], &[]);

        // (label, g, k, n, y_elem, m, param_overrides)
        let row_cases: Vec<(&str, u64, u64, u64, Element, usize, Vec<(&str, u64)>)> = vec![
            ("G3_down_MF9_M8", 3, 4608, 64, Element::bf16(), 8, vec![("MATRIX_FROM", 9)]),
            ("G3_gf_MF2_M8", 3, 64, 4608, Element::f32(), 8, vec![("MATRIX_FROM", 2)]),
            ("G1_lm_MF9_L8_M8", 1, 2304, 200058, Element::f32(), 8, vec![("MATRIX_FROM", 9), ("LANES", 8)]),
            ("G1_lm_TILED2_M1", 1, 2304, 200058, Element::f32(), 1, vec![("TILED", 2)]),
            ("G1_o_TILED1_M1", 1, 3072, 2304, Element::bf16(), 1, vec![("TILED", 1)]),
            ("G1_sink_TILED1_M8", 1, 2304, 24, Element::f32(), 8, vec![("TILED", 1)]),
            ("G1_sink_STAGE1_M1", 1, 2304, 24, Element::f32(), 1, vec![("STAGE", 1)]),
            ("G1_kv_MF9_M8", 1, 2304, 1024, Element::bf16(), 8, vec![("MATRIX_FROM", 9)]),
            // Regression for Metal `PROJECTION_FOR_SEVERAL_ROWS` TGEM OOB when MATRIX_FROM=9 at M=3..4
            ("G1_kv_MF9_M3", 1, 2304, 1024, Element::bf16(), 3, vec![("MATRIX_FROM", 9)]),
            ("G1_kv_MF9_M4", 1, 2304, 1024, Element::bf16(), 4, vec![("MATRIX_FROM", 9)]),
            ("G1_kv_MF9_L8_M4", 1, 2304, 1024, Element::bf16(), 4, vec![("MATRIX_FROM", 9), ("LANES", 8)]),
            ("G1_sink_MF9_M3", 1, 2304, 24, Element::f32(), 3, vec![("MATRIX_FROM", 9)]),
            ("G1_sink_MF9_M4", 1, 2304, 24, Element::f32(), 4, vec![("MATRIX_FROM", 9), ("STAGE", 1)]),
            ("G1_down_MF9_M4", 1, 4608, 64, Element::bf16(), 4, vec![("MATRIX_FROM", 9)]),
            ("G1_down_MF9_M8", 1, 4608, 64, Element::bf16(), 8, vec![("MATRIX_FROM", 9)]),
        ];

        for (label, g, k, n, y_elem, m, overrides) in row_cases {
            let entry = project_rows::native_entry_with(project_rows::Elements {
                A: Element::bf16(),
                W: Element::bf16(),
                Y: y_elem,
            });
            let imp = entry.offered(&device).unwrap().expect("metal project_rows");
            let base_statics = NativeSpecialization::new()
                .with_static("G", g)
                .with_static("K", k)
                .with_static("N", n)
                .with_static("WS", 0)
                .with_static("WB", 0)
                .with_static("RHT", 0);
            let ref_spec = imp.default_specialization(&base_statics).unwrap();
            let mut cand_spec = ref_spec.clone();
            for &(pname, pval) in &overrides {
                cand_spec = cand_spec.with_param(pname, pval);
            }
            let k_ref = entry.prepare(&device, &ref_spec).unwrap();
            let k_cand = entry.prepare(&device, &cand_spec).unwrap();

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
            let no_rht = i32_tensor(&device, &[0, 0], &[]);
            let ref_out = k_ref
                .call(
                    &charges,
                    project_rows::Args {
                        source: &src_t,
                        weight: &w_t,
                        weight_scale: &empty_f32,
                        weight_bound: &empty_f32,
                        rht: &no_rht,
                    },
                )
                .unwrap()
                .value;
            let ref_vals = read_bf16_or_f32(&ref_out);

            let mut worst_r = 0.0f64;
            let mut worst_abs = 0.0f64;
            for rep in 0..5usize {
                let cand_out = k_cand
                    .call(
                        &charges,
                        project_rows::Args {
                            source: &src_t,
                            weight: &w_t,
                            weight_scale: &empty_f32,
                            weight_bound: &empty_f32,
                            rht: &no_rht,
                        },
                    )
                    .unwrap()
                    .value;
                let cand_vals = read_bf16_or_f32(&cand_out);
                assert_eq!(cand_vals.len(), ref_vals.len());
                let mut err_pow = 0.0f64;
                let mut step_pow = 0.0f64;
                for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                    assert!(r.is_finite(), "{label} rep={rep} idx={i} ref non-finite: {r}");
                    assert!(c.is_finite(), "{label} rep={rep} idx={i} cand non-finite: {c} (ref={r})");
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
            eprintln!("metal_wave14_winners {label}: worst_abs={worst_abs:.6}, worst_r_bf16={worst_r:.4}");
        }

        // Segmented cases: gf (K=64, N0=2304, N1=2304) MF=2 M=8 and QGR TILED=1 M=1
        let seg_cases: Vec<(&str, u64, [u64; 4], Element, usize, Vec<(&str, u64)>)> = vec![
            ("seg_gf_MF2_M8", 64, [2304, 2304, 0, 0], Element::f32(), 8, vec![("MATRIX_FROM", 2)]),
            ("seg_qgr_TILED1_M1", 2304, [3072, 3072, 384, 0], Element::bf16(), 1, vec![("TILED", 1)]),
            ("seg_kv_TILED1_M8", 2304, [1024, 1024, 0, 0], Element::bf16(), 8, vec![("TILED", 1)]),
        ];
        for (label, k, ns, y_elem, m, overrides) in seg_cases {
            let entry = project_segments::native_entry_with(project_segments::Elements {
                A: Element::bf16(),
                W0: Element::bf16(),
                W1: Element::bf16(),
                W2: Element::bf16(),
                W3: Element::bf16(),
                Y: y_elem,
            });
            let imp = entry.offered(&device).unwrap().expect("metal project_segments");
            let base_statics = NativeSpecialization::new()
                .with_static("K", k)
                .with_static("N0", ns[0])
                .with_static("N1", ns[1])
                .with_static("N2", ns[2])
                .with_static("N3", ns[3])
                .with_static("WS0", 0)
                .with_static("WS1", 0)
                .with_static("WS2", 0)
                .with_static("WS3", 0)
                .with_static("WB0", 0)
                .with_static("WB1", 0)
                .with_static("WB2", 0)
                .with_static("WB3", 0);
            let ref_spec = imp.default_specialization(&base_statics).unwrap();
            let mut cand_spec = ref_spec.clone();
            for &(pname, pval) in &overrides {
                cand_spec = cand_spec.with_param(pname, pval);
            }
            let k_ref = entry.prepare(&device, &ref_spec).unwrap();
            let k_cand = entry.prepare(&device, &cand_spec).unwrap();

            let src_t = bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 401, 1.0));
            let w0_t = bf16_tensor(&device, &[ns[0], k], &pattern((ns[0] * k) as usize, 403, 0.5));
            let w1_t = bf16_tensor(&device, &[ns[1], k], &pattern((ns[1] * k) as usize, 405, 0.5));
            let w2_t = bf16_tensor(&device, &[ns[2], k], &pattern((ns[2] * k) as usize, 407, 0.5));
            let w3_t = bf16_tensor(&device, &[ns[3], k], &pattern((ns[3] * k) as usize, 409, 0.5));

            let ref_out = k_ref
                .call(
                    &charges,
                    project_segments::Args {
                        source: &src_t,
                        w0: &w0_t,
                        w1: &w1_t,
                        w2: &w2_t,
                        w3: &w3_t,
                        w0_scale: &empty_f32,
                        w1_scale: &empty_f32,
                        w2_scale: &empty_f32,
                        w3_scale: &empty_f32,
                        w0_bound: &empty_f32,
                        w1_bound: &empty_f32,
                        w2_bound: &empty_f32,
                        w3_bound: &empty_f32,
                    },
                )
                .unwrap();
            let ref_segs = [
                read_bf16_or_f32(&ref_out.r0),
                read_bf16_or_f32(&ref_out.r1),
                read_bf16_or_f32(&ref_out.r2),
                read_bf16_or_f32(&ref_out.r3),
            ];
            let mut worst_r = 0.0f64;
            let mut worst_abs = 0.0f64;
            for rep in 0..5usize {
                let cand_out = k_cand
                    .call(
                        &charges,
                        project_segments::Args {
                            source: &src_t,
                            w0: &w0_t,
                            w1: &w1_t,
                            w2: &w2_t,
                            w3: &w3_t,
                            w0_scale: &empty_f32,
                            w1_scale: &empty_f32,
                            w2_scale: &empty_f32,
                            w3_scale: &empty_f32,
                            w0_bound: &empty_f32,
                            w1_bound: &empty_f32,
                            w2_bound: &empty_f32,
                            w3_bound: &empty_f32,
                        },
                    )
                    .unwrap();
                let cand_segs = [
                    read_bf16_or_f32(&cand_out.r0),
                    read_bf16_or_f32(&cand_out.r1),
                    read_bf16_or_f32(&cand_out.r2),
                    read_bf16_or_f32(&cand_out.r3),
                ];
                for s in 0..4 {
                    if ns[s] == 0 {
                        continue;
                    }
                    let mut err_pow = 0.0f64;
                    let mut step_pow = 0.0f64;
                    for (i, (&c, &r)) in cand_segs[s].iter().zip(ref_segs[s].iter()).enumerate() {
                        assert!(r.is_finite(), "{label}.s{s} rep={rep} idx={i} ref non-finite: {r}");
                        assert!(c.is_finite(), "{label}.s{s} rep={rep} idx={i} cand non-finite: {c} (ref={r})");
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
            eprintln!("metal_wave14_winners {label}: worst_abs={worst_abs:.6}, worst_r_bf16={worst_r:.4}");
        }
    }
}

/// Gate 2 adversarial precision check for CUDA 2x-rate FP16-accumulate MMA
/// (`OPERAND=1` in `projection.cuh`) vs `OPERAND=0` (BF16 F32-acc) on real
/// Inkling 2 Mini prefill shapes (`project_rows` and `project_segments`)
/// under production `RoundingCells(BF16)` (`r_bf16 <= 8.0`).
#[test]
fn cuda_operand1_f16_acc_mma_parity() {
    use seismic_lang::lattice::RoundingCells;
    use seismic_lang::types::DType;

    let cells = RoundingCells::of(DType::BF16).unwrap();
    for device in devices() {
        if device.backend() != BackendName::Cuda {
            continue;
        }
        let charges = Charges::tally(&device);
        let empty_f32 = f32_tensor(&device, &[0], &[]);

        // 1. project_rows at normal and large adversarial activation scale
        for (label, m, k, n, x_scale, w_scale) in [
            ("rows_normal_M128", 128usize, 2304u64, 1024u64, 1.0f32, 0.25f32),
            ("rows_large_M128", 128usize, 2304u64, 1024u64, 10.0f32, 0.5f32),
            ("rows_wide_M256", 256usize, 3072u64, 2304u64, 2.0f32, 0.25f32),
        ] {
            let entry = project_rows::native_entry_with(project_rows::Elements {
                A: Element::bf16(),
                W: Element::bf16(),
                Y: Element::bf16(),
            });
            let imp = entry.offered(&device).unwrap().expect("cuda project_rows");
            let base_statics = NativeSpecialization::new()
                .with_static("G", 1)
                .with_static("K", k)
                .with_static("N", n)
                .with_static("WS", 0)
                .with_static("RHT", 0);
            let ref_spec = imp.default_specialization(&base_statics).unwrap().with_param("OPERAND", 0);
            let cand_spec = imp.default_specialization(&base_statics).unwrap().with_param("OPERAND", 1);
            let k_ref = entry.prepare(&device, &ref_spec).unwrap();
            let k_cand = entry.prepare(&device, &cand_spec).unwrap();

            let src_t = bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 401, x_scale));
            let w_t = bf16_tensor(&device, &[n, k], &pattern((n * k) as usize, 403, w_scale));
            let no_rht = i32_tensor(&device, &[0, 0], &[]);
            let ref_vals = read_bf16_or_f32(
                &k_ref
                    .call(&charges, project_rows::Args {
                        source: &src_t,
                        weight: &w_t,
                        weight_scale: &empty_f32,
                        weight_bound: &empty_f32,
                        rht: &no_rht,
                    })
                    .unwrap()
                    .value,
            );
            let cand_vals = read_bf16_or_f32(
                &k_cand
                    .call(&charges, project_rows::Args {
                        source: &src_t,
                        weight: &w_t,
                        weight_scale: &empty_f32,
                        weight_bound: &empty_f32,
                        rht: &no_rht,
                    })
                    .unwrap()
                    .value,
            );
            let mut err_pow = 0.0f64;
            let mut step_pow = 0.0f64;
            let mut worst_abs = 0.0f64;
            for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                assert!(r.is_finite() && c.is_finite(), "{label} idx={i} non-finite c={c} r={r}");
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
            let entry = project_segments::native_entry_with(project_segments::Elements {
                A: Element::bf16(),
                W0: Element::bf16(),
                W1: Element::bf16(),
                W2: Element::bf16(),
                W3: Element::bf16(),
                Y: Element::bf16(),
            });
            let imp = entry.offered(&device).unwrap().expect("cuda project_segments");
            let base_statics = NativeSpecialization::new()
                .with_static("K", k)
                .with_static("N0", ns[0])
                .with_static("N1", ns[1])
                .with_static("N2", ns[2])
                .with_static("N3", ns[3])
                .with_static("WS0", 0)
                .with_static("WS1", 0)
                .with_static("WS2", 0)
                .with_static("WS3", 0);
            let k_ref = entry.prepare(&device, &imp.default_specialization(&base_statics).unwrap().with_param("OPERAND", 0)).unwrap();
            let k_cand = entry.prepare(&device, &imp.default_specialization(&base_statics).unwrap().with_param("OPERAND", 1)).unwrap();

            let src_t = bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 411, 2.0));
            let w0_t = bf16_tensor(&device, &[ns[0], k], &pattern((ns[0] * k) as usize, 413, 0.25));
            let w1_t = bf16_tensor(&device, &[ns[1], k], &pattern((ns[1] * k) as usize, 415, 0.25));
            let w2_t = bf16_tensor(&device, &[ns[2], k], &pattern((ns[2] * k) as usize, 417, 0.25));
            let w3_t = bf16_tensor(&device, &[0, k], &[]);
            let call_args = || project_segments::Args {
                source: &src_t,
                w0: &w0_t,
                w1: &w1_t,
                w2: &w2_t,
                w3: &w3_t,
                w0_scale: &empty_f32,
                w1_scale: &empty_f32,
                w2_scale: &empty_f32,
                w3_scale: &empty_f32,
                w0_bound: &empty_f32,
                w1_bound: &empty_f32,
                w2_bound: &empty_f32,
                w3_bound: &empty_f32,
            };
            let ref_out = k_ref.call(&charges, call_args()).unwrap();
            let cand_out = k_cand.call(&charges, call_args()).unwrap();
            let ref_segs = [read_bf16_or_f32(&ref_out.r0), read_bf16_or_f32(&ref_out.r1), read_bf16_or_f32(&ref_out.r2)];
            let cand_segs = [read_bf16_or_f32(&cand_out.r0), read_bf16_or_f32(&cand_out.r1), read_bf16_or_f32(&cand_out.r2)];
            for s in 0..3 {
                let mut err_pow = 0.0f64;
                let mut step_pow = 0.0f64;
                let mut worst_abs = 0.0f64;
                for (i, (&c, &r)) in cand_segs[s].iter().zip(ref_segs[s].iter()).enumerate() {
                    assert!(r.is_finite() && c.is_finite(), "seg.s{s} idx={i} non-finite c={c} r={r}");
                    let d = (f64::from(c) - f64::from(r)).abs();
                    worst_abs = worst_abs.max(d);
                    err_pow += d * d;
                    let r_bits = (bf16_round(r).to_bits() >> 16) & 0xffff;
                    let cw = cells.width(r_bits).unwrap();
                    step_pow += cw * cw / 12.0;
                }
                let r_bf16 = if err_pow == 0.0 { 0.0 } else { (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt() };
                eprintln!("cuda_op1_f16acc seg_qkv.s{s}: worst_abs={worst_abs:.6}, r_bf16={r_bf16:.4}");
                assert!(r_bf16 <= 8.0, "seg_qkv.s{s}: r_bf16={r_bf16:.4} > 8.0");
            }
        }

        // 3. Multi-kblock cancellation witness (SPLIT=1, STAGE_DENSE, OPERAND=1):
        // With BF16 A=16 and W=+16 for cols [0..512) and -16 for cols [512..1024),
        // each 64-product k-block accumulates +-16384 (exact in FP16) before widening
        // to FP32, so the full dot product cancels exactly to 0.0 instead of
        // overflowing FP16 (65504) across multiple k-blocks.
        {
            let (m, k, n) = (256usize, 1024u64, 256u64);
            let entry = project_rows::native_entry_with(project_rows::Elements {
                A: Element::bf16(),
                W: Element::bf16(),
                Y: Element::bf16(),
            });
            let imp = entry.offered(&device).unwrap().expect("cuda project_rows");
            let base_statics = NativeSpecialization::new()
                .with_static("G", 1)
                .with_static("K", k)
                .with_static("N", n)
                .with_static("WS", 0)
                .with_static("RHT", 0);
            let ref_spec = imp
                .default_specialization(&base_statics)
                .unwrap()
                .with_param("OPERAND", 0)
                .with_param("SPLIT", 1);
            let cand_spec = imp
                .default_specialization(&base_statics)
                .unwrap()
                .with_param("OPERAND", 1)
                .with_param("SPLIT", 1);
            let k_ref = entry.prepare(&device, &ref_spec).unwrap();
            let k_cand = entry.prepare(&device, &cand_spec).unwrap();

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
            let no_rht = i32_tensor(&device, &[0, 0], &[]);
            let ref_vals = read_bf16_or_f32(
                &k_ref
                    .call(&charges, project_rows::Args {
                        source: &src_t,
                        weight: &w_t,
                        weight_scale: &empty_f32,
                        weight_bound: &empty_f32,
                        rht: &no_rht,
                    })
                    .unwrap()
                    .value,
            );
            let cand_vals = read_bf16_or_f32(
                &k_cand
                    .call(&charges, project_rows::Args {
                        source: &src_t,
                        weight: &w_t,
                        weight_scale: &empty_f32,
                        weight_bound: &empty_f32,
                        rht: &no_rht,
                    })
                    .unwrap()
                    .value,
            );
            for (i, (&c, &r)) in cand_vals.iter().zip(ref_vals.iter()).enumerate() {
                assert!(r == 0.0 && c == 0.0, "cancellation_witness idx={i} c={c} r={r}");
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
        let print_stats = |label: &str, programs: &[Option<seismic::LaunchProgram>]| {
            for (idx, prog) in programs.iter().enumerate() {
                if let Some(p) = prog {
                    let stat = |name: &str| {
                        p.statistics
                            .iter()
                            .find(|s| s.name == name)
                            .and_then(|s| match s.value {
                                seismic::StatisticValue::Uint(v) => Some(v),
                                _ => None,
                            })
                            .unwrap_or(0)
                    };
                    eprintln!(
                        "  {label} launch[{idx}]: threads={:?} regs={} local_bytes={}",
                        p.threads,
                        stat("registers"),
                        stat("local bytes")
                    );
                }
            }
        };

        let norm_entry = message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
            NW: Element::bf16(),
            A: Element::bf16(),
            W: Element::bf16(),
        });
        let norm_k = declared::prepared(&device, &norm_entry, &NativeSpecialization::new()).unwrap();
        print_stats("message_gate_mix_norm", &norm_k.launch_programs());

        let mix_entry = message_gate_mix::native_entry_with(message_gate_mix::Elements {
            A: Element::bf16(),
            W: Element::bf16(),
        });
        let mix_k = declared::prepared(&device, &mix_entry, &NativeSpecialization::new()).unwrap();
        print_stats("message_gate_mix", &mix_k.launch_programs());

        let eps = 1e-6f32;
        for &(q_dim, qd, m, ng, h, k) in &[
            (1usize, 1usize, 3821usize, 1usize, 2304usize, 64usize),
            (1, 1, 3821, 1, 2304, 128),
            (2, 1, 3821, 1, 2304, 64),
            (3, 1, 3821, 1, 2304, 64),
            (1, 1, 1, 1, 2304, 0),
            (1, 1, 1, 1, 2304, 64),
        ] {
            let dest_t = f32_tensor(&device, &[qd as u64, m as u64, h as u64], &pattern(qd * m * h, 11, 1.5));
            let msg_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &pattern(q_dim * m * h, 13, 1.2));
            let norm_t = bf16_tensor(&device, &[ng as u64, h as u64], &pattern(ng * h, 17, 1.3));
            let gain_t;
            let forget_t;
            let low_t;
            let wg_t;
            let wf_t;
            if k == 0 {
                gain_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 19, 1.0));
                forget_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 23, 1.0));
                low_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, 0], &[]).unwrap();
                wg_t = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
                wf_t = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
            } else {
                gain_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                forget_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                low_t = bf16_tensor(&device, &[m as u64, (q_dim * k) as u64], &pattern(m * q_dim * k, 19, 0.4));
                if q_dim == 1 {
                    wg_t = bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 23, 0.2));
                    wf_t = bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 29, 0.2));
                } else {
                    wg_t = bf16_tensor(&device, &[(q_dim * 2 * h) as u64, k as u64], &pattern(q_dim * 2 * h * k, 23, 0.2));
                    wf_t = Tensor::from_host(&charges, Element::bf16(), &[0, k as u64], &[]).unwrap();
                }
            }
            let point = norm_k
                .point(&charges, vec![message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gain_t,
                    forget: &forget_t,
                    low: &low_t,
                    w_gain: &wg_t,
                    w_forget: &wf_t,
                    norm: &norm_t,
                    epsilon: eps,
                }])
                .unwrap();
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
            let gain_t;
            let forget_t;
            let low_t;
            let wg_t;
            let wf_t;
            if k == 0 {
                gain_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 41, 1.0));
                forget_t = f32_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 43, 1.0));
                low_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, 0], &[]).unwrap();
                wg_t = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
                wf_t = Tensor::from_host(&charges, Element::bf16(), &[0, 0], &[]).unwrap();
            } else {
                gain_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                forget_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
                low_t = bf16_tensor(&device, &[m as u64, k as u64], &pattern(m * k, 41, 0.4));
                wg_t = bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 43, 0.2));
                wf_t = bf16_tensor(&device, &[h as u64, k as u64], &pattern(h * k, 47, 0.2));
            }
            let point = mix_k
                .point(&charges, vec![message_gate_mix::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gain_t,
                    forget: &forget_t,
                    low: &low_t,
                    w_gain: &wg_t,
                    w_forget: &wf_t,
                }])
                .unwrap();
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
    let bf16_tensor = |device: &Device, shape: &[u64], values: &[f32]| -> Tensor {
        let charges = Charges::tally(device);
        let bytes: Vec<u8> = values.iter().flat_map(|&v| to_bf16(v).to_le_bytes()).collect();
        Tensor::from_host(&charges, Element::bf16(), shape, &bytes).unwrap()
    };
    let read_bf16 = |tensor: &Tensor| -> Vec<f32> {
        tensor
            .read_to_host()
            .unwrap()
            .chunks_exact(2)
            .map(|b| from_bf16(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    };

    let eps = 1e-6f32;
    for device in devices() {
        let charges = Charges::tally(&device);
        let k = declared::prepared(
            &device,
            &rms_concat_project::native_entry_with(rms_concat_project::Elements {
                A: Element::bf16(),
                W: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        for &(qa, q, m, h, r) in &[(1usize, 1, 37, 256, 64), (1, 3, 37, 256, 64), (3, 3, 21, 128, 64)] {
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
                        let mut acc = 0.0f32;
                        for hi in 0..h {
                            let na = from_bf16(to_bf16(a_vals[a_off + hi] * inv_a));
                            let nb = from_bf16(to_bf16(b_vals[b_off + hi] * inv_b));
                            let wa = from_bf16(to_bf16(w_vals[w_off + hi]));
                            let wb = from_bf16(to_bf16(w_vals[w_off + h + hi]));
                            acc += na * wa + nb * wb;
                        }
                        expected[row * q * r + qi * r + ri] = from_bf16(to_bf16(acc));
                    }
                }
            }

            let a_t = f32_tensor(&device, &[qa as u64, m as u64, h as u64], &a_vals);
            let b_t = f32_tensor(&device, &[q as u64, m as u64, h as u64], &b_vals);
            let w_t = bf16_tensor(&device, &[q as u64, r as u64, (2 * h) as u64], &w_vals);
            let out_t = k
                .call(&charges, rms_concat_project::Args { a: &a_t, b: &b_t, weight: &w_t, epsilon: eps })
                .unwrap()
                .value;
            assert_close(
                &format!("rms_concat_project({:?}, QA={qa}, Q={q}, M={m}, H={h}, R={r})", device.backend()),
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
            let out_t = k
                .call(&charges, rms_concat_project::Args { a: &a_t, b: &b_t, weight: &w_t, epsilon: eps })
                .unwrap()
                .value;
            let got = read_bf16(&out_t);
            let exp_val = from_bf16(to_bf16(1.0e22f32));
            for (idx, &v) in got.iter().enumerate() {
                assert!(v.is_finite(), "overflow case produced non-finite value at {idx}: {v}");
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
            let out_t = k
                .call(&charges, rms_concat_project::Args { a: &a_t, b: &b_t, weight: &w_t, epsilon: 1e-5f32 })
                .unwrap()
                .value;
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

        // Edge case (c): alternating A/B cancellation at large weight magnitude
        // (`H = 64`, all-one `a` and `b`, `eps = 1e-5`, `W_a = +BF16(1e38)`,
        // `W_b = -BF16(1e38)` -> semantic output `0.0`). Running all 64 A
        // products before any B product overflows F32 (`64 * 1e38 > 3.4e38`),
        // whereas interleaving A/B pairs cancels within every MMA tile.
        {
            let (qa, q, m, h, r) = (1usize, 1usize, 2usize, 64usize, 64usize);
            let a_vals = vec![1.0f32; qa * m * h];
            let b_vals = vec![1.0f32; q * m * h];
            let mut w_vals = vec![0.0f32; q * r * 2 * h];
            let w_pos = from_bf16(to_bf16(1.0e38f32));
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
            let out_t = k
                .call(&charges, rms_concat_project::Args { a: &a_t, b: &b_t, weight: &w_t, epsilon: 1e-5f32 })
                .unwrap()
                .value;
            let got = read_bf16(&out_t);
            for (idx, &v) in got.iter().enumerate() {
                assert!(
                    v == 0.0,
                    "alternating A/B 1e38 cancellation mismatch on {:?} at {idx}: got={v}, expected=0.0",
                    device.backend()
                );
            }
        }
    }
}

#[test]
fn block_attn_res_mix_multi_query_and_norm_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let mix_k = declared::prepared(
            &device,
            &block_attn_res_mix::native_entry(),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let mix_norm_k = declared::prepared(
            &device,
            &block_attn_res_mix_norm::native_entry_with(block_attn_res_mix_norm::Elements {
                NW: Element::f32(),
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
            let out_t = mix_k
                .call(
                    &charges,
                    block_attn_res_mix::Args {
                        sources: &src_t,
                        queries: &q_t,
                        epsilon: eps,
                        scale,
                        normalize_values: 0,
                    },
                )
                .unwrap()
                .value;
            let got = read_f32(&out_t);
            assert_close(
                &format!("block_attn_res_mix_q16({:?})", device.backend()),
                &got,
                &expected,
                1e-4,
                1e-4,
            );
        }

        let mix_norm_bf16_bf16 = declared::prepared(
            &device,
            &block_attn_res_mix_norm::native_entry_with(block_attn_res_mix_norm::Elements {
                NW: Element::bf16(),
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let mix_norm_f32_f16 = declared::prepared(
            &device,
            &block_attn_res_mix_norm::native_entry_with(block_attn_res_mix_norm::Elements {
                NW: Element::f32(),
                A: Element::f16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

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
                            let c = if norm_v != 0 { (w[si] / total) * inv[si] } else { w[si] / total };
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
            let out_t = mix_norm_k
                .call(
                    &charges,
                    block_attn_res_mix_norm::Args {
                        sources: &src_t,
                        queries: &q_t,
                        norm: &n_t,
                        mix_epsilon: mix_eps,
                        scale,
                        normalize_values: norm_v,
                        norm_epsilon: norm_eps,
                    },
                )
                .unwrap()
                .value;
            let got = read_bf16(&out_t);
            assert_close(
                &format!("block_attn_res_mix_norm_f32_bf16({:?}, H={h}, Q={q}, NG={ng}, nv={norm_v})", device.backend()),
                &got,
                &expected,
                2e-2,
                2e-2,
            );

            if h == 65 && q == 3 {
                let n_bf16 = bf16_tensor(&device, &[ng as u64, h as u64], &norm);
                let out_bb = mix_norm_bf16_bf16
                    .call(
                        &charges,
                        block_attn_res_mix_norm::Args {
                            sources: &src_t,
                            queries: &q_t,
                            norm: &n_bf16,
                            mix_epsilon: mix_eps,
                            scale,
                            normalize_values: norm_v,
                            norm_epsilon: norm_eps,
                        },
                    )
                    .unwrap()
                    .value;
                assert_close(
                    &format!("block_attn_res_mix_norm_bf16_bf16({:?}, H={h}, Q={q})", device.backend()),
                    &read_bf16(&out_bb),
                    &expected,
                    3e-2,
                    3e-2,
                );

                let out_f16 = mix_norm_f32_f16
                    .call(
                        &charges,
                        block_attn_res_mix_norm::Args {
                            sources: &src_t,
                            queries: &q_t,
                            norm: &n_t,
                            mix_epsilon: mix_eps,
                            scale,
                            normalize_values: norm_v,
                            norm_epsilon: norm_eps,
                        },
                    )
                    .unwrap()
                    .value;
                assert_close(
                    &format!("block_attn_res_mix_norm_f32_f16({:?}, H={h}, Q={q})", device.backend()),
                    &read_f16(&out_f16),
                    &expected,
                    2e-2,
                    2e-2,
                );
            }
        }
    }
}

#[test]
fn attention_rel_bias_vulkan_all_bases_form() {
    use seismic::coverage::{form_requests_on_bases, InProcess, Progress, Toolchain};
    use seismic::{BackendName, Element, Entry as _, KernelRequest};

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let requests: Vec<KernelRequest> = [Element::f32(), Element::bf16(), Element::f16()]
        .into_iter()
        .map(|a| KernelRequest {
            backend: BackendName::Vulkan,
            entry: attention_rel_bias::Entry::NAME,
            elements: [("A".to_owned(), a)].into_iter().collect(),
            statics: Default::default(),
        })
        .collect();
    let results = form_requests_on_bases(&module, &toolchain, &InProcess, &requests, &Progress::default());
    for (req, res) in requests.iter().zip(results) {
        res.unwrap_or_else(|e| panic!("failed to form Vulkan bases for {:?}: {e}", req.elements));
    }
    println!("attention_rel_bias Vulkan all base profiles formed cleanly for F32, BF16, F16");
}

#[test]
fn attention_rel_bias_edge_widths_and_spread_parity() {
    for device in devices() {
        let charges = Charges::tally(&device);
        let kernel_bf16 = declared::prepared(
            &device,
            &attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                A: Element::bf16(),
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();

        // Case 1 & 2: W=64 (flash path < 128) and W=192 (generic fallback > 128) for both decode (M=1) and prefill (M=33).
        // Case 3: W=128 BF16 with precomputed rel_bias (DR=0, EXT=16) on prefill (M=33).
        for &(m, w, ext, dr, re) in &[
            (1usize, 64usize, 0usize, 16usize, 64usize),
            (33, 64, 0, 16, 64),
            (33, 96, 0, 16, 64),
            (1, 192, 0, 16, 64),
            (33, 192, 0, 16, 64),
            (33, 128, 16, 0, 0),
        ] {
            let (kv, g, sk, u) = (2usize, 3usize, 1usize, w);
            let q_heads = kv * g;
            let hist_len = 20usize;
            let slab_rows = 16u64;
            let t_cap = (hist_len + m + 16).next_multiple_of(slab_rows as usize);
            let scale = 1.0f32 / (w as f32).sqrt();

            let query: Vec<f32> = pattern(m * q_heads * w, 401, 0.6).into_iter().map(bf16_round).collect();
            let gate: Vec<f32> = pattern(m * q_heads * u, 409, 0.9).into_iter().map(bf16_round).collect();
            let key: Vec<f32> = pattern(m * kv * w, 419, 0.6).into_iter().map(bf16_round).collect();
            let value: Vec<f32> = pattern(m * kv * w, 421, 0.6).into_iter().map(bf16_round).collect();
            let rel_bias = pattern(m * q_heads * ext, 431, 0.4);
            let rel_query: Vec<f32> = pattern(m * q_heads * dr, 433, 0.4).into_iter().map(bf16_round).collect();
            let rel_proj: Vec<f32> = pattern(re * dr, 439, 0.3).into_iter().map(bf16_round).collect();
            let sinks = pattern(sk * q_heads, 443, 0.8);
            let mut h_key = vec![0.0f32; t_cap * kv * w];
            let mut h_val = vec![0.0f32; t_cap * kv * w];
            let hk_init: Vec<f32> = pattern(hist_len * kv * w, 449, 0.6).into_iter().map(bf16_round).collect();
            let hv_init: Vec<f32> = pattern(hist_len * kv * w, 457, 0.6).into_iter().map(bf16_round).collect();
            h_key[..hist_len * kv * w].copy_from_slice(&hk_init);
            h_val[..hist_len * kv * w].copy_from_slice(&hv_init);

            let mut visible = vec![0i32; m * 2];
            let mut fresh = vec![0i32; m * 2];
            let mut destinations = vec![0i32; m];
            for row in 0..m {
                visible[row * 2] = 0;
                visible[row * 2 + 1] = hist_len as i32;
                fresh[row * 2] = 0;
                fresh[row * 2 + 1] = (row + 1) as i32;
                destinations[row] = (hist_len + row) as i32;
            }

            let mut expected = vec![0.0f32; m * q_heads * w];
            for row in 0..m {
                let total_keys = hist_len + row + 1;
                for kv_h in 0..kv {
                    for head in 0..g {
                        let qh = kv_h * g + head;
                        let q_sl = &query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w];
                        let mut scores = vec![0.0f64; total_keys];
                        let mut max_s = f64::NEG_INFINITY;
                        for o in 0..total_keys {
                            let k_sl = if o < hist_len {
                                &h_key[(o * kv + kv_h) * w..(o * kv + kv_h + 1) * w]
                            } else {
                                let t_i = o - hist_len;
                                &key[(t_i * kv + kv_h) * w..(t_i * kv + kv_h + 1) * w]
                            };
                            let dot: f64 = q_sl.iter().zip(k_sl).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                            let d = (total_keys - 1) - o;
                            let mut s = dot * f64::from(scale);
                            if dr > 0 && d < re {
                                let rq_sl = &rel_query[(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr];
                                let rb: f64 = rq_sl.iter().zip(&rel_proj[d * dr..(d + 1) * dr])
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                                s += rb;
                            } else if ext > 0 && d < ext {
                                s += f64::from(rel_bias[(row * q_heads + qh) * ext + d]);
                            }
                            if s > max_s { max_s = s; }
                            scores[o] = s;
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; w];
                        for o in 0..total_keys {
                            let p = (scores[o] - max_s).exp();
                            denom += p;
                            let v_sl = if o < hist_len {
                                &h_val[(o * kv + kv_h) * w..(o * kv + kv_h + 1) * w]
                            } else {
                                let t_i = o - hist_len;
                                &value[(t_i * kv + kv_h) * w..(t_i * kv + kv_h + 1) * w]
                            };
                            for c in 0..w { acc[c] += p * f64::from(v_sl[c]); }
                        }
                        denom += (f64::from(sinks[qh]) - max_s).exp();
                        let denom = denom.max(1e-30);
                        let g_sl = &gate[(row * q_heads + qh) * u..(row * q_heads + qh + 1) * u];
                        for c in 0..w {
                            let att = acc[c] / denom;
                            let gv = f64::from(g_sl[c]);
                            expected[(row * q_heads + qh) * w + c] = (att / (1.0 + (-gv).exp())) as f32;
                        }
                    }
                }
            }

            let q_t = bf16_tensor(&device, &[m as u64, q_heads as u64, w as u64], &query);
            let g_t = bf16_tensor(&device, &[m as u64, q_heads as u64, u as u64], &gate);
            let k_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &key);
            let v_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &value);
            let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, ext as u64], &rel_bias);
            let rq_t = bf16_tensor(&device, &[m as u64, q_heads as u64, dr as u64], &rel_query);
            let rp_t = bf16_tensor(&device, &[re as u64, dr as u64], &rel_proj);
            let sk_t = f32_tensor(&device, &[sk as u64, q_heads as u64], &sinks);
            let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
            let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
            let dst_t = i32_tensor(&device, &[m as u64], &destinations);
            let (_slabs, mut arenas) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena { element: Element::bf16(), bank_shape: vec![kv as u64, w as u64], values: &h_key },
                    Arena { element: Element::bf16(), bank_shape: vec![kv as u64, w as u64], values: &h_val },
                ],
                false,
            );
            let mut hk_slab = arenas.remove(0);
            let mut hv_slab = arenas.remove(0);

            let out = kernel_bf16
                .call(&charges, attention_rel_bias::Args {
                    query: &q_t, gate: &g_t, key: &k_t, value: &v_t,
                    rel_bias: &rb_t, rel_query: &rq_t, rel_proj: &rp_t, sinks: &sk_t,
                    visible: &vis_t, fresh: &fr_t, destinations: &dst_t,
                    history_key: &mut hk_slab, history_value: &mut hv_slab,
                    scale, gate_function: 0, slab_rows: slab_rows as u32,
                })
                .unwrap()
                .value;
            let got = read_bf16(&out);
            assert_close(
                &format!("edge_width({:?}, M={m}, W={w}, EXT={ext}, DR={dr})", device.backend()),
                &got,
                &expected,
                2e-2,
                2e-2,
            );
        }

        // Case 4: Wide distance spread (n_d > 64) in BF16 verify (M=4, row 0 sees [0..200), row 1 sees [0..32))
        // exercising the general DR=16 fallback when a tile's distance span exceeds 64.
        {
            let (m, kv, g, w, dr, re) = (4usize, 2usize, 3usize, 128usize, 16usize, 256usize);
            let q_heads = kv * g;
            let slab_rows = 64u64;
            let t_cap = 256usize;
            let scale = 1.0f32 / (w as f32).sqrt();
            let query: Vec<f32> = pattern(m * q_heads * w, 461, 0.6).into_iter().map(bf16_round).collect();
            let gate: Vec<f32> = pattern(m * q_heads * w, 463, 0.9).into_iter().map(bf16_round).collect();
            let key: Vec<f32> = pattern(m * kv * w, 467, 0.6).into_iter().map(bf16_round).collect();
            let value: Vec<f32> = pattern(m * kv * w, 479, 0.6).into_iter().map(bf16_round).collect();
            let rel_query: Vec<f32> = pattern(m * q_heads * dr, 487, 0.4).into_iter().map(bf16_round).collect();
            let rel_proj: Vec<f32> = pattern(re * dr, 491, 0.3).into_iter().map(bf16_round).collect();
            let sinks = pattern(m * q_heads, 499, 0.8);
            let mut h_key = vec![0.0f32; t_cap * kv * w];
            let mut h_val = vec![0.0f32; t_cap * kv * w];
            let hk_init: Vec<f32> = pattern(200 * kv * w, 503, 0.6).into_iter().map(bf16_round).collect();
            let hv_init: Vec<f32> = pattern(200 * kv * w, 509, 0.6).into_iter().map(bf16_round).collect();
            h_key[..200 * kv * w].copy_from_slice(&hk_init);
            h_val[..200 * kv * w].copy_from_slice(&hv_init);

            let row_vis = [(0usize, 200usize), (0, 32), (0, 120), (0, 180)];
            let mut visible = vec![0i32; m * 2];
            let mut fresh = vec![0i32; m * 2];
            let mut destinations = vec![0i32; m];
            for row in 0..m {
                visible[row * 2] = row_vis[row].0 as i32;
                visible[row * 2 + 1] = row_vis[row].1 as i32;
                fresh[row * 2] = 0;
                fresh[row * 2 + 1] = (row + 1) as i32;
                destinations[row] = (200 + row) as i32;
            }
            let mut expected = vec![0.0f32; m * q_heads * w];
            for row in 0..m {
                let hist_len = row_vis[row].1 - row_vis[row].0;
                let total_keys = hist_len + row + 1;
                for kv_h in 0..kv {
                    for head in 0..g {
                        let qh = kv_h * g + head;
                        let q_sl = &query[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w];
                        let rq_sl = &rel_query[(row * q_heads + qh) * dr..(row * q_heads + qh + 1) * dr];
                        let mut scores = vec![0.0f64; total_keys];
                        let mut max_s = f64::NEG_INFINITY;
                        for o in 0..total_keys {
                            let k_sl = if o < hist_len {
                                &h_key[(o * kv + kv_h) * w..(o * kv + kv_h + 1) * w]
                            } else {
                                let t_i = o - hist_len;
                                &key[(t_i * kv + kv_h) * w..(t_i * kv + kv_h + 1) * w]
                            };
                            let dot: f64 = q_sl.iter().zip(k_sl).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                            let d = (total_keys - 1) - o;
                            let mut s = dot * f64::from(scale);
                            if d < re {
                                let rb: f64 = rq_sl.iter().zip(&rel_proj[d * dr..(d + 1) * dr])
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                                s += rb;
                            }
                            if s > max_s { max_s = s; }
                            scores[o] = s;
                        }
                        let mut denom = 0.0f64;
                        let mut acc = vec![0.0f64; w];
                        for o in 0..total_keys {
                            let p = (scores[o] - max_s).exp();
                            denom += p;
                            let v_sl = if o < hist_len {
                                &h_val[(o * kv + kv_h) * w..(o * kv + kv_h + 1) * w]
                            } else {
                                let t_i = o - hist_len;
                                &value[(t_i * kv + kv_h) * w..(t_i * kv + kv_h + 1) * w]
                            };
                            for c in 0..w { acc[c] += p * f64::from(v_sl[c]); }
                        }
                        denom += (f64::from(sinks[row * q_heads + qh]) - max_s).exp();
                        let denom = denom.max(1e-30);
                        let g_sl = &gate[(row * q_heads + qh) * w..(row * q_heads + qh + 1) * w];
                        for c in 0..w {
                            let att = acc[c] / denom;
                            let gv = f64::from(g_sl[c]);
                            expected[(row * q_heads + qh) * w + c] = (att / (1.0 + (-gv).exp())) as f32;
                        }
                    }
                }
            }
            let q_t = bf16_tensor(&device, &[m as u64, q_heads as u64, w as u64], &query);
            let g_t = bf16_tensor(&device, &[m as u64, q_heads as u64, w as u64], &gate);
            let k_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &key);
            let v_t = bf16_tensor(&device, &[m as u64, kv as u64, w as u64], &value);
            let rb_t = f32_tensor(&device, &[m as u64, q_heads as u64, 0], &[]);
            let rq_t = bf16_tensor(&device, &[m as u64, q_heads as u64, dr as u64], &rel_query);
            let rp_t = bf16_tensor(&device, &[re as u64, dr as u64], &rel_proj);
            let sk_t = f32_tensor(&device, &[m as u64, q_heads as u64], &sinks);
            let vis_t = i32_tensor(&device, &[m as u64, 1, 2], &visible);
            let fr_t = i32_tensor(&device, &[m as u64, 2], &fresh);
            let dst_t = i32_tensor(&device, &[m as u64], &destinations);
            let (_slabs, mut arenas) = slab_arenas(
                &device,
                t_cap,
                slab_rows,
                &[
                    Arena { element: Element::bf16(), bank_shape: vec![kv as u64, w as u64], values: &h_key },
                    Arena { element: Element::bf16(), bank_shape: vec![kv as u64, w as u64], values: &h_val },
                ],
                false,
            );
            let mut hk_slab = arenas.remove(0);
            let mut hv_slab = arenas.remove(0);

            let out = kernel_bf16
                .call(&charges, attention_rel_bias::Args {
                    query: &q_t, gate: &g_t, key: &k_t, value: &v_t,
                    rel_bias: &rb_t, rel_query: &rq_t, rel_proj: &rp_t, sinks: &sk_t,
                    visible: &vis_t, fresh: &fr_t, destinations: &dst_t,
                    history_key: &mut hk_slab, history_value: &mut hv_slab,
                    scale, gate_function: 0, slab_rows: slab_rows as u32,
                })
                .unwrap()
                .value;
            let got = read_bf16(&out);
            assert_close(
                &format!("wide_spread_nd_gt_64({:?})", device.backend()),
                &got,
                &expected,
                2e-2,
                2e-2,
            );
        }
    }
}

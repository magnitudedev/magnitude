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
    attention_rel_bias, block_attn_res_mix, causal_short_conv, dense_expand, head_l2_clip,
    inkling_head_prep, message_gate_mix, message_gate_mix_norm, project_rows, project_segments,
    rms_concat, rnn_markov_gate, situ_limit_word, vision_norm,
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
            &message_gate_mix::native_entry(),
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

        // Multi-stream `rms_concat(Q = 3, M = 8)` -> `[M, 3 * 2 * H]` (row-major by M,
        // feeding `project_rows(G = 3)` directly for decode, verify, and prefill).
        let (q3, m8, h3) = (3usize, 8usize, 128usize);
        let a3 = pattern(q3 * m8 * h3, 41, 2.5);
        let b3 = pattern(q3 * m8 * h3, 43, 2.0);
        let mut exp_cat3 = vec![0.0f32; m8 * q3 * 2 * h3];
        for q in 0..q3 {
            for row in 0..m8 {
                let off = (q * m8 + row) * h3;
                let sq_a: f64 = a3[off..off + h3].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let sq_b: f64 = b3[off..off + h3].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let inv_a = 1.0 / (sq_a / h3 as f64 + f64::from(eps)).sqrt();
                let inv_b = 1.0 / (sq_b / h3 as f64 + f64::from(eps)).sqrt();
                let dst_off = row * q3 * 2 * h3 + q * 2 * h3;
                for i in 0..h3 {
                    exp_cat3[dst_off + i] = (f64::from(a3[off + i]) * inv_a) as f32;
                    exp_cat3[dst_off + h3 + i] = (f64::from(b3[off + i]) * inv_b) as f32;
                }
            }
        }
        let a3_t = f32_tensor(&device, &[q3 as u64, m8 as u64, h3 as u64], &a3);
        let b3_t = f32_tensor(&device, &[q3 as u64, m8 as u64, h3 as u64], &b3);
        let cat3_out = concat_k
            .call(&charges, rms_concat::Args { a: &a3_t, b: &b3_t, epsilon: eps })
            .unwrap()
            .value;
        assert_close("rms_concat(Q=3,M=8)", &read_f32(&cat3_out), &exp_cat3, 1e-5, 1e-5);

        let mix_out = mix_k
            .call(&charges, message_gate_mix::Args {
                dest: &dest_t,
                msg: &msg_t,
                gain: &gain_t,
                forget: &forget_t,
            })
            .unwrap()
            .value;
        assert_close("message_gate_mix", &read_f32(&mix_out), &exp_mix, 1e-5, 1e-5);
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

fn read_bf16(tensor: &Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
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
                ("F", f as u64),
                ("GS", 0),
                ("US", 0),
                ("GB", 0),
                ("UB", 0),
                ("LB", lb),
            ] {
                spec = spec.with_static(name, val);
            }
        } else {
            spec = spec.with_static("GS", 0).with_static("US", 0);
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
                    .with_static("WB", 0);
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
            }),
            &NativeSpecialization::new(),
        )
        .unwrap();
        let k_f32 = declared::prepared(
            &device,
            &message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                NW: Element::f32(),
                A: Element::f32(),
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
            let norm_f32_t = f32_tensor(&device, &[1, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[1, h as u64], &norm);

            let out_f32 = k_f32
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gain_t,
                    forget: &forget_t,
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
        // and per-stream (`NG = Q`) norms across M=1 (decode), M=8 (verify), M=12 (prefill).
        for &(q_dim, m, ng, h) in &[
            (3usize, 1usize, 1usize, 256usize),
            (3, 1, 3, 256),
            (3, 8, 1, 2048),
            (3, 8, 3, 259),
            (3, 12, 3, 256),
        ] {
            let dest = pattern(q_dim * m * h, 201, 1.5);
            let msg = pattern(q_dim * m * h, 203, 1.2);
            let gain = pattern(q_dim * m * h, 207, 1.0);
            let forget = pattern(q_dim * m * h, 209, 1.0);
            let norm = pattern(ng * h, 213, 1.3);

            let mut packed_gf = vec![0.0f32; m * q_dim * 2 * h];
            let mut exp_f32 = vec![0.0f32; q_dim * m * h];
            for q in 0..q_dim {
                let nr = if ng == 1 { 0 } else { q };
                for row in 0..m {
                    let qm = (q * m + row) * h;
                    let gf_base = row * q_dim * 2 * h + q * 2 * h;
                    packed_gf[gf_base..gf_base + h].copy_from_slice(&gain[qm..qm + h]);
                    packed_gf[gf_base + h..gf_base + 2 * h].copy_from_slice(&forget[qm..qm + h]);
                    let mut y = vec![0.0f32; h];
                    let mut sq = 0.0f32;
                    for i in 0..h {
                        let tf = 2.0 / (1.0 + (-2.0 * forget[qm + i]).exp()) - 1.0;
                        let tg = 2.0 / (1.0 + (-2.0 * gain[qm + i]).exp()) - 1.0;
                        let v = (1.0 - tf) * dest[qm + i] + tg * msg[qm + i];
                        y[i] = v;
                        sq = v.mul_add(v, sq);
                    }
                    let inv = (sq / (h as f32) + eps).sqrt().recip();
                    for i in 0..h {
                        exp_f32[qm + i] = (y[i] * inv) * norm[nr * h + i];
                    }
                }
            }

            let dest_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &dest);
            let msg_t = f32_tensor(&device, &[q_dim as u64, m as u64, h as u64], &msg);
            let gf_t = f32_tensor(&device, &[m as u64, (q_dim * 2 * h) as u64], &packed_gf);
            let empty_f = Tensor::from_host(&charges, Element::f32(), &[m as u64, 0], &[]).unwrap();
            let norm_f32_t = f32_tensor(&device, &[ng as u64, h as u64], &norm);
            let norm_bf16_t = bf16_tensor(&device, &[ng as u64, h as u64], &norm);

            let out_f32 = k_f32
                .call(&charges, message_gate_mix_norm::Args {
                    dest: &dest_t,
                    msg: &msg_t,
                    gain: &gf_t,
                    forget: &empty_f,
                    norm: &norm_f32_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
            assert_close(
                &format!(
                    "message_gate_mix_norm_packed_f32({:?}, Q={q_dim}, M={m}, NG={ng}, H={h})",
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
                    norm: &norm_bf16_t,
                    epsilon: eps,
                })
                .unwrap()
                .value;
            assert_close(
                &format!(
                    "message_gate_mix_norm_packed_bf16({:?}, Q={q_dim}, M={m}, NG={ng}, H={h})",
                    device.backend()
                ),
                &read_bf16(&out_bf16),
                &exp_f32,
                2e-2,
                2e-2,
            );
        }
    }
}

//! Check the typed attention programs against independent host equations.
#![allow(dead_code)]
mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "attention_common/run.rs"]
mod run;
use seismic::{BackendName, Device};
include!("attention_common/fixtures.rs");

use magnitude_kernels::entries::attention_rel_bias;
use seismic::kernel::{DispatchEncoder, RowRegime};
use seismic::{Element, PrecisionContract, Tensor};
include!("attention_common/dense.rs");
fn compare(case: &Case, slab: usize, reused: bool, body: bool) {
    let expected = case.expected();
    let input = case.input(slab);
    if body {
        check_portable("interpreter", case, input.portable(), &expected);
    }
    for d in devices() {
        let obs = input.dense(&d, input.regime(), false, reused);
        check("device", case, obs.dense(), &expected);
        let append = input.dense(&d, input.regime(), true, reused);
        assert_eq!(
            obs.history, append.history,
            "fused and standalone publication disagree"
        );
    }
}
#[test]
fn decode_and_prefill_match_portable_body() {
    for case in [
        Case::new(SMALL, 64, 2, &decode_rows(5), 11),
        Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 23),
    ] {
        compare(&case, case.history_rows, false, true);
    }
}
fn check_attention_slab_case(case: &Case, reused: bool) {
    compare(case, 32, reused, false)
}
#[test]
fn attention_reads_and_writes_across_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 16)],
            fresh: (0, 1),
            destination: 49,
            position: 16,
        },
        Row {
            spans: vec![(32, 48)],
            fresh: (1, 2),
            destination: 50,
            position: 16,
        },
    ];
    let case = Case::new(SMALL, 64, 1, &rows, 41);
    check_attention_slab_case(&case, false);
}

/// Visible spans crossing slab edges (one span over the whole synthetic
/// history, several slabs deep): the entries walk each slab's part of a
/// span.
#[test]
fn attention_reads_spans_crossing_history_slabs() {
    let case = crossing_spans();
    // A reused middle slab puts consecutive slabs at unrelated addresses.
    check_attention_slab_case(&case, false);
    check_attention_slab_case(&case, true);
}
#[test]
fn attention_reads_and_writes_after_reusing_an_interior_slab() {
    let rows = [
        Row {
            spans: vec![(0, 16)],
            fresh: (0, 1),
            destination: 81,
            position: 16,
        },
        Row {
            spans: vec![(32, 48)],
            fresh: (1, 2),
            destination: 82,
            position: 16,
        },
    ];
    let case = Case::new(SMALL, 96, 1, &rows, 41);
    check_attention_slab_case(&case, true);
}

const WIDE_GROUP: Geometry = Geometry {
    kv: 1,
    g: 12,
    p: 16,
    s: 32,
};
/// LFM2.5-2.6B's attention: eight kv heads of four query heads, 64 columns.
const LFM: Geometry = Geometry {
    kv: 8,
    g: 4,
    p: 32,
    s: 0,
};
const QWEN3_8B: Geometry = Geometry {
    kv: 8,
    g: 4,
    p: 64,
    s: 0,
};

#[test]
fn grouped_decode_and_prefill_match_host_model() {
    for f in [
        Geometry {
            kv: 1,
            g: 2,
            p: 48,
            s: 96,
        },
        QWEN,
        QWEN35B,
        QWEN3_8B,
        WIDE_GROUP,
        LFM,
    ] {
        compare(
            &Case::new(f, 128, 2, &decode_rows(40), 13),
            32,
            false,
            false,
        );
        compare(
            &Case::new(f, 400, 2, &prefill_rows(20, 300), 29),
            32,
            false,
            false,
        );
    }
}
#[test]
fn speculative_decode_matches_committed_prefix() {
    for n in 1..=8 {
        let case = Case::new(QWEN, 256, 1, &speculative_rows(n, 201), 79);
        compare(&case, 32, false, false);
    }
}
#[test]
fn partition_tails_do_not_change_visibility() {
    for n in [
        1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 4096,
    ] {
        compare(
            &Case::new(SMALL, n + 1, 1, &speculative_rows(1, n as i32), 97),
            32,
            false,
            false,
        );
    }
}
#[test]
fn shared_prefill_matches_independent_rows() {
    let case = Case::new(QWEN3_8B, 400, 2, &prefill_rows(20, 300), 733);
    // Each single-query run sees the same fresh inputs as the full batch,
    // with the other rows' queries changed.
    let baseline = case.expected();
    for d in devices() {
        let input = case.input(32);
        let result = input.dense(&d, input.regime(), false, false);
        check("shared", &case, result.dense(), &baseline);
        let qw = case.geometry.kv * case.geometry.g * case.geometry.w();
        for r in [0, 12, 13, 17, 19] {
            let mut isolated = case.clone();
            isolated.query_gate[..r * 2 * qw].fill(0.);
            isolated.query_gate[(r + 1) * 2 * qw..].fill(0.);
            let own = isolated.input(32).dense(&d, input.regime(), false, false);
            let range = r * qw * 2..(r + 1) * qw * 2;
            assert_eq!(result.out[range.clone()], own.out[range], "row {r}");
        }
    }
}
struct Bias<'a> {
    device: &'a Device,
    element: Element,
    m: usize,
    kv: usize,
    g: usize,
    w: usize,
    dr: usize,
    re: usize,
    ext: usize,
    spans: usize,
    pad: usize,
    t: usize,
    slab: u64,
    scale: f32,
    q: &'a [u8],
    gate: &'a [u8],
    key: &'a [u8],
    value: &'a [u8],
    bias: &'a [u8],
    rq: &'a [u8],
    rp: &'a [u8],
    sinks: &'a [u8],
    visible: &'a [i32],
    fresh: &'a [i32],
    dest: &'a [i32],
    hk: &'a [u8],
    hv: &'a [u8],
}
impl Bias<'_> {
    fn execute(self) -> Vec<u8> {
        let (m, kv, g, w, dr, re, ext) =
            (self.m, self.kv, self.g, self.w, self.dr, self.re, self.ext);
        let a = self.element;
        let c = seismic::Charges::tally(self.device);
        let upload = |e, shape: &[usize], bytes: &[u8]| {
            Tensor::from_host(
                &c,
                e,
                &shape.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                bytes,
            )
            .unwrap()
        };
        let q_all = upload(a, &[m + self.pad, kv, g, w], self.q);
        let q = if self.pad > 0 {
            q_all
                .slice_leading(self.pad as u64, (m + self.pad) as u64)
                .unwrap()
        } else {
            q_all
        };
        let gate = upload(a, &[m, kv, g, w], self.gate);
        let k = upload(a, &[m, kv, w], self.key);
        let v = upload(a, &[m, kv, w], self.value);
        let bias = (ext > 0).then(|| upload(Element::f32(), &[m, kv, g, ext], self.bias));
        let rq = (dr > 0).then(|| upload(a, &[m, kv, g, dr], self.rq));
        let rp = (dr > 0).then(|| upload(a, &[re, dr], self.rp));
        let sinks = upload(Element::f32(), &[m, kv, g], self.sinks);
        let visible = run::range(&c, &[m as u64, self.spans as u64], self.visible);
        let fresh = run::range(&c, &[m as u64], self.fresh);
        let dst = upload(
            Element::i32(),
            &[m],
            &self
                .dest
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let plane = |buf: &[u8]| {
            let mut bytes = buf.to_vec();
            bytes.resize(self.t * kv * w * 2, 0);
            run::Plane {
                element: a,
                width: w,
                bytes,
            }
        };
        let (store, history) = run::slabs(
            self.device,
            self.t,
            self.slab as usize,
            kv,
            &[plane(self.hk), plane(self.hv)],
            false,
        );
        let out = Tensor::zeros(&c, a, &[m as u64, kv as u64, g as u64, w as u64]).unwrap();
        let spec = attention_rel_bias::Spec {
            a,
            gate_fn: attention_rel_bias::GateFunction::Sigmoid,
            has_gate: true,
            has_rel_bias: bias.is_some(),
            has_rel_query: rq.is_some(),
            has_rel_proj: rp.is_some(),
            has_sinks: true,
            precision: PrecisionContract::Exact,
        };
        let mut enc = DispatchEncoder::with_capacity(24, 0);
        for (name, n) in [("DR", dr), ("RE", re), ("EXT", ext)] {
            enc.push_dim(name, n as u64);
        }
        enc.push_tensor("query", &q, false);
        enc.push_opt_tensor("gate", Some(&gate), false);
        enc.push_tensor("fresh_k", &k, false);
        enc.push_tensor("fresh_v", &v, false);
        enc.push_opt_tensor("rel_bias", bias.as_ref(), false);
        enc.push_opt_tensor("rel_query", rq.as_ref(), false);
        enc.push_opt_tensor("rel_proj", rp.as_ref(), false);
        enc.push_opt_tensor("sinks", Some(&sinks), false);
        enc.push_tensor("visible", &visible, false);
        enc.push_tensor("fresh", &fresh, false);
        enc.push_tensor("destinations", &dst, false);
        enc.push_tensor("history_k", &history[0], true);
        enc.push_tensor("history_v", &history[1], true);
        enc.push_scalar_u32("slab_rows", self.slab as u32);
        enc.push_scalar_f32("scale", self.scale);
        enc.push_tensor("out", &out, true);
        run::execute::<attention_rel_bias::Entry>(self.device, &spec, RowRegime::Prefill, &enc);
        let stride = kv * w * 2;
        for (r, &d) in self.dest.iter().enumerate().filter(|(_, v)| **v >= 0) {
            for (i, src) in [self.key, self.value].into_iter().enumerate() {
                let got = store
                    .region_rows(i, d as u64, 1)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                assert_eq!(
                    got,
                    &src[r * stride..(r + 1) * stride],
                    "history {i} at {d}"
                );
            }
        }
        out.read_to_host().unwrap()
    }
}
#[test]
fn attention_rel_bias_prefill_cuda_adversarial_parity() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cuda) else {
        return;
    };
    let kv = 2usize;
    let g = 3usize;
    let h = kv * g;
    let w = 128usize;
    let dr = 16usize;
    let slab_rows = 32u64;
    let scale = 1.0f32 / (w as f32).sqrt();

    let gen_bf16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let bits = bf16_bits(v);
            vals.push(f32::from_bits(u32::from(bits) << 16));
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    // (label, m, past, re, swa_win, non_contig_vis)
    let cases: &[(&str, usize, usize, usize, usize, bool)] = &[
        ("causal_past0_ragged", 131, 0, 64, 0, false),
        ("causal_past73_ragged", 131, 73, 64, 0, false),
        ("swa48_past64_ragged", 129, 64, 48, 48, false),
        ("non_contig_fallback", 70, 96, 64, 0, true),
    ];

    for &(label, m, past, re, swa_win, non_contig) in cases {
        let t_cap = (past + m).next_multiple_of(slab_rows as usize);
        let (q_v, q_b) = gen_bf16(m * h * w, 101, 0.7);
        let (g_v, g_b) = gen_bf16(m * h * w, 103, 1.0);
        let (k_v, k_b) = gen_bf16(m * kv * w, 107, 0.7);
        let (v_v, v_b) = gen_bf16(m * kv * w, 109, 0.7);
        let (rq_v, rq_b) = gen_bf16(m * h * dr, 113, 0.6);
        let (rp_v, rp_b) = gen_bf16(re * dr, 127, 0.5);
        let (sk_v, sk_b) = gen_f32(m * h, 131, 0.5);
        let (hk_v, hk_b) = gen_bf16(past * kv * w, 137, 0.7);
        let (hv_v, hv_b) = gen_bf16(past * kv * w, 139, 0.7);

        let mut vis = vec![0i32; m * 2];
        let mut fr = vec![0i32; m * 2];
        let mut dst = vec![0i32; m];
        for r in 0..m {
            if non_contig {
                // Vary per-row visible start/end so warp_contig_d is false.
                let v_lo = (r * 7) % (past / 2 + 1);
                let v_hi = past - ((r * 3) % (past / 4 + 1));
                vis[r * 2] = v_lo as i32;
                vis[r * 2 + 1] = v_hi.max(v_lo) as i32;
                fr[r * 2] = 0;
                fr[r * 2 + 1] = (r + 1) as i32;
            } else {
                let abs_pos = past + r;
                let win_start = if swa_win > 0 {
                    abs_pos.saturating_sub(swa_win - 1)
                } else {
                    0
                };
                if win_start < past {
                    vis[r * 2] = win_start as i32;
                    vis[r * 2 + 1] = past as i32;
                }
                fr[r * 2] = win_start.saturating_sub(past) as i32;
                fr[r * 2 + 1] = (r + 1) as i32;
            }
            dst[r] = (past + r) as i32;
        }

        // Exact F64 reference.
        let mut expected = vec![0.0f32; m * h * w];
        for row in 0..m {
            let v_lo = vis[row * 2] as usize;
            let v_hi = vis[row * 2 + 1] as usize;
            let f_lo = fr[row * 2] as usize;
            let f_hi = fr[row * 2 + 1] as usize;
            let h_cnt = v_hi.saturating_sub(v_lo);
            let f_cnt = f_hi.saturating_sub(f_lo);
            let total_keys = h_cnt + f_cnt;
            for kvh in 0..kv {
                for head in 0..g {
                    let qh = kvh * g + head;
                    let q_s = &q_v[(row * h + qh) * w..(row * h + qh + 1) * w];
                    let rq_s = &rq_v[(row * h + qh) * dr..(row * h + qh + 1) * dr];
                    let mut scores = Vec::with_capacity(total_keys);
                    let mut max_s = f64::NEG_INFINITY;
                    for o in 0..total_keys {
                        let ks = if o < h_cnt {
                            let tok = v_lo + o;
                            &hk_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                        } else {
                            let tok = f_lo + (o - h_cnt);
                            &k_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                        };
                        let dot: f64 = q_s
                            .iter()
                            .zip(ks)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let mut s = dot * f64::from(scale);
                        let d = (total_keys - 1) - o;
                        if d < re {
                            let rb: f64 = rq_s
                                .iter()
                                .zip(&rp_v[d * dr..(d + 1) * dr])
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            s += rb;
                        }
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let sink = f64::from(sk_v[row * h + qh]);
                    let denom = exps.iter().sum::<f64>() + (sink - max_s).exp();
                    let inv = 1.0 / denom.max(1e-30);
                    for c in 0..w {
                        let mut acc = 0.0f64;
                        for o in 0..total_keys {
                            let vv = if o < h_cnt {
                                let tok = v_lo + o;
                                hv_v[(tok * kv + kvh) * w + c]
                            } else {
                                let tok = f_lo + (o - h_cnt);
                                v_v[(tok * kv + kvh) * w + c]
                            };
                            acc += exps[o] * f64::from(vv);
                        }
                        let gv = f64::from(g_v[(row * h + qh) * w + c]);
                        let out_v = (acc * inv) / (1.0 + (-gv).exp());
                        expected[(row * h + qh) * w + c] = out_v as f32;
                    }
                }
            }
        }

        let raw = Bias {
            device: &device,
            element: Element::bf16(),
            m,
            kv,
            g,
            w,
            dr,
            re,
            ext: 0,
            spans: 1,
            pad: 0,
            t: t_cap,
            slab: slab_rows,
            scale,
            q: &q_b,
            gate: &g_b,
            key: &k_b,
            value: &v_b,
            bias: &[],
            rq: &rq_b,
            rp: &rp_b,
            sinks: &sk_b,
            visible: &vis,
            fresh: &fr,
            dest: &dst,
            hk: &hk_b,
            hv: &hv_b,
        }
        .execute();
        let got: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect();
        assert_eq!(got.len(), expected.len());
        let mut non_finite = 0usize;
        let mut max_abs = 0.0f64;
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        for (&g_val, &e_val) in got.iter().zip(&expected) {
            if !g_val.is_finite() {
                non_finite += 1;
            }
            let diff = (f64::from(g_val) - f64::from(e_val)).abs();
            max_abs = max_abs.max(diff);
            err_pow += diff * diff;
            let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 128.0);
            step_pow += ulp * ulp;
        }
        let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
        eprintln!(
            "parity {label}: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_bf16_step={rms_ratio:.3}"
        );
        assert_eq!(non_finite, 0, "{label} produced non-finite output");
        assert!(
            max_abs < 0.015,
            "{label} max_abs={max_abs:.6} exceeds 0.015"
        );
        assert!(
            rms_ratio < 2.5,
            "{label} rms_over_bf16_step={rms_ratio:.3} exceeds 2.5"
        );
    }
}
#[test]
fn attention_rel_bias_prefill_metal_adversarial_parity() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let w = 128usize;
    let scale = 1.0f32 / (w as f32).sqrt();

    let gen_bf16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let bits = bf16_bits(v);
            vals.push(f32::from_bits(u32::from(bits) << 16));
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    struct ParityCase {
        label: &'static str,
        kv: usize,
        g: usize,
        m: usize,
        past: usize,
        r_spans: usize,
        dr: usize,
        re: usize,
        ext: usize,
        swa_win: usize,
        ragged: bool,
        slab_rows: u64,
        rb_half_overflow: bool,
    }
    let cases = [
        ParityCase {
            label: "straddling_ragged_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 80,
            r_spans: 2,
            dr: 16,
            re: 48,
            ext: 0,
            swa_win: 0,
            ragged: true,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "nonbias_to_bias_tail_g3",
            kv: 2,
            g: 3,
            m: 71,
            past: 160,
            r_spans: 1,
            dr: 16,
            re: 64,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "swa_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 64,
            r_spans: 1,
            dr: 16,
            re: 64,
            ext: 0,
            swa_win: 64,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "swa_rb_op_clamped_re128",
            kv: 2,
            g: 3,
            m: 96,
            past: 128,
            r_spans: 1,
            dr: 16,
            re: 128,
            ext: 0,
            swa_win: 128,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "rb_op_re32_boundary",
            kv: 2,
            g: 3,
            m: 64,
            past: 96,
            r_spans: 1,
            dr: 16,
            re: 32,
            ext: 0,
            swa_win: 64,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "rb_op_f32_overflow65536",
            kv: 2,
            g: 3,
            m: 32,
            past: 32,
            r_spans: 1,
            dr: 16,
            re: 64,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: true,
        },
        ParityCase {
            label: "no_rb_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 96,
            r_spans: 1,
            dr: 0,
            re: 0,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "no_rb_second_tile_g1",
            kv: 2,
            g: 1,
            m: 64,
            past: 128,
            r_spans: 1,
            dr: 0,
            re: 0,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "precomputed_ext_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 80,
            r_spans: 1,
            dr: 0,
            re: 0,
            ext: 48,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "large_g5_single_tile",
            kv: 1,
            g: 5,
            m: 64,
            past: 96,
            r_spans: 1,
            dr: 16,
            re: 48,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "g1_dual_tile",
            kv: 2,
            g: 1,
            m: 64,
            past: 96,
            r_spans: 1,
            dr: 16,
            re: 48,
            ext: 0,
            swa_win: 0,
            ragged: false,
            slab_rows: 32,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "slab16_boundary_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 80,
            r_spans: 2,
            dr: 16,
            re: 128,
            ext: 0,
            swa_win: 0,
            ragged: true,
            slab_rows: 16,
            rb_half_overflow: false,
        },
        ParityCase {
            label: "fallback_slab8_g3",
            kv: 2,
            g: 3,
            m: 64,
            past: 80,
            r_spans: 2,
            dr: 16,
            re: 128,
            ext: 0,
            swa_win: 0,
            ragged: true,
            slab_rows: 8,
            rb_half_overflow: false,
        },
    ];

    for c in &cases {
        let h = c.kv * c.g;
        let slab_rows = c.slab_rows;
        let t_cap = (c.past + c.m).next_multiple_of(slab_rows as usize);
        let fill_bf16 = |len: usize, val: f32| -> (Vec<f32>, Vec<u8>) {
            let bits = bf16_bits(val);
            let fval = f32::from_bits(u32::from(bits) << 16);
            (vec![fval; len], bits.to_le_bytes().repeat(len))
        };
        let (q_v, q_b) = if c.rb_half_overflow {
            fill_bf16(c.m * h * w, 0.0)
        } else {
            gen_bf16(c.m * h * w, 201, 0.7)
        };
        let (g_v, g_b) = gen_bf16(c.m * h * w, 203, 1.0);
        let (k_v, k_b) = if c.rb_half_overflow {
            fill_bf16(c.m * c.kv * w, 0.0)
        } else {
            gen_bf16(c.m * c.kv * w, 207, 0.7)
        };
        let (v_v, v_b) = gen_bf16(c.m * c.kv * w, 209, 0.7);
        let (rb_v, rb_b) = gen_f32(c.m * h * c.ext, 211, 0.4);
        let (rq_v, rq_b) = if c.rb_half_overflow {
            fill_bf16(c.m * h * c.dr, 64.0)
        } else {
            gen_bf16(c.m * h * c.dr, 213, 0.6)
        };
        let (rp_v, rp_b) = if c.rb_half_overflow {
            fill_bf16(c.re * c.dr, 64.0)
        } else {
            gen_bf16(c.re * c.dr, 227, 0.5)
        };
        let (sk_v, sk_b) = gen_f32(c.m * h, 231, 0.5);
        let (hk_v, hk_b) = if c.rb_half_overflow {
            fill_bf16(c.past * c.kv * w, 0.0)
        } else {
            gen_bf16(c.past * c.kv * w, 237, 0.7)
        };
        let (hv_v, hv_b) = gen_bf16(c.past * c.kv * w, 239, 0.7);

        let mut vis = vec![0i32; c.m * c.r_spans * 2];
        let mut fr = vec![0i32; c.m * 2];
        let mut dst = vec![0i32; c.m];
        for r in 0..c.m {
            if c.ragged {
                // Two disjoint ragged history spans so the same 32-key tile straddles RE=48.
                let s0_lo = (r * 3) % 13;
                let s0_hi = 28 + (r % 9);
                let s1_lo = 42 + (r % 7);
                let s1_hi = c.past - (r % 11);
                vis[(r * c.r_spans + 0) * 2] = s0_lo as i32;
                vis[(r * c.r_spans + 0) * 2 + 1] = s0_hi as i32;
                vis[(r * c.r_spans + 1) * 2] = s1_lo as i32;
                vis[(r * c.r_spans + 1) * 2 + 1] = s1_hi as i32;
                fr[r * 2] = 0;
                fr[r * 2 + 1] = (r + 1) as i32;
            } else {
                let abs_pos = c.past + r;
                let win_lo = if c.swa_win > 0 {
                    abs_pos.saturating_sub(c.swa_win - 1)
                } else {
                    0
                };
                vis[r * 2] = win_lo.min(c.past) as i32;
                vis[r * 2 + 1] = c.past as i32;
                fr[r * 2] = win_lo.saturating_sub(c.past) as i32;
                fr[r * 2 + 1] = (r + 1) as i32;
            }
            dst[r] = (c.past + r) as i32;
        }

        // Exact F32 host reference matching attention.seismic contract.
        let mut expected = vec![0.0f32; c.m * h * w];
        for r in 0..c.m {
            let mut keys_list: Vec<(bool, usize)> = Vec::new();
            for sp in 0..c.r_spans {
                let lo = vis[(r * c.r_spans + sp) * 2];
                let hi = vis[(r * c.r_spans + sp) * 2 + 1];
                if hi > lo && lo >= 0 {
                    for tok in lo..hi {
                        keys_list.push((false, tok as usize));
                    }
                }
            }
            let flo = fr[r * 2];
            let fhi = fr[r * 2 + 1].min(c.m as i32);
            if fhi > flo && flo >= 0 {
                for tok in flo..fhi {
                    keys_list.push((true, tok as usize));
                }
            }
            let total_keys = keys_list.len();
            for qh in 0..h {
                let kvh = qh / c.g;
                let q_off = (r * h + qh) * w;
                let mut scores = Vec::with_capacity(total_keys);
                let mut max_s = f32::NEG_INFINITY;
                for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                    let k_slice = if is_fresh {
                        &k_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    } else {
                        &hk_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    };
                    let mut dot = 0.0f32;
                    for d_i in 0..w {
                        dot += q_v[q_off + d_i] * k_slice[d_i];
                    }
                    let mut s = dot * scale;
                    let dist = total_keys - 1 - ord;
                    if c.dr > 0 && dist < c.re {
                        let rq_off = (r * h + qh) * c.dr;
                        let rp_off = dist * c.dr;
                        let mut rb = 0.0f32;
                        for k_i in 0..c.dr {
                            rb = rq_v[rq_off + k_i].mul_add(rp_v[rp_off + k_i], rb);
                        }
                        s += rb;
                    } else if c.ext > 0 && dist < c.ext {
                        s += rb_v[(r * h + qh) * c.ext + dist];
                    }
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; w];
                for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                    let p = (scores[ord] - max_s).exp();
                    denom += p;
                    let v_slice = if is_fresh {
                        &v_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    } else {
                        &hv_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    };
                    for d_i in 0..w {
                        acc[d_i] += p * v_slice[d_i];
                    }
                }
                let sink = sk_v[r * h + qh];
                let total = denom + (sink - max_s).exp();
                let inv = 1.0 / total.max(1e-30);
                for d_i in 0..w {
                    let gv = g_v[q_off + d_i];
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    expected[q_off + d_i] = acc[d_i] * inv * sig;
                }
            }
        }

        let raw = Bias {
            device: &device,
            element: Element::bf16(),
            m: c.m,
            kv: c.kv,
            g: c.g,
            w,
            dr: c.dr,
            re: c.re,
            ext: c.ext,
            spans: c.r_spans,
            pad: 0,
            t: t_cap,
            slab: slab_rows,
            scale,
            q: &q_b,
            gate: &g_b,
            key: &k_b,
            value: &v_b,
            bias: &rb_b,
            rq: &rq_b,
            rp: &rp_b,
            sinks: &sk_b,
            visible: &vis,
            fresh: &fr,
            dest: &dst,
            hk: &hk_b,
            hv: &hv_b,
        }
        .execute();
        let got: Vec<f32> = raw
            .chunks_exact(2)
            .map(|ch| f32::from_bits(u32::from(u16::from_le_bytes([ch[0], ch[1]])) << 16))
            .collect();
        assert_eq!(got.len(), expected.len());
        let mut non_finite = 0usize;
        let mut max_abs = 0.0f64;
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        for (&g_val, &e_val) in got.iter().zip(&expected) {
            if !g_val.is_finite() {
                non_finite += 1;
            }
            let diff = (f64::from(g_val) - f64::from(e_val)).abs();
            max_abs = max_abs.max(diff);
            err_pow += diff * diff;
            let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 128.0);
            step_pow += ulp * ulp;
        }
        let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
        eprintln!(
            "M4 parity {:<24}: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_bf16_step={rms_ratio:.3}",
            c.label
        );
        assert_eq!(non_finite, 0, "{} produced non-finite output", c.label);
        assert!(
            max_abs < 0.015,
            "{} max_abs={max_abs:.6} exceeds 0.015",
            c.label
        );
        assert!(
            rms_ratio < 2.5,
            "{} rms_over_bf16_step={rms_ratio:.3} exceeds 2.5",
            c.label
        );

        // Verify GQA query heads within each KV group produce distinct outputs.
        if c.g >= 3 {
            let h0 = &got[0..w];
            let h1 = &got[w..2 * w];
            let h2 = &got[2 * w..3 * w];
            let d01: f32 = h0.iter().zip(h1).map(|(a, b)| (a - b).abs()).sum();
            let d12: f32 = h1.iter().zip(h2).map(|(a, b)| (a - b).abs()).sum();
            assert!(
                d01 > 0.05 && d12 > 0.05,
                "{} G=3 heads unexpectedly identical (d01={d01:.4}, d12={d12:.4})",
                c.label
            );
        }
    }
}
#[test]
fn attention_rel_bias_prefill_metal_f16_straddling_parity() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    // IEEE-754 F32 <-> F16 (normal/zero values in [-2, 2]).
    let f32_to_f16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let mant = bits & 0x7fffff;
        if exp < -14 {
            return sign;
        }
        let h_exp = ((exp + 15) as u16) << 10;
        let h_mant = ((mant + 0x1000) >> 13) as u16;
        sign | h_exp.wrapping_add(h_mant)
    };
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f_exp = ((e + 127) as u32) << 23;
            return f32::from_bits(sign | f_exp | ((m & 0x03ff) << 13));
        }
        let f_exp = (u32::from(exp) + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    };
    let gen_f16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let h = f32_to_f16(v);
            vals.push(f16_to_f32(h));
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    let (kv, g, w, m, past, r_spans, dr, re) = (
        2usize, 3usize, 128usize, 64usize, 80usize, 2usize, 16usize, 48usize,
    );
    let h = kv * g;
    let slab_rows = 32u64;
    let scale = 1.0f32 / (w as f32).sqrt();
    let t_cap = (past + m).next_multiple_of(slab_rows as usize);

    // Allocate Q with 8 leading padding rows and slice_leading(8, 8 + m) to test non-zero byte offset.
    let pad_rows = 8usize;
    let (q_all_v, q_all_b) = gen_f16((pad_rows + m) * h * w, 301, 0.7);
    let q_v = &q_all_v[pad_rows * h * w..];
    let (g_v, g_b) = gen_f16(m * h * w, 303, 1.0);
    let (k_v, k_b) = gen_f16(m * kv * w, 307, 0.7);
    let (v_v, v_b) = gen_f16(m * kv * w, 309, 0.7);
    let (rq_v, rq_b) = gen_f16(m * h * dr, 313, 0.6);
    let (rp_v, rp_b) = gen_f16(re * dr, 327, 0.5);
    let (sk_v, sk_b) = gen_f32(m * h, 331, 0.5);
    let (hk_v, hk_b) = gen_f16(past * kv * w, 337, 0.7);
    let (hv_v, hv_b) = gen_f16(past * kv * w, 339, 0.7);

    let mut vis = vec![0i32; m * r_spans * 2];
    let mut fr = vec![0i32; m * 2];
    let mut dst = vec![0i32; m];
    for r in 0..m {
        vis[(r * r_spans + 0) * 2] = ((r * 3) % 13) as i32;
        vis[(r * r_spans + 0) * 2 + 1] = (28 + (r % 9)) as i32;
        vis[(r * r_spans + 1) * 2] = (42 + (r % 7)) as i32;
        vis[(r * r_spans + 1) * 2 + 1] = (past - (r % 11)) as i32;
        fr[r * 2] = 0;
        fr[r * 2 + 1] = (r + 1) as i32;
        dst[r] = (past + r) as i32;
    }

    let mut expected = vec![0.0f32; m * h * w];
    for r in 0..m {
        let mut keys_list: Vec<(bool, usize)> = Vec::new();
        for sp in 0..r_spans {
            let lo = vis[(r * r_spans + sp) * 2];
            let hi = vis[(r * r_spans + sp) * 2 + 1];
            for tok in lo..hi {
                keys_list.push((false, tok as usize));
            }
        }
        for tok in fr[r * 2]..fr[r * 2 + 1] {
            keys_list.push((true, tok as usize));
        }
        let total_keys = keys_list.len();
        for qh in 0..h {
            let kvh = qh / g;
            let q_off = (r * h + qh) * w;
            let mut scores = Vec::with_capacity(total_keys);
            let mut max_s = f32::NEG_INFINITY;
            for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                let k_slice = if is_fresh {
                    &k_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                } else {
                    &hk_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                };
                let mut dot = 0.0f32;
                for d_i in 0..w {
                    dot += q_v[q_off + d_i] * k_slice[d_i];
                }
                let mut s = dot * scale;
                let dist = total_keys - 1 - ord;
                if dist < re {
                    let rq_off = (r * h + qh) * dr;
                    let rp_off = dist * dr;
                    let mut rb = 0.0f32;
                    for k_i in 0..dr {
                        rb = rq_v[rq_off + k_i].mul_add(rp_v[rp_off + k_i], rb);
                    }
                    s += rb;
                }
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut denom = 0.0f32;
            let mut acc = vec![0.0f32; w];
            for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                let p = (scores[ord] - max_s).exp();
                denom += p;
                let v_slice = if is_fresh {
                    &v_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                } else {
                    &hv_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                };
                for d_i in 0..w {
                    acc[d_i] += p * v_slice[d_i];
                }
            }
            let total = denom + (sk_v[r * h + qh] - max_s).exp();
            let inv = 1.0 / total.max(1e-30);
            for d_i in 0..w {
                let gv = g_v[q_off + d_i];
                expected[q_off + d_i] = acc[d_i] * inv / (1.0 + (-gv).exp());
            }
        }
    }

    let raw = Bias {
        device: &device,
        element: Element::f16(),
        m,
        kv,
        g,
        w,
        dr,
        re,
        ext: 0,
        spans: r_spans,
        pad: pad_rows,
        t: t_cap,
        slab: slab_rows,
        scale,
        q: &q_all_b,
        gate: &g_b,
        key: &k_b,
        value: &v_b,
        bias: &[],
        rq: &rq_b,
        rp: &rp_b,
        sinks: &sk_b,
        visible: &vis,
        fresh: &fr,
        dest: &dst,
        hk: &hk_b,
        hv: &hv_b,
    }
    .execute();
    let got: Vec<f32> = raw
        .chunks_exact(2)
        .map(|ch| f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])))
        .collect();
    let mut non_finite = 0usize;
    let mut max_abs = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut step_pow = 0.0f64;
    for (&g_val, &e_val) in got.iter().zip(&expected) {
        if !g_val.is_finite() {
            non_finite += 1;
        }
        let diff = (f64::from(g_val) - f64::from(e_val)).abs();
        max_abs = max_abs.max(diff);
        err_pow += diff * diff;
        let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 1024.0);
        step_pow += ulp * ulp;
    }
    let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
    eprintln!(
        "M4 F16 parity straddling_ragged_g3: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_f16_step={rms_ratio:.3}"
    );
    assert_eq!(
        non_finite, 0,
        "F16 straddling_ragged_g3 produced non-finite output"
    );
    assert!(
        max_abs < 0.004,
        "F16 straddling_ragged_g3 max_abs={max_abs:.6} exceeds 0.004"
    );
    assert!(
        rms_ratio < 3.0,
        "F16 straddling_ragged_g3 rms_over_f16_step={rms_ratio:.3} exceeds 3.0"
    );
}

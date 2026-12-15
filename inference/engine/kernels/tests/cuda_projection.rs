//! CUDA projection, readout and sampling through the compiler-selected programs.
mod projections;
use magnitude_kernels::entries::{dense_up, sample_rows, shape_rows};
use projections::*;
const ROWS: [usize; 8] = [1, 3, 8, 12, 16, 17, 40, 128];

fn dense_expand_matches_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    for m in ROWS {
        dense::expansion(&device, [Some(format); 2], (m, 512, 272), [None; 2], None);
    }
}
fn dense_output_matches_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    for m in ROWS {
        dense::down(&device, Some(format), m, 272, 512, None);
    }
}
fn dense_output_at_partial_block_widths(format: Format) {
    let Some(device) = cuda() else { return };
    for f in format.partial_block_widths() {
        for m in [1, 12, 128] {
            dense::down(&device, Some(format), m, 272, f, None);
        }
    }
}
fn grouped_project_rows_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    for m in ROWS {
        dense::grouped(&device, Some(format), (m, 3, 48, 512), None, DType::F32);
    }
}
fn gemm_row_bands_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let k = format.partial_block_widths().first().copied().unwrap_or(1280);
    for m in [100, 300, 1100] {
        dense::expansion(&device, [Some(format); 2], (m, 512, 272), [None; 2], None);
        dense::down(&device, Some(format), m, 272, k, None);
    }
}
fn head_rows_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    for m in [1, 3, 9, 128] {
        readout::head(&device, Some(format), (m, 272, 512), None, None);
    }
}
fn embedding_rows_decode_table_rows(format: Format) {
    let Some(device) = cuda() else { return };
    for layout in [Layout::Mma16, Layout::Rows16] {
        readout::embedding(&device, Some(format), layout);
    }
}

gguf_format_tests! {
    mma16;
    every:[dense_expand_matches_host_model dense_output_matches_host_model grouped_project_rows_match_host_model gemm_row_bands_match_host_model head_rows_match_host_model];
    partial_block:[dense_output_at_partial_block_widths];
    own_storage:[embedding_rows_decode_table_rows];
}

#[test]
fn cuda_dense_weights_match_host_model() {
    let Some(device) = cuda() else { return };
    for m in ROWS {
        dense::expansion(&device, [None; 2], (m, 512, 320), [None; 2], None);
        dense::down(&device, None, m, 512, 320, None);
    }
}
#[test]
fn cuda_indexed_readout_logits_are_the_full_readout_logits() {
    let Some(device) = cuda() else { return };
    for m in 1..=16 {
        readout::head(&device, Some(Format::Q6K), (m, 272, 512), None, None);
    }
}
#[test]
fn cuda_head_logits_with_softcap_and_second_level_weight_scale() {
    let Some(device) = cuda() else { return };
    for m in [1, 8, 32, 128] {
        readout::head(&device, Some(Format::Q6K), (m, 256, 256), Some(2.), Some(0.5));
    }
}
fn gumbel(value: f32, token: u32, draw: &[u32; 6]) -> f32 {
    if draw[0] != 1 {
        return value;
    }
    let (mut c0, mut c1, mut c2, mut c3) = (token, draw[3], draw[4], draw[5]);
    let (mut k0, mut k1) = (draw[1], draw[2]);
    for _ in 0..10 {
        let p0 = u64::from(3528531795u32) * u64::from(c0);
        let p1 = u64::from(3449720151u32) * u64::from(c2);
        let next0 = (p1 >> 32) as u32 ^ c1 ^ k0;
        let next2 = (p0 >> 32) as u32 ^ c3 ^ k1;
        c0 = next0;
        c1 = p1 as u32;
        c2 = next2;
        c3 = p0 as u32;
        k0 = k0.wrapping_add(2654435769);
        k1 = k1.wrapping_add(3144134277);
    }
    let uniform = ((c0 >> 9) as f32 + 0.5) * 0.00000011920928955078125;
    value - (-uniform.ln()).ln()
}

fn sample_host(logits: &[f32], mask: &[u32], constrained: bool, draw: &[u32; 6]) -> (i32, i32) {
    let mut bad = false;
    let mut best: Option<(f32, usize)> = None;
    for (token, value) in logits.iter().enumerate() {
        bad |= value.is_nan() || *value == f32::INFINITY;
        if (constrained && (mask[token / 32] >> (token % 32)) & 1 == 0) || !value.is_finite() {
            continue;
        }
        let score = gumbel(*value, token as u32, draw);
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, token));
        }
    }
    match (bad, best) {
        (true, _) => (-1, 2),
        (false, None) => (-1, 1),
        (false, Some((_, token))) => (token as i32, 0),
    }
}

#[test]
fn cuda_sample_rows_match_portable_semantics() {
    let Some(device) = cuda() else { return };
    let mut rng = Rng(19);
    let v = 5000usize;
    let words = v.div_ceil(32);
    let m = 5usize;
    let mut logits: Vec<f32> = (0..m * v).map(|_| rng.uniform(-8.0, 8.0)).collect();
    let mut mask: Vec<u32> = (0..m * words).map(|_| rng.next() | rng.next()).collect();
    // Row 2: everything masked (empty); row 3: a NaN (nonfinite source);
    // row 4: ties at the maximum (lowest index wins).
    mask[2 * words..3 * words].fill(0);
    logits[3 * v + 77] = f32::NAN;
    logits[4 * v + 100] = 50.0;
    logits[4 * v + 4000] = 50.0;
    mask[4 * words + 100 / 32] |= 1 << (100 % 32);
    mask[4 * words + 4000 / 32] |= 1 << (4000 % 32);
    let draws: Vec<[u32; 6]> = (0..m)
        .map(|row| [u32::from(row % 2 == 0), rng.next(), rng.next(), 17, row as u32, 0])
        .map(|mut d| {
            if d[4] == 4 {
                d[0] = 0;
            }
            d
        })
        .collect();

    mask[..words].fill(u32::MAX);
    for constrained in [false, true] {
        let expected = (0..m)
            .map(|row| {
                sample_host(
                    &logits[row * v..][..v],
                    &mask[row * words..][..words],
                    constrained,
                    &draws[row],
                )
            })
            .collect::<Vec<_>>();
        let mask = constrained.then(|| u32_tensor(&device, &[m as u64, words as u64], &mask));
        let mut tokens = i32_tensor(&device, &[m as u64], &vec![7; m]);
        let mut status = u32_tensor(&device, &[m as u64], &vec![7; m]);
        let kernel = device
            .prepare_kernel::<sample_rows::Entry>(&sample_rows::Spec {
                has_mask: constrained,
                precision: PrecisionContract::Exact,
            })
            .unwrap();
        let pending = kernel
            .enqueue(&sample_rows::Args {
                logits: &f32_tensor(&device, &[m as u64, v as u64], &logits),
                mask: mask.as_ref(),
                draws: &u32_tensor(&device, &[m as u64, 6], &draws.concat()),
                tokens: &mut tokens,
                status: &mut status,
            }, &Default::default())
            .unwrap();
        check_exact(pending.selections()[0].prepared());
        pending.wait().unwrap();
        let actual = read_i32(&tokens)
            .into_iter()
            .zip(read_u32(&status).into_iter().map(|s| s as i32))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}
fn shape_host(logits: &[f32], params: &[f32; 8], history: &[i32]) -> Vec<f32> {
    let [temperature, top_k, top_p, min_p, repetition, presence, frequency, _] = *params;
    let top_k = top_k as i32;
    let penalized: Vec<f32> = logits
        .iter()
        .enumerate()
        .map(|(token, value)| {
            let count = history.iter().filter(|h| **h == token as i32).count();
            let mut value = *value;
            if count > 0 {
                value = if value < 0.0 {
                    value * repetition
                } else {
                    value / repetition
                };
                value = value - presence - frequency * count as f32;
            }
            value
        })
        .collect();
    if temperature == 0.0 {
        return penalized;
    }
    let tempered: Vec<f32> = penalized.iter().map(|v| v / temperature).collect();
    let mut sorted = tempered.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let topk: Vec<f32> = tempered
        .iter()
        .map(|v| {
            let greater = sorted.partition_point(|s| s > v);
            if top_k > 0 && greater >= top_k as usize {
                f32::NEG_INFINITY
            } else {
                *v
            }
        })
        .collect();
    let maximum = topk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let minp: Vec<f32> = topk
        .iter()
        .map(|v| {
            if min_p > 0.0 && (v - maximum).exp() < min_p {
                f32::NEG_INFINITY
            } else {
                *v
            }
        })
        .collect();
    if top_p >= 1.0 {
        return minp;
    }
    let shifted: Vec<f64> = minp.iter().map(|v| f64::from((v - maximum).exp())).collect();
    let total: f64 = shifted.iter().sum();
    let mut order: Vec<usize> = (0..minp.len()).collect();
    order.sort_by(|a, b| minp[*b].partial_cmp(&minp[*a]).unwrap().then(a.cmp(b)));
    let mut out = minp.clone();
    let mut preceding = 0.0;
    for token in order {
        if preceding / total >= f64::from(top_p) {
            out[token] = f32::NEG_INFINITY;
        }
        preceding += shifted[token];
    }
    out
}

#[test]
fn cuda_shape_rows_match_portable_semantics() {
    let Some(device) = cuda() else { return };
    let mut rng = Rng(23);
    let (v, hn) = (3000usize, 16usize);
    let rows: Vec<[f32; 8]> = vec![
        [0.0, 0.0, 1.0, 0.0, 1.3, 0.2, 0.1, 0.0],   // greedy: penalties only
        [0.7, 40.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],  // top-k
        [1.0, 0.0, 0.9, 0.0, 1.1, 0.0, 0.05, 0.0],  // top-p
        [0.8, 0.0, 1.0, 0.05, 1.0, 0.0, 0.0, 0.0],  // min-p
        [0.6, 64.0, 0.8, 0.02, 1.2, 0.3, 0.1, 0.0], // everything
    ];
    let sx = rows.len();
    let mut logits: Vec<f32> = (0..sx * v).map(|_| rng.uniform(-6.0, 6.0)).collect();
    // Ties at the top-k boundary region.
    for row in 0..sx {
        for token in [5usize, 6, 7, 2999] {
            logits[row * v + token] = 5.5;
        }
    }
    let history: Vec<i32> = (0..sx * hn)
        .map(|i| {
            if i % 7 == 0 {
                -1
            } else {
                (rng.next() % v as u32) as i32
            }
        })
        .collect();
    let params_tensor = f32_tensor(&device, &[sx as u64, 8], &rows.concat());
    let history_tensor = i32_tensor(&device, &[sx as u64, hn as u64], &history);

    let mut shaped = f32_tensor(&device, &[sx as u64, v as u64], &logits);
    let kernel = device
        .prepare_kernel::<shape_rows::Entry>(&shape_rows::Spec {
            has_mask: false,
            precision: PrecisionContract::Exact,
        })
        .unwrap();
    let pending = kernel
        .enqueue(&shape_rows::Args {
            logits: &mut shaped,
            mask: None,
            params: &params_tensor,
            history: CertifiedTensor::host(&history_tensor),
        }, &Default::default())
        .unwrap();
    check_exact(pending.selections()[0].prepared());
    pending.wait().unwrap();
    let actual = read_f32(&shaped);
    for (row, params) in rows.iter().enumerate() {
        let expected = shape_host(&logits[row * v..][..v], params, &history[row * hn..][..hn]);
        for (token, &v0) in expected.iter().enumerate() {
            assert_eq!(
                actual[row * v + token].to_bits(),
                v0.to_bits(),
                "row {row} token {token}"
            );
        }
    }
}

#[test]
fn cuda_q3k_mixed_segmented_parity() {
    let Some(device) = cuda() else { return };
    let q3 = Some(Format::rounded(magnitude_ggml::Encoding::Q3K));
    dense::down(&device, q3, 70, 256, 256, None);
    blocks::recurrent(&device, 70, [q3, Some(Format::Q4K), None, None], 6401);
}

#[test]
fn project_rows_wide_k_40960_ergo_dspark_parity() {
    let Some(device) = cuda() else { return };
    let (n, k) = (8192usize, 40960usize);
    let mut rng = Rng(53);
    // Build BF16 weight [N, K] with deterministic low-magnitude values so sums
    // stay well-conditioned at K = 40960 without overflow.
    let weight_f32: Vec<f32> = (0..n * k)
        .map(|i| {
            // Fast deterministic LCG-like hash rounded to BF16 to keep host setup brisk.
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
            bf16_round((u - 0.5) * 0.02)
        })
        .collect();
    let weight_tensor = bf16_tensor(&device, &[1, n as u64, k as u64], &weight_f32);
    let max_m = 65usize;
    let src_all: Vec<f32> = (0..max_m * k)
        .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
        .collect();

    // Spot-check reference rows/columns in F64 (check a denser sample for M=1,2).
    let ref_row_cols = |row: usize, cols: &[usize]| -> Vec<f64> {
        let x = &src_all[row * k..(row + 1) * k];
        cols.iter()
            .map(|&col| {
                let w = &weight_f32[col * k..(col + 1) * k];
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (x[j] as f64) * (w[j] as f64);
                }
                acc
            })
            .collect()
    };

    let mut m1_out: Option<Vec<f32>> = None;
    for m in [1usize, 2, 8, 17, 65] {
        let source = bf16_tensor(&device, &[m as u64, 1, k as u64], &src_all[..m * k]);
        let got = dense::project(
            &device,
            &source,
            &weight_tensor,
            None,
            DType::BF16,
            m,
            1,
            n,
            PrecisionContract::Exact,
        );
        assert_eq!(got.len(), m * n);
        if m == 1 {
            m1_out = Some(got.clone());
        } else if m == 2 {
            assert_eq!(
                &got[..n],
                m1_out.as_deref().unwrap(),
                "project_rows K=40960 M=1 must be bit-identical to row 0 of M=2"
            );
        }

        let check_cols: Vec<usize> = if m <= 2 {
            (0..n).step_by(32).collect()
        } else {
            (0..n).step_by(128).collect()
        };
        let check_rows: Vec<usize> = if m <= 2 {
            (0..m).collect()
        } else {
            vec![0, m / 2, m - 1]
        };
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        for row in check_rows {
            let expected = ref_row_cols(row, &check_cols);
            for (&col, &exp) in check_cols.iter().zip(expected.iter()) {
                let actual = got[row * n + col] as f64;
                assert!(actual.is_finite(), "non-finite output at M={m} ({row},{col})");
                let diff = (actual - exp).abs();
                err_sq += diff * diff;
                ref_sq += exp * exp;
                if diff > max_abs {
                    max_abs = diff;
                }
            }
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
        assert!(
            rel_l2 < 1e-2 && max_abs < 0.05,
            "project_rows K={k} N={n} M={m} parity failed: rel_l2={rel_l2:.6}, max_abs={max_abs:.6}"
        );
    }
}
#[test]
fn wide_k_40960_rms_and_packed_zero_smem_parity() {
    let Some(device) = cuda() else { return };
    let (k, n) = (40960usize, 128usize);
    let hidden = pattern(2 * k, 530, 1.);
    let norm = f32_tensor(&device, &[k as u64], &pattern(k, 535, 1.));
    let up = bf16_tensor(&device, &[n as u64, k as u64], &pattern(n * k, 544, 0.02));
    let packed = Weight::new(&device, Some(Format::Q4K), &[1, n as u64, k as u64], 847);
    let run = |m: usize| {
        let mut out = poison(&device, DType::BF16, &[m as u64, n as u64]);
        let kernel = device
            .prepare_kernel_with_regime::<dense_up::Entry>(
                &dense_up::Spec {
                    act: dense_up::UnaryActivation::Silu,
                    a: Element::bf16(),
                    nw: Element::f32(),
                    uw: Element::bf16(),
                    has_norm: true,
                    has_up_scale: false,
                    precision: PrecisionContract::Exact,
                },
                regime(m),
            )
            .unwrap();
        let pending = kernel
            .enqueue(&dense_up::Args {
                residual: &f32_tensor(&device, &[m as u64, k as u64], &hidden[..m * k]),
                norm: Some(&norm),
                up_weight: &up,
                out_rows: CertifiedTensor::host(&u32_tensor(
                    &device,
                    &[m as u64],
                    &(0..m as u32).collect::<Vec<_>>(),
                )),
                up_scale: None,
                eps: EPSILON,
                out: &mut out,
            }, &Default::default())
            .unwrap();
        check_exact(pending.selections()[0].prepared());
        if m == 1 {
            assert!(pending.selections()[0].prepared()
                .lowered_kernels()
                .iter()
                .all(|k| k.dynamic_smem_bytes == 0));
        }
        pending.wait().unwrap();
        let source = bf16_tensor(&device, &[m as u64, 1, k as u64], &hidden[..m * k]);
        [
            read_bf16(&out),
            dense::project(
                &device,
                &source,
                &packed.tensor,
                None,
                DType::BF16,
                m,
                1,
                n,
                PrecisionContract::Exact,
            ),
        ]
    };
    for (one, two) in run(1).into_iter().zip(run(2)) {
        assert!(one.iter().all(|v| v.is_finite()));
        assert_eq!(one, &two[..n]);
    }
}
#[test]
fn p12_llama3_m25_prefill_mma16_parity() {
    let Some(device) = cuda() else { return };
    let (q4, q6) = (Some(Format::Q4K), Some(Format::Q6K));
    dense::expansion(&device, [q4, q4], (25, 512, 1024), [None; 2], None);
    dense::down(&device, q6, 25, 512, 1024, None);
    blocks::attention(
        &device,
        25,
        512,
        [
            Some((q4, 512)),
            None,
            Some((q4, 128)),
            Some((q6, 128)),
            None,
            None,
        ],
        false,
        false,
    );
    blocks::output(&device, q4, (25, 512, 4, 128), None, false);
}

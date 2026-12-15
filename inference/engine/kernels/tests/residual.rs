//! Residual row ops (`residual.seismic`): the portable bodies define the
//! contract; native implementations are checked against them on the host's
//! GPU backend and on the CPU, at the catalog's real row widths.

#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/tensors.rs"]
mod tensors;
use evaluate::{activation, f32_arg, portable, unsigned, zeros};
use magnitude_kernels::entries::{
    gated_post_norm_residual, moe_tail, per_layer_inputs, post_norm_residual,
};
use seismic::{PrecisionContract, Tensor, kernel::CertifiedTensor};
use seismic_lang::types::DType;
use tensors::{element, pattern, read_f32, stored, tensor, u32_tensor};

fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

/// Every value within `tolerance` of the portable value, relative to the
/// magnitude of the terms it sums (`terms[i]`): the row ops' square sums
/// reassociate, and their additions cancel.
fn assert_within_terms(
    name: &str,
    actual: &[f32],
    expected: &[f64],
    terms: &[f64],
    tolerance: f64,
) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, ((actual, expected), terms)) in actual.iter().zip(expected).zip(terms).enumerate() {
        let error = (f64::from(*actual) - expected).abs();
        assert!(
            error <= tolerance * terms.max(1e-30),
            "{name}[{index}]: native {actual}, portable {expected} (terms {terms})"
        );
    }
}

/// `1 / sqrt(mean(x^2) + epsilon)` in F64.
fn inverse(x: &[f32], epsilon: f32) -> f64 {
    let squares = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>();
    1.0 / (squares / x.len() as f64 + f64::from(epsilon)).sqrt()
}

/// Output rows gathered from the residual in a scrambled order.
fn out_rows(rows: usize, outputs: usize) -> Vec<i32> {
    (0..outputs).map(|o| ((o * 7 + 3) % rows) as i32).collect()
}

// Gemma 4 E2B / 26B / 31B and Muse Glimmer model widths.
const WIDTHS: [usize; 4] = [1536, 2816, 5376, 6656];

#[test]
fn compiled_post_norm_residual_matches_portable_body() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (width, (rows, outputs), norm_dtype) in [
            (WIDTHS[0], (1, 1), DType::F32),
            (WIDTHS[1], (9, 5), DType::BF16),
            (WIDTHS[2], (16, 16), DType::F32),
            (WIDTHS[3], (40, 17), DType::F32),
        ] {
            let residual = pattern(rows * width, 3, 40.0);
            // Projection outputs of O(100) with a few large channels.
            let mut projected = pattern(outputs * width, 5, 120.0);
            projected[width / 3] = 3.0e4;
            let norm = stored(norm_dtype, &pattern(width, 7, 2.0));
            let selected = out_rows(rows, outputs);
            for (epsilon, scale) in [(1e-8f32, 1.0f32), (1e-6, 0.0209)] {
                let spec = post_norm_residual::Spec {
                    nw: element(norm_dtype),
                    precision: PrecisionContract::Exact,
                };
                let expected = evaluate::read_floats(
                    &portable::<post_norm_residual::Entry>(
                        &spec,
                        &[("M", rows), ("O", outputs), ("D", width)],
                        vec![
                            (
                                "residual",
                                activation(element(DType::F32), [rows, width], &residual),
                            ),
                            (
                                "projected",
                                activation(element(DType::F32), [outputs, width], &projected),
                            ),
                            ("norm", activation(element(norm_dtype), [width], &norm)),
                            ("out_rows", unsigned([outputs], &selected)),
                            ("eps", f32_arg(epsilon)),
                            ("scale", f32_arg(scale)),
                            ("out", zeros(DType::F32, [outputs, width])),
                        ],
                        &["out"],
                    )["out"],
                )
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
                let shape = [outputs as u64, width as u64];
                let mut out = Tensor::zeros(&charges, seismic::Element::f32(), &shape).unwrap();
                device
                    .prepare_kernel::<post_norm_residual::Entry>(&spec)
                    .unwrap()
                    .dispatch_in_place(&post_norm_residual::Args {
                        residual: &tensor(
                            &device,
                            DType::F32,
                            &[rows as u64, width as u64],
                            &residual,
                        ),
                        projected: &tensor(
                            &device,
                            DType::F32,
                            &[outputs as u64, width as u64],
                            &projected,
                        ),
                        norm: &tensor(&device, norm_dtype, &[width as u64], &norm),
                        out_rows: CertifiedTensor::host(&u32_tensor(
                            &device,
                            &[outputs as u64],
                            &selected.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                        )),
                        eps: epsilon,
                        scale,
                        out: &mut out,
                    })
                    .unwrap();
                let inverses = projected
                    .chunks_exact(width)
                    .map(|row| inverse(row, epsilon))
                    .collect::<Vec<_>>();
                let terms = (0..outputs * width)
                    .map(|flat| {
                        let (o, i) = (flat / width, flat % width);
                        let normalized = f64::from(projected[flat]).abs()
                            * inverses[o]
                            * f64::from(norm[i]).abs();
                        f64::from(scale)
                            * (f64::from(residual[selected[o] as usize * width + i]).abs()
                                + normalized)
                    })
                    .collect::<Vec<_>>();
                assert_within_terms(
                    &format!(
                        "{:?} post_norm_residual D {width} O {outputs} eps {epsilon}",
                        device.backend()
                    ),
                    &read_f32(&out),
                    &expected,
                    &terms,
                    4e-6,
                );
            }
        }
    }
}

#[test]
fn compiled_moe_tail_matches_portable_body() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        // Gemma 4 26B-A4B (D 2816), and a wider row.
        for (width, rows) in [(2816usize, 1usize), (2816, 9), (2816, 40), (5376, 3)] {
            let residual = pattern(rows * width, 11, 30.0);
            let dense = pattern(rows * width, 13, 200.0);
            let routed = pattern(rows * width, 17, 5.0);
            // Post-norm weights of the real model range up to O(100).
            let dense_norm = pattern(width, 19, 135.0);
            let routed_norm = pattern(width, 23, 2.4);
            let norm = pattern(width, 29, 30.0);
            let spec = moe_tail::Spec {
                nw: element(DType::F32),
                precision: PrecisionContract::Exact,
            };
            let expected = evaluate::read_floats(
                &portable::<moe_tail::Entry>(
                    &spec,
                    &[("M", rows), ("D", width)],
                    vec![
                        (
                            "residual",
                            activation(element(DType::F32), [rows, width], &residual),
                        ),
                        (
                            "dense",
                            activation(element(DType::F32), [rows, width], &dense),
                        ),
                        (
                            "routed",
                            activation(element(DType::F32), [rows, width], &routed),
                        ),
                        (
                            "dense_norm",
                            activation(element(DType::F32), [width], &dense_norm),
                        ),
                        (
                            "routed_norm",
                            activation(element(DType::F32), [width], &routed_norm),
                        ),
                        ("norm", activation(element(DType::F32), [width], &norm)),
                        ("eps", f32_arg(1e-6)),
                        ("scale", f32_arg(0.0986)),
                        ("out", zeros(DType::F32, [rows, width])),
                    ],
                    &["out"],
                )["out"],
            )
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
            let shape = [rows as u64, width as u64];
            let mut out = Tensor::zeros(&charges, seismic::Element::f32(), &shape).unwrap();
            device
                .prepare_kernel::<moe_tail::Entry>(&spec)
                .unwrap()
                .dispatch_in_place(&moe_tail::Args {
                    residual: &tensor(&device, DType::F32, &shape, &residual),
                    dense: &tensor(&device, DType::F32, &shape, &dense),
                    routed: &tensor(&device, DType::F32, &shape, &routed),
                    dense_norm: &tensor(&device, DType::F32, &[width as u64], &dense_norm),
                    routed_norm: &tensor(&device, DType::F32, &[width as u64], &routed_norm),
                    norm: &tensor(&device, DType::F32, &[width as u64], &norm),
                    eps: 1e-6,
                    scale: 0.0986,
                    out: &mut out,
                })
                .unwrap();
            // The combined row's terms bound its error; its norm scales it.
            let mut terms = Vec::with_capacity(rows * width);
            for m in 0..rows {
                let (d, r) = (
                    &dense[m * width..(m + 1) * width],
                    &routed[m * width..(m + 1) * width],
                );
                let (di, ri) = (inverse(d, 1e-6), inverse(r, 1e-6));
                let combined = (0..width)
                    .map(|j| {
                        (f64::from(d[j]) * di * f64::from(dense_norm[j])
                            + f64::from(r[j]) * ri * f64::from(routed_norm[j]))
                            as f32
                    })
                    .collect::<Vec<_>>();
                let fi = inverse(&combined, 1e-6);
                for i in 0..width {
                    let spread = f64::from(d[i]).abs() * di * f64::from(dense_norm[i]).abs()
                        + f64::from(r[i]).abs() * ri * f64::from(routed_norm[i]).abs();
                    let normalized = spread * fi * f64::from(norm[i]).abs();
                    terms.push(0.0986 * (f64::from(residual[m * width + i]).abs() + normalized));
                }
            }
            assert_within_terms(
                &format!("{:?} moe_tail D {width} M {rows}", device.backend()),
                &read_f32(&out),
                &expected,
                &terms,
                8e-6,
            );
        }
    }
}

#[test]
fn compiled_per_layer_inputs_match_portable_body() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        // Gemma 4 E2B (35 layers) and E4B (42 layers), P = 256; the table rows
        // as F32 and as BF16.
        for (layers, rows, table) in [
            (35usize, 1usize, DType::F32),
            (35, 5, DType::BF16),
            (42, 17, DType::F32),
        ] {
            let chunk = 256usize;
            let width = layers * chunk;
            let gathered = stored(table, &pattern(rows * width, 31, 0.1));
            let projected = pattern(rows * width, 37, 40.0);
            let norm = pattern(chunk, 41, 1.5);
            let (epsilon, gathered_scale, projected_scale, scale) = (
                1e-6f32,
                16.0f32,
                1.0 / 1536f32.sqrt(),
                std::f32::consts::FRAC_1_SQRT_2,
            );
            let spec = per_layer_inputs::Spec {
                tw: element(table),
                nw: element(DType::F32),
                precision: PrecisionContract::Exact,
            };
            let expected = evaluate::read_floats(
                &portable::<per_layer_inputs::Entry>(
                    &spec,
                    &[("M", rows), ("L", layers), ("P", chunk)],
                    vec![
                        (
                            "gathered",
                            activation(element(table), [rows, layers, chunk], &gathered),
                        ),
                        (
                            "projected",
                            activation(element(DType::F32), [rows, layers, chunk], &projected),
                        ),
                        ("norm", activation(element(DType::F32), [chunk], &norm)),
                        ("eps", f32_arg(epsilon)),
                        ("gathered_scale", f32_arg(gathered_scale)),
                        ("projected_scale", f32_arg(projected_scale)),
                        ("scale", f32_arg(scale)),
                        ("out", zeros(DType::F32, [rows, layers, chunk])),
                    ],
                    &["out"],
                )["out"],
            )
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
            let shape = [rows as u64, layers as u64, chunk as u64];
            let mut out = Tensor::zeros(&charges, seismic::Element::f32(), &shape).unwrap();
            device
                .prepare_kernel::<per_layer_inputs::Entry>(&spec)
                .unwrap()
                .dispatch_in_place(&per_layer_inputs::Args {
                    gathered: &tensor(&device, table, &shape, &gathered),
                    projected: &tensor(&device, DType::F32, &shape, &projected),
                    norm: &tensor(&device, DType::F32, &[chunk as u64], &norm),
                    eps: epsilon,
                    gathered_scale,
                    projected_scale,
                    scale,
                    out: &mut out,
                })
                .unwrap();
            let scaled = projected
                .iter()
                .map(|v| v * projected_scale)
                .collect::<Vec<_>>();
            let inverses = scaled
                .chunks_exact(chunk)
                .map(|p| inverse(p, epsilon))
                .collect::<Vec<_>>();
            let terms = (0..rows * width)
                .map(|flat| {
                    let normalized = f64::from(scaled[flat]).abs()
                        * inverses[flat / chunk]
                        * f64::from(norm[flat % chunk]).abs();
                    f64::from(scale)
                        * (normalized + f64::from(gathered[flat]).abs() * f64::from(gathered_scale))
                })
                .collect::<Vec<_>>();
            assert_within_terms(
                &format!(
                    "{:?} per_layer_inputs L {layers} M {rows} {table:?}",
                    device.backend()
                ),
                &read_f32(&out),
                &expected,
                &terms,
                4e-6,
            );
        }
    }
}

#[test]
fn compiled_gated_post_norm_residual_matches_portable_body() {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (width, (rows, outputs), norm_dtype, gate_dtype) in [
            (WIDTHS[0], (1, 1), DType::F32, DType::F32),
            (WIDTHS[1], (9, 5), DType::BF16, DType::BF16),
            (WIDTHS[2], (16, 16), DType::F32, DType::BF16),
            // Exceeds 8192 register-cache threshold (uncached path) + tail elements.
            (8453, (7, 4), DType::F32, DType::F32),
        ] {
            let residual = pattern(rows * width, 43, 40.0);
            let mut projected = pattern(outputs * width, 47, 120.0);
            projected[width / 3] = 3.0e4;
            let norm = stored(norm_dtype, &pattern(width, 53, 2.0));
            // Precomputed per-channel residual gate values, including boundary 0 and 1.
            let mut gate_raw = pattern(width, 59, 1.0);
            gate_raw[0] = 0.0;
            gate_raw[1] = 1.0;
            let gate = stored(gate_dtype, &gate_raw);
            let selected = out_rows(rows, outputs);
            let epsilon = 1e-6f32;
            let spec = gated_post_norm_residual::Spec {
                nw: element(norm_dtype),
                gw: element(gate_dtype),
                precision: PrecisionContract::Exact,
            };
            let expected = evaluate::read_floats(
                &portable::<gated_post_norm_residual::Entry>(
                    &spec,
                    &[("M", rows), ("O", outputs), ("D", width)],
                    vec![
                        (
                            "residual",
                            activation(element(DType::F32), [rows, width], &residual),
                        ),
                        (
                            "projected",
                            activation(element(DType::F32), [outputs, width], &projected),
                        ),
                        ("norm", activation(element(norm_dtype), [width], &norm)),
                        ("gate", activation(element(gate_dtype), [width], &gate)),
                        ("out_rows", unsigned([outputs], &selected)),
                        ("eps", f32_arg(epsilon)),
                        ("out", zeros(DType::F32, [outputs, width])),
                    ],
                    &["out"],
                )["out"],
            )
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
            let shape = [outputs as u64, width as u64];
            let mut out = Tensor::zeros(&charges, seismic::Element::f32(), &shape).unwrap();
            device
                .prepare_kernel::<gated_post_norm_residual::Entry>(&spec)
                .unwrap()
                .dispatch_in_place(&gated_post_norm_residual::Args {
                    residual: &tensor(&device, DType::F32, &[rows as u64, width as u64], &residual),
                    projected: &tensor(
                        &device,
                        DType::F32,
                        &[outputs as u64, width as u64],
                        &projected,
                    ),
                    norm: &tensor(&device, norm_dtype, &[width as u64], &norm),
                    gate: &tensor(&device, gate_dtype, &[width as u64], &gate),
                    out_rows: CertifiedTensor::host(&u32_tensor(
                        &device,
                        &[outputs as u64],
                        &selected.iter().map(|&v| v as u32).collect::<Vec<_>>(),
                    )),
                    eps: epsilon,
                    out: &mut out,
                })
                .unwrap();
            let inverses = projected
                .chunks_exact(width)
                .map(|row| inverse(row, epsilon))
                .collect::<Vec<_>>();
            let terms = (0..outputs * width)
                .map(|flat| {
                    let (o, i) = (flat / width, flat % width);
                    let normalized =
                        f64::from(projected[flat]).abs() * inverses[o] * f64::from(norm[i]).abs();
                    f64::from(residual[selected[o] as usize * width + i]).abs()
                        * f64::from(gate[i]).abs()
                        + normalized
                })
                .collect::<Vec<_>>();
            assert_within_terms(
                &format!(
                    "{:?} gated_post_norm_residual D {width} O {outputs} NW {norm_dtype:?} GW {gate_dtype:?}",
                    device.backend()
                ),
                &read_f32(&out),
                &expected,
                &terms,
                4e-6,
            );
        }
    }
}

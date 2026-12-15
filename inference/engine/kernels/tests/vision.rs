//! The vision tower entries (`vision_*` in vision.seismic) on the host's
//! accelerator (Metal on macOS, else CUDA; `SEISMIC_TEST_BACKEND=vulkan`
//! selects Vulkan) and on the CPU, checked against their portable bodies run
//! by the Seismic interpreter at small shapes. Weights are f16, bias and norm
//! vectors f32 (a projector file's elements, kept resident as stored); the
//! activation is f16 and the residual stream is f32. Compare device results
//! to the checked program interpreted with the same logical shapes and operands.

mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
mod random;

use random::Rng;

use evaluate::{f32_arg, portable, read_floats, zeros};
use magnitude_kernels::entries::{
    vision_attention, vision_clamp, vision_frame, vision_gated_convolution, vision_linear,
    vision_norm, vision_patch_stem, vision_pool, vision_position,
};
use seismic::{Device, Element, PrecisionContract, Tensor, kernel::CertifiedTensor};
use seismic_lang::{registry, types::DType};
use seismic_loop_ir::InterpArg;

// ---------------------------------------------------------------------------
// Host values.

use registry::f16_to_f32;

impl Rng {
    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.symmetric() * scale).collect()
    }
}

/// A host tensor: its element (F32, F16, BF16 or I32), shape and logical
/// values (exact in the element).
struct Host {
    dtype: DType,
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl Host {
    fn new(dtype: DType, shape: &[usize], values: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let values = values
            .into_iter()
            .map(|value| match dtype {
                DType::F16 => f16_to_f32(registry::f16_bits(value)),
                DType::BF16 => registry::bf16_round(value),
                _ => value,
            })
            .collect();
        Self {
            dtype,
            shape: shape.to_vec(),
            values,
        }
    }
    fn random(dtype: DType, shape: &[usize], scale: f32, rng: &mut Rng) -> Self {
        let values = rng.values(shape.iter().product(), scale);
        Self::new(dtype, shape, values)
    }
    fn ints(shape: &[usize], values: impl IntoIterator<Item = usize>) -> Self {
        Self::new(
            DType::U32,
            shape,
            values.into_iter().map(|v| v as f32).collect(),
        )
    }
    /// An optional operand of `count` rows (0 or 1) of `row` shape.
    fn rows(
        dtype: DType,
        count: usize,
        row: &[usize],
        scale: f32,
        offset: f32,
        rng: &mut Rng,
    ) -> Self {
        let shape = std::iter::once(count)
            .chain(row.iter().copied())
            .collect::<Vec<_>>();
        let values = rng
            .values(shape.iter().product(), scale)
            .into_iter()
            .map(|value| value + offset)
            .collect();
        let mut host = Self::new(dtype, &shape, values);
        if count == 1 {
            host.shape = row.to_vec();
        }
        host
    }
    fn element(&self) -> Element {
        Element::dense(self.dtype)
    }
    fn tensor(&self, device: &Device) -> Tensor {
        let bytes = self
            .values
            .iter()
            .flat_map(|value| match self.dtype {
                DType::F16 => registry::f16_bits(*value).to_le_bytes().to_vec(),
                // Exact: the value is already BF16's (`Host::new`).
                DType::BF16 => ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
                DType::F32 => value.to_le_bytes().to_vec(),
                DType::I32 | DType::U32 | DType::U64 => (*value as i32).to_le_bytes().to_vec(),
                other => panic!("unsupported host dtype {other:?}"),
            })
            .collect::<Vec<_>>();
        let shape = self
            .shape
            .iter()
            .map(|extent| *extent as u64)
            .collect::<Vec<_>>();
        Tensor::from_host(
            &seismic::Charges::tally(device),
            Element::dense(self.dtype),
            &shape,
            &bytes,
        )
        .unwrap()
    }
    fn oracle(&self) -> InterpArg {
        let as_words = || self.values.iter().map(|&v| v as i32).collect::<Vec<_>>();
        match self.dtype {
            DType::I32 => evaluate::signed(self.shape.clone(), &as_words()),
            DType::U32 => evaluate::unsigned(self.shape.clone(), &as_words()),
            DType::U64 => evaluate::ranges(self.shape.clone(), &as_words()),
            _ => evaluate::activation(self.element(), self.shape.clone(), &self.values),
        }
    }
}

/// The values of an f32, f16, or bf16 result.
fn read_values(tensor: &Tensor) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    if tensor.element() == Element::f16() {
        bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect()
    } else if tensor.element() == Element::bf16() {
        bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
            .collect()
    } else {
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

macro_rules! activation {
    ($entry:ident,$code:expr) => {{
        use $entry::VisionActivation::*;
        match $code {
            0 => None,
            1 => GeluTanh,
            2 => GeluErf,
            3 => QuickGelu,
            4 => ReluSq,
            5 => Silu,
            _ => unreachable!(),
        }
    }};
}
/// Error of `actual` against `expected` relative to the RMS of `expected`:
/// the maximum and the mean must stay within the bounds.
fn relative_error(label: &str, actual: &[f32], expected: &[f32], maximum: f32, mean: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: result length");
    let rms = (expected.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / expected.len() as f64)
        .sqrt();
    let errors = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| f64::from((a - e).abs()) / rms)
        .collect::<Vec<_>>();
    let worst = errors.iter().copied().fold(0.0, f64::max);
    let average = errors.iter().sum::<f64>() / errors.len() as f64;
    eprintln!("{label}: rms {rms:.4}, max error {worst:.2e} rms, mean {average:.2e} rms");
    assert!(
        actual.iter().all(|value| value.is_finite()),
        "{label}: non-finite result"
    );
    assert!(
        worst <= f64::from(maximum) && average <= f64::from(mean),
        "{label}: max {worst:.2e} (bound {maximum:.0e}), mean {average:.2e} (bound {mean:.0e})"
    );
}

/// The host's accelerator (Metal on macOS, else CUDA) and the CPU; a
/// requested backend (Vulkan or the CPU among them) alone
/// ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    let accelerator = if cfg!(target_os = "macos") {
        Metal
    } else {
        Cuda
    };
    seismic_native_tests::first_and_cpu(&[accelerator], &[Metal, Cuda, Vulkan, Cpu])
}

fn is_cpu(device: &Device) -> bool {
    device.backend() == seismic::BackendName::Cpu
}

// Both precision requests share the same oracle. The compiler selects the legal schedule.
fn precisions(device: &Device) -> impl Iterator<Item = PrecisionContract> {
    std::iter::once(PrecisionContract::Exact)
        .chain(is_cpu(device).then(PrecisionContract::default_fidelity_margin))
}
fn assert_relative_norm(label: &str, actual: &[f32], expected: &[f32]) {
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).powi(2))
        .sum::<f32>();
    let scale = expected.iter().map(|e| e.powi(2)).sum::<f32>();
    assert!(
        error <= 0.05f32.powi(2) * scale,
        "{label}: relative error {}",
        (error / scale).sqrt()
    );
}

const EPSILON: f32 = 1e-6;

// ---------------------------------------------------------------------------
// Tests.

/// The two-frame biased stem (the Qwen form), single-frame unbiased ones
/// with F32 weights (Gemma 4's 16-pixel patches, Muse Glimmer's 14-pixel
/// ones, whose depth 588 is no whole GEMM step), the two-frame unbiased
/// stem without a position table (LFM3-VL), and the two-frame biased
/// 14-pixel stem with BF16 weights (GLM-5.3 Flash), whose 16-bit rows of
/// 588 leave 16-byte alignment past the first, at a width of two of CUDA's
/// 128-column tiles.
#[test]
fn patch_stem_matches_its_portable_body() {
    let (rows, channels, table_rows) = (5usize, 3usize, 49usize);
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (frames, biased, patch, weights, positioned, hidden) in [
            (2usize, true, 16usize, DType::F16, true, 64usize),
            (1, false, 16, DType::F32, true, 64),
            (1, false, 14, DType::F32, true, 64),
            (2, false, 16, DType::F16, false, 64),
            (2, true, 14, DType::BF16, true, 256),
        ] {
            let (s, nb, nt) = (frames - 1, usize::from(biased), usize::from(positioned));
            let table_rows = table_rows * nt;
            let mut rng = Rng::new(21);
            let pixels = Host::random(
                DType::F32,
                &[rows, channels, frames, patch, patch],
                1.0,
                &mut rng,
            );
            let frame = Host::random(weights, &[hidden, channels, patch, patch], 0.05, &mut rng);
            let next = Host::random(
                weights,
                &[s, hidden, channels, patch, patch],
                0.05,
                &mut rng,
            );
            let bias = Host::rows(DType::F32, nb, &[hidden], 0.1, 0.0, &mut rng);
            let table = Host::random(DType::F32, &[table_rows, hidden], 0.5, &mut rng);
            let indices = Host::ints(
                &[rows * nt, 4],
                (0..nt * rows * 4).map(|i| i * 5 % table_rows.max(1)),
            );
            let coefficients = Host::new(
                DType::F32,
                &[rows * nt, 4],
                (0..nt * rows * 4).map(|_| rng.fraction()).collect(),
            );
            let spec = vision_patch_stem::Spec {
                w0: frame.element(),
                w1: next.element(),
                b: bias.element(),
                pe: table.element(),
                has_next_frame_weight: s > 0,
                has_bias: biased,
                has_table: positioned,
                has_indices: positioned,
                has_coefficients: positioned,
                precision: PrecisionContract::Exact,
            };
            let dims = [
                ("M", rows),
                ("C", channels),
                ("S", s),
                ("P", patch),
                ("H", hidden),
                ("L", table_rows),
            ];
            let mut inputs = vec![
                ("pixels", pixels.oracle()),
                ("frame_weight", frame.oracle()),
                ("out", zeros(DType::F32, [rows, hidden])),
            ];
            if s > 0 {
                inputs.push(("next_frame_weight", next.oracle()));
            }
            if biased {
                inputs.push(("bias", bias.oracle()));
            }
            if positioned {
                inputs.push(("table", table.oracle()));
            }
            if positioned {
                inputs.push(("indices", indices.oracle()));
            }
            if positioned {
                inputs.push(("coefficients", coefficients.oracle()));
            }
            let expected = read_floats(
                &portable::<vision_patch_stem::Entry>(&spec, &dims, inputs, &["out"])["out"],
            );
            for precision in precisions(&device) {
                let relaxed = !matches!(precision, PrecisionContract::Exact);
                let spec = vision_patch_stem::Spec {
                    precision,
                    ..spec.clone()
                };
                let next_frame_weight_opt = (s > 0).then(|| next.tensor(&device));
                let bias_opt = (biased).then(|| bias.tensor(&device));
                let table_opt = (positioned).then(|| table.tensor(&device));
                let indices_opt = (positioned).then(|| indices.tensor(&device));
                let coefficients_opt = (positioned).then(|| coefficients.tensor(&device));
                let mut result = Tensor::zeros(
                    &charges,
                    Element::dense(DType::F32),
                    &[rows, hidden].map(|n| n as u64),
                )
                .unwrap();
                device
                    .prepare_kernel::<vision_patch_stem::Entry>(&spec)
                    .unwrap()
                    .dispatch_with_dims(
                        &vision_patch_stem::Args {
                            pixels: &pixels.tensor(&device),
                            frame_weight: &frame.tensor(&device),
                            next_frame_weight: next_frame_weight_opt.as_ref(),
                            bias: bias_opt.as_ref(),
                            table: table_opt.as_ref(),
                            indices: indices_opt.as_ref().map(CertifiedTensor::host),
                            coefficients: coefficients_opt.as_ref(),
                            out: &mut result,
                        },
                        &Default::default(),
                        &dims.map(|(n, d)| (n, d as u64)),
                    )
                    .unwrap();
                let label = format!(
                    "vision_patch_stem {:?} S{s} NB{nb} NT{nt} P{patch} {weights:?} relaxed {relaxed}",
                    device.backend()
                );
                if relaxed {
                    assert_relative_norm(&label, &read_values(&result), &expected);
                } else {
                    relative_error(&label, &read_values(&result), &expected, 2e-3, 2e-4);
                }
            }
        }
    }
}

/// Layer norms and RMS norms, weighted or not, of single rows and of cells
/// of four rows laid side by side or interleaved, gathered or in order; the
/// interleaved RMS cell also at GLM-5.3 Flash's tower width (1024), whose
/// rows span many threads' strides.
#[test]
fn norm_matches_its_portable_body() {
    let cells = 3usize;
    // (members, centered, weighted, biased, gathered, interleave, activation, output, width)
    let forms = [
        (
            1usize,
            true,
            true,
            true,
            false,
            false,
            0,
            DType::F16,
            96usize,
        ),
        (1, false, true, false, false, false, 0, DType::F32, 96),
        (1, false, false, false, false, false, 0, DType::F32, 96),
        (4, true, true, true, false, false, 0, DType::F16, 96),
        (4, false, true, false, true, true, 0, DType::F16, 96),
        (4, false, true, false, false, true, 0, DType::F16, 1024),
        // A layer norm followed by the erf GELU (a merger stage's), and by SiLU.
        (1, true, true, true, false, false, 2, DType::F16, 96),
        (1, true, true, true, false, false, 5, DType::F32, 96),
    ];
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (g, centered, weighted, biased, gathered, interleave, activation, output, h) in forms {
            let (nw, nb, no) = (
                usize::from(weighted),
                usize::from(biased),
                usize::from(gathered),
            );
            let mut rng = Rng::new(22);
            let source = Host::random(DType::F32, &[cells, g, h], 2.0, &mut rng);
            let weight = Host::rows(DType::F32, nw, &[h], 0.5, 1.0, &mut rng);
            let bias = Host::rows(DType::F32, nb, &[h], 0.1, 0.0, &mut rng);
            let rows = cells * g;
            let order = Host::ints(&[no * rows], (0..no * rows).map(|r| (r * 7 + 3) % rows));

            let spec = vision_norm::Spec {
                kind: if centered {
                    vision_norm::VisionNormKind::Layer
                } else {
                    vision_norm::VisionNormKind::Rms
                },
                interleave,
                act: activation!(vision_norm, activation),
                nwe: weight.element(),
                nbe: bias.element(),
                y: Element::dense(output),
                has_weight: weighted,
                has_bias: biased,
                has_order: gathered,
                precision: PrecisionContract::Exact,
            };
            let dims = [("C", cells), ("G", g), ("H", h)];
            let mut inputs = vec![
                ("source", source.oracle()),
                ("eps", f32_arg(EPSILON)),
                ("out", zeros(output, [cells, g * h])),
            ];
            if weighted {
                inputs.push(("weight", weight.oracle()));
            }
            if biased {
                inputs.push(("bias", bias.oracle()));
            }
            if gathered {
                inputs.push(("order", order.oracle()));
            }
            let expected =
                read_floats(&portable::<vision_norm::Entry>(&spec, &dims, inputs, &["out"])["out"]);
            let weight_opt = (weighted).then(|| weight.tensor(&device));
            let bias_opt = (biased).then(|| bias.tensor(&device));
            let order_opt = (gathered).then(|| order.tensor(&device));
            let mut result = Tensor::zeros(
                &charges,
                Element::dense(output),
                &[cells, g * h].map(|n| n as u64),
            )
            .unwrap();
            device
                .prepare_kernel::<vision_norm::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_norm::Args {
                        source: &source.tensor(&device),
                        weight: weight_opt.as_ref(),
                        bias: bias_opt.as_ref(),
                        order: order_opt.as_ref().map(CertifiedTensor::host),
                        eps: EPSILON,
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            relative_error(
                &format!(
                    "vision_norm {:?} G{g} centered {centered} NW{nw} NB{nb} NO{no} activation {activation}",
                    device.backend()
                ),
                &read_values(&result),
                &expected,
                2e-3,
                2e-4,
            );
        }
    }
}

/// Bound differences between F32 dot products on the same stored operands
/// under Exact, then account for the activation, residual and publication.
#[allow(clippy::too_many_arguments)]
fn linear_bounds(
    backend: seismic::BackendName,
    x: &Host,
    weight: &Host,
    bias: &Host,
    residuals: &Host,
    gate: &Host,
    minimum: &Host,
    maximum: &Host,
    activation: i32,
    output: DType,
    expected: &[f32],
) -> Vec<f64> {
    use common::bound::{
        Float, Form, Library, Products, SILU_SLOPE, gamma, silu_evaluation, silu_f64,
    };
    let (m, k, n) = (x.shape[0], x.shape[1], weight.shape[0]);
    let form = Form::F32;
    let out = Float::dense(Element::dense(output)).unwrap();
    let u = Float::F32.unit();
    let (native, host) = (Library::of(backend), Library::of(seismic::BackendName::Cpu));
    let mut bounds = Vec::with_capacity(m * n);
    for row in 0..m {
        let x_row = &x.values[row * k..(row + 1) * k];
        for col in 0..n {
            let at = row * n + col;
            let w_row = &weight.values[col * k..(col + 1) * k];
            let products = Products::of(x_row, w_row);
            let mut projected: f64 = x_row
                .iter()
                .zip(w_row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let mut delta = form.sums(&products);
            if !bias.values.is_empty() {
                let b = f64::from(bias.values[col]);
                delta = (1.0 + u) * delta + 2.0 * u * (projected.abs() + delta + b.abs());
                projected += b;
            }
            if !minimum.values.is_empty() {
                projected =
                    projected.clamp(f64::from(minimum.values[0]), f64::from(maximum.values[0]));
            }
            let reach = projected.abs() + delta;
            let published_delta = match activation {
                0 if !gate.values.is_empty() => {
                    let g = f64::from(gate.values[at]).abs();
                    delta * g + 2.0 * u * reach * g
                }
                0 if !residuals.values.is_empty() => {
                    let r = f64::from(residuals.values[at]).abs();
                    (1.0 + u) * delta + 2.0 * u * (r + reach)
                }
                0 => delta,
                // 0.5 a (1 + (2 / (1 + exp(-2u)) - 1)), u = c0 (a + c1 a³);
                // |d/da| <= 1.13, |d/dt 2 / (1 + e^-t)| <= 0.5.
                1 => {
                    let arg = 0.7978845608028654 * (reach + 0.044715 * reach.powi(3));
                    let hyp = 0.5 * (2.0 * gamma(5) * arg + native.exp + host.exp)
                        + 2.0 * (native.divide + host.divide + gamma(4));
                    1.13 * delta + reach * (hyp + 2.0 * gamma(3))
                }
                // 0.5 a (1 + erf(a / √2)); |d/da| <= 1.13, Numerical Recipes
                // `erfcc` on Metal/Vulkan within 1.2e-7 plus Horner steps and
                // `exp` on [0, 1].
                2 => {
                    let erf_eval = 1.2e-7
                        + native.exp
                        + host.exp
                        + native.divide
                        + host.divide
                        + 2.0 * gamma(12);
                    1.13 * delta + 0.5 * reach * (erf_eval + 2.0 * gamma(3))
                }
                // a / (1 + exp(-1.702 a)): slope <= SILU_SLOPE, plus the F32
                // product `-1.702 * a` before `exp`.
                3 => {
                    let eval = silu_evaluation(&native)
                        + silu_evaluation(&host)
                        + 2.0 * u * (1.0 + 1.702 * reach);
                    SILU_SLOPE * delta
                        + eval * (silu_f64(1.702 * projected).abs() / 1.702 + SILU_SLOPE * delta)
                }
                // max(a, 0)².
                4 => {
                    let pos = projected.max(0.0);
                    delta * (2.0 * pos + delta) + 2.0 * u * (pos + delta).powi(2)
                }
                // SiLU: a / (1 + exp(-a)).
                5 => {
                    let eval = silu_evaluation(&native) + silu_evaluation(&host);
                    SILU_SLOPE * delta + eval * (silu_f64(projected).abs() + SILU_SLOPE * delta)
                }
                other => panic!("unexpected vision activation code {other}"),
            };
            bounds.push(out.rounded(published_delta, expected[at]));
        }
    }
    bounds
}

/// Projections with their epilogues: the residual form (F32), the five
/// activations (A), the gated and the clamped forms, and F32 and BF16 weights
/// over depths and tiles past one GEMM step, held element by element to the
/// rounding bound of each backend's matrix-unit form ([`linear_bounds`]).
#[test]
fn linear_matches_its_portable_body() {
    let (tiny_m, tiny_n, tiny_k) = (2usize, 2usize, 8usize);
    // (biased, residual, gated, clamped, activation, output, weights, m, n, depth)
    let forms = [
        (
            true,
            true,
            false,
            false,
            0,
            DType::F32,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            true,
            false,
            false,
            false,
            0,
            DType::F16,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            true,
            false,
            false,
            false,
            1,
            DType::F16,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            true,
            false,
            false,
            false,
            2,
            DType::F16,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            false,
            false,
            false,
            false,
            3,
            DType::F32,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            false,
            false,
            false,
            false,
            4,
            DType::F16,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            false,
            false,
            false,
            false,
            5,
            DType::F16,
            DType::F16,
            tiny_m,
            tiny_n,
            tiny_k,
        ),
        (
            false,
            false,
            true,
            false,
            0,
            DType::F16,
            DType::F16,
            tiny_m,
            65,
            33,
        ),
        (
            true,
            true,
            false,
            true,
            0,
            DType::F32,
            DType::F16,
            tiny_m,
            65,
            33,
        ),
        // One past a whole M and N tile and a whole K step (64, 64 and 32).
        (
            true,
            false,
            false,
            false,
            0,
            DType::F16,
            DType::F32,
            65,
            65,
            33,
        ),
        // Past CUDA's 128 x 128 tiles in M and N, two K steps, BF16 weights
        // (GLM-5.3 Flash's projector) under a residual.
        (
            true,
            true,
            false,
            false,
            0,
            DType::F32,
            DType::BF16,
            200,
            300,
            64,
        ),
    ];
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (biased, residual, gated, clamped, activation, output, weights, m, n, k) in forms {
            let (nb, nr, ng, nc) = (
                usize::from(biased),
                usize::from(residual),
                usize::from(gated),
                usize::from(clamped),
            );
            let mut rng = Rng::new(23);
            let x = Host::random(DType::F16, &[m, k], 1.0, &mut rng);
            let weight = Host::random(weights, &[n, k], 2.0 * 1.7 / (k as f32).sqrt(), &mut rng);
            let bias = Host::rows(DType::F32, nb, &[n], 0.2, 0.0, &mut rng);
            let residuals = Host::rows(DType::F32, nr, &[m, n], 1.0, 0.0, &mut rng);
            let gate = Host::rows(DType::F16, ng, &[m, n], 1.0, 0.0, &mut rng);
            let minimum = Host::new(DType::F32, &[nc], vec![-1.5; nc]);
            let maximum = Host::new(DType::F32, &[nc], vec![1.0; nc]);
            let spec = vision_linear::Spec {
                act: activation!(vision_linear, activation),
                a: x.element(),
                w: weight.element(),
                b: bias.element(),
                y: Element::dense(output),
                has_bias: biased,
                has_residual: residual,
                has_gate: gated,
                has_clamp_min: clamped,
                has_clamp_max: clamped,
                precision: PrecisionContract::Exact,
            };
            let dims = [("M", m), ("N", n), ("K", k)];
            let mut inputs = vec![
                ("x", x.oracle()),
                ("weight", weight.oracle()),
                ("out", zeros(output, [m, n])),
            ];
            if biased {
                inputs.push(("bias", bias.oracle()));
            }
            if residual {
                inputs.push(("residual", residuals.oracle()));
            }
            if gated {
                inputs.push(("gate", gate.oracle()));
            }
            if clamped {
                inputs.push(("clamp_min", minimum.oracle()));
            }
            if clamped {
                inputs.push(("clamp_max", maximum.oracle()));
            }
            let expected = read_floats(
                &portable::<vision_linear::Entry>(&spec, &dims, inputs, &["out"])["out"],
            );
            let bounds = linear_bounds(
                device.backend(),
                &x,
                &weight,
                &bias,
                &residuals,
                &gate,
                &minimum,
                &maximum,
                activation,
                output,
                &expected,
            );
            for precision in precisions(&device) {
                let relaxed = !matches!(precision, PrecisionContract::Exact);
                let spec = vision_linear::Spec {
                    precision,
                    ..spec.clone()
                };
                let bias_opt = (biased).then(|| bias.tensor(&device));
                let residual_opt = (residual).then(|| residuals.tensor(&device));
                let gate_opt = (gated).then(|| gate.tensor(&device));
                let clamp_min_opt = (clamped).then(|| minimum.tensor(&device));
                let clamp_max_opt = (clamped).then(|| maximum.tensor(&device));
                let mut result =
                    Tensor::zeros(&charges, Element::dense(output), &[m, n].map(|n| n as u64))
                        .unwrap();
                device
                    .prepare_kernel::<vision_linear::Entry>(&spec)
                    .unwrap()
                    .dispatch_with_dims(
                        &vision_linear::Args {
                            x: &x.tensor(&device),
                            weight: &weight.tensor(&device),
                            bias: bias_opt.as_ref(),
                            residual: residual_opt.as_ref(),
                            gate: gate_opt.as_ref(),
                            clamp_min: clamp_min_opt.as_ref(),
                            clamp_max: clamp_max_opt.as_ref(),
                            out: &mut result,
                        },
                        &Default::default(),
                        &dims.map(|(n, d)| (n, d as u64)),
                    )
                    .unwrap();
                let label = format!(
                    "vision_linear {:?} NB{nb} NR{nr} NG{ng} NC{nc} activation {activation} {weights:?} K{k} relaxed {relaxed}",
                    device.backend()
                );
                if relaxed {
                    assert_relative_norm(&label, &read_values(&result), &expected);
                } else {
                    common::bound::assert_within(&label, &read_values(&result), &expected, &bounds);
                }
            }
        }
    }
}

#[test]
fn clamp_matches_its_portable_body() {
    let (m, n) = (5usize, 300usize);
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let mut rng = Rng::new(24);
        let x = Host::random(DType::F16, &[m, n], 3.0, &mut rng);
        let minimum = Host::new(DType::F32, &[1], vec![-2.0]);
        let maximum = Host::new(DType::F32, &[1], vec![1.25]);
        let spec = vision_clamp::Spec {
            a: x.element(),
            precision: PrecisionContract::Exact,
        };
        let dims = [("M", m), ("N", n)];
        let inputs = vec![
            ("x", x.oracle()),
            ("minimum", minimum.oracle()),
            ("maximum", maximum.oracle()),
            ("out", zeros(DType::F16, [m, n])),
        ];

        let expected =
            read_floats(&portable::<vision_clamp::Entry>(&spec, &dims, inputs, &["out"])["out"]);

        let mut result = Tensor::zeros(
            &charges,
            Element::dense(DType::F16),
            &[m, n].map(|n| n as u64),
        )
        .unwrap();
        device
            .prepare_kernel::<vision_clamp::Entry>(&spec)
            .unwrap()
            .dispatch_with_dims(
                &vision_clamp::Args {
                    x: &x.tensor(&device),
                    minimum: &minimum.tensor(&device),
                    maximum: &maximum.tensor(&device),
                    out: &mut result,
                },
                &Default::default(),
                &dims.map(|(n, d)| (n, d as u64)),
            )
            .unwrap();
        assert_eq!(
            read_values(&result),
            expected,
            "vision_clamp {:?}",
            device.backend()
        );
    }
}

/// The rotary attention (the Qwen form, small: the oracle's per-element
/// cost does not need a boundary shape for a path that isn't about a tile
/// boundary); head norms, a weightless value norm and the unit scale at a
/// head width of 72 (Gemma 4's large towers), also small; windows of 48
/// rows at head widths 64 and 96 (Muse Glimmer), with just enough rows (49)
/// for a query tile to span two windows, the last one partial, since the
/// window size is this test's own 48 (below), not a kernel constant.
#[test]
fn attention_matches_its_portable_body() {
    check_attention_forms(&[
        (2usize, 1usize, 16usize, false, false, false, false, true, 5),
        (2, 1, 18, true, true, false, true, true, 5),
        (1, 1, 16, false, false, true, false, true, 49),
        (1, 1, 24, false, false, true, false, true, 49),
        // LFM3-VL: two query heads per key and value head.
        (2, 2, 16, true, false, false, false, true, 5),
        // GLM-5.3 Flash: head norms and rotary at width 64, full attention
        // over rows past several 64-row query blocks and key tiles.
        (2, 1, 16, true, false, false, false, true, 200),
    ]);
}

#[test]
fn learned_position_attention_matches_its_portable_body() {
    // SigLIP: 72-column heads, learned positions, no rotary or head norm.
    check_attention_forms(&[(2, 1, 18, false, false, false, false, false, 5)]);
}

/// Forms (key/value heads, query heads per key/value head, P, head norms,
/// value norm, windows, unit scale, rotary, rows). `rows` is the smallest
/// that still exercises the form's path: just above one 48-row window
/// (this test's own window size, not a kernel constant) where `windows`,
/// otherwise small, since the oracle's cost is per element and the path
/// through it is chosen by the flags, not by which row is read.
#[allow(clippy::type_complexity)]
fn check_attention_forms(forms: &[(usize, usize, usize, bool, bool, bool, bool, bool, usize)]) {
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for &(
            kv_heads,
            group,
            quarter,
            head_norms,
            value_norm,
            windows,
            unit_scale,
            rotary,
            rows,
        ) in forms
        {
            let heads = kv_heads * group;
            let width = 4 * quarter;
            let (nq, nv, ws) = (
                usize::from(head_norms),
                usize::from(value_norm),
                usize::from(windows),
            );
            let mut rng = Rng::new(25);
            let shared = [rows, kv_heads, width];
            let query = Host::random(DType::F16, &[rows, heads, width], 2.0, &mut rng);
            let key = Host::random(DType::F16, &shared, 2.0, &mut rng);
            let value = Host::random(DType::F16, &shared, 1.0, &mut rng);
            let query_norm = Host::rows(DType::F32, nq, &[width], 0.3, 1.0, &mut rng);
            let key_norm = Host::rows(DType::F32, nq, &[width], 0.3, 1.0, &mut rng);
            let value_norm = Host::new(DType::F32, &[nv * width], vec![1.0; nv * width]);

            let side = 7;
            let mut coordinates = Host::ints(
                &[rows, 2],
                (0..rows).flat_map(|row| [row / side + 1, row % side + 1]),
            );
            coordinates.dtype = DType::I32;
            // Windows of 48 rows (the last one partial).
            let mut spans = Host::ints(
                &[ws, rows, 2],
                (0..ws * rows).flat_map(|row| [row / 48 * 48, (row / 48 * 48 + 48).min(rows)]),
            );
            spans.shape = vec![rows * ws];
            spans.dtype = DType::U64;
            let log_base = if rotary { 100f32.ln() } else { 0.0 };
            let spec = vision_attention::Spec {
                a: query.element(),
                unit_scale,
                has_query_norm: head_norms,
                has_key_norm: head_norms,
                has_value_norm: nv > 0,
                has_spans: windows,
                precision: PrecisionContract::Exact,
            };
            let dims = [("M", rows), ("KV", kv_heads), ("G", group), ("P", quarter)];
            let mut inputs = vec![
                ("query", query.oracle()),
                ("key", key.oracle()),
                ("value", value.oracle()),
                ("coordinates", coordinates.oracle()),
                ("log_base", f32_arg(log_base)),
                ("eps", f32_arg(EPSILON)),
                ("out", zeros(DType::F16, [rows, heads, width])),
            ];
            if head_norms {
                inputs.push(("query_norm", query_norm.oracle()));
            }
            if head_norms {
                inputs.push(("key_norm", key_norm.oracle()));
            }
            if nv > 0 {
                inputs.push(("value_norm", value_norm.oracle()));
            }
            if windows {
                inputs.push(("spans", spans.oracle()));
            }
            let expected = read_floats(
                &portable::<vision_attention::Entry>(&spec, &dims, inputs, &["out"])["out"],
            );
            let query_norm_opt = (head_norms).then(|| query_norm.tensor(&device));
            let key_norm_opt = (head_norms).then(|| key_norm.tensor(&device));
            let value_norm_opt = (nv > 0).then(|| value_norm.tensor(&device));
            let spans_opt = (windows).then(|| spans.tensor(&device));
            let mut result = Tensor::zeros(
                &charges,
                Element::dense(DType::F16),
                &[rows, heads, width].map(|n| n as u64),
            )
            .unwrap();
            device
                .prepare_kernel::<vision_attention::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_attention::Args {
                        query: &query.tensor(&device),
                        key: &key.tensor(&device),
                        value: &value.tensor(&device),
                        query_norm: query_norm_opt.as_ref(),
                        key_norm: key_norm_opt.as_ref(),
                        value_norm: value_norm_opt.as_ref(),
                        coordinates: &coordinates.tensor(&device),
                        spans: spans_opt.as_ref().map(CertifiedTensor::host),
                        log_base: log_base,
                        eps: EPSILON,
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            relative_error(
                &format!(
                    "vision_attention {:?} KV{kv_heads} G{group} W{width} NQ{nq} NV{nv} WS{ws} unit {unit_scale}",
                    device.backend()
                ),
                &read_values(&result),
                &expected,
                5e-3,
                5e-4,
            );
        }
    }
}

/// The gated 3 × 3 convolution over a 6 × 8 grid held in 2 × 2 cell order
/// (LFM3-VL), with F32 and f16 kernels; padding rows past the grid read no
/// neighbour.
#[test]
fn gated_convolution_matches_its_portable_body() {
    let (height, width, padding, hidden, side) = (6usize, 8usize, 4usize, 96usize, 3usize);
    let (rows, taps) = (height * width + padding, side * side);
    // Tower row of each grid cell, cell by cell.
    let mut grid = vec![0usize; height * width];
    let mut row = 0;
    for cell_y in 0..height / 2 {
        for cell_x in 0..width / 2 {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                grid[(2 * cell_y + dy) * width + 2 * cell_x + dx] = row;
                row += 1;
            }
        }
    }
    let mut neighbors = vec![-1i64; rows * taps];
    for y in 0..height {
        for x in 0..width {
            for tap in 0..taps {
                let (ny, nx) = (
                    (y + tap / side).checked_sub(1),
                    (x + tap % side).checked_sub(1),
                );
                if let (Some(ny), Some(nx)) = (ny, nx) {
                    if ny < height && nx < width {
                        neighbors[grid[y * width + x] * taps + tap] = grid[ny * width + nx] as i64;
                    }
                }
            }
        }
    }
    let neighbors = Host::new(
        DType::I32,
        &[rows, taps],
        neighbors.into_iter().map(|value| value as f32).collect(),
    );
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for weights in [DType::F32, DType::F16] {
            let mut rng = Rng::new(31);
            let value = Host::random(DType::F16, &[rows, hidden], 1.0, &mut rng);
            let gate = Host::random(DType::F16, &[rows, hidden], 1.0, &mut rng);
            let kernel_weights = Host::random(weights, &[hidden, taps], 0.5, &mut rng);
            let spec = vision_gated_convolution::Spec {
                a: value.element(),
                ke: kernel_weights.element(),
                precision: PrecisionContract::Exact,
            };
            let dims = [("M", rows), ("H", hidden), ("T", taps)];
            let inputs = vec![
                ("value", value.oracle()),
                ("gate", gate.oracle()),
                ("weight", kernel_weights.oracle()),
                ("neighbors", neighbors.oracle()),
                ("out", zeros(DType::F16, [rows, hidden])),
            ];

            let expected = read_floats(
                &portable::<vision_gated_convolution::Entry>(&spec, &dims, inputs, &["out"])["out"],
            );

            let mut result = Tensor::zeros(
                &charges,
                Element::dense(DType::F16),
                &[rows, hidden].map(|n| n as u64),
            )
            .unwrap();
            device
                .prepare_kernel::<vision_gated_convolution::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_gated_convolution::Args {
                        value: &value.tensor(&device),
                        gate: &gate.tensor(&device),
                        weight: &kernel_weights.tensor(&device),
                        neighbors: CertifiedTensor::host(&neighbors.tensor(&device)),
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            relative_error(
                &format!(
                    "vision_gated_convolution {:?} {weights:?}",
                    device.backend()
                ),
                &read_values(&result),
                &expected,
                2e-3,
                2e-4,
            );
        }
    }
}

#[test]
fn pool_matches_its_portable_body() {
    let (cells, g, h) = (4usize, 9usize, 80usize);
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for ns in [0usize, 1] {
            let mut rng = Rng::new(26);
            let source = Host::random(DType::F32, &[cells, g, h], 2.0, &mut rng);
            let standard_bias = Host::rows(DType::F32, ns, &[h], 0.2, 0.0, &mut rng);
            let standard_scale = Host::rows(DType::F32, ns, &[h], 0.2, 1.0, &mut rng);
            let (weight, scale) = (1.0 / g as f32, 8.0f32);
            let spec = vision_pool::Spec {
                sb: standard_bias.element(),
                ss: standard_scale.element(),
                has_standard_bias: ns > 0,
                has_standard_scale: ns > 0,
                precision: PrecisionContract::Exact,
            };
            let dims = [("M", cells), ("G", g), ("H", h)];
            let mut inputs = vec![
                ("source", source.oracle()),
                ("weight", f32_arg(weight)),
                ("scale", f32_arg(scale)),
                ("out", zeros(DType::F32, [cells, h])),
            ];
            if ns > 0 {
                inputs.push(("standard_bias", standard_bias.oracle()));
            }
            if ns > 0 {
                inputs.push(("standard_scale", standard_scale.oracle()));
            }
            let expected =
                read_floats(&portable::<vision_pool::Entry>(&spec, &dims, inputs, &["out"])["out"]);
            let standard_bias_opt = (ns > 0).then(|| standard_bias.tensor(&device));
            let standard_scale_opt = (ns > 0).then(|| standard_scale.tensor(&device));
            let mut result = Tensor::zeros(
                &charges,
                Element::dense(DType::F32),
                &[cells, h].map(|n| n as u64),
            )
            .unwrap();
            device
                .prepare_kernel::<vision_pool::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_pool::Args {
                        source: &source.tensor(&device),
                        standard_bias: standard_bias_opt.as_ref(),
                        standard_scale: standard_scale_opt.as_ref(),
                        weight: weight,
                        scale: scale,
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            relative_error(
                &format!("vision_pool {:?} NS{ns}", device.backend()),
                &read_values(&result),
                &expected,
                1e-6,
                1e-7,
            );
        }
    }
}

#[test]
fn position_matches_its_portable_body() {
    let (rows, h, table_rows) = (6usize, 80usize, 25usize);
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let mut rng = Rng::new(27);
        let source = Host::random(DType::F32, &[rows, h], 2.0, &mut rng);
        let table = Host::random(DType::F16, &[table_rows, h], 0.5, &mut rng);
        let indices = Host::ints(&[rows, 4], (0..rows * 4).map(|i| i * 3 % table_rows));
        let coefficients = Host::new(
            DType::F32,
            &[rows, 4],
            (0..rows * 4).map(|_| rng.fraction()).collect(),
        );
        let spec = vision_position::Spec {
            pe: table.element(),
            precision: PrecisionContract::Exact,
        };
        let dims = [("M", rows), ("H", h), ("L", table_rows)];
        let inputs = vec![
            ("source", source.oracle()),
            ("table", table.oracle()),
            ("indices", indices.oracle()),
            ("coefficients", coefficients.oracle()),
            ("out", zeros(DType::F32, [rows, h])),
        ];

        let expected =
            read_floats(&portable::<vision_position::Entry>(&spec, &dims, inputs, &["out"])["out"]);

        let mut result = Tensor::zeros(
            &charges,
            Element::dense(DType::F32),
            &[rows, h].map(|n| n as u64),
        )
        .unwrap();
        device
            .prepare_kernel::<vision_position::Entry>(&spec)
            .unwrap()
            .dispatch_with_dims(
                &vision_position::Args {
                    source: &source.tensor(&device),
                    table: &table.tensor(&device),
                    indices: CertifiedTensor::host(&indices.tensor(&device)),
                    coefficients: &coefficients.tensor(&device),
                    out: &mut result,
                },
                &Default::default(),
                &dims.map(|(n, d)| (n, d as u64)),
            )
            .unwrap();
        relative_error(
            &format!("vision_position {:?}", device.backend()),
            &read_values(&result),
            &expected,
            1e-6,
            1e-7,
        );
    }
}

/// DeepSeek V4.1 `CellGridPadding::ZeroPad` on `vision_norm`:
/// `order: Option<&[C * G] Option<Index<C * G>>>` with `None` (`u32::MAX`) must
/// produce exact `0.0` (skipping bias and activation!), while a valid `Some(row)`
/// whose pixel values are all `0.0` MUST still receive the layer norm bias + activation.
#[test]
fn vision_norm_zero_pad_distinguishes_omitted_from_zero_pixels() {
    use seismic_loop_ir::InterpTensor;

    let (cells, g, h) = (2usize, 9usize, 64usize);
    let total = cells * g;
    // Row 0 of source is all zeros (valid zero-valued pixel!); remaining rows are non-zero.
    let mut rng = Rng::new(0x5eed_0091);
    let mut source_vals = rng.values(total * h, 1.5);
    source_vals[..h].fill(0.0);
    let source = Host::new(DType::F32, &[cells, g, h], source_vals);
    let weight = Host::new(DType::F32, &[h], vec![1.0; h]);
    // Non-zero bias so valid zero-valued pixel row 0 produces +0.5 (clearly distinct from ZeroPad 0.0!).
    let bias = Host::new(DType::F32, &[h], vec![0.5; h]);
    let mut order_u32 = vec![u32::MAX; total];
    // Cell 0: members 0..5 valid (member 0 points to the all-zero pixel row 0!), members 5..9 omitted (`None`).
    order_u32[0] = 0;
    order_u32[1] = 1;
    order_u32[2] = 2;
    order_u32[3] = 3;
    order_u32[4] = 4;
    // Cell 1: members 0..4 valid, members 4..9 omitted (`None`).
    order_u32[g] = 5;
    order_u32[g + 1] = 6;
    order_u32[g + 2] = 0; // another reference to the all-zero pixel row 0!
    order_u32[g + 3] = 7;

    let order_bytes: Vec<u8> = order_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let order_oracle = InterpArg::Tensor(InterpTensor::from_u32(vec![total], &order_u32));

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let order_tensor =
            Tensor::from_host(&charges, Element::u32(), &[total as u64], &order_bytes).unwrap();
        for interleave in [false, true] {
            let spec = vision_norm::Spec {
                kind: vision_norm::VisionNormKind::Layer,
                interleave,
                act: vision_norm::VisionActivation::None,
                nwe: Element::f32(),
                nbe: Element::f32(),
                y: Element::f32(),
                has_weight: true,
                has_bias: true,
                has_order: true,
                precision: PrecisionContract::Exact,
            };
            let dims = [("C", cells), ("G", g), ("H", h)];
            let expected = read_floats(
                &portable::<vision_norm::Entry>(
                    &spec,
                    &dims,
                    vec![
                        ("source", source.oracle()),
                        ("weight", weight.oracle()),
                        ("bias", bias.oracle()),
                        ("order", order_oracle.clone()),
                        ("eps", f32_arg(EPSILON)),
                        ("out", zeros(DType::F32, [cells, g * h])),
                    ],
                    &["out"],
                )["out"],
            );
            let mut result =
                Tensor::zeros(&charges, Element::f32(), &[cells as u64, (g * h) as u64]).unwrap();
            device
                .prepare_kernel::<vision_norm::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_norm::Args {
                        source: &source.tensor(&device),
                        weight: Some(&weight.tensor(&device)),
                        bias: Some(&bias.tensor(&device)),
                        order: Some(CertifiedTensor::host(&order_tensor)),
                        eps: EPSILON,
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            let got = read_values(&result);
            relative_error(
                &format!(
                    "vision_norm ZeroPad interleave={interleave} {:?}",
                    device.backend()
                ),
                &got,
                &expected,
                1e-5,
                1e-6,
            );
            for cell in 0..cells {
                for member in 0..g {
                    let slot = order_u32[cell * g + member];
                    for col in 0..h {
                        let idx = if interleave {
                            cell * (g * h) + col * g + member
                        } else {
                            cell * (g * h) + member * h + col
                        };
                        if slot == u32::MAX {
                            assert_eq!(
                                got[idx], 0.0,
                                "ZeroPad omitted slot must be exact 0.0 at cell={cell} member={member} col={col}"
                            );
                        } else if slot == 0 {
                            assert!(
                                (got[idx] - 0.5).abs() < 1e-5,
                                "valid zero-pixel row 0 must receive bias +0.5, got {} at cell={cell} member={member} col={col}",
                                got[idx]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// DeepSeek V4.1 `vision_frame`:
/// Distinguishes spatial padding (`-4` / out-of-range), learned boundary embeddings
/// (`start=-1`, `row_end=-2`, `end=-3`), and absent optional markers (`None`), even
/// when cell and marker payloads contain exact zeros.
#[test]
fn vision_frame_distinguishes_padding_markers_and_absent_optionals() {
    let (cells_count, h) = (4usize, 72usize);
    // Layout exercises every case:
    // start(-1), cell 0 (all-zero payload!), cell 1, row_end(-2), cell 2, cell 3,
    // row_end(-2), end(-3), spatial pad(-4), out-of-range(cells_count)
    let layout_vals = vec![-1i32, 0, 1, -2, 2, 3, -2, -3, -4, cells_count as i32];
    let o = layout_vals.len();

    let mut rng = Rng::new(0x5eed_0042);
    let mut cell_vals = rng.values(cells_count * h, 1.0);
    // Cell 0 payload is all zeros; start marker has zeros in even cols and non-zero in odd cols.
    cell_vals[..h].fill(0.0);
    let cells = Host::new(DType::F32, &[cells_count, h], cell_vals.clone());
    let start_vals: Vec<f32> = (0..h).map(|c| if c % 2 == 0 { 0.0 } else { 1.25 }).collect();
    let row_end_vals: Vec<f32> = (0..h).map(|c| -2.0 + c as f32 * 0.01).collect();
    let end_vals: Vec<f32> = (0..h).map(|c| 3.5 - c as f32 * 0.02).collect();
    let start = Host::new(DType::F32, &[h], start_vals.clone());
    let row_end = Host::new(DType::F32, &[h], row_end_vals.clone());
    let end = Host::new(DType::F32, &[h], end_vals.clone());
    let layout_bytes: Vec<u8> = layout_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let layout_oracle = evaluate::signed([o], &layout_vals);

    let combinations = [
        (true, true, true),
        (false, true, false),
        (true, false, true),
        (false, false, false),
    ];

    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let cells_t = cells.tensor(&device);
        let start_t = start.tensor(&device);
        let row_end_t = row_end.tensor(&device);
        let end_t = end.tensor(&device);
        let layout_t =
            Tensor::from_host(&charges, Element::i32(), &[o as u64], &layout_bytes).unwrap();

        for (has_start, has_row_end, has_end) in combinations {
            let spec = vision_frame::Spec {
                has_start,
                has_row_end,
                has_end,
                precision: PrecisionContract::Exact,
            };
            let dims = [("O", o), ("C", cells_count), ("H", h)];
            let mut inputs = vec![
                ("cells", cells.oracle()),
                ("layout", layout_oracle.clone()),
                ("out", zeros(DType::F32, [o, h])),
            ];
            if has_start {
                inputs.push(("start", start.oracle()));
            }
            if has_row_end {
                inputs.push(("row_end", row_end.oracle()));
            }
            if has_end {
                inputs.push(("end", end.oracle()));
            }
            let expected = read_floats(
                &portable::<vision_frame::Entry>(&spec, &dims, inputs, &["out"])["out"],
            );

            let mut result =
                Tensor::zeros(&charges, Element::f32(), &[o as u64, h as u64]).unwrap();
            device
                .prepare_kernel::<vision_frame::Entry>(&spec)
                .unwrap()
                .dispatch_with_dims(
                    &vision_frame::Args {
                        cells: &cells_t,
                        start: has_start.then_some(&start_t),
                        row_end: has_row_end.then_some(&row_end_t),
                        end: has_end.then_some(&end_t),
                        layout: &layout_t,
                        out: &mut result,
                    },
                    &Default::default(),
                    &dims.map(|(n, d)| (n, d as u64)),
                )
                .unwrap();
            let got = read_values(&result);
            relative_error(
                &format!(
                    "vision_frame s={has_start} r={has_row_end} e={has_end} {:?}",
                    device.backend()
                ),
                &got,
                &expected,
                0.0,
                0.0,
            );
            // Direct row-by-row check independent of the portable interpreter.
            for (row, &code) in layout_vals.iter().enumerate() {
                let slice = &got[row * h..(row + 1) * h];
                let want: &[f32] = if code >= 0 && (code as usize) < cells_count {
                    let c = code as usize;
                    &cell_vals[c * h..(c + 1) * h]
                } else if code == -1 && has_start {
                    &start_vals
                } else if code == -2 && has_row_end {
                    &row_end_vals
                } else if code == -3 && has_end {
                    &end_vals
                } else {
                    assert!(
                        slice.iter().all(|&v| v == 0.0),
                        "expected exact 0.0 for row={row} code={code} s={has_start} r={has_row_end} e={has_end}"
                    );
                    continue;
                };
                assert_eq!(slice, want, "row={row} code={code}");
            }
        }
    }
}

/// Portable Seismic Loop-IR differential verification of BOTH `vision_norm`
/// (`Option<Index<C * G>>` `ZeroPad` vs valid zero-valued pixels, interleaved
/// and contiguous) and `vision_frame` (spatial padding, learned markers, and
/// absent optional markers even when payloads contain exact zeros).
#[test]
fn portable_vision_norm_zero_pad_and_frame_semantics() {
    use seismic_loop_ir::InterpTensor;

    // 1. `vision_norm` ZeroPad: omitted (`u32::MAX`) produces exact 0.0 (no bias),
    //    whereas valid `Some(0)` pointing at an all-zero pixel row receives bias +0.5.
    let (cells, g, h) = (2usize, 9usize, 32usize);
    let total = cells * g;
    let mut rng = Rng::new(0x5eed_0092);
    let mut source_vals = rng.values(total * h, 1.5);
    source_vals[..h].fill(0.0);
    let source = Host::new(DType::F32, &[cells, g, h], source_vals);
    let weight = Host::new(DType::F32, &[h], vec![1.0; h]);
    let bias = Host::new(DType::F32, &[h], vec![0.5; h]);
    let mut order_u32 = vec![u32::MAX; total];
    order_u32[0] = 0; // valid zero-valued pixel row
    order_u32[1] = 1;
    order_u32[2] = 2;
    order_u32[g] = 3;
    order_u32[g + 1] = 0; // valid zero-valued pixel row in cell 1
    let order_oracle = InterpArg::Tensor(InterpTensor::from_u32(vec![total], &order_u32));

    for interleave in [false, true] {
        let spec = vision_norm::Spec {
            kind: vision_norm::VisionNormKind::Layer,
            interleave,
            act: vision_norm::VisionActivation::None,
            nwe: Element::f32(),
            nbe: Element::f32(),
            y: Element::f32(),
            has_weight: true,
            has_bias: true,
            has_order: true,
            precision: PrecisionContract::Exact,
        };
        let got = read_floats(
            &portable::<vision_norm::Entry>(
                &spec,
                &[("C", cells), ("G", g), ("H", h)],
                vec![
                    ("source", source.oracle()),
                    ("weight", weight.oracle()),
                    ("bias", bias.oracle()),
                    ("order", order_oracle.clone()),
                    ("eps", f32_arg(EPSILON)),
                    ("out", zeros(DType::F32, [cells, g * h])),
                ],
                &["out"],
            )["out"],
        );
        for cell in 0..cells {
            for member in 0..g {
                let slot = order_u32[cell * g + member];
                for col in 0..h {
                    let idx = if interleave {
                        cell * (g * h) + col * g + member
                    } else {
                        cell * (g * h) + member * h + col
                    };
                    if slot == u32::MAX {
                        assert_eq!(got[idx], 0.0, "ZeroPad slot must be exact 0.0");
                    } else if slot == 0 {
                        assert!(
                            (got[idx] - 0.5).abs() < 1e-5,
                            "valid zero-pixel row 0 must receive bias +0.5, got {}",
                            got[idx]
                        );
                    }
                }
            }
        }
    }

    // 2. `vision_frame`: distinguishes spatial pad, out-of-range, learned boundary
    //    markers, absent optional markers, and zero-valued cell/marker payloads.
    let (cells_count, fh) = (4usize, 32usize);
    let layout_vals = vec![-1i32, 0, 1, -2, 2, 3, -2, -3, -4, cells_count as i32];
    let o = layout_vals.len();
    let mut cell_vals = rng.values(cells_count * fh, 1.0);
    cell_vals[..fh].fill(0.0);
    let f_cells = Host::new(DType::F32, &[cells_count, fh], cell_vals.clone());
    let start_vals: Vec<f32> = (0..fh).map(|c| if c % 2 == 0 { 0.0 } else { 1.25 }).collect();
    let row_end_vals: Vec<f32> = (0..fh).map(|c| -2.0 + c as f32 * 0.01).collect();
    let end_vals: Vec<f32> = (0..fh).map(|c| 3.5 - c as f32 * 0.02).collect();
    let start = Host::new(DType::F32, &[fh], start_vals.clone());
    let row_end = Host::new(DType::F32, &[fh], row_end_vals.clone());
    let end = Host::new(DType::F32, &[fh], end_vals.clone());
    let layout_oracle = evaluate::signed([o], &layout_vals);

    for (has_start, has_row_end, has_end) in [
        (true, true, true),
        (false, true, false),
        (true, false, true),
        (false, false, false),
    ] {
        let spec = vision_frame::Spec {
            has_start,
            has_row_end,
            has_end,
            precision: PrecisionContract::Exact,
        };
        let mut inputs = vec![
            ("cells", f_cells.oracle()),
            ("layout", layout_oracle.clone()),
            ("out", zeros(DType::F32, [o, fh])),
        ];
        if has_start {
            inputs.push(("start", start.oracle()));
        }
        if has_row_end {
            inputs.push(("row_end", row_end.oracle()));
        }
        if has_end {
            inputs.push(("end", end.oracle()));
        }
        let got = read_floats(
            &portable::<vision_frame::Entry>(
                &spec,
                &[("O", o), ("C", cells_count), ("H", fh)],
                inputs,
                &["out"],
            )["out"],
        );
        for (row, &code) in layout_vals.iter().enumerate() {
            let slice = &got[row * fh..(row + 1) * fh];
            let want: &[f32] = if code >= 0 && (code as usize) < cells_count {
                let c = code as usize;
                &cell_vals[c * fh..(c + 1) * fh]
            } else if code == -1 && has_start {
                &start_vals
            } else if code == -2 && has_row_end {
                &row_end_vals
            } else if code == -3 && has_end {
                &end_vals
            } else {
                assert!(
                    slice.iter().all(|&v| v == 0.0),
                    "expected exact 0.0 for row={row} code={code} s={has_start} r={has_row_end} e={has_end}"
                );
                continue;
            };
            assert_eq!(slice, want, "row={row} code={code}");
        }
    }
}

//! Hyper-connection stream entries (`streams.seismic`): the portable bodies
//! define the contract; native implementations are checked against them on
//! the host's GPU backend and on the CPU, at every row class of their
//! launches, at a small geometry and at Qwen3.8 Flash Next's (H 2560, four
//! streams, rank 320). The Sinkhorn site and its comb join are checked
//! against the formulas of DeepSeek V4.1 Flash's single pass, written here,
//! at its geometry (H 5120, four streams, 20 iterations); the site mixing by
//! its own pre and the streams' mean exit against GLM-5.3-Flash's
//! (transformers `Glm5NextTextHyperConnection`, `Glm5NextTextHyperHead`) at
//! its geometry (H 4096, four streams, 20 iterations).

mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "common/formation.rs"]
mod formation;
#[path = "common/tensors.rs"]
mod tensors;
use common::bound::gamma;
use evaluate::{activation, f32_arg, floats, portable, read_floats, row_regime, u32_arg, zeros};
use magnitude_kernels::entries::{
    attention_output, dense_output, repeat_rows, routed_experts, stream_collapse, stream_join,
    stream_mix_down, stream_mix_sinkhorn, stream_mix_up,
};
use seismic::{
    kernel::{KernelEntry, RowRegime},
    Device, Element, PrecisionContract, Tensor,
};
use seismic_lang::{registry, types::DType};

fn output(device: &Device, dtype: DType, shape: &[usize]) -> Tensor {
    Tensor::zeros(
        &seismic::Charges::tally(device),
        tensors::element(dtype),
        &shape.iter().map(|&x| x as u64).collect::<Vec<_>>(),
    )
    .unwrap()
}

/// Deterministic values in [-scale, scale).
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

fn bf16(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| registry::bf16_round(*v)).collect()
}

fn tensor(
    device: &seismic::Device,
    dtype: DType,
    shape: &[usize],
    values: &[f32],
) -> seismic::Tensor {
    tensors::tensor(
        device,
        dtype,
        &shape.iter().map(|&x| x as u64).collect::<Vec<_>>(),
        values,
    )
}

fn read(tensor: &Tensor, dtype: DType) -> Vec<f32> {
    tensors::read_floats(dtype, tensor)
}

/// CUDA, else Metal, then the CPU; a requested backend (Vulkan among them)
/// alone ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

/// Every value within `absolute + relative * |expected| (+ bounds[i])`:
/// the projections reassociate their sums, and F16-operand or rounded-weight
/// paths supply an additive per-element analytical bound.
fn assert_within_bounds(
    name: &str,
    actual: &[f32],
    expected: &[f64],
    absolute: f64,
    relative: f64,
    bounds: Option<&[f64]>,
) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let extra = bounds.map_or(0.0, |b| b[index]);
        let error = (f64::from(*actual) - expected).abs();
        assert!(
            actual.is_finite() && error <= absolute + relative * expected.abs() + extra,
            "{name}[{index}]: native {actual}, portable {expected}"
        );
    }
}

/// Every value within `absolute + relative * |portable|` of the portable
/// value: the projections reassociate their sums.
fn assert_close(name: &str, actual: &[f32], expected: &[f64], absolute: f64, relative: f64) {
    assert_within_bounds(name, actual, expected, absolute, relative, None);
}

/// Small and Qwen3.8 Flash Next geometries (H, S, R), and the row counts of
/// every launch class: GEMV (1, 2, 5), batched or 16-row GEMV (12), small
/// GEMM (17) and GEMM (70).
const GEOMETRIES: [(usize, usize, usize); 2] = [(256, 4, 64), (2560, 4, 320)];
const ROWS: [usize; 6] = [1, 2, 5, 12, 17, 70];
const EPSILON: f32 = 1e-6;

/// One case's inputs: streams of O(10) with per-stream scales, an F32 norm
/// near 1, bf16 low-rank weights and (C = 1) F32 inject weights.
struct Case {
    h: usize,
    s: usize,
    r: usize,
    c: usize,
    rows: usize,
    hidden: Vec<f32>,
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

impl Case {
    fn new((h, s, r): (usize, usize, usize), c: usize, rows: usize) -> Self {
        let width = s * h;
        let mut hidden = pattern(rows * width, 11 + rows as u32, 10.0);
        for (index, value) in hidden.iter_mut().enumerate() {
            *value *= 1.0 + (index % width / h) as f32;
        }
        Self {
            h,
            s,
            r,
            c,
            rows,
            hidden,
            norm: pattern(width, 3, 0.5).iter().map(|v| 1.0 + v).collect(),
            down: bf16(&pattern(r * width, 5, 0.04)),
            up: bf16(&pattern(width * r, 7, 0.2)),
            inject: pattern(c * s * width, 9, 0.03),
        }
    }

    fn width(&self) -> usize {
        self.s * self.h
    }

    fn scales(x: &[f32], s: usize, h: usize) -> Vec<f64> {
        (0..s)
            .map(|stream| {
                let squares: f64 = x[stream * h..(stream + 1) * h]
                    .iter()
                    .map(|v| f64::from(*v).powi(2))
                    .sum();
                1.0 / (squares / h as f64 + f64::from(EPSILON)).sqrt()
            })
            .collect()
    }

    fn down_spec(&self, precision: PrecisionContract) -> stream_mix_down::Spec {
        stream_mix_down::Spec {
            a: Element::bf16(),
            nw: Element::f32(),
            dw: Element::bf16(),
            iw: Element::f32(),
            has_inject: self.c != 0,
            has_inject_weight: self.c != 0,
            precision,
        }
    }
    fn up_spec(precision: PrecisionContract) -> stream_mix_up::Spec {
        stream_mix_up::Spec {
            a: Element::bf16(),
            nw: Element::f32(),
            uw: Element::bf16(),
            precision,
        }
    }

    /// Gamma for 64-element FP16 MMA blocks (`DENSE_F16_ACC`, `u_F16 = 2^-11`).
    fn gamma_f16_block(k: usize) -> f64 {
        let nu = (k.min(64) + 1) as f64 * 2f64.powi(-11);
        nu / (1.0 - nu)
    }

    /// Per inject value, the most a projection that rounds its F32 inject
    /// weights to the activation element (bf16, a relative 2^-8) moves it:
    /// `2 sigmoid(v / S)` changes by at most half of `v`'s change over S.
    fn inject_bounds(&self) -> Vec<f64> {
        let (s, h, width) = (self.s, self.h, self.width());
        let mut bounds = Vec::new();
        for row in 0..self.rows {
            let x = &self.hidden[row * width..(row + 1) * width];
            let scales = Self::scales(x, s, h);
            for output in 0..self.c * s {
                let magnitude: f64 = (0..width)
                    .map(|at| {
                        (f64::from(x[at])
                            * scales[at / h]
                            * f64::from(self.norm[at])
                            * f64::from(self.inject[output * width + at]))
                        .abs()
                    })
                    .sum();
                bounds.push(0.5 * magnitude * 2f64.powi(-8) / s as f64);
            }
        }
        bounds
    }

    /// Per `stream_mix_down` `low` output, the worst-case bound from CUDA's
    /// F16-operand / F16-accumulate GEMM (`OPERAND = 1` when `C = 0, M > 16`
    /// on SM120): `|(v * sigmoid(v))'| <= 1.1` over `width` columns.
    fn low_f16_bounds(&self) -> Vec<f64> {
        let (s, h, r, width) = (self.s, self.h, self.r, self.width());
        let gamma_f16 = Self::gamma_f16_block(width);
        let subnormal = width as f64 * 2f64.powi(-24);
        let mut bounds = Vec::with_capacity(self.rows * r);
        for row in 0..self.rows {
            let x = &self.hidden[row * width..(row + 1) * width];
            let scales = Self::scales(x, s, h);
            let normalized: Vec<f64> = (0..width)
                .map(|at| f64::from(x[at]) * scales[at / h] * f64::from(self.norm[at]))
                .collect();
            for output in 0..r {
                let abs_dot: f64 = (0..width)
                    .map(|at| (normalized[at] * f64::from(self.down[output * width + at])).abs())
                    .sum();
                bounds.push(1.1 * (gamma_f16 * abs_dot + subnormal) / s as f64);
            }
        }
        bounds
    }

    /// Per collapsed output, the worst-case bound from CUDA's F16-operand /
    /// F16-accumulate GEMM (`OPERAND = 1` on SM120, `mma_f16_acc` widening every
    /// 64 terms): `|sigmoid'(g)| <= 0.25`.
    fn partials_f16_bounds(&self, low: &[f64]) -> Vec<f64> {
        let (s, h, r, width) = (self.s, self.h, self.r, self.width());
        let gamma_f16 = Self::gamma_f16_block(r);
        let subnormal = r as f64 * 2f64.powi(-24);
        let mut bounds = Vec::with_capacity(self.rows * width);
        for row in 0..self.rows {
            let x = &self.hidden[row * width..(row + 1) * width];
            let scales = Self::scales(x, s, h);
            let row_low = &low[row * r..(row + 1) * r];
            let mut row_bounds = vec![0.0; h];
            for at in 0..width {
                let abs_dot: f64 = (0..r)
                    .map(|k| (row_low[k] * f64::from(self.up[at * r + k])).abs())
                    .sum();
                let normalized = f64::from(x[at]) * scales[at / h] * f64::from(self.norm[at]);
                row_bounds[at % h] +=
                    0.25 * (gamma_f16 * abs_dot + subnormal) * normalized.abs() / s as f64;
            }
            bounds.extend(row_bounds);
        }
        bounds
    }

    /// The portable bodies in the interpreter: (low, inject, inverse) of
    /// `stream_mix_down`, then the collapsed output of `stream_mix_up` over them.
    fn portable(&self) -> [Vec<f64>; 4] {
        let (s, h, r, m, width) = (self.s, self.h, self.r, self.rows, self.width());
        let dims = [("S", s), ("H", h), ("M", m), ("LR", r)];
        let mut args = vec![
            ("hidden", floats([m, s, h], &self.hidden)),
            ("norm", floats([s, h], &self.norm)),
            (
                "down_weight",
                activation(Element::bf16(), [r, width], &self.down),
            ),
            ("eps", f32_arg(EPSILON)),
            ("low", zeros(DType::BF16, [m, r])),
            ("inverse", zeros(DType::F32, [m, s])),
        ];
        let mut names = vec!["low", "inverse"];
        if self.c > 0 {
            args.push(("inject_weight", floats([s, width], &self.inject)));
            args.push(("inject", zeros(DType::F32, [m, s])));
            names.push("inject");
        }
        let down = portable::<stream_mix_down::Entry>(
            &self.down_spec(PrecisionContract::Exact),
            &dims,
            args,
            &names,
        );
        let up = portable::<stream_mix_up::Entry>(
            &Self::up_spec(PrecisionContract::Exact),
            &dims,
            vec![
                (
                    "low",
                    seismic_loop_ir::InterpArg::Tensor(down["low"].clone()),
                ),
                (
                    "up_weight",
                    activation(Element::bf16(), [width, r], &self.up),
                ),
                ("hidden", floats([m, s, h], &self.hidden)),
                ("norm", floats([s, h], &self.norm)),
                (
                    "inverse",
                    seismic_loop_ir::InterpArg::Tensor(down["inverse"].clone()),
                ),
                ("collapsed", zeros(DType::F32, [m, h])),
            ],
            &["collapsed"],
        );
        [
            read_floats(&down["low"]),
            down.get("inject").map(read_floats).unwrap_or_default(),
            read_floats(&down["inverse"]),
            read_floats(&up["collapsed"]),
        ]
        .map(|a| a.into_iter().map(f64::from).collect())
    }

    /// The bodies' recipe on the host, sums in F64: the reference at
    /// geometries the interpreter is too slow for. Its roundings to bf16 are
    /// the bodies' (the normalized streams, the low rows). `collapsed` sums
    /// the gated streams in ascending stream index order, matching `stream_mix_up`.
    fn host(&self) -> [Vec<f64>; 4] {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let round = |v: f64| f64::from(registry::bf16_round(v as f32));
        let (mut low, mut inject, mut inverse, mut collapsed) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for row in 0..rows {
            let x = &self.hidden[row * width..(row + 1) * width];
            let scales = Self::scales(x, s, h);
            inverse.extend(&scales);
            let normalized = (0..width)
                .map(|at| round(f64::from(x[at]) * scales[at / h] * f64::from(self.norm[at])))
                .collect::<Vec<_>>();
            let project = |weight: &[f32], output: usize| -> f64 {
                (0..width)
                    .map(|at| normalized[at] * f64::from(weight[output * width + at]))
                    .sum()
            };
            let row_low = (0..r)
                .map(|output| {
                    let v = project(&self.down, output) / s as f64;
                    round(v * sigmoid(v))
                })
                .collect::<Vec<_>>();
            for output in 0..self.c * s {
                inject.push(2.0 * sigmoid(project(&self.inject, output) / s as f64));
            }
            for column in 0..h {
                let mut acc = 0.0f64;
                for stream in 0..s {
                    let at = stream * h + column;
                    let gate: f64 = (0..r)
                        .map(|k| row_low[k] * f64::from(self.up[at * r + k]))
                        .sum();
                    let normalized = f64::from(x[at]) * scales[stream] * f64::from(self.norm[at]);
                    acc += sigmoid(gate) * normalized / s as f64;
                }
                collapsed.push(acc);
            }
            low.extend(row_low);
        }
        [low, inject, inverse, collapsed]
    }

    fn mixed(
        &self,
        device: &Device,
        regime: RowRegime,
        precision: PrecisionContract,
    ) -> [Vec<f32>; 3] {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let mut low = output(device, DType::BF16, &[rows, r]);
        let mut inverse = output(device, DType::F32, &[rows, s]);
        let inject_weight =
            (self.c > 0).then(|| tensor(device, DType::F32, &[s, width], &self.inject));
        let mut inject = (self.c > 0).then(|| output(device, DType::F32, &[rows, s]));
        device
            .prepare_kernel_with_regime::<stream_mix_down::Entry>(
                &self.down_spec(precision),
                regime,
            )
            .unwrap()
            .dispatch_in_place(&stream_mix_down::Args {
                hidden: &tensor(device, DType::F32, &[rows, s, h], &self.hidden),
                norm: &tensor(device, DType::F32, &[s, h], &self.norm),
                down_weight: &tensor(device, DType::BF16, &[r, width], &self.down),
                inject_weight: inject_weight.as_ref(),
                eps: EPSILON,
                low: &mut low,
                inject: inject.as_mut(),
                inverse: &mut inverse,
            })
            .unwrap();
        [
            read(&low, DType::BF16),
            inject.as_ref().map(tensors::read_f32).unwrap_or_default(),
            read(&inverse, DType::F32),
        ]
    }

    /// Use the reference low rows and scales so a first-stage error cannot mask an up-projection defect.
    fn gated(
        &self,
        device: &Device,
        expected: &[Vec<f64>; 4],
        precision: PrecisionContract,
    ) -> Vec<f32> {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let mut collapsed = output(device, DType::F32, &[rows, h]);
        device
            .prepare_kernel_with_regime::<stream_mix_up::Entry>(
                &Self::up_spec(precision),
                row_regime(rows),
            )
            .unwrap()
            .dispatch_in_place(&stream_mix_up::Args {
                low: &tensor(device, DType::BF16, &[rows, r], &narrow(&expected[0])),
                up_weight: &tensor(device, DType::BF16, &[width, r], &self.up),
                hidden: &tensor(device, DType::F32, &[rows, s, h], &self.hidden),
                inverse: &tensor(device, DType::F32, &[rows, s], &narrow(&expected[2])),
                norm: &tensor(device, DType::F32, &[s, h], &self.norm),
                collapsed: &mut collapsed,
            })
            .unwrap();
        read(&collapsed, DType::F32)
    }

    fn native(&self, device: &seismic::Device, expected: &[Vec<f64>; 4]) -> [Vec<f32>; 4] {
        let [low_rows, inject, inverse_rows] =
            self.mixed(device, row_regime(self.rows), PrecisionContract::Exact);
        let partials = self.gated(device, expected, PrecisionContract::Exact);
        [low_rows, inject, inverse_rows, partials]
    }
}

/// Every stage within its tolerance of `expected`: one bf16 rounding of a
/// low row may land on either side; the projections reassociate their sums.
fn assert_stages(
    label: &str,
    actual: &[Vec<f32>; 4],
    expected: &[Vec<f64>; 4],
    inject_bounds: &[f64],
) {
    let tolerances = [
        ("low", 1e-4, 1e-2),
        ("inverse", 0.0, 1e-5),
        ("collapsed", 1e-6, 1e-4),
    ];
    for ((name, absolute, relative), stage) in tolerances.into_iter().zip([0, 2, 3]) {
        assert_close(
            &format!("{label} {name}"),
            &actual[stage],
            &expected[stage],
            absolute,
            relative,
        );
    }
    assert_within_bounds(
        &format!("{label} inject"),
        &actual[1],
        &expected[1],
        1e-6,
        0.0,
        Some(inject_bounds),
    );
}

/// The host replica agrees with the portable bodies at the small geometry,
/// at every launch's row count, with and without inject values.
#[test]
fn host_replica_matches_portable_bodies() {
    for c in [1, 0] {
        for rows in ROWS {
            let case = Case::new(GEOMETRIES[0], c, rows);
            let portable = case.portable();
            let host = case.host();
            let label = format!("host vs portable C {c} M {rows}");
            for (stage, tolerance) in [(0, 1e-2), (1, 1e-6), (2, 1e-6), (3, 1e-5)] {
                assert_close(
                    &format!("{label} stage {stage}"),
                    &host[stage].iter().map(|v| *v as f32).collect::<Vec<_>>(),
                    &portable[stage],
                    1e-5,
                    tolerance,
                );
            }
        }
    }
}

/// The natives against the portable bodies at the small geometry and
/// against the host replica at Qwen3.8 Flash Next's.
#[test]
fn native_stream_mix_matches_portable_bodies() {
    let devices = devices();
    for geometry in GEOMETRIES {
        for c in [1, 0] {
            for rows in ROWS {
                let case = Case::new(geometry, c, rows);
                let (h, s, r) = geometry;
                seismic_native_tests::progress(format_args!(
                    "stream mix reference H {h} S {s} R {r} C {c} M {rows}"
                ));
                let expected = if geometry == GEOMETRIES[0] {
                    case.portable()
                } else {
                    case.host()
                };
                let bounds = case.inject_bounds();
                for device in &devices {
                    let label = format!("{:?} H {h} S {s} R {r} C {c} M {rows}", device.backend());
                    seismic_native_tests::progress(format_args!("stream mix {label}"));
                    assert_stages(&label, &case.native(device, &expected), &expected, &bounds);
                    if row_regime(rows) == RowRegime::Prefill {
                        let [low_f16, inject, inverse_f16] =
                            case.mixed(device, row_regime(rows), Default::default());
                        assert_within_bounds(
                            &format!("{label} default inject"),
                            &inject,
                            &expected[1],
                            1e-6,
                            0.,
                            Some(&bounds),
                        );
                        assert_within_bounds(
                            &format!("{label} default low"),
                            &low_f16,
                            &expected[0],
                            1e-4,
                            1e-2,
                            Some(&case.low_f16_bounds()),
                        );
                        assert_close(
                            &format!("{label} default inverse"),
                            &inverse_f16,
                            &expected[2],
                            0.0,
                            1e-5,
                        );
                    }
                    if row_regime(rows) == RowRegime::Prefill {
                        let partials_f16 = case.gated(device, &expected, Default::default());
                        assert_within_bounds(
                            &format!("{label} default partials"),
                            &partials_f16,
                            &expected[3],
                            1e-6,
                            1e-4,
                            Some(&case.partials_f16_bounds(&expected[0])),
                        );
                    }
                }
            }
        }
    }
}

/// On the CPU, the stream mixes split their weight rows (down | inject, and
/// up) evenly over one work item per pool participant (`device.units`).
/// Geometries set against the pool give items without rows (fewer weight
/// rows than participants), shares that cross the down | inject edge, an
/// empty inject segment, and shares of several `MAX_ROWS` blocks; each
/// matches the host replica, at one row and at several.
#[test]
fn cpu_stream_mix_row_shares_match_the_host_replica() {
    use seismic::device::DeviceValues;
    let Some(device) = seismic_native_tests::fresh_device(seismic::BackendName::Cpu) else {
        return;
    };
    let units = device.properties().value("units") as usize;
    for (geometry, c) in [
        ((32, 1, 4), 1),
        ((64, 2, 8 * units + 3), 1),
        ((64, 2, units / 2 + 1), 0),
        ((128, 4, 2 * units + 1), 1),
    ] {
        for rows in [1, 5] {
            let case = Case::new(geometry, c, rows);
            let expected = case.host();
            let (h, s, r) = geometry;
            let label = format!("Cpu H {h} S {s} R {r} C {c} M {rows} on {units} participants");
            assert_stages(
                &label,
                &case.native(&device, &expected),
                &expected,
                &case.inject_bounds(),
            );
        }
    }
}

fn repeated(device: &Device, rows: usize, h: usize, source: &[f32], scales: &[f32]) -> Vec<f32> {
    let mut result = output(device, DType::F32, &[rows, h * scales.len()]);
    device
        .prepare_kernel::<repeat_rows::Entry>(&repeat_rows::Spec {
            precision: Default::default(),
        })
        .unwrap()
        .dispatch_in_place(&repeat_rows::Args {
            rows: &tensor(device, DType::F32, &[rows, h], source),
            scales: &tensor(device, DType::F32, &[scales.len()], scales),
            result: &mut result,
        })
        .unwrap();
    read(&result, DType::F32)
}

#[test]
fn native_repeat_rows_matches_portable_body() {
    for device in devices() {
        for (h, rows, scales) in [
            (256usize, 1usize, vec![1.0f32; 4]),
            (2560, 70, vec![1.0, -0.5, 3.25, 0.0]),
        ] {
            let s = scales.len();
            let source = pattern(rows * h, 13, 30.0);
            let out = portable::<repeat_rows::Entry>(
                &repeat_rows::Spec {
                    precision: Default::default(),
                },
                &[("M", rows), ("H", h), ("S", s)],
                vec![
                    ("rows", floats([rows, h], &source)),
                    ("scales", floats([s], &scales)),
                    ("result", zeros(DType::F32, [rows, s * h])),
                ],
                &["result"],
            );
            let expected = read_floats(&out["result"]);
            let actual = repeated(&device, rows, h, &source, &scales);
            assert_eq!(actual.len(), rows * s * h);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{:?} repeat_rows[{index}]",
                    device.backend()
                );
            }
        }
    }
}

/// A NaN published by `repeat_rows`, whatever its sign, quietness and payload (the entry assigns
/// its F32 products itself), is the registry's one NaN.
#[test]
fn repeat_rows_publishes_every_nan_as_the_one_nan() {
    for device in devices() {
        let h = 8usize;
        let source = [
            0x7f80_0001u32,
            0xff80_0001,
            0x7fc0_1234,
            0xffc0_0000,
            0xffff_ffff,
            0x7fbf_ffff,
            0x3f80_0000,
            0x7f80_0000,
        ]
        .map(f32::from_bits)
        .to_vec();
        let scales = vec![1.0f32, -0.5];
        let actual = repeated(&device, 1, h, &source, &scales);
        assert_eq!(actual.len(), scales.len() * h);
        for (index, value) in actual.iter().enumerate() {
            if source[index % h].is_nan() {
                assert_eq!(
                    value.to_bits(),
                    0x7fc0_0000,
                    "{:?} repeat_rows[{index}]",
                    device.backend()
                );
            }
        }
    }
}

/// DeepSeek V4.1 Flash's mix sites: H, S, Sinkhorn iterations, and the
/// mixing's epsilon and RMS statistic's (`hc_eps`, `norm_eps`).
const V41: (usize, usize, usize) = (5120, 4, 20);
const V41_EPSILON: f32 = 1e-6;
const V41_NORM_EPSILON: f32 = 1e-20;

/// GLM-5.3-Flash's mix sites: H, S and Sinkhorn iterations (`hc_mult`,
/// `hc_sinkhorn_iters`), and the mixing's epsilon and its RMS statistic's
/// (`hc_eps`, `rms_norm_eps`).
const GLM: (usize, usize, usize) = (4096, 4, 20);
const GLM_EPSILONS: (f32, f32) = (1e-6, 1e-5);

/// One Sinkhorn site's weights: `function [(2 + S) S, S H]`, `base`,
/// `scale [3]`, at magnitudes that put every mix at O(1), and its mixing's
/// epsilon and RMS statistic's epsilon.
struct Sinkhorn {
    function: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
    epsilons: (f32, f32),
}

impl Sinkhorn {
    fn new(h: usize, s: usize, seed: u32) -> Self {
        Self::with_epsilons(h, s, seed, (V41_EPSILON, V41_NORM_EPSILON))
    }

    fn with_epsilons(h: usize, s: usize, seed: u32, epsilons: (f32, f32)) -> Self {
        let mixes = (2 + s) * s;
        Self {
            function: pattern(mixes * s * h, seed, 4.0 / ((s * h) as f32).sqrt()),
            base: pattern(mixes, seed + 1, 1.0),
            scale: vec![0.6, 0.9, 1.7],
            epsilons,
        }
    }

    /// The site of the streams `x [rows, S H]` mixing its input by the
    /// previous site's `previous [rows, S]` (V4.1), or by its own pre
    /// (none: GLM's `collapsed = Σ pre·X` with this site's pre), by the
    /// map's formulas (engine-map §6) in F64: the sublayer input
    /// `[rows, H]`, pre `[rows, S]` and the join row post | comb
    /// `[rows, S + S²]`.
    fn reference(
        &self,
        x: &[f64],
        previous: Option<&[f64]>,
        h: usize,
        s: usize,
        iterations: usize,
    ) -> [Vec<f64>; 3] {
        let (width, mixes) = (s * h, (2 + s) * s);
        let (epsilon, norm_epsilon) = (f64::from(self.epsilons.0), f64::from(self.epsilons.1));
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let (mut input, mut pre, mut join) = (Vec::new(), Vec::new(), Vec::new());
        for (row, x) in x.chunks_exact(width).enumerate() {
            let rms =
                1.0 / (x.iter().map(|v| v * v).sum::<f64>() / width as f64 + norm_epsilon).sqrt();
            let m = (0..mixes)
                .map(|j| {
                    let weights = &self.function[j * width..(j + 1) * width];
                    weights
                        .iter()
                        .zip(x)
                        .map(|(w, v)| f64::from(*w) * v)
                        .sum::<f64>()
                        * rms
                })
                .collect::<Vec<_>>();
            let (scale, base) = (
                |i: usize| f64::from(self.scale[i]),
                |i: usize| f64::from(self.base[i]),
            );
            pre.extend((0..s).map(|i| sigmoid(m[i] * scale(0) + base(i)) + epsilon));
            join.extend((0..s).map(|i| 2.0 * sigmoid(m[s + i] * scale(1) + base(s + i))));
            let mut comb = vec![vec![0.0f64; s]; s];
            for (source, values) in comb.iter_mut().enumerate() {
                for (target, value) in values.iter_mut().enumerate() {
                    let at = 2 * s + source * s + target;
                    *value = m[at] * scale(2) + base(at);
                }
                let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = values.iter().map(|v| (v - maximum).exp()).sum();
                for value in values.iter_mut() {
                    *value = (*value - maximum).exp() / total + epsilon;
                }
            }
            let columns = |comb: &mut Vec<Vec<f64>>| {
                for target in 0..s {
                    let sum: f64 = comb.iter().map(|values| values[target]).sum();
                    for values in comb.iter_mut() {
                        values[target] /= sum + epsilon;
                    }
                }
            };
            for sweep in 0..iterations {
                if sweep > 0 {
                    for values in comb.iter_mut() {
                        let sum: f64 = values.iter().sum();
                        for value in values.iter_mut() {
                            *value /= sum + epsilon;
                        }
                    }
                }
                columns(&mut comb);
            }
            join.extend(comb.iter().flatten());
            let carried = match previous {
                Some(previous) => &previous[row * s..(row + 1) * s],
                None => &pre[row * s..(row + 1) * s],
            };
            input.extend((0..h).map(|column| {
                (0..s)
                    .map(|stream| carried[stream] * x[stream * h + column])
                    .sum::<f64>()
            }));
        }
        [input, pre, join]
    }

    /// `stream_mix_sinkhorn` on `device`, mixing by `previous` (P = 1) or
    /// by the site's own pre (none, P = 0): input, pre (empty under P = 0)
    /// and the join row.
    fn native(
        &self,
        device: &seismic::Device,
        x: &[f32],
        previous: Option<&[f32]>,
        rows: usize,
        (h, s, n): (usize, usize, usize),
    ) -> [Vec<f32>; 3] {
        let mixes = (2 + s) * s;
        let previous = previous.map(|values| tensor(device, DType::F32, &[rows, s], values));
        let mut carried = previous
            .as_ref()
            .map(|_| output(device, DType::F32, &[rows, s]));
        let mut input = output(device, DType::F32, &[rows, h]);
        let mut post = output(device, DType::F32, &[rows, s]);
        let mut comb = output(device, DType::F32, &[rows, s, s]);
        device
            .prepare_kernel_with_regime::<stream_mix_sinkhorn::Entry>(
                &site_spec(previous.is_some()),
                row_regime(rows),
            )
            .unwrap()
            .dispatch_in_place(&stream_mix_sinkhorn::Args {
                hidden: &tensor(device, DType::F32, &[rows, s, h], x),
                previous: previous.as_ref(),
                function: &tensor(device, DType::F32, &[mixes, s * h], &self.function),
                base: &tensor(device, DType::F32, &[mixes], &self.base),
                scale: &tensor(device, DType::F32, &[3], &self.scale),
                eps: self.epsilons.0,
                norm_eps: self.epsilons.1,
                iterations: n.try_into().unwrap(),
                input: &mut input,
                carried: carried.as_mut(),
                join_post: &mut post,
                join_comb: &mut comb,
            })
            .unwrap();
        [
            tensors::read_f32(&input),
            carried.as_ref().map(tensors::read_f32).unwrap_or_default(),
            join_rows(&tensors::read_f32(&post), &tensors::read_f32(&comb), s),
        ]
    }
}

fn site_spec(carries: bool) -> stream_mix_sinkhorn::Spec {
    stream_mix_sinkhorn::Spec {
        has_previous: carries,
        has_carried: carries,
        precision: Default::default(),
    }
}

/// The independent host reference orders post followed by source-major combinations per row.
fn join_rows(post: &[f32], comb: &[f32], s: usize) -> Vec<f32> {
    assert_eq!(comb.len(), post.len() * s);
    post.chunks_exact(s)
        .zip(comb.chunks_exact(s * s))
        .flat_map(|(p, c)| p.iter().chain(c))
        .copied()
        .collect()
}

fn join_native(
    device: &Device,
    x: &[f32],
    y: &Tensor,
    join: &[f32],
    rows: usize,
    s: usize,
    h: usize,
) -> Vec<f32> {
    use stream_join::StreamJoinMode;
    let width = join.len() / rows;
    let mode = if width == 0 {
        StreamJoinMode::Single
    } else if width == s {
        StreamJoinMode::Diagonal
    } else {
        assert_eq!(width, s + s * s);
        StreamJoinMode::Sinkhorn
    };
    let post = (width > 0).then(|| {
        tensor(
            device,
            DType::F32,
            &[rows, s],
            &join
                .chunks_exact(width)
                .flat_map(|r| r[..s].iter())
                .copied()
                .collect::<Vec<_>>(),
        )
    });
    let comb = (width > s).then(|| {
        tensor(
            device,
            DType::F32,
            &[rows, s, s],
            &join
                .chunks_exact(width)
                .flat_map(|r| r[s..].iter())
                .copied()
                .collect::<Vec<_>>(),
        )
    });
    let mut result = output(device, DType::F32, &[rows, s, h]);
    device
        .prepare_kernel_with_regime::<stream_join::Entry>(
            &stream_join::Spec {
                mode,
                has_post: post.is_some(),
                has_comb: comb.is_some(),
                precision: PrecisionContract::Exact,
            },
            row_regime(rows),
        )
        .unwrap()
        .dispatch_in_place(&stream_join::Args {
            residual: &tensor(device, DType::F32, &[rows, s, h], x),
            y,
            post: post.as_ref(),
            comb: comb.as_ref(),
            result: &mut result,
        })
        .unwrap();
    tensors::read_f32(&result)
}

/// The sublayer's projection that the join scatters: `attention_output`'s
/// gated rows `[rows, Q, W]` and bf16 output weight `[H, Q W]`, with `y`
/// its F64 product rounded to bf16 as the entry publishes it (A = bf16).
struct Projection {
    q: usize,
    w: usize,
    gated: Vec<f32>,
    weight: Vec<f32>,
}

impl Projection {
    fn new(h: usize, rows: usize, seed: u32) -> Self {
        let (q, w) = (2, 64);
        Self {
            q,
            w,
            gated: bf16(&pattern(rows * q * w, seed, 1.0)),
            weight: bf16(&pattern(h * q * w, seed + 1, 0.3)),
        }
    }

    fn y(&self, h: usize, rows: usize) -> Vec<f64> {
        let k = self.q * self.w;
        (0..rows * h)
            .map(|at| {
                let (row, column) = (at / h, at % h);
                let sum: f64 = (0..k)
                    .map(|i| {
                        f64::from(self.gated[row * k + i]) * f64::from(self.weight[column * k + i])
                    })
                    .sum();
                f64::from(registry::bf16_round(sum as f32))
            })
            .collect()
    }

    /// The streams `x` joined with `y` through `join` (post | comb):
    /// `X'[d] = sum_s comb[s, d] X[s] + post[d] y`, in F64.
    fn reference(x: &[f64], join: &[f64], y: &[f64], h: usize, s: usize) -> Vec<f64> {
        let (width, row_join) = (s * h, s + s * s);
        let mut joined = Vec::with_capacity(x.len());
        for (row, x) in x.chunks_exact(width).enumerate() {
            let join = &join[row * row_join..(row + 1) * row_join];
            for target in 0..s {
                for column in 0..h {
                    let mixed: f64 = (0..s)
                        .map(|source| join[s + source * s + target] * x[source * h + column])
                        .sum();
                    joined.push(mixed + join[target] * y[row * h + column]);
                }
            }
        }
        joined
    }

    /// `attention_output` on `device` joining into the streams `x` with
    /// the join row `join` (IN = S + S²).
    fn native(
        &self,
        device: &seismic::Device,
        x: &[f32],
        join: &[f32],
        rows: usize,
        h: usize,
        s: usize,
    ) -> Vec<f32> {
        let mut y = output(device, DType::F32, &[rows, h]);
        device
            .prepare_kernel_with_regime::<attention_output::Entry>(
                &attention_output::Spec {
                    a: Element::bf16(),
                    ow: Element::bf16(),
                    unrounded: false,
                    has_output_scale: false,
                    has_output_bound: false,
                    precision: PrecisionContract::Exact,
                },
                row_regime(rows),
            )
            .unwrap()
            .dispatch_in_place(&attention_output::Args {
                hidden: &output(device, DType::F32, &[rows, h]),
                gated: &tensor(device, DType::BF16, &[rows, self.q, self.w], &self.gated),
                output_weight: &tensor(device, DType::BF16, &[h, self.q * self.w], &self.weight),
                output_scale: None,
                output_bound: None,
                out: &mut y,
            })
            .unwrap();
        join_native(device, x, &y, join, rows, s, h)
    }
}

fn narrow(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

/// The previous site's pre before the first site: one-hot on stream 0.
fn entry_pre(rows: usize, s: usize) -> Vec<f64> {
    (0..rows * s)
        .map(|at| if at % s == 0 { 1.0 } else { 0.0 })
        .collect()
}

/// The portable `stream_mix_sinkhorn` gives the formulas' site at a small
/// geometry over two consecutive sites: mixing by the previous site's pre,
/// the second reading the first's (P = 1), and each mixing by its own,
/// carrying none (P = 0).
#[test]
fn portable_sinkhorn_site_matches_the_single_pass_formulas() {
    let (h, s, n, rows) = (64, 4, V41.2, 3);
    let width = s * h;
    let x = pattern(rows * width, 21, 3.0);
    for carries in [true, false] {
        let mut carried = carries.then(|| narrow(&entry_pre(rows, s)));
        for seed in [31, 41] {
            let site = Sinkhorn::new(h, s, seed);
            let mixes = (2 + s) * s;
            let mut inputs = vec![
                ("hidden", floats([rows, s, h], &x)),
                ("function", floats([mixes, width], &site.function)),
                ("base", floats([mixes], &site.base)),
                ("scale", floats([3], &site.scale)),
                ("eps", f32_arg(V41_EPSILON)),
                ("norm_eps", f32_arg(V41_NORM_EPSILON)),
                ("iterations", u32_arg(n.try_into().unwrap())),
                ("input", zeros(DType::F32, [rows, h])),
                ("join_post", zeros(DType::F32, [rows, s])),
                ("join_comb", zeros(DType::F32, [rows, s, s])),
            ];
            let mut names = vec!["input", "join_post", "join_comb"];
            if let Some(values) = &carried {
                inputs.push(("previous", floats([rows, s], values)));
                inputs.push(("carried", zeros(DType::F32, [rows, s])));
                names.push("carried");
            }
            let obs = portable::<stream_mix_sinkhorn::Entry>(
                &site_spec(carries),
                &[("M", rows), ("H", h), ("S", s)],
                inputs,
                &names,
            );
            let portable = [
                read_floats(&obs["input"]),
                obs.get("carried").map(read_floats).unwrap_or_default(),
                join_rows(
                    &read_floats(&obs["join_post"]),
                    &read_floats(&obs["join_comb"]),
                    s,
                ),
            ];
            let x64 = x.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
            let carried64 = carried
                .as_ref()
                .map(|carried| carried.iter().map(|v| f64::from(*v)).collect::<Vec<_>>());
            let [input, pre, join] = site.reference(&x64, carried64.as_deref(), h, s, n);
            // The site publishes its pre only for a next site to read.
            let pre = if carries { pre } else { Vec::new() };
            for (name, (actual, expected)) in ["input", "pre", "join"]
                .into_iter()
                .zip(portable.iter().zip([&input, &pre, &join]))
            {
                assert_close(
                    &format!("portable carries {carries} seed {seed} {name}"),
                    actual,
                    expected,
                    1e-6,
                    1e-5,
                );
            }
            carried = carries.then(|| portable[1].clone());
        }
    }
}

/// The natives at V4.1's geometry, for decode rows (split across
/// threadgroups, to the last decode row) and prefill rows, over two
/// consecutive sites joined by the comb scatter, the second site reading
/// the streams and pre the first left: each site's input, pre and join row,
/// the joined streams, and the exit's collapse by the last pre, against the
/// formulas over the natives' inputs.
#[test]
fn native_sinkhorn_sites_and_comb_join_match_the_single_pass_formulas() {
    check_sinkhorn_sites(
        V41,
        (V41_EPSILON, V41_NORM_EPSILON),
        true,
        &[1, 2, 7, 8, 20],
    );
}

/// Prefill rows in the GPU natives' row tiles (16 rows, two a simdgroup): 9
/// rows, the fewest past the decode rows, one partial tile whose second rows
/// only its first simdgroup holds; 17, a whole tile and a tile of one row.
#[test]
fn native_sinkhorn_prefill_tiles_match_the_single_pass_formulas() {
    check_sinkhorn_sites(V41, (V41_EPSILON, V41_NORM_EPSILON), true, &[9, 17]);
}

/// The natives at GLM-5.3-Flash's geometry, each site mixing by its own pre
/// and carrying none (`SinkhornInput::OwnSite`), and the exit the streams'
/// mean (`ExitSite::Mean`), as
/// [`native_sinkhorn_sites_and_comb_join_match_the_single_pass_formulas`]:
/// one decode row, the last decode row, and the two prefill tilings.
#[test]
fn native_own_site_sinkhorn_sites_and_mean_exit_match_the_formulas() {
    check_sinkhorn_sites(GLM, GLM_EPSILONS, false, &[1, 8, 9, 17]);
}

/// The mean exit at a stream count that is not a power of two, where
/// `1 / S` is no F32 value and a scale by it would round twice: only the
/// summed-then-divided form (`stream_collapse` at P = 0) collapses bit
/// for bit, which this asserts at three streams, over one decode row and
/// both prefill tilings. Its sites also exercise the Sinkhorn comb at an
/// odd S, whose `[S, S]` sweeps no native can tile by powers of two.
#[test]
fn native_mean_exit_collapses_three_streams_exactly() {
    let (h, _, iterations) = GLM;
    check_sinkhorn_sites((h, 3, iterations), GLM_EPSILONS, false, &[1, 9, 17]);
}

/// Two consecutive Sinkhorn sites at `geometry` (H, S, iterations) under
/// `epsilons`, at each of `row_counts`, each joined by the comb scatter and
/// the second reading the streams the first left: with `carries`, each
/// mixing by the previous site's pre (the first by the one-hot entry pre)
/// and the exit collapsing by the last site's; else each mixing by its own,
/// publishing none, and the exit the streams' mean (`stream_collapse` at
/// P = 0, reading no pre). Each site's input, pre and join row and the joined streams
/// are checked against the formulas in F64 over the natives' inputs; the
/// last pre's collapse within the F32 sum's bound, and the mean exactly
/// as F32 sums the streams in order and divides by S.
fn check_sinkhorn_sites(
    geometry: (usize, usize, usize),
    epsilons: (f32, f32),
    carries: bool,
    row_counts: &[usize],
) {
    let (h, s, n) = geometry;
    let width = s * h;
    let sites = [51, 61].map(|seed| Sinkhorn::with_epsilons(h, s, seed, epsilons));
    for &rows in row_counts {
        let mut x = pattern(rows * width, 71 + rows as u32, 2.0);
        for (index, value) in x.iter_mut().enumerate() {
            *value *= 1.0 + (index % width / h) as f32;
        }
        let projections = [Projection::new(h, rows, 81), Projection::new(h, rows, 91)];
        for device in devices() {
            let label = |stage: &str| format!("{:?} M {rows} {stage}", device.backend());
            let (mut streams, mut pre) = (x.clone(), carries.then(|| narrow(&entry_pre(rows, s))));
            for (index, (site, projection)) in sites.iter().zip(&projections).enumerate() {
                let wide =
                    |values: &[f32]| values.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
                let mut expected = site.reference(
                    &wide(&streams),
                    pre.as_deref().map(wide).as_deref(),
                    h,
                    s,
                    n,
                );
                let actual = site.native(&device, &streams, pre.as_deref(), rows, geometry);
                if !carries {
                    // The site publishes no pre for a next site.
                    expected[1].clear();
                }
                for (name, (actual, expected)) in ["input", "pre", "join"]
                    .into_iter()
                    .zip(actual.iter().zip(&expected))
                {
                    assert_close(
                        &label(&format!("site {index} {name}")),
                        actual,
                        expected,
                        1e-5,
                        1e-5,
                    );
                }
                let y = projection.y(h, rows);
                let joined = Projection::reference(&wide(&streams), &expected[2], &y, h, s);
                let actual_joined = projection.native(&device, &streams, &actual[2], rows, h, s);
                assert_eq!(actual_joined.len(), joined.len());
                for (at, (actual, expected)) in actual_joined.iter().zip(&joined).enumerate() {
                    // The comb's error over the streams, and one bf16
                    // rounding of y landing on its other side: post (< 2)
                    // times an ulp of y (at most 2^-7 |y|).
                    let row = at / width;
                    let streams = &streams[row * width..(row + 1) * width];
                    let magnitude: f64 = (0..s)
                        .map(|source| f64::from(streams[source * h + at % h].abs()))
                        .sum();
                    let bound = 1e-5 * magnitude + 2.0 * y[row * h + at % h].abs() * 2f64.powi(-7);
                    assert!(
                        (f64::from(*actual) - expected).abs() <= 1e-6 + bound,
                        "{}[{at}]: native {actual}, expected {expected}, bound {bound}",
                        label(&format!("site {index} joined"))
                    );
                }
                streams = actual_joined;
                pre = carries.then(|| actual[1].clone());
            }
            let collapsed = collapse_native(&device, &streams, pre.as_deref(), rows, h, s);
            let stream = |row: usize, stream: usize, column: usize| {
                streams[row * width + stream * h + column]
            };
            for (at, actual) in collapsed.iter().enumerate() {
                let (row, column) = (at / h, at % h);
                if let Some(weights) = &pre {
                    let terms = (0..s)
                        .map(|from| {
                            f64::from(weights[row * s + from])
                                * f64::from(stream(row, from, column))
                        })
                        .collect::<Vec<_>>();
                    let (expected, bound) = (
                        terms.iter().sum::<f64>(),
                        gamma(s) * terms.iter().map(|term| term.abs()).sum::<f64>(),
                    );
                    assert!(
                        (f64::from(*actual) - expected).abs() <= bound,
                        "{}[{at}]: native {actual}, expected {expected}, bound {bound}",
                        label("exit by the last pre")
                    );
                } else {
                    let mean =
                        (0..s).fold(0.0f32, |sum, from| sum + stream(row, from, column)) / s as f32;
                    assert_eq!(
                        actual.to_bits(),
                        mean.to_bits(),
                        "{}[{at}]",
                        label("mean exit")
                    );
                }
            }
        }
    }
}

/// `stream_collapse` on `device`: the streams `[rows, S, H]` collapsed by
/// the last site's `pre [rows, S]` (P = 1), or into their mean without one
/// (P = 0).
fn collapse_native(
    device: &seismic::Device,
    streams: &[f32],
    pre: Option<&[f32]>,
    rows: usize,
    h: usize,
    s: usize,
) -> Vec<f32> {
    let pre = pre.map(|values| tensor(device, DType::F32, &[rows, s], values));
    let mut result = output(device, DType::F32, &[rows, h]);
    device
        .prepare_kernel_with_regime::<stream_collapse::Entry>(
            &stream_collapse::Spec {
                has_pre: pre.is_some(),
                precision: PrecisionContract::Exact,
            },
            row_regime(rows),
        )
        .unwrap()
        .dispatch_in_place(&stream_collapse::Args {
            hidden: &tensor(device, DType::F32, &[rows, s, h], streams),
            pre: pre.as_ref(),
            result: &mut result,
        })
        .unwrap();
    tensors::read_f32(&result)
}

/// Each value of `actual` against the F64 `expected`: a NaN where it is a
/// NaN, the same infinity where it is one, else within `bound[i]`.
fn assert_ieee_close(name: &str, actual: &[f32], expected: &[f64], bound: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, ((actual, expected), bound)) in actual.iter().zip(expected).zip(bound).enumerate() {
        let actual = f64::from(*actual);
        let agrees = if expected.is_nan() {
            actual.is_nan()
        } else if expected.is_infinite() {
            actual == *expected
        } else {
            (actual - expected).abs() <= *bound
        };
        assert!(
            agrees,
            "{name}[{index}]: native {actual}, expected {expected}, bound {bound}"
        );
    }
}

/// `stream_join`'s formula in F64 (`scatter`): for each stream d of each
/// row, `X'[d] = (IN > SN: sum_s comb[s, d] X[s], else X[d]) + y (IN = 0)
/// or y inject[d]`, and its terms' magnitude sum.
fn join_reference(
    residual: &[f32],
    y: &[f32],
    inject: &[f32],
    (h, sn, width): (usize, usize, usize),
) -> (Vec<f64>, Vec<f64>) {
    let rows = y.len() / h;
    let (mut joined, mut magnitude) = (Vec::new(), Vec::new());
    for row in 0..rows {
        let x = |s: usize, column: usize| f64::from(residual[row * sn * h + s * h + column]);
        let at = |i: usize| f64::from(inject[row * width + i]);
        for stream in 0..sn {
            for column in 0..h {
                let mut terms = Vec::new();
                if width > sn {
                    terms.extend(
                        (0..sn).map(|source| at(sn + source * sn + stream) * x(source, column)),
                    );
                } else {
                    terms.push(x(stream, column));
                }
                let value = f64::from(y[row * h + column]);
                terms.push(if width == 0 {
                    value
                } else {
                    value * at(stream)
                });
                joined.push(terms.iter().sum());
                magnitude.push(terms.iter().map(|term| term.abs()).sum());
            }
        }
    }
    (joined, magnitude)
}

/// `stream_join` on the host's GPU backend and the CPU against its F64 formula, in every join
/// form (`IN` = 0 of one stream, `IN = SN` and the comb's `IN = SN + SN²`, at
/// one and four streams) and at decode and prefill rows, over adversarial
/// values: sums that cancel to near zero (each row's last column is set so
/// its F64 join is about zero, every term large), NaN and both infinities in
/// the streams, the output and the inject row (a comb of zero times an
/// infinite stream gives NaN, as the formula does), and ordinary values.
/// Finite values agree within the F32 sum's bound ([`gamma`]).
#[test]
fn native_stream_join_matches_its_formula_on_adversarial_values() {
    let h = 256;
    for (sn, width) in [(1, 0), (1, 1), (1, 2), (4, 4), (4, 20)] {
        for rows in [1usize, 3, 70] {
            let mut residual = pattern(rows * sn * h, 101 + sn as u32, 8.0);
            let mut y = pattern(rows * h, 103 + width as u32, 8.0);
            let mut inject = pattern(rows * width, 107, 2.0);
            // The near-zero sums: the last column of each row's stream 0
            // made to cancel, every term of magnitude near 8.
            for row in 0..rows {
                let column = h - 1;
                let x = |s: usize| f64::from(residual[row * sn * h + s * h + column]);
                let at = |i: usize| f64::from(inject[row * width + i]);
                let mixed = if width > sn {
                    (0..sn)
                        .map(|source| at(sn + source * sn) * x(source))
                        .sum::<f64>()
                } else {
                    x(0)
                };
                let factor = if width == 0 { 1.0 } else { at(0) };
                if factor.abs() > 1e-3 {
                    y[row * h + column] = (-mixed / factor) as f32;
                }
            }
            // Non-finite values, in the streams, the output and the inject
            // row, on separate columns of row 0.
            residual[3] = f32::NAN;
            residual[5] = f32::INFINITY;
            residual[(sn - 1) * h + 7] = f32::NEG_INFINITY;
            y[9] = f32::INFINITY;
            y[11] = f32::NAN;
            if width > 0 {
                inject[0] = if width > sn { 0.75 } else { f32::INFINITY };
                inject[width - 1] = f32::NAN;
            }
            if width > sn {
                // A zero comb entry against an infinite stream: NaN.
                inject[sn] = 0.0;
            }
            let (expected, magnitude) = join_reference(&residual, &y, &inject, (h, sn, width));
            let bound = magnitude
                .iter()
                .map(|m| gamma(sn + 1) * m)
                .collect::<Vec<_>>();
            for device in devices() {
                let joined = join_native(
                    &device,
                    &residual,
                    &tensor(&device, DType::F32, &[rows, h], &y),
                    &inject,
                    rows,
                    sn,
                    h,
                );
                assert_ieee_close(
                    &format!(
                        "{:?} stream_join SN {sn} IN {width} M {rows}",
                        device.backend()
                    ),
                    &joined,
                    &expected,
                    &bound,
                );
            }
        }
    }
}

/// `stream_collapse` (the exit over Sinkhorn streams) on the host's GPU
/// backend and the CPU against `sum_s pre[s] X[s]` in F64 at V4.1's width, within the F32 sum's
/// bound, at decode and prefill rows.
#[test]
fn native_stream_collapse_matches_its_formula() {
    let (h, s) = (V41.0, V41.1);
    for rows in [1usize, 2, 20] {
        let x = pattern(rows * s * h, 113 + rows as u32, 4.0);
        let pre = pattern(rows * s, 127, 1.0)
            .iter()
            .map(|v| v.abs() + 1e-6)
            .collect::<Vec<_>>();
        let (mut expected, mut bound) = (Vec::new(), Vec::new());
        for row in 0..rows {
            for column in 0..h {
                let terms = (0..s)
                    .map(|stream| {
                        f64::from(pre[row * s + stream])
                            * f64::from(x[row * s * h + stream * h + column])
                    })
                    .collect::<Vec<_>>();
                expected.push(terms.iter().sum::<f64>());
                bound.push(gamma(s) * terms.iter().map(|term| term.abs()).sum::<f64>());
            }
        }
        for device in devices() {
            assert_ieee_close(
                &format!("{:?} stream_collapse M {rows}", device.backend()),
                &collapse_native(&device, &x, Some(&pre), rows, h, s),
                &expected,
                &bound,
            );
        }
    }
}

/// The exit's mean (`stream_collapse` at P = 0) is exactly `Σ_s X[s] / S`
/// as F32 sums the streams in order and divides by S, bit for bit, for
/// stream counts that are powers of two and those that are not (where 1/S
/// is inexact, so a collapse weighted by 1/S would differ).
#[test]
fn native_stream_mean_is_exact_for_any_stream_count() {
    let h = 257;
    for s in [1usize, 2, 3, 4, 5, 6, 7, 8, 12] {
        for rows in [1usize, 3] {
            let x = pattern(rows * s * h, 211 + (rows * s) as u32, 4.0);
            for device in devices() {
                let mean = collapse_native(&device, &x, None, rows, h, s);
                for (at, actual) in mean.iter().enumerate() {
                    let (row, column) = (at / h, at % h);
                    let expected = (0..s)
                        .fold(0.0f32, |sum, from| sum + x[row * s * h + from * h + column])
                        / s as f32;
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{:?} mean S {s} M {rows}[{at}]",
                        device.backend()
                    );
                }
            }
        }
    }
}

/// Metal's or CUDA's `stream_mix_sinkhorn` at V4.1's geometry (S 4, H 5120)
/// at decode rows: one row at 20 Sinkhorn iterations and at none (their
/// difference the normalizations' serial cost), and the last decode row
/// count at 20; and at V4.1's prefill shape, a 2048-token prompt's rows at
/// 20. Each call reads one of 32 function matrices (63 MB), so they stream
/// from memory as a step's layers do. Interleaved round by round, best batch
/// of each.
#[test]
#[ignore = "timing"]
fn native_sinkhorn_split_timing() {
    use seismic::BackendName::{Cuda, Metal};
    let Some(device) = seismic_native_tests::devices(&[Cuda, Metal])
        .into_iter()
        .next()
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, s, n) = V41;
    let mixes = (2 + s) * s;
    let functions = (0..32u32)
        .map(|copy| {
            tensor(
                &device,
                DType::F32,
                &[mixes, s * h],
                &pattern(mixes * s * h, 300 + copy, 0.01),
            )
        })
        .collect::<Vec<_>>();
    let base = tensor(&device, DType::F32, &[mixes], &pattern(mixes, 52, 1.0));
    let scale = tensor(&device, DType::F32, &[3], &[0.6, 0.9, 1.7]);
    let kernel = device
        .prepare_kernel::<stream_mix_sinkhorn::Entry>(&site_spec(true))
        .unwrap();
    // (rows, iterations)
    let cases = [(1usize, n), (1, 0), (8, n), (2048, n)];
    let rows_of = |rows: usize| {
        (
            tensor(
                &device,
                DType::F32,
                &[rows, s, h],
                &pattern(rows * s * h, 71, 2.0),
            ),
            tensor(
                &device,
                DType::F32,
                &[rows, s],
                &narrow(&entry_pre(rows, s)),
            ),
            seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[rows as u64, h as u64])
                .unwrap(),
            seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[rows as u64, s as u64])
                .unwrap(),
            output(&device, DType::F32, &[rows, s]),
            output(&device, DType::F32, &[rows, s, s]),
        )
    };
    let mut tensors = cases
        .iter()
        .map(|&(rows, _)| rows_of(rows))
        .collect::<Vec<_>>();
    const CALLS: u32 = 64;
    let mut best = vec![std::time::Duration::MAX; cases.len()];
    for _ in 0..10 {
        for ((&(_, iterations), (hidden, previous, input, pre, post, comb)), best) in
            cases.iter().zip(&mut tensors).zip(&mut best)
        {
            let mut batch = device.batch();
            for call in 0..CALLS as usize {
                batch
                    .enqueue(
                        &kernel,
                        &stream_mix_sinkhorn::Args {
                            hidden: &*hidden,
                            previous: Some(&*previous),
                            function: &functions[call % functions.len()],
                            base: &base,
                            scale: &scale,
                            input,
                            carried: Some(pre),
                            join_post: post,
                            join_comb: comb,
                            eps: V41_EPSILON,
                            norm_eps: V41_NORM_EPSILON,
                            iterations: u32::try_from(iterations).unwrap(),
                        },
                        &Default::default(),
                    )
                    .unwrap();
            }
            let started = std::time::Instant::now();
            batch.submit_with_charges(&charges).unwrap().wait().unwrap();
            *best = (*best).min(started.elapsed() / CALLS);
        }
    }
    let function_bytes = (mixes * s * h * 4) as f64;
    for ((rows, iterations), best) in cases.iter().zip(&best) {
        println!(
            "{:?} M {rows} iterations {iterations:>2}: {:>7.1} us, {:>6.1} GB/s of the function matrix",
            device.backend(),
            best.as_secs_f64() * 1e6,
            function_bytes / best.as_secs_f64() / 1e9
        );
    }
}

/// Exact arithmetic must survive the choice between a general and a
/// row-specialized schedule for every low-rank output, including injections.
#[test]
fn metal_stream_mix_down_exact_regimes_agree_bitwise() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    for geometry in GEOMETRIES {
        for c in [1, 0] {
            for rows in ROWS
                .into_iter()
                .filter(|&m| matches!(row_regime(m), RowRegime::Decode | RowRegime::Verify))
            {
                let case = Case::new(geometry, c, rows);
                let [a, b] = [RowRegime::General, row_regime(rows)]
                    .map(|regime| case.mixed(&device, regime, PrecisionContract::Exact));
                for (name, (a, b)) in ["low", "inject", "inverse"]
                    .into_iter()
                    .zip(a.iter().zip(b))
                {
                    assert_eq!(a.len(), b.len());
                    assert!(
                        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{geometry:?} C {c} M {rows} {name}"
                    );
                }
            }
        }
    }
}

#[test]
fn metal_stream_mix_up_rank_320_matches_host() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    let case = Case::new((2560, 4, 320), 1, 70);
    let host = case.host();
    let actual = case.gated(&device, &host, Default::default());
    assert_close("Metal rank 320", &actual, &host[3], 1e-6, 1e-4);
}

#[test]
fn metal_stream_mix_down_wide_and_odd_tails() {
    let Some(device) = devices()
        .into_iter()
        .find(|d| d.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    for (geometry, c, rows) in [
        ((256, 4, 320), 1, 70),
        ((160, 3, 35), 1, 73),
        ((160, 3, 35), 0, 73),
    ] {
        let case = Case::new(geometry, c, rows);
        let host = case.host();
        let [low, inject, inverse] = case.mixed(&device, RowRegime::Prefill, Default::default());
        let label = format!("Metal {geometry:?} C {c} M {rows}");
        assert_close(&format!("{label} low"), &low, &host[0], 1e-2, 1e-2);
        assert_close(&format!("{label} inject"), &inject, &host[1], 1e-4, 1e-4);
        assert_close(&format!("{label} inverse"), &inverse, &host[2], 1e-5, 1e-5);
    }
}

fn routed_bindings(egw: Element, euw: Element, edw: Element) -> seismic::kernel::StagedBindings {
    let mut b = routed_experts::Entry::encode_spec(&routed_experts::Spec {
        a: Element::bf16(),
        egw,
        euw,
        edw,
        act: routed_experts::GluActivation::Silu,
        glu_limit: None,
        gate_cap: None,
        up_cap: None,
        has_records_gate: false,
        has_records_up: false,
        has_records_down: false,
        has_gate_scale: false,
        has_up_scale: false,
        precision: Default::default(),
    });
    b.known_dims.extend(
        [
            ("H", 512),
            ("F", 512),
            ("M", 64),
            ("T", 32),
            ("B", 2),
            ("E", 2),
            ("TR", 2),
            ("R", 1),
        ]
        .map(|(k, v)| (k.to_owned(), v)),
    );
    b
}

/// Exercise folded, residue and single-fold storage layouts on Metal's
/// offline target, including mixed gate, up and down planes.
#[test]
fn metal_packed_dense_and_routed_experts_form_at_the_floor() {
    let backend = seismic::BackendName::Metal;
    let target = formation::floor(backend);
    let [q3, iq4, q4, q2] = ["q3k", "iq4xs", "q4k", "q2g64"]
        .map(|name| Element::stored(name, backend.resident_layout()).unwrap());
    for dw in [q3, iq4, q4] {
        let mut b = dense_output::Entry::encode_spec(&dense_output::Spec {
            a: Element::bf16(),
            dw,
            has_inject: false,
            has_down_scale: false,
            has_down_bound: false,
            precision: Default::default(),
        });
        b.known_dims.extend(
            [
                ("M", 64),
                ("O", 64),
                ("H", 512),
                ("F", 512),
                ("SN", 1),
                ("IN", 0),
            ]
            .map(|(k, v)| (k.to_owned(), v)),
        );
        let formed = formation::form::<dense_output::Entry>(&target, &b, RowRegime::Prefill);
        assert!(!formed.lowered_kernels().is_empty());
        assert_eq!(formed.bindings().reprs["DW"], dw.id());
    }
    for (egw, euw, edw) in [(q3, q3, q3), (iq4, iq4, iq4), (iq4, q3, q3), (q2, q2, q2)] {
        let b = routed_bindings(egw, euw, edw);
        let formed = formation::form::<routed_experts::Entry>(&target, &b, RowRegime::Prefill);
        assert!(!formed.lowered_kernels().is_empty());
        assert_eq!(formed.bindings().stable_digest(), b.stable_digest());
    }
}

/// Choosing a relaxed mixed representation must not contaminate exact
/// compilation for the same operands.
#[test]
fn metal_routed_experts_preserve_exact_mixed_representation() {
    let backend = seismic::BackendName::Metal;
    let target = formation::floor(backend);
    let iq2 = Element::stored("iq2xxs", backend.resident_layout()).unwrap();
    let nvfp4 = Element::stored("nvfp4g16", backend.resident_layout()).unwrap();
    let b = routed_bindings(iq2, iq2, nvfp4);
    for policy in [PrecisionContract::default(), PrecisionContract::Exact] {
        let p = formation::compile(
            &target,
            routed_experts::Entry::SOURCE_MODULE,
            routed_experts::Entry::ENTRY_NAME,
            &b,
            policy.clone(),
            RowRegime::Prefill,
        );
        assert_eq!(p.precision(), &policy);
        assert_eq!(p.bindings().stable_digest(), b.stable_digest());
        assert!(!p.lowered_kernels().is_empty());
    }
}

/// Verifies CUDA `stream_mix_up` collapsed `float4` epilogue and scalar tail
/// share canonical `Σ_s (gate * (x * inverse * norm) / streams)` evaluation order
/// without intermediate overflow (`x = 2^60, inverse = 2^-60, norm = 2^70`,
/// `gate = 0.5, streams = 4` -> exact finite `4 * 2^67 = 2^69`, never `+Inf`).
#[test]
fn cuda_stream_mix_up_coalesced_preserves_canonical_overflow_free_order() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let (h, s, r, rows) = (130usize, 4usize, 64usize, 70usize);
    let width = s * h;

    let low = vec![0.0f32; rows * r];
    let up = vec![0.0f32; width * r];
    let hidden = vec![2.0f32.powi(60); rows * width];
    let inverse = vec![2.0f32.powi(-60); rows * s];
    let norm = vec![2.0f32.powi(70); width];
    let mut collapsed = output(&device, DType::F32, &[rows, h]);
    device
        .prepare_kernel_with_regime::<stream_mix_up::Entry>(
            &Case::up_spec(Default::default()),
            RowRegime::Prefill,
        )
        .unwrap()
        .dispatch_in_place(&stream_mix_up::Args {
            low: &tensor(&device, DType::BF16, &[rows, r], &low),
            up_weight: &tensor(&device, DType::BF16, &[width, r], &up),
            hidden: &tensor(&device, DType::F32, &[rows, s, h], &hidden),
            inverse: &tensor(&device, DType::F32, &[rows, s], &inverse),
            norm: &tensor(&device, DType::F32, &[s, h], &norm),
            collapsed: &mut collapsed,
        })
        .unwrap();
    let out = tensors::read_f32(&collapsed);
    let expected = 2.0f32.powi(69);
    assert_eq!(out.len(), rows * h);
    for (idx, &v) in out.iter().enumerate() {
        assert!(
            v.is_finite() && v.to_bits() == expected.to_bits(),
            "mismatch at elem {idx} (col {}): got {v} (0x{:08x}), expected {expected} (0x{:08x})",
            idx % h,
            v.to_bits(),
            expected.to_bits()
        );
    }
}

/// Mixed 16-bit `stream_mix_down` (`DW = F16`, `IW = BF16`, `A = BF16`) with
/// non-128-aligned `LR = 64`, `C = 1`, `M = 70` must stay on the segmented
/// path rather than packing `IW` through `F16` (`2^20` is finite in BF16 and
/// would overflow F16 to `+Inf`).
#[test]
fn cuda_stream_mix_down_mixed_f16_bf16_inject_preserves_bf16_range() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, s, r, c, rows) = (256usize, 4usize, 64usize, 1usize, 70usize);
    let width = s * h;

    let hidden = vec![1.0f32; rows * width];
    let norm = vec![1.0f32; width];
    let down_w = seismic::Tensor::from_host(
        &charges,
        seismic::Element::f16(),
        &[r as u64, width as u64],
        &vec![0u8; r * width * 2],
    )
    .unwrap();
    let mut inject_w = vec![0.0f32; (c * s) * width];
    for row in 0..(c * s) {
        // +2^20 and -2^20 are finite in BF16 (canceling to 0 -> 2*sigmoid(0) = 1.0),
        // whereas converting through F16 overflows to +Inf and -Inf (-> NaN).
        inject_w[row * width] = 2.0f32.powi(20);
        inject_w[row * width + 1] = -2.0f32.powi(20);
    }
    let mut low = output(&device, DType::BF16, &[rows, r]);
    let mut inject = output(&device, DType::F32, &[rows, s]);
    let mut inverse = output(&device, DType::F32, &[rows, s]);
    device
        .prepare_kernel_with_regime::<stream_mix_down::Entry>(
            &stream_mix_down::Spec {
                a: Element::bf16(),
                nw: Element::f32(),
                dw: Element::f16(),
                iw: Element::bf16(),
                has_inject: true,
                has_inject_weight: true,
                precision: Default::default(),
            },
            RowRegime::Prefill,
        )
        .unwrap()
        .dispatch_in_place(&stream_mix_down::Args {
            hidden: &tensor(&device, DType::F32, &[rows, s, h], &hidden),
            norm: &tensor(&device, DType::F32, &[s, h], &norm),
            down_weight: &down_w,
            inject_weight: Some(&tensor(&device, DType::BF16, &[s, width], &inject_w)),
            eps: 0.0,
            low: &mut low,
            inject: Some(&mut inject),
            inverse: &mut inverse,
        })
        .unwrap();
    let inject_out = tensors::read_f32(&inject);
    let expected = 1.0f32; // 2 * sigmoid((+2^20 - 2^20) / S) = 2 * sigmoid(0) = 1.0
    assert_eq!(inject_out.len(), rows * c * s);
    for (idx, &v) in inject_out.iter().enumerate() {
        assert!(
            v.is_finite() && (v - expected).abs() <= 1e-5,
            "mixed F16/BF16 stream_mix_down inject[{idx}]: got {v}, expected finite {expected}"
        );
    }
}

/// Odd segment widths and two-row batches must cover every output tile.
#[test]
fn cuda_stream_mix_down_odd_segments() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let cases = [
        ((256, 3, 35), 1, 1),
        ((256, 3, 35), 1, 2),
        ((512, 4, 35), 1, 2),
        ((1024, 4, 35), 1, 2),
    ];
    for (geometry, c, rows) in cases {
        let case = Case::new(geometry, c, rows);
        let expected = case.host();
        let bounds = case.inject_bounds();
        let [low, inject, inverse] =
            case.mixed(&device, row_regime(rows), PrecisionContract::Exact);
        let (h, s, r) = geometry;
        let label = format!("cuda H {h} S {s} R {r} C {c} M {rows}");
        assert_close(&format!("{label} low"), &low, &expected[0], 1e-4, 1e-2);
        assert_within_bounds(
            &format!("{label} inject"),
            &inject,
            &expected[1],
            1e-6,
            0.0,
            Some(&bounds),
        );
        assert_close(
            &format!("{label} inverse"),
            &inverse,
            &expected[2],
            0.0,
            1e-5,
        );
    }
}

/// The same resident Q8 workload and host oracle on both backends.
#[test]
fn stream_mix_up_collapsed_qwen4_parity() {
    for device in
        seismic_native_tests::devices(&[seismic::BackendName::Cuda, seismic::BackendName::Metal])
    {
        qwen4(&device);
    }
}
fn qwen4(device: &Device) {
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let source = seismic::Element::named("gguf_q8_0").unwrap();
    let resident = seismic::Element::stored("q8g32s", device.backend().resident_layout()).unwrap();
    let charges = seismic::Charges::tally(&device);
    for (h, s, r, row_counts) in [
        (
            2048usize,
            4usize,
            256usize,
            &[1usize, 2, 4, 8, 9, 16, 17][..],
        ),
        (64usize, 6usize, 64usize, &[1usize, 2, 5][..]),
    ] {
        let width = s * h;

        let weight_shape = [width as u64, r as u64];
        let raw_len = source.canonical_byte_len(&weight_shape).unwrap() as usize;
        let mut raw = vec![0u8; raw_len];
        for (block, chunk) in raw.chunks_exact_mut(34).enumerate() {
            let scale = (0x2c00u16 + ((block & 7) as u16) * 0x0100u16).to_le_bytes();
            chunk[0] = scale[0];
            chunk[1] = scale[1];
            for (i, byte) in chunk[2..].iter_mut().enumerate() {
                let mix = ((block as u32).wrapping_mul(131) ^ (i as u32).wrapping_mul(37)) & 0x1f;
                *byte = (mix as i32 - 16) as i8 as u8;
            }
        }
        let packed = resident.repack_host(source, &weight_shape, &raw).unwrap();
        let decoded = resident
            .decode_host(&weight_shape, &packed)
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>();
        let up_tensor =
            seismic::Tensor::from_host(&charges, resident, &weight_shape, &packed).unwrap();
        let norm = bf16(
            &pattern(width, 3, 0.5)
                .iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        let norm_tensor = tensor(&device, DType::BF16, &[s, h], &norm);
        for &rows in row_counts {
            let low = bf16(&pattern(rows * r, 5 + rows as u32, 0.25));
            let hidden = pattern(rows * width, 11 + rows as u32, 4.0);
            let inverse = (0..rows * s)
                .map(|i| 0.5 + 0.1 * (i % s) as f32)
                .collect::<Vec<_>>();
            let mut expected = Vec::with_capacity(rows * h);
            for row in 0..rows {
                let row_low = &low[row * r..(row + 1) * r];
                let x = &hidden[row * width..(row + 1) * width];
                let scales = &inverse[row * s..(row + 1) * s];
                for column in 0..h {
                    let mut acc = 0.0f64;
                    for stream in 0..s {
                        let at = stream * h + column;
                        let gate: f64 = (0..r)
                            .map(|k| f64::from(row_low[k]) * f64::from(decoded[at * r + k]))
                            .sum();
                        let normalized =
                            f64::from(x[at]) * f64::from(scales[stream]) * f64::from(norm[at]);
                        acc += sigmoid(gate) * normalized / s as f64;
                    }
                    expected.push(acc);
                }
            }
            let low_tensor = tensor(&device, DType::BF16, &[rows, r], &low);
            let hidden_tensor = tensor(&device, DType::F32, &[rows, s, h], &hidden);
            let inv_tensor = tensor(&device, DType::F32, &[rows, s], &inverse);
            for precision in [PrecisionContract::Exact, PrecisionContract::default()] {
                let exact = precision == PrecisionContract::Exact;
                let mut collapsed = output(device, DType::F32, &[rows, h]);
                device
                    .prepare_kernel_with_regime::<stream_mix_up::Entry>(
                        &stream_mix_up::Spec {
                            a: Element::bf16(),
                            nw: Element::bf16(),
                            uw: resident,
                            precision,
                        },
                        row_regime(rows),
                    )
                    .unwrap()
                    .dispatch_in_place(&stream_mix_up::Args {
                        low: &low_tensor,
                        up_weight: &up_tensor,
                        hidden: &hidden_tensor,
                        inverse: &inv_tensor,
                        norm: &norm_tensor,
                        collapsed: &mut collapsed,
                    })
                    .unwrap();
                let out = tensors::read_f32(&collapsed);
                let label = format!(
                    "{:?} Qwen4 stream_mix_up S={s} H={h} LR={r} M={rows} exact={exact}",
                    device.backend()
                );
                if !exact
                    && device.backend() == seismic::BackendName::Cuda
                    && row_regime(rows) == RowRegime::Prefill
                {
                    let err: f64 = out
                        .iter()
                        .zip(&expected)
                        .map(|(&a, e)| (f64::from(a) - e).powi(2))
                        .sum();
                    let size: f64 = expected.iter().map(|e| e * e).sum();
                    let relative = (err / size).sqrt();
                    assert!(
                        relative <= 0.02,
                        "{label}: relative L2 defect {relative} exceeded 0.02"
                    );
                } else {
                    assert_close(&label, &out, &expected, 1e-6, 1e-4);
                }
            }
        }
    }
}

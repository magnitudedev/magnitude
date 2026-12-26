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
mod declared;

use common::bound::gamma;

use magnitude_kernels::{
    attention_output, repeat_rows, stream_mix_down, stream_mix_sinkhorn, stream_mix_up,
};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};

enum Input {
    Tensor(DType, Vec<usize>, Vec<f32>),
    I32(Vec<usize>, Vec<i32>),
    F32(f32),
}

/// Every result of the portable body of `name`, flattened.
fn interpret(
    module: &CheckedModule,
    name: &str,
    bindings: &[(&str, DType)],
    inputs: Vec<Input>,
) -> Vec<Vec<f64>> {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, dtype)| {
            elements.bind(name, registry::dense(*dtype))
        });
    let logical = module
        .entry(module.entry_named(name).unwrap(), &elements)
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .into_iter()
        .map(|input| match input {
            Input::Tensor(dtype, shape, values) => Arg::Tensor(interpreter.add_tensor(
                TensorData::dense(dtype, shape, values.iter().map(|v| f64::from(*v)).collect()),
            )),
            Input::I32(shape, values) => Arg::Tensor(interpreter.add_tensor(
                TensorData::dense(DType::I32, shape, values.iter().map(|v| f64::from(*v)).collect()),
            )),
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
        })
        .collect::<Vec<_>>();
    let outcome: OracleOutcome = interpreter
        .run(&arguments)
        .unwrap_or_else(|error| panic!("{name} interpreter error: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure}");
    }
    outcome
        .results()
        .map(|result| {
            let OutcomeValue::Tensor(tensor) = result.value() else {
                panic!("tensor result")
            };
            (0..tensor.element_count())
                .map(|i| tensor.read(i).unwrap())
                .collect()
        })
        .collect()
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
    let (element, bytes) = match dtype {
        DType::F32 => (
            seismic::Element::f32(),
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        DType::BF16 => (
            seismic::Element::bf16(),
            values
                .iter()
                .flat_map(|v| ((registry::bf16_round(*v).to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        ),
        other => panic!("unsupported element {other:?}"),
    };
    let shape = shape
        .iter()
        .map(|extent| *extent as u64)
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), element, &shape, &bytes).unwrap()
}

fn rht_tag(device: &seismic::Device, mode: u64) -> seismic::Tensor {
    seismic::Tensor::from_host(
        &seismic::Charges::tally(device),
        seismic::Element::i32(),
        &[0, mode],
        &[],
    )
    .unwrap()
}

fn read(tensor: &seismic::Tensor, dtype: DType) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    match dtype {
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16))
            .collect(),
        other => panic!("unsupported element {other:?}"),
    }
}

/// CUDA, else Metal, then the CPU; a requested backend (Vulkan among them)
/// alone ([`seismic_native_tests::first_and_cpu`]).
fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    seismic_native_tests::first_and_cpu(&[Cuda, Metal], &[Cuda, Metal, Vulkan, Cpu])
}

fn default_spec<E: seismic::Entry>(
    device: &seismic::Device,
    entry: &seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> seismic::NativeSpecialization {
    declared::declared(device, entry, |name| {
        statics
            .iter()
            .find(|(given, _)| *given == name)
            .unwrap_or_else(|| panic!("static {name} is given"))
            .1
    }, &[])
    .unwrap()
}

fn without_f16_operand(spec: seismic::NativeSpecialization) -> seismic::NativeSpecialization {
    if spec.param("OPERAND").is_some() {
        spec.with_param("OPERAND", 0)
    } else {
        spec
    }
}

/// `entry` prepared at its declared defaults as its bound elements form it,
/// each static it declares taken from `statics` (the CPU declares none).
fn at_defaults<E: seismic::Entry>(
    device: &seismic::Device,
    entry: seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> Result<seismic::NativeKernel<E>, seismic::LoadError> {
    let specialization = default_spec(device, &entry, statics);
    entry.prepare(device, &specialization)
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

    fn down_entry() -> seismic::BoundEntry<stream_mix_down::Entry> {
        stream_mix_down::native_entry_with(stream_mix_down::Elements {
            NW: seismic::Element::f32(),
            DW: seismic::Element::bf16(),
            IW: seismic::Element::f32(),
            A: seismic::Element::bf16(),
        })
    }

    fn up_entry() -> seismic::BoundEntry<stream_mix_up::Entry> {
        stream_mix_up::native_entry_with(stream_mix_up::Elements {
            UW: seismic::Element::bf16(),
            NW: seismic::Element::f32(),
            A: seismic::Element::bf16(),
        })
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
                        (f64::from(x[at]) * scales[at / h] * f64::from(self.norm[at])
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

    /// Per `stream_mix_up` partial, the worst-case bound from CUDA's F16-operand /
    /// F16-accumulate GEMM (`OPERAND = 1` on SM120, `mma_f16_acc` widening every
    /// 64 terms): `|sigmoid'(g)| <= 0.25`.
    fn partials_f16_bounds(&self, low: &[f64]) -> Vec<f64> {
        let (s, h, r, width) = (self.s, self.h, self.r, self.width());
        let gamma_f16 = Self::gamma_f16_block(r);
        let subnormal = r as f64 * 2f64.powi(-24);
        let mut bounds = Vec::with_capacity(self.rows * h);
        for row in 0..self.rows {
            let x = &self.hidden[row * width..(row + 1) * width];
            let scales = Self::scales(x, s, h);
            let row_low = &low[row * r..(row + 1) * r];
            for col in 0..h {
                let mut bound = 0.0f64;
                for stream in 0..s {
                    let at = stream * h + col;
                    let abs_dot: f64 = (0..r)
                        .map(|k| (row_low[k] * f64::from(self.up[at * r + k])).abs())
                        .sum();
                    let normalized = f64::from(x[at]) * scales[stream] * f64::from(self.norm[at]);
                    bound += 0.25 * (gamma_f16 * abs_dot + subnormal) * normalized.abs() / s as f64;
                }
                bounds.push(bound);
            }
        }
        bounds
    }

    /// The portable bodies in the interpreter: (low, inject, inverse) of
    /// `stream_mix_down`, then the collapsed output of `stream_mix_up` over them.
    fn portable(&self, module: &CheckedModule) -> [Vec<f64>; 4] {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let down = interpret(
            module,
            "stream_mix_down",
            &[
                ("NW", DType::F32),
                ("DW", DType::BF16),
                ("IW", DType::F32),
                ("A", DType::BF16),
            ],
            vec![
                Input::Tensor(DType::F32, vec![rows, s, h], self.hidden.clone()),
                Input::Tensor(DType::F32, vec![s, h], self.norm.clone()),
                Input::Tensor(DType::BF16, vec![r, width], self.down.clone()),
                Input::Tensor(DType::F32, vec![self.c * s, width], self.inject.clone()),
                Input::F32(EPSILON),
                Input::Tensor(DType::F32, vec![0], vec![]),
                Input::Tensor(DType::F32, vec![0], vec![]),
                Input::I32(vec![0, 0], vec![]),
            ],
        );
        let low = down[0].iter().map(|v| *v as f32).collect::<Vec<_>>();
        let inverse = down[2].iter().map(|v| *v as f32).collect::<Vec<_>>();
        let up = interpret(
            module,
            "stream_mix_up",
            &[("UW", DType::BF16), ("NW", DType::F32), ("A", DType::BF16)],
            vec![
                Input::Tensor(DType::BF16, vec![rows, r], low),
                Input::Tensor(DType::BF16, vec![width, r], self.up.clone()),
                Input::Tensor(DType::F32, vec![rows, s, h], self.hidden.clone()),
                Input::Tensor(DType::F32, vec![rows, s], inverse),
                Input::Tensor(DType::F32, vec![s, h], self.norm.clone()),
                Input::Tensor(DType::F32, vec![0], vec![]),
                Input::I32(vec![0, 0], vec![]),
            ],
        );
        let [low, inject, inverse] = <[Vec<f64>; 3]>::try_from(down).unwrap();
        let [collapsed] = <[Vec<f64>; 1]>::try_from(up).unwrap();
        [low, inject, inverse, collapsed]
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

    /// The statics of the case's entries.
    fn statics(&self) -> [(&'static str, u64); 8] {
        [
            ("H", self.h as u64),
            ("S", self.s as u64),
            ("LR", self.r as u64),
            ("C", self.c as u64),
            ("DS", 0),
            ("IS", 0),
            ("US", 0),
            ("RHT", 0),
        ]
    }

    /// `stream_mix_down` on `device` at its declared defaults as `specialize`
    /// changes them: (low, inject, inverse).
    fn mixed(
        &self,
        device: &seismic::Device,
        specialize: impl Fn(seismic::NativeSpecialization) -> seismic::NativeSpecialization,
    ) -> [Vec<f32>; 3] {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let charges = seismic::Charges::tally(device);
        let statics = self.statics();
        let entry = Self::down_entry();
        let declared = default_spec(device, &entry, &statics);
        let mixed = entry
            .prepare(device, &specialize(declared))
            .unwrap()
            .call(&charges, stream_mix_down::Args {
                hidden: &tensor(device, DType::F32, &[rows, s, h], &self.hidden),
                norm: &tensor(device, DType::F32, &[s, h], &self.norm),
                down_weight: &tensor(device, DType::BF16, &[r, width], &self.down),
                inject_weight: &tensor(device, DType::F32, &[self.c * s, width], &self.inject),
                down_scale: &tensor(device, DType::F32, &[0], &[]),
                inject_scale: &tensor(device, DType::F32, &[0], &[]),
                rht: &rht_tag(device, 0),
                epsilon: EPSILON,
            })
            .unwrap();
        [read(&mixed.r0, DType::BF16), read(&mixed.r1, DType::F32), read(&mixed.r2, DType::F32)]
    }

    /// `stream_mix_up` on `device` at its declared defaults as `specialize`
    /// changes them, over `expected`'s first-stage low rows and inverses.
    fn gated(
        &self,
        device: &seismic::Device,
        expected: &[Vec<f64>; 4],
        specialize: impl Fn(seismic::NativeSpecialization) -> seismic::NativeSpecialization,
    ) -> Vec<f32> {
        let (s, h, r, rows, width) = (self.s, self.h, self.r, self.rows, self.width());
        let charges = seismic::Charges::tally(device);
        let statics = self.statics();
        let entry = Self::up_entry();
        let declared = default_spec(device, &entry, &statics);
        let low = expected[0].iter().map(|v| *v as f32).collect::<Vec<_>>();
        let inverse = expected[2].iter().map(|v| *v as f32).collect::<Vec<_>>();
        let gated = entry
            .prepare(device, &specialize(declared))
            .unwrap()
            .call(&charges, stream_mix_up::Args {
                low: &tensor(device, DType::BF16, &[rows, r], &low),
                up_weight: &tensor(device, DType::BF16, &[width, r], &self.up),
                hidden: &tensor(device, DType::F32, &[rows, s, h], &self.hidden),
                inverse: &tensor(device, DType::F32, &[rows, s], &inverse),
                norm: &tensor(device, DType::F32, &[s, h], &self.norm),
                up_scale: &tensor(device, DType::F32, &[0], &[]),
                rht: &rht_tag(device, 0),
            })
            .unwrap();
        read(&gated.value, DType::F32)
    }

    /// The native entries on `device` with F32-accumulator MMA (`OPERAND = 0`
    /// where declared): (low, inject, inverse) of `stream_mix_down`, and
    /// `stream_mix_up`'s partials over `expected`'s low rows and inverses.
    fn native(&self, device: &seismic::Device, expected: &[Vec<f64>; 4]) -> [Vec<f32>; 4] {
        let [low_rows, inject, inverse_rows] = self.mixed(device, without_f16_operand);
        let partials = self.gated(device, expected, without_f16_operand);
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
    let module = crate::common::kernels();
    for c in [1, 0] {
        for rows in ROWS {
            let case = Case::new(GEOMETRIES[0], c, rows);
            let portable = case.portable(&module);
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
    let module = crate::common::kernels();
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
                    case.portable(&module)
                } else {
                    case.host()
                };
                let bounds = case.inject_bounds();
                for device in &devices {
                    let label = format!("{:?} H {h} S {s} R {r} C {c} M {rows}", device.backend());
                    seismic_native_tests::progress(format_args!("stream mix {label}"));
                    assert_stages(&label, &case.native(device, &expected), &expected, &bounds);
                    let statics = case.statics();
                    if case.rows > common::bound::gemv_rows(device.backend())
                        && default_spec(device, &Case::down_entry(), &statics).param("OPERAND") == Some(1)
                    {
                        let [low_f16, _, inverse_f16] = case.mixed(device, |s| s);
                        assert_within_bounds(
                            &format!("{label} OPERAND=1 low"),
                            &low_f16,
                            &expected[0],
                            1e-4,
                            1e-2,
                            Some(&case.low_f16_bounds()),
                        );
                        assert_close(&format!("{label} OPERAND=1 inverse"), &inverse_f16, &expected[2], 0.0, 1e-5);
                    }
                    if case.rows > common::bound::gemv_rows(device.backend())
                        && default_spec(device, &Case::up_entry(), &statics).param("OPERAND") == Some(1)
                    {
                        let partials_f16 = case.gated(device, &expected, |s| s);
                        assert_within_bounds(
                            &format!("{label} OPERAND=1 partials"),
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
    let Some(device) = seismic_native_tests::fresh_device(seismic::BackendName::Cpu) else { return };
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
            assert_stages(&label, &case.native(&device, &expected), &expected, &case.inject_bounds());
        }
    }
}

/// `repeat_rows`: S scaled copies of each row, exactly the portable body's
/// (one F32 product each), at scale 1 (the streams' entry) and others.
#[test]
fn native_repeat_rows_matches_portable_body() {
    let module = crate::common::kernels();
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        for (h, rows, scales) in [
            (256usize, 1usize, vec![1.0f32; 4]),
            (2560, 70, vec![1.0, -0.5, 3.25, 0.0]),
        ] {
            let s = scales.len();
            let source = pattern(rows * h, 13, 30.0);
            let expected = interpret(
                &module,
                "repeat_rows",
                &[],
                vec![
                    Input::Tensor(DType::F32, vec![rows, h], source.clone()),
                    Input::Tensor(DType::F32, vec![s], scales.clone()),
                ],
            );
            let repeated = at_defaults(
                &device,
                repeat_rows::native_entry(),
                &[],
            )
            .unwrap()
            .call(&charges, repeat_rows::Args {
                rows: &tensor(&device, DType::F32, &[rows, h], &source),
                scales: &tensor(&device, DType::F32, &[s], &scales),
            })
            .unwrap();
            let actual = read(&repeated.value, DType::F32);
            assert_eq!(actual.len(), rows * s * h);
            for (index, (actual, expected)) in actual.iter().zip(&expected[0]).enumerate() {
                assert_eq!(
                    f64::from(*actual),
                    *expected,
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
        let charges = seismic::Charges::tally(&device);
        let h = 8usize;
        let source = [
            0x7f80_0001u32, 0xff80_0001, 0x7fc0_1234, 0xffc0_0000, 0xffff_ffff, 0x7fbf_ffff, 0x3f80_0000, 0x7f80_0000,
        ]
        .map(f32::from_bits)
        .to_vec();
        let scales = vec![1.0f32, -0.5];
        let repeated = at_defaults(&device, repeat_rows::native_entry(), &[])
            .unwrap()
            .call(&charges, repeat_rows::Args {
                rows: &tensor(&device, DType::F32, &[1, h], &source),
                scales: &tensor(&device, DType::F32, &[scales.len()], &scales),
            })
            .unwrap();
        let actual = read(&repeated.value, DType::F32);
        assert_eq!(actual.len(), scales.len() * h);
        for (index, value) in actual.iter().enumerate() {
            if source[index % h].is_nan() {
                assert_eq!(value.to_bits(), 0x7fc0_0000, "{:?} repeat_rows[{index}]", device.backend());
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
        let charges = seismic::Charges::tally(device);
        let mixes = (2 + s) * s;
        let carried = usize::from(previous.is_some());
        let site = at_defaults(
            device,
            stream_mix_sinkhorn::native_entry(),
            &[("H", h as u64), ("S", s as u64), ("P", carried as u64)],
        )
        .unwrap()
        .call(&charges, stream_mix_sinkhorn::Args {
            hidden: &tensor(device, DType::F32, &[rows, s, h], x),
            previous: &tensor(device, DType::F32, &[rows, carried * s], previous.unwrap_or(&[])),
            function: &tensor(device, DType::F32, &[mixes, s * h], &self.function),
            base: &tensor(device, DType::F32, &[mixes], &self.base),
            scale: &tensor(device, DType::F32, &[3], &self.scale),
            epsilon: self.epsilons.0,
            norm_epsilon: self.epsilons.1,
            iterations: u32::try_from(n).unwrap(),
        })
        .unwrap();
        [
            read(&site.r0, DType::F32),
            read(&site.r1, DType::F32),
            read(&site.r2, DType::F32),
        ]
    }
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
        let charges = seismic::Charges::tally(device);
        let statics = [
            ("D", h as u64),
            ("SN", s as u64),
            ("IN", (s + s * s) as u64),
            ("Q", self.q as u64),
            ("W", self.w as u64),
            ("OS", 0),
            ("OB", 0),
            ("RHT", 0),
        ];
        // The statics this backend's native declares.
        let declared = seismic::generated::native_implementation::<attention_output::Entry>(device)
            .unwrap()
            .expect("attention_output has a native on this backend")
            .statics
            .clone();
        let statics = statics
            .iter()
            .filter(|(name, _)| declared.iter().any(|declared| declared == name))
            .fold(
                seismic::NativeSpecialization::new(),
                |spec, (name, value)| spec.with_static(*name, *value),
            );
        let elements = attention_output::Elements {
            OW: seismic::Element::bf16(),
            A: seismic::Element::bf16(),
        };
        let specialization = without_f16_operand(
            seismic::generated::native_default_specialization::<attention_output::Entry>(
                device,
                &statics,
                &[
                    ("OW", seismic::Element::bf16()),
                    ("A", seismic::Element::bf16()),
                ],
            )
            .unwrap()
            .expect("attention_output joins through the comb on this backend"),
        );
        let joined = declared::prepared(device, &attention_output::native_entry_with(elements), &specialization)
            .unwrap()
            .call(&charges, attention_output::Args {
                hidden: &tensor(device, DType::F32, &[rows, s * h], x),
                inject: &tensor(device, DType::F32, &[rows, s + s * s], join),
                gated: &tensor(device, DType::BF16, &[rows, self.q, self.w], &self.gated),
                output_weight: &tensor(device, DType::BF16, &[h, self.q * self.w], &self.weight),
                unrounded: 0,
                output_scale: &tensor(device, DType::F32, &[0], &[]),
                output_bound: &tensor(device, DType::F32, &[0], &[]),
                rht: &seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[0, 0], &[]).unwrap(),
            })
            .unwrap();
        read(&joined.value, DType::F32)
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
    let module = crate::common::kernels();
    let (h, s, n, rows) = (64, 4, V41.2, 3);
    let width = s * h;
    let x = pattern(rows * width, 21, 3.0);
    for carries in [true, false] {
        let mut carried = carries.then(|| narrow(&entry_pre(rows, s)));
        for seed in [31, 41] {
            let site = Sinkhorn::new(h, s, seed);
            let mixes = (2 + s) * s;
            let previous = carried.clone().unwrap_or_default();
            let elements = ElementBindings::new();
            let logical = module
                .entry(
                    module.entry_named("stream_mix_sinkhorn").unwrap(),
                    &elements,
                )
                .unwrap();
            let mut interpreter = Interpreter::new(&logical);
            let tensors = [
                (vec![rows, s, h], x.clone()),
                (vec![rows, previous.len() / rows], previous),
                (vec![mixes, width], site.function.clone()),
                (vec![mixes], site.base.clone()),
                (vec![3], site.scale.clone()),
            ];
            let mut arguments = tensors
                .into_iter()
                .map(|(shape, values)| {
                    Arg::Tensor(interpreter.add_tensor(TensorData::dense(
                        DType::F32,
                        shape,
                        values.iter().map(|v| f64::from(*v)).collect(),
                    )))
                })
                .collect::<Vec<_>>();
            arguments.push(Arg::Scalar(ReferenceScalar::F32(V41_EPSILON.to_bits())));
            arguments.push(Arg::Scalar(ReferenceScalar::F32(
                V41_NORM_EPSILON.to_bits(),
            )));
            arguments.push(Arg::Scalar(ReferenceScalar::U32(u32::try_from(n).unwrap())));
            let outcome = interpreter.run(&arguments).unwrap();
            if let SourceTermination::Failed(failure) = outcome.termination() {
                panic!("stream_mix_sinkhorn failed: {failure}");
            }
            let portable = outcome
                .results()
                .map(|result| {
                    let OutcomeValue::Tensor(tensor) = result.value() else {
                        panic!("tensor result")
                    };
                    (0..tensor.element_count())
                        .map(|i| tensor.read(i).unwrap() as f32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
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
    check_sinkhorn_sites(V41, (V41_EPSILON, V41_NORM_EPSILON), true, &[1, 2, 7, 8, 20]);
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
                let mut expected =
                    site.reference(&wide(&streams), pre.as_deref().map(wide).as_deref(), h, s, n);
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
            let stream = |row: usize, stream: usize, column: usize| streams[row * width + stream * h + column];
            for (at, actual) in collapsed.iter().enumerate() {
                let (row, column) = (at / h, at % h);
                if let Some(weights) = &pre {
                    let terms = (0..s)
                        .map(|from| f64::from(weights[row * s + from]) * f64::from(stream(row, from, column)))
                        .collect::<Vec<_>>();
                    let (expected, bound) =
                        (terms.iter().sum::<f64>(), gamma(s) * terms.iter().map(|term| term.abs()).sum::<f64>());
                    assert!(
                        (f64::from(*actual) - expected).abs() <= bound,
                        "{}[{at}]: native {actual}, expected {expected}, bound {bound}",
                        label("exit by the last pre")
                    );
                } else {
                    let mean = (0..s).fold(0.0f32, |sum, from| sum + stream(row, from, column)) / s as f32;
                    assert_eq!(actual.to_bits(), mean.to_bits(), "{}[{at}]", label("mean exit"));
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
    let charges = seismic::Charges::tally(device);
    let previous = usize::from(pre.is_some());
    let collapsed = at_defaults(
        device,
        magnitude_kernels::stream_collapse::native_entry(),
        &[("H", h as u64), ("S", s as u64), ("P", previous as u64)],
    )
    .unwrap()
    .call(&charges, magnitude_kernels::stream_collapse::Args {
        hidden: &tensor(device, DType::F32, &[rows, s, h], streams),
        pre: &tensor(device, DType::F32, &[rows, previous * s], pre.unwrap_or(&[])),
    })
    .unwrap();
    read(&collapsed.value, DType::F32)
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
        assert!(agrees, "{name}[{index}]: native {actual}, expected {expected}, bound {bound}");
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
                    terms.extend((0..sn).map(|source| at(sn + source * sn + stream) * x(source, column)));
                } else {
                    terms.push(x(stream, column));
                }
                let value = f64::from(y[row * h + column]);
                terms.push(if width == 0 { value } else { value * at(stream) });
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
                    (0..sn).map(|source| at(sn + source * sn) * x(source)).sum::<f64>()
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
            let bound = magnitude.iter().map(|m| gamma(sn + 1) * m).collect::<Vec<_>>();
            for device in devices() {
                let charges = seismic::Charges::tally(&device);
                let statics = [("H", h as u64), ("SN", sn as u64), ("IN", width as u64)];
                let joined = at_defaults(
                    &device,
                    magnitude_kernels::stream_join::native_entry(),
                    &statics,
                )
                .unwrap()
                .call(&charges, magnitude_kernels::stream_join::Args {
                    residual: &tensor(&device, DType::F32, &[rows, sn * h], &residual),
                    y: &tensor(&device, DType::F32, &[rows, h], &y),
                    inject: &tensor(&device, DType::F32, &[rows, width], &inject),
                })
                .unwrap();
                assert_ieee_close(
                    &format!("{:?} stream_join SN {sn} IN {width} M {rows}", device.backend()),
                    &read(&joined.value, DType::F32),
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
        let pre = pattern(rows * s, 127, 1.0).iter().map(|v| v.abs() + 1e-6).collect::<Vec<_>>();
        let (mut expected, mut bound) = (Vec::new(), Vec::new());
        for row in 0..rows {
            for column in 0..h {
                let terms = (0..s)
                    .map(|stream| f64::from(pre[row * s + stream]) * f64::from(x[row * s * h + stream * h + column]))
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
                    let expected = (0..s).fold(0.0f32, |sum, from| sum + x[row * s * h + from * h + column]) / s as f32;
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
    let Some(device) = seismic_native_tests::devices(&[Cuda, Metal]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, s, n) = V41;
    let mixes = (2 + s) * s;
    let functions = (0..32u32)
        .map(|copy| tensor(&device, DType::F32, &[mixes, s * h], &pattern(mixes * s * h, 300 + copy, 0.01)))
        .collect::<Vec<_>>();
    let base = tensor(&device, DType::F32, &[mixes], &pattern(mixes, 52, 1.0));
    let scale = tensor(&device, DType::F32, &[3], &[0.6, 0.9, 1.7]);
    let specialization = seismic::generated::native_implementation::<stream_mix_sinkhorn::Entry>(&device)
        .unwrap()
        .unwrap()
        .default_specialization(
            &seismic::NativeSpecialization::new()
                .with_static("H", h as u64)
                .with_static("S", s as u64)
                .with_static("P", 1),
        )
        .unwrap();
    let kernel = declared::prepared(&device, &stream_mix_sinkhorn::native_entry(), &specialization).unwrap();
    // (rows, iterations)
    let cases = [(1usize, n), (1, 0), (8, n), (2048, n)];
    let rows_of = |rows: usize| {
        (
            tensor(&device, DType::F32, &[rows, s, h], &pattern(rows * s * h, 71, 2.0)),
            tensor(&device, DType::F32, &[rows, s], &narrow(&entry_pre(rows, s))),
            seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[rows as u64, h as u64]).unwrap(),
            seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[rows as u64, s as u64]).unwrap(),
            seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[rows as u64, (s + s * s) as u64]).unwrap(),
        )
    };
    let mut tensors = cases.iter().map(|&(rows, _)| rows_of(rows)).collect::<Vec<_>>();
    const CALLS: u32 = 64;
    let mut best = vec![std::time::Duration::MAX; cases.len()];
    for _ in 0..10 {
        for ((&(_, iterations), (hidden, previous, input, pre, join)), best) in
            cases.iter().zip(&mut tensors).zip(&mut best)
        {
            let mut batch = seismic::NativeTensorBatch::new(&charges);
            for call in 0..CALLS as usize {
                batch
                    .push(
                        &kernel,
                        stream_mix_sinkhorn::Args {
                            hidden: &*hidden,
                            previous: &*previous,
                            function: &functions[call % functions.len()],
                            base: &base,
                            scale: &scale,
                            epsilon: V41_EPSILON,
                            norm_epsilon: V41_NORM_EPSILON,
                            iterations: u32::try_from(iterations).unwrap(),
                        },
                        stream_mix_sinkhorn::OutputArgs { r0: &mut *input, r1: &mut *pre, r2: &mut *join },
                    )
                    .unwrap();
            }
            let started = std::time::Instant::now();
            batch.submit().unwrap().wait().unwrap();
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

/// `stream_mix_down`'s parted GEMV (`gemv_runtime`) stages its activations
/// as F32 under STAGE, a plain form the `dense` projection declares at both
/// values: at every GEMV row count of every case, low, inject and inverse
/// are bit for bit those of STAGE 0.
#[test]
fn metal_stream_mix_down_stages_activations_without_changing_a_bit() {
    let module = crate::common::kernels();
    let id = module.entry_named("stream_mix_down").expect("`stream_mix_down` is declared");
    let native = module
        .native_implementation(id, seismic::BackendName::Metal)
        .expect("`stream_mix_down` has a Metal implementation");
    let stage = native
        .declared_params()
        .find(|parameter| parameter.name == "STAGE")
        .expect("`stream_mix_down` declares STAGE");
    assert_eq!(stage.values, vec![0, 1]);
    let Some(device) = devices().into_iter().find(|device| device.backend() == seismic::BackendName::Metal) else {
        return;
    };
    let gemv_rows = ROWS
        .into_iter()
        .filter(|&rows| rows as u64 <= magnitude_kernels::constants::VERIFY_ROWS);
    for geometry in GEOMETRIES {
        for c in [1, 0] {
            for rows in gemv_rows.clone() {
                let case = Case::new(geometry, c, rows);
                let [neither, staged] =
                    [0, 1].map(|stage| case.mixed(&device, |declared| declared.with_param("STAGE", stage)));
                for (name, (neither, staged)) in ["low", "inject", "inverse"].into_iter().zip(neither.iter().zip(&staged)) {
                    assert!(
                        neither.iter().zip(staged).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{geometry:?} C {c} M {rows}: {name} differs under STAGE 1"
                    );
                }
            }
        }
    }
}

/// Metal `stream_mix_up` at a 64-aligned, non-128-aligned rank (Qwen3.8's
/// `LR = 320`): admits `TALL = 1` with `TALL_K = 64` at its declared defaults,
/// refuses `TALL = 1` with `TALL_K = 128`, and matches the host reference past
/// 64 rows.
#[test]
fn metal_stream_mix_up_admits_tall_k64_at_rank_320() {
    let Some(device) = devices().into_iter().find(|device| device.backend() == seismic::BackendName::Metal) else {
        return;
    };
    let case = Case::new((2560, 4, 320), 1, 70);
    let (s, h, r, rows, width) = (case.s, case.h, case.r, case.rows, case.width());
    let statics = case.statics();
    let entry = stream_mix_up::native_entry_with(stream_mix_up::Elements {
        UW: seismic::Element::bf16(),
        NW: seismic::Element::f32(),
        A: seismic::Element::bf16(),
    });
    let default_spec = declared::declared(&device, &entry, |name| {
        statics
            .iter()
            .find(|(given, _)| *given == name)
            .unwrap_or_else(|| panic!("static {name} is given"))
            .1
    }, &[])
    .unwrap();
    assert_eq!(default_spec.param("TALL"), Some(1), "dense bf16 stream_mix_up defaults to TALL=1 (tall gemm)");
    let specialization = declared::declared(&device, &entry, |name| {
        statics
            .iter()
            .find(|(given, _)| *given == name)
            .unwrap_or_else(|| panic!("static {name} is given"))
            .1
    }, &[("TALL", 1)])
    .unwrap();
    let tall = crate::common::metal_launch::<stream_mix_up::Entry>("tall");
    assert_eq!(specialization.param("TALL"), Some(1), "stream_mix_up at LR=320 admits explicit TALL=1");
    assert_eq!(
        specialization.launch_param(tall, "TALL_K"),
        Some(64),
        "stream_mix_up at LR=320 selects TALL_K=64"
    );
    let invalid = specialization.clone().with_launch_param(tall, "TALL_K", 128);
    assert!(
        declared::declared_at(&device, &entry, &invalid).is_err(),
        "stream_mix_up at LR=320 refuses TALL=1, TALL_K=128"
    );
    let expected = case.host();
    let low = expected[0].iter().map(|v| *v as f32).collect::<Vec<_>>();
    let inverse = expected[2].iter().map(|v| *v as f32).collect::<Vec<_>>();
    let charges = seismic::Charges::tally(&device);
    let gated = entry
        .prepare(&device, &specialization)
        .unwrap()
        .call(&charges, stream_mix_up::Args {
            low: &tensor(&device, DType::BF16, &[rows, r], &low),
            up_weight: &tensor(&device, DType::BF16, &[width, r], &case.up),
            hidden: &tensor(&device, DType::F32, &[rows, s, h], &case.hidden),
            inverse: &tensor(&device, DType::F32, &[rows, s], &inverse),
            norm: &tensor(&device, DType::F32, &[s, h], &case.norm),
            up_scale: &tensor(&device, DType::F32, &[0], &[]),
            rht: &rht_tag(&device, 0),
        })
        .unwrap();
    assert_close(
        "Metal stream_mix_up TALL=1 TALL_K=64",
        &read(&gated.value, DType::F32),
        &expected[3],
        1e-6,
        1e-4,
    );
}

/// Metal `stream_mix_down` defaults to `64x32` `SPLIT=4` (`TALL=0`) for dense
/// weights with `K >= 1024`, and matches the host reference bit-accurately on
/// odd tails (`M` not divisible by 64, `LR` not divisible by 32, `K` not
/// divisible by `SPLIT * 32`, and both `C = 1` and `C = 0` exit site).
#[test]
fn metal_stream_mix_down_64x32_split4_defaults_and_odd_tails() {
    let Some(device) = devices().into_iter().find(|device| device.backend() == seismic::BackendName::Metal) else {
        return;
    };
    let entry = stream_mix_down::native_entry_with(stream_mix_down::Elements {
        NW: seismic::Element::f32(),
        DW: seismic::Element::bf16(),
        IW: seismic::Element::f32(),
        A: seismic::Element::bf16(),
    });
    // At K = S * H = 4 * 256 = 1024 (>= 1024), dense stream_mix_down defaults
    // to SPLIT = 4, TALL = 0, TILE_M = 64, TILE_N = 32.
    let wide = Case::new((256, 4, 320), 1, 70);
    let wide_statics = wide.statics();
    let default_spec = declared::declared(&device, &entry, |name| {
        wide_statics
            .iter()
            .find(|(given, _)| *given == name)
            .unwrap_or_else(|| panic!("static {name} is given"))
            .1
    }, &[])
    .unwrap();
    let gemm = crate::common::metal_launch::<stream_mix_down::Entry>("gemm");
    assert_eq!(default_spec.param("SPLIT"), Some(4), "dense stream_mix_down at K=1024 defaults to SPLIT=4");
    assert_eq!(default_spec.param("TALL"), Some(0), "dense stream_mix_down with SPLIT=4 defaults to TALL=0");
    assert_eq!(default_spec.launch_param(gemm, "TILE_M"), Some(64), "stream_mix_down defaults to TILE_M=64");
    assert_eq!(default_spec.launch_param(gemm, "TILE_N"), Some(32), "stream_mix_down defaults to TILE_N=32");

    // Odd tails: M = 73 (% 64 != 0), LR = 35 (% 32 != 0), S = 3, H = 160
    // (K = 480 = 15 K-steps, not divisible by SPLIT = 4), for both C = 1
    // (inject N1 = 3, odd tail) and C = 0 (exit site, N1 = 0).
    for c in [1usize, 0] {
        let case = Case::new((160, 3, 35), c, 73);
        let expected = case.host();
        let [low, inject, inverse] = case.mixed(&device, |spec| {
            spec.with_param("SPLIT", 4)
                .with_param("TALL", 0)
                .with_launch_param(gemm, "TILE_M", 64)
                .with_launch_param(gemm, "TILE_N", 32)
        });
        assert_close(
            &format!("Metal stream_mix_down 64x32 SPLIT=4 C={c} low"),
            &low,
            &expected[0],
            1e-2,
            1e-2,
        );
        if c > 0 {
            assert_close(
                &format!("Metal stream_mix_down 64x32 SPLIT=4 C={c} inject"),
                &inject,
                &expected[1],
                1e-4,
                1e-4,
            );
        }
        assert_close(
            &format!("Metal stream_mix_down 64x32 SPLIT=4 C={c} inverse"),
            &inverse,
            &expected[2],
            1e-5,
            1e-5,
        );
    }
}

/// On Metal without tensor operations (`device.tensor_ops == 0`), `q3k`
/// (`PACK_FOLDS == 2`, `row_bytes < 16`) and `iq4xs` (`PACK_RESIDUE == 1`)
/// route to `TALL = 1, PACK = 0, TALL_K = 128` by default in dense (`dense_output`)
/// projections, while single-fold `q4k` retains `PACK = 1`. Stacked routed
/// (`routed_experts`) projections default to `TALL = 0, DOWN_TALL = 0` when
/// `PACK = 0 / DOWN_PACK = 0`, admit explicit `TALL = 1, DOWN_TALL = 1` with
/// `TALL_K = 128, DOWN_TALL_K = 128`, and retain `PACK = 1` for `q2g64`.
#[test]
fn metal_q3k_and_iq4xs_default_to_tall_k128() {
    let backend = seismic::BackendName::Metal;
    let resident = backend.resident_layout();
    let q3k = seismic::Element::stored("q3k", resident).unwrap();
    let iq4xs = seismic::Element::stored("iq4xs", resident).unwrap();
    let q4k = seismic::Element::stored("q4k", resident).unwrap();
    let q2g64 = seismic::Element::stored("q2g64", resident).unwrap();
    fn metal_floor_spec<E: seismic::Entry>(
        elements: &[(&str, seismic::Element)],
        statics: impl Fn(&str) -> u64,
        params: &[(&str, u64)],
    ) -> seismic::NativeSpecialization {
        let backend = seismic::BackendName::Metal;
        let native = seismic::generated::native_implementation_at::<E>(backend, elements)
            .unwrap()
            .expect("Metal native implementation");
        let bound = native.at_device(&seismic::device::BackendFloor(backend));
        let with_statics = bound
            .statics
            .iter()
            .fold(seismic::NativeSpecialization::new(), |at, name| {
                at.with_static(name.clone(), statics(name))
            });
        let at = params
            .iter()
            .fold(with_statics, |at, &(name, value)| at.with_param(name, value));
        bound.default_specialization(&at).unwrap()
    }
    let dense_tall = crate::common::metal_launch::<magnitude_kernels::dense_output::Entry>("tall");
    for (name, weight) in [("q3k", q3k), ("iq4xs", iq4xs)] {
        let spec = metal_floor_spec::<magnitude_kernels::dense_output::Entry>(
            &[("A", seismic::Element::bf16()), ("DW", weight)],
            |dim| match dim {
                "H" | "F" => 512,
                "SN" => 1,
                "IN" | "DS" | "DB" => 0,
                other => panic!("unexpected static {other}"),
            },
            &[],
        );
        assert_eq!(spec.param("TALL"), Some(1), "dense_output {name} defaults to TALL=1");
        assert_eq!(spec.param("PACK"), Some(0), "dense_output {name} defaults to PACK=0");
        assert_eq!(spec.launch_param(dense_tall, "TALL_K"), Some(128), "dense_output {name} defaults to TALL_K=128");
    }
    let q4k_spec = metal_floor_spec::<magnitude_kernels::dense_output::Entry>(
        &[("A", seismic::Element::bf16()), ("DW", q4k)],
        |dim| match dim {
            "H" | "F" => 512,
            "SN" => 1,
            "IN" | "DS" | "DB" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[],
    );
    assert_eq!(q4k_spec.param("PACK"), Some(1), "dense_output q4k retains PACK=1");

    let routed_tall = crate::common::metal_launch::<magnitude_kernels::routed_experts::Entry>("tall");
    let routed_down_tall = crate::common::metal_launch::<magnitude_kernels::routed_experts::Entry>("down_tall");
    for (name, gate, up, down) in [
        ("q3k", q3k, q3k, q3k),
        ("iq4xs", iq4xs, iq4xs, iq4xs),
        ("mixed_iq4xs_q3k", iq4xs, q3k, q3k),
    ] {
        let routed_statics = |dim: &str| match dim {
            "H" | "F" => 512,
            "T" => 32,
            "GS" | "GR" | "US" | "UR" | "DS" | "DR" | "LB" | "RHT" => 0,
            other => panic!("unexpected static {other}"),
        };
        let default_spec = metal_floor_spec::<magnitude_kernels::routed_experts::Entry>(
            &[
                ("A", seismic::Element::bf16()),
                ("EGW", gate),
                ("EUW", up),
                ("EDW", down),
            ],
            routed_statics,
            &[],
        );
        assert_eq!(default_spec.param("TALL"), Some(0), "routed_experts {name} defaults to TALL=0 when PACK=0");
        assert_eq!(default_spec.param("PACK"), Some(0), "routed_experts {name} defaults to PACK=0");
        assert_eq!(default_spec.param("DOWN_TALL"), Some(0), "routed_experts {name} defaults to DOWN_TALL=0 when DOWN_PACK=0");
        assert_eq!(default_spec.param("DOWN_PACK"), Some(0), "routed_experts {name} defaults to DOWN_PACK=0");

        let tall_spec = metal_floor_spec::<magnitude_kernels::routed_experts::Entry>(
            &[
                ("A", seismic::Element::bf16()),
                ("EGW", gate),
                ("EUW", up),
                ("EDW", down),
            ],
            routed_statics,
            &[("TALL", 1), ("DOWN_TALL", 1)],
        );
        assert_eq!(tall_spec.param("TALL"), Some(1), "routed_experts {name} admits TALL=1");
        assert_eq!(tall_spec.param("PACK"), Some(0), "routed_experts {name} explicit TALL=1 keeps PACK=0");
        assert_eq!(tall_spec.launch_param(routed_tall, "TALL_K"), Some(128), "routed_experts {name} TALL=1 selects TALL_K=128");
        assert_eq!(tall_spec.param("DOWN_TALL"), Some(1), "routed_experts {name} admits DOWN_TALL=1");
        assert_eq!(tall_spec.param("DOWN_PACK"), Some(0), "routed_experts {name} explicit DOWN_TALL=1 keeps DOWN_PACK=0");
        assert_eq!(tall_spec.launch_param(routed_down_tall, "DOWN_TALL_K"), Some(128), "routed_experts {name} DOWN_TALL=1 selects DOWN_TALL_K=128");
    }
    let q2g64_spec = metal_floor_spec::<magnitude_kernels::routed_experts::Entry>(
        &[
            ("A", seismic::Element::bf16()),
            ("EGW", q2g64),
            ("EUW", q2g64),
            ("EDW", q2g64),
        ],
        |dim| match dim {
            "H" | "F" => 512,
            "T" => 32,
            "GS" | "GR" | "US" | "UR" | "DS" | "DR" | "LB" | "RHT" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[],
    );
    assert_eq!(q2g64_spec.param("PACK"), Some(1), "routed_experts q2g64 retains PACK=1");
}

/// Regression test for #417: `OnDevice::with_defaults_at` must preserve the
/// resolved reference specialization of dependent launch parameters
/// (`DOWN_TALL_K`) on Metal `routed_experts` when an upstream arithmetic
/// parameter (`DOWN_PACK`) has a distinct `reference` value.
#[test]
fn metal_routed_experts_with_defaults_at_preserves_reference_tall_k() {
    let backend = seismic::BackendName::Metal;
    let resident = backend.resident_layout();
    let iq2xxs = seismic::Element::stored("iq2xxs", resident).unwrap();
    let nvfp4 = seismic::Element::stored("nvfp4g16", resident).unwrap();
    let native = seismic::generated::native_implementation_at::<
        magnitude_kernels::routed_experts::Entry,
    >(
        backend,
        &[
            ("A", seismic::Element::bf16()),
            ("EGW", iq2xxs),
            ("EUW", iq2xxs),
            ("EDW", nvfp4),
        ],
    )
    .unwrap()
    .expect("Metal routed_experts native implementation");
    let before = native.at_device(&seismic::device::BackendFloor(backend));
    let statics = before
        .statics
        .iter()
        .fold(seismic::NativeSpecialization::new(), |at, name| {
            let value = match name.as_str() {
                "H" | "F" => 512,
                "T" => 32,
                "GS" | "GR" | "US" | "UR" | "DS" | "DR" | "LB" | "RHT" => 0,
                other => panic!("unexpected static {other}"),
            };
            at.with_static(name.clone(), value)
        });
    let after = before.clone().with_defaults_at(&statics).unwrap();
    let routed_down_tall =
        crate::common::metal_launch::<magnitude_kernels::routed_experts::Entry>("down_tall");
    let default_before = before.default_specialization(&statics).unwrap();
    let default_after = after.default_specialization(&statics).unwrap();
    let reference_before = before.reference_specialization(&statics).unwrap();
    let reference_after = after.reference_specialization(&statics).unwrap();
    assert_eq!(default_before.param("DOWN_PACK"), Some(1));
    assert_eq!(default_before.launch_param(routed_down_tall, "DOWN_TALL_K"), Some(64));
    assert_eq!(default_after, default_before);
    assert_eq!(reference_before.param("DOWN_PACK"), Some(0));
    assert_eq!(reference_before.launch_param(routed_down_tall, "DOWN_TALL_K"), Some(128));
    assert_eq!(reference_after, reference_before);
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
    let charges = seismic::Charges::tally(&device);
    let (h, s, r, rows) = (130usize, 4usize, 64usize, 70usize);
    let width = s * h;
    let statics = [("H", h as u64), ("S", s as u64), ("LR", r as u64), ("US", 0), ("RHT", 0)];
    let low = vec![0.0f32; rows * r];
    let up = vec![0.0f32; width * r];
    let hidden = vec![2.0f32.powi(60); rows * width];
    let inverse = vec![2.0f32.powi(-60); rows * s];
    let norm = vec![2.0f32.powi(70); width];
    let gated = at_defaults(
        &device,
        stream_mix_up::native_entry_with(stream_mix_up::Elements {
            UW: seismic::Element::bf16(),
            NW: seismic::Element::f32(),
            A: seismic::Element::bf16(),
        }),
        &statics,
    )
    .unwrap()
    .call(
        &charges,
        stream_mix_up::Args {
            low: &tensor(&device, DType::BF16, &[rows, r], &low),
            up_weight: &tensor(&device, DType::BF16, &[width, r], &up),
            hidden: &tensor(&device, DType::F32, &[rows, s, h], &hidden),
            inverse: &tensor(&device, DType::F32, &[rows, s], &inverse),
            norm: &tensor(&device, DType::F32, &[s, h], &norm),
            up_scale: &tensor(&device, DType::F32, &[0], &[]),
            rht: &rht_tag(&device, 0),
        },
    )
    .unwrap();
    let out = read(&gated.value, DType::F32);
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
    let statics = [
        ("H", h as u64),
        ("S", s as u64),
        ("LR", r as u64),
        ("C", c as u64),
        ("DS", 0),
        ("IS", 0),
        ("RHT", 0),
    ];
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
    let entry = stream_mix_down::native_entry_with(stream_mix_down::Elements {
        NW: seismic::Element::f32(),
        DW: seismic::Element::f16(),
        IW: seismic::Element::bf16(),
        A: seismic::Element::bf16(),
    });
    let spec = crate::declared::declared(
        &device,
        &entry,
        |name| {
            statics
                .iter()
                .find(|(given, _)| *given == name)
                .unwrap_or_else(|| panic!("static {name} is given"))
                .1
        },
        &[("OPERAND", 0)],
    )
    .unwrap();
    let gated = entry
        .prepare(&device, &spec)
        .unwrap()
        .call(
            &charges,
            stream_mix_down::Args {
                hidden: &tensor(&device, DType::F32, &[rows, s, h], &hidden),
                norm: &tensor(&device, DType::F32, &[s, h], &norm),
                down_weight: &down_w,
                inject_weight: &tensor(&device, DType::BF16, &[c * s, width], &inject_w),
                down_scale: &tensor(&device, DType::F32, &[0], &[]),
                inject_scale: &tensor(&device, DType::F32, &[0], &[]),
                rht: &rht_tag(&device, 0),
                epsilon: 0.0,
            },
        )
        .unwrap();
    let inject_out = read(&gated.r1, DType::F32);
    let expected = 1.0f32; // 2 * sigmoid((+2^20 - 2^20) / S) = 2 * sigmoid(0) = 1.0
    assert_eq!(inject_out.len(), rows * c * s);
    for (idx, &v) in inject_out.iter().enumerate() {
        assert!(
            v.is_finite() && (v - expected).abs() <= 1e-5,
            "mixed F16/BF16 stream_mix_down inject[{idx}]: got {v}, expected finite {expected}"
        );
    }
}

/// CUDA `gemv_parts` derives `part`, `block_in_part`, and `first` uniformly per
/// CTA so odd-tile-count segments (`ceil_div(N, 16) % GROUPS != 0`) with
/// `KSPLIT < 8` (`GROUPS > 1`) and `PART_SUB > 1` (`KSPLIT = 4` and `KSPLIT = 8`)
/// match the host replica without OOB part indexing or split CTAs.
#[test]
fn cuda_stream_mix_down_gemv_parts_odd_segments_and_subparts() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let cases = [
        ((256, 3, 35), 1, 1, 4u64),
        ((256, 3, 35), 1, 2, 4u64),
        ((512, 4, 35), 1, 2, 4u64),
        ((1024, 4, 35), 1, 2, 8u64),
    ];
    for (geometry, c, rows, ksplit) in cases {
        let case = Case::new(geometry, c, rows);
        let expected = case.host();
        let bounds = case.inject_bounds();
        let [low, inject, inverse] = case.mixed(&device, |spec| {
            without_f16_operand(spec).with_param("KSPLIT", ksplit)
        });
        let (h, s, r) = geometry;
        let label = format!("cuda H {h} S {s} R {r} C {c} M {rows} KSPLIT {ksplit}");
        assert_close(&format!("{label} low"), &low, &expected[0], 1e-4, 1e-2);
        assert_within_bounds(
            &format!("{label} inject"),
            &inject,
            &expected[1],
            1e-6,
            0.0,
            Some(&bounds),
        );
        assert_close(&format!("{label} inverse"), &inverse, &expected[2], 0.0, 1e-5);
    }
}

/// Verifies Qwen4 NVFP4 `stream_mix_up` (`H = 2048, S = 4, LR = 256`,
/// `UW = q8g32s`, `NW = bf16`, `A = bf16`) across `collapsed` (`M <= 8`),
/// `collapsed16` (`9 <= M <= 16`), `collapsed_gemm_small` (`17 <= M <= 64`) and
/// `collapsed_gemm` (`M > 64`) matches the host ascending stream collapse at
/// both default and `OPERAND = 0` specializations.
#[test]
fn cuda_stream_mix_up_collapsed_qwen4_parity() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let (h, s, r) = (2048usize, 4usize, 256usize);
    let width = s * h;
    let statics = [("H", h as u64), ("S", s as u64), ("LR", r as u64), ("US", 0), ("RHT", 0)];
    let source = seismic::Element::named("gguf_q8_0").unwrap();
    let resident =
        seismic::Element::stored("q8g32s", device.backend().resident_layout()).unwrap();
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
    let charges = seismic::Charges::tally(&device);
    let up_tensor = seismic::Tensor::from_host(&charges, resident, &weight_shape, &packed).unwrap();
    let norm = bf16(&pattern(width, 3, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    let norm_tensor = tensor(&device, DType::BF16, &[s, h], &norm);
    let elements = || stream_mix_up::Elements {
        UW: resident,
        NW: seismic::Element::bf16(),
        A: seismic::Element::bf16(),
    };
    let default_kernel =
        at_defaults(&device, stream_mix_up::native_entry_with(elements()), &statics).unwrap();
    let exact_entry = stream_mix_up::native_entry_with(elements());
    let exact_spec = declared::declared(
        &device,
        &exact_entry,
        |name| {
            statics
                .iter()
                .find(|(given, _)| *given == name)
                .unwrap_or_else(|| panic!("static {name} is given"))
                .1
        },
        &[("INT8", 0), ("OPERAND", 0)],
    )
    .unwrap();
    let exact_kernel = exact_entry.prepare(&device, &exact_spec).unwrap();
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    for rows in [1usize, 4, 8, 9, 16, 17, 130] {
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
        for (variant, int8_gemm, kernel) in [
            ("default", rows > 16, &default_kernel),
            ("INT8=0,OPERAND=0", false, &exact_kernel),
        ] {
            let out = read(
                &kernel
                    .call(
                        &charges,
                        stream_mix_up::Args {
                            low: &low_tensor,
                            up_weight: &up_tensor,
                            hidden: &hidden_tensor,
                            inverse: &inv_tensor,
                            norm: &norm_tensor,
                            up_scale: &tensor(&device, DType::F32, &[0], &[]),
                            rht: &rht_tag(&device, 0),
                        },
                    )
                    .unwrap()
                    .value,
                DType::F32,
            );
            let label = format!("CUDA Qwen4 stream_mix_up {variant} M {rows}");
            if int8_gemm {
                // `gemm_small` enables INT8=1 by default past GEMV_ROWS (16).
                let error: f64 = out
                    .iter()
                    .zip(&expected)
                    .map(|(a, e)| (f64::from(*a) - *e).powi(2))
                    .sum();
                let scale: f64 = expected.iter().map(|e| e.powi(2)).sum();
                let rel = (error / scale).sqrt();
                assert!(rel <= 0.02, "{label}: INT8 relative L2 defect {rel} exceeded 0.02");
            } else {
                assert_close(&label, &out, &expected, 1e-6, 1e-4);
            }
        }
    }
}

/// Verifies Qwen4 Metal `stream_mix_up` (`H = 2048, S = 4, LR = 256`,
/// `UW = q8g32s@rows32`, `NW = bf16`, `A = bf16`) across collapsed decode
/// (`M in {1, 2}`), `gemv_rows` / `batch` + `collapse` (`M in {3, 4, 5, 8, 9, 16}`),
/// `gemm_small` + `collapse` (`M = 17`), `MATRIX_FROM in {2, 3, 5}`, and multi-pass
/// `S = 6` matches the host ascending stream collapse.
#[test]
fn metal_stream_mix_up_collapsed_qwen4_parity() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let source = seismic::Element::named("gguf_q8_0").unwrap();
    let resident =
        seismic::Element::stored("q8g32s", device.backend().resident_layout()).unwrap();
    let charges = seismic::Charges::tally(&device);
    for (h, s, r, row_counts, matrix_froms) in [
        (2048usize, 4usize, 256usize, &[1usize, 2, 3, 4, 5, 8, 9, 16, 17][..], &[5u64, 3, 2][..]),
        (64usize, 6usize, 64usize, &[1usize, 2, 3, 5][..], &[5u64][..]),
    ] {
        let width = s * h;
        let statics = [("H", h as u64), ("S", s as u64), ("LR", r as u64), ("US", 0), ("RHT", 0)];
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
        let up_tensor = seismic::Tensor::from_host(&charges, resident, &weight_shape, &packed).unwrap();
        let norm = bf16(&pattern(width, 3, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
        let norm_tensor = tensor(&device, DType::BF16, &[s, h], &norm);
        let kernels: Vec<(u64, _)> = matrix_froms
            .iter()
            .map(|&matrix_from| {
                let entry = stream_mix_up::native_entry_with(stream_mix_up::Elements {
                    UW: resident,
                    NW: seismic::Element::bf16(),
                    A: seismic::Element::bf16(),
                });
                let spec = default_spec(&device, &entry, &statics).with_param("MATRIX_FROM", matrix_from);
                (matrix_from, entry.prepare(&device, &spec).unwrap())
            })
            .collect();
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
            for (matrix_from, kernel) in &kernels {
                let out = read(
                    &kernel
                        .call(
                            &charges,
                            stream_mix_up::Args {
                                low: &low_tensor,
                                up_weight: &up_tensor,
                                hidden: &hidden_tensor,
                                inverse: &inv_tensor,
                                norm: &norm_tensor,
                                up_scale: &tensor(&device, DType::F32, &[0], &[]),
                                rht: &rht_tag(&device, 0),
                            },
                        )
                        .unwrap()
                        .value,
                    DType::F32,
                );
                assert_close(
                    &format!("Metal Qwen4 stream_mix_up S={s} H={h} LR={r} M={rows} MATRIX_FROM={matrix_from}"),
                    &out,
                    &expected,
                    1e-6,
                    1e-4,
                );
            }
        }
    }
}

/// Regression test for CUDA `stream_mix_down` NVRTC compilation & numerical
/// parity across quantized (`q8g32s@mma16`, `q4g32s@mma16`) and dense
/// (`bf16`, `f16`, `f32`) `DW`/`IW` combinations.
///
/// Specifically reproduces the RTX N1X Spark / Qwen4 failure where
/// `NW=bf16, DW=q8g32s@mma16, IW=q8g32s@mma16, A=bf16, C=1` instantiated
/// `projection::ConcatDense16<packets::W0, packets::W1>` inside a non-dependent
/// discarded `if constexpr` branch of `mix_gemm`, and verifies both the
/// segmented path (quantized / mixed / f32) and the `ConcatDense16` path
/// (matching `bf16` / `f16`) across `gemv1` (`M=1`), `gemv` (`M=2`),
/// `gemm_small` (`M=17`), and `gemm` (`M=70`).
#[test]
fn cuda_stream_mix_down_quantized_and_dense_concat_parity() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let resident_layout = device.backend().resident_layout();
    let q8_src = seismic::Element::named("gguf_q8_0").unwrap();
    let q8_res = seismic::Element::stored("q8g32s", resident_layout).unwrap();
    let q4_src = seismic::Element::named("gguf_q4_0").unwrap();
    let q4_res = seismic::Element::stored("q4g32s", resident_layout).unwrap();

    #[derive(Clone, Copy)]
    enum WeightKind {
        Q8,
        Q4,
        Bf16,
        F16,
        F32,
    }

    let make_weight = |kind: WeightKind, rows: usize, cols: usize, seed: u32| -> (seismic::Element, seismic::Tensor, Vec<f32>) {
        let shape = [rows as u64, cols as u64];
        match kind {
            WeightKind::Q8 => {
                let raw_len = q8_src.canonical_byte_len(&shape).unwrap() as usize;
                let mut raw = vec![0u8; raw_len];
                for (block, chunk) in raw.chunks_exact_mut(34).enumerate() {
                    let scale = (0x2c00u16 + (((block as u32 + seed) & 7) as u16) * 0x0100u16).to_le_bytes();
                    chunk[0] = scale[0];
                    chunk[1] = scale[1];
                    for (i, byte) in chunk[2..].iter_mut().enumerate() {
                        let mix = ((block as u32).wrapping_mul(131) ^ (i as u32).wrapping_mul(37) ^ seed) & 0x1f;
                        *byte = (mix as i32 - 16) as i8 as u8;
                    }
                }
                let packed = q8_res.repack_host(q8_src, &shape, &raw).unwrap();
                let decoded = q8_res
                    .decode_host(&shape, &packed)
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let t = seismic::Tensor::from_host(&charges, q8_res, &shape, &packed).unwrap();
                (q8_res, t, decoded)
            }
            WeightKind::Q4 => {
                let raw_len = q4_src.canonical_byte_len(&shape).unwrap() as usize;
                let mut raw = vec![0u8; raw_len];
                for (block, chunk) in raw.chunks_exact_mut(18).enumerate() {
                    let scale = (0x2c00u16 + (((block as u32 + seed) & 7) as u16) * 0x0100u16).to_le_bytes();
                    chunk[0] = scale[0];
                    chunk[1] = scale[1];
                    for (i, byte) in chunk[2..].iter_mut().enumerate() {
                        let lo = ((block as u32).wrapping_mul(97) ^ (i as u32).wrapping_mul(29) ^ seed) & 0x0f;
                        let hi = ((block as u32).wrapping_mul(53) ^ (i as u32).wrapping_mul(71) ^ seed) & 0x0f;
                        *byte = (lo | (hi << 4)) as u8;
                    }
                }
                let packed = q4_res.repack_host(q4_src, &shape, &raw).unwrap();
                let decoded = q4_res
                    .decode_host(&shape, &packed)
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let t = seismic::Tensor::from_host(&charges, q4_res, &shape, &packed).unwrap();
                (q4_res, t, decoded)
            }
            WeightKind::Bf16 => {
                let values = bf16(&pattern(rows * cols, seed, 0.04));
                let t = tensor(&device, DType::BF16, &[rows, cols], &values);
                (seismic::Element::bf16(), t, values)
            }
            WeightKind::F16 => {
                let raw_vals = pattern(rows * cols, seed, 0.04);
                let bytes: Vec<u8> = raw_vals
                    .iter()
                    .flat_map(|v| registry::f16_bits(*v).to_le_bytes())
                    .collect();
                let elem = seismic::Element::f16();
                let decoded = elem
                    .decode_host(&shape, &bytes)
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let t = seismic::Tensor::from_host(&charges, elem, &shape, &bytes).unwrap();
                (elem, t, decoded)
            }
            WeightKind::F32 => {
                let values = pattern(rows * cols, seed, 0.04);
                let t = tensor(&device, DType::F32, &[rows, cols], &values);
                (seismic::Element::f32(), t, values)
            }
        }
    };

    let (h, s, r) = (256usize, 4usize, 64usize);
    let width = s * h;
    let norm = bf16(&pattern(width, 19, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    let norm_tensor = tensor(&device, DType::BF16, &[s, h], &norm);

    struct CaseSpec<'a> {
        name: &'a str,
        dw: WeightKind,
        iw: WeightKind,
        c: usize,
        row_counts: &'a [usize],
        f32_weights: bool,
    }

    let cases = [
        CaseSpec { name: "q8g32s+q8g32s C=1", dw: WeightKind::Q8, iw: WeightKind::Q8, c: 1, row_counts: &[1, 2, 17, 70], f32_weights: false },
        CaseSpec { name: "q8g32s+q8g32s C=0", dw: WeightKind::Q8, iw: WeightKind::Q8, c: 0, row_counts: &[17], f32_weights: false },
        CaseSpec { name: "q4g32s+q8g32s C=1", dw: WeightKind::Q4, iw: WeightKind::Q8, c: 1, row_counts: &[2, 17, 70], f32_weights: false },
        CaseSpec { name: "q8g32s+bf16 C=1", dw: WeightKind::Q8, iw: WeightKind::Bf16, c: 1, row_counts: &[17], f32_weights: false },
        CaseSpec { name: "bf16+bf16 C=1", dw: WeightKind::Bf16, iw: WeightKind::Bf16, c: 1, row_counts: &[17, 70], f32_weights: false },
        CaseSpec { name: "bf16+bf16 C=0", dw: WeightKind::Bf16, iw: WeightKind::Bf16, c: 0, row_counts: &[17], f32_weights: false },
        CaseSpec { name: "f16+f16 C=1", dw: WeightKind::F16, iw: WeightKind::F16, c: 1, row_counts: &[17], f32_weights: false },
        CaseSpec { name: "f32+f32 C=1", dw: WeightKind::F32, iw: WeightKind::F32, c: 1, row_counts: &[17], f32_weights: true },
    ];

    let silu = |v: f64| v / (1.0 + (-v).exp());
    let two_sigmoid = |v: f64| 2.0 / (1.0 + (-v).exp());

    for case in &cases {
        let CaseSpec { name, dw: dw_kind, iw: iw_kind, c, row_counts, f32_weights } = *case;
        let (dw_elem, down_tensor, down_decoded) = make_weight(dw_kind, r, width, 41);
        let (iw_elem, inject_tensor, inject_decoded) = make_weight(iw_kind, c * s, width, 73);
        let statics = [
            ("H", h as u64),
            ("S", s as u64),
            ("LR", r as u64),
            ("C", c as u64),
            ("DS", 0),
            ("IS", 0),
            ("RHT", 0),
        ];
        let entry = stream_mix_down::native_entry_with(stream_mix_down::Elements {
            NW: seismic::Element::bf16(),
            DW: dw_elem,
            IW: iw_elem,
            A: seismic::Element::bf16(),
        });
        let spec = without_f16_operand(default_spec(&device, &entry, &statics));
        let kernel = entry
            .prepare(&device, &spec)
            .unwrap_or_else(|e| panic!("CUDA stream_mix_down {name} failed to prepare: {e}"));

        for &rows in row_counts {
            let hidden = pattern(rows * width, 101 + rows as u32, 3.0);
            let hidden_tensor = tensor(&device, DType::F32, &[rows, s, h], &hidden);
            let out = kernel
                .call(
                    &charges,
                    stream_mix_down::Args {
                        hidden: &hidden_tensor,
                        norm: &norm_tensor,
                        down_weight: &down_tensor,
                        inject_weight: &inject_tensor,
                        down_scale: &tensor(&device, DType::F32, &[0], &[]),
                        inject_scale: &tensor(&device, DType::F32, &[0], &[]),
                        rht: &rht_tag(&device, 0),
                        epsilon: EPSILON,
                    },
                )
                .unwrap_or_else(|e| panic!("CUDA stream_mix_down {name} M={rows} failed to call: {e}"));
            let low_actual = read(&out.r0, DType::BF16);
            let inject_actual = read(&out.r1, DType::F32);
            let inv_actual = read(&out.r2, DType::F32);

            let mut expected_inv = Vec::with_capacity(rows * s);
            let mut expected_low = Vec::with_capacity(rows * r);
            let mut expected_inject = Vec::with_capacity(rows * c * s);
            for row in 0..rows {
                let x = &hidden[row * width..(row + 1) * width];
                let scales = Case::scales(x, s, h);
                expected_inv.extend(scales.iter().copied());
                let normed: Vec<f64> = (0..width)
                    .map(|at| {
                        let v = (f64::from(x[at]) * scales[at / h] * f64::from(norm[at])) as f32;
                        f64::from(registry::bf16_round(v))
                    })
                    .collect();
                for col in 0..r {
                    let dot: f64 = (0..width)
                        .map(|at| normed[at] * f64::from(down_decoded[col * width + at]))
                        .sum();
                    expected_low.push(silu(dot / s as f64));
                }
                for col in 0..c * s {
                    let dot: f64 = (0..width)
                        .map(|at| normed[at] * f64::from(inject_decoded[col * width + at]))
                        .sum();
                    expected_inject.push(two_sigmoid(dot / s as f64));
                }
            }

            let label = format!("CUDA stream_mix_down {name} M={rows}");
            let low_rel = if f32_weights { 2e-2 } else { 1e-2 };
            let inject_abs = if f32_weights { 5e-3 } else { 1e-4 };
            assert_close(&format!("{label} low"), &low_actual, &expected_low, 1e-3, low_rel);
            assert_close(&format!("{label} inject"), &inject_actual, &expected_inject, inject_abs, 1e-3);
            assert_close(&format!("{label} inverse"), &inv_actual, &expected_inv, 0.0, 1e-5);
        }
    }
}

/// Fused static `RHT` (`1`: universal fixed `RHT256_NEG_MASK`, `2`: pure `WHT256`)
/// and per-row `up_scale` in `stream_mix_down` and `stream_mix_up` match the
/// portable oracle across every row class (`1, 2, 5, 17, 70`) on GPU and CPU.
#[test]
fn stream_mix_down_and_up_fused_rht_and_scale_parity() {
    let module = crate::common::kernels();
    let (h, s, r, c) = (256usize, 4usize, 256usize, 1usize);
    let width = s * h;
    let up_scale_vals: Vec<f32> = pattern(width, 31, 0.3).iter().map(|v| 1.0 + v).collect();
    let down_scale_vals: Vec<f32> = pattern(r, 37, 0.3).iter().map(|v| 1.0 + v).collect();
    let inject_scale_vals: Vec<f32> = pattern(c * s, 41, 0.3).iter().map(|v| 1.0 + v).collect();
    let rht_row = |input: &[f32], mode: u64| -> Vec<f64> {
        let mut out = vec![0.0f64; input.len()];
        for (blk, chunk) in input.chunks_exact(256).enumerate() {
            let mut buf = [0.0f32; 256];
            for l in 0..256 {
                let neg = mode == 1 && ((magnitude_ggml::RHT256_NEG_MASK[l >> 5] >> (l & 31)) & 1) != 0;
                buf[l] = if neg { -chunk[l] } else { chunk[l] };
            }
            let mut stride = 1usize;
            while stride < 256 {
                let mut base = 0usize;
                while base < 256 {
                    for j in 0..stride {
                        let a = buf[base + j];
                        let b = buf[base + j + stride];
                        buf[base + j] = a + b;
                        buf[base + j + stride] = a - b;
                    }
                    base += stride * 2;
                }
                stride *= 2;
            }
            for l in 0..256 {
                out[blk * 256 + l] = f64::from(registry::bf16_round(buf[l] * 0.0625));
            }
        }
        out
    };
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let round = |v: f64| f64::from(registry::bf16_round(v as f32));
    for rht_mode in [1u64, 2u64] {
        for &rows in &[1usize, 2, 5, 17, 70] {
            let case = Case::new((h, s, r), c, rows);
            let (down_ref, up_ref) = if rows == 1 {
                let down = interpret(
                    &module,
                    "stream_mix_down",
                    &[
                        ("NW", DType::F32),
                        ("DW", DType::BF16),
                        ("IW", DType::F32),
                        ("A", DType::BF16),
                    ],
                    vec![
                        Input::Tensor(DType::F32, vec![rows, s, h], case.hidden.clone()),
                        Input::Tensor(DType::F32, vec![s, h], case.norm.clone()),
                        Input::Tensor(DType::BF16, vec![r, width], case.down.clone()),
                        Input::Tensor(DType::F32, vec![c * s, width], case.inject.clone()),
                        Input::F32(EPSILON),
                        Input::Tensor(DType::F32, vec![r], down_scale_vals.clone()),
                        Input::Tensor(DType::F32, vec![c * s], inject_scale_vals.clone()),
                        Input::I32(vec![0, rht_mode as usize], vec![]),
                    ],
                );
                let low_f32: Vec<f32> = down[0].iter().map(|v| *v as f32).collect();
                let inv_f32: Vec<f32> = down[2].iter().map(|v| *v as f32).collect();
                let up = interpret(
                    &module,
                    "stream_mix_up",
                    &[("UW", DType::BF16), ("NW", DType::F32), ("A", DType::BF16)],
                    vec![
                        Input::Tensor(DType::BF16, vec![rows, r], low_f32),
                        Input::Tensor(DType::BF16, vec![width, r], case.up.clone()),
                        Input::Tensor(DType::F32, vec![rows, s, h], case.hidden.clone()),
                        Input::Tensor(DType::F32, vec![rows, s], inv_f32),
                        Input::Tensor(DType::F32, vec![s, h], case.norm.clone()),
                        Input::Tensor(DType::F32, vec![width], up_scale_vals.clone()),
                        Input::I32(vec![0, rht_mode as usize], vec![]),
                    ],
                );
                (down, up)
            } else {
                let (mut low_all, mut inj_all, mut inv_all, mut up_all) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for row in 0..rows {
                    let x = &case.hidden[row * width..(row + 1) * width];
                    let scales = Case::scales(x, s, h);
                    inv_all.extend(&scales);
                    let normed: Vec<f32> = (0..width)
                        .map(|at| registry::bf16_round((f64::from(x[at]) * scales[at / h] * f64::from(case.norm[at])) as f32))
                        .collect();
                    let rotated = rht_row(&normed, rht_mode);
                    let row_low: Vec<f64> = (0..r)
                        .map(|col| {
                            let dot: f64 = (0..width).map(|at| rotated[at] * f64::from(case.down[col * width + at])).sum();
                            let v = dot * f64::from(down_scale_vals[col]) / s as f64;
                            round(v * sigmoid(v))
                        })
                        .collect();
                    for col in 0..c * s {
                        let dot: f64 = (0..width).map(|at| rotated[at] * f64::from(case.inject[col * width + at])).sum();
                        inj_all.push(2.0 * sigmoid(dot * f64::from(inject_scale_vals[col]) / s as f64));
                    }
                    let row_low_f32: Vec<f32> = row_low.iter().map(|v| *v as f32).collect();
                    let rot_low = rht_row(&row_low_f32, rht_mode);
                    for col in 0..h {
                        let mut acc = 0.0f64;
                        for stream in 0..s {
                            let at = stream * h + col;
                            let gate: f64 = (0..r).map(|k| rot_low[k] * f64::from(case.up[at * r + k])).sum();
                            let normalized = f64::from(x[at]) * scales[stream] * f64::from(case.norm[at]);
                            acc += sigmoid(gate * f64::from(up_scale_vals[at])) * normalized / s as f64;
                        }
                        up_all.push(acc);
                    }
                    low_all.extend(row_low);
                }
                (vec![low_all, inj_all, inv_all], vec![up_all])
            };
            let low_ref_f32: Vec<f32> = down_ref[0].iter().map(|v| *v as f32).collect();
            let inv_ref_f32: Vec<f32> = down_ref[2].iter().map(|v| *v as f32).collect();
            let statics = [
                ("H", h as u64),
                ("S", s as u64),
                ("LR", r as u64),
                ("C", c as u64),
                ("DS", r as u64),
                ("IS", (c * s) as u64),
                ("US", width as u64),
                ("RHT", rht_mode),
            ];
            for device in devices() {
                let charges = seismic::Charges::tally(&device);
                let down_entry = Case::down_entry();
                let mut down_spec = without_f16_operand(default_spec(&device, &down_entry, &statics));
                if down_spec.param("INT8").is_some() {
                    down_spec = down_spec.with_param("INT8", 0);
                }
                let mixed = down_entry
                    .prepare(&device, &down_spec)
                    .unwrap()
                    .call(
                        &charges,
                        stream_mix_down::Args {
                            hidden: &tensor(&device, DType::F32, &[rows, s, h], &case.hidden),
                            norm: &tensor(&device, DType::F32, &[s, h], &case.norm),
                            down_weight: &tensor(&device, DType::BF16, &[r, width], &case.down),
                            inject_weight: &tensor(&device, DType::F32, &[c * s, width], &case.inject),
                            down_scale: &tensor(&device, DType::F32, &[r], &down_scale_vals),
                            inject_scale: &tensor(&device, DType::F32, &[c * s], &inject_scale_vals),
                            rht: &rht_tag(&device, rht_mode),
                            epsilon: EPSILON,
                        },
                    )
                    .unwrap();
                let label = format!("{:?} RHT={rht_mode} M={rows}", device.backend());
                assert_close(&format!("{label} down low"), &read(&mixed.r0, DType::BF16), &down_ref[0], 1e-3, 1e-2);
                assert_close(&format!("{label} down inject"), &read(&mixed.r1, DType::F32), &down_ref[1], 1e-4, 1e-3);
                assert_close(&format!("{label} down inv"), &read(&mixed.r2, DType::F32), &down_ref[2], 0.0, 1e-5);

                let up_entry = Case::up_entry();
                let mut up_spec = without_f16_operand(default_spec(&device, &up_entry, &statics));
                if up_spec.param("INT8").is_some() {
                    up_spec = up_spec.with_param("INT8", 0);
                }
                let gated = up_entry
                    .prepare(&device, &up_spec)
                    .unwrap()
                    .call(
                        &charges,
                        stream_mix_up::Args {
                            low: &tensor(&device, DType::BF16, &[rows, r], &low_ref_f32),
                            up_weight: &tensor(&device, DType::BF16, &[width, r], &case.up),
                            hidden: &tensor(&device, DType::F32, &[rows, s, h], &case.hidden),
                            inverse: &tensor(&device, DType::F32, &[rows, s], &inv_ref_f32),
                            norm: &tensor(&device, DType::F32, &[s, h], &case.norm),
                            up_scale: &tensor(&device, DType::F32, &[width], &up_scale_vals),
                            rht: &rht_tag(&device, rht_mode),
                        },
                    )
                    .unwrap();
                assert_close(&format!("{label} up"), &read(&gated.value, DType::F32), &up_ref[0], 1e-4, 1e-3);
            }
        }
    }
}

/// Verifies `stream_mix_up` with quantized `UW = q8g32s`, `RHT = 1` (universal
/// fixed `RHT256_NEG_MASK`), and non-unit per-row `up_scale` across decode
/// (`M = 1`), verify (`M = 8`), and prefill (`M = 17`, which hits CUDA
/// `INT8 = 1` + `stage` ordering).
#[test]
fn stream_mix_up_rht256_quantized_int8_parity() {
    let (h, s, r) = (256usize, 4usize, 256usize);
    let width = s * h;
    let source = seismic::Element::named("gguf_q8_0").unwrap();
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
    let up_scale_vals: Vec<f32> = (0..width)
        .map(|i| 0.75 + 0.0005 * (i % 64) as f32 + 0.13 * (i / h) as f32)
        .collect();
    let norm = bf16(&pattern(width, 3, 0.5).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    let rht_row = |vals: &[f32]| -> Vec<f64> {
        let mut out = vec![0.0f64; vals.len()];
        for (blk, chunk) in vals.chunks_exact(256).enumerate() {
            let mut v = [0.0f32; 256];
            for l in 0..256 {
                let neg = ((magnitude_ggml::RHT256_NEG_MASK[l >> 5] >> (l & 31)) & 1) != 0;
                v[l] = if neg { -chunk[l] } else { chunk[l] };
            }
            let mut step = 1usize;
            while step < 256 {
                let mut i = 0usize;
                while i < 256 {
                    for j in 0..step {
                        let a = v[i + j];
                        let b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                    i += 2 * step;
                }
                step <<= 1;
            }
            for i in 0..256 {
                out[blk * 256 + i] = f64::from(registry::bf16_round(v[i] * 0.0625));
            }
        }
        out
    };
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let statics = [
        ("H", h as u64),
        ("S", s as u64),
        ("LR", r as u64),
        ("US", width as u64),
        ("RHT", 1u64),
    ];
    for device in devices() {
        let resident =
            seismic::Element::stored("q8g32s", device.backend().resident_layout()).unwrap();
        let packed = resident.repack_host(source, &weight_shape, &raw).unwrap();
        let decoded: Vec<f32> = resident
            .decode_host(&weight_shape, &packed)
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let charges = seismic::Charges::tally(&device);
        let up_tensor = seismic::Tensor::from_host(&charges, resident, &weight_shape, &packed).unwrap();
        let norm_tensor = tensor(&device, DType::BF16, &[s, h], &norm);
        let up_scale_tensor = tensor(&device, DType::F32, &[width], &up_scale_vals);
        let entry = stream_mix_up::native_entry_with(stream_mix_up::Elements {
            UW: resident,
            NW: seismic::Element::bf16(),
            A: seismic::Element::bf16(),
        });
        let spec = without_f16_operand(default_spec(&device, &entry, &statics));
        let kernel = entry.prepare(&device, &spec).unwrap();
        for rows in [1usize, 8, 17] {
            let low = bf16(&pattern(rows * r, 5 + rows as u32, 0.25));
            let hidden = pattern(rows * width, 11 + rows as u32, 4.0);
            let inverse: Vec<f32> = (0..rows * s).map(|i| 0.5 + 0.1 * (i % s) as f32).collect();
            let mut expected = Vec::with_capacity(rows * h);
            for row in 0..rows {
                let rot_low = rht_row(&low[row * r..(row + 1) * r]);
                for col in 0..h {
                    let mut acc = 0.0f64;
                    for stream in 0..s {
                        let at = stream * h + col;
                        let gate: f64 = (0..r)
                            .map(|k| rot_low[k] * f64::from(decoded[at * r + k]))
                            .sum();
                        let normalized = f64::from(hidden[row * width + at])
                            * f64::from(inverse[row * s + stream])
                            * f64::from(norm[at]);
                        acc += sigmoid(gate * f64::from(up_scale_vals[at])) * normalized / s as f64;
                    }
                    expected.push(acc);
                }
            }
            let out = kernel
                .call(
                    &charges,
                    stream_mix_up::Args {
                        low: &tensor(&device, DType::BF16, &[rows, r], &low),
                        up_weight: &up_tensor,
                        hidden: &tensor(&device, DType::F32, &[rows, s, h], &hidden),
                        inverse: &tensor(&device, DType::F32, &[rows, s], &inverse),
                        norm: &norm_tensor,
                        up_scale: &up_scale_tensor,
                        rht: &rht_tag(&device, 1),
                    },
                )
                .unwrap();
            let actual = read(&out.value, DType::F32);
            let label = format!("{:?} q8g32s RHT=1 M={rows}", device.backend());
            let sq_err: f64 = actual
                .iter()
                .zip(&expected)
                .map(|(a, e)| (f64::from(*a) - *e).powi(2))
                .sum();
            let sq_ref: f64 = expected.iter().map(|e| e.powi(2)).sum();
            let rms_rel = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                actual.iter().all(|v| v.is_finite()) && rms_rel < 5e-3,
                "{label}: rms_rel={rms_rel}"
            );
        }
    }
}

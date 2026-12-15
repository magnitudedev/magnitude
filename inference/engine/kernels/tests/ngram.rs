// `ngram_rows`, `ngram_gate`, `ngram_add` and `ngram_inject` against their
// portable bodies, on every backend this host opens.
//
// `ngram_rows` is exact: its rows and token windows equal the body's and an
// independent statement of the row rule, across chunk boundaries and tape
// versions. The gate reduces in each backend's order and both other entries
// evaluate `exp` natively, so outputs agree with the body to a tolerance;
// the published windows hold u values every backend forms in the body's
// order, and agree bit for bit. A chunked prefill and a committed tape
// version reproduce one run's bits on each backend.

mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
use evaluate::{
    f32_arg, floats, i32_arg, portable, ranges, read_floats, read_words, signed, u32_arg, unsigned,
    zeros,
};
use seismic::{PrecisionContract, kernel::CertifiedTensor};
use seismic_lang::{reference_math::ReferenceScalar, registry, types::DType};
use seismic_loop_ir::{InterpArg, InterpTensor};
mod versions_common;

use magnitude_kernels::entries::{ngram_add, ngram_gate, ngram_inject, ngram_rows};
use seismic::{Device, Element, Tensor};
use versions_common::*;

const EPSILON: f32 = 1e-6;
/// Agreement with the body, relative to the reference RMS.
const TOLERANCE: f64 = 2e-5;

#[derive(Clone, Copy)]
struct Geometry {
    streams: usize,
    hidden: usize,
    taps: usize,
    dilation: usize,
    banks: usize,
    tape: usize,
}

impl Geometry {
    fn channels(self) -> usize {
        self.streams * self.hidden
    }
    fn reach(self) -> usize {
        self.dilation * (self.taps - 1)
    }
    fn window_rows(self) -> usize {
        self.reach() + self.tape
    }
    fn window_bank(self) -> usize {
        self.window_rows() * self.channels()
    }
}

fn values(random: &mut Random, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|_| random.next() * scale).collect()
}

fn slot_inputs(slots: &[SlotCase], rows: usize) -> evaluate::Args {
    let b = slots.len();
    let column = |f: fn(&SlotCase) -> usize| {
        unsigned(
            [b],
            &slots.iter().map(|slot| f(slot) as i32).collect::<Vec<_>>(),
        )
    };
    vec![
        ("segments", ranges([b], &segments(slots, rows))),
        ("stop", column(|slot| slot.stop)),
        ("previous_bank", column(|slot| slot.previous)),
        ("previous_tape", column(|slot| slot.taped)),
        ("following_bank", column(|slot| slot.following)),
    ]
}

fn check_close(label: &str, actual: &[f32], expected: &[f32]) {
    let error = relative_max(actual, expected);
    assert!(
        error <= TOLERANCE,
        "{label}: relative error {error:e} exceeds {TOLERANCE:e}"
    );
}

// ---- ngram_gate -------------------------------------------------------------------------------

struct GateCase {
    rows: usize,
    streams: usize,
    hidden: usize,
    /// The stored product (`key_norm` alone, PR = 1).
    product: bool,
    x: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
}

impl GateCase {
    fn new(rows: usize, streams: usize, hidden: usize, product: bool, seed: u64) -> Self {
        let mut random = Random(seed);
        let wide = rows * streams * hidden;
        Self {
            rows,
            streams,
            hidden,
            product,
            x: values(&mut random, wide, 3.0),
            key: values(&mut random, wide, 2.0),
            value: values(&mut random, rows * hidden, 1.5),
            key_norm: values(&mut random, streams * hidden, 1.0),
            query_norm: match product {
                true => Vec::new(),
                false => values(&mut random, streams * hidden, 1.0),
            },
        }
    }

    fn spec(&self) -> ngram_gate::Spec {
        ngram_gate::Spec {
            nw: Element::f32(),
            has_query_norm: !self.product,
            has_media_mask: false,
            precision: PrecisionContract::Exact,
        }
    }

    fn oracle(&self) -> Vec<f32> {
        let (m, s, h) = (self.rows, self.streams, self.hidden);
        let mut args = vec![
            ("hidden", floats([m, s, h], &self.x)),
            ("key", floats([m, s, h], &self.key)),
            ("value", floats([m, h], &self.value)),
            ("key_norm", floats([s, h], &self.key_norm)),
            ("eps", f32_arg(EPSILON)),
            ("scales", zeros(DType::F32, [m, 2 * s])),
        ];
        if !self.product {
            args.push(("query_norm", floats([s, h], &self.query_norm)));
        }
        read_floats(
            &portable::<ngram_gate::Entry>(
                &self.spec(),
                &[("M", m), ("S", s), ("H", h)],
                args,
                &["scales"],
            )["scales"],
        )
    }

    fn native(&self, device: &Device) -> Vec<f32> {
        let (m, s, h) = (self.rows as u64, self.streams as u64, self.hidden as u64);
        let query_norm =
            (!self.product).then(|| tensor(device, Element::f32(), &[s, h], &self.query_norm));
        let mut scales = Tensor::zeros(
            &seismic::Charges::tally(device),
            Element::f32(),
            &[m, 2 * s],
        )
        .unwrap();
        device
            .prepare_kernel::<ngram_gate::Entry>(&self.spec())
            .unwrap()
            .dispatch_in_place(&ngram_gate::Args {
                hidden: &tensor(device, Element::f32(), &[m, s, h], &self.x),
                key: &tensor(device, Element::f32(), &[m, s, h], &self.key),
                value: &tensor(device, Element::f32(), &[m, h], &self.value),
                key_norm: &tensor(device, Element::f32(), &[s, h], &self.key_norm),
                query_norm: query_norm.as_ref(),
                media_mask: None,
                eps: EPSILON,
                scales: &mut scales,
            })
            .unwrap();
        read(&scales)
    }
}

#[test]
fn gate_natives_match_the_portable_body() {
    let cases = [
        (1, 4, 64, false, 1),
        (5, 4, 160, false, 2),
        (17, 2, 300, false, 3),
    ]
    // The stored product, at V4.1's streams.
    .into_iter()
    .chain([(1, 4, 64, true, 4), (9, 4, 160, true, 5)]);
    for (rows, streams, hidden, product, seed) in cases {
        let case = GateCase::new(rows, streams, hidden, product, seed);
        let oracle = case.oracle();
        for device in devices() {
            check_close(
                &format!(
                    "{} gate {rows}x{streams}x{hidden} (product {product})",
                    device.backend().as_str()
                ),
                &case.native(&device),
                &oracle,
            );
        }
    }
}

/// `ngram_add`: each stream's gate times the value row, added to the
/// streams.
#[test]
fn add_natives_match_the_portable_body() {
    for (rows, streams, hidden, seed) in [(1, 4, 64, 1), (7, 4, 160, 2), (3, 2, 300, 3)] {
        let mut random = Random(seed);
        let x = values(&mut random, rows * streams * hidden, 3.0);
        let scales = values(&mut random, rows * 2 * streams, 1.0);
        let value = values(&mut random, rows * hidden, 1.5);
        let spec = ngram_add::Spec {
            precision: PrecisionContract::Exact,
        };
        let oracle = read_floats(
            &portable::<ngram_add::Entry>(
                &spec,
                &[("M", rows), ("S", streams), ("H", hidden)],
                vec![
                    ("hidden", floats([rows, streams, hidden], &x)),
                    ("scales", floats([rows, 2 * streams], &scales)),
                    ("value", floats([rows, hidden], &value)),
                    ("out", zeros(DType::F32, [rows, streams, hidden])),
                ],
                &["out"],
            )["out"],
        );
        let (m, s, h) = (rows as u64, streams as u64, hidden as u64);
        for device in devices() {
            let charges = seismic::Charges::tally(&device);
            let backend = device.backend().as_str();
            let mut result = Tensor::zeros(&charges, Element::f32(), &[m, s, h]).unwrap();
            device
                .prepare_kernel::<ngram_add::Entry>(&spec)
                .unwrap()
                .dispatch_in_place(&ngram_add::Args {
                    hidden: &tensor(&device, Element::f32(), &[m, s, h], &x),
                    scales: &tensor(&device, Element::f32(), &[m, 2 * s], &scales),
                    value: &tensor(&device, Element::f32(), &[m, h], &value),
                    out: &mut result,
                })
                .unwrap();
            check_close(
                &format!("{backend} add {rows}x{streams}x{hidden}"),
                &read(&result),
                &oracle,
            );
        }
    }
}

/// DeepSeek V4.1's Engram output at its shape (S 4, H 5120): `ngram_gate`
/// under the stored product, then `ngram_add`, equal the reference's
/// `engram` (`families/deepseek41.py`, unfused) evaluated in f64 from the same key,
/// value and streams:
/// `streams + sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) · value`,
/// `dot = Σ streams·w·key · rsqrt(mean streams² + ε) · rsqrt(mean key² + ε) / sqrt(H)`.
#[test]
fn product_gate_then_add_equal_the_reference_engram_at_v41s_shape() {
    const ENGRAM_CLAMP: f64 = 1e-6;
    let (rows, streams, hidden) = (3usize, 4usize, 5120usize);
    let epsilon = 1e-20f32;
    let mut random = Random(41);
    let x = values(&mut random, rows * streams * hidden, 3.0);
    let key = values(&mut random, rows * streams * hidden, 2.0);
    let value = values(&mut random, rows * hidden, 1.5);
    let weight = values(&mut random, streams * hidden, 1.0);
    let mut expected = vec![0f32; rows * streams * hidden];
    let mut gates = Vec::new();
    for row in 0..rows {
        for stream in 0..streams {
            let at = |column: usize| (row * streams + stream) * hidden + column;
            let mean = |of: &[f32]| {
                (0..hidden)
                    .map(|column| f64::from(of[at(column)]).powi(2))
                    .sum::<f64>()
                    / hidden as f64
            };
            let scale = 1.0
                / (mean(&x) + f64::from(epsilon)).sqrt()
                / (mean(&key) + f64::from(epsilon)).sqrt();
            let dot = (0..hidden)
                .map(|column| {
                    f64::from(x[at(column)])
                        * f64::from(weight[stream * hidden + column])
                        * f64::from(key[at(column)])
                })
                .sum::<f64>()
                * scale
                / (hidden as f64).sqrt();
            let gate = 1.0 / (1.0 + (-dot.abs().max(ENGRAM_CLAMP).sqrt().copysign(dot)).exp());
            gates.push(gate as f32);
            for column in 0..hidden {
                expected[at(column)] = (f64::from(x[at(column)])
                    + gate * f64::from(value[row * hidden + column]))
                    as f32;
            }
        }
    }
    let (m, s, h) = (rows as u64, streams as u64, hidden as u64);
    for device in devices() {
        let charges = seismic::Charges::tally(&device);
        let backend = device.backend().as_str();
        let hidden_rows = tensor(&device, Element::f32(), &[m, s, h], &x);
        let value_rows = tensor(&device, Element::f32(), &[m, h], &value);
        let mut scales = Tensor::zeros(&charges, Element::f32(), &[m, 2 * s]).unwrap();
        device
            .prepare_kernel::<ngram_gate::Entry>(&ngram_gate::Spec {
                nw: Element::f32(),
                has_query_norm: false,
                has_media_mask: false,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&ngram_gate::Args {
                hidden: &hidden_rows,
                key: &tensor(&device, Element::f32(), &[m, s, h], &key),
                value: &value_rows,
                key_norm: &tensor(&device, Element::f32(), &[s, h], &weight),
                query_norm: None,
                media_mask: None,
                eps: epsilon,
                scales: &mut scales,
            })
            .unwrap();
        let natives = read(&scales)
            .chunks_exact(2 * streams)
            .flat_map(|row| row[..streams].to_vec())
            .collect::<Vec<_>>();
        check_close(
            &format!("{backend} engram gates at V4.1's shape"),
            &natives,
            &gates,
        );
        let mut result = Tensor::zeros(&charges, Element::f32(), &[m, s, h]).unwrap();
        device
            .prepare_kernel::<ngram_add::Entry>(&ngram_add::Spec {
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&ngram_add::Args {
                hidden: &hidden_rows,
                scales: &scales,
                value: &value_rows,
                out: &mut result,
            })
            .unwrap();
        check_close(
            &format!("{backend} engram at V4.1's shape"),
            &read(&result),
            &expected,
        );
    }
}

// ---- ngram_inject -----------------------------------------------------------------------------

#[derive(Clone)]
struct Case {
    geometry: Geometry,
    rows: usize,
    slots: Vec<SlotCase>,
    /// [rows, S * H].
    hidden: Vec<f32>,
    /// [rows, 2 S]: gates | inverses.
    scales: Vec<f32>,
    /// [rows, H].
    value: Vec<f32>,
    /// [S, H].
    norm: Vec<f32>,
    /// [S * H, K].
    convolution: Vec<f32>,
    /// [banks, D (K - 1) + T, S * H].
    window: Vec<f32>,
    slab_banks: u64,
}

struct Outcome {
    result: Vec<f32>,
    window: Vec<f32>,
}

impl Case {
    fn new(geometry: Geometry, rows: usize, slots: Vec<SlotCase>, seed: u64) -> Self {
        let mut random = Random(seed);
        let (s, h) = (geometry.streams, geometry.hidden);
        let mut window = vec![SENTINEL; geometry.banks * geometry.window_bank()];
        window[..geometry.window_bank()].fill(0.0);
        let mut seeded = Random(seed ^ 0x5eed);
        for slot in &slots {
            if slot.previous != 0 {
                for value in
                    &mut window[slot.previous * geometry.window_bank()..][..geometry.window_bank()]
                {
                    *value = seeded.next();
                }
            }
        }
        let scales = (0..rows)
            .flat_map(|_| {
                let gates = (0..s)
                    .map(|_| 0.5 + 0.5 * random.next())
                    .collect::<Vec<_>>();
                let inverses = (0..s)
                    .map(|_| 1.0 + random.next() * 0.5)
                    .collect::<Vec<_>>();
                gates.into_iter().chain(inverses)
            })
            .collect();
        Self {
            geometry,
            rows,
            slots,
            hidden: values(&mut random, rows * s * h, 2.0),
            scales,
            value: values(&mut random, rows * h, 1.5),
            norm: values(&mut random, s * h, 1.0),
            convolution: values(&mut random, s * h * geometry.taps, 0.7),
            window,
            slab_banks: 2,
        }
    }

    /// The next advance of the same layer after `outcome`.
    fn continued(&self, outcome: &Outcome, rows: usize, slots: Vec<SlotCase>, seed: u64) -> Self {
        let fresh = Case::new(self.geometry, rows, slots, seed);
        Self {
            norm: self.norm.clone(),
            convolution: self.convolution.clone(),
            window: outcome.window.clone(),
            ..fresh
        }
    }

    fn spec(&self) -> ngram_inject::Spec {
        ngram_inject::Spec {
            nw: Element::f32(),
            precision: PrecisionContract::Exact,
        }
    }
    fn oracle(&self) -> Outcome {
        let g = self.geometry;
        let (m, s, h) = (self.rows, g.streams, g.hidden);
        let mut args = slot_inputs(&self.slots, m);
        args.extend([
            ("hidden", floats([m, s, h], &self.hidden)),
            ("scales", floats([m, 2 * s], &self.scales)),
            ("value", floats([m, h], &self.value)),
            ("norm", floats([s, h], &self.norm)),
            ("convolution", floats([s, h, g.taps], &self.convolution)),
            (
                "window",
                floats([g.banks, g.window_rows(), s, h], &self.window),
            ),
            ("dilation", u32_arg(g.dilation as u32)),
            ("slab_banks", u32_arg(self.slab_banks as u32)),
            ("out", zeros(DType::F32, [m, s, h])),
        ]);
        let out = portable::<ngram_inject::Entry>(
            &self.spec(),
            &[
                ("M", m),
                ("B", self.slots.len()),
                ("N", g.banks),
                ("R", g.window_rows()),
                ("S", s),
                ("H", h),
                ("K", g.taps),
            ],
            args,
            &["out", "window"],
        );
        Outcome {
            result: read_floats(&out["out"]),
            window: read_floats(&out["window"]),
        }
    }

    fn native(&self, device: &Device, reuse: bool) -> Outcome {
        self.execute(device, reuse, self.slots.len())
    }
    fn execute(&self, device: &Device, reuse: bool, slot_count: usize) -> Outcome {
        let mut bound = self.bind(device, reuse, slot_count);
        let mut out = Tensor::zeros(
            &seismic::Charges::tally(device),
            Element::f32(),
            bound.hidden.extents(),
        )
        .unwrap();
        device
            .prepare_kernel::<ngram_inject::Entry>(&self.spec())
            .unwrap()
            .dispatch_in_place(&bound.args(self.slab_banks, &mut out))
            .unwrap();
        Outcome {
            result: read(&out),
            window: read(&bound.window),
        }
    }

    fn bind(&self, device: &Device, reuse: bool, slot_count: usize) -> Bound {
        let g = self.geometry;
        let (s, h) = (g.streams as u64, g.hidden as u64);
        let rows = self.rows as u64;
        let (slabs, mut arenas) = slab_arenas(
            device,
            g.banks,
            self.slab_banks,
            &[Arena {
                element: Element::f32(),
                bank_shape: vec![g.window_rows() as u64, s, h],
                values: &self.window,
            }],
            reuse,
        );
        Bound {
            _slabs: slabs,
            hidden: tensor(device, Element::f32(), &[rows, s, h], &self.hidden),
            scales: tensor(device, Element::f32(), &[rows, 2 * s], &self.scales),
            value: tensor(device, Element::f32(), &[rows, h], &self.value),
            norm: tensor(device, Element::f32(), &[s, h], &self.norm),
            convolution: tensor(
                device,
                Element::f32(),
                &[s, h, g.taps as u64],
                &self.convolution,
            ),
            slots: SlotTensors::padded(device, &self.slots, self.rows, slot_count),
            window: arenas.remove(0),
            dilation: g.dilation as u32,
        }
    }
}

struct Bound {
    _slabs: seismic::SlabTensor,
    hidden: Tensor,
    scales: Tensor,
    value: Tensor,
    norm: Tensor,
    convolution: Tensor,
    slots: SlotTensors,
    window: Tensor,
    dilation: u32,
}

impl Bound {
    fn args<'a>(&'a mut self, slab_banks: u64, out: &'a mut Tensor) -> ngram_inject::Args<'a> {
        ngram_inject::Args {
            out,
            hidden: &self.hidden,
            scales: &self.scales,
            value: &self.value,
            norm: &self.norm,
            convolution: &self.convolution,
            segments: CertifiedTensor::host(&self.slots.segments),
            stop: CertifiedTensor::host(&self.slots.stop),
            previous_bank: CertifiedTensor::host(&self.slots.previous),
            previous_tape: CertifiedTensor::host(&self.slots.previous_tape),
            following_bank: CertifiedTensor::host(&self.slots.following),
            window: &mut self.window,
            dilation: self.dilation,
            slab_banks: slab_banks as u32,
        }
    }
}

const SMALL: Geometry = Geometry {
    streams: 2,
    hidden: 40,
    taps: 4,
    dilation: 3,
    banks: 7,
    tape: 3,
};

fn small_cases() -> Vec<(&'static str, Case)> {
    vec![
        (
            "decode from the zero seed",
            Case::new(SMALL, 1, vec![slot(1, 1, 0, 3)], 1),
        ),
        (
            "batched decode with padded rows",
            Case::new(
                SMALL,
                5,
                vec![slot(1, 1, 1, 4), slot(1, 1, 2, 5), slot(1, 1, 0, 6)],
                2,
            ),
        ),
        (
            "verify slots from tape versions",
            Case::new(
                SMALL,
                16,
                vec![
                    version(4, 1, 1, 4, 2),
                    version(6, 2, 2, 5, 0),
                    version(3, 3, 3, 6, 3),
                ],
                3,
            ),
        ),
        (
            "prefill slots with an interior stop and a zero stop",
            Case::new(
                SMALL,
                40,
                vec![slot(25, 17, 1, 4), slot(12, 0, 2, 5), slot(1, 1, 3, 6)],
                4,
            ),
        ),
    ]
}

#[test]
fn inject_natives_match_the_portable_body() {
    for (label, case) in small_cases() {
        let oracle = case.oracle();
        for device in devices() {
            let backend = device.backend().as_str();
            for reuse in [false, true] {
                let native = case.native(&device, reuse);
                let label = format!("{backend} {label} (reused slab {reuse})");
                check_close(&label, &native.result, &oracle.result);
                assert!(
                    same_bits(&native.window, &oracle.window),
                    "{label}: window arena differs at {:?}",
                    first_difference(&native.window, &oracle.window)
                );
            }
        }
    }
}

/// qwen4exp's geometry (4 streams of 2560, 4 taps at dilation 3): a prefill
/// split into chunks, each continuing from the bank the previous published,
/// gives the bits of one run over all its rows.
#[test]
fn chunk_boundaries_equal_one_run() {
    let geometry = Geometry {
        streams: 4,
        hidden: 2560,
        taps: 4,
        dilation: 3,
        banks: 8,
        tape: 0,
    };
    let row = geometry.channels();
    for device in devices() {
        let backend = device.backend().as_str();
        let whole = Case::new(geometry, 96, vec![slot(96, 96, 1, 2)], 23);
        let expected = whole.native(&device, false);
        let mut result = Vec::new();
        let mut state: Option<(Case, Outcome)> = None;
        for (chunk, (first, rows)) in [(0usize, 40usize), (40, 1), (41, 4), (45, 51)]
            .into_iter()
            .enumerate()
        {
            let (previous, following) = if chunk == 0 {
                (1, 3)
            } else {
                (2 + chunk, 3 + chunk)
            };
            let slots = vec![slot(rows, rows, previous, following)];
            let mut case = match &state {
                None => Case {
                    rows,
                    slots,
                    ..whole.clone()
                },
                Some((case, outcome)) => case.continued(outcome, rows, slots, 0),
            };
            case.hidden = whole.hidden[first * row..(first + rows) * row].to_vec();
            let s = 2 * geometry.streams;
            case.scales = whole.scales[first * s..(first + rows) * s].to_vec();
            case.value =
                whole.value[first * geometry.hidden..(first + rows) * geometry.hidden].to_vec();
            let outcome = case.native(&device, false);
            result.extend_from_slice(&outcome.result);
            state = Some((case, outcome));
        }
        let (_, last) = state.unwrap();
        assert!(
            same_bits(&result, &expected.result),
            "{backend}: chunked outputs differ from one run"
        );
        let bank = |values: &[f32], bank: usize| {
            values[bank * geometry.window_bank()..][..geometry.window_bank()].to_vec()
        };
        assert!(
            same_bits(&bank(&last.window, 6), &bank(&expected.window, 2)),
            "{backend}: the chunked run's window differs from one run's"
        );
    }
}

/// A committed tape version (bank, j) equals a run that published after those
/// rows: the next advance from either has the same bits.
#[test]
fn tape_versions_equal_runs_that_stopped_there() {
    let verify = 5;
    let geometry = Geometry {
        streams: 4,
        hidden: 256,
        taps: 4,
        dilation: 3,
        banks: 4,
        tape: verify - 1,
    };
    for device in devices() {
        let backend = device.backend().as_str();
        let run = |case: &Case| case.native(&device, false);
        for accepted in 0..verify {
            let tentative = Case::new(geometry, verify, vec![slot(verify, 1, 1, 2)], 41);
            let first = run(&tentative);
            let from_tape =
                run(&tentative.continued(&first, 3, vec![version(3, 3, 2, 3, accepted)], 42));
            let stopped = Case::new(geometry, verify, vec![slot(verify, 1 + accepted, 1, 2)], 41);
            let reference_first = run(&stopped);
            let expected = run(&stopped.continued(&reference_first, 3, vec![slot(3, 3, 2, 3)], 42));
            let bank = |values: &[f32]| {
                values[3 * geometry.window_bank()..4 * geometry.window_bank()].to_vec()
            };
            assert!(
                same_bits(&from_tape.result, &expected.result)
                    && same_bits(&bank(&from_tape.window), &bank(&expected.window)),
                "{backend}: version (bank, {accepted}) differs from a run that stopped after {} rows",
                1 + accepted
            );
        }
    }
}

// ---- ngram_rows -------------------------------------------------------------------------------

/// An n-gram row rule: two predecessors (orders 2 and 3) of three heads each,
/// with multipliers past 2^32 so its products need 64-bit words.
#[derive(Clone)]
struct RowRule {
    context: usize,
    per_order: usize,
    multipliers: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    /// The hashed id of each raw token; empty hashes raw ids.
    map: Vec<u32>,
    fill: i32,
    boundary: Option<i32>,
}

impl RowRule {
    /// Qwen4's form: raw ids, token 7 both the boundary and the fill.
    fn sample() -> Self {
        let sizes = vec![101, 103, 1_000_003, 107, 109, 50_000_017];
        let offsets = sizes
            .iter()
            .scan(0, |end, size| {
                let start = *end;
                *end += size;
                Some(start)
            })
            .collect();
        Self {
            context: 2,
            per_order: 3,
            multipliers: vec![(1 << 40) + 3, (1 << 41) + 17, 999_983 << 20],
            sizes,
            offsets,
            map: Vec::new(),
            fill: 7,
            boundary: Some(7),
        }
    }

    /// DeepSeek V4.1's form: mapped ids (several raw ids sharing one), the
    /// mapped pad as the fill, and no boundary.
    fn mapped() -> Self {
        Self {
            map: (0..64u32).map(|token| (token * 5 + 3) % 41).collect(),
            fill: 3,
            boundary: None,
            ..Self::sample()
        }
    }

    fn heads(&self) -> usize {
        self.context * self.per_order
    }

    fn hashed(&self, token: i32) -> u64 {
        match self.map.is_empty() {
            true => token as u64,
            false => u64::from(self.map[token as usize]),
        }
    }

    /// The rows of every position of `tokens`, the sequence's first: the
    /// rule stated as the reference states it (each shift valid while the
    /// position's segment since the latest boundary strictly before it
    /// reaches back that far, the fill read otherwise).
    fn reference(&self, tokens: &[i32]) -> Vec<i32> {
        let mut rows = Vec::new();
        for at in 0..tokens.len() {
            let previous = tokens[..at]
                .iter()
                .rposition(|token| Some(*token) == self.boundary)
                .map_or(-1, |index| index as i64);
            let in_segment = at as i64 - (previous + 1);
            let shifted = (0..=self.context)
                .map(|shift| match in_segment >= shift as i64 {
                    true => self.hashed(tokens[at - shift]),
                    false => self.fill as u64,
                })
                .collect::<Vec<_>>();
            for order in 2..=self.context + 1 {
                let mixed = (0..order).fold(0u64, |mixed, distance| {
                    mixed ^ shifted[distance].wrapping_mul(self.multipliers[distance])
                });
                let first = (order - 2) * self.per_order;
                for head in first..first + self.per_order {
                    rows.push((self.offsets[head] + mixed % self.sizes[head]) as i32);
                }
            }
        }
        rows
    }
}

/// Tokens of a sequence: resets at `resets`, others below 50.
fn sequence(length: usize, resets: &[usize], seed: u64) -> Vec<i32> {
    let mut state = seed;
    (0..length)
        .map(|index| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            match resets.contains(&index) {
                true => 7,
                false => ((state >> 33) % 50) as i32,
            }
        })
        .collect()
}

#[derive(Clone)]
struct RowsCase {
    rule: RowRule,
    tape: usize,
    banks: usize,
    slots: Vec<SlotCase>,
    /// Optional token per row.
    tokens: Vec<i32>,
    /// [banks, C + T]: token + 1, 0 for none.
    window: Vec<u32>,
    slab_banks: u64,
}

struct RowsOutcome {
    /// Optional table row per token and head.
    rows: Vec<i32>,
    window: Vec<u32>,
}

impl RowsCase {
    fn window_rows(&self) -> usize {
        self.rule.context + self.tape
    }

    fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// A launch of `tokens` over `slots`, its windows the zero
    /// seed in bank 0 and seeded tokens in every slot's source bank.
    fn new(rule: RowRule, tape: usize, slots: Vec<SlotCase>, tokens: &[i32], seed: u64) -> Self {
        let (banks, window_rows) = (8, rule.context + tape);
        let mut window = vec![0xdead_u32; banks * window_rows];
        window[..window_rows].fill(0);
        let mut state = seed;
        for slot in &slots {
            if slot.previous != 0 {
                for value in &mut window[slot.previous * window_rows..][..window_rows] {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    // Stored tokens, the boundary's among them, and no token.
                    *value = match (state >> 33) % 6 {
                        0 => 0,
                        1 => rule.boundary.unwrap_or(7) as u32 + 1,
                        _ => ((state >> 40) % 50) as u32 + 1,
                    };
                }
            }
        }
        Self {
            rule,
            tape,
            banks,
            slots,
            tokens: tokens.to_vec(),
            window,
            slab_banks: 2,
        }
    }

    /// The next launch of the same layer after `outcome`.
    fn continued(&self, outcome: &RowsOutcome, slots: Vec<SlotCase>, tokens: &[i32]) -> Self {
        Self {
            slots,
            tokens: tokens.to_vec(),
            window: outcome.window.clone(),
            ..self.clone()
        }
    }

    fn spec(&self) -> ngram_rows::Spec {
        ngram_rows::Spec {
            has_map: !self.rule.map.is_empty(),
            has_media_mask: false,
            precision: PrecisionContract::Exact,
        }
    }
    fn dims(&self) -> [(&'static str, usize); 8] {
        let e = self
            .rule
            .sizes
            .iter()
            .zip(&self.rule.offsets)
            .map(|(&size, &offset)| usize::try_from(size + offset).unwrap())
            .max()
            .unwrap();
        [
            ("M", self.rows()),
            ("B", self.slots.len()),
            ("N", self.banks),
            ("C", self.rule.context),
            ("P", self.rule.per_order),
            ("T", self.tape),
            ("V", 64),
            ("E", e),
        ]
    }
    fn oracle(&self) -> RowsOutcome {
        let words = |values: &[u64]| {
            InterpArg::Tensor(InterpTensor::from_scalars(
                registry::dense(DType::U64),
                vec![values.len()],
                values.iter().copied().map(ReferenceScalar::U64).collect(),
            ))
        };
        let mut args = slot_inputs(&self.slots, self.rows());
        args.extend([
            ("tokens", signed([self.rows()], &self.tokens)),
            ("multipliers", words(&self.rule.multipliers)),
            ("sizes", words(&self.rule.sizes)),
            ("offsets", words(&self.rule.offsets)),
            ("boundary", i32_arg(self.rule.boundary.unwrap_or(-1))),
            (
                "window",
                InterpArg::Tensor(InterpTensor::from_u32(
                    vec![self.banks, self.window_rows()],
                    &self.window,
                )),
            ),
            ("fill", u32_arg(self.rule.fill as u32)),
            ("slab_banks", u32_arg(self.slab_banks as u32)),
            ("rows", zeros(DType::I32, [self.rows(), self.rule.heads()])),
        ]);
        if !self.rule.map.is_empty() {
            args.push((
                "map",
                InterpArg::Tensor(InterpTensor::from_u32(
                    vec![self.rule.map.len()],
                    &self.rule.map,
                )),
            ));
        }
        let out =
            portable::<ngram_rows::Entry>(&self.spec(), &self.dims(), args, &["rows", "window"]);
        RowsOutcome {
            rows: read_words(&out["rows"]),
            window: read_words(&out["window"])
                .into_iter()
                .map(|v| v as u32)
                .collect(),
        }
    }

    fn native(&self, device: &Device, reuse: bool) -> RowsOutcome {
        self.execute(device, reuse, self.slots.len())
    }
    fn execute(&self, device: &Device, reuse: bool, slot_count: usize) -> RowsOutcome {
        let (status, outcome) = self.dispatch_rows(device, reuse, slot_count);
        status.unwrap();
        outcome
    }

    fn dispatch_rows(
        &self,
        device: &Device,
        reuse: bool,
        slot_count: usize,
    ) -> (Result<(), seismic::kernel::DispatchError>, RowsOutcome) {
        let charges = seismic::Charges::tally(device);
        let rows = self.rows() as u64;
        let words = |values: &[u64]| {
            Tensor::from_host(
                &charges,
                Element::u64(),
                &[values.len() as u64],
                &values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let stored = self
            .window
            .iter()
            .map(|value| f32::from_bits(*value))
            .collect::<Vec<_>>();
        let (_slabs, mut arenas) = slab_arenas(
            device,
            self.banks,
            self.slab_banks,
            &[Arena {
                element: Element::u32(),
                bank_shape: vec![self.window_rows() as u64],
                values: &stored,
            }],
            reuse,
        );
        let mut window = arenas.remove(0);
        let slots = SlotTensors::padded(device, &self.slots, self.rows(), slot_count);
        let map = Tensor::from_host(
            &charges,
            Element::u32(),
            &[self.rule.map.len() as u64],
            &self
                .rule
                .map
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut result =
            Tensor::zeros(&charges, Element::i32(), &[rows, self.rule.heads() as u64]).unwrap();
        let mut dims = self.dims().map(|(name, n)| (name, n as u64));
        dims[1] = ("B", slot_count as u64);
        let status = device
            .prepare_kernel::<ngram_rows::Entry>(&self.spec())
            .unwrap()
            .dispatch_with_dims(
                &ngram_rows::Args {
                    tokens: CertifiedTensor::host(&ints(device, &[rows], &self.tokens)),
                    media_mask: None,
                    multipliers: &words(&self.rule.multipliers),
                    sizes: &words(&self.rule.sizes),
                    offsets: &words(&self.rule.offsets),
                    map: (!self.rule.map.is_empty()).then_some(&map),
                    boundary: self.rule.boundary.map(|v| v as u64),
                    segments: CertifiedTensor::host(&slots.segments),
                    stop: CertifiedTensor::host(&slots.stop),
                    previous_bank: CertifiedTensor::host(&slots.previous),
                    previous_tape: CertifiedTensor::host(&slots.previous_tape),
                    following_bank: CertifiedTensor::host(&slots.following),
                    window: &mut window,
                    fill: self.rule.fill as u32,
                    slab_banks: self.slab_banks as u32,
                    rows: &mut result,
                },
                &Default::default(),
                &dims,
            );
        let words32 = |tensor: &Tensor| {
            tensor
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let outcome = RowsOutcome {
            rows: words32(&result)
                .into_iter()
                .map(|word| word as i32)
                .collect(),
            window: words32(&window),
        };
        (status, outcome)
    }
}

/// The selected table rows.
fn row_ids(outcome: &RowsOutcome) -> Vec<i32> {
    outcome.rows.clone()
}

fn rows_cases() -> Vec<(String, RowsCase)> {
    [("raw", RowRule::sample()), ("mapped", RowRule::mapped())]
        .into_iter()
        .flat_map(|(form, rule)| {
            rule_cases(rule)
                .into_iter()
                .map(move |(label, case)| (format!("{form} {label}"), case))
        })
        .collect()
}

fn rule_cases(rule: RowRule) -> Vec<(&'static str, RowsCase)> {
    let tokens = |length, seed| sequence(length, &[3, 4, 11], seed);
    vec![
        (
            "decode from the zero seed",
            RowsCase::new(rule.clone(), 3, vec![slot(1, 1, 0, 3)], &tokens(1, 1), 1),
        ),
        ("batched decode with padded rows and a failed selection", {
            let mut case = RowsCase::new(
                rule.clone(),
                3,
                vec![slot(1, 1, 1, 4), slot(1, 1, 2, 5), slot(1, 1, 0, 6)],
                &[7, 12, 30, 0, 0],
                2,
            );
            case.tokens[1] = -1;
            case
        }),
        (
            "verify slots from tape versions",
            RowsCase::new(
                rule.clone(),
                3,
                vec![
                    version(4, 1, 1, 4, 2),
                    version(6, 2, 2, 5, 0),
                    version(3, 3, 3, 6, 3),
                ],
                &tokens(16, 3),
                3,
            ),
        ),
        (
            "prefill slots with an interior stop and a zero stop",
            RowsCase::new(
                rule,
                3,
                vec![slot(25, 17, 1, 4), slot(12, 0, 2, 5), slot(1, 1, 3, 6)],
                &tokens(40, 4),
                4,
            ),
        ),
    ]
}

#[test]
fn failed_hash_preserves_the_published_rows_and_previous_window() {
    use seismic::kernel::DispatchError;
    let mut rule = RowRule::sample();
    // Earlier heads already wrote their hashes when this head fails.
    *rule.sizes.last_mut().unwrap() = 0;
    let case = RowsCase::new(
        rule,
        3,
        vec![slot(2, 1, 1, 4), slot(1, 1, 2, 5)],
        &[7, 12, 30, 0],
        2,
    );
    for device in devices() {
        let (status, outcome) = case.dispatch_rows(&device, true, case.slots.len());
        let error = status.unwrap_err();
        let DispatchError::CheckFailed { status, .. } = error else {
            panic!("expected a checked hash failure, got {error:?}");
        };
        assert_eq!(status as u8, seismic_loop_ir::CheckReason::DivisionByZero as u8);
        assert_eq!(outcome.rows, vec![-1; case.rows() * case.rule.heads()]);
        assert_eq!(outcome.window, case.window);
    }
}

#[test]
fn rows_natives_match_the_portable_body() {
    for (label, case) in rows_cases() {
        let oracle = case.oracle();
        for device in devices() {
            let backend = device.backend().as_str();
            for reuse in [false, true] {
                let native = case.native(&device, reuse);
                let label = format!("{backend} {label} (reused slab {reuse})");
                assert_eq!(native.rows, oracle.rows, "{label}: rows differ");
                assert_eq!(
                    native.window, oracle.window,
                    "{label}: token windows differ"
                );
            }
        }
    }
}

/// A sequence fed in chunks, each continuing from the bank the previous
/// published, names the rows of the rule over the whole sequence: on every
/// backend and in the portable body.
#[test]
fn rows_follow_the_rule_across_chunks() {
    for rule in [RowRule::sample(), RowRule::mapped()] {
        rows_follow_one_rule_across_chunks(rule);
    }
}

fn rows_follow_one_rule_across_chunks(rule: RowRule) {
    // Boundary tokens at the start, adjacent and mid-sequence.
    let tokens = sequence(64, &[0, 9, 10, 33], 11);
    let expected = rule.reference(&tokens);
    let chunks = [
        (0usize, 1usize),
        (1, 8),
        (9, 1),
        (10, 1),
        (11, 23),
        (34, 30),
    ];
    let run = |launch: &dyn Fn(&RowsCase) -> RowsOutcome| {
        let mut ids = Vec::new();
        let mut state: Option<(RowsCase, RowsOutcome)> = None;
        for (chunk, (first, length)) in chunks.into_iter().enumerate() {
            // Bank 0 is the zero seed; chunk k publishes to bank k + 1.
            let slots = vec![slot(length, length, chunk, chunk + 1)];
            let tokens = &tokens[first..first + length];
            let case = match &state {
                None => RowsCase::new(rule.clone(), 0, slots, tokens, 0),
                Some((case, outcome)) => case.continued(outcome, slots, tokens),
            };
            let outcome = launch(&case);
            ids.extend(row_ids(&outcome));
            state = Some((case, outcome));
        }
        ids
    };
    assert_eq!(run(&|case| case.oracle()), expected, "portable body");
    for device in devices() {
        let backend = device.backend().as_str();
        assert_eq!(
            run(&|case| case.native(&device, false)),
            expected,
            "{backend}"
        );
    }
}

/// A committed tape version (bank, j) continues the sequence that accepted
/// those j rows: the next launch from it names the rule's rows.
#[test]
fn rows_continue_tape_versions() {
    for rule in [RowRule::sample(), RowRule::mapped()] {
        rows_continue_one_rule_from_tape_versions(rule);
    }
}

fn rows_continue_one_rule_from_tape_versions(rule: RowRule) {
    let prefix = sequence(6, &[2], 21);
    let verify = [7, 13, 21, 7, 9];
    let next = [4, 7, 8];
    for device in devices() {
        let backend = device.backend().as_str();
        let first = RowsCase::new(rule.clone(), 4, vec![slot(6, 6, 0, 1)], &prefix, 0);
        let first_outcome = first.native(&device, false);
        let tentative = first.continued(&first_outcome, vec![slot(5, 1, 1, 2)], &verify);
        let verified = tentative.native(&device, false);
        for accepted in 0..verify.len() {
            let from_tape =
                tentative.continued(&verified, vec![version(3, 3, 2, 3, accepted)], &next);
            let sequence = prefix
                .iter()
                .chain(&verify[..1 + accepted])
                .chain(&next)
                .copied()
                .collect::<Vec<_>>();
            let expected = rule.reference(&sequence);
            assert_eq!(
                row_ids(&from_tape.native(&device, false)),
                expected[expected.len() - next.len() * rule.heads()..],
                "{backend}: version (bank, {accepted})"
            );
        }
    }
}

/// Dense `u64` tensors (the row rule's words) reach every backend's storage
/// and come back unchanged, full width.
#[test]
fn u64_tensors_round_trip() {
    let values = [
        0,
        1,
        u64::from(u32::MAX) + 1,
        u64::MAX - 1,
        u64::MAX,
        0x0123_4567_89ab_cdef,
    ];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    for device in devices() {
        let tensor = Tensor::from_host(
            &seismic::Charges::tally(&device),
            Element::u64(),
            &[values.len() as u64],
            &bytes,
        )
        .unwrap();
        assert_eq!(
            tensor.read_to_host().unwrap(),
            bytes,
            "{}",
            device.backend().as_str()
        );
    }
}

/// Trailing power-of-two padded empty slots (`segments = [actual_rows, actual_rows]`,
/// `previous = -1`, `following = -1`) leave outputs and windows bit-identical
/// to an unpadded launch for both `ngram_rows` and `ngram_inject`.
#[test]
fn padded_empty_slots_match_unpadded_for_rows_and_inject() {
    let slots = vec![slot(3, 3, 0, 1), slot(2, 1, 2, 3), slot(1, 1, 4, 5)];
    let geometry = Geometry {
        streams: 2,
        hidden: 16,
        taps: 3,
        dilation: 1,
        banks: 8,
        tape: 4,
    };
    let inject_case = Case::new(geometry, 8, slots.clone(), 91);
    let rule = RowRule::sample();
    let tokens = sequence(6, &[1, 4], 92);
    let rows_case = RowsCase::new(rule.clone(), 4, slots, &tokens, 0);
    for device in devices() {
        let backend = device.backend().as_str();
        let expected_inject = inject_case.native(&device, false);
        let actual = inject_case.execute(&device, false, 4);
        assert!(
            same_bits(&actual.result, &expected_inject.result)
                && same_bits(&actual.window, &expected_inject.window),
            "{backend}: empty slot changed injected rows or window"
        );
        let expected_rows = rows_case.native(&device, false);
        let actual = rows_case.execute(&device, false, 4);
        assert_eq!(
            actual.rows, expected_rows.rows,
            "{backend}: empty slot changed ngram rows"
        );
        assert_eq!(
            actual.window, expected_rows.window,
            "{backend}: empty slot changed token window"
        );
    }
}

/// DeepSeek V4.1 `NGramMedia::Blocking` across both `ngram_rows` and `ngram_gate`:
/// 1. Media rows emit `None` (`u32::MAX`) rows and publish `0u32` (absent) into the
///    token window, blocking lookback for all subsequent text rows.
/// 2. Splitting the sequence across chunk boundaries BEFORE, INSIDE, and AFTER the
///    media span yields bit-identical table rows and token windows to one unchunked
///    sequence across every device backend (and matches the portable Seismic oracle).
/// 3. Changing pre-image text tokens cannot alter any post-image row when the media
///    span is at least `context` rows wide.
/// 4. `ngram_gate` with `media_mask` writes `scales[row, st] == 0.0` and
///    `scales[row, S + st] == rsqrt(eps)` on media rows while leaving text rows
///    bit-identical to an unmasked gate.
#[test]
fn blocking_media_invariance_across_chunk_boundaries_and_gate_zeros() {
    let rule = RowRule::mapped();
    // Sequence: 3 text tokens, 3 media tokens (indices 3..6), 4 text tokens (indices 6..10).
    let seq_a = [10i32, 11, 12, 50, 51, 52, 20, 21, 22, 23];
    let seq_b = [30i32, 31, 32, 50, 51, 52, 20, 21, 22, 23];
    let mask = [0i32, 0, 0, 1, 1, 1, 0, 0, 0, 0];
    let heads = rule.heads();
    let banks = 4usize;
    let tape = 1usize;
    let window_rows = rule.context + tape;
    let e_dim = rule
        .sizes
        .iter()
        .zip(&rule.offsets)
        .map(|(&size, &offset)| usize::try_from(size + offset).unwrap())
        .max()
        .unwrap();

    let run_chunk = |device: &Device,
                     tokens: &[i32],
                     chunk_mask: &[i32],
                     prev_bank: usize,
                     next_bank: usize,
                     init_window: &[u32]|
     -> RowsOutcome {
        let charges = seismic::Charges::tally(device);
        let m = tokens.len();
        let words = |values: &[u64]| {
            Tensor::from_host(
                &charges,
                Element::u64(),
                &[values.len() as u64],
                &values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let stored: Vec<f32> = init_window.iter().map(|v| f32::from_bits(*v)).collect();
        let (_slabs, mut arenas) = slab_arenas(
            device,
            banks,
            banks as u64,
            &[Arena {
                element: Element::u32(),
                bank_shape: vec![window_rows as u64],
                values: &stored,
            }],
            false,
        );
        let mut window = arenas.remove(0);
        let slot_case = vec![slot(m, m, prev_bank, next_bank)];
        let slots = SlotTensors::padded(device, &slot_case, m, 1);
        let map = Tensor::from_host(
            &charges,
            Element::u32(),
            &[rule.map.len() as u64],
            &rule
                .map
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut result =
            Tensor::zeros(&charges, Element::i32(), &[m as u64, heads as u64]).unwrap();
        let dims = [
            ("M", m as u64),
            ("B", 1),
            ("N", banks as u64),
            ("C", rule.context as u64),
            ("P", rule.per_order as u64),
            ("T", tape as u64),
            ("V", 64),
            ("E", e_dim as u64),
        ];
        let spec = ngram_rows::Spec {
            has_map: true,
            has_media_mask: true,
            precision: PrecisionContract::Exact,
        };
        device
            .prepare_kernel::<ngram_rows::Entry>(&spec)
            .unwrap()
            .dispatch_with_dims(
                &ngram_rows::Args {
                    tokens: CertifiedTensor::host(&ints(device, &[m as u64], tokens)),
                    media_mask: Some(&ints(device, &[m as u64], chunk_mask)),
                    multipliers: &words(&rule.multipliers),
                    sizes: &words(&rule.sizes),
                    offsets: &words(&rule.offsets),
                    map: Some(&map),
                    boundary: rule.boundary.map(|v| v as u64),
                    segments: CertifiedTensor::host(&slots.segments),
                    stop: CertifiedTensor::host(&slots.stop),
                    previous_bank: CertifiedTensor::host(&slots.previous),
                    previous_tape: CertifiedTensor::host(&slots.previous_tape),
                    following_bank: CertifiedTensor::host(&slots.following),
                    window: &mut window,
                    fill: rule.fill as u32,
                    slab_banks: banks as u32,
                    rows: &mut result,
                },
                &Default::default(),
                &dims,
            )
            .unwrap();
        let words32 = |t: &Tensor| {
            t.read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        RowsOutcome {
            rows: words32(&result).into_iter().map(|w| w as i32).collect(),
            window: words32(&window),
        }
    };

    // Portable Seismic interpreter oracle for unchunked seq_a.
    let oracle_rows = {
        let m = seq_a.len();
        let words = |values: &[u64]| {
            InterpArg::Tensor(InterpTensor::from_scalars(
                registry::dense(DType::U64),
                vec![values.len()],
                values.iter().copied().map(ReferenceScalar::U64).collect(),
            ))
        };
        let slot_case = vec![slot(m, m, 0, 1)];
        let mut args = slot_inputs(&slot_case, m);
        args.extend([
            ("tokens", signed([m], &seq_a)),
            ("media_mask", signed([m], &mask)),
            ("multipliers", words(&rule.multipliers)),
            ("sizes", words(&rule.sizes)),
            ("offsets", words(&rule.offsets)),
            (
                "map",
                InterpArg::Tensor(InterpTensor::from_u32(vec![rule.map.len()], &rule.map)),
            ),
            ("boundary", i32_arg(rule.boundary.unwrap_or(-1))),
            (
                "window",
                InterpArg::Tensor(InterpTensor::from_u32(
                    vec![banks, window_rows],
                    &vec![0u32; banks * window_rows],
                )),
            ),
            ("fill", u32_arg(rule.fill as u32)),
            ("slab_banks", u32_arg(banks as u32)),
            ("rows", zeros(DType::I32, [m, heads])),
        ]);
        let spec = ngram_rows::Spec {
            has_map: true,
            has_media_mask: true,
            precision: PrecisionContract::Exact,
        };
        let out = portable::<ngram_rows::Entry>(
            &spec,
            &[
                ("M", m),
                ("B", 1),
                ("N", banks),
                ("C", rule.context),
                ("P", rule.per_order),
                ("T", tape),
                ("V", 64),
                ("E", e_dim),
            ],
            args,
            &["rows"],
        );
        read_words(&out["rows"])
    };

    let empty_window = vec![0u32; banks * window_rows];
    for device in devices() {
        let backend = device.backend().as_str();
        let unchunked = run_chunk(&device, &seq_a, &mask, 0, 1, &empty_window);
        assert_eq!(
            unchunked.rows, oracle_rows,
            "{backend}: unchunked blocking ngram_rows disagrees with portable oracle"
        );
        // Media rows (indices 3..6) must all emit None (-1 / u32::MAX).
        for row in 3..6 {
            assert!(
                unchunked.rows[row * heads..(row + 1) * heads]
                    .iter()
                    .all(|&v| v == -1),
                "{backend}: media row {row} did not emit None"
            );
        }
        // Chunk-boundary splits BEFORE (2, 3), INSIDE (4, 5), and AFTER (6, 7) the media span.
        for split in [2usize, 3, 4, 5, 6, 7] {
            let c1 = run_chunk(
                &device,
                &seq_a[..split],
                &mask[..split],
                0,
                1,
                &empty_window,
            );
            let c2 = run_chunk(
                &device,
                &seq_a[split..],
                &mask[split..],
                1,
                2,
                &c1.window,
            );
            let mut combined = c1.rows;
            combined.extend_from_slice(&c2.rows);
            assert_eq!(
                combined, unchunked.rows,
                "{backend}: chunk split at {split} changed blocking ngram_rows output"
            );
            // Final bank (bank 2 in split vs bank 1 in unchunked) must hold identical window.
            assert_eq!(
                &c2.window[2 * window_rows..3 * window_rows],
                &unchunked.window[window_rows..2 * window_rows],
                "{backend}: chunk split at {split} changed final token window"
            );
        }
        // Pre-image tokens cannot leak across the 3-row media span into post-image rows (6..10).
        let alt = run_chunk(&device, &seq_b, &mask, 0, 1, &empty_window);
        assert_eq!(
            &alt.rows[6 * heads..],
            &unchunked.rows[6 * heads..],
            "{backend}: pre-image tokens leaked past blocking media span"
        );

        // `ngram_gate` blocking media rows: scales[row, st] == 0.0 and
        // scales[row, S + st] == rsqrt(eps), while text rows match unmasked gate.
        let gate_case = GateCase::new(seq_a.len(), 4, 64, true, 77);
        let unmasked = gate_case.native(&device);
        let (m, s, h) = (
            gate_case.rows as u64,
            gate_case.streams as u64,
            gate_case.hidden as u64,
        );
        let mut masked_scales = Tensor::zeros(
            &seismic::Charges::tally(&device),
            Element::f32(),
            &[m, 2 * s],
        )
        .unwrap();
        device
            .prepare_kernel::<ngram_gate::Entry>(&ngram_gate::Spec {
                nw: Element::f32(),
                has_query_norm: false,
                has_media_mask: true,
                precision: PrecisionContract::Exact,
            })
            .unwrap()
            .dispatch_in_place(&ngram_gate::Args {
                hidden: &tensor(&device, Element::f32(), &[m, s, h], &gate_case.x),
                key: &tensor(&device, Element::f32(), &[m, s, h], &gate_case.key),
                value: &tensor(&device, Element::f32(), &[m, h], &gate_case.value),
                key_norm: &tensor(&device, Element::f32(), &[s, h], &gate_case.key_norm),
                query_norm: None,
                media_mask: Some(&ints(&device, &[m], &mask)),
                eps: EPSILON,
                scales: &mut masked_scales,
            })
            .unwrap();
        let got_scales = read(&masked_scales);
        let inv_eps = 1.0f32 / EPSILON.sqrt();
        for row in 0..gate_case.rows {
            let base = row * 2 * gate_case.streams;
            if mask[row] != 0 {
                for st in 0..gate_case.streams {
                    assert_eq!(
                        got_scales[base + st],
                        0.0,
                        "{backend}: media row {row} stream {st} gate scale must be 0.0"
                    );
                    let diff = (got_scales[base + gate_case.streams + st] - inv_eps).abs();
                    assert!(
                        diff <= inv_eps * 1e-5,
                        "{backend}: media row {row} stream {st} inv_rms {} != {inv_eps}",
                        got_scales[base + gate_case.streams + st]
                    );
                }
            } else {
                check_close(
                    &format!("{backend} ngram_gate text row {row}"),
                    &got_scales[base..base + 2 * gate_case.streams],
                    &unmasked[base..base + 2 * gate_case.streams],
                );
            }
        }
    }
}

/// Portable Seismic Loop-IR differential verification of `NGramMedia::Blocking`:
/// - `ngram_rows` chunk-boundary invariance when splitting BEFORE, INSIDE, and
///   AFTER a media span (matching one unchunked launch bit-for-bit in both rows
///   and final token window);
/// - pre-image tokens cannot leak past a media span into post-image rows;
/// - `ngram_gate` sets `scales[row, st] == 0.0` and `scales[row, S + st] == rsqrt(eps)`
///   on media rows while leaving text rows bit-identical to unmasked `ngram_gate`.
#[test]
fn portable_blocking_media_chunk_invariance_and_gate_zeros() {
    let rule = RowRule::mapped();
    let seq_a = [10i32, 11, 12, 50, 51, 52, 20, 21, 22, 23];
    let seq_b = [30i32, 31, 32, 50, 51, 52, 20, 21, 22, 23];
    let mask = [0i32, 0, 0, 1, 1, 1, 0, 0, 0, 0];
    let heads = rule.heads();
    let banks = 4usize;
    let tape = 1usize;
    let window_rows = rule.context + tape;
    let e_dim = rule
        .sizes
        .iter()
        .zip(&rule.offsets)
        .map(|(&size, &offset)| usize::try_from(size + offset).unwrap())
        .max()
        .unwrap();

    let eval_chunk = |tokens: &[i32],
                      chunk_mask: &[i32],
                      prev_bank: usize,
                      next_bank: usize,
                      init_window: &[u32]|
     -> RowsOutcome {
        let m = tokens.len();
        let words = |values: &[u64]| {
            InterpArg::Tensor(InterpTensor::from_scalars(
                registry::dense(DType::U64),
                vec![values.len()],
                values.iter().copied().map(ReferenceScalar::U64).collect(),
            ))
        };
        let slot_case = vec![slot(m, m, prev_bank, next_bank)];
        let mut args = slot_inputs(&slot_case, m);
        args.extend([
            ("tokens", signed([m], tokens)),
            ("media_mask", signed([m], chunk_mask)),
            ("multipliers", words(&rule.multipliers)),
            ("sizes", words(&rule.sizes)),
            ("offsets", words(&rule.offsets)),
            (
                "map",
                InterpArg::Tensor(InterpTensor::from_u32(vec![rule.map.len()], &rule.map)),
            ),
            ("boundary", i32_arg(rule.boundary.unwrap_or(-1))),
            (
                "window",
                InterpArg::Tensor(InterpTensor::from_u32(vec![banks, window_rows], init_window)),
            ),
            ("fill", u32_arg(rule.fill as u32)),
            ("slab_banks", u32_arg(banks as u32)),
            ("rows", zeros(DType::I32, [m, heads])),
        ]);
        let spec = ngram_rows::Spec {
            has_map: true,
            has_media_mask: true,
            precision: PrecisionContract::Exact,
        };
        let out = portable::<ngram_rows::Entry>(
            &spec,
            &[
                ("M", m),
                ("B", 1),
                ("N", banks),
                ("C", rule.context),
                ("P", rule.per_order),
                ("T", tape),
                ("V", 64),
                ("E", e_dim),
            ],
            args,
            &["rows", "window"],
        );
        RowsOutcome {
            rows: read_words(&out["rows"]),
            window: read_words(&out["window"])
                .into_iter()
                .map(|v| v as u32)
                .collect(),
        }
    };

    let empty_window = vec![0u32; banks * window_rows];
    let unchunked = eval_chunk(&seq_a, &mask, 0, 1, &empty_window);
    for row in 3..6 {
        assert!(
            unchunked.rows[row * heads..(row + 1) * heads]
                .iter()
                .all(|&v| v == -1),
            "media row {row} did not emit None"
        );
    }
    for split in [2usize, 3, 4, 5, 6, 7] {
        let c1 = eval_chunk(&seq_a[..split], &mask[..split], 0, 1, &empty_window);
        let c2 = eval_chunk(&seq_a[split..], &mask[split..], 1, 2, &c1.window);
        let mut combined = c1.rows;
        combined.extend_from_slice(&c2.rows);
        assert_eq!(
            combined, unchunked.rows,
            "chunk split at {split} changed blocking ngram_rows output"
        );
        assert_eq!(
            &c2.window[2 * window_rows..3 * window_rows],
            &unchunked.window[window_rows..2 * window_rows],
            "chunk split at {split} changed final token window"
        );
    }
    let alt = eval_chunk(&seq_b, &mask, 0, 1, &empty_window);
    assert_eq!(
        &alt.rows[6 * heads..],
        &unchunked.rows[6 * heads..],
        "pre-image tokens leaked past blocking media span"
    );

    // `ngram_gate` blocking media verification against unmasked oracle.
    let gate_case = GateCase::new(seq_a.len(), 4, 32, true, 78);
    let unmasked = gate_case.oracle();
    let (m, s, h) = (gate_case.rows, gate_case.streams, gate_case.hidden);
    let masked = read_floats(
        &portable::<ngram_gate::Entry>(
            &ngram_gate::Spec {
                nw: Element::f32(),
                has_query_norm: false,
                has_media_mask: true,
                precision: PrecisionContract::Exact,
            },
            &[("M", m), ("S", s), ("H", h)],
            vec![
                ("hidden", floats([m, s, h], &gate_case.x)),
                ("key", floats([m, s, h], &gate_case.key)),
                ("value", floats([m, h], &gate_case.value)),
                ("key_norm", floats([s, h], &gate_case.key_norm)),
                ("media_mask", signed([m], &mask)),
                ("eps", f32_arg(EPSILON)),
                ("scales", zeros(DType::F32, [m, 2 * s])),
            ],
            &["scales"],
        )["scales"],
    );
    let inv_eps = 1.0f32 / EPSILON.sqrt();
    for row in 0..m {
        let base = row * 2 * s;
        if mask[row] != 0 {
            for st in 0..s {
                assert_eq!(masked[base + st], 0.0, "media row {row} stream {st} gate != 0");
                let diff = (masked[base + s + st] - inv_eps).abs();
                assert!(diff <= inv_eps * 1e-5, "media row {row} stream {st} inv_rms mismatch");
            }
        } else {
            check_close(
                &format!("portable ngram_gate text row {row}"),
                &masked[base..base + 2 * s],
                &unmasked[base..base + 2 * s],
            );
        }
    }
}

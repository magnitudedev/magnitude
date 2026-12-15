mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
use evaluate::row_regime;
mod versions_common;

use magnitude_kernels::entries::{state_space, state_space_gate};
use seismic::{
    Device, Element, PrecisionContract, Tensor,
    kernel::{CertifiedTensor, RowRegime},
};
use versions_common::*;

#[derive(Clone, Copy, Debug)]
struct Geometry {
    heads: usize,
    head_width: usize,
    groups: usize,
    state_width: usize,
    convolution: usize,
    banks: usize,
    /// Tape rows per bank (T).
    tape: usize,
}

impl Geometry {
    /// Convolved channels x | B | C.
    fn channels(self) -> usize {
        self.heads * self.head_width + 2 * self.groups * self.state_width
    }
    fn projection_width(self) -> usize {
        2 * self.heads * self.head_width + 2 * self.groups * self.state_width + self.heads
    }
    fn window_rows(self) -> usize {
        self.convolution - 1 + self.tape
    }
    fn window_bank(self) -> usize {
        self.window_rows() * self.channels()
    }
    fn state_bank(self) -> usize {
        self.heads * self.head_width * self.state_width
    }
    /// Floats of one tape row: u [NH, P] | B [G, N] | d [NH].
    fn tape_row(self) -> usize {
        self.heads * self.head_width + self.groups * self.state_width + self.heads
    }
    fn tape_bank(self) -> usize {
        self.tape * self.tape_row()
    }
    fn group_of(self, head: usize) -> usize {
        head * self.groups / self.heads
    }
}

#[derive(Clone)]
struct Case {
    geometry: Geometry,
    bf16: bool,
    rows: usize,
    slots: Vec<SlotCase>,
    projection: Vec<f32>,
    convolution: Vec<f32>,
    bias: Vec<f32>,
    rate: Vec<f32>,
    time_bias: Vec<f32>,
    skip: Vec<f32>,
    window: Vec<f32>,
    state: Vec<f32>,
    tape: Vec<f32>,
    slab_banks: u64,
}

struct Outcome {
    mixed: Vec<f32>,
    window: Vec<f32>,
    state: Vec<f32>,
    tape: Vec<f32>,
}

impl Case {
    /// Rows are packed after the slots, as the batch packer pads them.
    fn new(geometry: Geometry, rows: usize, slots: Vec<SlotCase>, seed: u64) -> Self {
        let g = geometry;
        let mut random = Random(seed);
        let width = g.projection_width();
        let mut projection = (0..rows * width).map(|_| random.next()).collect::<Vec<_>>();
        let dt = 2 * g.heads * g.head_width + 2 * g.groups * g.state_width;
        for row in 0..rows {
            for head in 0..g.heads {
                projection[row * width + dt + head] = random.next() * 3.0;
            }
        }
        let convolution = (0..g.channels() * g.convolution)
            .map(|_| random.next() * 0.6)
            .collect();
        let bias = (0..g.channels()).map(|_| random.next() * 0.3).collect();
        // ssm_a = -exp(A_log): decays from long to short memory.
        let rate = (0..g.heads)
            .map(|_| -(0.3 + 4.0 * (random.next() + 1.0)))
            .collect();
        // dt_bias: step sizes from about 0.02 to 2.
        let time_bias = (0..g.heads).map(|_| -1.5 + 1.5 * random.next()).collect();
        let skip = (0..g.heads).map(|_| random.next()).collect();
        let accepted = slots.iter().map(|slot| slot.previous).collect::<Vec<_>>();
        let mut window = vec![SENTINEL; g.banks * g.window_bank()];
        let mut state = vec![SENTINEL; g.banks * g.state_bank()];
        let mut tape = vec![SENTINEL; g.banks * g.tape_bank()];
        window[..g.window_bank()].fill(0.0);
        state[..g.state_bank()].fill(0.0);
        tape[..g.tape_bank()].fill(0.0);
        for bank in 1..g.banks {
            if accepted.contains(&bank) {
                for value in &mut window[bank * g.window_bank()..][..g.window_bank()] {
                    *value = random.next();
                }
                for value in &mut state[bank * g.state_bank()..][..g.state_bank()] {
                    *value = random.next() * 0.5;
                }
                // Tape rows: inputs, B and decays in (0.5, 1).
                let (u, b) = (g.heads * g.head_width, g.groups * g.state_width);
                for entry in 0..g.tape {
                    let row =
                        &mut tape[bank * g.tape_bank() + entry * g.tape_row()..][..g.tape_row()];
                    for (index, value) in row.iter_mut().enumerate() {
                        *value = if index < u {
                            random.next() * 0.3
                        } else if index < u + b {
                            random.next()
                        } else {
                            0.75 + 0.25 * random.next()
                        };
                    }
                }
            }
        }
        Self {
            geometry,
            bf16: false,
            rows,
            slots,
            projection,
            convolution,
            bias,
            rate,
            time_bias,
            skip,
            window,
            state,
            tape,
            slab_banks: 2,
        }
    }

    /// The next advance of the same layer after `outcome`: new projection
    /// rows for `slots` (reading the versions they name), the same weights,
    /// and the arenas `outcome` left.
    fn continued(&self, outcome: &Outcome, rows: usize, slots: Vec<SlotCase>, seed: u64) -> Self {
        let fresh = Case::new(self.geometry, rows, slots, seed);
        let projection = if self.bf16 {
            fresh
                .projection
                .iter()
                .map(|value| bf16_round(*value))
                .collect()
        } else {
            fresh.projection.clone()
        };
        Self {
            projection,
            convolution: self.convolution.clone(),
            bias: self.bias.clone(),
            rate: self.rate.clone(),
            time_bias: self.time_bias.clone(),
            skip: self.skip.clone(),
            window: outcome.window.clone(),
            state: outcome.state.clone(),
            tape: outcome.tape.clone(),
            bf16: self.bf16,
            ..fresh
        }
    }

    /// BF16 activations: projection and window values are BF16 numbers.
    fn with_bf16_activations(mut self) -> Self {
        for value in self.projection.iter_mut().chain(self.window.iter_mut()) {
            *value = bf16_round(*value);
        }
        self.bf16 = true;
        self
    }

    fn activation(&self) -> Element {
        if self.bf16 {
            Element::bf16()
        } else {
            Element::f32()
        }
    }

    /// The f64 host model of the entry contract.
    fn host(&self) -> Outcome {
        let g = self.geometry;
        let (nh, p, n, c) = (g.heads, g.head_width, g.state_width, g.convolution);
        let (channels, width) = (g.channels(), g.projection_width());
        let x_column = nh * p;
        let dt = 2 * nh * p + 2 * g.groups * n;
        let mut mixed = vec![0.0f32; self.rows * nh * p];
        let mut window = self.window.clone();
        let mut state = self.state.clone();
        let mut tape = self.tape.clone();
        for (slot, first) in self.slots.iter().zip(firsts(&self.slots)) {
            let mut current = state[slot.previous * g.state_bank()..][..g.state_bank()]
                .iter()
                .map(|value| *value as f64)
                .collect::<Vec<_>>();
            for entry in 0..slot.taped {
                let row = &self.tape[slot.previous * g.tape_bank() + entry * g.tape_row()..]
                    [..g.tape_row()];
                for head in 0..nh {
                    let decay = row[nh * p + g.groups * n + head] as f64;
                    let b = &row[nh * p + g.group_of(head) * n..][..n];
                    for channel in 0..p {
                        let input = row[head * p + channel] as f64;
                        let s = &mut current[(head * p + channel) * n..][..n];
                        for column in 0..n {
                            s[column] = s[column] * decay + input * b[column] as f64;
                        }
                    }
                }
            }
            let publish = |current: &[f64], state: &mut Vec<f32>| {
                for (index, value) in current.iter().enumerate() {
                    state[slot.following * g.state_bank() + index] = *value as f32;
                }
            };
            if slot.stop == 0 {
                publish(&current, &mut state);
            }
            let raw = |position: isize, channel: usize| -> f32 {
                if position < 0 {
                    self.window[slot.previous * g.window_bank()
                        + (slot.taped as isize + c as isize - 1 + position) as usize * channels
                        + channel]
                } else {
                    self.projection[(first + position as usize) * width + x_column + channel]
                }
            };
            let recorded = g.tape.min(slot.rows - slot.stop);
            for local in 0..slot.rows {
                let row = first + local;
                let prepared = (0..channels)
                    .map(|channel| {
                        let mut sum = self.bias[channel] as f64;
                        for tap in 0..c {
                            sum += self.convolution[channel * c + tap] as f64
                                * raw(local as isize + tap as isize - (c as isize - 1), channel)
                                    as f64;
                        }
                        sum / (1.0 + (-sum).exp())
                    })
                    .collect::<Vec<_>>();
                let entry = (local >= slot.stop && local - slot.stop < recorded)
                    .then(|| slot.following * g.tape_bank() + (local - slot.stop) * g.tape_row());
                for head in 0..nh {
                    let group = g.group_of(head);
                    let b = &prepared[nh * p + group * n..][..n];
                    let cc = &prepared[nh * p + g.groups * n + group * n..][..n];
                    let shifted = self.projection[row * width + dt + head] as f64
                        + self.time_bias[head] as f64;
                    let delta = shifted.max(0.0) + (1.0 + (-shifted.abs()).exp()).ln();
                    let decay = (self.rate[head] as f64 * delta).exp();
                    if let Some(entry) = entry {
                        tape[entry + nh * p + g.groups * n + head] = decay as f32;
                    }
                    for channel in 0..p {
                        let value = prepared[head * p + channel];
                        let input = delta * value;
                        if let Some(entry) = entry {
                            tape[entry + head * p + channel] = input as f32;
                        }
                        let s = &mut current[(head * p + channel) * n..][..n];
                        let mut output = 0.0;
                        for column in 0..n {
                            s[column] = s[column] * decay + input * b[column];
                            output += s[column] * cc[column];
                        }
                        mixed[(row * nh + head) * p + channel] =
                            (output + self.skip[head] as f64 * value) as f32;
                    }
                }
                if let Some(entry) = entry {
                    for column in 0..g.groups * n {
                        tape[entry + nh * p + column] = prepared[nh * p + column] as f32;
                    }
                }
                if local + 1 == slot.stop {
                    publish(&current, &mut state);
                }
            }
            for row in 0..c - 1 + recorded {
                for channel in 0..channels {
                    window[slot.following * g.window_bank() + row * channels + channel] = raw(
                        slot.stop as isize + row as isize - (c as isize - 1),
                        channel,
                    );
                }
            }
        }
        Outcome {
            mixed,
            window,
            state,
            tape,
        }
    }

    fn oracle(&self) -> Outcome {
        use evaluate::{floats, portable, ranges, read_floats, u32_arg, unsigned, zeros};
        use seismic_lang::types::DType;
        let a = Element::f32();
        let g = self.geometry;
        let count = self.slots.len();
        let each = |value: fn(&SlotCase) -> usize| {
            unsigned(
                [count],
                &self
                    .slots
                    .iter()
                    .map(|s| value(s) as i32)
                    .collect::<Vec<_>>(),
            )
        };
        let values = portable::<state_space::Entry>(
            &state_space::Spec {
                a,
                precision: PrecisionContract::Exact,
            },
            &[
                ("M", self.rows),
                ("B", count),
                ("S", g.banks),
                ("T", g.tape),
                ("C", g.convolution),
                ("NH", g.heads),
                ("P", g.head_width),
                ("G", g.groups),
                ("N", g.state_width),
            ],
            vec![
                (
                    "projection",
                    floats([self.rows, g.projection_width()], &self.projection),
                ),
                (
                    "convolution",
                    floats([g.channels(), g.convolution], &self.convolution),
                ),
                ("convolution_bias", floats([g.channels()], &self.bias)),
                ("rate", floats([g.heads], &self.rate)),
                ("time_bias", floats([g.heads], &self.time_bias)),
                ("skip", floats([g.heads], &self.skip)),
                (
                    "window",
                    floats([g.banks, g.window_rows(), g.channels()], &self.window),
                ),
                (
                    "state",
                    floats([g.banks, g.heads, g.head_width, g.state_width], &self.state),
                ),
                ("tape", floats([g.banks, g.tape, g.tape_row()], &self.tape)),
                ("stop", each(|s| s.stop)),
                ("previous_bank", each(|s| s.previous)),
                ("previous_tape", each(|s| s.taped)),
                ("following_bank", each(|s| s.following)),
                (
                    "segments",
                    ranges([count], &segments(&self.slots, self.rows)),
                ),
                ("slab_banks", u32_arg(self.slab_banks as u32)),
                (
                    "out",
                    zeros(
                        if a == Element::bf16() {
                            DType::BF16
                        } else {
                            DType::F32
                        },
                        [self.rows, g.heads, g.head_width],
                    ),
                ),
            ],
            &["out", "window", "state", "tape"],
        );
        Outcome {
            mixed: read_floats(&values["out"]),
            window: read_floats(&values["window"]),
            state: read_floats(&values["state"]),
            tape: read_floats(&values["tape"]),
        }
    }
    fn execute(&self, device: &Device, regime: RowRegime, reuse: bool) -> Outcome {
        self.run(device, regime, self.bind(device, reuse))
    }
    fn run(&self, device: &Device, regime: RowRegime, mut bound: Bound) -> Outcome {
        let g = self.geometry;
        let a = self.activation();
        let mut out = Tensor::zeros(
            &seismic::Charges::tally(device),
            a,
            &[self.rows, g.heads, g.head_width].map(|x| x as u64),
        )
        .unwrap();
        let kernel = device
            .prepare_kernel_with_regime::<state_space::Entry>(
                &state_space::Spec {
                    a,
                    precision: PrecisionContract::Exact,
                },
                regime,
            )
            .unwrap();
        kernel
            .dispatch_with_dims(
                &state_space::Args {
                    projection: &bound.projection,
                    convolution: &bound.convolution,
                    convolution_bias: &bound.bias,
                    rate: &bound.rate,
                    time_bias: &bound.time_bias,
                    skip: &bound.skip,
                    window: &mut bound.window,
                    state: &mut bound.state,
                    tape: &mut bound.tape,
                    stop: CertifiedTensor::host(&bound.slots.stop),
                    previous_bank: CertifiedTensor::host(&bound.slots.previous),
                    previous_tape: CertifiedTensor::host(&bound.slots.previous_tape),
                    following_bank: CertifiedTensor::host(&bound.slots.following),
                    segments: CertifiedTensor::host(&bound.slots.segments),
                    slab_banks: self.slab_banks as u32,
                    out: &mut out,
                },
                &state_space::OutputArgs::default(),
                &[("G", g.groups as u64)],
            )
            .unwrap();
        Outcome {
            mixed: read(&out),
            window: read(&bound.window),
            state: read(&bound.state),
            tape: read(&bound.tape),
        }
    }
    fn bind(&self, device: &Device, reuse: bool) -> Bound {
        let g = self.geometry;
        let activation = self.activation();
        let mut arenas = vec![
            Arena {
                element: activation,
                bank_shape: vec![g.window_rows() as u64, g.channels() as u64],
                values: &self.window,
            },
            Arena {
                element: Element::f32(),
                bank_shape: vec![g.heads as u64, g.head_width as u64, g.state_width as u64],
                values: &self.state,
            },
        ];
        if g.tape > 0 {
            arenas.push(Arena {
                element: Element::f32(),
                bank_shape: vec![g.tape as u64, g.tape_row() as u64],
                values: &self.tape,
            });
        }
        let (slabs, mut logical) = slab_arenas(device, g.banks, self.slab_banks, &arenas, reuse);
        let tape = if g.tape > 0 {
            logical.pop().unwrap()
        } else {
            tensor(
                device,
                Element::f32(),
                &[g.banks as u64, 0, g.tape_row() as u64],
                &[],
            )
        };
        let state = logical.pop().unwrap();
        let window = logical.pop().unwrap();
        let heads = g.heads as u64;
        Bound {
            _slabs: slabs,
            projection: tensor(
                device,
                activation,
                &[self.rows as u64, g.projection_width() as u64],
                &self.projection,
            ),
            convolution: tensor(
                device,
                Element::f32(),
                &[g.channels() as u64, g.convolution as u64],
                &self.convolution,
            ),
            bias: tensor(device, Element::f32(), &[g.channels() as u64], &self.bias),
            rate: tensor(device, Element::f32(), &[heads], &self.rate),
            time_bias: tensor(device, Element::f32(), &[heads], &self.time_bias),
            skip: tensor(device, Element::f32(), &[heads], &self.skip),
            slots: SlotTensors::new(device, &self.slots, self.rows),
            window,
            state,
            tape,
        }
    }
}

/// Device tensors of one case; each call mutates its bank arenas.
struct Bound {
    _slabs: seismic::SlabTensor,
    projection: Tensor,
    convolution: Tensor,
    bias: Tensor,
    rate: Tensor,
    time_bias: Tensor,
    skip: Tensor,
    slots: SlotTensors,
    window: Tensor,
    state: Tensor,
    tape: Tensor,
}

fn errors(actual: &[f32], expected: &[f32]) -> (f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let scale = (expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
        / expected.len().max(1) as f64)
        .sqrt()
        .max(1e-12);
    let mut max = 0.0f64;
    let mut squares = 0.0f64;
    for (a, e) in actual.iter().zip(expected) {
        assert!(a.is_finite(), "non-finite output");
        let difference = (*a as f64 - *e as f64).abs();
        max = max.max(difference);
        squares += difference * difference;
    }
    (
        max / scale,
        (squares / actual.len().max(1) as f64).sqrt() / scale,
    )
}

/// Mixed outputs within `(max, rms)` relative tolerances; BF16 outputs are
/// compared with the reference rounded to BF16, each within one BF16 unit of
/// its magnitude plus the relative bound.
fn check_mixed(label: &str, bf16: bool, actual: &[f32], expected: &[f32], tolerance: (f64, f64)) {
    let (max, rms) = errors(actual, expected);
    println!("{label} mixed: max/rms {max:.3e} rms/rms {rms:.3e}");
    if bf16 {
        let scale = (expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
            / expected.len() as f64)
            .sqrt();
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            let rounded = bf16_round(*e) as f64;
            let allowed = rounded.abs() * 2f64.powi(-7) + tolerance.0 * scale;
            assert!(
                (*a as f64 - rounded).abs() <= allowed,
                "{label} mixed[{index}] {a} vs {rounded}"
            );
        }
        assert!(rms <= tolerance.1, "{label} mixed rms error {rms}");
    } else {
        assert!(
            max <= tolerance.0 && rms <= tolerance.1,
            "{label} mixed error {max} {rms}"
        );
    }
}

/// Compare one outcome with the reference. Mixed outputs and successor state
/// and tape are held to `(max, rms)` relative tolerances (BF16 outputs also
/// to one BF16 unit of their magnitude); windows are copies and must be
/// bit-exact; every non-successor bank must be untouched.
fn check(label: &str, case: &Case, actual: &Outcome, expected: &Outcome, tolerance: (f64, f64)) {
    let g = case.geometry;
    check_mixed(label, case.bf16, &actual.mixed, &expected.mixed, tolerance);
    for bank in 0..g.banks {
        let window = &actual.window[bank * g.window_bank()..][..g.window_bank()];
        let expected_window = &expected.window[bank * g.window_bank()..][..g.window_bank()];
        assert!(
            same_bits(window, expected_window),
            "{label} window bank {bank} differs"
        );
        let state = &actual.state[bank * g.state_bank()..][..g.state_bank()];
        let tape = &actual.tape[bank * g.tape_bank()..][..g.tape_bank()];
        let original_tape = &case.tape[bank * g.tape_bank()..][..g.tape_bank()];
        let successor = case.slots.iter().find(|slot| slot.following == bank);
        if let Some(slot) = successor {
            let expected_state = &expected.state[bank * g.state_bank()..][..g.state_bank()];
            let (max, rms) = errors(state, expected_state);
            println!("{label} state bank {bank}: max/rms {max:.3e} rms/rms {rms:.3e}");
            assert!(
                max <= tolerance.0 && rms <= tolerance.1,
                "{label} state error {max} {rms}"
            );
            let recorded = g.tape.min(slot.rows - slot.stop) * g.tape_row();
            if recorded > 0 {
                let (max, rms) = errors(
                    &tape[..recorded],
                    &expected.tape[bank * g.tape_bank()..][..recorded],
                );
                println!("{label} tape bank {bank}: max/rms {max:.3e} rms/rms {rms:.3e}");
                assert!(
                    max <= tolerance.0 && rms <= tolerance.1,
                    "{label} tape error {max} {rms}"
                );
            }
            assert!(
                same_bits(&tape[recorded..], &original_tape[recorded..]),
                "{label} wrote tape rows of bank {bank} past its recorded rows"
            );
        } else {
            let original = &case.state[bank * g.state_bank()..][..g.state_bank()];
            assert!(
                same_bits(state, original) && same_bits(tape, original_tape),
                "{label} wrote bank {bank}, which is not a successor"
            );
        }
    }
}

const SMALL: Geometry = Geometry {
    heads: 4,
    head_width: 32,
    groups: 2,
    state_width: 32,
    convolution: 4,
    banks: 7,
    tape: 3,
};

fn small_cases() -> Vec<(&'static str, Case)> {
    vec![
        (
            "one row from the zero seed",
            Case::new(SMALL, 1, vec![slot(1, 1, 0, 3)], 1),
        ),
        (
            "short slots shorter than the window, padded rows",
            Case::new(
                SMALL,
                8,
                vec![slot(2, 2, 1, 4), slot(1, 1, 2, 5), slot(3, 3, 0, 3)],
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
            "pieces across slots, interior and zero stops",
            Case::new(
                SMALL,
                128,
                vec![
                    slot(70, 45, 1, 4),
                    version(37, 37, 2, 5, 2),
                    slot(20, 0, 3, 6),
                ],
                4,
            ),
        ),
    ]
}

#[test]
fn state_space_matches_interpreter_and_host() {
    for (label, case) in small_cases() {
        let oracle = case.oracle();
        check(
            &format!("{label}: host vs body"),
            &case,
            &case.host(),
            &oracle,
            (1e-4, 1e-5),
        );
        for device in devices() {
            let backend = device.backend().as_str();
            for reuse in [false, true] {
                for regime in [RowRegime::General, row_regime(case.rows)] {
                    let actual = case.execute(&device, regime, reuse);
                    check(
                        &format!("{backend} {label} {regime:?} reused slab {reuse}"),
                        &case,
                        &actual,
                        &oracle,
                        (2e-5, 2e-6),
                    );
                }
            }
        }
    }
}

/// Nemotron-H Mamba-2 geometries (plan §4.6, brief §2): heads NH, head width
/// P = 64, groups G = 8, state N = 128, conv 4.
fn nemotron() -> [(&'static str, Geometry); 3] {
    let geometry = |heads| Geometry {
        heads,
        head_width: 64,
        groups: 8,
        state_width: 128,
        convolution: 4,
        banks: 6,
        tape: 15,
    };
    [
        ("Lightning", geometry(64)),
        ("Super", geometry(128)),
        ("Ultra", geometry(256)),
    ]
}

/// Decode, a 16-row verify from a tape version recording its tape, and a
/// 160-row prefill over two slots (pieces, an interior stop), BF16
/// activations, step and chunk, against the host model.
#[test]
fn nemotron_geometries_agree_with_the_host_model() {
    for (name, geometry) in nemotron() {
        for (label, rows, slots) in [
            ("decode", 1, vec![slot(1, 1, 1, 3)]),
            (
                "batched decode",
                3,
                vec![slot(1, 1, 1, 3), slot(1, 1, 0, 4), slot(1, 1, 2, 5)],
            ),
            ("verify 16", 16, vec![version(16, 1, 1, 3, 4)]),
            (
                "prefill 160, two slots",
                160,
                vec![slot(100, 77, 1, 3), slot(60, 60, 2, 4)],
            ),
        ] {
            let case = Case::new(geometry, rows, slots, 21).with_bf16_activations();
            let host = case.host();
            for device in devices() {
                let backend = device.backend().as_str();
                let label = format!("{backend} {name} {label}");
                let step = case.execute(&device, RowRegime::General, false);
                check(&format!("{label}: step"), &case, &step, &host, (1e-4, 3e-3));
                let chunk = case.execute(&device, row_regime(case.rows), false);
                check(
                    &format!("{label}: chunk"),
                    &case,
                    &chunk,
                    &host,
                    (1e-3, 3e-3),
                );
            }
        }
    }
}

/// A slot of at most 16 rows gets the step's bits from the chunk entry too,
/// whatever its peers (here a 40-row slot on the chunked path), so a
/// request's verify rows never depend on the class; `ROWS` never changes bits.
#[test]
fn short_slots_match_general_schedule_in_prefill() {
    let (_, lightning) = nemotron()[0];
    let geometry = Geometry {
        banks: 11,
        tape: 0,
        ..lightning
    };
    let slots = vec![
        slot(4, 1, 1, 6),
        slot(16, 9, 2, 7),
        slot(40, 40, 3, 8),
        slot(1, 1, 4, 9),
        slot(7, 0, 5, 10),
    ];
    let case = Case::new(geometry, 70, slots, 31).with_bf16_activations();
    let row_elements = geometry.heads * geometry.head_width;
    for device in devices() {
        let backend = device.backend().as_str();
        let step = case.execute(&device, RowRegime::General, false);
        {
            let chunk = case.execute(&device, row_regime(case.rows), false);
            let mut first = 0;
            for s in &case.slots {
                let range = first * row_elements..(first + s.rows) * row_elements;
                first += s.rows;
                if s.rows > 16 {
                    continue;
                }
                let bank =
                    s.following * geometry.state_bank()..(s.following + 1) * geometry.state_bank();
                assert!(
                    same_bits(&step.mixed[range.clone()], &chunk.mixed[range])
                        && same_bits(&step.state[bank.clone()], &chunk.state[bank]),
                    "{backend} prefill: a {}-row slot differs from the step",
                    s.rows
                );
            }
        }
    }
}

/// A committed tape version (bank, j) equals a run that published after those
/// rows: the next advance from either has the same bits. The tentative
/// advance is a 5-row verify slot (stop 1).
#[test]
fn tape_versions_equal_runs_that_stopped_there() {
    let verify = 5;
    let (_, lightning) = nemotron()[0];
    let geometry = Geometry {
        banks: 4,
        tape: verify - 1,
        ..lightning
    };
    for device in devices() {
        let backend = device.backend().as_str();
        for regime in [RowRegime::General, RowRegime::Verify] {
            let run = |case: &Case| case.execute(&device, regime, false);
            for accepted in 0..verify {
                let tentative = Case::new(geometry, verify, vec![slot(verify, 1, 1, 2)], 41)
                    .with_bf16_activations();
                let first = run(&tentative);
                let continued =
                    tentative.continued(&first, 3, vec![version(3, 3, 2, 3, accepted)], 42);
                let from_tape = run(&continued);
                let stopped =
                    Case::new(geometry, verify, vec![slot(verify, 1 + accepted, 1, 2)], 41)
                        .with_bf16_activations();
                let reference_first = run(&stopped);
                let expected =
                    run(&stopped.continued(&reference_first, 3, vec![slot(3, 3, 2, 3)], 42));
                let bank = |values: &[f32], size: usize| values[3 * size..4 * size].to_vec();
                assert!(
                    same_bits(&from_tape.mixed, &expected.mixed)
                        && same_bits(
                            &bank(&from_tape.state, geometry.state_bank()),
                            &bank(&expected.state, geometry.state_bank())
                        )
                        && same_bits(
                            &bank(&from_tape.window, geometry.window_bank()),
                            &bank(&expected.window, geometry.window_bank())
                        ),
                    "{backend} {regime:?}: version (bank, {accepted}) differs from a run that stopped after {} rows",
                    1 + accepted
                );
                check(
                    &format!("{backend} {regime:?}: from version (bank, {accepted})"),
                    &continued,
                    &from_tape,
                    &continued.host(),
                    (1.5e-2, 3e-3),
                );
            }
        }
    }
}

/// A prefill split into chunks, each continuing from the bank the previous
/// published, agrees with the host model of one run (the dual form's pieces
/// start at each call's slot, so the bits may differ from one call).
#[test]
fn chunk_boundaries_continue_the_state() {
    let (_, lightning) = nemotron()[0];
    let geometry = Geometry {
        banks: 6,
        tape: 0,
        ..lightning
    };
    let whole = Case::new(geometry, 200, vec![slot(200, 200, 1, 2)], 23).with_bf16_activations();
    let expected = whole.host();
    let width = geometry.projection_width();
    for device in devices() {
        let backend = device.backend().as_str();
        let mut mixed = Vec::new();
        let mut state: Option<(Case, Outcome)> = None;
        for (chunk, (first, rows)) in [(0usize, 77usize), (77, 1), (78, 122)]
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
            case.projection = whole.projection[first * width..(first + rows) * width].to_vec();
            let outcome = case.execute(&device, row_regime(case.rows), false);
            mixed.extend_from_slice(&outcome.mixed);
            state = Some((case, outcome));
        }
        let (_, last) = state.unwrap();
        check_mixed(
            &format!("{backend} chunked prefill"),
            true,
            &mixed,
            &expected.mixed,
            (1e-3, 3e-3),
        );
        let bank = |values: &[f32], bank: usize| {
            values[bank * geometry.state_bank()..][..geometry.state_bank()].to_vec()
        };
        let (max, rms) = errors(&bank(&last.state, 5), &bank(&expected.state, 2));
        println!("{backend} chunked prefill state: max/rms {max:.3e} rms/rms {rms:.3e}");
        assert!(
            max <= 1e-3 && rms <= 1e-4,
            "{backend}: chunked prefill state differs: {max} {rms}"
        );
        let window = |values: &[f32], bank: usize| {
            values[bank * geometry.window_bank()..][..geometry.window_bank()].to_vec()
        };
        assert!(
            same_bits(&window(&last.window, 5), &window(&expected.window, 2)),
            "{backend}: chunked window differs"
        );
    }
}

/// One `state_space_gate` call: `rows` rows of G groups of U heads of width P,
/// the projection's z segment first (its other columns unread).
struct GateCase {
    groups: usize,
    heads: usize,
    width: usize,
    rows: usize,
    columns: usize,
    mixed: Vec<f32>,
    projection: Vec<f32>,
    norm: Vec<f32>,
    epsilon: f32,
}

impl GateCase {
    fn new(groups: usize, heads: usize, width: usize, rows: usize, seed: u64) -> Self {
        let mut random = Random(seed);
        let channels = groups * heads * width;
        let columns = 2 * channels + 17;
        Self {
            groups,
            heads,
            width,
            rows,
            columns,
            mixed: (0..rows * channels)
                .map(|_| bf16_round(random.next() * 2.0))
                .collect(),
            projection: (0..rows * columns)
                .map(|_| bf16_round(random.next() * 3.0))
                .collect(),
            norm: (0..channels).map(|_| 0.5 + random.next()).collect(),
            epsilon: 1e-5,
        }
    }

    /// The f64 host model.
    fn host(&self) -> Vec<f32> {
        let channels = self.groups * self.heads * self.width;
        let span = self.heads * self.width;
        let mut out = vec![0.0f32; self.rows * channels];
        for row in 0..self.rows {
            for group in 0..self.groups {
                let gated = (0..span)
                    .map(|column| {
                        let channel = group * span + column;
                        let gate = self.projection[row * self.columns + channel] as f64;
                        self.mixed[row * channels + channel] as f64 * gate / (1.0 + (-gate).exp())
                    })
                    .collect::<Vec<_>>();
                let inverse = 1.0
                    / (gated.iter().map(|v| v * v).sum::<f64>() / span as f64
                        + self.epsilon as f64)
                        .sqrt();
                for (column, value) in gated.iter().enumerate() {
                    let channel = group * span + column;
                    out[row * channels + channel] =
                        (value * inverse * self.norm[channel] as f64) as f32;
                }
            }
        }
        out
    }

    fn oracle(&self) -> Vec<f32> {
        use evaluate::{activation, f32_arg, floats, portable, read_floats, zeros};
        let a = Element::bf16();
        let shape = [self.rows, self.groups * self.heads, self.width];
        let values = portable::<state_space_gate::Entry>(
            &state_space_gate::Spec {
                a,
                precision: PrecisionContract::Exact,
            },
            &[
                ("M", self.rows),
                ("G", self.groups),
                ("U", self.heads),
                ("P", self.width),
                ("J", self.columns),
            ],
            vec![
                ("mixed", activation(a, shape, &self.mixed)),
                (
                    "projection",
                    activation(a, [self.rows, self.columns], &self.projection),
                ),
                (
                    "state_norm",
                    floats([self.groups, self.heads, self.width], &self.norm),
                ),
                ("eps", f32_arg(self.epsilon)),
                ("out", zeros(seismic_lang::types::DType::BF16, shape)),
            ],
            &["out"],
        );
        read_floats(&values["out"])
    }
    fn execute(&self, device: &Device) -> Vec<f32> {
        let charges = seismic::Charges::tally(device);
        let heads = (self.groups * self.heads) as u64;
        let mixed = tensor(
            device,
            Element::bf16(),
            &[self.rows as u64, heads, self.width as u64],
            &self.mixed,
        );
        let projection = tensor(
            device,
            Element::bf16(),
            &[self.rows as u64, self.columns as u64],
            &self.projection,
        );
        let norm = tensor(
            device,
            Element::f32(),
            &[self.groups as u64, self.heads as u64, self.width as u64],
            &self.norm,
        );
        let mut out = Tensor::zeros(
            &charges,
            Element::bf16(),
            &[self.rows as u64, heads, self.width as u64],
        )
        .unwrap();
        device
            .prepare_kernel_with_regime::<state_space_gate::Entry>(
                &state_space_gate::Spec {
                    a: Element::bf16(),
                    precision: PrecisionContract::Exact,
                },
                row_regime(self.rows),
            )
            .unwrap()
            .dispatch_in_place(&state_space_gate::Args {
                mixed: &mixed,
                projection: &projection,
                state_norm: &norm,
                eps: self.epsilon,
                out: &mut out,
            })
            .unwrap();
        read(&out)
    }
}

/// The gate against the body on a small case, and against the host model at
/// the Nemotron-H groups (8 groups of 8 / 16 / 32 heads of 64 channels).
#[test]
fn gate_matches_the_portable_body_and_host_model() {
    let small = GateCase::new(2, 3, 16, 5, 61);
    let oracle = small.oracle();
    check_mixed(
        "gate: host vs body",
        true,
        &oracle,
        &small.host(),
        (1e-6, 3e-3),
    );
    for device in devices() {
        let backend = device.backend().as_str();
        check_mixed(
            &format!("{backend} gate small"),
            true,
            &small.execute(&device),
            &small.host(),
            (1e-6, 3e-3),
        );
        for (name, heads) in [("Lightning", 8), ("Super", 16), ("Ultra", 32)] {
            for rows in [1, 16, 70] {
                let case = GateCase::new(8, heads, 64, rows, 62);
                check_mixed(
                    &format!("{backend} gate {name} {rows} rows"),
                    true,
                    &case.execute(&device),
                    &case.host(),
                    (1e-6, 3e-3),
                );
            }
        }
    }
}

#[test]
fn padded_empty_slots_preserve_banks_and_outputs() {
    let geometry = Geometry {
        banks: 8,
        tape: 4,
        ..SMALL
    };
    let slots = vec![slot(3, 3, 0, 1), slot(2, 1, 2, 3), slot(1, 1, 4, 5)];
    let case = Case::new(geometry, 8, slots, 88);
    let active_elems = 6 * geometry.heads * geometry.head_width;
    for device in devices() {
        let backend = device.backend().as_str();
        for regime in [RowRegime::General, row_regime(case.rows)] {
            let expected = case.execute(&device, regime, false);
            let mut bound = case.bind(&device, false);
            bound.slots = SlotTensors::padded(&device, &case.slots, case.rows, 4);
            let actual = case.run(&device, regime, bound);
            assert!(
                same_bits(
                    &actual.mixed[..active_elems],
                    &expected.mixed[..active_elems]
                ),
                "{backend} {regime:?}: padded-slot mixed output differs"
            );
            assert!(
                same_bits(&actual.window, &expected.window)
                    && same_bits(&actual.state, &expected.state)
                    && same_bits(&actual.tape, &expected.tape),
                "{backend} {regime:?}: padded-slot bank arenas differ"
            );
        }
    }
}

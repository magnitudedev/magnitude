//! Typed gated and per-channel delta recurrence against the independent f64
//! trajectory, the checked computation interpreter and exact publication checks.
mod common;
#[path = "recurrent_stages/cuda.rs"]
mod cuda;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "recurrent_stages/vulkan.rs"]
mod vulkan;
use evaluate::row_regime;
#[path = "common/recurrent_bound.rs"]
mod recurrent_bound;
mod versions_common;
use common::bound;
use common::bound::Float;
use magnitude_kernels::entries::{gated_delta, kimi_delta};
use recurrent_bound::{
    Bounds, CUDA_CHUNK_PIECE, METAL_CHUNK_PIECE, Native, RowTrace, SEQUENTIAL_ROWS, Shape,
    SlotTrace, StateRow, Trace, VULKAN_CHUNK_PIECE,
};
use seismic::{
    BackendName, Device, Element, PrecisionContract, Tensor,
    kernel::{CertifiedTensor, RowRegime},
};
use versions_common::{
    Arena, SlotCase, SlotTensors, devices, read, segments, slab_arenas, slot, tensor,
};
const SENTINEL: f32 = 7.25;

#[derive(Clone, Copy)]
struct Geometry {
    key_heads: usize,
    value_heads: usize,
    width: usize,
    /// Decay inputs per value head (DW): 1, or `width` (one per key channel).
    decay_width: usize,
    convolution: usize,
    banks: usize,
    /// Tape rows per bank (T).
    tape: usize,
}

impl Geometry {
    fn channels(self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.width
    }
    /// A case's input row: qkv | z | a (NV * DW) | b, Gated DeltaNet's
    /// projection row; Kimi Delta Attention's entries take it as four
    /// operands ([`Case::operands`]).
    fn projection_width(self) -> usize {
        self.channels() + self.value_heads * self.width + self.decays() + self.value_heads
    }
    /// Decay inputs of a row (NV * DW).
    fn decays(self) -> usize {
        self.value_heads * self.decay_width
    }
    fn window_rows(self) -> usize {
        self.convolution - 1 + self.tape
    }
    fn window_bank(self) -> usize {
        self.window_rows() * self.channels()
    }
    fn delta_bank(self) -> usize {
        self.value_heads * self.width * self.width
    }
    /// Floats of one tape row: u [NV, W] | k [NK, W] | d [NV, DW].
    fn tape_row(self) -> usize {
        (self.value_heads + self.key_heads) * self.width + self.decays()
    }
    fn tape_bank(self) -> usize {
        self.tape * self.tape_row()
    }
}
struct Case {
    geometry: Geometry,
    bf16: bool,
    rows: usize,
    slots: Vec<SlotCase>,
    grouped: bool,
    /// The output gate's code: 0 SiLU, 1 sigmoid.
    gate_function: i32,
    epsilon: f32,
    /// The gating's RMS epsilon.
    rms_epsilon: f32,
    /// Input rows qkv | z | a | b ([`Geometry::projection_width`]).
    projection: Vec<f32>,
    convolution: Vec<f32>,
    rate: Vec<f32>,
    /// One per decay input (NV * DW).
    time_bias: Vec<f32>,
    /// The bounded-sigmoid decay's lower bound; the softplus decay without.
    decay_lower: Option<f32>,
    /// The recurrent norm weights (W).
    norm: Vec<f32>,
    window: Vec<f32>,
    delta: Vec<f32>,
    tape: Vec<f32>,
    /// The f64 host's trajectory, once a check asks for it.
    trace: std::cell::OnceCell<Trace>,
    /// Each form's bounds on this case, derived once.
    bounds: std::cell::RefCell<std::collections::HashMap<Native, std::rc::Rc<Bounds>>>,
}

struct Outcome {
    gated: Vec<f32>,
    window: Vec<f32>,
    delta: Vec<f32>,
    tape: Vec<f32>,
}
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

impl Case {
    /// Rows are packed after the slots, as the batch packer pads them.
    fn new(
        geometry: Geometry,
        rows: usize,
        slots: Vec<SlotCase>,
        grouped: bool,
        seed: u64,
    ) -> Self {
        let mut random = Random(seed);
        let width = geometry.projection_width();
        let mut projection = (0..rows * width).map(|_| random.next()).collect::<Vec<_>>();
        let gates = geometry.channels() + geometry.value_heads * geometry.width;
        for row in 0..rows {
            // a: a spread of decays; beta input: both gate regimes.
            for input in 0..geometry.decays() {
                projection[row * width + gates + input] = random.next() * 3.0;
            }
            for head in 0..geometry.value_heads {
                projection[row * width + gates + geometry.decays() + head] = random.next() * 4.0;
            }
        }
        let convolution = (0..geometry.channels() * geometry.convolution)
            .map(|_| random.next() * 0.6)
            .collect();
        let rate = (0..geometry.value_heads)
            .map(|_| -(0.05 + 0.5 * (random.next() + 1.0)))
            .collect();
        let time_bias = (0..geometry.decays())
            .map(|_| random.next() * 0.5)
            .collect();
        let norm = (0..geometry.width)
            .map(|_| 1.0 + 0.5 * random.next())
            .collect();
        let accepted = slots.iter().map(|slot| slot.previous).collect::<Vec<_>>();
        let mut window = vec![SENTINEL; geometry.banks * geometry.window_bank()];
        let mut delta = vec![SENTINEL; geometry.banks * geometry.delta_bank()];
        let mut tape = vec![SENTINEL; geometry.banks * geometry.tape_bank()];
        window[..geometry.window_bank()].fill(0.0);
        delta[..geometry.delta_bank()].fill(0.0);
        tape[..geometry.tape_bank()].fill(0.0);
        for bank in 1..geometry.banks {
            if accepted.contains(&bank) {
                for value in &mut window[bank * geometry.window_bank()..][..geometry.window_bank()]
                {
                    *value = random.next();
                }
                for value in &mut delta[bank * geometry.delta_bank()..][..geometry.delta_bank()] {
                    *value = random.next() * 0.3;
                }
                // Tape rows: innovations, keys and decays in (0.5, 1).
                let nvw = geometry.value_heads * geometry.width;
                let nkw = geometry.key_heads * geometry.width;
                for entry in 0..geometry.tape {
                    let row = &mut tape
                        [bank * geometry.tape_bank() + entry * geometry.tape_row()..]
                        [..geometry.tape_row()];
                    for (index, value) in row.iter_mut().enumerate() {
                        *value = if index < nvw {
                            random.next() * 0.3
                        } else if index < nvw + nkw {
                            random.next() * 0.2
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
            grouped,
            gate_function: 0,
            epsilon: 1.0e-6 * geometry.width as f32,
            rms_epsilon: 1.0e-6,
            projection,
            convolution,
            rate,
            time_bias,
            decay_lower: None,
            norm,
            window,
            delta,
            tape,
            trace: Default::default(),
            bounds: Default::default(),
        }
    }

    /// Kimi Delta Attention's decay: log d = lower * sigmoid(-rate * (a +
    /// bias)) with lower = -5, its inputs drawn so the log decays span
    /// (-5, 0) and reach both ends.
    fn with_bounded_decay(mut self) -> Self {
        let g = self.geometry;
        let width = g.projection_width();
        let first = g.channels() + g.value_heads * g.width;
        let mut random = Random(0x6b64 + self.rows as u64);
        for row in 0..self.rows {
            for input in 0..g.decays() {
                self.projection[row * width + first + input] = random.next() * 9.0;
            }
        }
        if self.bf16 {
            for value in &mut self.projection {
                *value = bf16_round(*value);
            }
        }
        self.decay_lower = Some(-5.0);
        self
    }

    /// Rows [first, first + rows) of this case as one slot `slot`, over the
    /// arenas `arenas` left (this case's own without).
    fn part(&self, first: usize, rows: usize, slot: SlotCase, arenas: Option<&Outcome>) -> Self {
        let width = self.geometry.projection_width();
        let (window, delta, tape) = match arenas {
            Some(outcome) => (
                outcome.window.clone(),
                outcome.delta.clone(),
                outcome.tape.clone(),
            ),
            None => (self.window.clone(), self.delta.clone(), self.tape.clone()),
        };
        Self {
            geometry: self.geometry,
            bf16: self.bf16,
            rows,
            slots: vec![slot],
            grouped: self.grouped,
            gate_function: self.gate_function,
            epsilon: self.epsilon,
            rms_epsilon: self.rms_epsilon,
            projection: self.projection[first * width..(first + rows) * width].to_vec(),
            convolution: self.convolution.clone(),
            rate: self.rate.clone(),
            time_bias: self.time_bias.clone(),
            decay_lower: self.decay_lower,
            norm: self.norm.clone(),
            window,
            delta,
            tape,
            trace: Default::default(),
            bounds: Default::default(),
        }
    }

    /// Whether the case is Kimi Delta Attention's (one bounded decay per key
    /// channel) rather than Gated DeltaNet's (one softplus decay per head).
    fn per_channel(&self) -> bool {
        let g = self.geometry;
        match (g.decay_width, self.decay_lower) {
            (1, None) => false,
            (width, Some(_)) if width == g.width => true,
            _ => panic!("a case has one softplus decay per head or one bounded decay per channel"),
        }
    }

    /// Kimi Delta Attention's four input operands: q | k | v, beta, z and
    /// the decay inputs a.
    fn operands(&self) -> [Vec<f32>; 4] {
        let g = self.geometry;
        let (channels, z, decays) = (g.channels(), g.value_heads * g.width, g.decays());
        let mut operands = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for row in self.projection.chunks_exact(g.projection_width()) {
            operands[0].extend_from_slice(&row[..channels]);
            operands[1].extend_from_slice(&row[channels + z + decays..]);
            operands[2].extend_from_slice(&row[channels..channels + z]);
            operands[3].extend_from_slice(&row[channels + z..channels + z + decays]);
        }
        operands
    }

    /// The log decay of decay input `input` (of value head `head`) at `row`.
    /// The decay input `input` (of NV * DW) of `row`: `a + time_bias`.
    fn shifted(&self, row: usize, input: usize) -> f64 {
        let g = self.geometry;
        let first = g.channels() + g.value_heads * g.width;
        let a = self.projection[row * g.projection_width() + first + input] as f64;
        a + self.time_bias[input] as f64
    }

    fn log_decay(&self, row: usize, head: usize, input: usize) -> f64 {
        let shifted = self.shifted(row, input);
        let rate = self.rate[head] as f64;
        match self.decay_lower {
            None => rate * (shifted.max(0.0) + (1.0 + (-shifted.abs()).exp()).ln()),
            Some(lower) => lower as f64 / (1.0 + (rate * shifted).exp()),
        }
    }

    /// The next advance of the same layer after `outcome`: new projection rows
    /// for `slots` (reading the versions they name), the same weights, and the
    /// arenas `outcome` left.
    fn continued(&self, outcome: &Outcome, rows: usize, slots: Vec<SlotCase>, seed: u64) -> Self {
        let mut fresh = Case::new(self.geometry, rows, slots, self.grouped, seed);
        if self.decay_lower.is_some() {
            fresh = fresh.with_bounded_decay();
        }
        let round = |values: &[f32]| {
            if self.bf16 {
                values.iter().map(|value| bf16_round(*value)).collect()
            } else {
                values.to_vec()
            }
        };
        Self {
            projection: round(&fresh.projection),
            convolution: self.convolution.clone(),
            rate: self.rate.clone(),
            time_bias: self.time_bias.clone(),
            decay_lower: self.decay_lower,
            norm: self.norm.clone(),
            window: outcome.window.clone(),
            delta: outcome.delta.clone(),
            tape: outcome.tape.clone(),
            bf16: self.bf16,
            gate_function: self.gate_function,
            ..fresh
        }
    }

    /// Gate the outputs with the sigmoid of z (code 1) in place of SiLU.
    fn with_sigmoid_gate(mut self) -> Self {
        self.gate_function = 1;
        self
    }

    /// BF16 activations: projection and window values are BF16 numbers.
    fn with_bf16_activations(mut self) -> Self {
        for value in self.projection.iter_mut().chain(self.window.iter_mut()) {
            *value = bf16_round(*value);
        }
        self.bf16 = true;
        self
    }

    /// Force near-total decay on some rows: a recurrence reset.
    fn with_resets(mut self, rows: &[usize]) -> Self {
        let width = self.geometry.projection_width();
        let alpha = self.geometry.channels() + self.geometry.value_heads * self.geometry.width;
        for &row in rows {
            for input in 0..self.geometry.decays() {
                self.projection[row * width + alpha + input] = 250.0;
            }
        }
        self
    }
    /// The f64 host's trajectory, which every bound of this case derives from.
    fn trace(&self) -> &Trace {
        self.trace.get_or_init(|| self.host_traced().1)
    }

    /// `native`'s bounds on this case.
    fn bounds(&self, native: Native) -> std::rc::Rc<Bounds> {
        self.bounds
            .borrow_mut()
            .entry(native)
            .or_insert_with(|| std::rc::Rc::new(self.trace().bounds(native)))
            .clone()
    }

    /// The f64 host model of the entry contract.
    fn host(&self) -> Outcome {
        self.host_traced().0
    }

    /// The f64 host model of the entry contract, with the trajectory its
    /// bounds are derived from ([`recurrent_bound::Trace`]).
    fn host_traced(&self) -> (Outcome, Trace) {
        let g = self.geometry;
        let (nk, nv, w, c) = (g.key_heads, g.value_heads, g.width, g.convolution);
        let dw = g.decay_width;
        let channels = g.channels();
        let width = g.projection_width();
        let key_of = |head: usize| {
            if self.grouped {
                head * nk / nv
            } else {
                head % nk
            }
        };
        let norm_of = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut mixed = vec![0.0f32; self.rows * nv * w];
        let mut window = self.window.clone();
        let mut delta = self.delta.clone();
        let mut tape = self.tape.clone();
        let mut rows: Vec<RowTrace> = Vec::with_capacity(self.rows);
        let mut slots: Vec<SlotTrace> = Vec::new();
        let mut first = 0;
        for slot in &self.slots {
            let mut state = delta[slot.previous * g.delta_bank()..][..g.delta_bank()]
                .iter()
                .map(|value| *value as f64)
                .collect::<Vec<_>>();
            let mut replay = Vec::with_capacity(slot.taped * nv * w);
            // The version: the bank's state advanced by its first tape rows.
            for entry in 0..slot.taped {
                let row = &self.tape[slot.previous * g.tape_bank() + entry * g.tape_row()..]
                    [..g.tape_row()];
                for head in 0..nv {
                    let decay = &row[(nv + nk) * w + head * dw..][..dw];
                    let key = &row[nv * w + key_of(head) * w..][..w];
                    let largest = decay.iter().fold(0.0f32, |a, b| a.max(*b));
                    for state_row in 0..w {
                        let innovation = row[head * w + state_row] as f64;
                        let s = &mut state[(head * w + state_row) * w..][..w];
                        for column in 0..w {
                            s[column] *= decay[column % dw] as f64;
                        }
                        let decayed = norm_of(s);
                        for column in 0..w {
                            s[column] += innovation * key[column] as f64;
                        }
                        replay.push([largest, decayed as f32, norm_of(s) as f32]);
                    }
                }
            }
            // `replay` was pushed entry-major, head, state row: the trace's
            // layout.
            slots.push(SlotTrace {
                first,
                rows: slot.rows,
                stop: slot.stop,
                previous: slot.previous,
                following: slot.following,
                taped: slot.taped,
                replay,
            });
            let publish = |state: &[f64], delta: &mut Vec<f32>| {
                for (index, value) in state.iter().enumerate() {
                    delta[slot.following * g.delta_bank() + index] = *value as f32;
                }
            };
            if slot.stop == 0 {
                publish(&state, &mut delta);
            }
            // Raw input `position` (slot-local) of a channel.
            let raw = |position: isize, channel: usize| -> f32 {
                if position < 0 {
                    self.window[slot.previous * g.window_bank()
                        + (slot.taped as isize + c as isize - 1 + position) as usize * channels
                        + channel]
                } else {
                    self.projection[(first + position as usize) * width + channel]
                }
            };
            let input = |_row: usize, local: usize, tap: usize, channel: usize| -> f64 {
                raw(local as isize + tap as isize - (c as isize - 1), channel) as f64
            };
            let taped = g.tape.min(slot.rows - slot.stop);
            for local in 0..slot.rows {
                let row = first + local;
                let mut prepared = vec![0.0f64; channels];
                let mut trace = RowTrace {
                    abs_convolution: vec![0.0; channels],
                    convolved: vec![0.0; channels],
                    activated: vec![0.0; channels],
                    prepared: Vec::new(),
                    beta_input: vec![0.0; nv],
                    beta: vec![0.0; nv],
                    shifted: vec![0.0; nv * dw],
                    log_decay: vec![0.0; nv * dw],
                    gate: (0..nv * w)
                        .map(|index| self.projection[row * width + channels + index])
                        .collect(),
                    state: vec![StateRow::default(); nv * w],
                };
                for head in 0..2 * nk + nv {
                    let mut squares = 0.0;
                    for column in 0..w {
                        let channel = head * w + column;
                        let mut sum = self.convolution[channel * c + c - 1] as f64
                            * self.projection[row * width + channel] as f64;
                        let mut absolute = sum.abs();
                        for tap in 0..c - 1 {
                            let product = self.convolution[channel * c + tap] as f64
                                * input(row, local, tap, channel);
                            sum += product;
                            absolute += product.abs();
                        }
                        let value = sum / (1.0 + (-sum).exp());
                        trace.abs_convolution[channel] = absolute as f32;
                        trace.convolved[channel] = sum as f32;
                        trace.activated[channel] = value as f32;
                        prepared[channel] = value;
                        squares += value * value;
                    }
                    if head < 2 * nk {
                        let mut inverse = 1.0 / (squares + self.epsilon as f64).sqrt();
                        if head < nk {
                            inverse /= (w as f64).sqrt();
                        }
                        for column in 0..w {
                            prepared[head * w + column] *= inverse;
                        }
                    }
                }
                trace.prepared = prepared.iter().map(|v| *v as f32).collect();
                for value_head in 0..nv {
                    let key_head = key_of(value_head);
                    let beta_input = self.projection
                        [row * width + channels + nv * w + g.decays() + value_head]
                        as f64;
                    let beta = 1.0 / (1.0 + (-beta_input).exp());
                    trace.beta_input[value_head] = beta_input;
                    trace.beta[value_head] = beta;
                    for input in 0..dw {
                        let index = value_head * dw + input;
                        trace.shifted[index] = self.shifted(row, index);
                        trace.log_decay[index] = self.log_decay(row, value_head, index);
                    }
                    let factors = (0..dw)
                        .map(|input| trace.log_decay[value_head * dw + input].exp())
                        .collect::<Vec<_>>();
                    let query = &prepared[key_head * w..][..w];
                    let key = &prepared[(nk + key_head) * w..][..w];
                    let entry = (local >= slot.stop && local - slot.stop < taped).then(|| {
                        slot.following * g.tape_bank() + (local - slot.stop) * g.tape_row()
                    });
                    if let Some(entry) = entry {
                        for (input, factor) in factors.iter().enumerate() {
                            tape[entry + (nv + nk) * w + value_head * dw + input] = *factor as f32;
                        }
                        for column in 0..w {
                            tape[entry + nv * w + key_head * w + column] = key[column] as f32;
                        }
                    }
                    for state_row in 0..w {
                        let s = &mut state[(value_head * w + state_row) * w..][..w];
                        let before = norm_of(s);
                        let mut remembered = 0.0;
                        let mut absolute_key = 0.0;
                        for column in 0..w {
                            s[column] *= factors[column % dw];
                            remembered += s[column] * key[column];
                            absolute_key += (s[column] * key[column]).abs();
                        }
                        let decayed = norm_of(s);
                        let difference =
                            prepared[(2 * nk + value_head) * w + state_row] - remembered;
                        let residual = difference * beta;
                        if let Some(entry) = entry {
                            tape[entry + value_head * w + state_row] = residual as f32;
                        }
                        let mut output = 0.0;
                        let mut absolute_query = 0.0;
                        for column in 0..w {
                            s[column] += residual * key[column];
                            output += s[column] * query[column];
                            absolute_query += (s[column] * query[column]).abs();
                        }
                        mixed[(row * nv + value_head) * w + state_row] = output as f32;
                        trace.state[value_head * w + state_row] = StateRow {
                            before: before as f32,
                            decayed: decayed as f32,
                            abs_k: absolute_key as f32,
                            residual: difference.abs() as f32,
                            after: norm_of(s) as f32,
                            abs_q: absolute_query as f32,
                            output: output.abs() as f32,
                        };
                    }
                }
                rows.push(trace);
                if local + 1 == slot.stop {
                    publish(&state, &mut delta);
                }
            }
            for row in 0..c - 1 + taped {
                for channel in 0..channels {
                    window[slot.following * g.window_bank() + row * channels + channel] = raw(
                        slot.stop as isize + row as isize - (c as isize - 1),
                        channel,
                    );
                }
            }
            first += slot.rows;
        }
        let trace = Trace {
            shape: Shape {
                key_heads: nk,
                value_heads: nv,
                width: w,
                decay_width: dw,
                convolution: c,
                tape: g.tape,
                banks: g.banks,
                grouped: self.grouped,
                activation: if self.bf16 { Float::Bf16 } else { Float::F32 },
                epsilon: self.epsilon as f64,
                rms_epsilon: self.rms_epsilon as f64,
                sigmoid_gate: self.gate_function == 1,
            },
            decay_lower: self.decay_lower.map(f64::from),
            rate: self.rate.iter().map(|r| *r as f64).collect(),
            norm: self.norm.iter().map(|n| *n as f64).collect(),
            slots,
            rows,
            mixed: mixed.clone(),
        };
        let outcome = Outcome {
            gated: self.gate(&mixed),
            window,
            delta,
            tape,
        };
        (outcome, trace)
    }

    /// The contract's gating of raw outputs `mixed` [M, NV, W] (f64 math,
    /// each rounding point of the body rounded to the case's activation).
    fn gate(&self, mixed: &[f32]) -> Vec<f32> {
        let g = self.geometry;
        let (nv, w) = (g.value_heads, g.width);
        let round = |value: f64| {
            if self.bf16 {
                bf16_round(value as f32)
            } else {
                value as f32
            }
        };
        let z = g.channels();
        let mut gated = vec![0.0f32; mixed.len()];
        for row in 0..self.rows {
            for head in 0..nv {
                let raw = &mixed[(row * nv + head) * w..][..w];
                let raw = raw
                    .iter()
                    .map(|value| round(*value as f64) as f64)
                    .collect::<Vec<_>>();
                let squares = raw.iter().map(|value| value * value).sum::<f64>();
                let inverse = 1.0 / (squares / w as f64 + self.rms_epsilon as f64).sqrt();
                for column in 0..w {
                    let gate =
                        self.projection[row * g.projection_width() + z + head * w + column] as f64;
                    let normalized = round(raw[column] * inverse * self.norm[column] as f64) as f64;
                    let numerator = if self.gate_function == 1 { 1.0 } else { gate };
                    let activated = round(numerator / (1.0 + (-gate).exp())) as f64;
                    gated[(row * nv + head) * w + column] = round(normalized * activated);
                }
            }
        }
        gated
    }

    fn activation(&self) -> Element {
        if self.bf16 {
            Element::bf16()
        } else {
            Element::f32()
        }
    }
    fn oracle(&self) -> Outcome {
        use evaluate::{
            activation, f32_arg, floats, portable, ranges, read_floats, u32_arg, unsigned, zeros,
        };
        use seismic_lang::types::DType;
        let g = self.geometry;
        let a = self.activation();
        let (m, b, nk, nv, w) = (
            self.rows,
            self.slots.len(),
            g.key_heads,
            g.value_heads,
            g.width,
        );
        let each = |value: fn(&SlotCase) -> usize| {
            unsigned(
                [b],
                &self
                    .slots
                    .iter()
                    .map(|s| value(s) as i32)
                    .collect::<Vec<_>>(),
            )
        };
        let dims = [
            ("M", m),
            ("B", b),
            ("S", g.banks),
            ("NK", nk),
            ("NV", nv),
            ("W", w),
            ("C", g.convolution),
            ("T", g.tape),
        ];
        let mut args = vec![
            (
                "convolution",
                floats([g.channels(), g.convolution], &self.convolution),
            ),
            ("rate", floats([nv], &self.rate)),
            ("recurrent_norm", floats([w], &self.norm)),
            ("segments", ranges([b], &segments(&self.slots, m))),
            ("stop", each(|s| s.stop)),
            ("previous_bank", each(|s| s.previous)),
            ("previous_tape", each(|s| s.taped)),
            ("following_bank", each(|s| s.following)),
            (
                "window",
                activation(a, [g.banks, g.window_rows(), g.channels()], &self.window),
            ),
            ("delta", floats([g.banks, nv, w, w], &self.delta)),
            ("tape", floats([g.banks, g.tape, g.tape_row()], &self.tape)),
            ("norm_eps", f32_arg(self.epsilon)),
            ("eps", f32_arg(self.rms_epsilon)),
            ("slab_banks", u32_arg(2)),
            (
                "out",
                zeros(if self.bf16 { DType::BF16 } else { DType::F32 }, [m, nv, w]),
            ),
        ];
        let observe = ["out", "window", "delta", "tape"];
        let result = if let Some(lower) = self.decay_lower {
            let [projection, beta, gate, decay] = self.operands();
            args.extend([
                ("projection", activation(a, [m, g.channels()], &projection)),
                ("beta", activation(a, [m, nv], &beta)),
                ("gate", activation(a, [m, nv, w], &gate)),
                ("decay", activation(a, [m, nv, w], &decay)),
                ("decay_lower", f32_arg(lower)),
                ("time_bias", floats([nv, w], &self.time_bias)),
            ]);
            portable::<kimi_delta::Entry>(
                &self.kimi_spec(PrecisionContract::Exact),
                &dims,
                args,
                &observe,
            )
        } else {
            args.extend([
                (
                    "projection",
                    activation(a, [m, g.projection_width()], &self.projection),
                ),
                ("time_bias", floats([nv], &self.time_bias)),
            ]);
            portable::<gated_delta::Entry>(
                &self.gated_spec(PrecisionContract::Exact),
                &dims,
                args,
                &observe,
            )
        };
        Outcome {
            gated: read_floats(&result["out"]),
            window: read_floats(&result["window"]),
            delta: read_floats(&result["delta"]),
            tape: read_floats(&result["tape"]),
        }
    }
    fn gated_spec(&self, precision: PrecisionContract) -> gated_delta::Spec {
        use gated_delta::{GateFunction, Spec};
        Spec {
            a: self.activation(),
            rn: Element::f32(),
            grouped: self.grouped,
            gate_fn: match self.gate_function {
                0 => GateFunction::Silu,
                1 => GateFunction::Sigmoid,
                _ => panic!("unknown gate"),
            },
            precision,
        }
    }
    fn kimi_spec(&self, precision: PrecisionContract) -> kimi_delta::Spec {
        use kimi_delta::{GateFunction, Spec};
        Spec {
            a: self.activation(),
            rn: Element::f32(),
            grouped: self.grouped,
            gate_fn: match self.gate_function {
                0 => GateFunction::Silu,
                1 => GateFunction::Sigmoid,
                _ => panic!("unknown gate"),
            },
            precision,
        }
    }

    fn run(&self, device: &Device, regime: RowRegime) -> Outcome {
        self.run_slots(
            device,
            regime,
            false,
            self.slots.len(),
            PrecisionContract::Exact,
        )
    }
    fn served(&self, device: &Device) -> Outcome {
        self.run(device, row_regime(self.rows))
    }
    /// Compare the admitted schedule with the exact specialization. Assess
    /// only written values so the unchanged banks cannot dilute the error.
    fn check_fidelity(&self, device: &Device, reference: &Outcome) -> Outcome {
        let candidate = self.run_slots(
            device,
            row_regime(self.rows),
            false,
            self.slots.len(),
            PrecisionContract::default_fidelity_margin(),
        );
        let limit =
            seismic_lang::precision::FidelityMargin::CANONICAL.allowance_for_storage_rms(0.0);
        let within = |name, actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len());
            let mut error = 0.0;
            let mut scale = 0.0;
            for (&a, &e) in actual.iter().zip(expected) {
                assert!(a.is_finite() && e.is_finite(), "{name} non-finite value");
                error += (f64::from(a) - f64::from(e)).powi(2);
                scale += f64::from(e).powi(2);
            }
            assert!(
                error <= scale * limit.powi(2),
                "{name} exceeds the fidelity margin"
            );
        };
        within("gated", &candidate.gated, &reference.gated);
        assert!(versions_common::same_bits(
            &candidate.window,
            &reference.window
        ));
        let g = self.geometry;
        for bank in 0..g.banks {
            let slot = self.slots.iter().find(|slot| slot.following == bank);
            let recorded = slot.map_or(0, |s| (s.rows - s.stop).min(g.tape));
            for (name, actual, expected, stride, written) in [
                (
                    "delta",
                    &candidate.delta,
                    &reference.delta,
                    g.delta_bank(),
                    if slot.is_some() { g.delta_bank() } else { 0 },
                ),
                (
                    "tape",
                    &candidate.tape,
                    &reference.tape,
                    g.tape_bank(),
                    recorded * g.tape_row(),
                ),
            ] {
                let data = bank * stride..bank * stride + written;
                let untouched = data.end..(bank + 1) * stride;
                within(name, &actual[data.clone()], &expected[data]);
                assert!(
                    versions_common::same_bits(&actual[untouched.clone()], &expected[untouched]),
                    "{name} bank {bank} changed outside the published range"
                );
            }
        }
        candidate
    }

    fn run_slots(
        &self,
        device: &Device,
        regime: RowRegime,
        reuse: bool,
        slot_count: usize,
        precision: PrecisionContract,
    ) -> Outcome {
        let g = self.geometry;
        let a = self.activation();
        let (m, nv, w, nb, t) = (
            self.rows as u64,
            g.value_heads as u64,
            g.width as u64,
            g.banks as u64,
            g.tape as u64,
        );
        let f = Element::f32();
        let mut arenas = vec![
            Arena {
                element: a,
                bank_shape: vec![g.window_rows() as u64, g.channels() as u64],
                values: &self.window,
            },
            Arena {
                element: f,
                bank_shape: vec![nv, w, w],
                values: &self.delta,
            },
        ];
        if t > 0 {
            arenas.push(Arena {
                element: f,
                bank_shape: vec![t, g.tape_row() as u64],
                values: &self.tape,
            });
        }
        let (_slabs, mut logical) = slab_arenas(device, g.banks, 2, &arenas, reuse);
        let mut tape = if t > 0 {
            logical.pop().unwrap()
        } else {
            tensor(device, f, &[nb, 0, g.tape_row() as u64], &[])
        };
        let mut delta = logical.pop().unwrap();
        let mut window = logical.pop().unwrap();
        let mut out = Tensor::zeros(&seismic::Charges::tally(device), a, &[m, nv, w]).unwrap();
        let slots = SlotTensors::padded(device, &self.slots, self.rows, slot_count);
        let convolution = tensor(
            device,
            f,
            &[g.channels() as u64, g.convolution as u64],
            &self.convolution,
        );
        let rate = tensor(device, f, &[nv], &self.rate);
        let recurrent_norm = tensor(device, f, &[w], &self.norm);
        let dims = [("NK", g.key_heads as u64)];

        if let Some(lower) = self.decay_lower {
            let [projection, beta, gate, decay] = self.operands();
            device
                .prepare_kernel_with_regime::<kimi_delta::Entry>(&self.kimi_spec(precision), regime)
                .unwrap()
                .dispatch_with_dims(
                    &kimi_delta::Args {
                        projection: &tensor(device, a, &[m, g.channels() as u64], &projection),
                        beta: &tensor(device, a, &[m, nv], &beta),
                        gate: &tensor(device, a, &[m, nv, w], &gate),
                        decay: &tensor(device, a, &[m, nv, w], &decay),
                        decay_lower: lower,
                        time_bias: &tensor(device, f, &[nv, w], &self.time_bias),
                        convolution: &convolution,
                        rate: &rate,
                        recurrent_norm: &recurrent_norm,
                        segments: CertifiedTensor::host(&slots.segments),
                        stop: CertifiedTensor::host(&slots.stop),
                        previous_bank: CertifiedTensor::host(&slots.previous),
                        previous_tape: CertifiedTensor::host(&slots.previous_tape),
                        following_bank: CertifiedTensor::host(&slots.following),
                        window: &mut window,
                        delta: &mut delta,
                        tape: &mut tape,
                        norm_eps: self.epsilon,
                        eps: self.rms_epsilon,
                        slab_banks: 2,
                        out: &mut out,
                    },
                    &kimi_delta::OutputArgs::default(),
                    &dims,
                )
                .unwrap();
        } else {
            device
                .prepare_kernel_with_regime::<gated_delta::Entry>(
                    &self.gated_spec(precision),
                    regime,
                )
                .unwrap()
                .dispatch_with_dims(
                    &gated_delta::Args {
                        projection: &tensor(
                            device,
                            a,
                            &[m, g.projection_width() as u64],
                            &self.projection,
                        ),
                        time_bias: &tensor(device, f, &[nv], &self.time_bias),
                        convolution: &convolution,
                        rate: &rate,
                        recurrent_norm: &recurrent_norm,
                        segments: CertifiedTensor::host(&slots.segments),
                        stop: CertifiedTensor::host(&slots.stop),
                        previous_bank: CertifiedTensor::host(&slots.previous),
                        previous_tape: CertifiedTensor::host(&slots.previous_tape),
                        following_bank: CertifiedTensor::host(&slots.following),
                        window: &mut window,
                        delta: &mut delta,
                        tape: &mut tape,
                        norm_eps: self.epsilon,
                        eps: self.rms_epsilon,
                        slab_banks: 2,
                        out: &mut out,
                    },
                    &gated_delta::OutputArgs::default(),
                    &dims,
                )
                .unwrap();
        }
        Outcome {
            gated: read(&out),
            window: read(&window),
            delta: read(&delta),
            tape: read(&tape),
        }
    }
}
#[derive(Clone, Copy)]
struct Pair {
    actual: Option<Native>,
    expected: Option<Native>,
}

/// The output of `actual`, compared with the f64 host model.
fn against_host(actual: Native) -> Pair {
    Pair {
        actual: Some(actual),
        expected: None,
    }
}

/// The outputs of two entries, compared with each other.
fn between(actual: Native, expected: Native) -> Pair {
    Pair {
        actual: Some(actual),
        expected: Some(expected),
    }
}

/// The f64 host model's output, compared with the portable body's.
fn host_against_body() -> Pair {
    Pair {
        actual: None,
        expected: Some(ORACLE),
    }
}

/// `device`'s step entry and its chunk entry.
fn step_of(device: &Device) -> Native {
    Native::Step(device.backend())
}

/// The portable body, executed by the interpreter in F32 on the CPU's
/// library.
const ORACLE: Native = Native::Step(BackendName::Cpu);

/// Compare one outcome with the reference, each element within the sum of
/// the two entries' bounds from the f64 host ([`recurrent_bound`]): the gated
/// outputs, the successor's state and recorded tape rows. Windows are copies
/// and must be bit-exact; every non-successor bank must be untouched.
fn check(label: &str, case: &Case, actual: &Outcome, expected: &Outcome, pair: Pair) {
    let g = case.geometry;
    let bounds = match (
        pair.actual.map(|n| case.bounds(n)),
        pair.expected.map(|n| case.bounds(n)),
    ) {
        (Some(actual), Some(expected)) => std::rc::Rc::new(actual.plus(&expected)),
        (Some(bounds), None) | (None, Some(bounds)) => bounds,
        (None, None) => panic!("two host outputs have no bound to compare"),
    };
    let within = |what: &str, actual: &[f32], expected: &[f32], bounds: &dyn Fn(usize) -> f64| {
        assert_eq!(actual.len(), expected.len());
        let mut used = 0.0f64;
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(a.is_finite(), "{label} {what}[{index}] is not finite");
            let (difference, bound) = ((*a as f64 - *e as f64).abs(), bounds(index));
            used = used.max(difference / bound.max(f64::MIN_POSITIVE));
            assert!(
                difference <= bound,
                "{label} {what}[{index}]: {a} vs {e} differ by {difference:e}, bound {bound:e}"
            );
        }
        println!("{label} {what}: largest difference is {used:.3} of its bound");
    };
    within("gated", &actual.gated, &expected.gated, &|index| {
        bounds.gated[index]
    });
    for bank in 0..g.banks {
        let window = &actual.window[bank * g.window_bank()..][..g.window_bank()];
        let delta = &actual.delta[bank * g.delta_bank()..][..g.delta_bank()];
        let expected_window = &expected.window[bank * g.window_bank()..][..g.window_bank()];
        let expected_delta = &expected.delta[bank * g.delta_bank()..][..g.delta_bank()];
        assert!(
            window
                .iter()
                .zip(expected_window)
                .all(|(a, e)| a.to_bits() == e.to_bits()),
            "{label} window bank {bank} differs"
        );
        let tape = &actual.tape[bank * g.tape_bank()..][..g.tape_bank()];
        let original_tape = &case.tape[bank * g.tape_bank()..][..g.tape_bank()];
        // Tape rows the successor records: after its stop row, at most T.
        let recorded = case
            .slots
            .iter()
            .find(|slot| slot.following == bank)
            .map(|slot| g.tape.min(slot.rows - slot.stop) * g.tape_row());
        if let Some(recorded) = recorded {
            let state = bounds.delta[bank]
                .as_ref()
                .expect("a successor's state bound");
            within(
                &format!("delta bank {bank}"),
                delta,
                expected_delta,
                &|index| state[index / g.width],
            );
            if recorded > 0 {
                let recorded_bounds = bounds.tape[bank]
                    .as_ref()
                    .expect("a successor's tape bound");
                within(
                    &format!("tape bank {bank}"),
                    &tape[..recorded],
                    &expected.tape[bank * g.tape_bank()..][..recorded],
                    &|index| recorded_bounds[index],
                );
            }
            assert!(
                tape[recorded..]
                    .iter()
                    .zip(&original_tape[recorded..])
                    .all(|(a, e)| a.to_bits() == e.to_bits()),
                "{label} wrote tape rows of bank {bank} past its recorded rows"
            );
        } else {
            let original = &case.delta[bank * g.delta_bank()..][..g.delta_bank()];
            assert!(
                delta
                    .iter()
                    .zip(original)
                    .all(|(a, e)| a.to_bits() == e.to_bits())
                    && tape
                        .iter()
                        .zip(original_tape)
                        .all(|(a, e)| a.to_bits() == e.to_bits()),
                "{label} wrote bank {bank}, which is not a successor"
            );
        }
    }
}

/// What a CPU model of one form leaves: the raw outputs [M, NV, W] and each
/// slot's published state.
struct Modelled {
    raw: Vec<f32>,
    published: Vec<Option<Vec<f32>>>,
}

/// A CPU model of `native`'s arithmetic in F32 (the WY form's pieces of
/// `METAL_CHUNK_PIECE` rows for Metal, of `CUDA_CHUNK_PIECE` with f16 operands
/// for CUDA), run on the f64 host's own
/// prepared inputs, rounded to F32: where a form's bound
/// ([`recurrent_bound`]) is most likely to be wrong, in the algebra of its
/// pieces, it is checked on the CPU before any device runs.
fn model(case: &Case, native: Native) -> Modelled {
    use common::bound::Float;
    let g = case.geometry;
    let (nk, nv, w, dw) = (g.key_heads, g.value_heads, g.width, g.decay_width);
    let trace = case.trace();
    let (piece, f16, chunks_after) = match native {
        Native::Chunk(BackendName::Metal) => (METAL_CHUNK_PIECE, true, false),
        Native::Chunk(BackendName::Cuda) => (CUDA_CHUNK_PIECE, true, false),
        Native::ChunkWy(BackendName::Vulkan) => (VULKAN_CHUNK_PIECE, true, false),
        _ => (0, false, false),
    };
    let single = |x: f32| {
        if f16 {
            Float::F16.round(x as f64) as f32
        } else {
            x
        }
    };
    let split = |x: f32| {
        if f16 {
            let high = single(x);
            high + single(x - high)
        } else {
            x
        }
    };
    let mut raw = vec![0.0f32; case.rows * nv * w];
    let mut published = vec![None; g.banks];
    let mut first = 0;
    for (slot, slot_trace) in case.slots.iter().zip(&trace.slots) {
        let mut bank = vec![0.0f32; nv * w * w];
        for head in 0..nv {
            let key_head = if case.grouped {
                head * nk / nv
            } else {
                head % nk
            };
            let prepared = |row: usize| &trace.rows[first + row].prepared;
            let q = |row: usize, c: usize| prepared(row)[key_head * w + c];
            let k = |row: usize, c: usize| prepared(row)[(nk + key_head) * w + c];
            let beta = |row: usize| trace.rows[first + row].beta[head] as f32;
            let log_decay =
                |row: usize, j: usize| trace.rows[first + row].log_decay[head * dw + j] as f32;
            let mut states: Vec<Vec<f32>> = (0..w)
                .map(|i| {
                    case.delta[slot.previous * g.delta_bank() + (head * w + i) * w..][..w].to_vec()
                })
                .collect();
            for entry in 0..slot.taped {
                let row = &case.tape[slot.previous * g.tape_bank() + entry * g.tape_row()..]
                    [..g.tape_row()];
                let decay = &row[(nv + nk) * w + head * dw..][..dw];
                let key = &row[nv * w + key_head * w..][..w];
                for (i, s) in states.iter_mut().enumerate() {
                    for c in 0..w {
                        s[c] = row[head * w + i].mul_add(key[c], s[c] * decay[c % dw]);
                    }
                }
            }
            if slot.stop == 0 {
                for (i, s) in states.iter().enumerate() {
                    bank[(head * w + i) * w..][..w].copy_from_slice(s);
                }
            }
            // The WY pieces of the chunked rows (before `stop`, and on Metal
            // also after `stop`).
            let wy_segments: Vec<(usize, usize)> = if piece > 0 && slot.rows > SEQUENTIAL_ROWS {
                let mut segs = Vec::new();
                if slot.stop > 0 {
                    segs.push((0, slot.stop));
                }
                if chunks_after && slot.stop < slot.rows {
                    segs.push((slot.stop, slot.rows));
                }
                segs
            } else {
                Vec::new()
            };
            let mut chunked_end = 0;
            for (seg_start, seg_end) in wy_segments {
                let mut start = seg_start;
                while start < seg_end {
                    let n = piece.min(seg_end - start);
                    let mut cumulative = vec![vec![0.0f32; dw]; n];
                    for t in 0..n {
                        for j in 0..dw {
                            let before = if t == 0 { 0.0 } else { cumulative[t - 1][j] };
                            cumulative[t][j] = before + log_decay(start + t, j);
                        }
                    }
                    let last = |j: usize| cumulative[n - 1][j];
                    let pair = |t: usize, s: usize, c: usize| {
                        (cumulative[t][c % dw] - cumulative[s][c % dw]).exp()
                    };
                    let mut a = vec![vec![0.0f32; n]; n];
                    let mut d = vec![vec![0.0f32; n]; n];
                    for t in 0..n {
                        for s in 0..=t {
                            let (mut kk, mut qk) = (0.0f32, 0.0f32);
                            for c in 0..w {
                                let factor = pair(t, s, c);
                                kk = (k(start + t, c) * k(start + s, c)).mul_add(factor, kk);
                                qk = (q(start + t, c) * k(start + s, c)).mul_add(factor, qk);
                            }
                            d[t][s] = single(qk);
                            if s < t {
                                a[t][s] = beta(start + t) * kk;
                            }
                        }
                    }
                    // T = (I + A)^-1 by forward substitution, column by column;
                    // Tb = T diag(beta).
                    let mut inverse = vec![vec![0.0f32; n]; n];
                    for column in 0..n {
                        for row in column..n {
                            let mut value = if row == column { 1.0f32 } else { 0.0 };
                            for k_index in column..row {
                                value -= a[row][k_index] * inverse[k_index][column];
                            }
                            inverse[row][column] = value;
                        }
                    }
                    let tb: Vec<Vec<f32>> = (0..n)
                        .map(|row| {
                            (0..n)
                                .map(|column| inverse[row][column] * beta(start + column))
                                .collect()
                        })
                        .collect();
                    let gamma_of = |t: usize, c: usize| cumulative[t][c % dw].exp();
                    let tail_of = |t: usize, c: usize| (last(c % dw) - cumulative[t][c % dw]).exp();
                    for i in 0..w {
                        let s = &mut states[i];
                        let mut z = vec![0.0f32; n];
                        let mut y = vec![0.0f32; n];
                        for t in 0..n {
                            let (mut x, mut yy) = (0.0f32, 0.0f32);
                            for c in 0..w {
                                let scale = if dw == 1 { 1.0 } else { gamma_of(t, c) };
                                x = (split(s[c]) * split(k(start + t, c) * scale)).mul_add(1.0, x);
                                yy = (single(s[c]) * single(q(start + t, c) * scale))
                                    .mul_add(1.0, yy);
                            }
                            let outer = if dw == 1 { gamma_of(t, 0) } else { 1.0 };
                            z[t] =
                                single(prepared(start + t)[2 * nk * w + head * w + i]) - x * outer;
                            y[t] = yy * outer;
                        }
                        let u: Vec<f32> = (0..n)
                            .map(|t| {
                                (0..=t).fold(0.0f32, |sum, r| {
                                    split(z[r]).mul_add(single(tb[t][r]), sum)
                                })
                            })
                            .collect();
                        for t in 0..n {
                            let out = (0..=t)
                                .fold(y[t], |sum, r| single(d[t][r]).mul_add(single(u[r]), sum));
                            raw[((first + start + t) * nv + head) * w + i] = out;
                        }
                        for c in 0..w {
                            let mut next = s[c] * last(c % dw).exp();
                            for r in 0..n {
                                let tail = tail_of(r, c);
                                let (weight, key) = if dw == 1 {
                                    (split(u[r] * tail), split(k(start + r, c)))
                                } else {
                                    (split(u[r]), split(k(start + r, c) * tail))
                                };
                                next = weight.mul_add(key, next);
                            }
                            s[c] = next;
                        }
                    }
                    start += n;
                }
                chunked_end = seg_end;
                if seg_end == slot.stop {
                    for (i, s) in states.iter().enumerate() {
                        bank[(head * w + i) * w..][..w].copy_from_slice(s);
                    }
                }
            }
            // The row-sequential rows.
            for local in chunked_end..slot.rows {
                let factors: Vec<f32> = (0..dw).map(|j| log_decay(local, j).exp()).collect();
                for (i, s) in states.iter_mut().enumerate() {
                    let mut remembered = 0.0f32;
                    for c in 0..w {
                        s[c] *= factors[c % dw];
                        remembered = s[c].mul_add(k(local, c), remembered);
                    }
                    let residual =
                        (prepared(local)[2 * nk * w + head * w + i] - remembered) * beta(local);
                    let mut output = 0.0f32;
                    for c in 0..w {
                        s[c] = residual.mul_add(k(local, c), s[c]);
                        output = q(local, c).mul_add(s[c], output);
                    }
                    raw[((first + local) * nv + head) * w + i] = output;
                }
                if local + 1 == slot.stop {
                    for (i, s) in states.iter().enumerate() {
                        bank[(head * w + i) * w..][..w].copy_from_slice(s);
                    }
                }
            }
        }
        published[slot_trace.following] = Some(bank);
        first += slot.rows;
    }
    Modelled { raw, published }
}

/// Every form's bound holds for a CPU model of its arithmetic on a spread of
/// cases: the step's, Metal's F32 WY form's and CUDA's f16-operand form's,
/// raw outputs and published state, against the f64 host. Prints how much of
/// each bound the model uses.
#[test]
fn bounds_hold_for_a_cpu_model_of_each_form() {
    let kimi = Geometry {
        decay_width: SMALL.width,
        banks: 7,
        tape: 3,
        ..SMALL
    };
    let version = |rows, stop, previous, following, taped| SlotCase {
        rows,
        stop,
        previous,
        following,
        taped,
    };
    let mut cases: Vec<(String, Case)> = small_cases()
        .into_iter()
        .chain(tape_cases())
        .map(|(label, case)| (label.to_string(), case))
        .collect();
    cases.push((
        "per-channel decay, chunked slots from tape versions".to_string(),
        Case::new(
            kimi,
            64,
            vec![
                version(5, 2, 1, 4, 2),
                version(43, 37, 2, 5, 3),
                version(9, 9, 0, 6, 0),
            ],
            false,
            61,
        )
        .with_bounded_decay(),
    ));
    for (label, case) in &cases {
        let host = case.host();
        let g = case.geometry;
        for native in [
            Native::Step(BackendName::Cpu),
            Native::Chunk(BackendName::Metal),
            Native::Chunk(BackendName::Cuda),
            Native::ChunkWy(BackendName::Vulkan),
        ] {
            let modelled = model(case, native);
            let bounds = case.bounds(native);
            let (mut raw_used, mut state_used) = (0.0f64, 0.0f64);
            // The state's worst error against its RMS, the measure the
            // earlier hand bounds were set in, and the bound's worst.
            let (mut worst, mut allowed, mut squares, mut count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for (index, (a, e)) in modelled.raw.iter().zip(&case.trace().mixed).enumerate() {
                let difference = (*a as f64 - *e as f64).abs();
                raw_used = raw_used.max(difference / bounds.raw[index].max(f64::MIN_POSITIVE));
                assert!(
                    difference <= bounds.raw[index],
                    "{label} {native:?}: raw[{index}] {a} vs {e}, bound {:e}",
                    bounds.raw[index]
                );
            }
            for (bank, state) in modelled.published.iter().enumerate() {
                let Some(state) = state else { continue };
                let expected = &host.delta[bank * g.delta_bank()..][..g.delta_bank()];
                let limit = bounds.delta[bank].as_ref().unwrap();
                for (index, (a, e)) in state.iter().zip(expected).enumerate() {
                    let difference = (*a as f64 - *e as f64).abs();
                    state_used =
                        state_used.max(difference / limit[index / g.width].max(f64::MIN_POSITIVE));
                    worst = worst.max(difference);
                    allowed = allowed.max(limit[index / g.width]);
                    squares += (*e as f64).powi(2);
                    count += 1;
                    assert!(
                        difference <= limit[index / g.width],
                        "{label} {native:?}: state[{index}] of bank {bank} {a} vs {e}, bound {:e}",
                        limit[index / g.width]
                    );
                }
            }
            let rms = (squares / count.max(1) as f64).sqrt();
            println!(
                "{label} {native:?}: raw uses {raw_used:.3} of its bound, state {state_used:.3}; \
                 state error / state rms {:.2e}, bound / state rms {:.2e}",
                worst / rms,
                allowed / rms
            );
        }
    }
}

const SMALL: Geometry = Geometry {
    key_heads: 2,
    value_heads: 4,
    width: 32,
    decay_width: 1,
    convolution: 4,
    banks: 6,
    tape: 0,
};

fn small_cases() -> Vec<(&'static str, Case)> {
    vec![
        (
            "one row from the zero seed",
            Case::new(SMALL, 1, vec![slot(1, 1, 0, 3)], false, 1),
        ),
        (
            "short slots shorter than the window, padded rows",
            Case::new(
                SMALL,
                8,
                vec![slot(2, 2, 1, 4), slot(1, 1, 2, 5), slot(3, 3, 0, 3)],
                true,
                2,
            ),
        ),
        (
            "interior stop rows and a zero stop",
            Case::new(
                SMALL,
                16,
                vec![slot(7, 4, 1, 3), slot(5, 0, 2, 4), slot(4, 1, 1, 5)],
                false,
                3,
            ),
        ),
        (
            "pieces across slots with a stop inside a piece and resets",
            Case::new(
                SMALL,
                128,
                vec![slot(70, 33, 1, 4), slot(45, 45, 2, 3)],
                true,
                4,
            )
            .with_resets(&[5, 40, 71, 100]),
        ),
        (
            "sigmoid output gate over short and chunked slots",
            Case::new(
                SMALL,
                64,
                vec![slot(3, 3, 1, 4), slot(40, 33, 2, 5)],
                true,
                5,
            )
            .with_sigmoid_gate(),
        ),
    ]
}

#[test]
fn step_and_chunk_match_the_portable_body() {
    for device in devices() {
        step_and_chunk_match_the_portable_body_on(&device);
    }
}

/// The step gates over W / 8 lanes per row; at W = 96 that is 12, not a
/// power of two, so the butterfly must not fold the group's lanes past 12
/// (which read the first lanes' columns) into the head's square sum.
#[test]
fn step_gates_a_head_of_twelve_lanes() {
    let geometry = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 96,
        decay_width: 1,
        convolution: 4,
        banks: 6,
        tape: 0,
    };
    let case = Case::new(
        geometry,
        8,
        vec![slot(2, 2, 1, 4), slot(1, 1, 2, 5), slot(3, 3, 0, 3)],
        true,
        2,
    );
    let oracle = case.oracle();
    for device in devices() {
        let step = case.run(&device, RowRegime::General);
        check(
            &format!("{} W = 96: step", device.backend().as_str()),
            &case,
            &step,
            &oracle,
            between(step_of(&device), ORACLE),
        );
    }
}

fn step_and_chunk_match_the_portable_body_on(device: &Device) {
    let backend = device.backend().as_str();
    for (label, case) in small_cases() {
        let label = format!("{backend} {label}");
        let oracle = case.oracle();
        let host = case.host();
        // The f64 host model and the interpreted body agree closely; this
        // pins the host model used for the real geometry below.
        check(
            &format!("{label}: host vs body"),
            &case,
            &host,
            &oracle,
            host_against_body(),
        );
        let step = case.run(device, RowRegime::General);
        check(
            &format!("{label}: step"),
            &case,
            &step,
            &oracle,
            between(step_of(device), ORACLE),
        );
        {
            let chunked = case.served(device);
            check(
                &format!("{label}: served"),
                &case,
                &chunked,
                &oracle,
                between(step_of(device), ORACLE),
            );
        }
    }
}

/// Small cases over tape versions (T = 3): slots that start from a version
/// with tape rows, record the rows after their stop row (fewer, exactly, or
/// more than T), in short and chunked slots, grouped or not.
fn tape_cases() -> Vec<(&'static str, Case)> {
    let geometry = Geometry {
        banks: 7,
        tape: 3,
        ..SMALL
    };
    let version = |rows, stop, previous, following, taped| SlotCase {
        rows,
        stop,
        previous,
        following,
        taped,
    };
    vec![
        (
            "verify slots from tape versions",
            Case::new(
                geometry,
                16,
                vec![
                    version(4, 1, 1, 4, 2),
                    version(6, 2, 2, 5, 0),
                    version(3, 3, 3, 6, 3),
                ],
                false,
                51,
            ),
        ),
        (
            "chunked slots with tails, from tape versions",
            Case::new(
                geometry,
                64,
                vec![version(40, 35, 1, 4, 1), version(20, 20, 2, 5, 3)],
                true,
                52,
            )
            .with_resets(&[7, 45]),
        ),
    ]
}

#[test]
fn slab_tape_bank_crossing_matches_host_model() {
    for device in devices() {
        check_slab_tape_bank_crossing(&device);
    }
}

fn check_slab_tape_bank_crossing(device: &Device) {
    let (_, case) = tape_cases().remove(0);
    let host = case.host();
    let backend = device.backend().as_str();
    let step = case.run(device, RowRegime::General);
    check(
        &format!("{backend} slab tape step"),
        &case,
        &step,
        &host,
        against_host(step_of(device)),
    );
    let chunk = case.served(device);
    check(
        &format!("{backend} slab tape chunk"),
        &case,
        &chunk,
        &host,
        against_host(step_of(device)),
    );
}

#[test]
fn reused_interior_bank_slab_matches_host_model() {
    for device in devices() {
        check_reused_interior_bank_slab(&device);
    }
}

fn check_reused_interior_bank_slab(device: &Device) {
    let (_, case) = tape_cases().remove(0);
    let host = case.host();
    let backend = device.backend().as_str();
    let step = case.run_slots(
        device,
        RowRegime::General,
        true,
        case.slots.len(),
        PrecisionContract::Exact,
    );
    check(
        &format!("{backend} reused bank step"),
        &case,
        &step,
        &host,
        against_host(step_of(device)),
    );
    let chunk = case.run_slots(
        device,
        row_regime(case.rows),
        true,
        case.slots.len(),
        PrecisionContract::Exact,
    );
    check(
        &format!("{backend} reused bank chunk"),
        &case,
        &chunk,
        &host,
        against_host(step_of(device)),
    );
}

/// A committed tape version (bank, j) equals a run that published after those
/// rows: the next advance from either has the same bits. `form` shapes each
/// case's inputs (its activations and decay), `run` executes a case on one
/// entry; the tentative advance is a 5-row verify slot (stop 1).
fn tape_versions_equal_stopped_runs(
    label: &str,
    geometry: Geometry,
    form: &dyn Fn(Case) -> Case,
    native: Native,
    run: &dyn Fn(&Case) -> Outcome,
) {
    let verify = 5;
    let g = Geometry {
        banks: 4,
        tape: verify - 1,
        ..geometry
    };
    for accepted in 0..verify {
        let tentative = form(Case::new(g, verify, vec![slot(verify, 1, 1, 2)], true, 41));
        let first = run(&tentative);
        let next = SlotCase {
            rows: 3,
            stop: 3,
            previous: 2,
            following: 3,
            taped: accepted,
        };
        let continued = tentative.continued(&first, 3, vec![next], 42);
        let from_tape = run(&continued);
        let stopped = form(Case::new(
            g,
            verify,
            vec![slot(verify, 1 + accepted, 1, 2)],
            true,
            41,
        ));
        let reference_first = run(&stopped);
        let reference = stopped.continued(&reference_first, 3, vec![slot(3, 3, 2, 3)], 42);
        let expected = run(&reference);
        let bank = |values: &[f32], size: usize| values[3 * size..4 * size].to_vec();
        assert!(
            from_tape
                .gated
                .iter()
                .zip(&expected.gated)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && bank(&from_tape.delta, g.delta_bank()) == bank(&expected.delta, g.delta_bank())
                && bank(&from_tape.window, g.window_bank())
                    == bank(&expected.window, g.window_bank()),
            "{label}: version (bank, {accepted}) differs from a run that stopped after {} rows",
            1 + accepted
        );
        check(
            &format!("{label}: from version (bank, {accepted})"),
            &continued,
            &from_tape,
            &continued.host(),
            against_host(native),
        );
    }
}

#[test]
fn tape_cases_match_the_portable_body() {
    for device in devices() {
        tape_cases_match_the_portable_body_on(&device);
    }
}

fn tape_cases_match_the_portable_body_on(device: &Device) {
    let backend = device.backend().as_str();
    for (label, case) in tape_cases() {
        let label = format!("{backend} {label}");
        let oracle = case.oracle();
        check(
            &format!("{label}: host vs body"),
            &case,
            &case.host(),
            &oracle,
            host_against_body(),
        );
        check(
            &format!("{label}: step"),
            &case,
            &case.run(device, RowRegime::General),
            &oracle,
            between(step_of(device), ORACLE),
        );
        {
            let chunked = case.served(device);
            check(
                &format!("{label}: served"),
                &case,
                &chunked,
                &oracle,
                between(step_of(device), ORACLE),
            );
        }
    }
}

#[test]
fn tape_versions_equal_runs_that_stopped_there() {
    for device in devices() {
        tape_versions_equal_runs_that_stopped_there_on(&device);
    }
}

fn tape_versions_equal_runs_that_stopped_there_on(device: &Device) {
    let qwen = Geometry {
        key_heads: 16,
        value_heads: 32,
        width: 128,
        decay_width: 1,
        convolution: 4,
        banks: 4,
        tape: 0,
    };
    let backend = device.backend().as_str();
    let per_head = |case: Case| case.with_bf16_activations();
    // Kimi Delta Attention: a decay per key channel, replayed from the tape.
    let per_channel = |case: Case| case.with_bf16_activations().with_bounded_decay();
    let forms: [(&str, Geometry, &dyn Fn(Case) -> Case); 3] = [
        ("", SMALL, &per_head),
        ("", qwen, &per_head),
        (" KDA", kda(4, 0), &per_channel),
    ];
    for (name, geometry, form) in forms {
        tape_versions_equal_stopped_runs(
            &format!("{backend}{name} step"),
            geometry,
            form,
            step_of(device),
            &|case| case.run(device, RowRegime::General),
        );
        tape_versions_equal_stopped_runs(
            &format!("{backend}{name} chunk"),
            geometry,
            form,
            step_of(device),
            &|case| case.served(device),
        );
    }
}

#[test]
fn verify_preserves_bits_and_stop_equals_a_shorter_run() {
    for device in devices() {
        verify_preserves_bits_and_stop_equals_a_shorter_run_on(&device);
    }
}

fn verify_preserves_bits_and_stop_equals_a_shorter_run_on(device: &Device) {
    let slot = |rows, stop| slot(rows, stop, 1, 2);
    let verify = |geometry: Geometry| {
        let full = Case::new(geometry, 6, vec![slot(6, 3)], false, 11);
        let reference = full.run(device, RowRegime::General);
        exact_outcome("verify vs general", &reference, &full.served(device));
        let prefix = full.part(0, 3, slot(3, 3), None);
        let short = prefix.run(device, RowRegime::General);
        assert!(
            versions_common::same_bits(&short.delta, &reference.delta),
            "stop-row state differs from the state of a shorter run"
        );
        assert!(
            versions_common::same_bits(&short.window, &reference.window),
            "stop-row window differs from the window of a shorter run"
        );
    };
    verify(SMALL);
    if device.backend() == BackendName::Vulkan {
        verify(Geometry {
            width: 128,
            banks: 3,
            ..SMALL
        });
    }
}

#[test]
fn real_4b_geometry_step_and_chunk_agree_with_the_host_model() {
    for device in devices() {
        real_4b_geometry_step_and_chunk_agree_with_the_host_model_on(&device);
    }
}

fn real_4b_geometry_step_and_chunk_agree_with_the_host_model_on(device: &Device) {
    let backend = device.backend().as_str();
    let geometry = Geometry {
        key_heads: 16,
        value_heads: 32,
        width: 128,
        decay_width: 1,
        convolution: 4,
        banks: 9,
        tape: 0,
    };
    for (label, rows, slots) in [
        ("decode, one slot", 1, vec![slot(1, 1, 1, 3)]),
        (
            "decode, four one-row slots",
            4,
            vec![
                slot(1, 1, 1, 5),
                slot(1, 1, 2, 6),
                slot(1, 1, 3, 7),
                slot(1, 1, 4, 8),
            ],
        ),
        (
            "verify, two slots",
            8,
            vec![slot(4, 2, 1, 3), slot(3, 3, 0, 4)],
        ),
        (
            "eight rows, three slots and a padded row",
            8,
            vec![slot(3, 1, 1, 5), slot(2, 2, 2, 6), slot(2, 0, 0, 7)],
        ),
        ("prefill 128", 128, vec![slot(128, 128, 1, 3)]),
        (
            "prefill 512, two slots",
            512,
            vec![slot(300, 211, 1, 3), slot(212, 212, 2, 4)],
        ),
    ] {
        let label = format!("{backend} {label}");
        let case = Case::new(geometry, rows, slots, false, 21).with_bf16_activations();
        let host = case.host();
        let step = case.run(device, RowRegime::General);
        check(
            &format!("4B {label}: step"),
            &case,
            &step,
            &host,
            against_host(step_of(device)),
        );

        let served = case.served(device);
        check(
            &format!("4B {label}: served"),
            &case,
            &served,
            &host,
            against_host(step_of(device)),
        );
        exact_outcome(&label, &step, &served);
    }
}
#[test]
fn chunk_short_slots_get_the_step_bits() {
    for device in devices() {
        chunk_short_slots_get_the_step_bits_on(&device);
    }
}

fn chunk_short_slots_get_the_step_bits_on(device: &Device) {
    let backend = device.backend().as_str();
    let geometry = Geometry {
        key_heads: 16,
        value_heads: 32,
        width: 128,
        decay_width: 1,
        convolution: 4,
        banks: 13,
        tape: 0,
    };
    let slots = vec![
        slot(4, 1, 1, 6),
        slot(SEQUENTIAL_ROWS, SEQUENTIAL_ROWS / 2, 2, 7),
        slot(SEQUENTIAL_ROWS, SEQUENTIAL_ROWS, 3, 8),
        slot(40, 40, 4, 9),
        slot(1, 1, 5, 10),
        slot(SEQUENTIAL_ROWS, 0, 11, 12),
    ];
    let case = Case::new(geometry, 86, slots, false, 31).with_bf16_activations();
    let step = case.run(device, RowRegime::General);
    let host = case.host();
    let served = case.served(device);
    let label = format!("{backend} 4B verify mix");
    exact_outcome(&label, &step, &served);
    check(&label, &case, &served, &host, against_host(step_of(device)));
}

fn kda(banks: usize, tape: usize) -> Geometry {
    Geometry {
        key_heads: 64,
        value_heads: 64,
        width: 128,
        decay_width: 128,
        convolution: 4,
        banks,
        tape,
    }
}

fn exact_outcome(label: &str, a: &Outcome, b: &Outcome) {
    for (name, l, r) in [
        ("gated", &a.gated, &b.gated),
        ("window", &a.window, &b.window),
        ("delta", &a.delta, &b.delta),
        ("tape", &a.tape, &b.tape),
    ] {
        assert!(
            versions_common::same_bits(l, r),
            "{label}: {name} differs at {:?}",
            versions_common::first_difference(l, r)
        );
    }
}
#[test]
fn per_channel_decay_matches_the_portable_body() {
    let geometry = Geometry {
        decay_width: SMALL.width,
        banks: 7,
        tape: 3,
        ..SMALL
    };
    let version = |rows, stop, previous, following, taped| SlotCase {
        rows,
        stop,
        previous,
        following,
        taped,
    };
    let cases = [
        (
            "short and chunked slots from tape versions",
            Case::new(
                geometry,
                64,
                vec![
                    version(5, 2, 1, 4, 2),
                    version(43, 37, 2, 5, 3),
                    version(9, 9, 0, 6, 0),
                ],
                false,
                61,
            )
            .with_bounded_decay(),
        ),
        (
            "grouped heads, sigmoid gate, a zero stop",
            Case::new(
                geometry,
                40,
                vec![version(21, 0, 1, 4, 1), version(19, 19, 3, 5, 0)],
                true,
                62,
            )
            .with_bounded_decay()
            .with_sigmoid_gate(),
        ),
    ];

    for (label, case) in &cases {
        let reference = case.oracle();
        check(
            &format!("{label}: host vs body"),
            case,
            &case.host(),
            &reference,
            host_against_body(),
        );
        for device in devices() {
            for regime in [RowRegime::General, row_regime(case.rows)] {
                check(
                    label,
                    case,
                    &case.run(&device, regime),
                    &reference,
                    between(step_of(&device), ORACLE),
                );
            }
        }
    }
}
#[test]
fn kda_geometry_matches_host() {
    let geometry = kda(9, 0);
    let cases = [
        ("decode, one slot", 1, vec![slot(1, 1, 1, 3)]),
        (
            "verify, two slots",
            8,
            vec![slot(4, 2, 1, 3), slot(4, 4, 2, 4)],
        ),
        (
            "prefill 21, stop inside the second piece",
            21,
            vec![slot(21, 18, 1, 3)],
        ),
        (
            "prefill 24, a chunked and a short slot",
            24,
            vec![slot(19, 19, 1, 3), slot(5, 2, 0, 4)],
        ),
    ];
    for (label, rows, slots) in cases {
        let case = Case::new(geometry, rows, slots, false, 63)
            .with_bf16_activations()
            .with_bounded_decay();
        let host = case.host();
        for device in devices() {
            for regime in [RowRegime::General, row_regime(case.rows)] {
                check(
                    label,
                    &case,
                    &case.run(&device, regime),
                    &host,
                    against_host(step_of(&device)),
                );
            }
        }
    }
}
#[test]
fn kda_prefill_then_decode_equals_decode_alone() {
    for device in devices() {
        let (n, m) = (20, 3);
        let geometry = kda(5, 0);
        let whole = Case::new(geometry, n + m, vec![slot(n + m, n + m, 1, 2)], false, 64)
            .with_bf16_activations()
            .with_bounded_decay();
        let row = geometry.value_heads * geometry.width;
        let bank = geometry.delta_bank();

        let backend = device.backend().as_str();
        let alone = whole.run(&device, RowRegime::General);
        let decode = whole.bounds(step_of(&device));
        let prefill = whole.bounds(Native::Prefill(device.backend(), n));
        let mut outcome = whole.part(0, n, slot(n, n, 1, 2), None).served(&device);
        let mut decoded = Vec::new();
        let mut source = 2;
        for step in 0..m {
            let following = [3, 4, 1][step];
            outcome = whole
                .part(n + step, 1, slot(1, 1, source, following), Some(&outcome))
                .served(&device);
            decoded.extend_from_slice(&outcome.gated[..row]);
            source = following;
        }
        for (index, (a, b)) in decoded.iter().zip(&alone.gated[n * row..]).enumerate() {
            let allowed = decode.gated[n * row + index] + prefill.gated[n * row + index];
            assert!(
                (*a as f64 - *b as f64).abs() <= allowed,
                "{backend} prefill: decode output [{index}] after a prefill {a} vs decode alone {b}, bound {allowed:e}"
            );
        }
        let after = outcome.delta[source * bank..][..bank].iter();
        let alone_state = alone.delta[2 * bank..][..bank].iter();
        let (decode_state, prefill_state) = (
            decode.delta[2].as_ref().unwrap(),
            prefill.delta[2].as_ref().unwrap(),
        );
        for (index, (a, b)) in after.zip(alone_state).enumerate() {
            let allowed =
                decode_state[index / geometry.width] + prefill_state[index / geometry.width];
            assert!(
                (*a as f64 - *b as f64).abs() <= allowed,
                "{backend} prefill: state[{index}] after a prefill and decode {a} vs decode alone {b}, bound {allowed:e}"
            );
        }
    }
}

#[test]
fn padded_slots_preserve_all_outputs() {
    for per_channel in [false, true] {
        let geometry = Geometry {
            banks: 8,
            tape: 4,
            decay_width: if per_channel { SMALL.width } else { 1 },
            ..SMALL
        };
        let mut case = Case::new(
            geometry,
            8,
            vec![slot(3, 3, 0, 1), slot(2, 1, 2, 3), slot(1, 1, 4, 5)],
            false,
            88,
        );
        if per_channel {
            case = case.with_bounded_decay();
        }
        for device in devices() {
            for regime in [RowRegime::General, RowRegime::Verify] {
                exact_outcome(
                    "padded controls",
                    &case.run(&device, regime),
                    &case.run_slots(&device, regime, false, 4, PrecisionContract::Exact),
                );
            }
        }
    }
}

#[test]
fn checked_recurrent_domain_excludes_unaligned_heads() {
    use seismic::kernel::KernelEntry;
    use seismic_lang::{
        expr::{Assignment, SymbolValue},
        program::{check_module, monomorphize_entry, parse_module},
    };
    fn check<E: KernelEntry>(spec: &E::Spec) {
        let program =
            check_module(E::SOURCE_MODULE, &parse_module(E::SOURCE_MODULE).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &program,
            E::ENTRY_NAME,
            E::encode_spec(spec),
            PrecisionContract::Exact,
        )
        .unwrap();
        for width in [1u64, 40, 96] {
            let mut values = Assignment::new();
            for dim in &mono.entry.schema.dimensions {
                let n = match dim.name.as_str() {
                    "W" => width,
                    "NK" => 2,
                    "NV" => 4,
                    _ => 1,
                };
                values.bind(dim.symbol, SymbolValue::Nat(n.into()));
            }
            assert_eq!(
                mono.entry
                    .domain
                    .evaluate(&mono.entry.arena, &values)
                    .unwrap(),
                width == 96,
                "{} {width}",
                E::ENTRY_NAME
            );
        }
    }
    let case = Case::new(SMALL, 1, vec![slot(1, 1, 0, 1)], false, 107);
    check::<gated_delta::Entry>(&case.gated_spec(PrecisionContract::Exact));
    check::<kimi_delta::Entry>(&case.kimi_spec(PrecisionContract::Exact));
}
#[test]
fn chunk_taped_verify_m10_parity() {
    for device in devices() {
        let backend = device.backend().as_str();
        let geometry = Geometry {
            key_heads: 16,
            value_heads: 48,
            width: 128,
            decay_width: 1,
            convolution: 4,
            banks: 4,
            tape: 9,
        };
        for (label, rows, slots) in [
            ("verify m10 stop1", 10, vec![slot(10, 1, 1, 2)]),
            ("verify m10 stop0", 10, vec![slot(10, 0, 1, 2)]),
            ("verify m16 stop1", 16, vec![slot(16, 1, 1, 2)]),
        ] {
            let case = Case::new(geometry, rows, slots, false, 77).with_bf16_activations();
            let host = case.host();
            let step = case.run(&device, RowRegime::General);
            check(
                &format!("{backend} {label}: step"),
                &case,
                &step,
                &host,
                against_host(step_of(&device)),
            );

            let actual = case.served(&device);
            check(label, &case, &actual, &host, against_host(step_of(&device)));
            exact_outcome(label, &step, &actual);
        }
    }
}
#[test]
fn chunk_wy_boundary_parity_around_16_and_32_rows() {
    let geometry = Geometry {
        key_heads: 4,
        value_heads: 8,
        width: 64,
        decay_width: 1,
        convolution: 4,
        banks: 12,
        tape: 4,
    };
    let slots = vec![
        slot(16, 16, 1, 7),
        slot(17, 17, 2, 8),
        slot(32, 32, 3, 9),
        slot(35, 33, 4, 10),
        slot(66, 64, 5, 11),
    ];
    let total_rows: usize = slots.iter().map(|s| s.rows).sum();
    let case = Case::new(geometry, total_rows, slots, false, 97).with_bf16_activations();
    let host = case.host();
    for device in devices() {
        let label = format!("{} recurrence boundaries", device.backend().as_str());
        let served = case.served(&device);
        check(
            &label,
            &case,
            &served,
            &host,
            against_host(step_of(&device)),
        );
        exact_outcome(&label, &case.run(&device, RowRegime::General), &served);
        case.check_fidelity(&device, &served);
    }
}

#[test]
fn cpu_ragged_continuation_and_extreme_decay() {
    let Some(device) = seismic_native_tests::devices(&[BackendName::Cpu])
        .into_iter()
        .next()
    else {
        return;
    };
    let ragged_geo = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 96,
        decay_width: 1,
        convolution: 4,
        banks: 8,
        tape: 4,
    };
    let seed_case = Case::new(ragged_geo, 20, vec![slot(20, 17, 1, 2)], false, 131);
    let seed_host = seed_case.host();
    let cont_slots = vec![SlotCase {
        rows: 35,
        stop: 33,
        previous: 2,
        taped: 3,
        following: 3,
    }];
    let cont_case = seed_case.continued(&seed_host, 35, cont_slots, 137);
    let cont_host = cont_case.host();
    {
        let step = cont_case.run(&device, RowRegime::General);
        let chunked = cont_case.served(&device);
        check(
            "cpu taped+ragged W=24 WY continuation vs host",
            &cont_case,
            &chunked,
            &cont_host,
            against_host(step_of(&device)),
        );
        check(
            "cpu taped+ragged W=24 WY continuation vs step",
            &cont_case,
            &chunked,
            &step,
            between(step_of(&device), step_of(&device)),
        );
    }

    let kimi_ragged = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 96,
        decay_width: 96,
        convolution: 4,
        banks: 8,
        tape: 4,
    };
    let kimi_seed =
        Case::new(kimi_ragged, 20, vec![slot(20, 17, 1, 2)], false, 149).with_bounded_decay();
    let kimi_seed_host = kimi_seed.host();
    let kimi_cont_slots = vec![SlotCase {
        rows: 22,
        stop: 20,
        previous: 2,
        taped: 3,
        following: 3,
    }];
    let kimi_cont = kimi_seed
        .continued(&kimi_seed_host, 22, kimi_cont_slots, 151)
        .with_bounded_decay();
    let kimi_cont_host = kimi_cont.host();
    {
        let chunked = kimi_cont.served(&device);
        check(
            "cpu kimi ragged W=96 ROWS=64 continuation vs host",
            &kimi_cont,
            &chunked,
            &kimi_cont_host,
            against_host(step_of(&device)),
        );
    }

    // Witness causal NaN/Inf isolation in WY Steps 5 & 7: poisoning future rows
    // (rows 20 and 21 of a 24-row chunk) with NaN / +Inf must leave prefix rows
    // 0..20 bit-for-bit identical to the clean run.
    let clean_case = Case::new(SMALL, 24, vec![slot(24, 24, 1, 2)], false, 163);
    let mut poisoned_case = Case::new(SMALL, 24, vec![slot(24, 24, 1, 2)], false, 163);
    let pw = SMALL.projection_width();
    poisoned_case.projection[20 * pw..21 * pw].fill(f32::NAN);
    poisoned_case.projection[21 * pw..22 * pw].fill(f32::INFINITY);
    let prefix_elems = 20 * SMALL.value_heads * SMALL.width;
    {
        let clean = clean_case.served(&device);
        let poisoned = poisoned_case.served(&device);
        assert!(
            clean.gated[..prefix_elems]
                .iter()
                .zip(&poisoned.gated[..prefix_elems])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "causal WY violation: future NaN/Inf row contaminated prefix rows 0..20"
        );
    }

    // Witness exact gradual underflow & F32-narrowing preservation via the
    // canonical sequential chunk fallback:
    //  1) prior state 2^80, single decay 2^-72 -> 256.0
    //  2) prior state 2^126, two consecutive 2^-64 decays (2^-128 subnormal) -> 0.25
    //  3) prior state 2^16, two consecutive 2^-64 decays (2^-128 subnormal) -> 2^-112
    //  4) prior state 2^126, two consecutive 2^-80 decays (2^-160 -> 0 in f32!) -> 2^-34
    let alpha_col = SMALL.channels() + SMALL.value_heads * SMALL.width;
    let pw = SMALL.projection_width();
    let bank = SMALL.delta_bank();
    for &(init_exp, decay_exps, expected_val) in &[
        (80i32, &[72.0f32][..], 256.0f32),
        (126, &[64.0, 64.0][..], 0.25),
        (16, &[64.0, 64.0][..], 2.0f32.powi(-112)),
        (126, &[80.0, 80.0][..], 2.0f32.powi(-34)),
    ] {
        let mut case = Case::new(SMALL, 18, vec![slot(18, 18, 1, 2)], false, 173);
        case.projection.fill(0.0);
        case.window.fill(0.0);
        case.rate.fill(-1.0);
        case.time_bias.fill(0.0);
        for head in 0..SMALL.value_heads {
            for (row, &exp_neg) in decay_exps.iter().enumerate() {
                case.projection[row * pw + alpha_col + head] = exp_neg * std::f32::consts::LN_2;
            }
            for row in decay_exps.len()..18 {
                case.projection[row * pw + alpha_col + head] = -100.0;
            }
        }
        case.delta[bank..2 * bank].fill(2.0f32.powi(init_exp));
        {
            let out = case.served(&device);
            let final_state = &out.delta[2 * bank..3 * bank];
            for (idx, &val) in final_state.iter().enumerate() {
                let rel = ((val - expected_val) / expected_val).abs();
                assert!(
                    val > 0.0 && rel <= 1e-3,
                    "WY sequential fallback 2^{init_exp} * 2^-{decay_exps:?} lost at {idx}: got={val:e} expected={expected_val:e} (rel={rel:e})"
                );
            }
        }
    }

    // Witness `beta * decay` F32-narrowing underflow (`2^-80 * 2^-80 = 2^-160 -> 0`
    // in F32) checked in `f64` before narrowing: 18 rows (entering CPU WY) with
    // row 0 having `beta = decay = 2^-80`, `v = 0`, `k = (0.5, 0.5, 0.5, 0.5, 0...)`,
    // prior state row 0 = `(2^126, 0, ...)` must update state row 0 component 1
    // to `-2^-36` (never `0.0`).
    let mut bd_case = Case::new(SMALL, 18, vec![slot(18, 18, 1, 2)], false, 179);
    bd_case.projection.fill(0.0);
    bd_case.window.fill(0.0);
    bd_case.convolution.fill(0.0);
    for ch in 0..SMALL.channels() {
        bd_case.convolution[ch * SMALL.convolution + (SMALL.convolution - 1)] = 1.0;
    }
    bd_case.rate.fill(-1.0);
    bd_case.time_bias.fill(0.0);
    let ln_2_80 = 80.0f32 * std::f32::consts::LN_2;
    let beta_col = alpha_col + SMALL.decays();
    // Row 0: 4 equal positive k channels -> L2-normalized k = (0.5, 0.5, 0.5, 0.5, 0...);
    // alpha = +80*ln(2) -> decay = 2^-80; beta_input = -80*ln(2) -> beta = 2^-80.
    for kh in 0..SMALL.key_heads {
        let k_start = (SMALL.key_heads + kh) * SMALL.width;
        bd_case.projection[k_start..k_start + 4].fill(1.0);
    }
    for head in 0..SMALL.value_heads {
        bd_case.projection[alpha_col + head] = ln_2_80;
        bd_case.projection[beta_col + head] = -ln_2_80;
        // Rows 1..18: decay = 1.0, k = v = 0 -> state preserved unchanged.
        for row in 1..18 {
            bd_case.projection[row * pw + alpha_col + head] = -100.0;
        }
    }
    bd_case.delta[bank..2 * bank].fill(0.0);
    for head in 0..SMALL.value_heads {
        bd_case.delta[bank + head * SMALL.width * SMALL.width] = 2.0f32.powi(126);
    }
    let expected_comp1 = -2.0f32.powi(-36);
    {
        let out = bd_case.served(&device);
        let final_state = &out.delta[2 * bank..3 * bank];
        for head in 0..SMALL.value_heads {
            let got = final_state[head * SMALL.width * SMALL.width + 1];
            let rel = ((got - expected_comp1) / expected_comp1).abs();
            assert!(
                got < 0.0 && rel <= 1e-3,
                "WY f64 beta*decay underflow guard failed for head {head}: got={got:e} expected={expected_comp1:e} (rel={rel:e})"
            );
        }
    }

    // Witness Step 8 `k[i, d] * decay_mat[last][i]` F32-narrowing underflow
    // (`2^-80 * 2^-80 = 2^-160 -> 0` before contracting with `v = 2^126`):
    // 18 rows (entering CPU WY), zero initial state and queries, row 0 with
    // `beta = 1, v = 2^126, k ≈ (1, 2^-80, 0...), decay = 1`, row 1 with
    // `decay = 2^-80`, later decays `1` -> state row 0 component 1 must be `2^-34`.
    let mut k_decay_case = Case::new(SMALL, 18, vec![slot(18, 18, 1, 2)], false, 181);
    k_decay_case.projection.fill(0.0);
    k_decay_case.window.fill(0.0);
    k_decay_case.convolution.fill(0.0);
    for ch in 0..SMALL.channels() {
        k_decay_case.convolution[ch * SMALL.convolution + (SMALL.convolution - 1)] = 1.0;
    }
    k_decay_case.rate.fill(-1.0);
    k_decay_case.time_bias.fill(0.0);
    for kh in 0..SMALL.key_heads {
        let k_start = (SMALL.key_heads + kh) * SMALL.width;
        // `silu(10.0) ≈ 10.0`, `silu(20.0 * 2^-80) ≈ 10.0 * 2^-80` -> L2-normalized `(1, 2^-80, 0...)`.
        k_decay_case.projection[k_start] = 10.0;
        k_decay_case.projection[k_start + 1] = 20.0 * 2.0f32.powi(-80);
    }
    for vh in 0..SMALL.value_heads {
        let v_start = (2 * SMALL.key_heads + vh) * SMALL.width;
        k_decay_case.projection[v_start] = 2.0f32.powi(126);
        k_decay_case.projection[alpha_col + vh] = -100.0; // row 0: decay = 1.0
        k_decay_case.projection[beta_col + vh] = 100.0; // row 0: beta = 1.0
        k_decay_case.projection[pw + alpha_col + vh] = ln_2_80; // row 1: decay = 2^-80
        for row in 2..18 {
            k_decay_case.projection[row * pw + alpha_col + vh] = -100.0;
        }
    }
    k_decay_case.delta[bank..2 * bank].fill(0.0);
    let expected_kd = 2.0f32.powi(-34);
    {
        let out = k_decay_case.served(&device);
        let final_state = &out.delta[2 * bank..3 * bank];
        for head in 0..SMALL.value_heads {
            let got = final_state[head * SMALL.width * SMALL.width + 1];
            let rel = ((got - expected_kd) / expected_kd).abs();
            assert!(
                got > 0.0 && rel <= 1e-3,
                "WY Step 8 k*decay underflow guard failed for head {head}: got={got:e} expected={expected_kd:e} (rel={rel:e})"
            );
        }
    }
}
#[test]
fn cpu_wy_shared_workspace_reuse_max_width_and_step_rows_invariance() {
    let Some(cpu) = seismic_native_tests::devices(&[BackendName::Cpu])
        .into_iter()
        .next()
    else {
        return;
    };

    // 1. Stale/NaN worker scratch reuse across ragged multi-chunk WY prefill.
    let ragged = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 96,
        decay_width: 1,
        convolution: 4,
        banks: 8,
        tape: 4,
    };
    let clean_case = Case::new(ragged, 67, vec![slot(67, 65, 1, 2)], false, 191);
    let mut poison_case = Case::new(ragged, 67, vec![slot(67, 65, 1, 2)], false, 191);
    poison_case.projection.fill(f32::NAN);
    poison_case.delta.fill(f32::INFINITY);

    let baseline = clean_case.served(&cpu);
    // Run poisoned call to dirty persistent worker `shared` scratch buffers.
    let _ = poison_case.served(&cpu);
    let after_poison = clean_case.served(&cpu);
    assert!(
        baseline
            .gated
            .iter()
            .zip(&after_poison.gated)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && baseline
                .delta
                .iter()
                .zip(&after_poison.delta)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && baseline
                .tape
                .iter()
                .zip(&after_poison.tape)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "stale NaN/Inf in worker WY shared scratch contaminated subsequent clean call"
    );

    // 2. Max WY geometry (`W = 256, ROWS = 128`) fits worker stack & matches host/step.
    let max_wy = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 256,
        decay_width: 1,
        convolution: 4,
        banks: 4,
        tape: 2,
    };
    let max_case = Case::new(max_wy, 37, vec![slot(37, 35, 1, 2)], false, 193);
    let max_host = max_case.host();
    let max_step = max_case.run(&cpu, RowRegime::General);
    let max_chunk = max_case.served(&cpu);
    check(
        "cpu max WY W=256 ROWS=128 vs host",
        &max_case,
        &max_chunk,
        &max_host,
        against_host(step_of(&cpu)),
    );
    check(
        "cpu max WY W=256 ROWS=128 vs step",
        &max_case,
        &max_chunk,
        &max_step,
        between(step_of(&cpu), step_of(&cpu)),
    );

    exact_outcome(
        "workspace reuse after poison",
        &clean_case.run(&cpu, RowRegime::General),
        &after_poison,
    );
}

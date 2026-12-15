// Conformance of the `attention_*` family's natives with its portable body
// over every axis of the family (attention.seismic): interleaved, separate
// per-head and per-column gates (sigmoid and softplus) and ungated heads;
// q/k norms and none; value norms; rotary tables with amplitudes, partial
// rotation and none (P = 0); layers without fresh rows; non-causal fresh
// blocks without appends; sliding windows smaller than a batch; visible spans
// split at slab edges; head widths to 512 with groups to 16; decode and
// prefill row classes.
//
// A host model of the portable body is checked against the reference
// interpreter at small shapes and stands for it at the others. Natives run on
// every backend the host has, or the one SEISMIC_TEST_BACKEND requests.
#![allow(dead_code)]

mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "attention_common/run.rs"]
mod run;
use seismic::{BackendName, Device};
mod rounding_model;

use common::bound::{self, Float, Products, assert_within, gamma};
use rounding_model::Rounding;

use seismic::{Element, PrecisionContract, Tensor};
fn devices() -> Vec<Device> {
    seismic_native_tests::devices(&[
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
    ])
}
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
}

/// Deterministic values in [-1, 1).
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// The structural axes of one attention layer.
#[derive(Clone, Copy, Debug)]
struct Form {
    kv: usize,
    g: usize,
    p: usize,
    s: usize,
    /// Gates interleaved after each query head's W columns.
    interleaved: bool,
    /// Separate gates per query head (0, 1 or W).
    separate: usize,
    softplus: bool,
    fresh: bool,
    /// A query norm (`NQ = 1`).
    query_norm: bool,
    /// A key norm (`N = 1`; a layer without fresh rows takes the query's).
    norm: bool,
    value_norm: bool,
    rotary: Rotary,
    /// Values are the stored key row (`VK = 1`): no value input, value norm
    /// or value plane.
    stored_key: bool,
}

/// The rotary layout and output rotary (`RA`, `RT`, `RO`).
#[derive(Clone, Copy, Debug)]
struct Rotary {
    adjacent: bool,
    trailing: bool,
    inverse_output: bool,
}

impl Rotary {
    const HALF_SPLIT_LEADING: Self = Self {
        adjacent: false,
        trailing: false,
        inverse_output: false,
    };
    /// DeepSeek V4.1's: adjacent pairs over the trailing columns, the
    /// attended row turned back.
    const ADJACENT_TRAILING_INVERSE: Self = Self {
        adjacent: true,
        trailing: true,
        inverse_output: true,
    };

    /// The (lo, hi) columns of pair `pair` of `p` in a `w`-column row.
    fn columns(self, pair: usize, p: usize, w: usize) -> (usize, usize) {
        let first = if self.trailing { w - 2 * p } else { 0 };
        if self.adjacent {
            (first + 2 * pair, first + 2 * pair + 1)
        } else {
            (first + pair, first + pair + p)
        }
    }
}

impl Form {
    fn w(&self) -> usize {
        2 * self.p + self.s
    }
    fn heads(&self) -> usize {
        self.kv * self.g
    }
    fn i(&self) -> usize {
        if self.interleaved { self.w() } else { 0 }
    }
    /// The layers of the entries' value input: none for stored-key values.
    fn value_layers(&self) -> usize {
        usize::from(self.fresh && !self.stored_key)
    }
    /// The value plane's rows of a `rows`-row history: none for stored-key
    /// values.
    fn value_rows(&self, rows: usize) -> usize {
        if self.stored_key { 0 } else { rows }
    }
}

/// A row's controls: visible history spans, its fresh span over the batch
/// rows, its destination and position.
#[derive(Clone)]
struct Row {
    spans: Vec<(i32, i32)>,
    fresh: (i32, i32),
    destination: i32,
    position: i32,
}

/// One invocation: rows, their controls, projections, weights and history.
#[derive(Clone)]
struct Case {
    form: Form,
    rows: usize,
    history_rows: usize,
    spans: usize,
    slab_rows: usize,
    query: Vec<f32>,
    gate: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    value_norm: Vec<f32>,
    /// One sink logit per query head (`SK = 1`), or none (`SK = 0`).
    sinks: Vec<f32>,
    components: Vec<i32>,
    frequencies: Vec<f32>,
    amplitudes: Vec<f32>,
    coordinates: Vec<i32>,
    visible: Vec<i32>,
    fresh: Vec<i32>,
    destinations: Vec<i32>,
    history_key: Vec<f32>,
    history_value: Vec<f32>,
    epsilon: f32,
    scale: f32,
    /// The index-list source (`KS` picks a row, -1 none) over its plane of
    /// `selected_rows_total` rows (`TS`), slabs of `selected_slab_rows`.
    picks: usize,
    selected_rows: Vec<i32>,
    selected: Vec<f32>,
    selected_slab_rows: usize,
    /// The trained rounding of the prepared key (`KR = 1`), or none.
    key_rounding: Option<Rounding>,
    /// The prefill's WorkList read (`B` words a row, `BR = block_rows` keys a
    /// block): row r's bitmap is `selection[r * B..][..B]`; no words (`B = 0`)
    /// reads every key.
    selection: Vec<u32>,
    selection_words: usize,
    block_rows: usize,
}

/// Splits each span at slab edges: a history span never crosses one.
fn split_at_slabs(rows: Vec<Row>, slab_rows: usize) -> Vec<Row> {
    let slab = slab_rows as i32;
    rows.into_iter()
        .map(|row| Row {
            spans: row
                .spans
                .iter()
                .flat_map(|&(lo, hi)| {
                    let mut pieces = Vec::new();
                    let mut at = lo;
                    while at < hi {
                        let end = hi.min((at / slab + 1) * slab);
                        pieces.push((at, end));
                        at = end;
                    }
                    pieces
                })
                .collect(),
            ..row
        })
        .collect()
}

impl Case {
    #[allow(clippy::too_many_arguments)]
    fn new(
        form: Form,
        history_rows: usize,
        rows: Vec<Row>,
        slab_rows: usize,
        amplitude: f32,
        scale: f32,
        seed: u64,
    ) -> Self {
        let rows = split_at_slabs(rows, slab_rows);
        let spans = rows.iter().map(|row| row.spans.len()).max().unwrap().max(1);
        let history_rows = history_rows.div_ceil(slab_rows) * slab_rows;
        let mut noise = Noise(seed);
        let (w, heads, m) = (form.w(), form.heads(), rows.len());
        let mut values = |count: usize, scale: f32| {
            (0..count)
                .map(|_| bf16(noise.next() * scale))
                .collect::<Vec<_>>()
        };
        let query = values(m * heads * (w + form.i()), 2.0);
        let gate = values(m * heads * form.separate, 2.0);
        let key = values(if form.fresh { m * form.kv * w } else { 0 }, 2.0);
        let value = values(form.value_layers() * m * form.kv * w, 1.0);
        let history_key = values(history_rows * form.kv * w, 3.0);
        let history_value = values(form.value_rows(history_rows) * form.kv * w, 1.0);
        let visible = rows
            .iter()
            .flat_map(|row| {
                row.spans
                    .iter()
                    .copied()
                    .chain(std::iter::repeat((0, 0)))
                    .take(spans)
                    .flat_map(|(lo, hi)| [lo, hi])
                    .collect::<Vec<_>>()
            })
            .collect();
        Self {
            form,
            rows: m,
            history_rows,
            spans,
            slab_rows,
            query,
            gate,
            key,
            value,
            query_norm: (0..w).map(|i| 0.6 + (i % 7) as f32 * 0.1).collect(),
            key_norm: (0..w).map(|i| 1.3 - (i % 5) as f32 * 0.1).collect(),
            value_norm: vec![1.0; w],
            sinks: Vec::new(),
            // Three M-RoPE axes over the pairs (axis p % 3), a rotary base of
            // 1e6, and the amplitude on every pair.
            components: (0..form.p).map(|pair| (pair % 3) as i32).collect(),
            frequencies: (0..form.p)
                .map(|pair| 1.0e6f64.powf(-((2 * pair) as f64) / (2 * form.p.max(1)) as f64) as f32)
                .collect(),
            amplitudes: vec![amplitude; form.p],
            coordinates: rows
                .iter()
                .flat_map(|row| [row.position, row.position + 3, row.position / 2, 0])
                .collect(),
            visible,
            fresh: rows
                .iter()
                .flat_map(|row| {
                    if form.fresh {
                        [row.fresh.0, row.fresh.1]
                    } else {
                        [0, 0]
                    }
                })
                .collect(),
            destinations: rows.iter().map(|row| row.destination).collect(),
            history_key,
            history_value,
            epsilon: 1.0e-6,
            scale,
            picks: 0,
            selected_rows: Vec::new(),
            selected: Vec::new(),
            selected_slab_rows: 1,
            key_rounding: None,
            selection: Vec::new(),
            selection_words: 0,
            block_rows: 1,
        }
    }

    /// The keys row `row` sees: its visible spans, then its fresh span.
    fn keys_of(&self, row: usize) -> usize {
        let spans = (0..self.spans).map(|span| {
            let lo = self.visible[(row * self.spans + span) * 2].max(0);
            (self.visible[(row * self.spans + span) * 2 + 1] - lo).max(0) as usize
        });
        let fresh = (self.fresh[row * 2 + 1] - self.fresh[row * 2].max(0)).max(0) as usize;
        spans.sum::<usize>() + fresh * usize::from(self.form.fresh)
    }

    /// Whether row `row` reads its key `ordinal` (spans in order, then fresh
    /// rows): the bit of its block in the row's bitmap, a block past the
    /// bitmap unread.
    fn reads(&self, row: usize, ordinal: usize) -> bool {
        if self.selection_words == 0 {
            return true;
        }
        let block = ordinal / self.block_rows;
        block / 32 < self.selection_words
            && self.selection[row * self.selection_words + block / 32] >> (block % 32) & 1 != 0
    }

    /// This case as a WorkList read over units of `BR = 4` keys, each row's
    /// bitmap as `unit_reads` emits it: `picks` pseudo-random units of its
    /// complete ones, and every unit from its tail unit (c = keys / 4) on.
    fn with_unit_reads(mut self, picks: usize, seed: u64) -> Self {
        const UNIT: usize = 4;
        let complete = (0..self.rows)
            .map(|row| self.keys_of(row) / UNIT)
            .collect::<Vec<_>>();
        let words = (complete.iter().max().unwrap() + 1).div_ceil(32);
        let mut noise = Noise(seed);
        self.selection = complete
            .iter()
            .flat_map(|&c| {
                let picked = (0..picks)
                    .map(|_| ((noise.next() * 0.5 + 0.5) * c as f32) as usize % c.max(1))
                    .collect::<std::collections::BTreeSet<_>>();
                (0..words).map(move |word| {
                    (0..32)
                        .filter(|bit| word * 32 + bit >= c || picked.contains(&(word * 32 + bit)))
                        .fold(0u32, |bits, bit| bits | 1 << bit)
                })
            })
            .collect();
        self.selection_words = words;
        self.block_rows = UNIT;
        self
    }

    /// This case's WorkList bitmaps widened to `words` words a row: the
    /// units past a row's complete ones are all read (its tail), so the
    /// added words are all ones. One entry then serves launches over
    /// histories of different lengths (the bitmap's width, B, is the entry's
    /// static).
    fn with_selection_words(&self, words: usize) -> Self {
        assert!(words >= self.selection_words);
        let mut case = self.clone();
        if self.selection_words > 0 {
            case.selection = self
                .selection
                .chunks(self.selection_words)
                .flat_map(|row| {
                    row.iter()
                        .copied()
                        .chain(std::iter::repeat_n(u32::MAX, words - row.len()))
                })
                .collect();
            case.selection_words = words;
        }
        case
    }

    /// This case with an index-list source: `picks` picks a row over a
    /// plane of `rows` rows in slabs of `slab_rows`. Every seventh pick is -1
    /// (none), and the picks of a row repeat no plane row (17 is coprime to
    /// `rows`).
    fn with_picks(mut self, picks: usize, rows: usize, slab_rows: usize, seed: u64) -> Self {
        assert!(picks <= rows && rows % 17 != 0);
        let mut noise = Noise(seed);
        let width = self.form.kv * self.form.w();
        self.selected = (0..rows * width)
            .map(|_| bf16(noise.next() * 3.0))
            .collect();
        self.selected_rows = (0..self.rows)
            .flat_map(|row| {
                (0..picks).map(move |pick| {
                    if (row + pick) % 7 == 3 {
                        -1
                    } else {
                        ((row * 131 + pick * 17) % rows) as i32
                    }
                })
            })
            .collect();
        self.picks = picks;
        self.selected_slab_rows = slab_rows;
        self
    }

    /// This case with its prepared keys rounded by `rounding` (`KR = 1`).
    fn with_key_rounding(mut self, rounding: Rounding) -> Self {
        assert!(self.form.stored_key, "key rounding is stored-key only");
        self.key_rounding = Some(rounding);
        self
    }

    /// The index-list plane's rows (`TS`).
    fn selected_plane_rows(&self) -> usize {
        self.selected.len() / (self.form.kv * self.form.w())
    }

    fn rounding_scalars(&self) -> Rounding {
        self.key_rounding.unwrap_or(rounding_model::NONE)
    }

    /// The picks of `row` that name a plane row, each as that row's
    /// `kv_head` head.
    fn picked(&self, row: usize, kv_head: usize) -> impl Iterator<Item = &[f32]> {
        let (kv, w) = (self.form.kv, self.form.w());
        self.selected_rows[row * self.picks..][..self.picks]
            .iter()
            .filter(|pick| **pick >= 0)
            .map(move |pick| &self.selected[(*pick as usize * kv + kv_head) * w..][..w])
    }

    /// This case with one sink logit per query head: from well below to well
    /// above the heads' scores, so some sinks dominate their softmax.
    fn with_sinks(mut self, seed: u64) -> Self {
        let mut noise = Noise(seed);
        self.sinks = (0..self.form.heads())
            .map(|_| noise.next() * 6.0 + 1.0)
            .collect();
        self
    }

    /// The sink rows (`SK`).
    fn sink_rows(&self) -> usize {
        usize::from(!self.sinks.is_empty())
    }

    /// The portable `head_rotary` (or `head_norm` with `rotate` false) of one
    /// head row, rounded to bf16.
    fn prepare(&self, raw: &[f32], norm: Option<&[f32]>, rotate: bool, row: usize) -> Vec<f32> {
        self.prepare_rounded(raw, norm, rotate, row, rounding_model::NONE)
    }

    /// [`Self::prepare`] with the rotated F32 row rounded by `rounding`
    /// before it is published (the portable `rounded_head_rotary` of the
    /// key): a rounded row is held in BF16 after its norm and after its
    /// rotation, as the trained model holds it before its rounding.
    fn prepare_rounded(
        &self,
        raw: &[f32],
        norm: Option<&[f32]>,
        rotate: bool,
        row: usize,
        rounding: Rounding,
    ) -> Vec<f32> {
        self.prepare_held(raw, norm, rotate, row, rounding, rounding.block > 0)
    }

    /// [`Self::prepare_rounded`] with the holds `hold` says, whether or not
    /// the row rounds (unheld rounded keys: what the holds move).
    fn prepare_held(
        &self,
        raw: &[f32],
        norm: Option<&[f32]>,
        rotate: bool,
        row: usize,
        rounding: Rounding,
        hold: bool,
    ) -> Vec<f32> {
        let (p, w) = (if rotate { self.form.p } else { 0 }, self.form.w());
        let held = |x: Vec<f32>| {
            if hold {
                x.into_iter().map(bf16).collect()
            } else {
                x
            }
        };
        let normalized = match norm {
            Some(norm) => {
                let squares = raw.iter().fold(0.0f32, |sum, x| x.mul_add(*x, sum));
                let inverse = 1.0 / (squares / w as f32 + self.epsilon).sqrt();
                raw.iter()
                    .zip(norm)
                    .map(|(x, n)| x * inverse * n)
                    .collect::<Vec<_>>()
            }
            None => raw.to_vec(),
        };
        let rotated = held(self.turn(held(normalized), row, p, 1.0));
        rounding_model::round(rounding, &rotated)
            .into_iter()
            .map(bf16)
            .collect()
    }

    /// `row`'s first `p` rotary pairs of `x` turned by their angles times
    /// `sign` (the portable `rotate_pairs`), in F32.
    fn turn(&self, mut x: Vec<f32>, row: usize, p: usize, sign: f32) -> Vec<f32> {
        let w = x.len();
        for pair in 0..p {
            let (lo, hi) = self.form.rotary.columns(pair, p, w);
            let coordinate = self.coordinates[row * 4 + self.components[pair] as usize];
            let angle = coordinate as f32 * self.frequencies[pair];
            let (c, s) = (
                angle.cos() * self.amplitudes[pair],
                sign * angle.sin() * self.amplitudes[pair],
            );
            let (low, high) = (x[lo], x[hi]);
            x[lo] = low * c - high * s;
            x[hi] = high * c + low * s;
        }
        x
    }

    /// The portable body's result and final histories, computed on the host.
    fn expected(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.expected_with(None)
    }

    /// [`Self::expected`] with the rows' prepared keys `keys` (`[M, KV * W]`)
    /// in place of the host model's: a native's own rounded keys, which an
    /// F32 input on the other side of a rounding boundary may move by one
    /// code.
    fn expected_with(&self, keys: Option<&[f32]>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let form = self.form;
        let (kv, g, w, i) = (form.kv, form.g, form.w(), form.i());
        fn norm(form: Form, weights: &[f32]) -> Option<&[f32]> {
            form.norm.then_some(weights)
        }
        let norm = |weights| norm(form, weights);
        let fresh_keys = (0..if form.fresh { self.rows } else { 0 })
            .map(|row| {
                (0..kv)
                    .map(|head| match keys {
                        Some(keys) => keys[(row * kv + head) * w..][..w].to_vec(),
                        None => self.prepare_rounded(
                            &self.key[(row * kv + head) * w..][..w],
                            norm(&self.key_norm),
                            true,
                            row,
                            self.rounding_scalars(),
                        ),
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        // A stored-key value is the prepared key.
        let fresh_values = if form.stored_key {
            fresh_keys.clone()
        } else {
            (0..if form.fresh { self.rows } else { 0 })
                .map(|row| {
                    (0..kv)
                        .map(|head| {
                            self.prepare(
                                &self.value[(row * kv + head) * w..][..w],
                                form.value_norm.then_some(&self.value_norm[..]),
                                false,
                                row,
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        // History values are read from the key plane for stored keys.
        let history_values = if form.stored_key {
            &self.history_key
        } else {
            &self.history_value
        };
        let mut result = vec![0.0; self.rows * kv * g * w];
        for row in 0..self.rows {
            for head in 0..kv * g {
                let kv_head = head / g;
                let query = self.prepare(
                    &self.query[(row * kv * g + head) * (w + i)..][..w],
                    form.query_norm.then_some(&self.query_norm[..]),
                    true,
                    row,
                );
                let mut entries: Vec<(&[f32], &[f32])> = Vec::new();
                for span in 0..self.spans {
                    let lo = self.visible[(row * self.spans + span) * 2];
                    let hi = self.visible[(row * self.spans + span) * 2 + 1];
                    for token in lo.max(0)..hi {
                        let at = (token as usize * kv + kv_head) * w;
                        entries.push((&self.history_key[at..][..w], &history_values[at..][..w]));
                    }
                }
                if form.fresh {
                    for token in self.fresh[row * 2].max(0)..self.fresh[row * 2 + 1] {
                        entries.push((
                            &fresh_keys[token as usize][kv_head],
                            &fresh_values[token as usize][kv_head],
                        ));
                    }
                }
                let mut entries = entries
                    .into_iter()
                    .enumerate()
                    .filter(|(ordinal, _)| self.reads(row, *ordinal))
                    .map(|(_, entry)| entry)
                    .collect::<Vec<_>>();
                // The index-list source's rows, each read as key and value.
                entries.extend(self.picked(row, kv_head).map(|picked| (picked, picked)));
                let scores = entries
                    .iter()
                    .map(|(key, _)| {
                        query
                            .iter()
                            .zip(key.iter())
                            .map(|(q, k)| f64::from(*q) * f64::from(*k))
                            .sum::<f64>()
                            * f64::from(self.scale)
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = scores
                    .iter()
                    .map(|score| (score - maximum).exp())
                    .collect::<Vec<_>>();
                // A sink's logit weighs in the denominator only.
                let sink = self
                    .sinks
                    .get(head)
                    .map_or(0.0, |sink| (f64::from(*sink) - maximum).exp());
                let denominator = (weights.iter().sum::<f64>() + sink).max(1e-30);
                for column in 0..w {
                    let attended = entries
                        .iter()
                        .zip(&weights)
                        .map(|((_, value), weight)| weight * f64::from(value[column]))
                        .sum::<f64>()
                        / denominator;
                    let gate = if form.interleaved {
                        Some(self.query[(row * kv * g + head) * (w + i) + w + column])
                    } else if form.separate > 0 {
                        Some(
                            self.gate
                                [(row * kv * g + head) * form.separate + column % form.separate],
                        )
                    } else {
                        None
                    };
                    let gated = match gate.map(f64::from) {
                        None => attended,
                        Some(gate) if form.softplus => {
                            attended * (gate.max(0.0) + (-gate.abs()).exp().ln_1p())
                        }
                        Some(gate) => attended / (1.0 + (-gate).exp()),
                    };
                    result[(row * kv * g + head) * w + column] = bf16(gated as f32);
                }
                // The output rotary (ungated forms only): the published row
                // turned back and published again.
                if form.rotary.inverse_output {
                    let out = &mut result[(row * kv * g + head) * w..][..w];
                    let turned = self.turn(out.to_vec(), row, form.p, -1.0);
                    for (target, value) in out.iter_mut().zip(turned) {
                        *target = bf16(value);
                    }
                }
            }
        }
        let mut history_key = self.history_key.clone();
        let mut history_value = self.history_value.clone();
        for row in 0..if form.fresh { self.rows } else { 0 } {
            let destination = self.destinations[row];
            if destination < 0 {
                continue;
            }
            for head in 0..kv {
                let at = (destination as usize * kv + head) * w;
                history_key[at..at + w].copy_from_slice(&fresh_keys[row][head]);
                if !form.stored_key {
                    history_value[at..at + w].copy_from_slice(&fresh_values[row][head]);
                }
            }
        }
        (result, history_key, history_value)
    }
}

impl Case {
    fn input(&self) -> run::Input<'_> {
        let f = self.form;
        run::Input {
            m: self.rows,
            t: self.history_rows,
            kv: f.kv,
            g: f.g,
            p: f.p,
            s: f.s,
            i: f.i(),
            u: f.separate,
            r: self.spans,
            slab: self.slab_rows,
            adjacent: f.rotary.adjacent,
            trailing: f.rotary.trailing,
            inverse: f.rotary.inverse_output,
            stored: f.stored_key,
            rounded: self.key_rounding.is_some(),
            softplus: f.softplus,
            q: &self.query,
            gate: &self.gate,
            key: &self.key,
            value: &self.value,
            qn: if f.query_norm { &self.query_norm } else { &[] },
            kn: if f.norm && f.fresh {
                &self.key_norm
            } else {
                &[]
            },
            vn: if f.value_norm { &self.value_norm } else { &[] },
            sinks: &self.sinks,
            components: &self.components,
            freq: &self.frequencies,
            amp: self.amplitudes.clone(),
            coords: &self.coordinates,
            visible: &self.visible,
            fresh: &self.fresh,
            destinations: &self.destinations,
            selection: &self.selection,
            block: self.block_rows,
            picks: &self.selected_rows,
            selected: &self.selected,
            selected_slab: self.selected_slab_rows,
            hk: &self.history_key,
            hv: &self.history_value,
            eps: self.epsilon,
            scale: self.scale,
        }
    }
    fn execute(&self, d: &Device) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let input = self.input();
        input.dense(d, input.regime(), false, false).dense()
    }
    fn append(&self, d: &Device) -> (Vec<f32>, Vec<f32>) {
        let input = self.input();
        let (_, k, v) = input.dense(d, input.regime(), true, false).dense();
        (k, v)
    }
}
/// Checks the host model against the portable body of `entry`.
fn check_host_model(entry: &str, case: &Case) {
    let form = case.form;
    let (result, history_key, history_value) = case.input().portable();
    let expected = case.expected();
    assert_eq!(result.len(), expected.0.len());
    for (index, (a, e)) in result.iter().zip(&expected.0).enumerate() {
        assert!(
            (a - e).abs() <= 1.0e-3 + 8.0e-3 * e.abs(),
            "{entry} {form:?}: portable result[{index}] {a}, host model {e}"
        );
    }
    for (actual, expected, name) in [
        (&history_key, &expected.1, "history_key"),
        (&history_value, &expected.2, "history_value"),
    ] {
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
                "{entry} {form:?}: portable {name}[{index}] {a}, host model {e}"
            );
        }
    }
}
fn attended_bar(x: f32) -> f32 {
    4.0e-3 + 1.6e-2 * x.abs()
}

/// Each result's bound. An unturned result is an attended row, held to
/// [`attended_bar`]. A result under the output rotary (RO = 1) is
/// `bf16(T(P))`: the published attended row `P` turned back by `T`, then
/// published again. The bound follows its roundings:
/// - Before the turn, `P` takes the roundings of an attended row and no
///   others: the stored rows it reads, rounded once on the device and in the
///   host model (`fresh_key`, attention.seismic:692; `prepare`,
///   attention_family.rs:309) and twice in V4.1's reference (the norm's
///   output, then the rotated row, in `v41_reference`), which reach `P`
///   through its scores and values; and `P`'s own publication
///   (attention.seismic:640; `bf16(gated)`, attention_family.rs:451; the
///   reference's `bf16` of `o`). An attended row's bar holds them, at most one bf16 step
///   (2^-7 |x|) of it the publication's, so `|ΔP_c| <= b(P_c)` for each of the
///   pair's components, at their own scale, not the turned result's.
/// - The turn is a rotation scaled by the pair's amplitude `a`: it carries the
///   pair's error vector unchanged in norm but for `a`, however far it cancels
///   the pair's components. So `|ΔT| <= a |(b(P_lo), b(P_hi))| <= a (√2 · 4e-3)
///   + 1.6e-2 |T(P)|` (Minkowski, with `a |P| = |T(P)|`).
/// - The turn's own F32 arithmetic (two products and a sum per component,
///   and its cosine and sine) adds under 2^-20 |T(P)|.
/// - The second publication rounds each side once, half a step (2^-8 |x|)
///   each: `|bf16(x) - bf16(y)| <= (1 + 2^-8) |x - y| + 2^-7 (1 + 2^-8) |x|`.
///   It also makes `|T(P)| <= (1 + 2^-8)` times the published pair's norm `r`.
///
/// With `u = 1 + 2^-8`, a turned component `e` is held to
/// `u (√2 · 4e-3 a + (1.6e-2 + 2^-20) u r) + 2^-7 u |e|`.
///
/// Each bound is paired with whether its result is turned.
fn result_bounds(case: &Case, expected: &[f32]) -> Vec<(f32, bool)> {
    let form = case.form;
    let (w, p) = (form.w(), form.p);
    let mut bounds: Vec<(f32, bool)> = expected.iter().map(|e| (attended_bar(*e), false)).collect();
    if form.rotary.inverse_output {
        let u = 1.0 + 2f32.powi(-8);
        for (row, published) in bounds.chunks_mut(w).zip(expected.chunks(w)) {
            for pair in 0..p {
                let (lo, hi) = form.rotary.columns(pair, p, w);
                let r = published[lo].hypot(published[hi]);
                let turned = 2f32.sqrt() * 4.0e-3 * case.amplitudes[pair].abs()
                    + (1.6e-2 + 2f32.powi(-20)) * u * r;
                for column in [lo, hi] {
                    row[column] = (
                        u * turned + 2f32.powi(-7) * u * published[column].abs(),
                        true,
                    );
                }
            }
        }
    }
    bounds
}

/// Results within [`result_bounds`]; histories exactly but keys, which may
/// differ by one bf16 step.
fn check(
    label: &str,
    actual: &(Vec<f32>, Vec<f32>, Vec<f32>),
    expected: &(Vec<f32>, Vec<f32>, Vec<f32>),
    case: &Case,
) {
    let w = case.form.w();
    let bounds = result_bounds(case, &expected.0);
    assert_eq!(actual.1.len(), expected.1.len());
    assert_eq!(actual.2.len(), expected.2.len());
    let mut worst = 0.0f32;
    // The turned results' largest error and largest share of their bound.
    let (mut turned_worst, mut turned_used) = (0.0f32, 0.0f32);
    assert_eq!(actual.0.len(), expected.0.len(), "{label}: result shape");
    let outside: Vec<(usize, f32, f32)> = actual
        .0
        .iter()
        .zip(&expected.0)
        .enumerate()
        .inspect(|(index, (a, e))| {
            let (error, (bound, turned)) = ((*a - *e).abs(), bounds[*index]);
            worst = worst.max(error);
            if turned {
                turned_worst = turned_worst.max(error);
                turned_used = turned_used.max(error / bound);
            }
        })
        .filter(|(index, (a, e))| (*a - *e).abs() > bounds[*index].0)
        .map(|(index, (a, e))| (index, *a, *e))
        .collect();
    if !outside.is_empty() {
        let listed: Vec<String> = outside
            .iter()
            .take(12)
            .map(|&(index, a, e)| {
                format!("(row·head {}, column {}) {a} vs {e}", index / w, index % w)
            })
            .collect();
        panic!(
            "{label}: {} results outside the bound (max |error| {worst:.2e}): {}",
            outside.len(),
            listed.join(", ")
        );
    }
    for (index, (a, e)) in actual.1.iter().zip(&expected.1).enumerate() {
        assert!(
            (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
            "{label}: history_key[{index}] device {a} expected {e}"
        );
    }
    for (index, (a, e)) in actual.2.iter().zip(&expected.2).enumerate() {
        assert!(
            (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
            "{label}: history_value[{index}] device {a} expected {e}"
        );
    }
    eprintln!(
        "{label}: max |result error| {worst:.2e}; turned: max |error| {turned_worst:.2e}, \
         at most {turned_used:.2} of its bound"
    );
}
fn decode_rows(base: i32) -> Vec<Row> {
    vec![
        Row {
            spans: vec![(0, base), (base + 7, base + 19)],
            fresh: (0, 1),
            destination: base + 40,
            position: base + 12,
        },
        Row {
            spans: vec![(0, base), (base + 7, base + 19)],
            fresh: (0, 2),
            destination: base + 41,
            position: base + 13,
        },
        Row {
            spans: vec![(base + 20, base + 33)],
            fresh: (2, 3),
            destination: -1,
            position: 13,
        },
        Row {
            spans: vec![],
            fresh: (0, 0),
            destination: -1,
            position: 0,
        },
    ]
}

/// Causal prefill rows of one sequence after `history` rows, under a sliding
/// window of `window` keys: row r sees the history rows and fresh rows
/// within its window, so windows smaller than the batch clip both.
fn window_rows(rows: usize, history: i32, window: i32) -> Vec<Row> {
    (0..rows as i32)
        .map(|r| {
            let position = history + r;
            let first = position - window + 1;
            Row {
                spans: if first < history {
                    vec![(first.max(0), history)]
                } else {
                    vec![]
                },
                fresh: ((first - history).max(0), r + 1),
                destination: history + 64 + r,
                position,
            }
        })
        .collect()
}

/// A non-causal block after `history` rows: every row sees the whole
/// history and the whole block, and nothing is appended (a DFlash/DSpark
/// draft block).
fn block_rows(rows: usize, history: i32) -> Vec<Row> {
    (0..rows as i32)
        .map(|r| Row {
            spans: vec![(0, history)],
            fresh: (0, rows as i32),
            destination: -1,
            position: history + r,
        })
        .collect()
}

/// A layer reading a source layer's history: the batch rows the source
/// appended (after `history` rows, at history + 64 + r) are visible history
/// spans, causally; there are no fresh rows.
fn shared_rows(rows: usize, history: i32) -> Vec<Row> {
    (0..rows as i32)
        .map(|r| Row {
            spans: vec![(0, history), (history + 64, history + 64 + r + 1)],
            fresh: (0, 0),
            destination: -1,
            position: history + r,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Forms.

const QWEN_SMALL: Form = Form {
    kv: 2,
    g: 2,
    p: 4,
    s: 24,
    interleaved: true,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// Nemotron / MiniCPM-style: ungated, no q/k norm, no rotation.
const PLAIN_NOPE: Form = Form {
    kv: 2,
    g: 4,
    p: 0,
    s: 64,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: false,
    norm: false,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// Laguna-style: a softplus gate per head, partial YaRN rotation with amplitude.
const HEAD_SOFTPLUS: Form = Form {
    kv: 2,
    g: 3,
    p: 16,
    s: 32,
    interleaved: false,
    separate: 1,
    softplus: true,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// Muse-style: a separate sigmoid gate per column, G = 16.
const COLUMN_SIGMOID: Form = Form {
    kv: 1,
    g: 16,
    p: 16,
    s: 0,
    interleaved: false,
    separate: 32,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// Gemma-style: ungated, value norm, scale 1.
const VALUE_NORM: Form = Form {
    kv: 2,
    g: 2,
    p: 8,
    s: 48,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: true,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// A KV-shared layer: no fresh rows.
const SHARED: Form = Form {
    kv: 2,
    g: 2,
    p: 8,
    s: 16,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: false,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// A draft block layer: q/k norms, full rotation, ungated.
const DRAFT: Form = Form {
    kv: 2,
    g: 2,
    p: 16,
    s: 0,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// (name, decode rows, case, backends whose declarations reject the form).
fn portable_cases() -> Vec<(&'static str, bool, Case)> {
    vec![
        (
            "qwen decode",
            true,
            Case::new(
                QWEN_SMALL,
                64,
                decode_rows(5),
                16,
                1.0,
                1.0 / (32f32).sqrt(),
                11,
            ),
        ),
        (
            "plain nope decode",
            true,
            Case::new(PLAIN_NOPE, 48, decode_rows(5), 16, 1.0, 0.125, 12),
        ),
        (
            "head softplus decode",
            true,
            Case::new(HEAD_SOFTPLUS, 48, decode_rows(5), 16, 1.3466, 0.125, 13),
        ),
        (
            "column sigmoid decode",
            true,
            Case::new(COLUMN_SIGMOID, 48, decode_rows(5), 16, 1.0, 0.1767767, 14),
        ),
        (
            "value norm decode",
            true,
            Case::new(VALUE_NORM, 48, decode_rows(5), 16, 1.0, 1.0, 15),
        ),
        (
            "shared decode",
            true,
            Case::new(SHARED, 96, shared_rows(3, 9), 32, 1.0, 0.2, 16),
        ),
        (
            "draft block decode",
            true,
            Case::new(DRAFT, 48, block_rows(4, 21), 16, 1.0, 0.1767767, 17),
        ),
        (
            "window prefill",
            false,
            Case::new(
                HEAD_SOFTPLUS,
                160,
                window_rows(20, 30, 8),
                16,
                1.3466,
                0.125,
                18,
            ),
        ),
        (
            "draft block prefill",
            false,
            Case::new(DRAFT, 64, block_rows(16, 23), 16, 1.0, 0.1767767, 19),
        ),
        // Sinks: a row without keys (the padding decode row) still attends
        // to zero.
        (
            "qwen sinks decode",
            true,
            Case::new(
                QWEN_SMALL,
                64,
                decode_rows(5),
                16,
                1.0,
                1.0 / (32f32).sqrt(),
                20,
            )
            .with_sinks(40),
        ),
        (
            "draft sinks decode",
            true,
            Case::new(DRAFT, 48, block_rows(4, 21), 16, 1.0, 0.1767767, 21).with_sinks(41),
        ),
        (
            "draft sinks prefill",
            false,
            Case::new(DRAFT, 64, block_rows(16, 23), 16, 1.0, 0.1767767, 22).with_sinks(42),
        ),
        (
            "window sinks prefill",
            false,
            Case::new(
                HEAD_SOFTPLUS,
                160,
                window_rows(20, 30, 8),
                16,
                1.3466,
                0.125,
                23,
            )
            .with_sinks(43),
        ),
    ]
}

fn prefill_cases() -> Vec<(&'static str, Case)> {
    vec![
        (
            "qwen prefill",
            Case::new(
                QWEN_SMALL,
                400,
                window_rows(40, 300, 1000),
                64,
                1.0,
                1.0 / (32f32).sqrt(),
                30,
            ),
        ),
        (
            "plain nope prefill",
            Case::new(
                PLAIN_NOPE,
                160,
                window_rows(24, 60, 1000),
                32,
                1.0,
                0.125,
                31,
            ),
        ),
        (
            "column sigmoid window prefill",
            Case::new(
                COLUMN_SIGMOID,
                160,
                window_rows(20, 30, 8),
                16,
                1.0,
                0.1767767,
                32,
            ),
        ),
        (
            "value norm window prefill",
            Case::new(VALUE_NORM, 256, window_rows(32, 100, 40), 32, 1.0, 1.0, 33),
        ),
        (
            "shared prefill",
            Case::new(SHARED, 256, shared_rows(18, 70), 32, 1.0, 0.2, 34),
        ),
    ]
}

/// Gemma-style full layer: W = 512 (64 rotated pairs, 384 pass-through
/// columns), ungated, value norm, scale 1.
const WIDE_G8: Form = Form {
    kv: 2,
    g: 8,
    p: 64,
    s: 384,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: true,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};
const WIDE_G16: Form = Form {
    g: 16,
    kv: 1,
    ..WIDE_G8
};
/// Muse-style: W = 128, G = 16, a separate sigmoid gate per column.
const MUSE: Form = Form {
    kv: 2,
    g: 16,
    p: 64,
    s: 0,
    interleaved: false,
    separate: 128,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};
/// MiniCPM5-style: W = 128, G = 8, no q/k norm, ungated.
const PLAIN_G8: Form = Form {
    kv: 2,
    g: 8,
    p: 64,
    s: 0,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: false,
    norm: false,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};

/// Wide heads and large groups at decode and prefill rows (host model only).
fn wide_cases() -> Vec<(&'static str, bool, Case)> {
    vec![
        (
            "wide g8 decode",
            true,
            Case::new(WIDE_G8, 320, decode_rows(260), 128, 1.0, 1.0, 40),
        ),
        (
            "wide g16 decode",
            true,
            Case::new(WIDE_G16, 320, decode_rows(260), 128, 1.0, 1.0, 41),
        ),
        (
            "muse decode",
            true,
            Case::new(MUSE, 320, decode_rows(260), 128, 1.0, 0.0883883, 42),
        ),
        (
            "plain g8 decode",
            true,
            Case::new(PLAIN_G8, 320, decode_rows(260), 128, 1.0, 0.0883883, 43),
        ),
        (
            "wide g8 window prefill",
            false,
            Case::new(WIDE_G8, 256, window_rows(24, 100, 40), 64, 1.0, 1.0, 44),
        ),
        // More than one key partition's worth of keys: the split and merge.
        // Over 600 keys the score scale is 1/sqrt(W): at scale 1 a softmax this
        // sharp turns a one-step bf16 difference between the host's and the
        // device's rotated query into output differences beyond the bound
        // (the short cases above keep scale 1).
        (
            "sliding long prefill",
            false,
            Case::new(
                Form {
                    p: 128,
                    s: 0,
                    ..WIDE_G8
                },
                700,
                window_rows(20, 600, 1000),
                128,
                1.0,
                0.0625,
                48,
            ),
        ),
        (
            "wide g8 long prefill",
            false,
            Case::new(
                WIDE_G8,
                700,
                window_rows(20, 600, 1000),
                128,
                1.0,
                0.0441942,
                49,
            ),
        ),
        (
            "wide g16 long prefill",
            false,
            Case::new(
                WIDE_G16,
                700,
                window_rows(20, 600, 1000),
                128,
                1.0,
                0.0441942,
                47,
            ),
        ),
        (
            "muse window prefill",
            false,
            Case::new(MUSE, 256, window_rows(24, 100, 40), 64, 1.0, 0.0883883, 45),
        ),
        (
            "plain g8 prefill",
            false,
            Case::new(
                PLAIN_G8,
                256,
                window_rows(24, 100, 1000),
                64,
                1.0,
                0.0883883,
                46,
            ),
        ),
        // Sinks over wide heads and split key partitions (the merges).
        (
            "wide g8 sinks decode",
            true,
            Case::new(WIDE_G8, 320, decode_rows(260), 128, 1.0, 1.0, 50).with_sinks(60),
        ),
        (
            "wide g8 sinks long prefill",
            false,
            Case::new(
                WIDE_G8,
                700,
                window_rows(20, 600, 1000),
                128,
                1.0,
                0.0441942,
                51,
            )
            .with_sinks(61),
        ),
        // A Nemotron 3.5 Bolt draft block: 32 query heads over 2 kv heads,
        // whole blocks over a long history.
        (
            "bolt draft sinks decode",
            true,
            Case::new(BOLT_DRAFT, 700, block_rows(8, 600), 128, 1.0, 0.0883883, 52).with_sinks(62),
        ),
        (
            "bolt draft sinks prefill",
            false,
            Case::new(
                BOLT_DRAFT,
                700,
                block_rows(16, 600),
                128,
                1.0,
                0.0883883,
                53,
            )
            .with_sinks(63),
        ),
    ]
}

/// A Nemotron 3.5 Bolt LiLiCorr draft layer: G = 16, W = 128, full rotation,
/// q/k norms, ungated, with per-head sinks.
const BOLT_DRAFT: Form = Form {
    kv: 2,
    g: 16,
    p: 64,
    s: 0,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: true,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: false,
};
/// A small DeepSeek V4.1-style layer: ungated, a key norm without a query
/// norm, sinks, adjacent pairs over the trailing columns, the attended row
/// turned back, values the stored key row. W = 64, so each lane of the
/// Metal forms holds whole pairs.
const SMALL_V41: Form = Form {
    kv: 1,
    g: 4,
    p: 8,
    s: 48,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: false,
    norm: true,
    value_norm: false,
    rotary: Rotary::ADJACENT_TRAILING_INVERSE,
    stored_key: true,
};

/// The layouts one axis at a time, each at the head width where a lane of
/// the Metal forms holds one column (W = 32) or several.
fn layout_cases() -> Vec<(&'static str, bool, Case)> {
    let adjacent_leading = Form {
        kv: 2,
        g: 2,
        p: 4,
        s: 24,
        rotary: Rotary {
            adjacent: true,
            trailing: false,
            inverse_output: false,
        },
        query_norm: true,
        stored_key: false,
        ..SMALL_V41
    };
    let half_split_trailing = Form {
        rotary: Rotary {
            adjacent: false,
            trailing: true,
            inverse_output: true,
        },
        query_norm: true,
        norm: false,
        stored_key: false,
        ..SMALL_V41
    };
    vec![
        (
            "v41 small decode",
            true,
            Case::new(SMALL_V41, 64, decode_rows(5), 16, 1.0, 0.125, 70).with_sinks(80),
        ),
        (
            "v41 small window prefill",
            false,
            Case::new(SMALL_V41, 160, window_rows(20, 30, 8), 16, 1.0, 0.125, 71).with_sinks(81),
        ),
        (
            "adjacent leading decode",
            true,
            Case::new(adjacent_leading, 64, decode_rows(5), 16, 1.0, 0.1767767, 72),
        ),
        (
            "half-split trailing inverse prefill",
            false,
            Case::new(
                half_split_trailing,
                160,
                window_rows(20, 30, 8),
                16,
                1.0,
                0.125,
                73,
            ),
        ),
    ]
}

/// DeepSeek V4.1 Flash's window attention (layer 0): 64 query heads over one
/// 512-wide key/value head, its 32 rotary pairs adjacent over dims 448..511
/// at θ 10000, a key norm and no query norm, sinks, the attended row turned
/// back, scale 512^-1/2.
const V41: Form = Form {
    kv: 1,
    g: 64,
    p: 32,
    s: 448,
    ..SMALL_V41
};
impl Case {
    /// This case's rotary table as V4.1's window layers derive it: pair i at
    /// frequency θ^(-2i / 2P) on the position, amplitude 1.
    fn with_theta(mut self, theta: f64) -> Self {
        let p = self.form.p;
        self.components = vec![0; p];
        self.frequencies = (0..p)
            .map(|pair| theta.powf(-((2 * pair) as f64) / (2 * p) as f64) as f32)
            .collect();
        self.amplitudes = vec![1.0; p];
        self
    }

    /// The attention output as DeepSeek V4.1 computes it, in F32 from the
    /// case's inputs, written apart from the host model. The window KV is
    /// one row per token: RMS(kv) * norm, rounded, its trailing 2P dims
    /// turned as P complex numbers (x[S + 2i] + i x[S + 2i + 1]) times
    /// e^(i t θ_i), rounded to bf16 and stored once. Attention reads that
    /// one row as key and value (the value as wide as the key):
    /// softmax(q · kv * scale) over the visible and fresh rows with the
    /// head's sink logit in the denominator, times the same rows; the output
    /// rounded to bf16, its trailing dims times e^(-i t θ_i) (the conjugate
    /// rotation), rounded again. Storing the row as E4M3 is a history
    /// codec's concern, not this dense history's.
    fn v41_reference(&self) -> Vec<f32> {
        let form = self.form;
        assert!(form.kv == 1 && !form.query_norm && form.norm && form.fresh && form.stored_key);
        let (g, p, s, w) = (form.g, form.p, form.s, form.w());
        let twist = |x: &mut [f32], position: i32, sign: f32| {
            for i in 0..p {
                let angle = position as f32 * self.frequencies[i];
                let (re, im) = (angle.cos(), sign * angle.sin());
                let (a, b) = (x[s + 2 * i], x[s + 2 * i + 1]);
                x[s + 2 * i] = a * re - b * im;
                x[s + 2 * i + 1] = a * im + b * re;
            }
        };
        let position = |row: usize| self.coordinates[row * 4];
        let keys = (0..self.rows)
            .map(|row| {
                let raw = &self.key[row * w..][..w];
                let rms = (raw.iter().map(|x| x * x).sum::<f32>() / w as f32 + self.epsilon).sqrt();
                let mut k = raw
                    .iter()
                    .zip(&self.key_norm)
                    .map(|(x, n)| bf16(x / rms * n))
                    .collect::<Vec<_>>();
                twist(&mut k, position(row), 1.0);
                k.into_iter().map(bf16).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut out = vec![0.0; self.rows * g * w];
        for row in 0..self.rows {
            // Each visible row, read as both key and value.
            let mut visible: Vec<(&[f32], &[f32])> = Vec::new();
            for span in 0..self.spans {
                let (lo, hi) = (
                    self.visible[(row * self.spans + span) * 2],
                    self.visible[(row * self.spans + span) * 2 + 1],
                );
                for token in lo.max(0)..hi {
                    let kv = &self.history_key[token as usize * w..][..w];
                    visible.push((kv, kv));
                }
            }
            for token in self.fresh[row * 2].max(0)..self.fresh[row * 2 + 1] {
                let kv = &keys[token as usize][..];
                visible.push((kv, kv));
            }
            // The compressed rows the row's indexer picked (-1 none), each
            // read as key and value after the window's.
            for &pick in &self.selected_rows[row * self.picks..][..self.picks] {
                if pick >= 0 {
                    let kv = &self.selected[pick as usize * w..][..w];
                    visible.push((kv, kv));
                }
            }
            for head in 0..g {
                let mut q = self.query[(row * g + head) * w..][..w].to_vec();
                twist(&mut q, position(row), 1.0);
                let q = q.into_iter().map(bf16).collect::<Vec<_>>();
                let scores = visible
                    .iter()
                    .map(|(k, _)| {
                        q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * self.scale
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights = scores
                    .iter()
                    .map(|score| (score - maximum).exp())
                    .collect::<Vec<_>>();
                let sink = self
                    .sinks
                    .get(head)
                    .map_or(0.0, |sink| (sink - maximum).exp());
                let denominator = (weights.iter().sum::<f32>() + sink).max(1e-30);
                let mut o = (0..w)
                    .map(|column| {
                        bf16(
                            visible
                                .iter()
                                .zip(&weights)
                                .map(|((_, v), weight)| weight * v[column])
                                .sum::<f32>()
                                / denominator,
                        )
                    })
                    .collect::<Vec<_>>();
                twist(&mut o, position(row), -1.0);
                for (target, value) in out[(row * g + head) * w..][..w].iter_mut().zip(o) {
                    *target = bf16(value);
                }
            }
        }
        out
    }
}

/// V4.1's shapes at a decode step (single and verification rows over a
/// history past the 128-row window's reach) and over window prefill rows.
fn v41_cases() -> Vec<(&'static str, bool, Case)> {
    let scale = 1.0 / (512f32).sqrt();
    vec![
        (
            "v41 decode",
            true,
            Case::new(V41, 320, decode_rows(260), 128, 1.0, scale, 90)
                .with_theta(1.0e4)
                .with_sinks(91),
        ),
        (
            "v41 window prefill",
            false,
            Case::new(V41, 256, window_rows(24, 100, 128), 64, 1.0, scale, 92)
                .with_theta(1.0e4)
                .with_sinks(93),
        ),
    ]
}

/// The host model of the portable body equals the F32 reference of map §1
/// at V4.1's shapes, and so stands for it below.
#[test]
fn v41_host_model_matches_reference() {
    for (name, _, case) in v41_cases() {
        let expected = case.expected();
        check(
            name,
            &(case.v41_reference(), expected.1.clone(), expected.2.clone()),
            &expected,
            &case,
        );
    }
}

fn appending(rows: Vec<Row>, first: i32) -> Vec<Row> {
    rows.into_iter()
        .enumerate()
        .map(|(index, row)| Row {
            destination: if row.destination < 0 {
                first + index as i32
            } else {
                row.destination
            },
            ..row
        })
        .collect()
}

impl Case {
    /// This stored-key case over two planes: its own values the rows'
    /// prepared keys `keys` (`[M, KV * W]`, which a value without a value
    /// norm passes through), its value plane a copy of its key plane.
    fn key_valued(&self, keys: Vec<f32>) -> Self {
        assert!(self.form.stored_key && !self.form.value_norm);
        Self {
            form: Form {
                stored_key: false,
                ..self.form
            },
            value: keys,
            history_value: self.history_key.clone(),
            ..self.clone()
        }
    }

    /// Every row's prepared key, from a run's final key plane at the row's
    /// destination.
    fn prepared_keys(&self, history_key: &[f32]) -> Vec<f32> {
        let row = self.form.kv * self.form.w();
        self.destinations
            .iter()
            .flat_map(|destination| {
                let destination = usize::try_from(*destination).expect("every row appends");
                history_key[destination * row..][..row].to_vec()
            })
            .collect()
    }

    /// Every row's prepared key rounded without its holds, in
    /// [`Self::prepared_keys`]'s order.
    fn unheld_keys(&self) -> Vec<f32> {
        let (kv, w) = (self.form.kv, self.form.w());
        (0..self.rows)
            .flat_map(|row| {
                (0..kv).flat_map(move |head| {
                    self.prepare_held(
                        &self.key[(row * kv + head) * w..][..w],
                        self.form.norm.then_some(&self.key_norm[..]),
                        true,
                        row,
                        self.rounding_scalars(),
                        false,
                    )
                })
            })
            .collect()
    }
}

/// Stored-key layers at V4.1's shapes and a small one of its form (decode
/// rows on Metal's decode entry), and a half-split leading one, a form the
/// CUDA and Vulkan decode entries hold but for its stored-key values.
fn stored_key_cases() -> Vec<(&'static str, bool, Case)> {
    let scale = 1.0 / (512f32).sqrt();
    let qwen = Form {
        stored_key: true,
        ..QWEN_SMALL
    };
    vec![
        (
            "small v41 decode",
            true,
            Case::new(
                SMALL_V41,
                64,
                appending(decode_rows(5), 47),
                16,
                1.0,
                0.125,
                70,
            )
            .with_sinks(80),
        ),
        (
            "small v41 window prefill",
            false,
            Case::new(SMALL_V41, 160, window_rows(20, 30, 8), 16, 1.0, 0.125, 71).with_sinks(81),
        ),
        (
            "v41 decode",
            true,
            Case::new(
                V41,
                320,
                appending(decode_rows(260), 302),
                128,
                1.0,
                scale,
                90,
            )
            .with_theta(1.0e4)
            .with_sinks(91),
        ),
        (
            "v41 window prefill",
            false,
            Case::new(V41, 256, window_rows(24, 100, 128), 64, 1.0, scale, 92)
                .with_theta(1.0e4)
                .with_sinks(93),
        ),
        (
            "v41 dspark bidirectional block",
            false,
            Case::new(
                V41,
                256,
                appending(block_rows(6, 100), 120),
                64,
                1.0,
                scale,
                94,
            )
            .with_theta(1.0e4)
            .with_sinks(95),
        ),
        (
            "half-split stored-key decode",
            true,
            Case::new(
                qwen,
                64,
                appending(decode_rows(5), 47),
                16,
                1.0,
                0.1767767,
                74,
            ),
        ),
    ]
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// The index-list source (`KS`, `selected_rows` over `selected`) and the
// trained key rounding (`KR`).

/// V4.1's compressed-attention layers: the window's rows and KS = 512
/// compressed rows a row (every seventh -1) of a 1000-row plane in slabs of
/// 256, which the picks cross, read as key and value in the same softmax;
/// at a decode step and over window prefill rows.
fn two_source_cases() -> Vec<(&'static str, bool, Case)> {
    let mut cases = v41_cases().into_iter();
    let (_, _, decode) = cases.next().unwrap();
    let (_, _, prefill) = cases.next().unwrap();
    vec![
        (
            "v41 two-source decode",
            true,
            decode.with_picks(512, 1000, 256, 94),
        ),
        (
            "v41 two-source window prefill",
            false,
            prefill.with_picks(512, 1000, 256, 95),
        ),
    ]
}

/// The two-source form at the interpreter's shapes: SMALL_V41 with 24 picks
/// a row of a 40-row plane in slabs of 16.
fn small_two_source_cases() -> Vec<(&'static str, bool, Case)> {
    vec![
        (
            "small v41 two-source decode",
            true,
            Case::new(SMALL_V41, 64, decode_rows(5), 16, 1.0, 0.125, 70)
                .with_sinks(80)
                .with_picks(24, 40, 16, 96),
        ),
        (
            "small v41 two-source window prefill",
            false,
            Case::new(SMALL_V41, 160, window_rows(20, 30, 8), 16, 1.0, 0.125, 71)
                .with_sinks(81)
                .with_picks(24, 40, 16, 97),
        ),
    ]
}

/// At V4.1's shapes the host model of the two-source form equals the F32
/// reference, which reads the picked compressed rows after the window's.
#[test]
fn two_source_host_model_matches_reference() {
    for (name, _, case) in two_source_cases() {
        let expected = case.expected();
        check(
            name,
            &(case.v41_reference(), expected.1.clone(), expected.2.clone()),
            &expected,
            &case,
        );
    }
}
/// V4.1's window-key rounding: E4M3 elements in runs of 32 with UE8M0
/// (power-of-two) scales, which leaves every rounded value at most three
/// explicit mantissa bits.
const KEY_ROUNDING: Rounding = rounding_model::WINDOW;

/// Whether every value of `keys` has at most three explicit mantissa bits
/// (an E4M3 code times a power of two), and some is nonzero: the BF16 keys
/// before rounding carry seven.
fn on_rounding_grid(keys: &[f32]) -> bool {
    keys.iter().all(|key| key.to_bits() & 0x000f_ffff == 0) && keys.iter().any(|key| *key != 0.0)
}

/// Rounded keys `actual` agree with `expected`: identical but for at most
/// one in 1024, which may sit one E4M3 step away (an F32 input on the other
/// side of a rounding boundary).
fn rounded_keys_agree(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: key count");
    let differing = actual
        .iter()
        .zip(expected)
        .filter(|(a, e)| a.to_bits() != e.to_bits())
        .inspect(|(a, e)| {
            assert!(
                (*a - *e).abs() <= 0.25 * a.abs().max(e.abs()),
                "{label}: rounded key {a} vs {e}"
            );
        })
        .count();
    assert!(
        differing * 1024 <= actual.len(),
        "{label}: {differing} of {} rounded keys differ",
        actual.len()
    );
}

/// The key-rounding form at the interpreter's shapes: every row appends.
fn small_key_rounding_cases() -> Vec<(&'static str, bool, Case)> {
    vec![
        (
            "small v41 rounded decode",
            true,
            Case::new(
                SMALL_V41,
                64,
                appending(decode_rows(5), 47),
                16,
                1.0,
                0.125,
                72,
            )
            .with_sinks(82)
            .with_key_rounding(KEY_ROUNDING),
        ),
        (
            "small v41 rounded window prefill",
            false,
            Case::new(SMALL_V41, 160, window_rows(20, 30, 8), 16, 1.0, 0.125, 73)
                .with_sinks(83)
                .with_key_rounding(KEY_ROUNDING),
        ),
        (
            "small v41 rounded bidirectional block",
            false,
            Case::new(
                SMALL_V41,
                160,
                appending(block_rows(6, 30), 60),
                16,
                1.0,
                0.125,
                75,
            )
            .with_sinks(85)
            .with_key_rounding(KEY_ROUNDING),
        ),
    ]
}
/// V4.1's compressed-attention layers whole: the window's keys rounded
/// (every row appends) and the index-list source.
fn v41_compressed_cases() -> Vec<(&'static str, bool, Case)> {
    let scale = 1.0 / (512f32).sqrt();
    vec![
        (
            "v41 compressed decode",
            true,
            Case::new(
                V41,
                320,
                appending(decode_rows(260), 302),
                128,
                1.0,
                scale,
                90,
            )
            .with_theta(1.0e4)
            .with_sinks(91)
            .with_picks(512, 1000, 256, 98)
            .with_key_rounding(KEY_ROUNDING),
        ),
        (
            "v41 compressed window prefill",
            false,
            Case::new(V41, 256, window_rows(24, 100, 128), 64, 1.0, scale, 92)
                .with_theta(1.0e4)
                .with_sinks(93)
                .with_picks(512, 1000, 256, 99)
                .with_key_rounding(KEY_ROUNDING),
        ),
    ]
}

#[test]
fn host_model_matches_portable_body() {
    for (name, _, case) in portable_cases().into_iter().chain(layout_cases()).chain(
        stored_key_cases()
            .into_iter()
            .filter(|(_, _, case)| case.form.w() <= 64),
    ) {
        check_host_model(name, &case);
    }
}
#[test]
fn family_matches_host_model() {
    for (name, _, case) in portable_cases()
        .into_iter()
        .chain(layout_cases())
        .chain(wide_cases())
        .chain(
            prefill_cases()
                .into_iter()
                .map(|(name, case)| (name, false, case)),
        )
    {
        let expected = case.expected();
        for device in devices() {
            check(name, &case.execute(&device), &expected, &case);
        }
    }
}
#[test]
fn stored_key_attention_equals_key_valued_planes() {
    for (name, _, case) in stored_key_cases() {
        let expected = case.expected();
        for d in devices() {
            let actual = case.execute(&d);
            check(name, &actual, &expected, &case);
            let (hk, hv) = case.append(&d);
            assert_eq!(bits(&hk), bits(&actual.1));
            assert!(hv.is_empty() && actual.2.is_empty());
            let twin = case.key_valued(case.prepared_keys(&actual.1));
            let (out, k, v) = twin.execute(&d);
            assert_eq!(bits(&out), bits(&actual.0), "{name}");
            assert_eq!(bits(&k), bits(&actual.1), "{name}");
            assert_eq!(bits(&v), bits(&actual.1), "{name}");
        }
    }
}
#[test]
fn two_source_host_model_matches_portable_body() {
    for (name, _, case) in small_two_source_cases() {
        check_host_model(name, &case);
    }
}
#[test]
fn two_source_picks_are_independent_of_the_block_bitmap() {
    let mut case = small_two_source_cases().remove(0).2;
    let base = case.clone();
    case.selection_words = 1;
    case.block_rows = case.history_rows + case.rows;
    case.selection = vec![0; case.rows];
    // Only the picked rows survive, including a row of all missing picks.
    case.selected_rows[..case.picks].fill(-1);
    let expected = case.expected();
    let n = case.form.w() * case.form.heads();
    assert!(expected.0[..n].iter().all(|x| *x == 0.0));
    assert!(expected.0[n..].iter().any(|x| *x != 0.0));
    check_host_model("picks only", &case);
    for d in devices() {
        check("picks only", &case.execute(&d), &expected, &case);
    }
    let mut empty = base;
    empty.selected_rows.fill(-1);
    let mut single = empty.clone();
    single.picks = 0;
    single.selected_rows.clear();
    single.selected.clear();
    for d in devices() {
        let empty_result = empty.execute(&d);
        let single_result = single.execute(&d);
        assert_eq!(bits(&empty_result.0), bits(&single_result.0));
        assert_eq!(empty_result.1, single_result.1);
    }
}
#[test]
fn two_source_and_window_match_reference() {
    for (name, _, case) in v41_cases().into_iter().chain(two_source_cases()) {
        let (_, hk, hv) = case.expected();
        let expected = (case.v41_reference(), hk, hv);
        for d in devices() {
            check(name, &case.execute(&d), &expected, &case);
        }
    }
    for (name, _, case) in small_two_source_cases() {
        let expected = case.expected();
        for d in devices() {
            check(name, &case.execute(&d), &expected, &case);
        }
    }
}
#[test]
fn key_rounding_matches_portable_body() {
    let mut moved = 0;
    for (name, _, case) in small_key_rounding_cases()
        .into_iter()
        .chain(v41_compressed_cases())
    {
        if case.form.w() <= 64 {
            check_host_model(name, &case);
        }
        let keys = case.prepared_keys(&case.expected().1);
        assert!(on_rounding_grid(&keys), "{name}");
        moved += case
            .unheld_keys()
            .iter()
            .zip(&keys)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        for d in devices() {
            let actual = case.execute(&d);
            let own = case.prepared_keys(&actual.1);
            rounded_keys_agree(name, &own, &keys);
            check(name, &actual, &case.expected_with(Some(&own)), &case);
            let (hk, hv) = case.append(&d);
            assert!(hv.is_empty());
            assert_eq!(bits(&hk), bits(&actual.1));
        }
    }
    assert!(moved > 0);
}
include!("attention_common/verify.rs");

impl Case {
    /// Rows `block` of this widest verify block launched alone as `rows`:
    /// each row's inputs, picks and coordinates are the widest block's same
    /// row's, and the history holds the rows the widest block appended
    /// (`history_key`, `history_value`).
    fn narrowed(
        &self,
        rows: Vec<Row>,
        block: std::ops::Range<usize>,
        history_key: &[f32],
        history_value: &[f32],
    ) -> Self {
        assert_eq!(self.rows, VERIFY_ROWS);
        let mut case = Self::new(
            self.form,
            self.history_rows,
            rows,
            self.slab_rows,
            1.0,
            self.scale,
            0,
        );
        let rows = |values: &[f32]| {
            let per = values.len() / VERIFY_ROWS;
            values[block.start * per..block.end * per].to_vec()
        };
        case.query = rows(&self.query);
        case.gate = rows(&self.gate);
        case.key = rows(&self.key);
        case.value = rows(&self.value);
        case.query_norm = self.query_norm.clone();
        case.key_norm = self.key_norm.clone();
        case.value_norm = self.value_norm.clone();
        case.sinks = self.sinks.clone();
        case.components = self.components.clone();
        case.frequencies = self.frequencies.clone();
        case.amplitudes = self.amplitudes.clone();
        case.history_key = history_key.to_vec();
        case.history_value = history_value.to_vec();
        case.epsilon = self.epsilon;
        case.picks = self.picks;
        case.selected_rows =
            self.selected_rows[block.start * self.picks..block.end * self.picks].to_vec();
        case.selected = self.selected.clone();
        case.selected_slab_rows = self.selected_slab_rows;
        case.key_rounding = self.key_rounding;
        case.selection = self.selection
            [block.start * self.selection_words..block.end * self.selection_words]
            .to_vec();
        case.selection_words = self.selection_words;
        case.block_rows = self.block_rows;
        case
    }
}

/// Rows `range` of a verify block of several sequences, one after another
/// (`sequences`: each its history spans and its number of rows): each
/// sequence's rows as `verify_rows` has them, its fresh keys the launch's
/// rows from its own first.
fn verify_sequences(
    sequences: &[(&[(i32, i32)], usize)],
    range: std::ops::Range<usize>,
) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut offset = 0;
    for &(spans, length) in sequences {
        let (lo, hi) = (range.start.max(offset), range.end.min(offset + length));
        if lo < hi {
            let first = rows.len() as i32;
            rows.extend(
                verify_rows(spans, lo - offset..hi - offset)
                    .into_iter()
                    .map(|mut row| {
                        row.fresh = (row.fresh.0 + first, row.fresh.1 + first);
                        row
                    }),
            );
        }
        offset += length;
    }
    rows
}

fn check_verify_widths(
    cases: &[(&str, bool, Case)],
    earlier: Option<&[(&str, bool, Case)]>,
    block_rows: &dyn Fn(std::ops::Range<usize>) -> Vec<Row>,
) {
    for device in devices() {
        for (index, (name, _, case)) in cases.iter().enumerate() {
            if let Some(previous) = earlier {
                let old = &previous[index].2;
                check(name, &old.execute(&device), &old.expected(), old);
            }
            let widest = case.execute(&device);
            let expected = if case.key_rounding.is_some() {
                case.expected_with(Some(&case.prepared_keys(&widest.1)))
            } else {
                case.expected()
            };
            check(name, &widest, &expected, case);
            let row = case.form.heads() * case.form.w();
            for block in verify_blocks() {
                let narrow = case.narrowed(
                    block_rows(block.clone()),
                    block.clone(),
                    &widest.1,
                    &widest.2,
                );
                let actual = narrow.execute(&device);
                let rows = (
                    expected.0[block.start * row..block.end * row].to_vec(),
                    expected.1.clone(),
                    expected.2.clone(),
                );
                check(name, &actual, &rows, &narrow);
            }
        }
    }
}
fn verify_cases(store: usize, rows: &dyn Fn() -> Vec<Row>) -> [(&'static str, bool, Case); 4] {
    verify_cases_over(store, 32, rows)
}

/// [`verify_cases`] over history slabs of `slab_rows` rows. The prefill
/// entry holds a span table of 16 bytes a visible span in shared memory, and
/// a row's visible spans are cut at slab edges, so a long history over small
/// slabs asks for more shared bytes than a device has.
fn verify_cases_over(
    store: usize,
    slab_rows: usize,
    rows: &dyn Fn() -> Vec<Row>,
) -> [(&'static str, bool, Case); 4] {
    let (picks, pooled) = (40, 96);
    let scale = 1.0 / (512f32).sqrt();
    [
        (
            "muse",
            true,
            Case::new(MUSE, store, rows(), slab_rows, 1.0, 0.125, 110),
        ),
        (
            "small v41",
            true,
            Case::new(SMALL_V41, store, rows(), slab_rows, 1.0, 0.125, 111)
                .with_theta(1.0e4)
                .with_sinks(112)
                .with_picks(picks, pooled, slab_rows, 113)
                .with_key_rounding(KEY_ROUNDING),
        ),
        (
            "v41",
            true,
            Case::new(V41, store, rows(), slab_rows, 1.0, scale, 114)
                .with_theta(1.0e4)
                .with_sinks(115)
                .with_picks(picks, pooled, slab_rows, 116)
                .with_key_rounding(KEY_ROUNDING),
        ),
        (
            "glm selected",
            false,
            Case::new(GLM, store, rows(), slab_rows, 1.0, scale, 117).with_unit_reads(8, 118),
        ),
    ]
}

/// A verify block's rows over one history attend it at every width
/// (`check_verify_widths`), at the histories that reach every path: 28 rows,
/// whose block rows' 29 to 36 keys straddle the 32-key tile edge, so a tile
/// holds history and fresh keys in a different split at each width and rows
/// on both sides of the edge; 60 and 70 rows, over 32-row slabs, whose 61
/// to 68 and 71 to 78 keys straddle the 64-key tile edge and a slab edge;
/// and 2100 rows, past every swept configuration's PARTS x SPAN keys (at
/// most 2048), so each partition holds several chunks. The 40 picks over a 96-row pick plane of
/// 32-row slabs fill one pick tile and part of a second, some of them -1.
#[test]
fn verify_rows_attend_their_history_at_every_width() {
    for history in [28, 60, 70, 2100] {
        let rows = || verify_rows(&[(0, history)], 0..VERIFY_ROWS);
        let cases = verify_cases(history as usize + VERIFY_ROWS, &rows);
        check_verify_widths(&cases, None, &|block| verify_rows(&[(0, history)], block));
    }
}

/// A shorter invocation after a longer one cannot consume stale partial results.
#[test]
fn a_shorter_history_does_not_read_a_longer_launchs_partitions() {
    let longer = 8400;
    let long_rows = || verify_rows(&[(0, longer)], 0..VERIFY_ROWS);
    let earlier = verify_cases_over(longer as usize + VERIFY_ROWS, 1024, &long_rows);
    for history in [200, 600] {
        let rows = || verify_rows(&[(0, history)], 0..VERIFY_ROWS);
        let cases = verify_cases_over(longer as usize + VERIFY_ROWS, 1024, &rows);
        check_verify_widths(&cases, Some(&earlier), &|block| {
            verify_rows(&[(0, history)], block)
        });
    }
}

/// A launch's tile holds rows of two sequences (three rows of one over 70
/// history rows, five of another over its own 40, so the 2- and 4-row tiles
/// each hold both) and each row attends its own sequence's history
/// (`check_verify_widths`).
#[test]
fn a_tile_of_two_sequences_attends_each_rows_own_history() {
    let (a, b): (&[(i32, i32)], &[(i32, i32)]) = (&[(0, 70)], &[(100, 140)]);
    let sequences = [(a, 3), (b, VERIFY_ROWS - 3)];
    let rows = || verify_sequences(&sequences, 0..VERIFY_ROWS);
    let cases = verify_cases(160, &rows);
    check_verify_widths(&cases, None, &|block| verify_sequences(&sequences, block));
}
const GLM: Form = Form {
    kv: 1,
    g: 64,
    p: 0,
    s: 512,
    interleaved: false,
    separate: 0,
    softplus: false,
    fresh: true,
    query_norm: false,
    norm: true,
    value_norm: false,
    rotary: Rotary::HALF_SPLIT_LEADING,
    stored_key: true,
};

/// The width of GLM's projected query heads and of each head's value (D).
const GLM_HEAD: usize = 256;

/// An absorbed layer's own inputs beside its history entries': the projected
/// query heads `[M, heads, D]` and the stored per-head latent projections,
/// `k_b` `[heads, latent, D]` (block h: W_UK_hᵀ, read by the absorption) and
/// `v_b` `[heads, D, latent]` (block h: W_UV_h, read by the grouped output).
/// The scores' spread (about 1.3) leaves tens of rows weighing in a softmax
/// over hundreds, and the values about unit size.
struct LatentHeads {
    queries: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl LatentHeads {
    fn new(case: &Case, seed: u64) -> Self {
        let (heads, latent) = (case.form.heads(), case.form.w());
        let mut noise = Noise(seed);
        let mut values = |count: usize, scale: f32| {
            (0..count)
                .map(|_| bf16(noise.next() * scale))
                .collect::<Vec<_>>()
        };
        Self {
            queries: values(case.rows * heads * GLM_HEAD, 2.0),
            k_b: values(heads * latent * GLM_HEAD, 0.05),
            v_b: values(heads * GLM_HEAD * latent, 0.05),
        }
    }
}

/// `y = W x` per group, F32 sums rounded to BF16 (`project_rows`' portable
/// body at A = Y = BF16): `source` `[rows, groups·inputs]`, `weight`
/// `[groups·outputs, inputs]`.
fn grouped_rows(
    source: &[f32],
    weight: &[f32],
    groups: usize,
    inputs: usize,
    outputs: usize,
) -> Vec<f32> {
    source
        .chunks(groups * inputs)
        .flat_map(|row| {
            (0..groups * outputs).map(move |out| {
                let group = out / outputs;
                let x = &row[group * inputs..][..inputs];
                bf16(
                    x.iter()
                        .zip(&weight[out * inputs..][..inputs])
                        .map(|(a, b)| a * b)
                        .sum::<f32>(),
                )
            })
        })
        .collect()
}

/// A native's grouped product `actual` on `backend` of BF16 `source` and
/// `weight` within the bound of its form ([`bound::Form::projection`]) of
/// [`grouped_rows`] over the same inputs: both sum the same K products in
/// F32, in their own orders, and round once to BF16.
fn check_grouped_rows(
    label: &str,
    actual: &[f32],
    source: &[f32],
    weight: &[f32],
    groups: usize,
    inputs: usize,
    outputs: usize,
) {
    let expected = grouped_rows(source, weight, groups, inputs, outputs);
    let form = bound::Form::F32;
    let bound = source
        .chunks(groups * inputs)
        .flat_map(|x| {
            (0..groups * outputs).map(move |out| {
                Products::of(
                    &x[(out / outputs) * inputs..][..inputs],
                    &weight[out * inputs..][..inputs],
                )
            })
        })
        .zip(&expected)
        .map(|(products, y)| form.rounded(&products, Float::Bf16, *y))
        .collect::<Vec<_>>();
    assert_within(label, actual, &expected, &bound);
}
fn native_grouped_rows(
    device: &Device,
    source: &[f32],
    weight: &[f32],
    groups: usize,
    inputs: usize,
    outputs: usize,
) -> Vec<f32> {
    let charges = seismic::Charges::tally(device);
    let rows = source.len() / (groups * inputs);

    use magnitude_kernels::entries::project_rows;
    let a = Element::bf16();
    let src = Tensor::from_host(
        &charges,
        a,
        &[rows as u64, groups as u64, inputs as u64],
        &run::bf_bytes(source),
    )
    .unwrap();
    let weights = Tensor::from_host(
        &charges,
        a,
        &[groups as u64, outputs as u64, inputs as u64],
        &run::bf_bytes(weight),
    )
    .unwrap();
    let mut out =
        Tensor::zeros(&charges, a, &[rows as u64, groups as u64, outputs as u64]).unwrap();
    let spec = project_rows::Spec {
        a,
        w: a,
        y: a,
        has_weight_scale: false,
        has_weight_bound: false,
        precision: PrecisionContract::Exact,
    };
    let kernel = device
        .prepare_kernel_with_regime::<project_rows::Entry>(&spec, evaluate::row_regime(rows))
        .unwrap();
    kernel
        .dispatch_in_place(&project_rows::Args {
            source: &src,
            weight: &weights,
            weight_scale: None,
            weight_bound: None,
            out: &mut out,
        })
        .unwrap();
    run::bf_values(&out.read_to_host().unwrap())
}
impl Case {
    /// The attention output as GLM-5.3-Flash's reference computes it
    /// (`glm5next.py`'s `attention`), in F32 from the case's inputs, written
    /// apart from the host model and without absorption: each fresh latent
    /// RMS(kv) * norm, rounded to bf16 and stored once (as every history row
    /// is, the history plane's rows too); each head's key k_h = W_UK_h c and
    /// value v_h = W_UV_h c expanded per row; softmax(q_h · k_h * scale) over
    /// the visible and fresh rows times the values, unrounded.
    fn glm_reference(&self, heads: &LatentHeads) -> Vec<f32> {
        let form = self.form;
        assert!(form.kv == 1 && form.p == 0 && form.norm && form.fresh && form.stored_key);
        let (g, w, d) = (form.g, form.w(), GLM_HEAD);
        let fresh = self.glm_fresh_latents();
        // Every head's k_h[e] = Σ_r c[r] k_b[h][r][e] and v_h[e] = Σ_r c[r]
        // v_b[h][e][r] of a latent c, `[heads, D]` each.
        let expand = |c: &[f32]| {
            let mut keys = vec![0.0f32; g * d];
            let mut values = vec![0.0f32; g * d];
            for head in 0..g {
                let key = &mut keys[head * d..][..d];
                for (r, x) in c.iter().enumerate() {
                    for (k, b) in key.iter_mut().zip(&heads.k_b[(head * w + r) * d..][..d]) {
                        *k += x * b;
                    }
                }
                for (e, v) in values[head * d..][..d].iter_mut().enumerate() {
                    *v = c
                        .iter()
                        .zip(&heads.v_b[(head * d + e) * w..][..w])
                        .map(|(x, b)| x * b)
                        .sum();
                }
            }
            (keys, values)
        };
        let history = (0..self.history_rows)
            .map(|token| expand(&self.history_key[token * w..][..w]))
            .collect::<Vec<_>>();
        let fresh = fresh.iter().map(|c| expand(c)).collect::<Vec<_>>();
        let mut out = vec![0.0; self.rows * g * d];
        for row in 0..self.rows {
            let mut expanded: Vec<&(Vec<f32>, Vec<f32>)> = Vec::new();
            for span in 0..self.spans {
                let (lo, hi) = (
                    self.visible[(row * self.spans + span) * 2],
                    self.visible[(row * self.spans + span) * 2 + 1],
                );
                expanded.extend((lo.max(0)..hi).map(|token| &history[token as usize]));
            }
            expanded.extend(
                (self.fresh[row * 2].max(0)..self.fresh[row * 2 + 1])
                    .map(|token| &fresh[token as usize]),
            );
            for head in 0..g {
                let q = &heads.queries[(row * g + head) * d..][..d];
                let scores = expanded
                    .iter()
                    .map(|(k, _)| {
                        q.iter()
                            .zip(&k[head * d..][..d])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * self.scale
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights = scores
                    .iter()
                    .map(|score| (score - maximum).exp())
                    .collect::<Vec<_>>();
                let denominator = weights.iter().sum::<f32>().max(1e-30);
                for e in 0..d {
                    out[(row * g + head) * d + e] = expanded
                        .iter()
                        .zip(&weights)
                        .map(|((_, v), weight)| weight * v[head * d + e])
                        .sum::<f32>()
                        / denominator;
                }
            }
        }
        out
    }

    /// The reference's fresh latents: RMS(kv) * norm in F32, rounded to bf16.
    fn glm_fresh_latents(&self) -> Vec<Vec<f32>> {
        let w = self.form.w();
        (0..self.rows)
            .map(|row| {
                let raw = &self.key[row * w..][..w];
                let rms = (raw.iter().map(|x| x * x).sum::<f32>() / w as f32 + self.epsilon).sqrt();
                raw.iter()
                    .zip(&self.key_norm)
                    .map(|(x, n)| bf16(x / rms * n))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Each output's bound of the host model's `host` against
    /// [`Self::glm_reference`], from the values the two routes compute
    /// (`queries`: the host's absorbed BF16 queries; `attended`: its published
    /// latent rows). Per row, head and visible latent `t`, with the host's
    /// softmax weights `p`, `V_t = v_b ℓ_t` and `A_t = Σ|v_b||ℓ_t|` (the
    /// reference's latent `ℓ_t`; the host's is `ℓ̂_t`):
    /// - scores: the host's differ from the exact `scale q'·ℓ_t` by
    ///   `scale (Δq'·ℓ_t + q̂'·(ℓ̂_t - ℓ_t))`, both evaluated from the actual
    ///   `Δq' = q̂' - k_bᵀq` and latents; the reference's F32 route (`k_b ℓ`, then
    ///   `q·k`) by at most `scale γ_{W+D} Σ_r (Σ_e |q_e||k_b,re|) |ℓ_r|`, its
    ///   scaling, shift and exp by `2^-24 (2|s| + |s - max|) + 2^-23`. Their sum
    ///   `S_t` bounds `|Δs_t|`;
    /// - softmax, to first order `Δp_t = p_t (Δs_t - Σ_j p_j Δs_j)`, moves
    ///   `Σ p_t V_t` by `Σ p_t Δs_t (V_t - y)`: at most `Σ p_t S_t |V_t - y|`;
    /// - values: the host's latents move it by `Σ p_t |v_b (ℓ̂_t - ℓ_t)|`; the
    ///   reference's expansion and weighted sum (F32) by `γ_W Σ p_t A_t` and
    ///   `γ_{2T+1} Σ p_t A_t` over its `T` latents;
    /// - the host's output: its published latent is within `2^-8/(1 - 2^-8)` of
    ///   its exact one, its F32 product within `γ_W`, both of `Σ|v_b||ℓ̂|`; its
    ///   own publication adds `2^-8 |ŷ| / (1 - 2^-8)`.
    /// The host model's own sums are F64, below every term here.
    fn glm_reference_bounds(
        &self,
        heads: &LatentHeads,
        queries: &[f32],
        attended: &[f32],
        host: &[f32],
    ) -> Vec<f32> {
        let (g, w, d) = (self.form.g, self.form.w(), GLM_HEAD);
        let (reference, scale) = (self.glm_fresh_latents(), f64::from(self.scale));
        let host_fresh = (0..self.rows)
            .map(|row| {
                self.prepare_rounded(
                    &self.key[row * w..][..w],
                    Some(&self.key_norm[..]),
                    true,
                    row,
                    self.rounding_scalars(),
                )
            })
            .collect::<Vec<_>>();
        // Every latent, the history's then the fresh rows', as (reference, host).
        let latents: Vec<(&[f32], &[f32])> = (0..self.history_rows)
            .map(|t| {
                (
                    &self.history_key[t * w..][..w],
                    &self.history_key[t * w..][..w],
                )
            })
            .chain(
                reference
                    .iter()
                    .zip(&host_fresh)
                    .map(|(r, h)| (&r[..], &h[..])),
            )
            .collect();
        // Per latent and output `head·D + e`: V, A and |v_b (ℓ̂ - ℓ)|.
        let expanded: Vec<Vec<[f64; 3]>> = latents
            .iter()
            .map(|(l, h)| {
                (0..g * d)
                    .map(|out| {
                        let v = &heads.v_b[out * w..][..w];
                        let [mut value, mut magnitude, mut departure] = [0.0f64; 3];
                        for c in 0..w {
                            let (x, y) = (f64::from(v[c]), f64::from(l[c]));
                            value += x * y;
                            magnitude += (x * y).abs();
                            departure += x * (f64::from(h[c]) - y);
                        }
                        [value, magnitude, departure.abs()]
                    })
                    .collect()
            })
            .collect();
        let mut bounds = vec![0.0f32; host.len()];
        for row in 0..self.rows {
            let mut entries = Vec::new();
            for span in 0..self.spans {
                let at = (row * self.spans + span) * 2;
                entries.extend((self.visible[at].max(0)..self.visible[at + 1]).map(|t| t as usize));
            }
            entries.extend(
                (self.fresh[row * 2].max(0)..self.fresh[row * 2 + 1])
                    .map(|t| self.history_rows + t as usize),
            );
            for head in 0..g {
                let at = row * g + head;
                let (q, absorbed) = (&heads.queries[at * d..][..d], &queries[at * w..][..w]);
                // The exact absorption k_bᵀq and Σ_e |q_e||k_b,re|, per latent column.
                let (exact, size): (Vec<f64>, Vec<f64>) = (0..w)
                    .map(|r| {
                        q.iter().zip(&heads.k_b[(head * w + r) * d..][..d]).fold(
                            (0.0, 0.0),
                            |(s, m), (a, b)| {
                                let x = f64::from(*a) * f64::from(*b);
                                (s + x, m + x.abs())
                            },
                        )
                    })
                    .unzip();
                let dot = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| f64::from(*x) * f64::from(*y))
                        .sum::<f64>()
                };
                let scores = entries
                    .iter()
                    .map(|&t| scale * dot(absorbed, latents[t].1))
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = scores
                    .iter()
                    .map(|s| (s - maximum).exp())
                    .collect::<Vec<_>>();
                let denominator = weights.iter().sum::<f64>().max(1e-30);
                let p = weights.iter().map(|x| x / denominator).collect::<Vec<_>>();
                let shifts = entries
                    .iter()
                    .zip(&scores)
                    .map(|(&t, &s)| {
                        let (l, h) = latents[t];
                        let (mut query, mut latent, mut route) = (0.0f64, 0.0f64, 0.0f64);
                        for r in 0..w {
                            query += (f64::from(absorbed[r]) - exact[r]) * f64::from(l[r]);
                            latent += f64::from(absorbed[r]) * (f64::from(h[r]) - f64::from(l[r]));
                            route += size[r] * f64::from(l[r]).abs();
                        }
                        scale * (query.abs() + latent.abs() + gamma(w + d) * route)
                            + 2f64.powi(-24) * (2.0 * s.abs() + (s - maximum).abs())
                            + 2f64.powi(-23)
                    })
                    .collect::<Vec<_>>();
                let published = &attended[at * w..][..w];
                for e in 0..d {
                    let out = head * d + e;
                    let y: f64 = entries
                        .iter()
                        .zip(&p)
                        .map(|(&t, p)| p * expanded[t][out][0])
                        .sum();
                    let attention: f64 = entries
                        .iter()
                        .zip(p.iter().zip(&shifts))
                        .map(|(&t, (p, shift))| {
                            let [value, magnitude, departure] = expanded[t][out];
                            p * (shift * (value - y).abs()
                                + departure
                                + (gamma(w) + gamma(2 * entries.len() + 1)) * magnitude)
                        })
                        .sum();
                    let products: f64 = heads.v_b[out * w..][..w]
                        .iter()
                        .zip(published)
                        .map(|(v, l)| (f64::from(*v) * f64::from(*l)).abs())
                        .sum();
                    let half = Float::Bf16.unit();
                    let output = products * (half / (1.0 - half) + gamma(w));
                    let rounding = half * f64::from(host[at * d + e]).abs() / (1.0 - half);
                    bounds[at * d + e] = (attention + output + rounding) as f32;
                }
            }
        }
        bounds
    }

    /// This case attending with `queries` (`[M, heads, W]`).
    fn with_queries(mut self, queries: Vec<f32>) -> Self {
        assert_eq!(queries.len(), self.query.len());
        self.query = queries;
        self
    }
}

/// GLM's shapes at a decode step (single and verification rows over a long
/// history, a row without a destination, a padding row) and over causal
/// prompt rows after a history, each with its layer's own inputs.
fn glm_cases() -> Vec<(&'static str, bool, Case, LatentHeads)> {
    let scale = 1.0 / (GLM_HEAD as f32).sqrt();
    [
        (
            "glm decode",
            true,
            Case::new(GLM, 320, decode_rows(260), 128, 1.0, scale, 120),
            121,
        ),
        (
            "glm prompt",
            false,
            Case::new(GLM, 256, window_rows(24, 100, 1 << 16), 64, 1.0, scale, 122),
            123,
        ),
    ]
    .into_iter()
    .map(|(name, decode, case, seed)| {
        let heads = LatentHeads::new(&case, seed);
        (name, decode, case, heads)
    })
    .collect()
}

/// The host model of the absorbed layer: the query heads absorbed through
/// `k_b` (`project_rows` over the heads), the portable body's attention over
/// the latent rows, and each head's attended latent through `v_b`: the
/// absorbed case, its published latent rows and its outputs.
fn glm_host_model(case: &Case, heads: &LatentHeads) -> (Case, Vec<f32>, Vec<f32>) {
    let (g, w, d) = (case.form.g, case.form.w(), GLM_HEAD);
    let absorbed = case
        .clone()
        .with_queries(grouped_rows(&heads.queries, &heads.k_b, g, d, w));
    let attended = absorbed.expected().0;
    let result = grouped_rows(&attended, &heads.v_b, g, w, d);
    (absorbed, attended, result)
}

/// The host model of the absorbed layer equals GLM's F32 reference with K
/// and V expanded, at GLM's shapes, each output within the bound its
/// roundings and the reference's F32 route give ([`Case::glm_reference_bounds`]),
/// and so stands for it below.
#[test]
fn glm_host_model_matches_reference() {
    for (name, _, case, heads) in glm_cases() {
        let (absorbed, attended, host) = glm_host_model(&case, &heads);
        let reference = case.glm_reference(&heads);
        let bounds = case.glm_reference_bounds(&heads, &absorbed.query, &attended, &host);
        let outside: Vec<String> = host
            .iter()
            .zip(&reference)
            .zip(&bounds)
            .enumerate()
            .filter(|(_, ((h, r), b))| (*h - *r).abs() > **b)
            .map(|(index, ((h, r), b))| format!("[{index}] {h} vs {r} (bound {b:.2e})"))
            .collect();
        let used = host
            .iter()
            .zip(&reference)
            .zip(&bounds)
            .map(|((h, r), b)| (h - r).abs() / b)
            .fold(0.0f32, f32::max);
        eprintln!("{name}: at most {used:.2} of the bound");
        assert!(
            outside.is_empty(),
            "{name}: {} outputs outside the bound: {}",
            outside.len(),
            outside[..outside.len().min(12)].join(", ")
        );
    }
}

#[test]
fn glm_natives_match_reference() {
    for (name, _, case, heads) in glm_cases() {
        let (g, w, d) = (case.form.g, case.form.w(), GLM_HEAD);
        for device in devices() {
            let queries = native_grouped_rows(&device, &heads.queries, &heads.k_b, g, d, w);
            check_grouped_rows(name, &queries, &heads.queries, &heads.k_b, g, d, w);
            let absorbed = case.clone().with_queries(queries);
            let actual = absorbed.execute(&device);
            check(name, &actual, &absorbed.expected(), &absorbed);
            let result = native_grouped_rows(&device, &actual.0, &heads.v_b, g, w, d);
            check_grouped_rows(name, &result, &actual.0, &heads.v_b, g, w, d);
        }
    }
}

#[test]
fn rounded_window_key_publication() {
    let (name, _, case) = small_key_rounding_cases().remove(0);
    check_host_model(name, &case);
    let (_, history, _) = case.input().portable();
    let keys = case.prepared_keys(&history);
    assert!(on_rounding_grid(&keys));
    assert_ne!(keys, case.unheld_keys());
    assert_eq!(case.input().portable_append(), (history, Vec::new()));
}

#[test]
fn raw_key_value_uses_unrotated_projection() {
    for value_norm in [false, true] {
        let form = Form { value_norm, ..VALUE_NORM };
        let mut case = Case::new(form, 48, decode_rows(5), 16, 1.0, 1.0, 15);
        case.value.clone_from(&case.key);
        let expected = case.input().portable();
        let host = case.expected();
        for (i, (actual, reference)) in expected.2.iter().zip(&host.2).enumerate() {
            assert_eq!(actual, reference, "value publication[{i}], norm={value_norm}");
        }
        check_host_model("projected copy of raw key", &case);
        let row = form.kv * form.w();
        let dst = case.destinations[0] as usize * row;
        assert_ne!(&expected.1[dst..][..row], &expected.2[dst..][..row]);
        assert_ne!(&case.history_value[dst..][..row], &expected.2[dst..][..row]);
        let mut raw = case.input();
        raw.value = &[];
        assert_eq!(raw.portable(), expected);
        assert_eq!(raw.portable_append(), (expected.1, expected.2));
    }
}

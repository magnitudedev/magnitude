//! Checked, generated bindings for the engine-owned numerical kernel catalog.
//!
//! The build script links `kernels` with `seismic-std`, checks the whole
//! source module once, and emits this typed surface.  Engine code uses these
//! entry modules exclusively; it never assembles compiler or runtime bindings.

#![allow(non_snake_case)]

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Pack `(gate_cap, up_cap)` into the `LB` static extent of `glu_limit` for
/// SITU activation (`activation = 3`): top 16 bits are `gate_cap` rounded to
/// nearest-even BF16, bottom 16 bits are `up_cap` rounded to nearest-even BF16.
/// Both caps must be positive and finite (and remain positive and finite after
/// BF16 rounding).
pub fn situ_limit_word(gate_cap: f32, up_cap: f32) -> u64 {
    fn f32_to_bf16_rne(value: f32, name: &str) -> u64 {
        assert!(
            value.is_finite() && value > 0.0,
            "{name} must be positive and finite, got {value}"
        );
        let bits = value.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb) >> 16;
        assert!(
            rounded > 0 && rounded < 0x7F80,
            "{name} {value} rounds out of positive finite BF16 range"
        );
        u64::from(rounded)
    }
    let g = f32_to_bf16_rne(gate_cap, "gate_cap");
    let u = f32_to_bf16_rne(up_cap, "up_cap");
    (g << 16) | u
}

/// Encode clamped ReLU² (`(cap · tanh(max(x, 0) / cap))²`) as the `activation`
/// code passed to `activate` (`functions.seismic`): upper 16 bits hold the
/// positive finite BF16 bit pattern of `cap`, lower 8 bits hold `4`.
pub fn clamped_relu2_code(cap_bf16: u16) -> i32 {
    assert!(
        cap_bf16 > 0 && cap_bf16 < 0x7F80,
        "clamped ReLU² cap must be positive finite BF16, got 0x{cap_bf16:04x}"
    );
    ((u32::from(cap_bf16) << 16) | 4) as i32
}

/// The threadgroups of a decode landing launch (`routed_land`) as the grid
/// word its route writes while it lands (`resolve`'s `land_groups`):
/// streaming_words.seismic's LAND_THREADGROUPS, which every backend's
/// declaration calls, where it binds staging records (`staged`, V > 0: the
/// bank places) or none (the host tier places).
pub fn land_groups(staged: bool) -> i32 {
    const fn word(staged: bool) -> i32 {
        let groups = constants::LAND_THREADGROUPS(staged as u64);
        assert!(groups <= i32::MAX as u64, "a grid word holds the landing groups");
        groups as i32
    }
    const GROUPS: [i32; 2] = [word(false), word(true)];
    GROUPS[staged as usize]
}

/// A decode step's words (`routed_step`'s `step` and `sequence`): the u64
/// `sequence` as its pair (STEP_LOW, STEP_HIGH), the rows of the step
/// that are front rows as STEP_FRONT's bits (bit r: row r), and STEP_ROWS = 0
/// (all class rows active).
pub fn step_words(sequence: u64, front: u32) -> [i32; constants::STEP_WORDS as usize] {
    step_words_for(sequence, front, 0)
}

/// A step's words (`routed_step`'s `step` and `sequence`) with an explicit
/// active-row count `active_rows` (STEP_ROWS: `1..=M` active rows, or `0` for
/// all `M` class rows active).
pub fn step_words_for(sequence: u64, front: u32, active_rows: u32) -> [i32; constants::STEP_WORDS as usize] {
    let mut words = [0; constants::STEP_WORDS as usize];
    words[constants::STEP_LOW as usize] = sequence as u32 as i32;
    words[constants::STEP_HIGH as usize] = (sequence >> 32) as u32 as i32;
    words[constants::STEP_FRONT as usize] = front as i32;
    words[constants::STEP_ROWS as usize] = active_rows as i32;
    words
}

/// Front row `row`'s field of a step's STEP_GUESSES word (`routed_step`;
/// a ring's RING_GUESSES, streaming_words.seismic's STEP_GUESS_BITS from
/// STEP_GUESS_SHIFT(row)): the kind word of the guess it ran on
/// (guess.seismic's GUESS_CHAINED, GUESS_HEAD), 0 for a row that is no
/// front row.
pub fn guess_kind(word: i32, row: usize) -> i32 {
    assert!(row < constants::VERIFY_ROWS as usize, "a front row is below VERIFY_ROWS");
    (word >> constants::STEP_GUESS_SHIFT(row as u64)) & ((1 << constants::STEP_GUESS_BITS) - 1)
}

/// The STEP_GUESSES word of front rows `rows`, each a (row, kind word) of a
/// front row and the kind of the guess it runs on: what `routed_step` writes
/// of them. Panics on a row at or past VERIFY_ROWS, row 0 (no front row
/// precedes its exact row), a duplicate row, or a word no guess kind's, which
/// no field holds.
pub fn step_guesses(rows: impl IntoIterator<Item = (usize, i32)>) -> i32 {
    rows.into_iter().fold(0, |word, (row, kind)| {
        assert!(row > 0 && row < constants::VERIFY_ROWS as usize, "front row {row} is past row 0 and below VERIFY_ROWS");
        assert!(
            [constants::GUESS_CHAINED, constants::GUESS_HEAD].contains(&(kind as u64)),
            "{kind} is no guess kind's word"
        );
        assert!(
            guess_kind(word, row) == 0,
            "front row {row} appears more than once in step_guesses"
        );
        word | kind << constants::STEP_GUESS_SHIFT(row as u64)
    })
}

/// The blocks of a list's whole launch grid (streaming_words.seismic's
/// LIST_BLOCKS, every backend's `routed_copy` bound): a copy within device
/// memory's, which its host writes as the grid's first word
/// (`routed_list_grid`). A copy over the link takes fewer.
pub const LIST_BLOCKS: u32 = {
    let blocks = constants::LIST_BLOCKS();
    assert!(blocks <= i32::MAX as u64, "a grid word holds a list's blocks");
    blocks as u32
};

/// The words of a decode step's sources `[SOURCE_ROWS, M, K]` (the
/// resolve's snapshot) of the choices (row-major, M K of them): each
/// choice's record for the GPU (`records`: a bank record, -2 - t for a tier
/// record read in place, -1 for none) and its tier record for the CPU
/// (`sites`, -1 for none).
pub fn source_words(records: &[i32], sites: &[i32]) -> Vec<i32> {
    assert_eq!(records.len(), sites.len(), "a source word for each choice of each row");
    let count = records.len();
    let mut words = vec![0; constants::SOURCE_ROWS as usize * count];
    words[constants::SOURCE_RECORD as usize * count..][..count].copy_from_slice(records);
    words[constants::SOURCE_SITE as usize * count..][..count].copy_from_slice(sites);
    words
}

// Each kind's payload begins at SLOT_PAYLOAD with its count (a scratch
// window's round-0 lane: SCRATCH_STAGED, then SCRATCH_FOLLOWED), and a
// scratch lane is SCRATCH_SLOT words: the slot's words and its payload, even.
const _: () = {
    assert!(constants::STEP_GUESS_SHIFT(constants::VERIFY_ROWS) <= 32, "a step's STEP_GUESSES word holds a kind field per front row");
    assert!(
        constants::GUESS_CHAINED < 1 << constants::STEP_GUESS_BITS && constants::GUESS_HEAD < 1 << constants::STEP_GUESS_BITS,
        "every guess kind's word fits a STEP_GUESSES field"
    );
    assert!(constants::SITE_COUNT == constants::SLOT_PAYLOAD, "a site request's count is its payload's first word");
    assert!(constants::FILE_COUNT == constants::SLOT_PAYLOAD, "a file request's count is its payload's first word");
    assert!(constants::SCRATCH_STAGED == constants::SLOT_PAYLOAD, "a scratch window's count is its payload's first word");
    assert!(constants::SCRATCH_FOLLOWED == constants::SCRATCH_STAGED + 1, "a scratch window's fill order follows its count");
    assert!(
        constants::LANDING_HEAD % 2 == 0 && constants::LANDING_ENTRIES == constants::LANDING_HEAD + 2,
        "a landing list's head is one u64 at an even word, its entries after it"
    );
    assert!(
        constants::LAND_WINDOW_AT == 4 * constants::LAND_GROUP_WORDS && constants::LAND_WINDOW_AT % 16 == 0,
        "a landing launch's window follows its group words, 16-byte aligned"
    );
    assert!(
        constants::SLOT_CACHE_LINE_WORDS > 0 && constants::SLOT_CACHE_LINE_WORDS % 2 == 0,
        "a slot cache line is a positive even word count"
    );
    assert!(
        (constants::SLOT_PAYLOAD + SCRATCH_PAYLOAD).next_multiple_of(constants::SLOT_CACHE_LINE_WORDS)
            == constants::SCRATCH_SLOT,
        "a scratch lane is SCRATCH_SLOT words"
    );
};

/// A scratch lane's payload: SCRATCH_STAGED and SCRATCH_FOLLOWED.
const SCRATCH_PAYLOAD: u64 = constants::SCRATCH_FOLLOWED + 1 - constants::SLOT_PAYLOAD;

/// The layout of one table of the exchange (streaming_words.seismic's
/// SLOT_*), the one statement of it the host and every graph read: `slots`
/// slots (step q's the slot q mod `slots`) of `lanes` lanes each, a lane
/// `width` i32 words, the table's rows its slots, `[slots, lanes width]`.
/// A lane's width is rounded to `SLOT_CACHE_LINE_WORDS` (32 words = 128 bytes)
/// by construction, so every lane and every step slot begins on a disjoint
/// cache line (and a whole u64) and adjacent lanes/slots never false-share
/// between CPU and GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotTable {
    slots: u64,
    lanes: u64,
    width: u64,
}

impl SlotTable {
    fn new(slots: u64, lanes: u64, payload: u64) -> Self {
        assert!(slots > 0 && lanes > 0, "a slot table of {slots} slots of {lanes} lanes");
        Self {
            slots,
            lanes,
            width: (constants::SLOT_PAYLOAD + payload).next_multiple_of(constants::SLOT_CACHE_LINE_WORDS),
        }
    }

    /// The site kind's table (`site[FLIGHT, R]`), its requests of at most
    /// `choices` entries: SITE_COUNT, then the entries.
    pub fn site(slots: u64, choices: u64) -> Self {
        Self::new(slots, 1, constants::SITE_ENTRY(choices) - constants::SLOT_PAYLOAD)
    }

    /// The file kind's table (`file[FLIGHT, FW]`) of `choices` choices:
    /// FILE_COUNT, then each choice's entry, its word and its record.
    pub fn file(slots: u64, choices: u64) -> Self {
        Self::new(slots, 1, constants::FILE_ENTRY(choices) - constants::SLOT_PAYLOAD)
    }

    /// The scratch kind's table (`scratch[FLIGHT, SCRATCH_SLOT LANES]`) of
    /// `rounds` round lanes across the windows (`P * RW`): the request's lane
    /// (SCRATCH_ASK), then each window's round lanes.
    pub fn scratch(slots: u64, rounds: u64) -> Self {
        Self::new(slots, constants::ROUND_LANE(rounds), SCRATCH_PAYLOAD)
    }

    /// Its slots, `FLIGHT`.
    pub fn slots(self) -> u64 {
        self.slots
    }

    /// A slot's lanes (`LANES` of the scratch table, 1 of the others).
    pub fn lanes(self) -> u64 {
        self.lanes
    }

    /// A lane's words: `R`, `FW` or SCRATCH_SLOT.
    pub fn width(self) -> u64 {
        self.width
    }

    /// The table's extents, `[slots, lanes width]`.
    pub fn extents(self) -> [u64; 2] {
        [self.slots, self.lanes * self.width]
    }

    /// Its words.
    pub fn words(self) -> u64 {
        self.slots * self.lanes * self.width
    }

    /// The first word of lane `lane` of step `step`'s slot.
    pub fn lane(self, step: u64, lane: u64) -> u64 {
        assert!(lane < self.lanes, "lane {lane} of {}", self.lanes);
        ((step % self.slots) * self.lanes + lane) * self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_guesses_packs_distinct_front_rows() {
        let chained = constants::GUESS_CHAINED as i32;
        let head = constants::GUESS_HEAD as i32;
        let word = step_guesses([(1, chained), (2, head)]);
        assert_eq!(guess_kind(word, 0), 0);
        assert_eq!(guess_kind(word, 1), chained);
        assert_eq!(guess_kind(word, 2), head);
    }

    #[test]
    #[should_panic(expected = "more than once")]
    fn step_guesses_panics_on_duplicate_row() {
        let chained = constants::GUESS_CHAINED as i32;
        let head = constants::GUESS_HEAD as i32;
        let _ = step_guesses([(1, chained), (1, head)]);
    }

    #[test]
    fn metal_routed_down_admissible_for_ds4_shape() {
        let bf16 = seismic::Element::bf16();
        let f32 = seismic::Element::f32();
        let i32 = seismic::Element::i32();
        let weight_formats = [
            ("iq2xxs", seismic::Element::stored("iq2xxs", seismic::Layout::Rows16).unwrap()),
            ("iq1m", seismic::Element::stored("iq1m", seismic::Layout::Rows16).unwrap()),
            ("iq2xs", seismic::Element::stored("iq2xs", seismic::Layout::Rows16).unwrap()),
            ("q4_0", seismic::Element::stored("q4g32s", seismic::Layout::Rows16).unwrap()),
            ("bf16", bf16),
        ];
        let (m, h, e, k, f, xs, tr) = (1u64, 5120u64, 4u64, 3u64, 2304u64, 0u64, 0u64);
        for (label, edw) in weight_formats {
            let mut graph = seismic::NativeGraphMetadata::new(seismic::BackendName::Metal);
            let base = graph.port(f32, &[m, h]).unwrap();
            let product = graph.port(bf16, &[m, k, f]).unwrap();
            let routes = graph.port(i32, &[m, k]).unwrap();
            let sources = graph.port(i32, &[xs, m, k]).unwrap();
            let weights = graph.port(f32, &[m, k]).unwrap();
            let expert_down = graph.port(edw, &[e, h, f]).unwrap();
            let tier_down = graph.port(edw, &[tr, h, f]).unwrap();
            let down_scale = graph.port(f32, &[0, 0]).unwrap();
            let policy = graph.port(i32, &[constants::POLICY_WORDS]).unwrap();
            graph
                .enqueue::<routed_down::Entry>(
                    &[("A", bf16), ("EDW", edw), ("R", f32)],
                    &[
                        ("M", m),
                        ("H", h),
                        ("E", e),
                        ("K", k),
                        ("F", f),
                        ("DS", 0),
                        ("DR", 0),
                        ("XS", xs),
                        ("TR", tr),
                    ],
                    routed_down::WorkflowArgs {
                        base: base.tensor().into(),
                        product: product.tensor().into(),
                        routes: routes.tensor().into(),
                        sources: sources.tensor().into(),
                        weights: weights.tensor().into(),
                        expert_down: expert_down.tensor().into(),
                        tier_down: tier_down.tensor().into(),
                        down_scale: down_scale.tensor().into(),
                        policy: policy.tensor().into(),
                    },
                )
                .unwrap_or_else(|error| {
                    panic!("routed_down Metal admissibility failed for {label} at H={h}, K={k}, F={f}: {error}")
                });
            graph.seal().unwrap_or_else(|error| {
                panic!("routed_down Metal graph seal failed for {label}: {error}")
            });
        }
    }

    #[test]
    fn attention_output_unrounded_partials_and_single_round_witness() {
        let devices = seismic_native_tests::devices(&[
            seismic::BackendName::Metal,
            seismic::BackendName::Cuda,
            seismic::BackendName::Vulkan,
            seismic::BackendName::Cpu,
        ]);
        assert!(!devices.is_empty(), "expected at least one device (CPU)");
        for device in devices {
            attention_output_unrounded_witness_on(&device);
        }
    }

    fn attention_output_unrounded_witness_on(device: &seismic::Device) {
        let charges = seismic::Charges::tally(device);
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();
        let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| {
                    let bits = v.to_bits();
                    let lsb = (bits >> 16) & 1;
                    let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16;
                    rounded.to_le_bytes()
                })
                .collect()
        };
        let round_bf16 = |v: f32| -> f32 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = (bits.wrapping_add(0x7FFF + lsb) >> 16) as u32;
            f32::from_bits(rounded << 16)
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let read_f32 = |t: &seismic::Tensor| -> Vec<f32> {
            t.read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        // D = 16, W = 32; full P = 1 has Q = 2 heads (K = 64), P = 2 splits Q = 1 per rank (K = 32).
        let (m, d, w) = (1u64, 16u64, 32u64);
        let run = |q: u64, hidden: &[f32], gated: &[f32], weight: &[f32], unrounded: i32| -> Vec<f32> {
            let entry = attention_output::native_entry_with(attention_output::Elements {
                OW: bf16,
                A: bf16,
            });
            let offered = entry.offered(device).unwrap().unwrap();
            let statics = offered.statics.iter().fold(
                seismic::NativeSpecialization::new(),
                |acc, name| {
                    let v = match name.as_str() {
                        "D" => d,
                        "SN" => 1,
                        "IN" => 0,
                        "Q" => q,
                        "W" => w,
                        "OS" | "OB" | "RHT" => 0,
                        other => panic!("unexpected static {other}"),
                    };
                    acc.with_static(name.clone(), v)
                },
            );
            let mut spec = offered.default_specialization(&statics).unwrap();
            if offered.params.iter().any(|p| p.name == "INT8") {
                spec = spec.with_param("INT8", 0);
            }
            let compiled = entry.prepare(device, &spec).unwrap();
            let hidden_t = seismic::Tensor::from_host(&charges, f32_el, &[m, d], &f32_bytes(hidden)).unwrap();
            let inject_t = seismic::Tensor::from_host(&charges, f32_el, &[m, 0], &[]).unwrap();
            let gated_t = seismic::Tensor::from_host(&charges, bf16, &[m, q, w], &to_bf16_bytes(gated)).unwrap();
            let weight_t = seismic::Tensor::from_host(&charges, bf16, &[d, q * w], &to_bf16_bytes(weight)).unwrap();
            let absent_t = seismic::Tensor::from_host(&charges, f32_el, &[0], &[]).unwrap();
            let rht_t = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[0, 0], &[]).unwrap();
            let out = compiled
                .call(
                    &charges,
                    attention_output::Args {
                        hidden: &hidden_t,
                        inject: &inject_t,
                        gated: &gated_t,
                        output_weight: &weight_t,
                        unrounded,
                        output_scale: &absent_t,
                        output_bound: &absent_t,
                        rht: &rht_t,
                    },
                )
                .unwrap()
                .value;
            read_f32(&out)
        };

        // Construct gated [1, 2, 32] (head 0 = rank 0, head 1 = rank 1) and weight [16, 64]:
        // - Channel 0: canceling large partials O_0 = +(10.0 + 2^-5 + 2^-10) = +10.0322265625,
        //   O_1 = -(10.0 + 2^-5) + 2^-10 = -10.0302734375.
        //   Exact F32 sum = +2^-9 = 0.001953125; BF16 partial sum = +10.0625 + (-10.0) = +0.0625 (~6e-2 error!).
        // - Channel 1: Astra's exact rounding witness:
        //   p0 = 1.0 + 2^-8, p1 = 2^-9, residual = 2^-10.
        //   Distinguishes per-rank rounding, missing final round, and rounding after residual!
        let mut gated_r0 = vec![0.0f32; w as usize];
        let mut gated_r1 = vec![0.0f32; w as usize];
        // Rank 0 inputs: [10.0, 2^-5, 2^-10, 1.0, 2^-8]
        gated_r0[0] = 10.0;
        gated_r0[1] = 2.0f32.powi(-5);
        gated_r0[2] = 2.0f32.powi(-10);
        gated_r0[3] = 1.0;
        gated_r0[4] = 2.0f32.powi(-8);
        // Rank 1 inputs: [-10.0, -2^-5, 2^-10, 2^-9]
        gated_r1[0] = -10.0;
        gated_r1[1] = -(2.0f32.powi(-5));
        gated_r1[2] = 2.0f32.powi(-10);
        gated_r1[3] = 2.0f32.powi(-9);

        let mut gated_full = Vec::with_capacity(2 * w as usize);
        gated_full.extend_from_slice(&gated_r0);
        gated_full.extend_from_slice(&gated_r1);

        let mut weight_r0 = vec![0.0f32; (d * w) as usize];
        let mut weight_r1 = vec![0.0f32; (d * w) as usize];
        // Channel 0: dot with indices 0, 1, 2
        weight_r0[0] = 1.0;
        weight_r0[1] = 1.0;
        weight_r0[2] = 1.0;
        weight_r1[0] = 1.0;
        weight_r1[1] = 1.0;
        weight_r1[2] = 1.0;
        // Channel 1: rank 0 dot with indices 3, 4 (-> 1 + 2^-8); rank 1 dot with index 3 (-> 2^-9)
        weight_r0[w as usize + 3] = 1.0;
        weight_r0[w as usize + 4] = 1.0;
        weight_r1[w as usize + 3] = 1.0;

        let mut weight_full = vec![0.0f32; (d * 2 * w) as usize];
        for row in 0..d as usize {
            let dst = row * (2 * w as usize);
            let src = row * (w as usize);
            weight_full[dst..dst + w as usize].copy_from_slice(&weight_r0[src..src + w as usize]);
            weight_full[dst + w as usize..dst + 2 * w as usize]
                .copy_from_slice(&weight_r1[src..src + w as usize]);
        }

        let mut residual = vec![0.0f32; d as usize];
        residual[1] = 2.0f32.powi(-10);
        let zeros = vec![0.0f32; d as usize];

        // 1. P = 1 (`unrounded = 0`): rounds scaled projection to BF16 before adding residual.
        let p1_out = run(2, &residual, &gated_full, &weight_full, 0);
        let expected_c0 = 2.0f32.powi(-9);
        let p0_w = 1.0f32 + 2.0f32.powi(-8);
        let p1_w = 2.0f32.powi(-9);
        let res_w = 2.0f32.powi(-10);
        let expected_c1 = res_w + round_bf16(p0_w + p1_w);
        assert_eq!(
            p1_out[0].to_bits(),
            expected_c0.to_bits(),
            "backend={:?} p1_out[0]={} ({:#x}) expected={} ({:#x}) p1_out[1]={} ({:#x}) expected_c1={} ({:#x})",
            device.backend(),
            p1_out[0],
            p1_out[0].to_bits(),
            expected_c0,
            expected_c0.to_bits(),
            p1_out[1],
            p1_out[1].to_bits(),
            expected_c1,
            expected_c1.to_bits(),
        );
        assert_eq!(p1_out[1].to_bits(), expected_c1.to_bits());

        // 2. Old buggy P = 2 (`unrounded = 0` per rank): exhibits ~6e-2 cancellation error on ch 0
        //    and wrong BF16 rounding on ch 1!
        let old_r0 = run(1, &zeros, &gated_r0, &weight_r0, 0);
        let old_r1 = run(1, &zeros, &gated_r1, &weight_r1, 0);
        let old_err_c0 = ((old_r0[0] + old_r1[0]) - expected_c0).abs();
        assert!(
            old_err_c0 > 5.0e-2,
            "expected ~6e-2 BF16 double-rounding cancellation error, got {old_err_c0}"
        );
        assert_ne!(
            (residual[1] + old_r0[1] + old_r1[1]).to_bits(),
            p1_out[1].to_bits(),
            "per-rank BF16 rounding must differ on the witness"
        );

        // 3. Fixed P = 2 (`unrounded = 1` per rank + one round_bf16 after F32 sum, before residual):
        let new_r0 = run(1, &zeros, &gated_r0, &weight_r0, 1);
        let new_r1 = run(1, &zeros, &gated_r1, &weight_r1, 1);
        let new_c0 = residual[0] + round_bf16(new_r0[0] + new_r1[0]);
        let new_c1 = residual[1] + round_bf16(new_r0[1] + new_r1[1]);
        assert!(
            (new_c0 - expected_c0).abs() < 1e-6,
            "unrounded F32 partials must cancel cleanly: got {new_c0} vs {expected_c0}"
        );
        assert_eq!(
            new_c0.to_bits(),
            p1_out[0].to_bits(),
            "P = 2 must match P = 1 bit-for-bit on canceling partials"
        );
        assert_eq!(
            new_c1.to_bits(),
            p1_out[1].to_bits(),
            "P = 2 must match P = 1 bit-for-bit on witness (p0=1+2^-8, p1=2^-9, residual=2^-10)"
        );
        // Verify witness also distinguishes missing final round and rounding after residual:
        assert_ne!(
            (residual[1] + (new_r0[1] + new_r1[1])).to_bits(),
            p1_out[1].to_bits(),
            "missing final round_bf16 must differ on the witness"
        );
        assert_ne!(
            round_bf16(residual[1] + new_r0[1] + new_r1[1]).to_bits(),
            p1_out[1].to_bits(),
            "rounding after residual must differ on the witness"
        );
    }

    /// Issue #676: every lane and every step slot in `ScratchTable`,
    /// `FileTable`, and `SiteTable` must begin on a disjoint 128-byte cache
    /// line (`SLOT_CACHE_LINE_WORDS = 32` i32 words) so concurrent CPU and GPU
    /// writes to adjacent lanes (e.g. `Round(0)` `SLOT_VIOLATED` vs `Round(1)`
    /// `SLOT_ANSWER`) or pipelined step slots never false-share.
    #[test]
    fn slot_tables_isolate_every_lane_to_disjoint_cache_lines() {
        const CACHE_LINE_BYTES: u64 = 128;
        let tables = [
            SlotTable::scratch(4, 64),
            SlotTable::file(4, 8),
            SlotTable::site(4, 8),
        ];
        for table in tables {
            assert_eq!(table.width() % constants::SLOT_CACHE_LINE_WORDS, 0);
            assert_eq!((table.width() * 4) % CACHE_LINE_BYTES, 0);
            let mut seen_lines = std::collections::HashSet::new();
            for slot in 0..table.slots() {
                for lane in 0..table.lanes() {
                    let base_bytes = table.lane(slot, lane) * 4;
                    assert_eq!(base_bytes % CACHE_LINE_BYTES, 0);
                    let first_line = base_bytes / CACHE_LINE_BYTES;
                    let last_line = (base_bytes + table.width() * 4 - 1) / CACHE_LINE_BYTES;
                    for line in first_line..=last_line {
                        assert!(
                            seen_lines.insert(line),
                            "slot {slot} lane {lane} shares cache line {line}"
                        );
                    }
                }
            }
        }
        // Explicitly verify the exact Issue #676 coordinates: step 2, Round(0)
        // `SLOT_VIOLATED` vs Round(1) `SLOT_ANSWER`.
        let scratch = SlotTable::scratch(4, 64);
        let r0_violated = (scratch.lane(2, constants::ROUND_LANE(0)) + constants::SLOT_VIOLATED) * 4;
        let r1_answer = (scratch.lane(2, constants::ROUND_LANE(1)) + constants::SLOT_ANSWER) * 4;
        assert_ne!(r0_violated / CACHE_LINE_BYTES, r1_answer / CACHE_LINE_BYTES);
        assert_ne!(r0_violated / 64, r1_answer / 64);
    }
}

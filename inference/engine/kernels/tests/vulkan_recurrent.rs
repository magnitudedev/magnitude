//! The Vulkan `gated_delta_step` / `gated_delta_chunk` against the same
//! cases, portable-body oracle and host model as the Metal tests (included
//! verbatim; their Metal tests skip without a Metal device). The step and the
//! chunk's row-sequential slots (at most 16 rows, zero stop) share their state
//! bits, and their gated bits beyond 8 rows (to 8 rows the step gates in the
//! GEMV staging's lane order); the chunk's scanned rows are held to the oracle
//! and host model, and no mapping changes their bits.

include!("recurrent_stages.rs");

/// Vulkan's step and chunk entries, for their bounds: the chunk is the
/// step's row-sequential arithmetic with the state on lanes, so the two
/// share a form.
const STEP: Native = Native::Step(BackendName::Vulkan);

fn chunk_native(mapping: ChunkMapping) -> Native {
    match mapping {
        ChunkMapping::Wy(_) => Native::ChunkWy(BackendName::Vulkan),
        ChunkMapping::Seq(_, _) => Native::Chunk(BackendName::Vulkan),
    }
}

fn vulkan() -> Option<Device> {
    seismic_native_tests::devices(&[BackendName::Vulkan]).into_iter().next()
}

#[test]
fn vulkan_slab_bank_crossing_matches_host_model() {
    let Some(device) = vulkan() else { return };
    let (_, case) = tape_cases().remove(0);
    let host = case.host();
    for reused in [false, true] {
        let step =
            case.vulkan_with_reused_slab(&device, Element::f32(), false, MAPPINGS[0], reused);
        check("vulkan slab tape step", &case, &step, &host, against_host(STEP));
        let chunk_map = *chunk_mappings(&device, case.geometry)
            .last()
            .expect("at least one chunk mapping");
        let chunk =
            case.vulkan_chunk_with_reused_slab(&device, Element::f32(), chunk_map, reused);
        check("vulkan slab tape chunk", &case, &chunk, &host, against_host(chunk_native(chunk_map)));
    }
}

/// The step's and the sequential chunk's (ROWS, WARPS) mappings.
const MAPPINGS: [(u64, u64); 4] = [(2, 4), (4, 4), (2, 8), (4, 8)];

/// A Vulkan chunk mapping: WY cooperative-matrix (`ROWS` in 32/64/128) or
/// row-sequential `(ROWS, WARPS)`.
#[derive(Clone, Copy, Debug)]
enum ChunkMapping {
    Wy(u64),
    Seq(u64, u64),
}

fn chunk_mappings(device: &Device, g: Geometry) -> Vec<ChunkMapping> {
    let wy: Vec<ChunkMapping> = [32u64, 64, 128]
        .into_iter()
        .filter(|&rows| rows <= g.width as u64 && g.width as u64 % rows == 0)
        .filter(|&rows| {
            let spec = NativeSpecialization::new()
                .with_static("NK", g.key_heads as u64)
                .with_static("NV", g.value_heads as u64)
                .with_static("W", g.width as u64)
                .with_static("C", g.convolution as u64)
                .with_param("WY", 1)
                .with_param("ROWS", rows)
                .with_param("WARPS", 4);
            match gated_delta_chunk::native_for_device_with(
                device,
                gated_delta_chunk::Elements {
                    A: Element::f32(),
                    RN: Element::f32(),
                },
                &spec,
            ) {
                Ok(_) => true,
                Err(err) if format!("{err:?}").contains("NativeSpecialization") => false,
                Err(err) => panic!(
                    "WY gated_delta_chunk failed to prepare for W={} NK={} NV={} ROWS={rows}: {err:?}",
                    g.width, g.key_heads, g.value_heads
                ),
            }
        })
        .map(ChunkMapping::Wy)
        .collect();
    if !wy.is_empty() {
        return wy;
    }
    MAPPINGS
        .into_iter()
        .filter(|&(rows, warps)| g.width as u64 % (rows * warps) == 0)
        .map(|(rows, warps)| ChunkMapping::Seq(rows, warps))
        .collect()
}

impl Case {
    fn vulkan(
        &self,
        device: &Device,
        activation: Element,
        chunk: bool,
        (rows, warps): (u64, u64),
    ) -> Outcome {
        self.vulkan_with_reused_slab(device, activation, chunk, (rows, warps), false)
    }

    fn vulkan_chunk(
        &self,
        device: &Device,
        activation: Element,
        mapping: ChunkMapping,
    ) -> Outcome {
        self.vulkan_chunk_with_reused_slab(device, activation, mapping, false)
    }

    fn vulkan_chunk_with_reused_slab(
        &self,
        device: &Device,
        activation: Element,
        mapping: ChunkMapping,
        reused: bool,
    ) -> Outcome {
        let specialization = match mapping {
            ChunkMapping::Wy(rows) => self
                .specialization(device, rows, true)
                .with_param("WY", 1)
                .with_param("WARPS", 4),
            ChunkMapping::Seq(rows, warps) => self
                .specialization(device, rows, true)
                .with_param("WY", 0)
                .with_param("WARPS", warps),
        };
        let mut t = self.tensors_with_reused_slab(device, activation, reused);
        let gated = t.run(device, self, activation, true, &specialization);
        Outcome {
            gated: read(&gated),
            window: read(&t.window),
            delta: read(&t.delta),
            tape: read(&t.tape),
        }
    }

    fn vulkan_with_reused_slab(
        &self,
        device: &Device,
        activation: Element,
        chunk: bool,
        (rows, warps): (u64, u64),
        reused: bool,
    ) -> Outcome {
        let specialization = self.specialization(device, rows, chunk).with_param("WARPS", warps);
        let mut t = self.tensors_with_reused_slab(device, activation, reused);
        let gated = t.run(device, self, activation, chunk, &specialization);
        Outcome {
            gated: read(&gated),
            window: read(&t.window),
            delta: read(&t.delta),
            tape: read(&t.tape),
        }
    }

    /// Every slot advances row-sequentially in the chunk entry too.
    fn sequential_in_chunk(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| slot.rows <= SEQUENTIAL_ROWS || slot.stop == 0)
    }
}

/// Whether `a` and `b` carry the same state and window bits and, with
/// `gated`, the same gated bits. The step gates a class of at most 8 rows in
/// the GEMV staging's lane order, the chunk in its stage order, so their
/// gated bits are compared only beyond 8 rows.
fn same_bits(a: &Outcome, b: &Outcome, gated: bool) -> bool {
    let equal = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
    (!gated || equal(&a.gated, &b.gated))
        && equal(&a.delta, &b.delta)
        && equal(&a.window, &b.window)
}

#[test]
fn vulkan_step_and_chunk_match_the_portable_body() {
    let Some(device) = vulkan() else { return };
    for (label, case) in small_cases() {
        if case.geometry.width % 32 != 0 {
            continue;
        }
        let oracle = case.oracle();
        let mut reference: Option<Outcome> = None;
        // One mapping per distinct kernel path: ROWS and WARPS never change result
        // bits (`vulkan_mapping_never_changes_bits_and_stop_equals_a_shorter_run`).
        for mapping in MAPPINGS
            .into_iter()
            .filter(|(rows, warps)| case.geometry.width as u64 % (rows * warps) == 0)
            .take(1)
        {
            let step = case.vulkan(&device, Element::f32(), false, mapping);
            check(
                &format!("{label}: vulkan step {mapping:?}"),
                &case,
                &step,
                &oracle,
                between(STEP, ORACLE),
            );
            for chunk_map in chunk_mappings(&device, case.geometry).into_iter().take(1) {
                let chunk = case.vulkan_chunk(&device, Element::f32(), chunk_map);
                check(
                    &format!("{label}: vulkan chunk {chunk_map:?}"),
                    &case,
                    &chunk,
                    &oracle,
                    between(chunk_native(chunk_map), ORACLE),
                );
                if case.sequential_in_chunk() {
                    assert!(
                        same_bits(&step, &chunk, case.rows > 8),
                        "{label}: vulkan chunk {chunk_map:?} differs from the step"
                    );
                }
                match &reference {
                    Some(reference) => {
                        assert!(
                            same_bits(reference, &chunk, true),
                            "{label}: vulkan chunk {chunk_map:?} changed result bits"
                        )
                    }
                    None => reference = Some(chunk),
                }
            }
        }
    }
}

/// To 8 rows the step gates over W / 8 lanes; at W = 96 that is 12, not a
/// power of two, so the butterfly must not fold lanes 12..15 (which read
/// lanes 0..3's columns) into the head's square sum.
#[test]
fn vulkan_step_gates_a_head_of_twelve_lanes() {
    let Some(device) = vulkan() else { return };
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
    let step = case.vulkan(&device, Element::f32(), false, MAPPINGS[0]);
    check("W = 96: vulkan step", &case, &step, &case.oracle(), between(STEP, ORACLE));
}

#[test]
fn vulkan_mapping_never_changes_bits_and_stop_equals_a_shorter_run() {
    let Some(device) = vulkan() else { return };
    let wide = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 128,
        decay_width: 1,
        convolution: 4,
        banks: 3,
        tape: 0,
    };
    let slot = |rows, stop| slot(rows, stop, 1, 2);
    let full = Case::new(wide, 6, vec![slot(6, 3)], false, 11);
    let reference = full.vulkan(&device, Element::f32(), false, MAPPINGS[0]);
    for mapping in MAPPINGS {
        let outcome = full.vulkan(&device, Element::f32(), false, mapping);
        assert!(
            same_bits(&reference, &outcome, true),
            "step {mapping:?} changed result bits"
        );
    }
    for chunk_map in chunk_mappings(&device, wide) {
        let outcome = full.vulkan_chunk(&device, Element::f32(), chunk_map);
        assert!(
            same_bits(&reference, &outcome, false),
            "chunk {chunk_map:?} changed result bits"
        );
    }
    let mut prefix = Case::new(wide, 6, vec![slot(6, 3)], false, 11);
    prefix.rows = 3;
    prefix.slots = vec![slot(3, 3)];
    prefix.projection.truncate(3 * wide.projection_width());
    let short = prefix.vulkan(&device, Element::f32(), false, MAPPINGS[0]);
    assert!(
        short
            .delta
            .iter()
            .zip(&reference.delta)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "stop-row state differs from the state of a shorter run"
    );
    assert!(
        short
            .window
            .iter()
            .zip(&reference.window)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "stop-row window differs from the window of a shorter run"
    );
}

const QWEN_4B: Geometry = Geometry {
    key_heads: 16,
    value_heads: 32,
    width: 128,
    decay_width: 1,
    convolution: 4,
    banks: 5,
    tape: 0,
};

#[test]
fn vulkan_real_4b_geometry_step_and_chunk_agree_with_the_host_model() {
    let Some(device) = vulkan() else { return };
    for (label, rows, slots) in [
        ("decode, one slot", 1, vec![slot(1, 1, 1, 3)]),
        (
            "verify, two slots",
            8,
            vec![slot(4, 2, 1, 3), slot(3, 3, 0, 4)],
        ),
        ("prefill 128", 128, vec![slot(128, 128, 1, 3)]),
        (
            "prefill 512, two slots",
            512,
            vec![slot(300, 211, 1, 3), slot(212, 212, 2, 4)],
        ),
    ] {
        let case = Case::new(QWEN_4B, rows, slots, false, 21).with_bf16_activations();
        let host = case.host();
        let step = case.vulkan(&device, Element::bf16(), false, MAPPINGS[0]);
        check(
            &format!("4B {label}: vulkan step"),
            &case,
            &step,
            &host,
            against_host(STEP),
        );
        let mut reference: Option<Outcome> = None;
        for mapping in chunk_mappings(&device, QWEN_4B) {
            let chunk = case.vulkan_chunk(&device, Element::bf16(), mapping);
            if case.sequential_in_chunk() {
                assert!(
                    same_bits(&step, &chunk, case.rows > 8),
                    "4B {label}: vulkan chunk {mapping:?} differs from the step"
                );
                continue;
            }
            check(
                &format!("4B {label}: vulkan chunk {mapping:?}"),
                &case,
                &chunk,
                &host,
                against_host(chunk_native(mapping)),
            );
            check(
                &format!("4B {label}: vulkan chunk {mapping:?} vs step"),
                &case,
                &chunk,
                &step,
                between(chunk_native(mapping), STEP),
            );
            match &reference {
                Some(reference) => {
                    assert!(
                        same_bits(reference, &chunk, true),
                        "4B {label}: vulkan chunk {mapping:?} changed result bits"
                    )
                }
                None => reference = Some(chunk),
            }
        }
    }
}

/// MTP verify: a slot of at most 16 rows gets the step's bits from the chunk
/// entry too, whatever its peers (here a 40-row slot on the scanned path).
#[test]
fn vulkan_chunk_short_slots_get_the_step_bits() {
    let Some(device) = vulkan() else { return };
    let geometry = Geometry {
        key_heads: 16,
        value_heads: 32,
        width: 128,
        decay_width: 1,
        convolution: 4,
        banks: 11,
        tape: 0,
    };
    let slots = vec![
        slot(4, 1, 1, 6),
        slot(SEQUENTIAL_ROWS, SEQUENTIAL_ROWS / 2, 2, 7),
        slot(40, 40, 3, 8),
        slot(1, 1, 4, 9),
        slot(7, 0, 5, 10),
    ];
    let case = Case::new(geometry, 70, slots, false, 31).with_bf16_activations();
    let step = case.vulkan(&device, Element::bf16(), false, MAPPINGS[0]);
    let host = case.host();
    let row_elements = geometry.value_heads * geometry.width;
    for mapping in chunk_mappings(&device, geometry) {
        let chunk = case.vulkan_chunk(&device, Element::bf16(), mapping);
        let mut first = 0;
        for s in &case.slots {
            let range = first * row_elements..(first + s.rows) * row_elements;
            first += s.rows;
            if s.rows > SEQUENTIAL_ROWS {
                continue;
            }
            let bank =
                s.following * geometry.delta_bank()..(s.following + 1) * geometry.delta_bank();
            assert!(
                step.gated[range.clone()]
                    .iter()
                    .zip(&chunk.gated[range])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && step.delta[bank.clone()]
                        .iter()
                        .zip(&chunk.delta[bank])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "chunk {mapping:?}: a {}-row slot differs from the step",
                s.rows
            );
        }
        check(
            &format!("4B verify mix: vulkan chunk {mapping:?}"),
            &case,
            &chunk,
            &host,
            against_host(chunk_native(mapping)),
        );
    }
}

#[test]
fn vulkan_tape_cases_match_the_portable_body() {
    let Some(device) = vulkan() else { return };
    for (label, case) in tape_cases() {
        let oracle = case.oracle();
        // One mapping per distinct kernel path: ROWS and WARPS never change result
        // bits (`vulkan_mapping_never_changes_bits_and_stop_equals_a_shorter_run`).
        for mapping in MAPPINGS
            .into_iter()
            .filter(|(rows, warps)| case.geometry.width as u64 % (rows * warps) == 0)
            .take(1)
        {
            let step = case.vulkan(&device, Element::f32(), false, mapping);
            check(
                &format!("{label}: vulkan step {mapping:?}"),
                &case,
                &step,
                &oracle,
                between(STEP, ORACLE),
            );
            for chunk_map in chunk_mappings(&device, case.geometry).into_iter().take(1) {
                let chunk = case.vulkan_chunk(&device, Element::f32(), chunk_map);
                check(
                    &format!("{label}: vulkan chunk {chunk_map:?}"),
                    &case,
                    &chunk,
                    &oracle,
                    between(chunk_native(chunk_map), ORACLE),
                );
                if case.sequential_in_chunk() {
                    assert!(
                        step.tape
                            .iter()
                            .zip(&chunk.tape)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{label}: vulkan chunk {chunk_map:?} records a different tape"
                    );
                }
            }
        }
    }
}

#[test]
fn vulkan_tape_versions_equal_runs_that_stopped_there() {
    let Some(device) = vulkan() else { return };
    let per_head = |case: Case| case.with_bf16_activations();
    for geometry in [SMALL, QWEN_4B] {
        tape_versions_equal_stopped_runs("vulkan step", geometry, &per_head, STEP, &|case| {
            case.vulkan(&device, Element::bf16(), false, MAPPINGS[0])
        });
        let chunk_map = *chunk_mappings(&device, geometry)
            .last()
            .expect("at least one chunk mapping");
        tape_versions_equal_stopped_runs(
            "vulkan chunk",
            geometry,
            &per_head,
            chunk_native(chunk_map),
            &|case| case.vulkan_chunk(&device, Element::bf16(), chunk_map),
        );
    }
}

/// The Vulkan entries for the per-channel checks: the step and the chunk (a
/// row-sequential scan with the step's arithmetic per row) are sequential F32
/// forms, every (ROWS, WARPS) mapping the width admits.
fn vulkan_per_channel_entries(device: &Device) -> PerChannelEntries<'_> {
    PerChannelEntries {
        backend: "vulkan",
        kind: BackendName::Vulkan,
        step: Box::new(move |case: &Case, activation| case.vulkan(device, activation, false, MAPPINGS[0])),
        chunks: MAPPINGS
            .into_iter()
            .take(1)
            .map(|mapping| {
                let run: Box<dyn Fn(&Case, Element) -> Outcome + '_> =
                    Box::new(move |case: &Case, activation| case.vulkan(device, activation, true, mapping));
                (format!("vulkan chunk {mapping:?}"), run)
            })
            .collect(),
    }
}

#[test]
fn vulkan_per_channel_decay_matches_the_portable_body() {
    let Some(device) = vulkan() else { return };
    per_channel_decay_matches_the_portable_body_on(&vulkan_per_channel_entries(&device));
}

#[test]
fn vulkan_kda_geometry_step_and_chunk_agree_with_the_host_model() {
    let Some(device) = vulkan() else { return };
    kda_geometry_step_and_chunk_agree_with_the_host_model_on(&vulkan_per_channel_entries(&device));
}

#[test]
fn vulkan_kda_prefill_then_decode_equals_decode_alone() {
    let Some(device) = vulkan() else { return };
    kda_prefill_then_decode_equals_decode_alone_on(&vulkan_per_channel_entries(&device));
}

/// Finite F32 state exceeding half range (`2^17 > 65504`) must not overflow
/// f16 split staging into `Inf * 0 = NaN`; the WY scan falls back cleanly to
/// exact F32 row-sequential advance, preserving exact `0.0` outputs and `2^17`
/// state on a 16-row WY slot with `q = k = v = 0` and unit decay.
#[test]
fn vulkan_wy_half_range_overflow_falls_back_cleanly() {
    let Some(device) = vulkan() else { return };
    let big = 131_072.0f32; // 2^17 > 65504
    let mut case = Case::new(SMALL, 16, vec![slot(16, 16, 1, 3)], false, 99);
    case.projection.fill(0.0);
    case.window.fill(0.0);
    case.rate.fill(0.0);
    case.time_bias.fill(0.0);
    case.delta.fill(0.0);
    let bank_len = SMALL.delta_bank();
    case.delta[bank_len..2 * bank_len].fill(big);
    for mapping in chunk_mappings(&device, SMALL) {
        let out = case.vulkan_chunk(&device, Element::f32(), mapping);
        assert!(
            out.gated.iter().all(|&x| x == 0.0 && !x.is_nan()),
            "mapping {mapping:?}: expected exact 0.0 outputs, got non-zero or NaN"
        );
        let dst = &out.delta[3 * bank_len..4 * bank_len];
        assert!(
            dst.iter().all(|&x| x.to_bits() == big.to_bits()),
            "mapping {mapping:?}: expected exact unchanged 2^17 state, got {:?}",
            dst.iter().find(|&&x| x.to_bits() != big.to_bits())
        );
    }
}

/// Successful first WY piece (`0..16`), half-range overflow in piece 2
/// (`16..32`), nonuniform pre-piece state, and post-stop tape (`32..36`):
/// verifies the shared-memory state handoff across both mid-slot fallback and
/// post-stop tape recording without NaN/Inf or storage-buffer reload races.
#[test]
fn vulkan_wy_mid_slot_overflow_with_post_stop_tape() {
    let Some(device) = vulkan() else { return };
    let geom = Geometry {
        tape: 4,
        ..SMALL
    };
    let mut case = Case::new(geom, 36, vec![slot(36, 32, 1, 3)], false, 107);
    // Inject a finite value exceeding half range into V at row 20 (piece 2) so
    // piece 1 (0..16) completes in WY on nonuniform state and piece 2 triggers
    // the local > 0 sequential fallback through stop (32) and tape (32..36).
    let pw = geom.projection_width();
    let v_col = (2 * geom.key_heads) * geom.width;
    case.projection[20 * pw + v_col] = 100_000.0;
    let host = case.host();
    for mapping in chunk_mappings(&device, geom) {
        let out = case.vulkan_chunk(&device, Element::f32(), mapping);
        let assert_close = |label: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(g.is_finite(), "mapping {mapping:?} {label}[{idx}] non-finite: {g}");
                let tol = 5e-3 * w.abs().max(1.0);
                assert!(
                    (g - w).abs() <= tol,
                    "mapping {mapping:?} {label}[{idx}]: got {g}, want {w} (diff {}, tol {tol})",
                    (g - w).abs()
                );
            }
        };
        assert_close("gated", &out.gated, &host.gated);
        let bank_len = geom.delta_bank();
        assert_close(
            "delta",
            &out.delta[3 * bank_len..4 * bank_len],
            &host.delta[3 * bank_len..4 * bank_len],
        );
        let tape_len = geom.tape_bank();
        assert_close(
            "tape",
            &out.tape[3 * tape_len..4 * tape_len],
            &host.tape[3 * tape_len..4 * tape_len],
        );
    }
}

/// `W = 96` (`RECURRENT_CPL = 3`, where lanes straddle 16-column WY tiles)
/// with nonuniform row/column-tagged initial state covering both post-stop
/// handoff and later-piece overflow fallback.
#[test]
fn vulkan_wy_w96_post_stop_and_mid_slot_fallback() {
    let Some(device) = vulkan() else { return };
    let geom = Geometry {
        key_heads: 2,
        value_heads: 4,
        width: 96,
        decay_width: 1,
        convolution: 4,
        banks: 6,
        tape: 4,
    };
    let tag_state = |case: &mut Case| {
        let bank_len = geom.delta_bank();
        let src = &mut case.delta[bank_len..2 * bank_len];
        for h in 0..geom.value_heads {
            for r in 0..geom.width {
                for c in 0..geom.width {
                    src[(h * geom.width + r) * geom.width + c] =
                        0.05 * (h as f32 + 1.0) + 0.003 * (r as f32) - 0.002 * (c as f32);
                }
            }
        }
    };

    // Case 1: W = 96 WY piece 1 (0..16) + post-stop sequential/tape handoff (16..20).
    let mut post_stop = Case::new(geom, 20, vec![slot(20, 16, 1, 3)], false, 113);
    tag_state(&mut post_stop);
    let post_host = post_stop.host();
    for mapping in chunk_mappings(&device, geom) {
        let out = post_stop.vulkan_chunk(&device, Element::f32(), mapping);
        check(
            &format!("W=96 post-stop {mapping:?}"),
            &post_stop,
            &out,
            &post_host,
            against_host(chunk_native(mapping)),
        );
    }

    // Case 2: W = 96 WY piece 1 (0..16) + overflow in piece 2 (16..32) + tape (32..36).
    let mut mid_ovf = Case::new(geom, 36, vec![slot(36, 32, 1, 3)], false, 119);
    tag_state(&mut mid_ovf);
    let pw = geom.projection_width();
    let v_col = (2 * geom.key_heads) * geom.width;
    mid_ovf.projection[20 * pw + v_col] = 100_000.0;
    let mid_host = mid_ovf.host();
    for mapping in chunk_mappings(&device, geom) {
        let out = mid_ovf.vulkan_chunk(&device, Element::f32(), mapping);
        let assert_close = |label: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(g.is_finite(), "W=96 mapping {mapping:?} {label}[{idx}] non-finite: {g}");
                let tol = 5e-3 * w.abs().max(1.0);
                assert!(
                    (g - w).abs() <= tol,
                    "W=96 mapping {mapping:?} {label}[{idx}]: got {g}, want {w} (diff {}, tol {tol})",
                    (g - w).abs()
                );
            }
        };
        assert_close("gated", &out.gated, &mid_host.gated);
        let bank_len = geom.delta_bank();
        assert_close(
            "delta",
            &out.delta[3 * bank_len..4 * bank_len],
            &mid_host.delta[3 * bank_len..4 * bank_len],
        );
        let tape_len = geom.tape_bank();
        assert_close(
            "tape",
            &out.tape[3 * tape_len..4 * tape_len],
            &mid_host.tape[3 * tape_len..4 * tape_len],
        );
    }
}

/// A synthetic Vulkan device with `matrix=1, wide_accumulators=1,
/// subgroup_width=32, max_group_threads=128` must resolve `gated_delta_chunk`
/// to `WY=0` (sequential), since `prepare` requires 256 threads; `>= 256`
/// resolves `WY=1`.
#[test]
fn vulkan_gated_delta_chunk_falls_back_to_sequential_below_256_threads() {
    use seismic::EntryContract;

    struct OverrideDevice {
        overrides: &'static [(&'static str, u64)],
    }

    impl seismic::device::DeviceValues for OverrideDevice {
        fn value(&self, name: &str) -> u64 {
            self.overrides
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| seismic::device::BackendFloor(BackendName::Vulkan).value(name))
        }

        fn measured(&self, name: &str) -> Option<u64> {
            seismic::device::BackendFloor(BackendName::Vulkan).measured(name)
        }
    }

    let elements = [("A", Element::bf16()), ("RN", Element::f32())];
    let dims = [
        ("M", 512u64),
        ("B", 1),
        ("S", 4),
        ("NK", 16),
        ("NV", 32),
        ("W", 128),
        ("C", 4),
        ("T", 0),
    ];
    for (label, max_threads, expected_wy) in [
        ("128-thread matrix device", 128u64, 0u64),
        ("256-thread matrix device", 256u64, 1u64),
    ] {
        let overrides: &[(&str, u64)] = if max_threads == 128 {
            &[
                ("matrix", 1),
                ("wide_accumulators", 1),
                ("subgroup_width", 32),
                ("max_group_threads", 128),
                ("shared_bytes_per_group", 65536),
            ]
        } else {
            &[
                ("matrix", 1),
                ("wide_accumulators", 1),
                ("subgroup_width", 32),
                ("max_group_threads", 256),
                ("shared_bytes_per_group", 65536),
            ]
        };
        let dev = OverrideDevice { overrides };
        let params = gated_delta_chunk::Entry::contract_default_params(
            BackendName::Vulkan,
            Some(&dev),
            &elements,
            &dims,
        )
        .unwrap_or_else(|e| panic!("{label}: contract_default_params failed: {e}"));
        let wy = params
            .iter()
            .find(|(k, _)| *k == "WY")
            .map(|(_, v)| *v)
            .expect("WY param resolved");
        assert_eq!(wy, expected_wy, "{label}: unexpected WY resolution");
    }
}

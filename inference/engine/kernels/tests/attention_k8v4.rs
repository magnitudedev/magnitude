//! Public K8/V4 encoding, publication, and attention consumption against
//! the independent group32 recipe and host attention equations.
#![allow(dead_code)]
mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "attention_common/run.rs"]
mod run;
use seismic::{BackendName, Device};
include!("attention_common/fixtures.rs");

include!("attention_common/affine.rs");
include!("attention_common/verify.rs");
/// Two affine groups per head vector, for the decode portable-body comparison.
const GROUPED: Geometry = Geometry {
    kv: 2,
    g: 2,
    p: 8,
    s: 48,
};

/// Flash Next's attention geometry: 12 query heads a kv head of 256 columns.
const SLICED: Geometry = Geometry {
    kv: 2,
    g: 12,
    p: 32,
    s: 192,
};

/// A case whose history is the affine encoding of its dense history.
struct Encoded {
    case: Case,
    planes: Planes,
}

impl Encoded {
    fn new(case: Case) -> Self {
        let planes = Planes::new(&case);
        Self { case, planes }
    }

    /// The host model: the dense host model over the decoded history, every
    /// fresh row read as its encoding decoded, and the planes after the
    /// rows' appends (encoded prepared keys and values).
    fn expected(&self) -> (Vec<f32>, Planes) {
        let geometry = self.case.geometry;
        let w = geometry.w();
        let mut decoded = self.case.clone();
        for vector in 0..self.case.history_rows * geometry.kv {
            let (key, value) = self.planes.decoded(geometry, vector);
            decoded.history_key[vector * w..][..w].copy_from_slice(&key);
            decoded.history_value[vector * w..][..w].copy_from_slice(&value);
        }
        let (gated, keys, values) = decoded.expected_holding(&|_, _| true, &|vector, key| {
            held(vector, if key { KEY_BITS } else { VALUE_BITS })
        });
        let mut planes = self.planes.clone();
        let (kw, vw) = (w * KEY_BITS as usize / 32, w * VALUE_BITS as usize / 32);
        let c = coefficient_elements(w);
        for &destination in &self.case.destinations {
            if destination < 0 {
                continue;
            }
            for head in 0..geometry.kv {
                let vector = destination as usize * geometry.kv + head;
                let (codes, coefficients) = encode(&keys[vector * w..][..w], KEY_BITS);
                planes.key_codes[vector * kw..][..kw].copy_from_slice(&codes);
                planes.key_coefficients[vector * c..][..c].copy_from_slice(&coefficients);
                let (codes, coefficients) = encode(&values[vector * w..][..w], VALUE_BITS);
                planes.value_codes[vector * vw..][..vw].copy_from_slice(&codes);
                planes.value_coefficients[vector * c..][..c].copy_from_slice(&coefficients);
            }
        }
        (gated, planes)
    }
}

/// One BF16 rounding step at the magnitude of `x` (2^-7 of its binade).
fn bf16_step(x: f32) -> f32 {
    f32::from_bits((x.abs().to_bits() & 0x7f80_0000).saturating_sub(7 << 23))
}

/// Gated outputs agree with the host model within bf16 publication plus
/// reduced-precision staging. Planes: vectors nothing appends to are
/// untouched; appended vectors decode within one code step of the host
/// model's encoding (the key may differ by one bf16 step from transcendental
/// rounding, which can move a code).
fn check(label: &str, encoded: &Encoded, obs: &run::Observed, expected: &(Vec<f32>, Planes)) {
    let case = &encoded.case;
    let geometry = case.geometry;
    let actual = run::bf_values(&obs.out);
    assert_eq!(actual.len(), expected.0.len(), "{label}: gated shape");
    let mut worst = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(&expected.0).enumerate() {
        let error = (a - e).abs();
        worst = worst.max(error);
        assert!(
            error <= 4.0e-3 + 1.6e-2 * e.abs(),
            "{label}: gated[{index}] (row {}, head {}, column {}) device {a} expected {e}",
            index / (geometry.kv * geometry.g * geometry.w()),
            index / geometry.w() % (geometry.kv * geometry.g),
            index % geometry.w()
        );
    }
    let planes = Planes::from_observed(obs);
    let appended = case
        .destinations
        .iter()
        .filter(|destination| **destination >= 0)
        .flat_map(|destination| {
            (0..geometry.kv).map(move |head| *destination as usize * geometry.kv + head)
        })
        .collect::<Vec<_>>();
    let w = geometry.w();
    for vector in 0..case.history_rows * geometry.kv {
        let (key, value) = planes.decoded(geometry, vector);
        let (expected_key, expected_value) = expected.1.decoded(geometry, vector);
        if appended.contains(&vector) {
            for column in 0..w {
                let step = |coefficients: &[u16]| {
                    f16_to_f32(coefficients[vector * coefficient_elements(w) + column / GROUP * 2])
                };
                let (key_step, value_step) = (
                    step(&expected.1.key_coefficients),
                    step(&expected.1.value_coefficients),
                );
                assert!(
                    (key[column] - expected_key[column]).abs()
                        <= 1.01 * key_step + 8.0e-3 * expected_key[column].abs().max(1.0),
                    "{label}: appended key vector {vector}[{column}] device {} expected {}",
                    key[column],
                    expected_key[column]
                );
                assert!(
                    (value[column] - expected_value[column]).abs() <= 1.01 * value_step,
                    "{label}: appended value vector {vector}[{column}] device {} expected {}",
                    value[column],
                    expected_value[column]
                );
            }
        } else {
            assert_eq!(
                (key, value),
                (expected_key, expected_value),
                "{label}: vector {vector} was not appended to"
            );
        }
    }
    eprintln!("{label}: max |gated error| {worst:.2e}");
}
const BOLT_DRAFT: Geometry = Geometry {
    kv: 2,
    g: 16,
    p: 32,
    s: 64,
};

const QWEN35B: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 32,
    s: 192,
};

/// Qwen3.5-122B-A10B attention: 2 kv heads of 16 query heads each.
const QWEN122B: Geometry = Geometry {
    kv: 2,
    g: 16,
    p: 32,
    s: 192,
};

const MINICPM5: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 64,
    s: 0,
};

const GEMMA26_SLIDING: Geometry = Geometry {
    kv: 8,
    g: 2,
    p: 128,
    s: 0,
};

/// Gemma 4 26B-A4B's full-attention layers: 2 kv heads of 8 query heads,
/// W = 512.
const GEMMA26_FULL: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 256,
    s: 0,
};

/// Gemma 4 E4B's full-attention layers: 2 kv heads of 4 query heads,
/// W = 512.
const GEMMA_E4B_FULL: Geometry = Geometry {
    kv: 2,
    g: 4,
    p: 256,
    s: 0,
};

fn scattered_history(geometry: Geometry) -> (Encoded, Encoded, usize) {
    const SLAB: i32 = 768;
    let (first, second) = ((5 * SLAB + 300, 6 * SLAB), (2 * SLAB, 2 * SLAB + 200));
    let fork = [
        (5 * SLAB + 300, 5 * SLAB + 556),
        (11 * SLAB + 512, 11 * SLAB + 700),
        (9 * SLAB, 9 * SLAB + 100),
    ];
    let rows = (0..48)
        .map(|row| match row {
            0..=23 => Row {
                spans: vec![first, second],
                fresh: (0, row + 1),
                destination: second.1 + row,
                position: 668 + row,
            },
            24..=43 => Row {
                spans: fork.to_vec(),
                fresh: (24, row + 1),
                destination: if row % 7 == 3 {
                    -1
                } else {
                    fork[2].1 + row - 24
                },
                position: 544 + row - 24,
            },
            _ => Row {
                spans: vec![],
                fresh: (0, 0),
                destination: -1,
                position: 0,
            },
        })
        .collect::<Vec<_>>();
    let scattered = Case::new(geometry, 16 * SLAB as usize, 3, &rows, 31);
    // Slabs 2, 5, 9 and 11 become slabs 0 to 3.
    let moved = |row: i32| match row / SLAB {
        2 => row - 2 * SLAB,
        5 => row - 4 * SLAB,
        9 => row - 7 * SLAB,
        11 => row - 8 * SLAB,
        _ => panic!("row {row} is in no used slab"),
    };
    let mut compact = scattered.clone();
    compact.history_rows = 4 * SLAB as usize;
    let vector = geometry.kv * geometry.w();
    let slabs = |plane: &[f32]| {
        [2, 5, 9, 11]
            .into_iter()
            .flat_map(|slab| {
                plane[slab * SLAB as usize * vector..][..SLAB as usize * vector].to_vec()
            })
            .collect::<Vec<_>>()
    };
    compact.history_key = slabs(&scattered.history_key);
    compact.history_value = slabs(&scattered.history_value);
    for span in compact.visible.chunks_exact_mut(2) {
        if span[1] > span[0] {
            (span[0], span[1]) = (moved(span[0]), moved(span[1] - 1) + 1);
        }
    }
    for destination in &mut compact.destinations {
        if *destination >= 0 {
            *destination = moved(*destination);
        }
    }
    (
        Encoded::new(scattered),
        Encoded::new(compact),
        SLAB as usize,
    )
}

impl Encoded {
    fn execute(&self, d: &Device, slab: usize, append_only: bool, reuse: bool) -> run::Observed {
        let input = self.case.input(slab);
        input.dispatch(
            d,
            input.regime(),
            append_only,
            &self.planes.planes(input.width()),
            reuse,
        )
    }
    fn compare(&self, slab: usize, reuse: bool) {
        let expected = self.expected();
        for d in devices() {
            let obs = self.execute(&d, slab, false, reuse);
            check("affine", self, &obs, &expected);
            let append = self.execute(&d, slab, true, reuse);
            assert_eq!(
                obs.history, append.history,
                "standalone and fused publication must be bit-identical"
            );
        }
    }
}
#[test]
fn decode_and_prefill_match_decoded_oracle() {
    for case in [
        Case::new(GROUPED, 64, 2, &decode_rows(5), 11),
        Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 23),
        Case::new(GROUPED, 64, 2, &decode_rows(5), 81).with_sinks(82),
        Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 83).with_sinks(84),
        Case::new(BOLT_DRAFT, 400, 2, &prefill_rows(20, 300), 43).with_sinks(43),
    ] {
        Encoded::new(case).compare(32, false);
    }
}
#[test]
fn wide_grouped_heads_match_host_model() {
    for f in [
        QWEN,
        QWEN35B,
        QWEN122B,
        SLICED,
        MINICPM5,
        GEMMA26_SLIDING,
        GEMMA26_FULL,
        GEMMA_E4B_FULL,
    ] {
        Encoded::new(Case::new(f, 4160, 2, &decode_rows(4096), 13)).compare(128, false);
        Encoded::new(Case::new(f, 4224, 2, &prefill_rows(24, 4096), 41)).compare(128, false);
    }
}
#[test]
fn decode_partition_tail_matches_reference() {
    for n in [
        1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
    ] {
        Encoded::new(Case::new(
            GROUPED,
            n + 1,
            1,
            &speculative_rows(1, n as i32),
            97,
        ))
        .compare(32, false);
    }
}
#[test]
fn scattered_and_compact_history_produce_identical_output() {
    let (scatter, compact, slab) = scattered_history(GROUPED);
    let expected = scatter.expected();
    for d in devices() {
        let x = scatter.execute(&d, slab, false, false);
        check("scattered", &scatter, &x, &expected);
        let y = compact.execute(&d, slab, false, false);
        check("compact", &compact, &y, &compact.expected());
        assert_eq!(x.out, y.out);
    }
}
#[test]
fn decode_reads_and_writes_across_affine_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 32), (32, 48), (64, 80)],
            fresh: (0, 1),
            destination: 81,
            position: 80,
        },
        Row {
            spans: vec![(16, 32), (48, 64), (64, 80)],
            fresh: (1, 2),
            destination: 82,
            position: 80,
        },
    ];
    let encoded = Encoded::new(Case::new(GROUPED, 96, 3, &rows, 73));

    for reuse in [true, false] {
        encoded.compare(32, reuse);
    }
}
#[test]
fn decode_reads_spans_crossing_affine_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 200)],
            fresh: (0, 1),
            destination: 200,
            position: 200,
        },
        Row {
            spans: vec![(7, 150), (170, 199)],
            fresh: (1, 2),
            destination: 201,
            position: 199,
        },
    ];
    let encoded = Encoded::new(Case::new(GROUPED, 224, 2, &rows, 79));

    for reuse in [true, false] {
        encoded.compare(32, reuse);
    }
}
fn scattered_selected_runs(geometry: Geometry, shared: bool) {
    let mut scattered = (0..70)
        .map(|block| (8 * block, 8 * block + 4))
        .collect::<Vec<_>>();
    scattered.extend([(560, 573), (0, 0), (0, 0), (0, 0)]);
    let mut mixed = vec![(3, 9), (0, 0), (30, 34)];
    mixed.extend((0..40).map(|block| (40 + 12 * block, 44 + 12 * block)));
    mixed.extend([(0, 0)].repeat(scattered.len() - mixed.len() - 1));
    mixed.push((540, 572));
    let rows = [
        Row {
            spans: scattered.clone(),
            fresh: (0, 1),
            destination: 573,
            position: 573,
        },
        Row {
            spans: if shared { scattered.clone() } else { mixed },
            fresh: if shared { (0, 2) } else { (1, 2) },
            destination: 574,
            position: if shared { 574 } else { 572 },
        },
    ];
    let spans = rows[0].spans.len();
    let encoded = Encoded::new(Case::new(geometry, 608, spans, &rows, 83));

    encoded.compare(32, true);
}
#[test]
fn decode_reads_shared_and_mixed_scattered_runs() {
    for shared in [true, false] {
        scattered_selected_runs(GROUPED, shared);
        scattered_selected_runs(SLICED, shared);
    }
}
#[test]
fn verify_rows_attend_every_causal_prefix() {
    for hist in [28, 60, 70, 2100] {
        let f = GROUPED;
        let t = hist + VERIFY_ROWS;
        let widest = Encoded::new(Case::new(
            f,
            t,
            1,
            &verify_rows(&[(0, hist as i32)], 0..VERIFY_ROWS),
            89,
        ));
        let expected = widest.expected();
        for d in devices() {
            let full = widest.execute(&d, 32, false, false);
            check("full", &widest, &full, &expected);
            for block in verify_blocks() {
                let mut part =
                    Case::new(f, t, 1, &verify_rows(&[(0, hist as i32)], block.clone()), 0);
                let slice = |v: &[f32]| {
                    let size = v.len() / VERIFY_ROWS;
                    v[block.start * size..block.end * size].to_vec()
                };
                part.query_gate = slice(&widest.case.query_gate);
                part.key = slice(&widest.case.key);
                part.value = slice(&widest.case.value);
                let narrowed = Encoded {
                    case: part,
                    planes: Planes::from_observed(&full),
                };
                let observed = narrowed.execute(&d, 32, false, false);
                check(
                    "narrowed",
                    &narrowed,
                    &observed,
                    &(slice(&expected.0), expected.1.clone()),
                );
                assert_eq!(
                    full.history, observed.history,
                    "published bytes at {block:?}"
                );
            }
        }
    }
}
/// Constituent codec audit: no normalization/rotary error can mask packed
/// codes or affine coefficients, and one visible key returns its value.
#[test]
fn codec_group32_storage_and_single_history_value_match_independent_recipe() {
    for device in seismic_native_tests::every_device() {
        let geometry = Geometry {
            kv: 1,
            g: 16,
            p: 0,
            s: 512,
        };
        let w = geometry.w();
        let rows = [Row {
            spans: vec![(0, 1)],
            fresh: (0, 0),
            destination: 0,
            position: 1,
        }];
        let mut encoded = Encoded::new(Case::new(geometry, 1, 1, &rows, 734));
        let values: Vec<_> = (0..w)
            .map(|i| {
                bf16(match (i / 32) % 4 {
                    0 => -1.5,
                    1 => -2.0 + (i % 32) as f32 * 0.125,
                    2 => {
                        if i % 32 == 31 {
                            8.0
                        } else {
                            ((i % 5) as f32 - 2.0) * 0.015625
                        }
                    }
                    _ => 0.000001 * (1 + i % 32) as f32,
                })
            })
            .collect();
        encoded.case.key = values.iter().rev().copied().collect();
        encoded.case.value = values.clone();

        let mut input = encoded.case.input(1);
        input.qn = &[];
        input.kn = &[];
        let o = input.dispatch(
            &device,
            input.regime(),
            true,
            &encoded.planes.planes(w),
            false,
        );
        let actual = Planes::from_observed(&o);
        let (key_codes, key_coefficients) = encode(&encoded.case.key, 8);
        let (value_codes, value_coefficients) = encode(&values, 4);
        assert_eq!(
            actual,
            Planes {
                key_codes,
                key_coefficients,
                value_codes: value_codes.clone(),
                value_coefficients: value_coefficients.clone()
            },
            "{:?}: packed codec differs from independent group32 recipe",
            device.backend()
        );
        let decoded = decode(&value_codes, &value_coefficients, 4, w);

        let q = vec![0.; geometry.g * w];
        input.q = &q;
        input.i = 0;
        input.key = &[];
        input.value = &[];
        input.destinations = &[-1];
        let held_planes = actual.planes(w);
        let result = input.dispatch(&device, input.regime(), false, &held_planes, false);
        assert_eq!(
            o.history, result.history,
            "history-only read modified packed planes"
        );
        let attended = run::bf_values(&result.out);
        assert_eq!(attended.len(), geometry.g * w);
        let mut maximum = 0.0f32;
        for (i, value) in attended.iter().enumerate() {
            let expected = bf16(decoded[i % w]);
            maximum = maximum.max((value - expected).abs());
            assert_eq!(
                *value,
                expected,
                "{:?}: one-history value head {} column {}",
                device.backend(),
                i / w,
                i % w
            );
        }
        let mse = values
            .iter()
            .zip(&decoded)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / w as f32;
        eprintln!(
            "{:?} exact affine codes/coefficients; one-history max error {maximum}; constituent V4 RMS {}",
            device.backend(),
            mse.sqrt()
        );
    }
}
/// Actual Gemma raw projections, with a separately produced same-input
/// normalization/rotary reference. Kept opt-in because the model fixture is
/// an independent campaign artifact, not a kernel package dependency.
#[test]
#[ignore = "requires MAGNITUDE_GEMMA_PUBLICATION_FIXTURE independent model artifact"]
fn actual_gemma_dense_and_affine_publication_share_prepared_values() {
    let path = std::env::var("MAGNITUDE_GEMMA_PUBLICATION_FIXTURE")
        .expect("explicit independent fixture path");
    let bytes = std::fs::read(path).unwrap();
    let mut cursor = 0;
    let word = |cursor: &mut usize| {
        let value = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        *cursor += 4;
        value
    };
    let floats = |cursor: &mut usize, count: usize| {
        let values = bytes[*cursor..*cursor + count * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        *cursor += count * 4;
        values
    };
    let cases = word(&mut cursor);
    let mut publications_match = true;
    assert!(
        cases >= 2,
        "owned sliding and full source fixtures required"
    );
    for _ in 0..cases {
        let (m, kv, w, p, layer) = (
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor) as usize,
            word(&mut cursor),
        );
        let epsilon = f32::from_bits(word(&mut cursor));
        let norm = floats(&mut cursor, w);
        let frequencies = floats(&mut cursor, p);
        let raw_key = floats(&mut cursor, m * kv * w);
        let raw_value = floats(&mut cursor, m * kv * w);
        let expected_key = floats(&mut cursor, m * kv * w);
        let expected_value = floats(&mut cursor, m * kv * w);
        let geometry = Geometry {
            kv,
            g: 1,
            p,
            s: w - 2 * p,
        };
        let rows = (0..m)
            .map(|i| Row {
                spans: vec![],
                fresh: (0, 0),
                destination: i as i32,
                position: i as i32,
            })
            .collect::<Vec<_>>();
        for device in seismic_native_tests::every_device() {
            let mut case = Case::new(geometry, m, 1, &rows, 8107);
            case.key = raw_key.clone();
            case.value = raw_value.clone();
            case.key_norm = norm.clone();
            case.components = vec![0; p];
            case.frequencies = frequencies.clone();
            case.epsilon = epsilon;

            let ones = vec![1.; w];
            let mut input = case.input(m);
            input.vn = &ones;
            let (_, dense_k, dense_v) = input.dense(&device, input.regime(), true, false).dense();
            let affine = input.dispatch(
                &device,
                input.regime(),
                true,
                &Planes::new(&case).planes(w),
                false,
            );
            let actual = Planes::from_observed(&affine);
            // Feed each row through the same standalone and fused entry in order,
            // carrying the exact packed planes forward.
            for append_only in [true, false] {
                let mut planes = Planes::new(&case);
                for row in 0..m {
                    let mut one = Case::new(
                        geometry,
                        m,
                        1,
                        &[Row {
                            spans: vec![],
                            fresh: (0, 1),
                            destination: row as i32,
                            position: row as i32,
                        }],
                        1,
                    );
                    one.key = case.key[row * kv * w..(row + 1) * kv * w].to_vec();
                    one.value = case.value[row * kv * w..(row + 1) * kv * w].to_vec();
                    one.key_norm = norm.clone();
                    one.components = vec![0; p];
                    one.frequencies = frequencies.clone();
                    one.epsilon = epsilon;
                    let mut step = one.input(m);
                    step.vn = &ones;
                    planes = Planes::from_observed(&step.dispatch(
                        &device,
                        step.regime(),
                        append_only,
                        &planes.planes(w),
                        false,
                    ));
                }
                assert_eq!(planes, actual, "layer {layer} sequential publication");
            }
            for (name, actual, expected) in [
                ("key", &dense_k, &expected_key),
                ("value", &dense_v, &expected_value),
            ] {
                let mut max_error = 0.0f32;
                for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                    max_error = max_error.max((a - e).abs());
                    assert!(
                        (a - e).abs() <= 0.0125 * e.abs().max(1.0),
                        "layer{layer}/{name}/{i}: {a} != independent{e}"
                    );
                }
                eprintln!(
                    "{:?} actual Gemma layer{layer} {name} publication maxabs {max_error}",
                    device.backend()
                );
            }
            let expected = Planes::encode(geometry, &dense_k, &dense_v);
            for (name, a, e) in [
                (
                    "key codes",
                    actual
                        .key_codes
                        .iter()
                        .map(|x| *x as u32)
                        .collect::<Vec<_>>(),
                    expected.key_codes.clone(),
                ),
                (
                    "key coefficients",
                    actual.key_coefficients.iter().map(|x| *x as u32).collect(),
                    expected
                        .key_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                ),
                (
                    "value codes",
                    actual.value_codes.clone(),
                    expected.value_codes.clone(),
                ),
                (
                    "value coefficients",
                    actual
                        .value_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                    expected
                        .value_coefficients
                        .iter()
                        .map(|x| *x as u32)
                        .collect(),
                ),
            ] {
                let differences = a
                    .iter()
                    .zip(&e)
                    .enumerate()
                    .filter(|(_, (a, e))| a != e)
                    .collect::<Vec<_>>();
                eprintln!(
                    "{:?} layer{layer} {name}: mismatches {}/{} first {:?}",
                    device.backend(),
                    differences.len(),
                    a.len(),
                    differences
                        .iter()
                        .take(4)
                        .map(|(i, (a, e))| (*i, format!("{a:08x}"), format!("{e:08x}")))
                        .collect::<Vec<_>>()
                );
            }
            let mut representation_matches = actual.key_coefficients == expected.key_coefficients
                && actual.value_coefficients == expected.value_coefficients;
            for (name, bits, native, recipe, prepared) in [
                (
                    "key",
                    KEY_BITS,
                    &actual.key_codes,
                    &expected.key_codes,
                    &dense_k,
                ),
                (
                    "value",
                    VALUE_BITS,
                    &actual.value_codes,
                    &expected.value_codes,
                    &dense_v,
                ),
            ] {
                let coefficients = if name == "key" {
                    &expected.key_coefficients
                } else {
                    &expected.value_coefficients
                };
                let per = 32 / bits;
                let mask = (1u32 << bits) - 1;
                let mut cells = 0;
                for i in 0..prepared.len() {
                    let a = (native[i / per as usize] >> ((i % per as usize) as u32 * bits)) & mask;
                    let e = (recipe[i / per as usize] >> ((i % per as usize) as u32 * bits)) & mask;
                    if a != e {
                        cells += 1;
                        let group = (i / w) * coefficient_elements(w) + (i % w) / GROUP * 2;
                        let scale = f16_to_f32(coefficients[group]);
                        let zero = f16_to_f32(coefficients[group + 1]);
                        // These finite BF16/F16 inputs are binary rationals. A
                        // reciprocal-based recipe can land on either side of
                        // an exact mathematical half-step. Only its two
                        // adjacent codes are admitted, with no epsilon.
                        let coordinate =
                            (f64::from(prepared[i]) - f64::from(zero)) / f64::from(scale);
                        let lower = coordinate.floor();
                        let exact_tie = coordinate.is_finite()
                            && coordinate - lower == 0.5
                            && f64::from(a.min(e)) == lower
                            && f64::from(a.max(e)) == lower + 1.0;
                        representation_matches &= exact_tie;
                        if cells <= 4 {
                            eprintln!(
                                "layer{layer} {name} cell {i}: actual {a} expected {e}, prepared={} scale={scale} zero={zero} coordinate={coordinate:.9} exact-adjacent-tie={exact_tie}",
                                prepared[i]
                            );
                        }
                    }
                }
                let mut gap2 = 0.0f64;
                let mut max_gap = 0.0f32;
                let mut perturb2 = 0.0f64;
                let mut max_perturb = 0.0f32;
                for vector in 0..m * kv {
                    let (ak, av) = actual.decoded(geometry, vector);
                    let (ek, ev) = expected.decoded(geometry, vector);
                    let (a, e) = if name == "key" { (ak, ek) } else { (av, ev) };
                    for column in 0..w {
                        let gap = a[column] - e[column];
                        gap2 += f64::from(gap).powi(2);
                        max_gap = max_gap.max(gap.abs());
                        let perturb = a[column] - prepared[vector * w + column];
                        perturb2 += f64::from(perturb).powi(2);
                        max_perturb = max_perturb.max(perturb.abs());
                    }
                }
                eprintln!(
                    "{:?} layer{layer} {name}: differing cells {cells}, decoded native-vs-recipe rms={} max={max_gap}; native-vs-Dense rms={} max={max_perturb}",
                    device.backend(),
                    (gap2 / prepared.len() as f64).sqrt(),
                    (perturb2 / prepared.len() as f64).sqrt()
                );
            }
            publications_match &= representation_matches;
        }
    }
    assert_eq!(cursor, bytes.len(), "fixture layout consumed exactly");
    assert!(
        publications_match,
        "actual publication plane mismatch; see compact per-plane/cell diagnostics"
    );
}

/// Isolates actual Gemma history consumers from whole-model propagation:
/// prepared Q/K/V, the exact encoded history planes and an independent
/// softmax oracle are identical across scalar and prefill invocations.
#[test]
#[ignore = "requires actual Gemma publication and query artifacts"]
fn actual_gemma_prepared_history_consumers_match_decoded_oracle() {
    struct Reader {
        bytes: Vec<u8>,
        at: usize,
    }
    impl Reader {
        fn open(name: &str) -> Self {
            Self {
                bytes: std::fs::read(std::env::var(name).expect(name)).unwrap(),
                at: 0,
            }
        }
        fn word(&mut self) -> u32 {
            let v = u32::from_le_bytes(self.bytes[self.at..self.at + 4].try_into().unwrap());
            self.at += 4;
            v
        }
        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| f32::from_bits(self.word())).collect()
        }
    }
    fn oracle(case: &Case, planes: Option<&Planes>) -> Vec<f32> {
        let Geometry { kv, g, .. } = case.geometry;
        let w = case.geometry.w();
        let h = kv * g;
        let mut hk = case.history_key.clone();
        let mut hv = case.history_value.clone();
        if let Some(planes) = planes {
            for v in 0..case.history_rows * kv {
                let (k, x) = planes.decoded(case.geometry, v);
                hk[v * w..][..w].copy_from_slice(&k);
                hv[v * w..][..w].copy_from_slice(&x);
            }
        }
        let mut out = vec![0.0; case.rows * h * w];
        for row in 0..case.rows {
            for head in 0..h {
                let kh = head / g;
                let q = &case.query_gate[(row * h + head) * w..][..w];
                // Over encoded history, a fresh row is read as history holds it.
                let fresh = (0..=row)
                    .map(|t| {
                        let (k, v) = (
                            &case.key[(t * kv + kh) * w..][..w],
                            &case.value[(t * kv + kh) * w..][..w],
                        );
                        if planes.is_some() {
                            (held(k, KEY_BITS), held(v, VALUE_BITS))
                        } else {
                            (k.to_vec(), v.to_vec())
                        }
                    })
                    .collect::<Vec<_>>();
                let keys = (0..case.history_rows)
                    .map(|t| (&hk[(t * kv + kh) * w..][..w], &hv[(t * kv + kh) * w..][..w]))
                    .chain(fresh.iter().map(|(k, v)| (&k[..], &v[..])))
                    .collect::<Vec<_>>();
                let scores = keys
                    .iter()
                    .map(|(k, _)| {
                        q.iter()
                            .zip(*k)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            * f64::from(case.scale)
                    })
                    .collect::<Vec<_>>();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let p = scores.iter().map(|s| (s - peak).exp()).collect::<Vec<_>>();
                let sum = p.iter().sum::<f64>();
                for c in 0..w {
                    out[(row * h + head) * w + c] = keys
                        .iter()
                        .zip(&p)
                        .map(|((_, v), p)| f64::from(v[c]) * p / sum)
                        .sum::<f64>() as f32;
                }
            }
        }
        out
    }
    fn errors(a: &[f32], e: &[f32]) -> (f64, f32, f64) {
        assert_eq!(a.len(), e.len());
        let mut sq = 0.0;
        let mut peak = 0.0f32;
        let mut base = 0.0;
        for (a, e) in a.iter().zip(e) {
            let d = a - e;
            sq += f64::from(d).powi(2);
            peak = peak.max(d.abs());
            base += f64::from(*e).powi(2);
        }
        (
            (sq / a.len() as f64).sqrt(),
            peak,
            (sq / base.max(1e-30)).sqrt(),
        )
    }
    let mut f = Reader::open("MAGNITUDE_GEMMA_PUBLICATION_FIXTURE");
    let mut q = Reader::open("MAGNITUDE_GEMMA_QUERY_FIXTURE");
    let mut consumers_match = true;
    let count = f.word();
    assert_eq!(count, q.word());
    for _ in 0..count {
        let m = f.word() as usize;
        let kv = f.word() as usize;
        let w = f.word() as usize;
        let p = f.word() as usize;
        let layer = f.word();
        let epsilon = f32::from_bits(f.word());
        let norm = f.floats(w);
        let frequencies = f.floats(p);
        let raw_k = f.floats(m * kv * w);
        let raw_v = f.floats(m * kv * w);
        let _expected_k = f.floats(m * kv * w);
        let _expected_v = f.floats(m * kv * w);
        assert_eq!(q.word(), layer);
        let heads = q.word() as usize;
        assert_eq!(q.word() as usize, m);
        assert_eq!(q.word() as usize, w);
        assert_eq!(q.word() as usize, kv);
        let queries = q.floats(m * heads * w);
        assert_eq!(heads % kv, 0);
        assert!(m >= 129);
        for device in seismic_native_tests::every_device() {
            // Publish the actual raw projections through Dense native prep,
            // not an independently normalized substitute.
            let prep_geometry = Geometry {
                kv,
                g: 1,
                p,
                s: w - 2 * p,
            };
            let prep_rows = (0..m)
                .map(|i| Row {
                    spans: vec![],
                    fresh: (0, 0),
                    destination: i as i32,
                    position: i as i32,
                })
                .collect::<Vec<_>>();
            let mut prep = Case::new(prep_geometry, m, 1, &prep_rows, 1);
            prep.key = raw_k.clone();
            prep.value = raw_v.clone();
            prep.key_norm = norm.clone();
            prep.components = vec![0; p];
            prep.frequencies = frequencies.clone();
            prep.epsilon = epsilon;

            let ones = vec![1.; w];
            let mut input = prep.input(m);
            input.vn = &ones;
            let (_, dk, dv) = input.dense(&device, input.regime(), true, false).dense();
            let published_planes = Planes::from_observed(&input.dispatch(
                &device,
                input.regime(),
                true,
                &Planes::new(&prep).planes(w),
                false,
            ));
            let prefix = 65;
            let rows = 64;
            let geometry = Geometry {
                kv,
                g: heads / kv,
                p: 0,
                s: w,
            };
            let controls = (0..rows)
                .map(|i| Row {
                    spans: vec![(0, prefix as i32)],
                    fresh: (0, i as i32 + 1),
                    destination: -1,
                    position: 0,
                })
                .collect::<Vec<_>>();
            let mut case = Case::new(geometry, prefix, 1, &controls, 2);
            case.query_gate = queries[prefix * heads * w..(prefix + rows) * heads * w].to_vec();
            case.key = dk[prefix * kv * w..(prefix + rows) * kv * w].to_vec();
            case.value = dv[prefix * kv * w..(prefix + rows) * kv * w].to_vec();
            case.history_key = dk[..prefix * kv * w].to_vec();
            case.history_value = dv[..prefix * kv * w].to_vec();
            case.scale = 1.0;
            let mut encoded = Encoded::new(case);
            encoded.planes = Planes {
                key_codes: published_planes.key_codes[..prefix * kv * w * KEY_BITS as usize / 32]
                    .to_vec(),
                key_coefficients: published_planes.key_coefficients
                    [..prefix * kv * coefficient_elements(w)]
                    .to_vec(),
                value_codes: published_planes.value_codes
                    [..prefix * kv * w * VALUE_BITS as usize / 32]
                    .to_vec(),
                value_coefficients: published_planes.value_coefficients
                    [..prefix * kv * coefficient_elements(w)]
                    .to_vec(),
            };
            let expected = oracle(&encoded.case, Some(&encoded.planes));
            let dense_expected = oracle(&encoded.case, None);
            let quant = errors(&expected, &dense_expected);
            eprintln!(
                "{:?} Gemma layer{layer} W{w} G{} scale1 history65/fresh64 oracle codec-vs-Dense rms={} max={} relative={}",
                device.backend(),
                geometry.g,
                quant.0,
                quant.1,
                quant.2
            );
            for prefill in [false, true] {
                let mut input = encoded.case.input(prefix);
                input.i = 0;
                input.qn = &[];
                input.kn = &[];
                let regime = if prefill {
                    input.regime()
                } else {
                    seismic::kernel::RowRegime::General
                };
                let observed =
                    input.dispatch(&device, regime, false, &encoded.planes.planes(w), false);
                let actual = run::bf_values(&observed.out);
                assert_eq!(actual.len(), expected.len());
                let gap = errors(&actual, &expected);
                eprintln!(
                    "{:?} Gemma layer{layer} {} consumer-vs-decodedoracle rms={} max={} relative={}",
                    device.backend(),
                    if prefill { "prefill64" } else { "scalar64" },
                    gap.0,
                    gap.1,
                    gap.2
                );
                let worst = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, e)| (a - e).abs() / (4.0e-3 + 1.6e-2 * e.abs()))
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "actual Gemma layer{layer} prefill={prefill}: established consumer pointwise bound factor{worst}"
                );
                consumers_match &= worst <= 1.0;
                assert_eq!(
                    Planes::from_observed(&observed),
                    encoded.planes,
                    "read-only prepared history planes changed"
                );
            }
        }
    }
    assert_eq!(f.at, f.bytes.len());
    assert_eq!(q.at, q.bytes.len());
    assert!(
        consumers_match,
        "actual Gemma consumer differs beyond established pointwise bound; see diagnostics"
    );
}
#[test]
fn cpu_prefill_k8v4_causal_nan_isolation_and_bf16_precision() {
    let device = seismic_native_tests::every_device()
        .into_iter()
        .find(|d| d.backend() == BackendName::Cpu)
        .expect("CPU device");
    // g = 8 (>= 8 grouped heads), w = 2*p + s = 128 (multiple of GROUP = 32)
    // with history + causal fresh tail so AMX-BF16 `take_bf16_masked` runs on Intel AMX.
    let geometry = Geometry {
        kv: 1,
        g: 8,
        p: 32,
        s: 64,
    };
    let m = 12usize;
    let hist = 16usize;
    let rows = (0..m as i32)
        .map(|row| Row {
            spans: vec![(0, hist as i32)],
            fresh: (0, row + 1),
            destination: hist as i32 + row,
            position: hist as i32 + row,
        })
        .collect::<Vec<_>>();
    let case = Case::new(geometry, hist + m, 1, &rows, 101);
    let encoded = Encoded::new(case.clone());
    let expected = encoded.expected();

    let mut poisoned_case = case;
    let w = geometry.w();
    let last_start = (m - 1) * geometry.kv * w;
    for i in 0..(geometry.kv * w) {
        poisoned_case.value[last_start + i] = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
    }
    let poisoned_encoded = Encoded::new(poisoned_case);

    let clean = encoded.execute(&device, 16, false, false);
    check("causal prefill", &encoded, &clean, &expected);
    let poisoned = poisoned_encoded.execute(&device, 16, false, false);
    let clean_vals = run::bf_values(&clean.out);
    let poisoned_vals = run::bf_values(&poisoned.out);
    let prefix_elems = (m - 1) * geometry.kv * geometry.g * w;
    for i in 0..prefix_elems {
        assert_eq!(
            poisoned_vals[i].to_bits(),
            clean_vals[i].to_bits(),
            "causal NaN/Inf in future row contaminated prefix output at index {i}"
        );
    }
    // Witness cached-causal layout (`visible = [(0, hist + row)], fresh = (row, row + 1)`,
    // `destination = hist + row`), matching `target.rs` cached causal prefill:
    // folding contiguous trailing history spans into `fresh` must produce
    // bit-for-bit identical output to the equivalent `visible = [(0, hist)], fresh = (0, row + 1)` call.
    let cached_rows = (0..m as i32)
        .map(|row| Row {
            spans: vec![(0, hist as i32 + row)],
            fresh: (row, row + 1),
            destination: hist as i32 + row,
            position: hist as i32 + row,
        })
        .collect::<Vec<_>>();
    let cached_case = Case::new(geometry, hist + m, 1, &cached_rows, 101);

    let cached = Encoded::new(cached_case).execute(&device, 16, false, false);
    assert_eq!(clean, cached, "causal and committed prefix must agree");
}

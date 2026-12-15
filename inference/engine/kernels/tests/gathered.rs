//! Stored and embedding gathers over dense directories, hashed directories
//! with tombstones, and direct token IDs. Compare both record placements
//! with the registry's row decoder and independently decode IQ4_NL and Q8_0.

mod gathers;
mod random;

use gathers::{slot_store, Placement, Selection};
use random::Rng;
use seismic::{Device, Element, Tensor};
use seismic_lang::registry::bf16_round;
use seismic_native_tests::every_device;

const IQ4: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];
const EMPTY: i32 = -1;
const TOMBSTONE: i32 = -2;

/// murmur3's 32-bit finalizer masked to `buckets`: `gathered_bucket`.
fn bucket(row: i32, buckets: usize) -> usize {
    let mut h = row as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h as usize & (buckets - 1)
}

/// A table's directory over `rows` rows whose slot `s` holds row
/// `held[s]`, in both forms: dense `[rows, 1]`, and hashed `[buckets, 2]`
/// with a tombstone in every other bucket a probe passes before its row.
fn directories(rows: usize, held: &[usize], buckets: usize) -> (Vec<i32>, Vec<i32>) {
    let mut dense = vec![EMPTY; rows];
    let mut hashed = vec![[EMPTY, EMPTY]; buckets];
    for (slot, row) in held.iter().enumerate() {
        dense[*row] = slot as i32;
        let mut probe = bucket(*row as i32, buckets);
        while hashed[probe][0] != EMPTY {
            probe = (probe + 1) % buckets;
        }
        hashed[probe] = [*row as i32, slot as i32];
    }
    // Tombstones: rows that left, which every probe passes.
    let mut tombstones = 0;
    for probe in 0..buckets {
        if hashed[probe][0] == EMPTY && probe % 3 == 0 && tombstones < buckets / 8 {
            hashed[probe] = [TOMBSTONE, EMPTY];
            tombstones += 1;
        }
    }
    (dense, hashed.into_iter().flatten().collect())
}

/// The slot a read of selection `selected` finds through the dense
/// directory: `None` of a selection that names no row or a row without a
/// slot, which reads zeros.
fn found(dense: &[i32], selected: u32) -> Option<usize> {
    dense
        .get(selected as usize)
        .and_then(|&slot| usize::try_from(slot).ok())
}

/// Stored IQ4_NL rows of `width` values: per 32-value block an f16 scale
/// (finite, of either sign, some subnormal) and sixteen bytes of nibbles.
fn stored(random: &mut Rng, rows: usize, width: usize, q8: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    for _ in 0..rows * width / 32 {
        let scale = random.symmetric() * 0.01;
        let bits = match bytes.len() % 7 {
            0 => 0x0003, // subnormal
            _ => seismic_lang::registry::f16_bits(scale),
        };
        bytes.extend_from_slice(&bits.to_le_bytes());
        for _ in 0..if q8 { 32 } else { 16 } {
            bytes.push((random.symmetric().to_bits() >> 8) as u8);
        }
    }
    bytes
}

/// The host decode of stored row `row`, rounded to bf16.
fn decode(stored: &[u8], row: usize, width: usize, q8: bool) -> Vec<f32> {
    let block_bytes = if q8 { 34 } else { 18 };
    let row_bytes = width / 32 * block_bytes;
    let row = &stored[row * row_bytes..(row + 1) * row_bytes];
    (0..width)
        .map(|column| {
            let block = &row[column / 32 * block_bytes..][..block_bytes];
            let scale =
                seismic_lang::registry::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let within = column % 32;
            let code = if q8 {
                block[2 + within] as i8 as f32
            } else {
                IQ4[((block[2 + within % 16] >> (4 * (within / 16))) & 15) as usize]
            };
            bf16_round(code * scale)
        })
        .collect()
}

fn same_bits(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, e)| a.to_bits() == e.to_bits())
}

fn embedding_table(device: &Device, rows: usize, width: usize, values: &[f32]) -> Tensor {
    let bytes = values
        .iter()
        .flat_map(|&value| ((bf16_round(value).to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(
        &seismic::Charges::tally(device),
        Element::bf16(),
        &[rows as u64, width as u64],
        &bytes,
    )
    .unwrap()
}

/// A biased code's exact cancellation may change a zero's sign. NaN
/// payloads in randomly generated scales are not preserved by repacking.
fn same_value(actual: f32, expected: f32) -> bool {
    actual.to_bits() == expected.to_bits()
        || (actual == 0.0 && expected == 0.0)
        || (actual.is_nan() && expected.is_nan())
}

#[test]
fn stored_rows_decode_the_rows_their_directory_names() {
    // The 32-value block encodings an n-gram table of width 160 is stored
    // in, each with its rows16 resident form; IQ4_NL and Q8_0 (`Some(q8)`)
    // were read as stored before.
    for (source, resident, as_stored) in [
        ("gguf_iq4_nl", "iq4g32s@rows16", Some(false)),
        ("gguf_q8_0", "q8g32s@rows16", Some(true)),
        ("gguf_q4_0", "q4g32s@rows16", None),
        ("gguf_q5_0", "q5g32s@rows16", None),
        ("gguf_q5_1", "q5g32@rows16", None),
        ("gguf_q4_1", "q4g32@rows16", None),
    ] {
        stored_rows_match(source, resident, as_stored);
    }
}

fn stored_rows_match(source: &str, resident: &str, as_stored: Option<bool>) {
    let (rows, slots, width, buckets) = (300usize, 24usize, 160usize, 64usize);
    // The slots as 3 records of 8.
    let (records, per) = (3usize, 8usize);
    let mut random = Rng(41);
    let (source_element, resident_element) = (
        Element::named(source).unwrap(),
        Element::named(resident).unwrap(),
    );
    let stored_slots = match as_stored {
        Some(q8) => stored(&mut random, slots, width, q8),
        None => (0..source_element
            .canonical_byte_len(&[slots as u64, width as u64])
            .unwrap())
            .map(|_| (random.symmetric().to_bits() >> 8) as u8)
            .collect(),
    };
    let stored_slots = resident_element
        .repack_source(source_element, &[slots as u64, width as u64], stored_slots)
        .unwrap();
    let resident_slots = resident_element
        .repack_host(source_element, &[slots as u64, width as u64], &stored_slots)
        .unwrap();
    let extents = [records as u64, per as u64, width as u64];
    let reference = resident_element
        .decode_host(&extents, &resident_slots)
        .unwrap()
        .into_iter()
        .map(|v| bf16_round(v as f32))
        .collect::<Vec<_>>();
    if let Some(q8) = as_stored {
        // A layout conversion must preserve all bits of these source rows.
        for (slot, row) in reference.chunks_exact(width).enumerate() {
            assert!(
                same_bits(row, &decode(&stored_slots, slot, width, q8)),
                "{source} slot {slot}"
            );
        }
    }
    let held = (0..slots)
        .map(|slot| (slot * 37 + 5) % rows)
        .collect::<Vec<_>>();
    let (dense, hashed) = directories(rows, &held, buckets);
    let selections = (0..20)
        .map(|index| match index % 5 {
            4 => u32::MAX,
            3 => ((index * 11 + 1) % rows) as u32,
            _ => held[(index * 7) % slots] as u32,
        })
        .collect::<Vec<_>>();
    let direct = selections
        .iter()
        .map(|&row| {
            if row == u32::MAX {
                row
            } else {
                row.min(slots as u32 - 1)
            }
        })
        .collect::<Vec<_>>();
    let forms = [
        (
            &selections,
            rows,
            Some((dense.as_slice(), [rows as u64, 1])),
        ),
        (
            &selections,
            rows,
            Some((hashed.as_slice(), [buckets as u64, 2])),
        ),
        (&direct, slots, None),
    ];
    for device in every_device() {
        for placement in [Placement::Whole, Placement::Banked] {
            let store = slot_store(
                &device,
                resident_element,
                extents,
                &resident_slots,
                placement,
            );
            for (tokens, bound, directory) in forms {
                let mut expected = vec![0.0; tokens.len() * width];
                for (&id, out) in tokens.iter().zip(expected.chunks_exact_mut(width)) {
                    let slot = match directory {
                        Some(_) => found(&dense, id),
                        None => (id != u32::MAX).then_some(id as usize),
                    };
                    if let Some(slot) = slot {
                        out.copy_from_slice(&reference[slot * width..(slot + 1) * width]);
                    }
                }
                let query = Selection::new(&device, tokens, bound as u64, directory);
                let actual = query.stored(&store);
                let same = |a: f32, e: f32| match as_stored {
                    Some(_) => a.to_bits() == e.to_bits(),
                    None => same_value(a, e),
                };
                assert_eq!(actual.len(), expected.len());
                if let Some((index, (got, want))) = actual
                    .iter()
                    .zip(&expected)
                    .enumerate()
                    .find(|(_, (a, e))| !same(**a, **e))
                {
                    panic!(
                        "{source} {:?} directory {:?} value {index}: {got} vs {want}",
                        device.backend(),
                        directory.map(|d| d.1)
                    );
                }
            }
        }
    }
}

#[test]
fn embedding_rows_through_a_hashed_directory_read_the_slots_it_names() {
    let (rows, slots, width, buckets) = (500usize, 40usize, 64usize, 128usize);
    let mut random = Rng(7);
    let table = (0..slots * width)
        .map(|_| random.symmetric())
        .collect::<Vec<_>>();
    let held = (0..slots)
        .map(|slot| (slot * 97 + 3) % rows)
        .collect::<Vec<_>>();
    let (dense, hashed) = directories(rows, &held, buckets);
    let selections = (0..33)
        .map(|index| match index % 4 {
            3 => ((index * 13) % rows) as u32,
            2 if index % 8 == 2 => u32::MAX,
            _ => held[(index * 5) % slots] as u32,
        })
        .collect::<Vec<_>>();
    let direct = selections
        .iter()
        .map(|&row| found(&dense, row).map_or(u32::MAX, |slot| slot as u32))
        .collect::<Vec<_>>();
    for device in every_device() {
        let table = embedding_table(&device, slots, width, &table);
        let expected =
            Selection::new(&device, &direct, slots as u64, None).embedding(&table, false, 0.0);
        for (directory, shape) in [(&dense, [rows as u64, 1]), (&hashed, [buckets as u64, 2])] {
            let query = Selection::new(&device, &selections, rows as u64, Some((directory, shape)));
            let read = query.embedding(&table, false, 0.0);
            for (actual, expected) in read.iter().zip(&expected) {
                assert!(
                    same_bits(actual, expected),
                    "{:?} directory {shape:?}",
                    device.backend()
                );
            }
        }
    }
}

/// A selection that names no row (a failed selection, a launch row
/// outside every batch slot) and a row without a slot read zeros on every
/// backend, normalized or not, through a dense, a hashed or the empty
/// directory, while the slots hold other rows' values; the held row beside
/// them reads exactly its own slot. What a reader finds never depends on
/// which rows a streamed table holds.
#[test]
fn a_row_that_names_no_table_row_reads_zeros() {
    let (rows, slots, width, buckets) = (64usize, 8usize, 64usize, 16usize);
    let mut random = Rng(3);
    let values = (0..slots * width)
        .map(|_| random.symmetric() + 2.0)
        .collect::<Vec<_>>();
    let stored_slots = stored(&mut random, slots, width, true);
    // The slots hold the rows resident, as a stored table converts them.
    let (source, resident) = (
        Element::named("gguf_q8_0").unwrap(),
        Element::named("q8g32s@rows16").unwrap(),
    );
    let resident_slots = resident
        .repack_host(
            source,
            &[slots as u64, width as u64],
            &resident
                .repack_source(source, &[slots as u64, width as u64], stored_slots.clone())
                .unwrap(),
        )
        .unwrap();
    // Rows 0 and 2 have no slot; the fourth selection's row has slot 3.
    let held = (0..slots).map(|slot| slot * 5 + 1).collect::<Vec<_>>();
    let (dense, hashed) = directories(rows, &held, buckets);
    let selections = [0, 2, u32::MAX, held[3] as u32];
    let unslotted = 3 * width;
    let forms = [(dense, [rows as u64, 1]), (hashed, [buckets as u64, 2])];
    for device in every_device() {
        let table = embedding_table(&device, slots, width, &values);
        let store = slot_store(
            &device,
            resident,
            [1, slots as u64, width as u64],
            &resident_slots,
            Placement::Whole,
        );
        let backend = device.backend();
        let direct = Selection::new(&device, &[3], slots as u64, None);
        let absent = Selection::new(&device, &[u32::MAX], slots as u64, None);
        for normalize in [false, true] {
            let own = direct.embedding(&table, normalize, 1e-6);
            for whole in absent.embedding(&table, normalize, 1e-6) {
                assert!(
                    whole.iter().all(|value| value.to_bits() == 0),
                    "{backend:?} whole"
                );
            }
            for (directory, shape) in &forms {
                let query =
                    Selection::new(&device, &selections, rows as u64, Some((directory, *shape)));
                for (output, own) in query.embedding(&table, normalize, 1e-6).iter().zip(&own) {
                    assert!(
                        output[..unslotted].iter().all(|value| value.to_bits() == 0),
                        "{backend:?} embedding_rows {shape:?} normalize {normalize}"
                    );
                    assert!(
                        same_bits(&output[unslotted..], own),
                        "{backend:?} embedding_rows {shape:?} normalize {normalize}: beside"
                    );
                }
            }
        }
        for (directory, shape) in &forms {
            let query =
                Selection::new(&device, &selections, rows as u64, Some((directory, *shape)));
            let stored = query.stored(&store);
            assert!(
                stored[..unslotted].iter().all(|value| value.to_bits() == 0),
                "{backend:?} stored_rows {shape:?}"
            );
            assert!(
                same_bits(&stored[unslotted..], &decode(&stored_slots, 3, width, true)),
                "{backend:?} stored_rows {shape:?}: beside"
            );
        }
    }
}

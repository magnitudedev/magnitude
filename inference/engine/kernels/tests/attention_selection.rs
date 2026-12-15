//! A row can only read keys whose blocks it selected, including across history and fresh spans.
#![allow(dead_code)]
mod common;
#[path = "common/evaluate.rs"]
mod evaluate;
#[path = "attention_common/run.rs"]
mod run;
use seismic::{BackendName, Device};
include!("attention_common/fixtures.rs");
const BLOCK_ROWS: usize = 4;

/// A pseudo-random per-row block bitmap of `words` words reading about
/// three blocks in five.
fn bitmap(rows: usize, words: usize, seed: u64) -> Vec<u32> {
    let mut noise = Noise(seed);
    (0..rows * words)
        .map(|_| {
            (0..32)
                .filter(|_| noise.next() < 0.2)
                .fold(0u32, |word, bit| word | 1 << bit)
        })
        .collect()
}

fn reads(bits: &[u32], words: usize, block_rows: usize) -> impl Fn(usize, usize) -> bool + '_ {
    move |row, ordinal| {
        let block = ordinal / block_rows;
        block / 32 < words && bits[row * words + block / 32] >> (block % 32) & 1 != 0
    }
}

fn stored_key(case: &Case) -> Case {
    let Geometry { kv, .. } = case.geometry;
    let w = case.geometry.w();
    let mut value = Vec::new();
    for row in 0..case.rows {
        for head in 0..kv {
            value.extend(case.prepare(
                &case.key[(row * kv + head) * w..][..w],
                &case.key_norm,
                row,
            ));
        }
    }
    Case {
        value,
        history_value: case.history_key.clone(),
        ..case.clone()
    }
}

fn check(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 2.0e-3 + 1.6e-2 * e.abs(),
            "{label}: gated[{index}] {a}, expected {e}"
        );
    }
}

fn case() -> (Geometry, Case) {
    let geometry = Geometry {
        kv: 2,
        g: 2,
        p: 4,
        s: 24,
    };
    (
        geometry,
        Case::new(geometry, 400, 2, &prefill_rows(20, 300), 31),
    )
}

#[test]
fn attention_reads_only_selected_blocks() {
    let (_, case) = case();
    for (block_rows, words, seed) in [
        (BLOCK_ROWS, 3usize, 5u64),
        (BLOCK_ROWS, 1, 7),
        (1, 11, 9),
        (1, 5, 11),
    ] {
        // The typed program requires a bitmap covering the entire visible domain.
        // Omitted trailing words in the sparse input stand for unselected blocks.
        let compact = bitmap(case.rows, words, seed);
        let stride = words.max((case.history_rows + case.rows).div_ceil(block_rows * 32));
        let mut bits = vec![0; case.rows * stride];
        for r in 0..case.rows {
            bits[r * stride..r * stride + words]
                .copy_from_slice(&compact[r * words..(r + 1) * words]);
        }
        for (source, stored) in [(&case, false), (&stored_key(&case), true)] {
            let expected = source
                .expected_reading(&reads(&compact, words, block_rows))
                .0;
            let mut input = source.input(case.history_rows);
            input.stored = stored;
            input.selection = &bits;
            input.block = block_rows;
            check("checked body", &input.portable().0, &expected);
            for d in devices() {
                let out = input.dense(&d, input.regime(), false, false);
                check(
                    &format!("br={block_rows} words={words} stored={stored}"),
                    &out.dense().0,
                    &expected,
                );
            }
        }
    }
}

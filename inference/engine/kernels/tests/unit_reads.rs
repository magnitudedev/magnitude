// A token source's reads under its pooled-key indexer (`unit_reads`, then
// `candidate_rows` over its units for the decode entry's Segments) against a
// host model of the rule (`Indexer`): a row at position t with c = (t + 1) / U
// complete units of U rows reads the rows of its picked units and its tail,
// the rows from c U on. Checked exactly:
// - the WorkList bitmap: bit u set when u is picked or u >= c;
// - the units: the picks, then c, then -1;
// - the Segments: the row's visible keys (positions 0..t, its fresh row apart)
//   whose unit is read, as maximal runs within each visible span, in
//   position order, [0, 0] padded to K + 1 + R.
// On the portable body (small cases) and every backend this host opens.
// Cases: dense rows (c <= K, every unit picked), selecting rows of GLM's
// shape (U = 4, K = 512), a row before its first complete unit, and a young
// row whose tail crosses a span edge.

mod common;
mod indexer_common;
mod rounding_model;
mod versions_common;

use indexer_common::*;
use seismic::Device;
use versions_common::*;

struct Case {
    rate: usize,
    k: usize,
    /// Bitmap words B.
    words: usize,
    /// Per row: its position, its picks (ascending unit ordinals) and its
    /// visible spans (the physical rows of positions 0..t, in order).
    rows: Vec<(usize, Vec<i32>, Vec<[i32; 2]>)>,
}

impl Case {
    fn new(rate: usize, k: usize, positions: &[usize], seed: u64) -> Self {
        let mut random = Random(seed);
        let rows = positions
            .iter()
            .enumerate()
            .map(|(row, &position)| {
                let complete = (position + 1) / rate;
                // The best min(K, c) units: a random subset, ascending.
                let mut units = (0..complete as i32).collect::<Vec<_>>();
                for at in (1..units.len()).rev() {
                    let other = ((random.next().abs() * 1e6) as usize) % (at + 1);
                    units.swap(at, other);
                }
                units.truncate(k.min(complete));
                units.sort_unstable();
                (
                    position,
                    units,
                    scattered_spans(position, seed + row as u64),
                )
            })
            .collect();
        let longest = positions.iter().max().copied().unwrap_or(0);
        Self {
            rate,
            k,
            words: longest / rate / 32 + 1,
            rows,
        }
    }

    fn complete(&self) -> Vec<i32> {
        self.rows
            .iter()
            .map(|(position, ..)| ((position + 1) / self.rate) as i32)
            .collect()
    }

    fn picks(&self) -> Vec<i32> {
        self.rows
            .iter()
            .flat_map(|(_, picks, _)| padded(picks, self.k))
            .collect()
    }

    fn read(&self, row: usize, unit: usize) -> bool {
        let (position, picks, _) = &self.rows[row];
        unit >= (position + 1) / self.rate || picks.contains(&(unit as i32))
    }

    fn bitmap(&self) -> Vec<i32> {
        (0..self.rows.len())
            .flat_map(|row| {
                (0..self.words).map(move |word| {
                    (0..32)
                        .filter(|bit| self.read(row, word * 32 + bit))
                        .fold(0u32, |bits, bit| bits | 1 << bit) as i32
                })
            })
            .collect()
    }

    fn units(&self) -> Vec<i32> {
        self.rows
            .iter()
            .flat_map(|(position, picks, _)| {
                let mut units = picks.clone();
                units.push(((position + 1) / self.rate) as i32);
                padded(&units, self.k + 1)
            })
            .collect()
    }

    /// The Segments: each visible span's read keys as maximal runs.
    fn segments(&self, r: usize) -> Vec<i32> {
        let mut table = Vec::new();
        for (row, (_, _, spans)) in self.rows.iter().enumerate() {
            let mut runs: Vec<[i32; 2]> = Vec::new();
            let mut ordinal = 0;
            for [lo, hi] in spans {
                let mut open = false;
                for at in *lo..*hi {
                    if self.read(row, ordinal / self.rate) {
                        match (open, runs.last_mut()) {
                            (true, Some(run)) => run[1] = at + 1,
                            _ => runs.push([at, at + 1]),
                        }
                        open = true;
                    } else {
                        open = false;
                    }
                    ordinal += 1;
                }
            }
            runs.resize(self.k + 1 + r, [0, 0]);
            table.extend(runs.into_iter().flatten());
        }
        table
    }

    fn spans(&self) -> (Vec<i32>, usize) {
        span_table(
            &self
                .rows
                .iter()
                .map(|(_, _, spans)| spans.clone())
                .collect::<Vec<_>>(),
        )
    }
}

fn padded(values: &[i32], length: usize) -> Vec<i32> {
    values
        .iter()
        .copied()
        .chain(std::iter::repeat(-1))
        .take(length)
        .collect()
}

fn run(device: Option<&Device>, case: &Case) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let (bitmap, units) = reads(device, &case.complete(), &case.picks(), case.words);
    let (spans, _) = case.spans();
    let segments = runs(device, case.rows.len(), case.rate, 0, &units, &spans, false);
    (bitmap, units, segments)
}

fn check(case: &Case, label: &str) {
    let (_, r) = case.spans();
    let (bitmap, units, segments) = (case.bitmap(), case.units(), case.segments(r));
    if case.rows.len() * case.k <= 256 {
        assert_eq!(
            run(None, case),
            (bitmap.clone(), units.clone(), segments.clone()),
            "portable {label}"
        );
    }
    for device in devices() {
        let backend = device.backend().as_str();
        let (b, u, s) = run(Some(&device), case);
        assert_eq!(b, bitmap, "{backend} {label}: bitmap");
        assert_eq!(u, units, "{backend} {label}: units");
        assert_eq!(s, segments, "{backend} {label}: segments");
    }
}

#[test]
fn unit_reads_read_the_picked_units_and_the_tail() {
    // Small, through the portable body: a row before its first unit, dense
    // rows, selecting rows.
    check(&Case::new(4, 3, &[2, 9, 13, 30, 61], 1), "small");
    // GLM's shape: groups of four, 512 picked units, rows past 2048 keys.
    check(
        &Case::new(4, 512, &[2047, 2048, 2051, 9000, 40_003], 2),
        "glm",
    );
    // Qwen4exp-like: blocks of 64 rows, few picks.
    check(&Case::new(64, 16, &[1023, 1088, 5000], 3), "blocks of 64");
}

#[test]
fn portable_unit_reads_append_tail_after_present_picks() {
    let (mask, units) = reads(None, &[7], &[1, -1, 3, -1, 5], 1);
    assert_eq!(units, [1, 3, 5, 7, -1, -1]);
    assert_eq!(mask, [(-128i32) | 0b0101010]);
}

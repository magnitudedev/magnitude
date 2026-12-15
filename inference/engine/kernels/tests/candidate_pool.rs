// The candidate pool (`candidate_blocks`, then `rows_topk` over each row's
// blocks, then `candidate_rows`) against a host model of the checkpoint's
// `select_candidate_blocks` and restricted top-k (`inference/model.py`): per
// row of c units, a block scores its units' largest Produce score, the
// newest block is pinned in, the B best blocks are the pool (ties to the
// lower block), and a restricted layer masks every unit outside the pool to
// -inf and takes its K best (ties to the lower unit). Checked exactly:
// - the pool's spans: the pool's units and, while they are fewer than
//   min(K, c), the lowest units outside it, as maximal runs within each list
//   span, in unit order, [0, 0] padded;
// - `rows_topk` over the restricted scores of that list picks exactly the
//   masked top-k's rows.
// On the portable bodies (small cases) and every backend this host opens.
// Cases: V4.1's pool (2048 blocks of 8, K = 512) over long scattered lists,
// the small-pool definition (8 blocks of 2, K = 8), a pool whose newest
// block is partial and leaves it short of K (the fill), young rows with
// fewer blocks than B or units than K, an empty row, and tied scores.

mod common;
mod indexer_common;
mod rounding_model;
mod versions_common;

use indexer_common::*;
use magnitude_kernels::entries::candidate_blocks;
use seismic::Device;
use seismic_lang::types::DType;
use std::collections::HashMap;
use versions_common::*;

struct Case {
    /// Scores per row (N), the pool's blocks (B), units a block (BU) and the
    /// restricted picks (K).
    n: usize,
    b: usize,
    bu: usize,
    k: usize,
    /// Each row's list: its c units' plane rows.
    lists: Vec<Vec<[i32; 2]>>,
    /// The Produce and the restricted scores of each row's units, -inf past
    /// its c.
    produce: Vec<f32>,
    restrict: Vec<f32>,
}

impl Case {
    /// Rows with lists of `units` units each, and scores drawn from `levels`
    /// distinct values (0: continuous).
    #[allow(clippy::too_many_arguments)]
    fn new(
        n: usize,
        b: usize,
        bu: usize,
        k: usize,
        units: &[usize],
        levels: u32,
        seed: u64,
    ) -> Self {
        let mut random = Random(seed);
        let draw = |random: &mut Random| {
            let x = random.next();
            match levels {
                0 => x * 100.0,
                _ => ((x + 1.0) * 0.5 * levels as f32).floor() * 0.5,
            }
        };
        let lists = units
            .iter()
            .enumerate()
            .map(|(row, c)| scattered_spans(*c, seed + row as u64))
            .collect();
        let mut produce = vec![f32::NEG_INFINITY; units.len() * n];
        let mut restrict = produce.clone();
        for (row, c) in units.iter().enumerate() {
            for unit in 0..*c {
                produce[row * n + unit] = draw(&mut random);
                restrict[row * n + unit] = draw(&mut random);
            }
        }
        Self {
            n,
            b,
            bu,
            k,
            lists,
            produce,
            restrict,
        }
    }

    fn rows(&self) -> usize {
        self.lists.len()
    }

    fn nb(&self) -> usize {
        self.n.div_ceil(self.bu)
    }

    fn units(&self, row: usize) -> usize {
        list_rows(&self.lists[row]).len()
    }

    /// The host model's pool of `row`: whether each unit is in it.
    fn pool(&self, row: usize) -> Vec<bool> {
        let c = self.units(row);
        let scores = &self.produce[row * self.n..][..c];
        let count = c.div_ceil(self.bu);
        let block = |b: usize| match b + 1 == count {
            true => f32::INFINITY,
            false => scores[b * self.bu..((b + 1) * self.bu).min(c)]
                .iter()
                .fold(f32::NEG_INFINITY, |m, s| m.max(*s)),
        };
        let mut order = (0..count).collect::<Vec<_>>();
        order.sort_by(|x, y| block(*y).partial_cmp(&block(*x)).unwrap().then(x.cmp(y)));
        order.truncate(self.b);
        (0..c)
            .map(|unit| order.contains(&(unit / self.bu)))
            .collect()
    }

    /// The host model's restricted picks of `row`, as plane rows ascending:
    /// every score outside the pool -inf, then the min(K, c) best, ties to
    /// the lower unit.
    fn picks(&self, row: usize) -> Vec<i32> {
        let rows = list_rows(&self.lists[row]);
        let pool = self.pool(row);
        let masked = |unit: usize| {
            if pool[unit] {
                self.restrict[row * self.n + unit]
            } else {
                f32::NEG_INFINITY
            }
        };
        let mut order = (0..rows.len()).collect::<Vec<_>>();
        order.sort_by(|x, y| masked(*y).partial_cmp(&masked(*x)).unwrap().then(x.cmp(y)));
        order.truncate(self.k.min(rows.len()));
        order.sort();
        order.into_iter().map(|unit| rows[unit]).collect()
    }

    /// The pool's expected spans of `row`: its units and the fill, as
    /// maximal runs within each list span.
    fn spans(&self, row: usize) -> Vec<[i32; 2]> {
        let pool = self.pool(row);
        let mut fill = self
            .k
            .min(pool.len())
            .saturating_sub(pool.iter().filter(|p| **p).count());
        let mut spans = Vec::new();
        let mut unit = 0;
        for &[lo, hi] in &self.lists[row] {
            let mut open = false;
            for at in lo..hi {
                let taken = pool[unit]
                    || (fill > 0 && {
                        fill -= 1;
                        true
                    });
                match (taken, open) {
                    (true, true) => spans
                        .last_mut()
                        .map(|span: &mut [i32; 2]| span[1] = at + 1)
                        .unwrap(),
                    (true, false) => spans.push([at, at + 1]),
                    (false, _) => {}
                }
                open = taken;
                unit += 1;
            }
        }
        spans
    }

    fn complete(&self) -> Vec<i32> {
        (0..self.rows()).map(|row| self.units(row) as i32).collect()
    }

    /// The restricted scores in the order of each row's pool list.
    fn listed(&self, pool: &[i32], width: usize) -> Vec<f32> {
        let mut listed = vec![f32::NEG_INFINITY; self.rows() * self.n];
        for row in 0..self.rows() {
            let units = list_rows(&self.lists[row])
                .into_iter()
                .enumerate()
                .map(|(unit, at)| (at, unit))
                .collect::<HashMap<_, _>>();
            let spans = pool[row * width * 2..][..width * 2]
                .chunks_exact(2)
                .map(|s| [s[0], s[1]])
                .collect::<Vec<_>>();
            for (ordinal, at) in list_rows(&spans).into_iter().enumerate().take(self.n) {
                listed[row * self.n + ordinal] = self.restrict[row * self.n + units[&at]];
            }
        }
        listed
    }
}

/// The pool's spans `[M, B + R, 2]` and the restricted picks `[M, K]`.
struct Outcome {
    pool: Vec<i32>,
    picks: Vec<i32>,
}

fn run(device: Option<&Device>, case: &Case) -> Outcome {
    let m = case.rows();
    let nb = case.nb();
    let complete = case.complete();
    let (spans, r) = span_table(&case.lists);
    let blocks = evaluate::<candidate_blocks::Entry>(
        device,
        &candidate_blocks::Spec {
            bu: case.bu as u32,
            precision: Default::default(),
        },
        &[("M", m), ("N", case.n), ("NB", nb)],
        vec![
            ("scores", floats([m, case.n], &case.produce)),
            ("complete", unsigned([m], &complete)),
            ("blocks", zeros(DType::F32, [m, nb])),
            ("lists", zeros(DType::U64, [m, 1])),
        ],
        &["blocks", "lists"],
        false,
    );
    let picked = topk(
        device,
        case.b,
        &complete,
        &read_floats(&blocks["blocks"]),
        &read_words(&blocks["lists"]),
    );
    let pool = runs(device, m, case.bu, case.k, &picked, &spans, false);
    let picks = topk(
        device,
        case.k,
        &complete,
        &case.listed(&pool, case.b + r),
        &pool,
    );
    Outcome { pool, picks }
}

fn check_duplicate_picks(device: Option<&Device>) {
    let spans = [9, 9, 6, 9, 1, 3, 6, 9, 0, 0];
    // Pick blocks 1 and 3 twice. Fill logical units 0 and 1, retain the two occurrences of 8.
    let mut expected = vec![6, 9, 1, 2, 7, 9];
    expected.resize(18, 0);
    assert_eq!(
        runs(device, 1, 2, 6, &[1, 3, 1, 3], &spans, false),
        expected
    );
    assert_eq!(runs(device, 1, 2, 0, &[-1, -1], &spans, false), vec![0; 14]);
}

#[test]
fn portable_duplicate_picks_empty_ranges_and_repeated_spans_preserve_logical_order() {
    check_duplicate_picks(None);
}

#[test]
fn duplicate_picks_empty_ranges_and_repeated_spans_preserve_logical_order() {
    for device in devices() {
        check_duplicate_picks(Some(&device));
    }
}

fn check(case: &Case, label: &str) {
    let (_, r) = span_table(&case.lists);
    let width = case.b + r;
    let mut pool = Vec::<i32>::new();
    let mut picks = Vec::<i32>::new();
    for row in 0..case.rows() {
        let spans = case.spans(row);
        assert!(
            spans.len() <= width,
            "{label}: row {row}'s pool takes {} spans",
            spans.len()
        );
        pool.extend(
            spans
                .iter()
                .chain(std::iter::repeat(&[0, 0]))
                .take(width)
                .flatten(),
        );
        let row_picks = case.picks(row);
        picks.extend(
            row_picks
                .iter()
                .copied()
                .chain(std::iter::repeat(-1))
                .take(case.k),
        );
    }
    if case.rows() * case.n <= 512 {
        let outcome = run(None, case);
        assert_eq!(outcome.pool, pool, "portable {label}: pool");
        assert_eq!(outcome.picks, picks, "portable {label}: picks");
    }
    // The three entries share their backends (`build.rs`).
    for device in devices() {
        let outcome = run(Some(&device), case);
        let backend = device.backend().as_str();
        assert_eq!(outcome.pool, pool, "{backend} {label}: pool");
        assert_eq!(outcome.picks, picks, "{backend} {label}: picks");
    }
}

#[test]
fn candidate_pool_matches_the_masked_top_k() {
    // The small-pool definition (8 blocks of 2, K = 8): binding past 16
    // units, young rows below it, an empty row, ties.
    check(
        &Case::new(100, 8, 2, 8, &[100, 17, 9, 1, 0], 4, 1),
        "small pool ties",
    );
    check(
        &Case::new(100, 8, 2, 8, &[97, 64, 16], 0, 2),
        "small pool continuous",
    );
    // A pool of 2 blocks of 4 at K = 8 whose newest block holds one unit:
    // 5 pooled units, filled with the 3 lowest outside.
    check(
        &Case::new(64, 2, 4, 8, &[41, 33, 8, 5], 0, 3),
        "short pool filled",
    );
    check(
        &Case::new(64, 2, 4, 8, &[41, 37, 29], 2, 4),
        "short pool filled, ties",
    );
    // V4.1's pool (2048 blocks of 8, K = 512): long scattered lists, young
    // rows with fewer blocks than B, one with fewer units than K.
    check(
        &Case::new(
            65_536,
            2048,
            8,
            512,
            &[65_536, 30_001, 16_385, 9_000, 400],
            0,
            5,
        ),
        "v4.1 continuous",
    );
    check(
        &Case::new(20_000, 2048, 8, 512, &[20_000, 16_390], 3, 6),
        "v4.1 three levels",
    );
}

/// The time of `candidate_rows` on Metal at DeepSeek V4.1 Flash's decode
/// shape as its producing layer serves it: one row (M = 1), its pool of
/// B = 2048 blocks of BU = 8 units filled to K = 512, over a list of one
/// span (R = 1). Two contexts: 2048 units, whose 256 blocks are all picked
/// (`rows_topk` takes every block of a row with at most B, then -1), and
/// 32768 units, 2048 of whose 4096 blocks are picked, every other one, so
/// each block is its own entry (the most entries B picks make). Each context reports its median device time per call.
#[test]
#[ignore = "times candidate_rows at V4.1's decode shape on Metal; run it by name under a timed hold"]
fn candidate_rows_at_deepseek_v41_decode_shape_times() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    let (b, bu, k) = (2048usize, 8usize, 512usize);
    for (units, stride) in [(2048usize, 1usize), (32768, 2)] {
        let picked = (0..b)
            .map(|pick| pick * stride)
            .take_while(|block| block * bu < units);
        let picks = picked
            .map(|block| block as i32)
            .chain(std::iter::repeat(-1))
            .take(b)
            .collect::<Vec<_>>();
        let pool = runs(Some(&device), 1, bu, k, &picks, &[0, units as i32], true);
        assert_eq!(pool.len(), 2 * (b + 1));
    }
}

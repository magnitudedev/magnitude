//! Compare packed K3 verification widths without changing the draft or
//! executing a second target. Only committed, same-ID five-lane waves count.
use super::{K3Plan, K3Shape, K3_ROWS, K3_WIDE_ROWS, K3_WARM, id_order};
use std::time::{Duration, Instant};

const BLOCK: usize = 16;
const START_SMALL: usize = K3_WARM + BLOCK;
const END_SMALL: usize = START_SMALL + 2 * BLOCK;
const END: usize = END_SMALL + BLOCK;
const WATCH: usize = 64;

/// Start from the real 16-row plan, preserving all overdue probes and
/// recipients of either kind of transfer. Never touch a sealed anchor.
/// Trimming two marginal suffixes leaves the same contiguous prefixes that
/// we can score as a shadow on the 16-row arm. No unverified tail is scored.
fn trim(plan: &K3Plan, round: u64) -> Option<[usize; 5]> {
    let mut g = plan.grants;
    if g.iter().any(|w| !(1..=4).contains(w)) || g.iter().sum::<usize>() != K3_WIDE_ROWS {
        return None;
    }
    let first = (round % 5) as usize;
    for _ in K3_ROWS..K3_WIDE_ROWS {
        let i = (0..5).map(|j| (first + j) % 5)
            .filter(|&i| g[i] > 2 && plan.probe != Some(i)
                && !plan.transfer.is_some_and(|(_, to)| to == i)
                && !plan.zero.is_some_and(|m| m.to == i))
            .min_by_key(|&i| (plan.prefix_1024[i][g[i] - 2], std::cmp::Reverse(g[i])))?;
        g[i] -= 1;
    }
    Some(g)
}

#[derive(Clone, Copy, Default)]
struct Block {
    accepted: [u32; 5],
    projected: [u32; 5],
    wall: Duration,
}

impl Block {
    fn add(&mut self, other: Self) {
        for i in 0..5 {
            self.accepted[i] += other.accepted[i];
            self.projected[i] += other.projected[i];
        }
        self.wall += other.wall;
    }

    fn slowest(self) -> u32 {
        self.accepted.into_iter().min().unwrap_or(0)
    }

    fn total(self) -> u32 {
        self.accepted.into_iter().sum()
    }

    /// Rates are ratios of committed tokens to wall time, not averages of
    /// per-wave rates. Each side contains at most 64 waves of <=16 tokens.
    fn meets(self, baseline: Self, slow_pct: u128, sum_pct: u128, lane_pct: u128) -> bool {
        if self.wall.is_zero() || baseline.wall.is_zero() {
            return false;
        }
        let at_least = |actual: u32, reference: u32, pct: u128| {
            u128::from(actual) * baseline.wall.as_nanos() * 100
                >= u128::from(reference) * self.wall.as_nanos() * pct
        };
        at_least(self.slowest(), baseline.slowest(), slow_pct)
            && at_least(self.total(), baseline.total(), sum_pct)
            && (0..5).all(|i| at_least(self.accepted[i], baseline.accepted[i], lane_pct))
    }
}

#[derive(Default)]
pub(super) struct Comparison {
    ids: [u64; 5],
    previous_end: Option<Instant>,
    rounds: usize,
    blocks: [Block; 4],
    small: bool,
    watched: usize,
    watch: Block,
    missed: bool,
}

impl Comparison {
    pub(super) fn interrupt(&mut self) {
        // Do not spend another trial on the same requests after a shortened
        // or interrupted 14-row trial. A fresh five-ID cohort can qualify.
        if self.rounds == END && !self.small {
            return;
        }
        let mut reset = Self::default();
        if self.rounds >= START_SMALL {
            reset.ids = self.ids;
            reset.rounds = END;
        }
        *self = reset;
    }

    fn rows(&self, ids: [u64; 5]) -> usize {
        if self.ids == ids && ((START_SMALL..END_SMALL).contains(&self.rounds) || self.small) {
            K3_ROWS
        } else {
            K3_WIDE_ROWS
        }
    }

    pub(super) fn prepare(
        &self, plan: &mut K3Plan, ids: [u64; 5], round: u64,
    ) -> Option<K3Shape> {
        let sorted = id_order(ids)?.map(|i| ids[i]);
        if self.ids == sorted && self.rounds == END && !self.small {
            return None;
        }
        let projected = trim(plan, round)?;
        if self.rows(sorted) == K3_ROWS {
            plan.grants = projected;
        }
        Some(K3Shape { ids, grants: plan.grants, projected })
    }

    fn baseline(&self) -> Block {
        let mut large = self.blocks[0];
        large.add(self.blocks[3]);
        large
    }

    fn decide(&self) -> bool {
        let [a, b, c, d] = self.blocks;
        // Both orderings must protect the slowest request and total rate.
        // Across the paired trials require +2% at the tail, +1% overall,
        // no individual regression and enough measured time savings to
        // repay the shadow prefix loss estimated from the wide arm.
        let mut small = b;
        small.add(c);
        let large = self.baseline();
        let shadow = Block { accepted: large.projected, wall: small.wall, ..Block::default() };
        b.meets(a, 100, 100, 0) && c.meets(d, 100, 100, 0)
            && small.meets(large, 102, 101, 100) && shadow.meets(large, 100, 100, 100)
    }

    pub(super) fn commit(
        &mut self, shape: K3Shape, lanes: [(usize, usize); 5], started: Instant, end: Instant,
    ) {
        let Some(order) = id_order(shape.ids) else { return self.interrupt() };
        let sorted = order.map(|i| shape.ids[i]);
        if self.ids != sorted {
            *self = Self { ids: sorted, ..Self::default() };
        }
        if shape.grants.iter().sum::<usize>() != self.rows(sorted)
            || lanes.iter().zip(shape.grants).any(|(&(w, n), g)| w != g || n == 0 || n > w)
            || self.previous_end.is_some_and(|last| last > started) || end <= started
        {
            return self.interrupt();
        }
        // Charge polling, scheduling, draft, verification, commit and
        // publication between consecutive successful completions exactly once.
        let wall = end.duration_since(self.previous_end.replace(end).unwrap_or(started));
        let sample = Block {
            accepted: order.map(|i| lanes[i].1 as u32),
            projected: order.map(|i| lanes[i].1.min(shape.projected[i]) as u32),
            wall,
        };

        if self.rounds == END {
            if self.small {
                self.guard(sample);
            }
            return;
        }
        let n = self.rounds;
        self.rounds += 1;
        if n < K3_WARM {
            return;
        }
        self.blocks[(n - K3_WARM) / BLOCK].add(sample);
        if self.rounds == END {
            self.small = self.decide();
            tracing::info!(request_ids = ?self.ids, block_waves = BLOCK,
                accepted_abba = ?self.blocks.map(|b| b.accepted),
                wall_us_abba = ?self.blocks.map(|b| b.wall.as_micros()),
                shadow14_from16 = ?self.baseline().projected,
                selected_rows = self.rows(self.ids), "mesh MTP packed K3 16/14/14/16 decision");
        }
    }

    fn guard(&mut self, sample: Block) {
        self.watch.add(sample);
        self.watched += 1;
        if self.watched != WATCH {
            return;
        }
        let current = std::mem::take(&mut self.watch);
        self.watched = 0;
        // No further exploratory changes. Return to the original 16 rows
        // on sustained degradation, never on one noisy window.
        let missed = !current.meets(self.baseline(), 100, 100, 95);
        if self.missed && missed {
            self.small = false;
            tracing::info!(request_ids = ?self.ids, accepted = ?current.accepted,
                wall_us = current.wall.as_micros() as u64, waves = WATCH, selected_rows = K3_WIDE_ROWS,
                "mesh MTP packed K3 guard restored 16");
        }
        self.missed = missed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{FiveRows, K3Stats, ZeroMove};

    const IDS: [u64; 5] = [1, 2, 3, 4, 5];

    fn wide() -> K3Plan {
        K3Plan {
            grants: [4, 4, 3, 3, 2],
            probe: Some(0),
            prefix_1024: [[900, 700, 500]; 5],
            transfer: Some((4, 1)),
            zero: None,
        }
    }

    #[test]
    fn mesh_r20_opt_in_needs_explicit_packed_wide_sixteen_and_current_capacity() {
        for (wide_enabled, opt_in, packed, setting, allowed) in [
            (true, true, true, "16", true),
            (false, true, true, "16", false),
            (true, false, true, "16", false),
            (true, true, false, "16", false),
            (true, true, true, "auto", false),
            (true, true, true, "14", false),
            (true, true, true, "default", false),
        ] {
            let mut stats = K3Stats::new(wide_enabled, true);
            let policy = FiveRows::new(Some(setting));
            stats.enable_comparison(&policy, opt_in, packed);
            for rows in 0..=16 {
                let mut plan = wide();
                let shape = stats.shape_target(&mut plan, IDS, rows, 0);
                assert_eq!(shape.is_some(), allowed && rows == 16);
                assert_eq!(plan, wide());
            }
        }
    }

    #[test]
    fn mesh_r20_projection_protects_probe_transfers_anchors_and_rotates_ties() {
        let mut p = wide();
        assert_eq!(trim(&p, 0), Some([4, 4, 2, 2, 2]));
        p.zero = Some(ZeroMove { from: 4, to: 1 });
        p.transfer = None;
        p.grants = [4, 4, 4, 3, 1];
        let q = trim(&p, 0).unwrap();
        assert_eq!((q[0], q[1], q[4]), (4, 4, 1));
        assert_eq!(q.iter().sum::<usize>(), 14);
        p.zero = None;
        p.grants = [4, 3, 3, 3, 3];
        assert_ne!(trim(&p, 1), trim(&p, 2));
        p.grants[0] = 3;
        assert!(trim(&p, 0).is_none());
        assert!(Comparison::default().prepare(&mut wide(), [1, 2, 3, 4, 1], 0).is_none());
    }

    fn wave(t: &mut Comparison, now: &mut Instant, n: usize, millis: u64) -> usize {
        let mut ids = IDS;
        ids.rotate_left(n % 5);
        let mut plan = wide();
        let shape = t.prepare(&mut plan, ids, n as u64).unwrap();
        let rows = plan.grants.iter().sum();
        let lanes = std::array::from_fn(|i| (plan.grants[i], if ids[i] == 2 { 1 } else { 2 }));
        let started = *now + Duration::from_millis(3);
        *now += Duration::from_millis(millis);
        t.commit(shape, lanes, started, *now);
        rows
    }

    #[test]
    fn mesh_r20_abba_uses_sorted_commits_and_full_wall_then_guard_without_reprobe() {
        let mut t = Comparison::default();
        let mut now = Instant::now();
        let mut trials = 0;
        for n in 0..END {
            let small = (START_SMALL..END_SMALL).contains(&n);
            let rows = wave(&mut t, &mut now, n, if small { 54 } else { 60 });
            assert_eq!(rows, if small { 14 } else { 16 });
            trials += usize::from(rows == 14);
        }
        assert_eq!(trials, 32);
        assert_eq!(t.rows(IDS), 14);
        assert_eq!(t.blocks[0].accepted, [32, 16, 32, 32, 32]);
        assert_eq!(t.blocks[1].wall, Duration::from_millis(54 * BLOCK as u64));
        assert_eq!(t.blocks[3].wall, Duration::from_millis(60 * BLOCK as u64));
        for n in 0..2 * WATCH {
            assert_eq!(wave(&mut t, &mut now, n, 70), 14);
        }
        assert_eq!(t.rows(IDS), 16);
        assert!(t.prepare(&mut wide(), IDS, 0).is_none());
    }

    #[test]
    fn mesh_r20_strict_paired_gain_shadow_and_per_lane_guards() {
        let a = Block {
            accepted: [20, 31, 30, 30, 31], projected: [20, 31, 30, 30, 31],
            wall: Duration::from_millis(1000),
        };
        let good = Block { wall: Duration::from_millis(930), ..a };
        let yes = |blocks| Comparison { blocks, ..Comparison::default() }.decide();
        assert!(yes([a, good, good, a]));
        assert!(!yes([a; 4]));
        // Net gain and a faster slowest lane, but one individual lane regresses.
        let uneven = Block { accepted: [23, 29, 33, 32, 32], ..a };
        assert!(!yes([a, uneven, uneven, a]));
        let second_loss = Block { wall: Duration::from_millis(1010), ..a };
        assert!(!yes([a, good, second_loss, a]));
        let projection_loss = Block { projected: [18, 31, 30, 30, 31], ..a };
        assert!(!yes([projection_loss, good, good, projection_loss]));
    }

    #[test]
    fn mesh_r20_short_wave_gap_identity_and_unverified_tails_do_not_train() {
        let mut t = Comparison::default();
        let mut now = Instant::now();
        for n in 0..START_SMALL {
            wave(&mut t, &mut now, n, 60);
        }
        let mut plan = wide();
        let small = t.prepare(&mut plan, IDS, 0).unwrap();
        let mut lanes = plan.grants.map(|w| (w, 1));
        lanes[0].0 -= 1;
        t.commit(small, lanes, now, now + Duration::from_millis(20));
        assert_eq!(t.rows(IDS), 16);
        assert_eq!(t.baseline().accepted, [0; 5]);
        assert!(t.prepare(&mut wide(), IDS, 0).is_none());

        let other = [6, 5, 4, 3, 2];
        let mut p = wide();
        let s = t.prepare(&mut p, other, 0).unwrap();
        assert_eq!(p, wide());
        t.commit(s, p.grants.map(|w| (w, 1)), now, now + Duration::from_millis(60));
        assert_eq!(t.rounds, 1);
        t.interrupt();
        assert_eq!(t.rounds, 0);
        let s = t.prepare(&mut p, other, 0).unwrap();
        t.commit(s, p.grants.map(|w| (w, 1)), now, now);
        assert_eq!(t.rounds, 0);

        t.ids = IDS;
        t.rounds = K3_WARM;
        let full = t.prepare(&mut p, IDS, 0).unwrap();
        t.commit(full, p.grants.map(|w| (w, w)), now, now + Duration::from_millis(60));
        assert_eq!(t.blocks[0].accepted, p.grants.map(|w| w as u32));
        assert_eq!(t.blocks[0].projected, [4, 4, 2, 2, 2]);
    }
}

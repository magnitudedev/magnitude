//! Admission priorities for independent mesh verification. Every history
//! lives on its request, including across queue rotations and backpressure.

#[path = "depth_params.rs"]
mod depth_params;
#[path = "k3_adapt.rs"]
mod k3_adapt;
use depth_params::{EMA_WEIGHT, PREFIX_WEIGHT, PROBE_AFTER};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const SCALE: u32 = 1024;
const _: () = assert!(EMA_WEIGHT > 0 && EMA_WEIGHT <= SCALE && PREFIX_WEIGHT <= SCALE);
const _: () = assert!(PROBE_AFTER > 0 && PROBE_AFTER <= 32);

pub(super) const K3_ROWS: usize = 14;
const K3_WIDE_ROWS: usize = 16;
const K3_WINDOW: usize = 64;
const K3_WARM: usize = 32;

/// A complete three-token draft per lane, but only four or six extra target
/// rows beyond the five anchors and five first proposals. A prefix of two
/// is legal here because the head has already generated all three tokens.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct K3Plan {
    pub(super) grants: [usize; 5],
    pub(super) probe: Option<usize>,
    pub(super) prefix_1024: [[u16; 3]; 5],
    /// One extra row transferred from a faster to a slower slot, if any.
    pub(super) transfer: Option<(usize, usize)>,
    /// Granted only after the donor has started a valid anchor-only target.
    pub(super) zero: Option<ZeroMove>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ZeroMove {
    pub(super) from: usize,
    pub(super) to: usize,
}

impl K3Plan {
    pub(super) fn move_to_anchor(&mut self, candidate: ZeroMove) {
        debug_assert_eq!(self.grants[candidate.from], 2);
        debug_assert!((2..4).contains(&self.grants[candidate.to]));
        self.grants[candidate.from] = 1;
        self.grants[candidate.to] += 1;
        self.zero = Some(candidate);
    }
}

#[cfg(test)]
pub(super) fn confident_k3(
    confidence: [Option<[f32; 3]>; 5],
    history: [&History; 5],
    round: u64,
) -> Option<K3Plan> {
    plan_k3(confidence, history, round, K3_ROWS, None)
}

pub(super) fn plan_k3(
    confidence: [Option<[f32; 3]>; 5],
    history: [&History; 5],
    round: u64,
    rows: usize,
    recent: Option<[u32; 5]>,
) -> Option<K3Plan> {
    if !matches!(rows, K3_ROWS | K3_WIDE_ROWS) {
        return None;
    }
    // A head supplies conditional token probabilities. Their product is
    // a ranking signal for a whole prefix, not a calibrated acceptance rate.
    let mut prefix_1024 = [[0; 3]; 5];
    for (row, scores) in prefix_1024.iter_mut().zip(confidence) {
        let mut prefix = SCALE as f32;
        for (out, p) in row.iter_mut().zip(scores?) {
            if !(0.0..=1.0).contains(&p) {
                return None;
            }
            prefix *= p;
            *out = prefix.round() as u16;
        }
    }

    let first = (round % 5) as usize;
    let order: [usize; 5] = std::array::from_fn(|i| (first + i) % 5);
    let mut grants = [2; 5];
    // Reserve at most one overdue full-chain probe. This also probes K2
    // when a weak lane has not won either extra row. Oldest first, with
    // ties rotating in original request order.
    let probe = order.into_iter()
        .filter(|&i| history[i].missed[2] >= PROBE_AFTER)
        .min_by_key(|&i| std::cmp::Reverse(history[i].missed[2]));
    if let Some(i) = probe {
        grants[i] = 4;
    }

    // A deficit of half a token per round gets a 50% boost. The bound
    // prevents a consistently poor tail from claiming most of the rows.
    let mean = history.iter().map(|h| h.recent()).sum::<u32>() / 5;
    let weight = history.map(|h| SCALE + mean.saturating_sub(h.recent()).min(SCALE / 2));
    // The weighted prefix scores cannot increase with depth. Buy one
    // marginal row at a time, preferring a shallower lane on equal scores.
    for _ in grants.iter().sum::<usize>()..rows {
        let i = order.into_iter().filter(|&i| grants[i] < 4).min_by_key(|&i| {
            let gain = u32::from(prefix_1024[i][grants[i] - 1]) * weight[i];
            (std::cmp::Reverse(gain), grants[i])
        })?;
        grants[i] += 1;
    }
    let transfer = recent.and_then(|accepted| {
        balance_tail(&mut grants, &prefix_1024, probe, order, accepted)
    });
    Some(K3Plan { grants, probe, prefix_1024, transfer, zero: None })
}

/// Preserve the short-term allocation and the overdue probe. At most one
/// marginal row can move, and only from a request ahead of the group mean.
/// The largest deficit over the window gets the first useful prefix.
fn balance_tail(
    grants: &mut [usize; 5],
    prefix: &[[u16; 3]; 5],
    probe: Option<usize>,
    mut order: [usize; 5],
    accepted: [u32; 5],
) -> Option<(usize, usize)> {
    let total = accepted.iter().sum::<u32>();
    if total == 0 {
        return None;
    }
    let extra_score = (0..5).map(|i| {
        prefix[i][1..grants[i] - 1].iter().copied().map(u32::from).sum::<u32>()
    }).sum::<u32>();
    // On equal marginal cost, take the row from the faster request.
    let from = order.into_iter()
        .filter(|&i| grants[i] > 2 && Some(i) != probe && 5 * accepted[i] > total)
        .min_by_key(|&i| (prefix[i][grants[i] - 2], std::cmp::Reverse(accepted[i])))?;
    let cost = u32::from(prefix[from][grants[from] - 2]);
    order.sort_by_key(|&i| accepted[i]);
    for to in order {
        if 5 * accepted[to] >= total || grants[to] == 4 {
            continue;
        }
        let gain = u32::from(prefix[to][grants[to] - 1]);
        // A 5% relative deficit can spend up to 20% of this row's score.
        // Cap the loss at one third of that row and 5% of the entire
        // extra-prefix score. These are confidence guards, never rewards.
        let deficit = total - 5 * accepted[to];
        let allowed = (4 * deficit * cost / total).min(cost / 3).min(extra_score / 20);
        if gain != 0 && gain + allowed >= cost {
            grants[from] -= 1;
            grants[to] += 1;
            return Some((from, to));
        }
    }
    None
}

/// Count only real target rows, after the entire batch commits. The
/// acceptance of an unverified suffix is unknown even on a perfect prefix.
#[derive(Default)]
pub(super) struct K3Stats {
    pub(super) wide: bool,
    pub(super) balance: bool,
    pub(super) zero: bool,
    pub(super) rounds: u64,
    pub(super) fallbacks: u64,
    pub(super) probes: u64,
    pub(super) verified: [u64; 3],
    pub(super) accepted: [u64; 3],
    pub(super) elapsed: Duration,
    pub(super) rows16_total: u64,
    recent: RecentFive,
    comparison: Option<Box<k3_adapt::Comparison>>,
}

/// A proposal for one complete, originally admitted 16-row K3 wave. Held
/// locally until the verifier and all five request owners commit.
pub(super) struct K3Shape {
    pub(super) ids: [u64; 5],
    grants: [usize; 5],
    projected: [usize; 5],
}

impl K3Stats {
    pub(super) fn new(wide: bool, balance: bool) -> Self {
        Self { wide, balance, ..Self::default() }
    }

    pub(super) fn enable_comparison(&mut self, policy: &FiveRows, opt_in: bool, packed: bool) {
        // Actual physical capacity is rechecked on every admission.
        self.comparison = (opt_in && packed
            && policy.k3_rows(K3_WIDE_ROWS, self.wide) == Some(K3_WIDE_ROWS))
            .then(Box::default);
    }

    pub(super) fn shape_target(
        &self, plan: &mut K3Plan, ids: [u64; 5], admitted: usize, round: u64,
    ) -> Option<K3Shape> {
        if admitted != K3_WIDE_ROWS {
            return None;
        }
        self.comparison.as_ref()?.prepare(plan, ids, round)
    }

    pub(super) fn observe_shape(
        &mut self, shape: Option<K3Shape>, lanes: [(usize, usize); 5], started: Instant,
    ) {
        if let Some(trial) = &mut self.comparison {
            if let Some(shape) = shape {
                trial.commit(shape, lanes, started, Instant::now());
            } else {
                trial.interrupt();
            }
        }
    }

    pub(super) fn interrupt_comparison(&mut self) {
        if let Some(trial) = &mut self.comparison {
            trial.interrupt();
        }
    }

    pub(super) fn balance_input(&self, ids: [u64; 5]) -> Option<[u32; 5]> {
        if !self.balance {
            return None;
        }
        self.recent_input(ids)
    }

    fn recent_input(&self, ids: [u64; 5]) -> Option<[u32; 5]> {
        if self.recent.samples.len() < K3_WARM {
            return None;
        }
        let order = id_order(ids)?;
        if self.recent.ids != order.map(|i| ids[i]) {
            return None;
        }
        let mut accepted = [0; 5];
        for (slot, total) in order.into_iter().zip(self.recent.accepted) {
            accepted[slot] = total;
        }
        Some(accepted)
    }

    /// Consider a single exchange *after* K1..K3 allocation. Compare
    /// unconditional prefix scores, because reaching the additional row
    /// requires the entire earlier prefix. Never take from the slowest
    /// request on either horizon or undo a preceding balance transfer.
    pub(super) fn zero_candidate(
        &self,
        plan: &K3Plan,
        ids: [u64; 5],
        history: [&History; 5],
        round: u64,
    ) -> Option<ZeroMove> {
        if !self.zero || plan.transfer.is_some() || plan.zero.is_some() {
            return None;
        }
        let totals = self.recent_input(ids)?;
        let total = totals.iter().sum::<u32>();
        let slowest = *totals.iter().min()?;
        let short_sum = history.iter().map(|h| h.recent()).sum::<u32>();
        let first = (round % 5) as usize;
        let order: [usize; 5] = std::array::from_fn(|i| (i + first) % 5);
        let margin = self.recent.samples.len() as u32 / 16;
        let from = order.into_iter().filter(|&i| {
            plan.grants[i] == 2 && plan.probe != Some(i)
                && 5 * totals[i] >= total + 5 * margin
                && 5 * history[i].recent() > short_sum
                && u32::from(plan.prefix_1024[i][0]) <= SCALE / 4
                && !self.recent.samples.iter().rev().take(4)
                    .any(|s| s.zero_from == Some(ids[i]))
        }).min_by_key(|&i| (plan.prefix_1024[i][0], std::cmp::Reverse(totals[i])))?;
        let cost = u32::from(plan.prefix_1024[from][0]);
        let to = order.into_iter().filter(|&i| {
            totals[i] == slowest && (2..4).contains(&plan.grants[i])
        }).max_by_key(|&i| plan.prefix_1024[i][plan.grants[i] - 1])?;
        let gain = u32::from(plan.prefix_1024[to][plan.grants[to] - 1]);
        (gain >= (SCALE / 4).max(cost + SCALE / 8)).then_some(ZeroMove { from, to })
    }

    pub(super) fn interrupt(&mut self) {
        self.interrupt_comparison();
        self.recent.samples.clear();
        self.recent.accepted = [0; 5];
        self.recent.rounds = 0;
    }

    /// All consecutive five-request target commits, including ordinary
    /// mixed-head fallback for the same requests. Store samples in ID order,
    /// so a queue rotation cannot move a deficit onto a different request.
    pub(super) fn observe_five(
        &mut self,
        ids: [u64; 5],
        lanes: [(usize, usize); 5],
        plan: Option<&K3Plan>,
        started: Instant,
    ) -> Option<FiveReport> {
        let Some(order) = id_order(ids) else {
            self.interrupt();
            return None;
        };
        let sorted = order.map(|i| ids[i]);
        if self.recent.ids != sorted {
            self.interrupt();
            self.recent.ids = sorted;
        }
        let sample = FiveSample {
            started,
            width: order.map(|i| lanes[i].0 as u32),
            accepted: order.map(|i| lanes[i].1 as u32),
            controlled: plan.is_some(),
            moved: plan.is_some_and(|p| p.transfer.is_some()),
            zero_from: plan.and_then(|p| p.zero.map(|m| ids[m.from])),
            zero_verified: plan.is_some_and(|p| p.zero.is_some_and(|m| lanes[m.to].0 == p.grants[m.to])),
            zero_accepted: plan.is_some_and(|p| p.zero.is_some_and(|m| lanes[m.to].1 == p.grants[m.to])),
        };
        self.rows16_total += u64::from(sample.full_width());
        let window = &mut self.recent;
        if window.samples.len() == K3_WINDOW {
            let oldest = window.samples.pop_front().expect("full five-lane window");
            for (sum, n) in window.accepted.iter_mut().zip(oldest.accepted) {
                *sum -= n;
            }
        }
        for (sum, n) in window.accepted.iter_mut().zip(sample.accepted) {
            *sum += n;
        }
        window.samples.push_back(sample);
        window.rounds += 1;
        if window.rounds > 3 && window.rounds % K3_WARM as u64 != 0 {
            return None;
        }
        Some(window.report())
    }

    pub(super) fn record(&mut self, plan: &K3Plan, lanes: [(usize, usize); 5], elapsed: Duration) {
        self.rounds += 1;
        self.probes += u64::from(plan.probe.is_some());
        self.elapsed += elapsed;
        for ((width, accepted), grant) in lanes.into_iter().zip(plan.grants) {
            debug_assert!((1..=width).contains(&accepted) && width <= grant);
            for k in 1..width {
                self.verified[k - 1] += 1;
                self.accepted[k - 1] += u64::from(accepted > k);
            }
        }
    }
}

fn id_order(ids: [u64; 5]) -> Option<[usize; 5]> {
    let mut order = [0, 1, 2, 3, 4];
    order.sort_unstable_by_key(|&i| ids[i]);
    order.windows(2).all(|pair| ids[pair[0]] != ids[pair[1]]).then_some(order)
}

struct FiveSample {
    started: Instant,
    width: [u32; 5],
    accepted: [u32; 5],
    controlled: bool,
    moved: bool,
    zero_from: Option<u64>,
    zero_verified: bool,
    zero_accepted: bool,
}

impl FiveSample {
    fn full_width(&self) -> bool {
        self.width.iter().sum::<u32>() == K3_WIDE_ROWS as u32
    }
}

#[derive(Default)]
struct RecentFive {
    ids: [u64; 5],
    samples: VecDeque<FiveSample>,
    accepted: [u32; 5],
    rounds: u64,
}

pub(super) struct FiveReport {
    pub(super) ids: [u64; 5],
    pub(super) rounds: u64,
    pub(super) samples: usize,
    pub(super) accepted: [u32; 5],
    pub(super) widths: [u32; 5],
    pub(super) rows16: usize,
    pub(super) controlled: usize,
    pub(super) controlled16: usize,
    pub(super) transfers: usize,
    pub(super) zero_moves: usize,
    pub(super) zero_verified: usize,
    pub(super) zero_accepted: usize,
    pub(super) elapsed: Duration,
}

impl RecentFive {
    fn report(&self) -> FiveReport {
        let mut widths = [0; 5];
        for sample in &self.samples {
            for (total, w) in widths.iter_mut().zip(sample.width) {
                *total += w;
            }
        }
        FiveReport {
            ids: self.ids,
            rounds: self.rounds,
            samples: self.samples.len(),
            accepted: self.accepted,
            widths,
            rows16: self.samples.iter().filter(|s| s.full_width()).count(),
            controlled: self.samples.iter().filter(|s| s.controlled).count(),
            controlled16: self.samples.iter().filter(|s| s.controlled && s.full_width()).count(),
            transfers: self.samples.iter().filter(|s| s.moved).count(),
            zero_moves: self.samples.iter().filter(|s| s.zero_from.is_some()).count(),
            zero_verified: self.samples.iter().filter(|s| s.zero_verified).count(),
            zero_accepted: self.samples.iter().filter(|s| s.zero_accepted).count(),
            elapsed: self.samples.front().expect("active five-lane window").started.elapsed(),
        }
    }
}

/// A logical pre-draft budget for exactly five lanes. Physical graph and
/// expert-bank capacities, prefill and all other lane counts are unchanged.
pub(super) struct FiveRows {
    fixed: usize,
    explicit_16: bool,
    auto: Option<Trial>,
}

#[derive(Default)]
struct Window {
    accepted: [usize; 5],
    wall: Duration,
}

impl Window {
    fn slowest_rate(&self) -> f64 {
        *self.accepted.iter().min().unwrap() as f64 / self.wall.as_secs_f64()
    }
}

#[derive(Default)]
struct Trial {
    ids: [u64; 5],
    rounds: usize,
    prefer_14: bool,
    small: Window,
    large: Window,
}

impl Trial {
    // Allow initial 16-row stage calibration, then compare equal-length
    // 16/14/14/16 blocks. Hold the winner to limit graph churn.
    const WARM: usize = 24;
    const BLOCK: usize = 24;
    const END: usize = Self::WARM + 4 * Self::BLOCK;
    const HOLD: usize = 128;

    fn rows(&self) -> usize {
        let probe_14 = (Self::WARM + Self::BLOCK..Self::WARM + 3 * Self::BLOCK)
            .contains(&self.rounds);
        if probe_14 || (self.rounds >= Self::END && self.prefer_14) { 14 } else { 16 }
    }
}

impl FiveRows {
    pub(super) fn new(setting: Option<&str>) -> Self {
        let fixed = match setting {
            Some("10") => 10,
            Some("12") => 12,
            Some("14") => 14,
            _ => 16,
        };
        Self {
            fixed, explicit_16: setting == Some("16"),
            auto: (setting == Some("auto")).then(Trial::default),
        }
    }

    /// A 16-row target requires both explicit opt-ins and all physical
    /// capacity. Preserve the 14-row K3 path when only 14 or 15 fit.
    pub(super) fn k3_rows(&self, capacity: usize, wide: bool) -> Option<usize> {
        let admitted = self.fixed.min(capacity);
        if self.adaptive() || admitted < K3_ROWS {
            None
        } else if wide && self.explicit_16 && admitted >= K3_WIDE_ROWS {
            Some(K3_WIDE_ROWS)
        } else {
            Some(K3_ROWS)
        }
    }

    pub(super) fn adaptive(&self) -> bool {
        self.auto.is_some()
    }

    pub(super) fn budget(&mut self, capacity: usize, mut ids: [u64; 5]) -> usize {
        let Some(t) = &mut self.auto else { return capacity.min(self.fixed); };
        ids.sort_unstable();
        if t.ids != ids || capacity < 16 {
            *t = Trial { ids, ..Trial::default() };
        }
        capacity.min(t.rows())
    }

    /// A short verification, partial wave or rollback is not a sample of
    /// the requested shape. Compare the slowest request over each window,
    /// not the sum of per-round minima (the slowest lane can change).
    pub(super) fn observe(
        &mut self,
        rows: usize,
        mut lanes: [(u64, usize); 5],
        elapsed: Duration,
    ) -> Option<(f64, f64, usize)> {
        let t = self.auto.as_mut()?;
        if elapsed.is_zero() || rows != t.rows() {
            return None;
        }
        lanes.sort_unstable_by_key(|&(id, _)| id);
        if lanes.map(|(id, _)| id) != t.ids {
            return None;
        }
        let round = t.rounds;
        t.rounds += 1;
        if t.rounds == Trial::END + Trial::HOLD {
            t.rounds = Trial::WARM;
        }
        // Discard the first observation of each block symmetrically so
        // first-use graph admission does not dominate a short comparison.
        if !(Trial::WARM..Trial::END).contains(&round)
            || (round - Trial::WARM) % Trial::BLOCK == 0
        {
            return None;
        }
        let window = if rows == 14 { &mut t.small } else { &mut t.large };
        for (total, (_, accepted)) in window.accepted.iter_mut().zip(lanes) {
            *total += accepted;
        }
        window.wall += elapsed;
        if t.rounds != Trial::END {
            return None;
        }
        let small = std::mem::take(&mut t.small).slowest_rate();
        let large = std::mem::take(&mut t.large).slowest_rate();
        if small > large * 1.04 {
            t.prefer_14 = true;
        } else if large > small * 1.04 {
            t.prefer_14 = false;
        }
        Some((small, large, t.rows()))
    }
}

#[derive(Clone, Copy)]
pub(super) struct History {
    // Probability of accepting at least k proposals, indexed by k - 1.
    survival: [u16; 15],
    missed: [u8; 15],
    // Five-lane feedback only. Fraction of grants that actually delivered
    // proposal k, and accepted tokens per round including the anchor, Q10.
    delivered: [u16; 15],
    recent: u32,
}

impl Default for History {
    fn default() -> Self {
        Self { survival: [512; 15], missed: [0; 15], delivered: [512; 15], recent: 2 * SCALE }
    }
}

impl History {
    /// Overdue probes take precedence, oldest first. The worker supplies
    /// fair_mean only for a five-lane wave with fair depth enabled.
    pub(super) fn priority(&self, previous: usize, proposals: usize, fair_mean: Option<u32>) -> (u8, u32) {
        let score = if fair_mean.is_some() && (previous, proposals) == (1, 2) {
            // All lanes have K1. Spend each extra row on a request that
            // recently committed fewer tokens. Equal scores retain the
            // worker's rotating order via its stable sort.
            u32::MAX - self.recent
        } else if let Some(group) = fair_mean {
            // K1 -> K3 buys proposals 2 and 3 only. The first proposal is
            // already funded and only bounds stale estimates of deeper rows.
            let tail = &self.delivered[previous..proposals];
            let marginal = tail.iter().map(|&p| u32::from(p.min(self.delivered[0]))).sum::<u32>()
                / tail.len() as u32;
            // At most a 50% boost. A lane earning less than two thirds of
            // another's marginal yield cannot displace it except on probes.
            let boost = (group.saturating_sub(self.recent) * SCALE / group.max(1)).min(SCALE / 2);
            marginal * (SCALE + boost)
        } else {
            let tail = &self.survival[previous..proposals];
            let mean = tail.iter().copied().map(u32::from).sum::<u32>() / tail.len() as u32;
            PREFIX_WEIGHT * u32::from(self.survival[0]) + (SCALE - PREFIX_WEIGHT) * mean
        };
        let wait = self.missed[proposals - 1];
        (if wait >= PROBE_AFTER { wait } else { 0 }, score)
    }

    pub(super) fn recent(&self) -> u32 {
        self.recent
    }

    pub(super) fn fair_snapshot(&self) -> ([u16; 3], u32) {
        ([self.delivered[0], self.delivered[1], self.delivered[2]], self.recent)
    }

    /// Update only after committing a five-lane wave. A grant that the
    /// controller shortened produced no extra tokens at the omitted depths.
    /// This measures realized return on a grant, separately from the draft
    /// survival statistics below. Never update a depth that was not funded.
    pub(super) fn commit_fair(&mut self, granted: usize, accepted: usize) {
        debug_assert!((1..=granted).contains(&accepted) && granted <= 16);
        self.recent = (7 * self.recent + accepted as u32 * SCALE + 4) / 8;
        for (k, p) in (1..granted).zip(&mut self.delivered) {
            let sample = if accepted > k { SCALE } else { 0 };
            *p = ((3 * u32::from(*p) + sample + 2) / 4) as u16;
        }
    }

    pub(super) fn snapshot(&self) -> ([u16; 3], u8) {
        ([self.survival[0], self.survival[1], self.survival[2]], self.missed[2])
    }

    /// All three counts include the anchor. A shortened pass teaches us
    /// nothing about untested rows. A grant still counts as a chance to
    /// probe, even if the controller declined to draft at that depth.
    pub(super) fn commit(&mut self, granted: usize, width: usize, accepted: usize) {
        debug_assert!((1..=width).contains(&accepted) && width <= granted && granted <= 16);
        for (k, wait) in (1..).zip(&mut self.missed) {
            *wait = if k < granted { 0 } else { wait.saturating_add(1) };
        }
        for (k, p) in (1..width).zip(&mut self.survival) {
            let sample = if accepted > k { SCALE } else { 0 };
            let weighted = (SCALE - EMA_WEIGHT) * u32::from(*p) + EMA_WEIGHT * sample;
            *p = ((weighted + SCALE / 2) / SCALE) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::mesh_mtp_budgets;

    fn zero_fixture(rows: usize) -> (K3Stats, K3Plan, [History; 5]) {
        let mut h = [History::default(); 5];
        h[0].recent = 3 * SCALE;
        h[4].recent = SCALE;
        let p = [[0.125, 0.2, 0.1], [1.0, 1.0, 0.95], [1.0, 1.0, 0.9],
            [1.0, 1.0, 0.05], [1.0, 0.6, 0.55]].map(Some);
        let plan = plan_k3(p, h.each_ref(), 0, rows, None).unwrap();
        let mut stats = K3Stats::new(rows == 16, true);
        for _ in 0..K3_WARM {
            let _ = stats.observe_five([1, 2, 3, 4, 5],
                [(3, 3), (3, 2), (3, 2), (3, 2), (2, 1)], None, Instant::now());
        }
        (stats, plan, h)
    }

    #[test]
    fn mesh_r17_zero_requires_explicit_opt_in_and_helps_only_the_slowest() {
        let ids = [1, 2, 3, 4, 5];
        for rows in [14, 16] {
            let (mut stats, mut plan, h) = zero_fixture(rows);
            assert_eq!(stats.zero_candidate(&plan, ids, h.each_ref(), 0), None);
            stats.zero = true;
            let offer = stats.zero_candidate(&plan, ids, h.each_ref(), 0).unwrap();
            assert_eq!(offer, ZeroMove { from: 0, to: 4 });
            let before = plan.grants;
            plan.move_to_anchor(offer);
            assert_eq!(plan.grants[0], 1);
            assert_eq!(plan.grants[4], before[4] + 1);
            assert_eq!(plan.grants[1..4], before[1..4]);
            assert_eq!(plan.grants.iter().sum::<usize>(), rows);
            assert_eq!(stats.zero_candidate(&plan, ids, h.each_ref(), 0), None);
        }
    }

    #[test]
    fn mesh_r17_zero_rejects_weak_gain_slow_donor_probe_and_prior_transfer() {
        let ids = [1, 2, 3, 4, 5];
        let (mut stats, mut plan, mut h) = zero_fixture(16);
        stats.zero = true;
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_some());
        plan.transfer = Some((1, 4));
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_none());
        plan.transfer = None;
        plan.probe = Some(0);
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_none());
        plan.probe = None;
        h[0].recent = SCALE;
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_none());
        h[0].recent = 3 * SCALE;
        assert!(stats.zero_candidate(&plan, [5, 2, 3, 4, 1], h.each_ref(), 0).is_none());
        plan.prefix_1024[0][0] = 250;
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_none());
        plan.prefix_1024[0][0] = 100;
        plan.prefix_1024[4][2] = 130;
        assert!(stats.zero_candidate(&plan, ids, h.each_ref(), 0).is_none());
    }

    #[test]
    fn mesh_r17_zero_cooldown_tracks_requests_and_counts_only_real_recipient_rows() {
        let ids = [1, 2, 3, 4, 5];
        let (mut stats, mut plan, h) = zero_fixture(16);
        stats.zero = true;
        let offer = stats.zero_candidate(&plan, ids, h.each_ref(), 0).unwrap();
        let (mut rotated, rotated_history) = (plan.grants, h);
        plan.move_to_anchor(offer);
        let mut short = plan.grants.map(|w| (w, 1));
        short[4].0 -= 1;
        let _ = stats.observe_five(ids, short, Some(&plan), Instant::now());
        let report = stats.recent.report();
        assert_eq!((report.zero_moves, report.zero_verified, report.zero_accepted), (1, 0, 0));
        let (_, mut retry, _) = zero_fixture(16);
        rotated.rotate_left(1);
        retry.grants = rotated;
        retry.prefix_1024.rotate_left(1);
        let mut rotated_history = rotated_history;
        rotated_history.rotate_left(1);
        let next = [2, 3, 4, 5, 1];
        for _ in 0..4 {
            assert!(stats.zero_candidate(&retry, next, rotated_history.each_ref(), 1).is_none());
            let _ = stats.observe_five(next, [(3, 2), (3, 2), (3, 2), (2, 1), (3, 3)], None, Instant::now());
        }
        assert_eq!(stats.zero_candidate(&retry, next, rotated_history.each_ref(), 1),
            Some(ZeroMove { from: 4, to: 3 }));
        let _ = stats.observe_five(ids, plan.grants.map(|w| (w, 1)), Some(&plan), Instant::now());
        let _ = stats.observe_five(ids, plan.grants.map(|w| (w, w)), Some(&plan), Instant::now());
        let report = stats.recent.report();
        assert_eq!((report.zero_moves, report.zero_verified, report.zero_accepted), (3, 2, 1));
        assert!(stats.zero_candidate(&retry, [2, 3, 4, 5, 99], rotated_history.each_ref(), 1).is_none());
        stats.interrupt();
        assert!(stats.zero_candidate(&retry, next, rotated_history.each_ref(), 1).is_none());
    }

    #[test]
    fn mesh_r15_k3_wide_requires_explicit_rows_and_admitted_capacity() {
        let policy = FiveRows::new(Some("16"));
        for (capacity, expected) in [
            (0, None), (13, None), (14, Some(14)), (15, Some(14)),
            (16, Some(16)), (32, Some(16)),
        ] {
            assert_eq!(policy.k3_rows(capacity, true), expected);
        }
        assert_eq!(policy.k3_rows(16, false), Some(14));
        for setting in [None, Some("14"), Some("15"), Some("invalid")] {
            assert_eq!(FiveRows::new(setting).k3_rows(16, true), Some(14));
        }
        for setting in ["10", "12", "auto"] {
            assert_eq!(FiveRows::new(Some(setting)).k3_rows(16, true), None);
        }
    }

    #[test]
    fn mesh_r15_k3_more_rows_buy_real_prefixes_and_preserve_legacy_grants() {
        let h = [History::default(); 5];
        let p = [Some([1.0, 0.75, 0.5]); 5];
        for round in 0..5 {
            let old = confident_k3(p, h.each_ref(), round).unwrap();
            let wide = plan_k3(p, h.each_ref(), round, 16, None).unwrap();
            assert_eq!(old.grants.iter().sum::<usize>(), 14);
            assert_eq!(wide.grants.iter().sum::<usize>(), 16);
            assert_eq!(wide.grants[round as usize], 4);
            assert!(wide.grants.into_iter().all(|n| (3..=4).contains(&n)));
            assert!(wide.grants.into_iter().zip(old.grants).all(|(a, b)| a >= b));
            assert_eq!(wide.transfer, None);
        }
        for rows in [10, 13, 15, 17, 20] {
            assert!(plan_k3(p, h.each_ref(), 0, rows, None).is_none());
        }
        let mut partial = p;
        partial[3] = None;
        assert!(plan_k3(partial, h.each_ref(), 0, 16, Some([100; 5])).is_none());
    }

    #[test]
    fn mesh_r15_k3_balance_lends_only_one_economic_row_to_the_slowest() {
        let h = [History::default(); 5];
        let mut p = [Some([1.0, 0.5, 0.8]); 5];
        p[0] = Some([1.0, 0.5, 0.9]);
        let baseline = plan_k3(p, h.each_ref(), 0, 16, None).unwrap();
        assert_eq!(baseline.grants, [4, 3, 3, 3, 3]);
        let totals = Some([175, 160, 160, 160, 145]);
        let adjusted = plan_k3(p, h.each_ref(), 0, 16, totals).unwrap();
        assert_eq!(adjusted.transfer, Some((0, 4)));
        assert_eq!(adjusted.grants, [3, 3, 3, 3, 4]);
        // A tiny deficit does not justify paying for that same row.
        let near = Some([161, 160, 160, 160, 159]);
        assert_eq!(plan_k3(p, h.each_ref(), 0, 16, near).unwrap(), baseline);
        // A very weak or unreachable third token cannot earn a transfer.
        for weak in [0.0, 0.1] {
            p[4] = Some([1.0, 0.5, weak]);
            let plan = plan_k3(p, h.each_ref(), 0, 16, totals).unwrap();
            assert_eq!(plan.transfer, None);
        }
    }

    #[test]
    fn mesh_r15_k3_balance_protects_probes_and_limits_group_score_loss() {
        let mut h = [History::default(); 5];
        h[0].missed[2] = PROBE_AFTER;
        let totals = Some([190, 160, 160, 160, 130]);
        let plan = plan_k3([Some([1.0; 3]); 5], h.each_ref(), 0, 16, totals).unwrap();
        assert_eq!(plan.probe, Some(0));
        assert_eq!(plan.grants[0], 4);
        assert_eq!(plan.transfer, None);

        // Dropping 200 of 1,610 total marginal points exceeds the group
        // guard even though this one row would keep over two thirds.
        let prefix = [[1024, 800, 750], [50, 50, 0], [10, 10, 0], [0; 3], [750, 550, 0]];
        let mut grants = [4, 3, 3, 2, 2];
        assert_eq!(balance_tail(&mut grants, &prefix, None, [0, 1, 2, 3, 4], totals.unwrap()), None);
        assert_eq!(grants, [4, 3, 3, 2, 2]);
    }

    #[test]
    fn mesh_r15_k3_balance_tracks_identity_and_resets_on_mixed_membership_or_gap() {
        let ids = [11, 12, 13, 14, 15];
        let rotated = [13, 14, 15, 11, 12];
        let replacement = [11, 12, 13, 14, 99];
        let actual = [(4, 4), (3, 3), (3, 2), (3, 2), (3, 1)];
        let mut stats = K3Stats::new(true, true);
        for _ in 0..32 {
            assert_eq!(stats.balance_input(ids), None);
            let _ = stats.observe_five(ids, actual, None, Instant::now());
        }
        assert_eq!(stats.balance_input(rotated), Some([64, 64, 32, 128, 96]));
        assert_eq!(stats.balance_input(replacement), None);
        assert_eq!(stats.balance_input([11, 11, 13, 14, 15]), None);
        stats.balance = false;
        assert_eq!(stats.balance_input(ids), None);
        stats.balance = true;
        let report = stats.observe_five(replacement, actual, None, Instant::now()).unwrap();
        assert_eq!(report.samples, 1);
        assert_eq!(report.ids, replacement);
        assert_eq!(report.accepted, [4, 3, 2, 2, 1]);
        assert_eq!(stats.balance_input(ids), None);
        stats.interrupt();
        assert!(stats.recent.samples.is_empty());
        assert_eq!(stats.recent.accepted, [0; 5]);
    }

    #[test]
    fn mesh_r15_k3_last_64_count_only_observed_rows_and_commits() {
        let ids = [11, 12, 13, 14, 15];
        let h = [History::default(); 5];
        let p = plan_k3([Some([1.0; 3]); 5], h.each_ref(), 0, 16, None).unwrap();
        assert_eq!(p.grants, [4, 3, 3, 3, 3]);
        let mut stats = K3Stats::new(true, true);
        let mut last = None;
        for n in 0..96 {
            let (lanes, plan) = match n {
                0..=31 => ([(4, 4), (3, 3), (3, 3), (3, 3), (3, 3)], None),
                32..=63 => ([(3, 3), (3, 1), (3, 2), (3, 1), (2, 2)], Some(&p)),
                _ => ([(4, 1), (3, 1), (3, 1), (3, 1), (3, 1)], Some(&p)),
            };
            last = stats.observe_five(ids, lanes, plan, Instant::now());
            if n == 63 {
                let report = last.as_ref().unwrap();
                assert_eq!((report.controlled, report.controlled16, report.rows16), (32, 0, 32));
            }
        }
        let report = last.unwrap();
        assert_eq!(report.samples, 64);
        assert_eq!(report.widths, [224, 192, 192, 192, 160]);
        assert_eq!(report.accepted, [128, 64, 96, 64, 96]);
        assert_eq!((report.controlled, report.controlled16, report.rows16), (64, 32, 32));
        assert_eq!(stats.rows16_total, 64);
        assert_eq!(stats.balance_input(ids), Some(report.accepted));
    }

    #[test]
    fn mesh_r13_k3_buys_contiguous_prefixes_by_current_confidence() {
        let h = [History::default(); 5];
        let scores = [
            [1.0, 1.0, 0.875], [1.0, 0.75, 0.1], [0.5, 1.0, 0.5],
            [0.25, 1.0, 1.0], [1.0, 0.125, 1.0],
        ];
        let plan = confident_k3(scores.map(Some), h.each_ref(), 4).unwrap();
        assert_eq!(plan.prefix_1024[2], [512, 512, 256]);
        assert_eq!(plan.grants, [4, 3, 3, 2, 2]);
        assert_eq!(plan.probe, None);
        assert_eq!(plan.grants.iter().sum::<usize>(), 14);
        let mut swapped = scores;
        swapped.swap(0, 3);
        assert_eq!(confident_k3(swapped.map(Some), h.each_ref(), 4).unwrap().grants, [2, 3, 3, 4, 2]);
    }

    #[test]
    fn mesh_r13_k3_missing_or_invalid_confidence_uses_fallback() {
        let h = [History::default(); 5];
        for bad in [None, Some(f32::NAN), Some(f32::INFINITY), Some(-0.01), Some(1.01)] {
            let mut scores = [Some([0.5; 3]); 5];
            scores[3] = bad.map(|p| [0.5, p, 0.5]);
            assert!(confident_k3(scores, h.each_ref(), 0).is_none());
        }
    }

    #[test]
    fn mesh_r13_k3_rotates_ties_and_bounds_slowest_lane_compensation() {
        let mut h = [History::default(); 5];
        let mut p = [Some([1.0, 0.5, 0.0]); 5];
        assert_eq!(confident_k3(p, h.each_ref(), 0).unwrap().grants, [3, 3, 3, 3, 2]);
        assert_eq!(confident_k3(p, h.each_ref(), 1).unwrap().grants, [2, 3, 3, 3, 3]);
        h[4].recent = SCALE;
        p[4] = Some([1.0, 0.4, 0.0]);
        assert_eq!(confident_k3(p, h.each_ref(), 0).unwrap().grants, [3, 3, 3, 2, 3]);
        p[4] = Some([1.0, 0.25, 0.0]);
        assert_eq!(confident_k3(p, h.each_ref(), 0).unwrap().grants, [3, 3, 3, 3, 2]);
    }

    #[test]
    fn mesh_r13_k3_oldest_probe_and_unverified_tail_accounting() {
        let mut h = [History::default(); 5];
        h[3].missed[2] = PROBE_AFTER;
        h[4].missed[2] = PROBE_AFTER + 1;
        let p = [Some([1.0; 3]), Some([1.0; 3]), Some([0.0; 3]), Some([0.0; 3]), Some([0.0; 3])];
        let plan = confident_k3(p, h.each_ref(), 0).unwrap();
        assert_eq!(plan.probe, Some(4));
        assert_eq!(plan.grants, [3, 3, 2, 2, 4]);
        let mut stats = K3Stats::default();
        // Last lane stops after one proposal despite a full probe grant.
        let actual = [(3, 3), (3, 1), (2, 2), (2, 1), (2, 2)];
        stats.record(&plan, actual, Duration::from_millis(50));
        assert_eq!(stats.verified, [5, 2, 0]);
        assert_eq!(stats.accepted, [3, 1, 0]);
        for (lane, (width, accepted)) in h.iter_mut().zip(actual) {
            lane.commit(width, width, accepted);
            lane.commit_fair(width, accepted);
        }
        assert_eq!(h[4].missed[2], PROBE_AFTER + 2);
        assert_eq!(h[4].survival[1..3], [512; 2]);
        assert_eq!(h[4].delivered[1..3], [512; 2]);
    }

    #[test]
    fn mesh_r13_k3_permanently_low_scores_still_receive_probes() {
        let mut h = [History::default(); 5];
        let p = [Some([1.0; 3]), Some([1.0; 3]), Some([0.0; 3]), Some([0.0; 3]), Some([0.0; 3])];
        let mut full = [0; 5];
        for round in 0..64 {
            let plan = confident_k3(p, h.each_ref(), round).unwrap();
            assert_eq!(plan.grants.iter().sum::<usize>(), 14);
            for (i, rows) in plan.grants.into_iter().enumerate() {
                assert!((2..=4).contains(&rows));
                full[i] += usize::from(rows == 4);
                h[i].commit(rows, rows, 1);
                h[i].commit_fair(rows, 1);
            }
        }
        assert!(full.iter().all(|&n| n >= 2));
    }

    fn five(history: &[History; 5], round: u64, rows: usize) -> Vec<usize> {
        let refs = history.each_ref();
        mesh_mtp_budgets(rows, 32, 15, &[15; 5], round, Some(&refs), false).unwrap()
    }

    fn fair(history: &[History; 5], round: u64, rows: usize) -> Vec<usize> {
        mesh_mtp_budgets(rows, 32, 15, &[15; 5], round, Some(&history.each_ref()), true).unwrap()
    }

    fn fair_k2(history: &[History; 5], round: u64, rows: usize) -> Vec<usize> {
        mesh_mtp_budgets(rows, 32, 2, &[2; 5], round, Some(&history.each_ref()), true).unwrap()
    }

    #[test]
    fn mesh_r10_k2_recent_prefers_slowest_after_commit() {
        let mut h = [History::default(); 5];
        for (lane, accepted) in h.iter_mut().zip([2, 3, 2, 1, 2]) {
            lane.commit(3, 3, accepted);
            lane.commit_fair(3, accepted);
        }
        assert_eq!(fair_k2(&h, 0, 14), [3, 2, 3, 3, 3]);
        assert_eq!(fair_k2(&h, 0, 12), [3, 2, 2, 3, 2]);
        h.swap(1, 4);
        assert_eq!(fair_k2(&h, 2, 14), [3, 3, 3, 3, 2]);
        assert_eq!(fair_k2(&h, 2, 16), [3; 5]);
    }

    #[test]
    fn mesh_r10_k2_recent_keeps_rotation_and_oldest_probe() {
        let mut h = [History::default(); 5];
        assert_eq!(fair_k2(&h, 3, 14), [3, 3, 2, 3, 3]);
        assert_eq!(fair_k2(&h, 4, 14), [3, 3, 3, 2, 3]);
        h[4].recent = 3 * SCALE;
        h[4].missed[1] = PROBE_AFTER;
        h[3].missed[1] = PROBE_AFTER + 1;
        assert_eq!(fair_k2(&h, 4, 11), [2, 2, 2, 3, 2]);
        assert_eq!(fair_k2(&h, 0, 12), [2, 2, 2, 3, 3]);
    }

    #[test]
    fn mesh_r10_k2_recent_preserves_k3_and_legacy_ranking() {
        let mut h = [History::default(); 5];
        h[0].recent = SCALE;
        h[0].delivered = [25; 15];
        h[1].recent = 3 * SCALE;
        h[1].delivered = [1000; 15];
        h[1].survival = [1000; 15];
        assert_eq!(fair_k2(&h, 0, 11), [3, 2, 2, 2, 2]);
        assert_eq!(fair(&h, 0, 12), [2, 4, 2, 2, 2]);
        let refs = h.each_ref();
        let legacy = mesh_mtp_budgets(11, 32, 2, &[2; 5], 0, Some(&refs), false);
        assert_eq!(legacy.unwrap(), [2, 3, 2, 2, 2]);
        let four = mesh_mtp_budgets(9, 32, 2, &[2; 4], 0, Some(&refs[..4]), true);
        assert_eq!(four.unwrap(), [2, 3, 2, 2]);
    }

    #[test]
    fn mesh_r7_fair_depth_prefers_realized_tail_and_bounds_deficit() {
        let mut h = [History::default(); 5];
        // Lane 0 almost always earns the already-funded first proposal.
        // Lane 1 is behind and nearly as productive at K3 as lane 2.
        // Lane 3 is even further behind but has too little marginal yield.
        for (lane, (prefix, tail, recent)) in h.iter_mut().zip([
            (1024, 100, 2048), (800, 550, 1536), (900, 600, 3072),
            (900, 350, 1024), (980, 400, 2560),
        ]) {
            lane.delivered[..3].copy_from_slice(&[prefix, tail, tail]);
            lane.survival[..3].copy_from_slice(&[prefix, tail, tail]);
            lane.recent = recent;
        }
        assert_eq!(five(&h, 0, 12), [4, 2, 2, 2, 2]);
        assert_eq!(fair(&h, 0, 12), [2, 4, 2, 2, 2]);
        assert_eq!(fair(&h, 0, 14), [2, 4, 4, 2, 2]);
        for mode in [true, false] {
            let shorter = mesh_mtp_budgets(10, 32, 15, &[15; 4], 0, Some(&h.each_ref()[..4]), mode);
            assert_eq!(shorter.unwrap(), [4, 2, 2, 2]);
        }
        h.swap(1, 4);
        assert_eq!(fair(&h, 0, 12), [2, 2, 2, 2, 4]);
        h[4] = History::default();
        assert_eq!(fair(&h, 0, 12), [2, 2, 4, 2, 2]);
    }

    #[test]
    fn mesh_r7_fair_depth_separates_short_grants_from_survival() {
        let mut h = History::default();
        h.commit(4, 2, 2);
        h.commit_fair(4, 2);
        assert_eq!(h.fair_snapshot(), ([640, 384, 384], 2048));
        assert_eq!(&h.survival[1..3], &[512, 512]);
        h.commit_fair(2, 1);
        assert_eq!(h.fair_snapshot(), ([480, 384, 384], 1920));
        h.commit_fair(4, 4);
        assert_eq!(h.fair_snapshot(), ([616, 544, 544], 2192));
    }

    #[test]
    fn mesh_r7_fair_depth_keeps_ladder_caps_and_bounded_probes() {
        let mut h = [History::default(); 5];
        let mut probes = [0; 5];
        for round in 0..128 {
            let grants = fair(&h, round, 12);
            assert_eq!(grants.iter().sum::<usize>(), 12);
            for (i, rows) in grants.into_iter().enumerate() {
                assert!(matches!(rows, 2 | 4));
                probes[i] += usize::from(rows == 4);
                let accepted = if i == 0 { rows } else { 1 };
                h[i].commit(rows, rows, accepted);
                h[i].commit_fair(rows, accepted);
            }
        }
        assert!(probes[0] > 64 && probes[1..].iter().all(|&n| n > 0));
        let refs = h.each_ref();
        let caps = [1, 2, 15, 15, 15];
        let grants = mesh_mtp_budgets(16, 16, 15, &caps, 0, Some(&refs), true).unwrap();
        assert_eq!(grants, [2, 2, 4, 4, 4]);
    }

    #[test]
    fn mesh_r6_five_rows_defaults_and_caps() {
        for (setting, rows) in [
            (None, 16), (Some("bad"), 16), (Some("15"), 16), (Some("16"), 16),
            (Some("10"), 10), (Some("12"), 12), (Some("14"), 14),
        ] {
            let mut policy = FiveRows::new(setting);
            assert!(!policy.adaptive());
            let ids = [1, 2, 3, 4, 5];
            let budget = policy.budget(16, ids);
            assert_eq!(budget, rows);
            assert_eq!(policy.budget(9, ids), 9);
            let grants = five(&[History::default(); 5], 0, budget);
            assert_eq!(grants.iter().sum::<usize>(), rows);
            assert!(grants.iter().all(|g| matches!(*g, 2 | 4)));
        }
    }

    #[test]
    fn mesh_r6_five_rows_compares_slowest_request_despite_rotation() {
        let mut p = FiveRows::new(Some("auto"));
        let mut ids = [1, 2, 3, 4, 5];
        let mut decisions = Vec::new();
        for i in 0..Trial::END {
            ids.rotate_left(1);
            let rows = p.budget(16, ids);
            // 16 rows yield more in aggregate but request 1 is starved.
            let accepted = ids.map(|id| (id, if rows == 14 { 2 } else {
                match id { 1 => 1, 2 => 2, _ => 4 }
            }));
            if let Some(d) = p.observe(rows, accepted, Duration::from_millis(100)) {
                decisions.push(d);
            }
            assert!(i >= Trial::WARM || rows == 16);
        }
        assert_eq!(decisions, [(20.0, 10.0, 14)]);
        assert_eq!(p.budget(16, ids), 14);
        assert_eq!(p.budget(16, [1, 2, 3, 4, 6]), 16);
        assert_eq!(p.auto.as_ref().unwrap().rounds, 0);
    }

    #[test]
    fn mesh_r6_five_rows_uses_wall_time_and_skips_short_waves() {
        let mut p = FiveRows::new(Some("auto"));
        let ids = [1, 2, 3, 4, 5];
        let sample = ids.map(|id| (id, 2));
        assert_eq!(p.budget(16, ids), 16);
        assert!(p.observe(14, sample, Duration::from_secs(1)).is_none());
        assert!(p.observe(16, sample, Duration::ZERO).is_none());
        assert_eq!(p.auto.as_ref().unwrap().rounds, 0);
        for _ in 0..Trial::END + Trial::HOLD {
            let rows = p.budget(16, ids);
            let ms = if rows == 16 { 100 } else { 200 };
            if let Some(rates) = p.observe(rows, sample, Duration::from_millis(ms)) {
                assert_eq!(rates, (10.0, 20.0, 16));
            }
        }
        assert_eq!(p.auto.as_ref().unwrap().rounds, Trial::WARM);
        assert_eq!(p.budget(12, ids), 12);
        assert_eq!(p.auto.as_ref().unwrap().rounds, 0);
    }

    #[test]
    fn mesh_r5_depth_rewards_verified_prefixes_without_moving_requests() {
        let mut history = [History::default(); 5];
        assert_eq!(five(&history, 0, 16), [4, 4, 4, 2, 2]);
        for (h, accepted) in history.iter_mut().zip([1, 1, 4, 4, 4]) {
            h.commit(4, 4, accepted);
        }
        assert_eq!(five(&history, 0, 16), [2, 2, 4, 4, 4]);
        history.swap(0, 4);
        assert_eq!(five(&history, 0, 16), [4, 2, 4, 4, 2]);
        history[0] = History::default();
        history[4] = History::default();
        assert_eq!(five(&history, 4, 16), [2, 2, 4, 4, 4]);
    }

    #[test]
    fn mesh_r5_depth_learns_only_observed_drafts_and_excludes_anchors() {
        let mut h = History::default();
        let prior = h.survival;
        h.commit(4, 1, 1);
        assert_eq!(h.survival, prior);
        h.commit(4, 3, 2);
        assert!(h.survival[0] > prior[0]);
        assert!(h.survival[1] < prior[1]);
        assert_eq!(h.survival[2..], prior[2..]);
        h.commit(2, 2, 1);
        assert_eq!(h.missed[2], 1);
        h.commit(4, 1, 1);
        assert_eq!(h.missed[2], 0);
    }

    #[test]
    fn mesh_r5_depth_reprobes_even_with_one_upgrade_and_persistent_rejections() {
        let mut history = [History::default(); 5];
        let mut seen = [0; 5];
        for round in 0..128 {
            let grants = five(&history, round, 12);
            assert_eq!(grants.iter().sum::<usize>(), 12);
            for (i, rows) in grants.into_iter().enumerate() {
                assert!(matches!(rows, 2 | 4));
                if rows == 4 {
                    seen[i] += 1;
                }
                history[i].commit(rows, rows, if i == 0 { rows } else { 1 });
            }
        }
        assert!(seen.iter().all(|&count| count >= 2), "{seen:?}");
    }

    #[test]
    fn mesh_r5_depth_respects_limits_and_the_prepared_ladder() {
        let history = [History::default(); 5];
        let refs = history.each_ref();
        let caps = [1, 2, 15, 15, 15];
        assert_eq!(mesh_mtp_budgets(16, 12, 15, &caps, 0, Some(&refs), false).unwrap(), [2, 2, 4, 2, 2]);
        assert_eq!(mesh_mtp_budgets(16, 16, 2, &caps, 0, Some(&refs), false).unwrap(), [2, 3, 3, 3, 3]);
        assert!(mesh_mtp_budgets(9, 32, 15, &caps, 0, Some(&refs), false).is_none());
        assert!(mesh_mtp_budgets(16, 16, 15, &caps, 0, Some(&refs[..4]), false).is_none());
    }
}

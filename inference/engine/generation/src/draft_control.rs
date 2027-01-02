//! Adaptive draft width: each round's generated and verified proposal counts.
//!
//! A round drafts `g` proposals and verifies the first `v` of them. The
//! controller takes the pair that commits the most tokens per second by two
//! measured tables: how often a block is right through each depth, and what
//! each launch costs.
//!
//! A drafted token is scored against the tokens the request goes on to
//! commit, whether or not it was verified, so every depth up to `g` is
//! observed by ordinary rounds. Deeper ones are observed in two ways. A width
//! the text stops supporting is still drafted for a while, so its return is
//! seen at once. And a look drafts wider than the fastest pair does: an
//! ordinary round that is slower by a known amount, taken as often as a
//! fixed share of the decode time pays for that amount. A depth no round
//! scores, as while no round drafts, is expected to be right as often as the
//! load's blocks usually are once what it last scored is old
//! ([`DepthMeans`]).
//!
//! The plain decode is the reference every drafting width is compared
//! against, and while a load drafts no ordinary round measures it. Where it
//! is measured, it is taken again while its price is unproven or stale.
//! Where it is not, a plain look takes it once no price it costs at least
//! lasts any longer.
//!
//! A round verifies its drafted block by the drafter's confidence in each
//! proposal where the drafter gives one: how often a proposal at a depth is
//! right after the ones before it divides by that confidence
//! ([`Calibration`]), so the round's rows go to the proposals worth them.
//!
//! Requests verified in one launch share its rows ([`share_rows`]).

use crate::decode_pass_plan::{
    AcceptanceProfile, BatchPlanCandidate, ComputePricing, DecodePassPlan, DecodePassScorer,
    FrontCreditModel, HorizonLimits, PassCostModel, PassId, PassPricing, PassShape, RowMissPricing,
    TargetTimingKey, seal_batch_plans,
};
use magnitude_cost_model::LaunchPrices;
use magnitude_executor::{
    batching::row_class, draft_ladder, LaunchDuration, RequestId, StreamedVerifyPrior, TokenId,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// The weight of a new block in a depth's mean over the current text once
/// the depth has had its share of blocks. A depth scored every round follows
/// the text within a few rounds; one scored only by looks moves as slowly as
/// they come.
const MEMORY: f64 = 0.25;
/// The weight of a new block in a depth's usual acceptance, the mean over
/// the load's text, once the depth has had its share of blocks.
const USUAL: f64 = 1.0 / 32.0;
/// The latest durations a launch's cost is the median of. A launch another
/// process held up once does not move the median, so it reprices nothing:
/// a launch priced by such a duration and then no longer taken would keep
/// that price, and the launches measured after it would look cheaper.
const COST_SAMPLES: usize = 3;
/// Maximum `(context_class, sequences)` cost buckets retained in `DraftLoad`
/// across engine lifetime; least-recently-measured buckets are evicted past
/// this bound.
const MAX_COST_BUCKETS: usize = 64;
/// Base round interval before an unexercised proven non-plain verify or draft
/// width expires for a bounded re-probe (backing off exponentially up to
/// [`MAX_VERIFY_REPROBE_ROUNDS`] on confirmed-slow re-probes).
///
/// Applies to both unbanked/resident and streamed/banked targets. Strictly
/// exceeds Trigger A's `RUNTIME_YIELD_PLAIN_STREAK` (32) so genuinely losing
/// drafters accumulate an uninterrupted plain streak and yield cleanly, while
/// guaranteeing that warm-up pipeline compilation, transient OS/thermal
/// stalls, HostTier (SSD -> RAM) warming, or OS page-cache warming within a
/// constant `regime_epoch` can never permanently lock out drafting.
const VERIFY_REPROBE_BASE_ROUNDS: u64 = 64;
/// Upper cap on the exponential re-probe interval (`64 -> 128 -> 256 -> 512`),
/// matching Trigger A's base re-probe cadence (`512` steps) so every Trigger A
/// restore naturally tests live drafting while steady-state probe overhead
/// remains <= 0.2%.
const MAX_VERIFY_REPROBE_ROUNDS: u64 = 512;
/// The share of decode time spent on looks: wider and plain, each scaled
/// down where little can be gained.
const LOOK_SHARE: f64 = 0.01;
/// The equal shares of [0, 1] a depth's calibration divides the drafter's
/// confidence into.
const BINS: usize = 8;
/// The weight of a new proposal in its depth's calibration: each bin holds
/// about as many proposals as a depth's usual mean holds blocks.
const CALIBRATION: f64 = USUAL / BINS as f64;

/// Which launch of a round a duration belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimedLaunch {
    /// The drafter's launch that proposes.
    Draft,
    /// A generation-phase drafter launch that only enters held decode pairs
    /// before a proposing launch (e.g. catch-up when re-entering drafting
    /// after plain rounds). One-time prompt priming (`HeadPhase::Priming`) is
    /// excluded at the scheduler boundary, and only `Switch::Enter` rounds
    /// fold entry time into the switch measurement so steady-state draft costs
    /// are never inflated by multi-row catch-up or priming launches.
    Entry,
    /// The target's launch.
    Target,
}

/// A round that changes between drafting and not: one that drafts after a
/// round that did not discards the decode queued behind that round and
/// first enters the pairs held since, and one that does not draft after a
/// round that did starts the decode pipeline again. Where a round drafting
/// nothing publishes no feature (a drafter whose feature costs the step),
/// a round cannot draft after one that did not: the round choosing to
/// draft drafts nothing and has its queued decode publish its feature; that
/// decode is the next round, which prepares, discarding nothing, and the
/// round after drafts from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Switch {
    Enter,
    Leave,
}

/// Online two-sided Page-Hinkley / Welford drift detector on launch durations.
///
/// Tracks the running mean and sample standard deviation of settled launch
/// durations and flags statistically significant regime shifts:
/// - Huber-clamped Page-Hinkley (`z` clamped to `[-3.0, 3.0]`, 0.5-sigma slack,
///   threshold `4.0` — at least two consecutive shifted samples):
///   - Downward drift rebaselines Welford, marks `last_drifted_down = true`,
///     and returns `true` so callers immediately drop stale cold samples.
///   - Upward drift rebaselines Welford from the updated proven median and clears
///     `last_drifted_down = false` (preventing stale downward-drift flags from
///     surviving contention), while returning `false` so a transient upward OS
///     stall never wipes a proven 3-sample median down to a single outlier
///     (real sustained slowdowns move the 3-sample median on the 2nd consecutive
///     slow sample and clear `last_drifted_down` once upward Page-Hinkley clears
///     its threshold).
/// - Immediate single-sample downward reset on a genuine cold-to-warm cliff:
///   while the bucket is still unproven (`count < COST_SAMPLES`), any sharp
///   `>1.54x` drop (`value < prev_mean * 0.65 && z < -3.0`) evicts a cold
///   first-launch outlier immediately; once proven (`count >= COST_SAMPLES`),
///   requires a `>2.5x` cliff (`value < prev_mean * 0.4 && z < -3.0`) or
///   corroboration from a strictly narrower proven width
///   (`corroborated_warmup && z < -3.0`).
#[derive(Clone, Copy, Debug, Default)]
struct DriftDetector {
    count: u64,
    mean: f64,
    m2: f64,
    ph_pos: f64,
    ph_neg: f64,
    last_drifted_down: bool,
}

impl DriftDetector {
    fn reset_with(&mut self, value: f64, drifted_down: bool) {
        self.count = 1;
        self.mean = value;
        self.m2 = 0.0;
        self.ph_pos = 0.0;
        self.ph_neg = 0.0;
        self.last_drifted_down = drifted_down;
    }

    fn drifted_down(&self) -> bool {
        self.last_drifted_down
    }

    /// Whether upward Page-Hinkley has accumulated past its threshold over at
    /// least `COST_SAMPLES` observations. Callers must gate upward rebaselining
    /// on the updated robust proven median (`cost() > mean`) so a single
    /// transient outlier never pulls `mean` to the outlier value.
    fn upward_drift_pending(&self) -> bool {
        self.count >= COST_SAMPLES as u64 && self.ph_pos > 4.0
    }

    /// Rebaseline Welford to a confirmed robust upward median and clear any
    /// prior `last_drifted_down` flag without dropping timing samples.
    fn rebaseline_up(&mut self, robust_median: f64) {
        self.reset_with(robust_median, false);
    }

    /// Observe `value`; returns `true` only on a statistically significant
    /// downward shift (in which case the caller should drop pre-drift cold
    /// samples). Upward shifts are checked by the caller against the robust
    /// proven median via [`Self::upward_drift_pending`] / [`Self::rebaseline_up`].
    fn observe(&mut self, value: f64, corroborated_warmup: bool) -> bool {
        if self.count == 0 {
            self.reset_with(value, false);
            return false;
        }
        let prev_mean = self.mean;
        let std = if self.count >= 2 {
            (self.m2 / (self.count - 1) as f64).sqrt()
        } else {
            0.0
        };
        // Scale-free noise floor (5% of running mean) when prior samples had
        // zero variance (e.g. identical timings), preventing division by zero
        // while still detecting genuine regime shifts (e.g. 500 ms -> 50 ms).
        let sigma = std.max(prev_mean * 0.05).max(1e-9);
        let diff = value - prev_mean;
        let z = diff / sigma;
        let z_clamped = z.clamp(-3.0, 3.0);
        self.ph_pos = (self.ph_pos + z_clamped - 0.5).max(0.0);
        self.ph_neg = (self.ph_neg - z_clamped - 0.5).max(0.0);
        // While still unproven (no 3-sample median established yet), a sharp
        // drop (< 0.65x of prior mean) identifies a cold first-launch outlier
        // (e.g. cold L2 / first-touch / graph setup) so it cannot linger in
        // the 3-sample ring and become a permanent median after one blip. Once
        // proven (`count >= COST_SAMPLES`), keep the strict `< 0.4x` cliff so
        // a single lucky low-miss MoE token never wipes an established median.
        let cliff_ratio = if self.count < COST_SAMPLES as u64 { 0.65 } else { 0.4 };
        let cold_to_warm_cliff = value < prev_mean * cliff_ratio && z < -3.0;
        let warmup_confirmed = corroborated_warmup && z < -3.0;
        let drifted_down = (self.count >= COST_SAMPLES as u64 && self.ph_neg > 4.0)
            || cold_to_warm_cliff
            || warmup_confirmed;
        if drifted_down {
            self.reset_with(value, true);
            return true;
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        false
    }
}

/// A launch's latest durations, oldest first, stored inline (zero heap allocs).
#[derive(Clone, Copy, Debug)]
struct Durations {
    samples: [Measured; COST_SAMPLES],
    len: u8,
    drift: DriftDetector,
    /// Round when this bucket most recently reached `proven()` or experienced
    /// a statistically significant drift. Used by `warmed_up` so a steady
    /// narrower width does not repeatedly re-invalidate a wider width already
    /// confirmed slow against it.
    settled_round: u64,
    /// Round of the reference `settled_round` against which this width was
    /// last confirmed slow on re-probe, preventing redundant re-probes until a
    /// newer reference shift occurs.
    confirmed_against_round: u64,
    /// Consecutive stale re-probes that confirmed this width is still at least
    /// as slow as its prior median; backs off `reprobe_interval()` exponentially
    /// (`64 -> 128 -> 256 -> 512`) and resets on downward drift or `settle()`.
    stale_probes: u8,
    /// `StreamedVerifyPrior` duration at the regime where `samples` were last
    /// directly measured (`0.0` when unanchored / measured in the current
    /// regime). Kept immutable across zero-observation regime transitions so
    /// `A -> B -> A` round-trips project from the last measured regime with
    /// zero drift (`projection_scale == 1.0`).
    origin_prior_seconds: f64,
    /// Active projection factor `current_prior / origin_prior_seconds` applied
    /// on read (`1.0` when unprojected).
    projection_scale: f64,
}

impl Default for Durations {
    fn default() -> Self {
        Self {
            samples: [Measured { round: 0, seconds: 0.0, covering: false }; COST_SAMPLES],
            len: 0,
            drift: DriftDetector::default(),
            settled_round: 0,
            confirmed_against_round: 0,
            stale_probes: 0,
            origin_prior_seconds: 0.0,
            projection_scale: 1.0,
        }
    }
}

impl PartialEq for Durations {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// One duration of a launch: its seconds, the load's round it was measured
/// in, and whether the expert bank's cover read beside it
/// (`LaunchDuration::covering`), which prices the launch only until the
/// cover reads nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Measured {
    round: u64,
    seconds: f64,
    covering: bool,
}

impl Durations {
    fn as_slice(&self) -> &[Measured] {
        &self.samples[..usize::from(self.len)]
    }

    fn retain(&mut self, mut keep: impl FnMut(&Measured) -> bool) {
        let mut write = 0usize;
        for read in 0..usize::from(self.len) {
            if keep(&self.samples[read]) {
                self.samples[write] = self.samples[read];
                write += 1;
            }
        }
        self.len = write as u8;
    }

    fn record(&mut self, round: u64, seconds: f64, covering: bool) {
        self.record_inner(round, seconds, covering, false, false);
    }

    fn projected_seconds(&self, sample: &Measured) -> f64 {
        sample.seconds * self.projection_scale
    }

    /// Project this bucket from its last directly measured regime (`origin_prior_seconds`)
    /// to `next_prior` without mutating raw `samples`, so `A -> B -> A` round-trips
    /// without new observations restore `projection_scale == 1.0` with zero drift.
    fn project_to(&mut self, prev_prior: f64, next_prior: f64) {
        if prev_prior <= 0.0 || next_prior <= 0.0 {
            return;
        }
        if self.origin_prior_seconds <= 0.0 {
            self.origin_prior_seconds = prev_prior;
        }
        self.projection_scale = next_prior / self.origin_prior_seconds;
    }

    fn record_inner(
        &mut self,
        round: u64,
        seconds: f64,
        covering: bool,
        corroborated_warmup: bool,
        staleness_reprobe: bool,
    ) {
        if self.projection_scale != 1.0 {
            let scale = self.projection_scale;
            for sample in &mut self.samples[..usize::from(self.len)] {
                sample.seconds *= scale;
            }
            self.drift.mean *= scale;
            self.drift.m2 *= scale * scale;
            self.projection_scale = 1.0;
            self.origin_prior_seconds = 0.0;
        }
        let was_proven = self.proven();
        let prev_cost = (self.len > 0).then(|| self.cost());
        let drifted = self.drift.observe(seconds, corroborated_warmup);
        let mut reprobe_confirmed_slow = false;
        if drifted {
            // Statistical downward drift detected (e.g. cold -> warm transition):
            // drop stale cold samples so the warmer regime takes effect immediately
            // without waiting for fixed expiry. Real sustained slowdowns already
            // move the 3-sample median on the 2nd consecutive slow sample without
            // needing a destructive upward reset.
            self.len = 0;
            self.confirmed_against_round = 0;
            self.stale_probes = 0;
            self.settled_round = round;
        } else if let Some(before) =
            prev_cost.filter(|&before| staleness_reprobe && seconds < before * 0.95)
        {
            // Meaningful (> 5%) speedup on an explicit staleness re-probe that
            // was too modest for a single-sample `-3σ` cliff (e.g. warm-up
            // 44 ms -> steady-state 38 ms on a resident MoE): replace the stale
            // 3-sample ring with `[prior_median, new]` (`len = 2`, unproven,
            // lower median = `seconds`) so the very next round immediately
            // confirms whether the speedup is sustained (proving
            // `[prior, new, new]`) or a single-round blip (returning to
            // `[prior, new, prior]`).
            let anchor = Measured {
                round: self.latest(),
                seconds: before,
                covering: false,
            };
            self.samples[0] = anchor;
            self.len = 1;
            self.drift = DriftDetector::default();
            self.drift.observe(anchor.seconds, false);
            self.drift.observe(seconds, false);
        } else if self.len > 0
            && prev_cost.is_some_and(|before| {
                seconds >= if staleness_reprobe { before * 0.95 } else { before }
            })
        {
            // Confirmed as slow as prior median on this round (within the 5%
            // noise floor on explicit staleness re-probes).
            self.confirmed_against_round = round;
            if staleness_reprobe {
                self.stale_probes = self.stale_probes.saturating_add(1).min(3);
                reprobe_confirmed_slow = true;
            }
        }
        let len = usize::from(self.len);
        if len == COST_SAMPLES {
            self.samples.copy_within(1..COST_SAMPLES, 0);
            self.samples[COST_SAMPLES - 1] = Measured { round, seconds, covering };
        } else {
            self.samples[len] = Measured { round, seconds, covering };
            self.len = (len + 1) as u8;
        }
        if !drifted && self.proven() && self.drift.upward_drift_pending() {
            let median = self.cost();
            if median > self.drift.mean {
                self.drift.rebaseline_up(median);
            }
        }
        // Advance `settled_round` when this width first proves OR when its
        // proven median strictly improves (smooth residency warm-up without a
        // sudden >2.5x cliff), so wider cold widths re-probe as residency warms.
        if (!was_proven && self.proven())
            || (was_proven
                && !reprobe_confirmed_slow
                && prev_cost.is_some_and(|before| self.cost() < before))
        {
            self.settled_round = round;
            if was_proven
                || (self.proven()
                    && prev_cost.is_some_and(|before| self.cost() <= before * 1.05))
            {
                self.stale_probes = 0;
            }
        }
    }

    /// The launch's cost: the median of its durations, the lower of two.
    fn cost(&self) -> f64 {
        let n = usize::from(self.len);
        let mut sorted = [0.0f64; COST_SAMPLES];
        for (dst, src) in sorted[..n].iter_mut().zip(self.as_slice()) {
            *dst = self.projected_seconds(src);
        }
        sorted[..n].sort_by(f64::total_cmp);
        sorted[(n - 1) / 2]
    }

    /// `(round, seconds)` durations measured with no cover read beside them.
    #[cfg(test)]
    fn settled(durations: &[(u64, f64)]) -> Self {
        assert!(durations.len() <= COST_SAMPLES, "at most COST_SAMPLES durations");
        let mut out = Self::default();
        for &(round, seconds) in durations {
            out.samples[usize::from(out.len)] = Measured { round, seconds, covering: false };
            out.len += 1;
            out.drift.observe(seconds, false);
        }
        if out.proven() {
            out.settled_round = out.latest();
        }
        out
    }

    /// Drop the durations measured beside a cover read, which has ended.
    fn settle(&mut self) {
        self.retain(|measured| !measured.covering);
        self.confirmed_against_round = 0;
        self.stale_probes = 0;
        self.settled_round = if self.proven() { self.latest() } else { 0 };
        self.drift = DriftDetector::default();
        for m in self.as_slice().to_vec() {
            self.drift.observe(m.seconds, false);
        }
    }

    fn reprobe_interval(&self) -> u64 {
        (VERIFY_REPROBE_BASE_ROUNDS << self.stale_probes.min(3)).min(MAX_VERIFY_REPROBE_ROUNDS)
    }

    /// Whether this proven non-plain measurement has gone unexercised long
    /// enough to warrant a bounded re-probe (preventing permanent lockout when
    /// backing tiers such as HostTier RAM warm up without bumping
    /// `regime_epoch`).
    fn is_reprobe_due(&self, round: u64) -> bool {
        self.proven() && round.saturating_sub(self.latest()) >= self.reprobe_interval()
    }

    fn measured(&self) -> bool {
        self.len > 0
    }

    /// Whether any settled measurement exists in the current physical regime
    /// (regime transitions invalidate buckets structurally via `regime_epoch`,
    /// and in-regime shifts are caught by [`DriftDetector`]).
    fn is_fresh(&self, _round: u64) -> bool {
        self.len > 0
    }

    /// Whether the cost rests on its full share of durations.
    fn proven(&self) -> bool {
        usize::from(self.len) == COST_SAMPLES
    }

    fn latest(&self) -> u64 {
        self.as_slice().last().map_or(0, |measured| measured.round)
    }

    fn earliest(&self) -> u64 {
        self.as_slice().first().map_or(0, |measured| measured.round)
    }

    fn scale(&mut self, factor: f64) {
        for measured in &mut self.samples[..usize::from(self.len)] {
            measured.seconds *= factor;
        }
        self.drift.mean *= factor;
        self.drift.m2 *= factor * factor;
    }
}

/// How often a block is right through one depth, as two means of its scored
/// blocks: over the current text, which follows a change within a few
/// blocks, and over the load's text, which the current text departs from and
/// returns to. The current mean also moves with the noise of its few blocks,
/// so how far it departs from the usual one counts only as far as the
/// departures measured over the load exceed that noise: on text that does not
/// change, a run of wrong blocks moves no estimate, and the estimate stands
/// on the many blocks of the usual mean.
#[derive(Clone, Debug, PartialEq)]
struct DepthMeans {
    current: f64,
    usual: f64,
    spread: f64,
    blocks: u32,
    /// Consecutive rounds since this depth was last scored.
    unscored_rounds: u32,
}

impl DepthMeans {
    /// A depth no block has scored: every proposal taken as right.
    const UNSCORED: Self = Self {
        current: 1.0,
        usual: 1.0,
        spread: 0.0,
        blocks: 0,
        unscored_rounds: 0,
    };

    /// Both means are plain until the depth has had their share of blocks,
    /// so a load's first block replaces what it assumed.
    fn score(&mut self, right: bool) {
        self.blocks = self.blocks.saturating_add(1);
        self.unscored_rounds = 0;
        let weight = |memory: f64| (1.0 / f64::from(self.blocks)).max(memory);
        let right = f64::from(u8::from(right));
        self.current += weight(MEMORY) * (right - self.current);
        self.usual += weight(USUAL) * (right - self.usual);
        let departure = self.current - self.usual;
        self.spread += weight(USUAL) * (departure * departure - self.spread);
    }

    /// A round that scored no block of the depth. The current text's mean
    /// returns to the usual one as the usual mean forgets a block: a text
    /// the depth has not seen for as many rounds as the usual mean holds
    /// blocks is no better described by what it last scored than by the
    /// usual. A load that stopped drafting on a stretch of wrong blocks thus
    /// expects the load's acceptance again once the stretch is that old,
    /// whether or not a look has come since.
    fn unscored(&mut self) {
        self.unscored_rounds = self.unscored_rounds.saturating_add(1);
        self.current += USUAL * (self.usual - self.current);
    }

    /// The share of the current mean's departure from the usual one that is
    /// the text's: the departures' measured mean square beyond what the
    /// binomial noise of the current mean's blocks alone gives.
    fn text(&self) -> f64 {
        let noise = self.usual * (1.0 - self.usual) * MEMORY / (2.0 - MEMORY);
        if self.spread > noise {
            1.0 - noise / self.spread
        } else {
            0.0
        }
    }

    fn estimate(&self) -> f64 {
        self.usual + self.text() * (self.current - self.usual)
    }

    /// The weight a new block has in the estimate.
    fn weight(&self) -> f64 {
        let text = self.text();
        text * MEMORY + (1.0 - text) * USUAL
    }
}

/// How often a proposal that reached one depth (every proposal before it
/// right) is right, by the drafter's confidence in it, over the load's text.
/// It divides the depth's acceptance, which its [`DepthMeans`] give for the
/// current text, among confidences: a proposal of a confidence is right that
/// many times as often as the depth's proposals are.
#[derive(Clone, Debug, PartialEq)]
struct Calibration {
    /// Per bin, the weight of its proposals that were right and of all of
    /// them.
    bins: [(f64, f64); BINS],
}

impl Calibration {
    const EMPTY: Self = Self {
        bins: [(0.0, 0.0); BINS],
    };

    fn bin(confidence: f32) -> usize {
        // A NaN confidence falls in the lowest bin.
        ((confidence.clamp(0.0, 1.0) * BINS as f32) as usize).min(BINS - 1)
    }

    fn score(&mut self, confidence: f32, right: bool) {
        for (right, reached) in &mut self.bins {
            *right *= 1.0 - CALIBRATION;
            *reached *= 1.0 - CALIBRATION;
        }
        let (rights, reached) = &mut self.bins[Self::bin(confidence)];
        *rights += f64::from(u8::from(right));
        *reached += 1.0;
    }

    /// How many times as often as the depth's proposals one of `confidence`
    /// is right. Each bin counts one proposal more at the depth's mean (an
    /// even chance for an empty depth), and a stack-allocated Pool-Adjacent-
    /// Violators (`PAV`) isotonic pass enforces `a_0 <= a_1 <= ... <= a_{BINS-1}`
    /// by construction so noisy low-confidence bins never outrank higher ones.
    fn lift(&self, confidence: f32) -> f64 {
        let (right, reached) = self.bins.iter().fold((0.0, 0.0), |(right, reached), bin| {
            (right + bin.0, reached + bin.1)
        });
        let depth = (right + 0.5) / (reached + 1.0);
        // Stack-allocated PAV over `BINS` smoothed bins: `(weighted_right, weight, end_bin)`.
        let mut blocks = [(0.0f64, 0.0f64, 0usize); BINS];
        let mut len = 0usize;
        for (b, &(r, n)) in self.bins.iter().enumerate() {
            let mut sum_r = r + depth;
            let mut sum_w = n + 1.0;
            while len > 0 && blocks[len - 1].0 * sum_w > sum_r * blocks[len - 1].1 {
                len -= 1;
                sum_r += blocks[len].0;
                sum_w += blocks[len].1;
            }
            blocks[len] = (sum_r, sum_w, b);
            len += 1;
        }
        let target = Self::bin(confidence);
        for &(sum_r, sum_w, end_bin) in &blocks[..len] {
            if target <= end_bin {
                return (sum_r / sum_w) / depth;
            }
        }
        1.0
    }
}

/// Typed physical regime identity for target decode/verify measurements.
/// Kept strictly distinct from [`DraftRegimeId`] so a target bank resize can
/// never accidentally conflate or invalidate resident-drafter measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TargetRegimeId(pub Option<u64>);

/// Typed physical regime identity for drafter launch measurements.
/// `DraftRegimeId(None)` for resident drafters (surviving target bank resizes);
/// `DraftRegimeId(Some(epoch))` only when the drafter itself is banked/streamed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DraftRegimeId(pub Option<u64>);

/// Measured launch costs at one context class and sequence count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaunchCosts {
    /// By generated proposals.
    draft: BTreeMap<usize, Durations>,
    /// Target pass outcomes keyed by typed [`TargetTimingKey`] (keeping
    /// `F == 0` and `F > 0` on the same padded width strictly isolated).
    outcomes: BTreeMap<TargetTimingKey, Durations>,
    enter: Durations,
    leave: Durations,
}

impl LaunchCosts {
    fn record(
        costs: &mut BTreeMap<usize, Durations>,
        round: u64,
        size: usize,
        seconds: f64,
        covering: bool,
        staleness_reprobe: bool,
    ) {
        let entry = costs.entry(size).or_default();
        let due = staleness_reprobe && entry.is_reprobe_due(round);
        entry.record_inner(round, seconds, covering, due, due);
    }

    /// Pure (`F == 0`) target verify measurement for `rows` total rows, if any.
    pub fn pure_verify_seconds(&self, rows: usize) -> Option<f64> {
        self.outcomes
            .get(&TargetTimingKey::pure(rows))
            .filter(|d| d.measured())
            .map(Durations::cost)
    }

    /// Measured target outcome for an exact [`TargetTimingKey`] (including
    /// mixed `F > 0` passes isolated from `F == 0` on the same padded width).
    pub fn outcome_seconds(&self, key: TargetTimingKey) -> Option<f64> {
        self.outcomes
            .get(&key)
            .filter(|d| d.measured())
            .map(Durations::cost)
    }
}

impl std::fmt::Display for LaunchCosts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("draft{")?;
        for (i, (size, durations)) in self.draft.iter().filter(|(_, d)| d.measured()).enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{size}:{:.2}ms", durations.cost() * 1e3)?;
        }
        f.write_str("} verify{")?;
        for (i, (key, durations)) in self.outcomes.iter().filter(|(_, d)| d.measured()).enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            if key.front_rows == 0 {
                write!(f, "{}:{:.2}ms", key.compulsory_rows, durations.cost() * 1e3)?;
            } else {
                write!(
                    f,
                    "{}+{}({}):{:.2}ms",
                    key.compulsory_rows,
                    key.front_rows,
                    key.physical_padded_class,
                    durations.cost() * 1e3
                )?;
            }
        }
        f.write_str("}")
    }
}

/// Measured target launch costs at one `(TargetRegimeId, context_class, sequences)`:
/// keyed to the target expert bank's physical [`TargetRegimeId`] so target
/// durations measured under a prior tier/residency regime are inapplicable by
/// construction, and keyed per pass by [`TargetTimingKey`] so `F = 0` and
/// `F > 0` passes on the same padded width never share timing buckets.
#[derive(Clone, Debug, Default, PartialEq)]
struct TargetCosts {
    /// Target pass outcomes by typed [`TargetTimingKey`].
    outcomes: BTreeMap<TargetTimingKey, Durations>,
    enter: Durations,
    leave: Durations,
}

impl TargetCosts {
    fn pure_verify(&self, rows: usize) -> Option<&Durations> {
        self.outcomes.get(&TargetTimingKey::pure(rows))
    }

    fn contains_pure(&self, rows: usize) -> bool {
        self.outcomes.contains_key(&TargetTimingKey::pure(rows))
    }

    fn pure_verify_iter(&self) -> impl Iterator<Item = (usize, &Durations)> {
        self.outcomes
            .iter()
            .filter(|(k, _)| k.is_pure())
            .map(|(k, d)| (k.compulsory_rows, d))
    }

    fn has_any_pure(&self) -> bool {
        self.outcomes.keys().any(TargetTimingKey::is_pure)
    }

    /// Best live verify observation at total executed row count `rows`
    /// (`compulsory_rows + front_rows == rows`): prefers pure `F == 0`
    /// (`pure_verify(rows)`) whenever present and fresh (or for plain `rows <= 1`),
    /// otherwise falls back to the freshest proven (or latest measured) mixed
    /// `F > 0` outcome executing `rows` total rows. Strictly preserves separate
    /// `TargetTimingKey` storage buckets so `F > 0` never overwrites `pure(r)`
    /// while preventing mixed passes from falling into a timing black hole.
    fn verify_for_rows(&self, rows: usize, round: u64) -> Option<&Durations> {
        let pure = self.pure_verify(rows);
        if let Some(d) = pure {
            if rows <= 1 || d.is_fresh(round) {
                return Some(d);
            }
        }
        if rows > 1 {
            let mixed = self
                .outcomes
                .iter()
                .filter(|(k, d)| {
                    k.front_rows > 0
                        && k.compulsory_rows + k.front_rows == rows
                        && d.is_fresh(round)
                        && d.measured()
                })
                .max_by_key(|(_, d)| (d.proven(), d.latest()))
                .map(|(_, d)| d);
            if mixed.is_some() {
                return mixed;
            }
        }
        pure
    }

    /// All fresh verify outcomes keyed by total executed rows (`compulsory + front`),
    /// preferring pure `F == 0` over mixed `F > 0` when both exist at the same
    /// executed row count.
    fn verify_outcomes(&self, round: u64) -> Vec<(usize, &Durations)> {
        let mut by_rows: BTreeMap<usize, (bool, &Durations)> = BTreeMap::new();
        for (k, d) in &self.outcomes {
            if !d.is_fresh(round) || !d.measured() {
                continue;
            }
            let total_rows = k.compulsory_rows + k.front_rows;
            let is_pure = k.is_pure();
            match by_rows.get(&total_rows) {
                Some(&(existing_pure, existing_d)) => {
                    let replace = (is_pure && !existing_pure)
                        || (is_pure == existing_pure
                            && (d.proven(), d.latest()) > (existing_d.proven(), existing_d.latest()));
                    if replace {
                        by_rows.insert(total_rows, (is_pure, d));
                    }
                }
                None => {
                    by_rows.insert(total_rows, (is_pure, d));
                }
            }
        }
        by_rows.into_iter().map(|(r, (_, d))| (r, d)).collect()
    }

    #[cfg(test)]
    fn insert_pure(&mut self, rows: usize, durations: Durations) {
        self.outcomes.insert(TargetTimingKey::pure(rows), durations);
    }

    fn is_warmed_up_against(
        prior: &StreamedVerifyPrior,
        sequences: usize,
        rows: usize,
        d: &Durations,
        ref_rows: usize,
        ref_dur: &Durations,
        cross_context_drop: bool,
    ) -> bool {
        let Some(prior_rows) = RoundCosts::prior_verify_seconds(prior, sequences, rows) else {
            return false;
        };
        let backing_tier_warmed = ref_dur.drift.drifted_down() || cross_context_drop;
        // A below-knee width fitting in VRAM does not imply an above-knee
        // width stopped thrashing — unless the narrower width itself
        // experienced a downward shift (proving the backing tier warmed).
        let crosses_vram_knee =
            prior.vram_knee_rows.is_some_and(|knee| ref_rows <= knee && rows > knee);
        // A proven wider width is only invalidated when the narrower
        // reference was measured strictly after `d` (or experienced
        // downward drift / median improvement), not when both widths were
        // measured concurrently.
        let newer_regime = !d.proven()
            || ref_dur.earliest() > d.latest()
            || (ref_dur.settled_round > d.latest() && backing_tier_warmed);
        (!crosses_vram_knee || backing_tier_warmed)
            && ref_rows < rows
            && ref_dur.proven()
            && newer_regime
            && ref_dur.settled_round > d.latest()
            && ref_dur.settled_round > d.confirmed_against_round
            && RoundCosts::prior_verify_seconds(prior, sequences, ref_rows)
                .filter(|&p| p > 0.0)
                .is_some_and(|prior_ref| ref_dur.cost() * (prior_rows / prior_ref) < d.cost())
    }

    /// Whether residency warmed up after `d` (at `rows`) was measured: a
    /// strictly narrower proven pass (pure `F == 0` or mixed `F > 0`, using
    /// total executed rows `compulsory_rows + front_rows`) measured strictly
    /// more recently than `d` and newer than `d.confirmed_against_round`
    /// implies a lower cost via `StreamedVerifyPrior`, respecting
    /// `vram_knee_rows` unless the narrower pass itself drifted downward.
    fn is_warmed_up(
        &self,
        prior: &StreamedVerifyPrior,
        sequences: usize,
        rows: usize,
        d: &Durations,
    ) -> bool {
        self.outcomes.iter().any(|(ref_key, ref_dur)| {
            let ref_rows = ref_key.compulsory_rows + ref_key.front_rows;
            Self::is_warmed_up_against(prior, sequences, rows, d, ref_rows, ref_dur, false)
        })
    }

    fn settle(&mut self) {
        self.outcomes.retain(|_, durations| {
            durations.settle();
            durations.measured()
        });
        self.enter.settle();
        self.leave.settle();
    }

    fn record_plain(&mut self, round: u64, seconds: f64, covering: bool) -> Option<f64> {
        let plain_key = TargetTimingKey::pure(1);
        let before = self
            .outcomes
            .get(&plain_key)
            .filter(|d| d.proven())
            .map(Durations::cost);
        self.outcomes
            .entry(plain_key)
            .or_default()
            .record(round, seconds, covering);
        let before = before.filter(|before| *before > 0.0)?;
        let factor = self.outcomes[&plain_key].cost() / before;
        for (key, durations) in self.outcomes.iter_mut() {
            if *key != plain_key {
                durations.scale(factor);
            }
        }
        self.enter.scale(factor);
        self.leave.scale(factor);
        Some(factor)
    }

    fn switch(&self, switch: Switch) -> &Durations {
        match switch {
            Switch::Enter => &self.enter,
            Switch::Leave => &self.leave,
        }
    }

    fn switch_mut(&mut self, switch: Switch) -> &mut Durations {
        match switch {
            Switch::Enter => &mut self.enter,
            Switch::Leave => &mut self.leave,
        }
    }

    fn is_empty(&self) -> bool {
        self.outcomes.is_empty() && !self.enter.measured() && !self.leave.measured()
    }

    fn latest(&self) -> u64 {
        self.outcomes
            .values()
            .chain([&self.enter, &self.leave])
            .map(Durations::latest)
            .max()
            .unwrap_or(0)
    }
}

/// Evict the least-recently-updated `(DraftRegimeId, context_class, sequences)`
/// draft buckets whenever `costs` exceeds [`MAX_COST_BUCKETS`], never evicting `keep`.
fn prune_draft_costs(
    costs: &mut BTreeMap<(DraftRegimeId, usize, usize), BTreeMap<usize, Durations>>,
    keep: (DraftRegimeId, usize, usize),
) {
    while costs.len() > MAX_COST_BUCKETS {
        let Some(victim) = costs
            .iter()
            .filter(|&(&key, _)| key != keep)
            .min_by_key(|(_, bucket)| bucket.values().map(Durations::latest).max().unwrap_or(0))
            .map(|(&key, _)| key)
        else {
            break;
        };
        costs.remove(&victim);
    }
}

/// Evict the least-recently-updated target buckets whenever `costs` exceeds
/// [`MAX_COST_BUCKETS`], never evicting `keep`.
fn prune_target_costs(
    costs: &mut BTreeMap<(TargetRegimeId, usize, usize), TargetCosts>,
    keep: (TargetRegimeId, usize, usize),
) {
    while costs.len() > MAX_COST_BUCKETS {
        let Some(victim) = costs
            .iter()
            .filter(|&(&key, _)| key != keep)
            .min_by_key(|(_, bucket)| bucket.latest())
            .map(|(&key, _)| key)
        else {
            break;
        };
        costs.remove(&victim);
    }
}

/// The launch costs of one physical regime, context class, and number of
/// requests sharing a launch. Borrows `DraftLoadState`'s draft and target cost
/// tables under the load's lock with zero cloning.
struct RoundCosts<'a> {
    draft_costs: &'a BTreeMap<(DraftRegimeId, usize, usize), BTreeMap<usize, Durations>>,
    target_costs: &'a BTreeMap<(TargetRegimeId, usize, usize), TargetCosts>,
    verify_prior: Option<&'a StreamedVerifyPrior>,
    launch_prices: Option<&'a LaunchPrices>,
    whole_bank_resident: bool,
    draft_regime_id: DraftRegimeId,
    target_regime_id: TargetRegimeId,
    round: u64,
    context_class: usize,
    /// Requests sharing each launch.
    sequences: usize,
    after_drafting: Option<bool>,
    switch_weight: f64,
}

impl<'a> RoundCosts<'a> {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        draft_costs: &'a BTreeMap<(DraftRegimeId, usize, usize), BTreeMap<usize, Durations>>,
        target_costs: &'a BTreeMap<(TargetRegimeId, usize, usize), TargetCosts>,
        verify_prior: Option<&'a StreamedVerifyPrior>,
        launch_prices: Option<&'a LaunchPrices>,
        whole_bank_resident: bool,
        round: u64,
        context_class: usize,
        sequences: usize,
        after_drafting: Option<bool>,
    ) -> Self {
        let target_regime_id = TargetRegimeId(verify_prior.map(|p| p.regime_epoch));
        let draft_regime_id = DraftRegimeId(
            launch_prices
                .is_some_and(LaunchPrices::is_draft_banked)
                .then_some(target_regime_id.0)
                .flatten(),
        );
        Self {
            draft_costs,
            target_costs,
            verify_prior,
            launch_prices,
            whole_bank_resident: whole_bank_resident && verify_prior.is_none(),
            draft_regime_id,
            target_regime_id,
            round,
            context_class,
            sequences,
            after_drafting,
            switch_weight: 0.0,
        }
    }

    fn of(
        state: &'a DraftLoadState,
        context_class: usize,
        sequences: usize,
        after_drafting: Option<bool>,
    ) -> Self {
        Self::from_parts(
            &state.draft_costs,
            &state.target_costs,
            state.verify_prior.as_ref(),
            state.launch_prices.as_ref(),
            state.whole_bank_resident,
            state.rounds,
            context_class,
            sequences,
            after_drafting,
        )
    }

    fn own_draft(&self) -> Option<&BTreeMap<usize, Durations>> {
        self.draft_costs
            .get(&(self.draft_regime_id, self.context_class, self.sequences))
    }

    fn own_target(&self) -> Option<&TargetCosts> {
        self.target_costs
            .get(&(self.target_regime_id, self.context_class, self.sequences))
    }

    /// Draft measurements in the current regime at no longer a context and of
    /// no more requests.
    fn lesser_draft(&self) -> impl Iterator<Item = &BTreeMap<usize, Durations>> + '_ {
        let (regime, context_class, sequences) = (self.draft_regime_id, self.context_class, self.sequences);
        self.draft_costs
            .range((regime, 0, 0)..=(regime, context_class, sequences))
            .filter(move |&(&(r, context, shared), _)| {
                r == regime
                    && context <= context_class
                    && shared <= sequences
                    && (context, shared) != (context_class, sequences)
            })
            .map(|(_, costs)| costs)
    }

    /// Nearest shorter-context `TargetCosts` in the SAME `target_regime_id` and
    /// same `sequences`, ordered from closest context class downward.
    fn lesser_same_seq_target(&self) -> impl Iterator<Item = &TargetCosts> + '_ {
        let (regime, context_class, sequences) = (self.target_regime_id, self.context_class, self.sequences);
        self.target_costs
            .range((regime, 0, 0)..(regime, context_class, 0))
            .rev()
            .filter(move |&(&(r, context, shared), _)| {
                r == regime && context < context_class && shared == sequences
            })
            .map(|(_, costs)| costs)
    }

    /// Best live verify timing for `rows` on streamed MoE (`verify_prior.is_some()`):
    /// checks `own_target().verify_for_rows(rows, round)` first (pure `F == 0`
    /// preferred over mixed `F > 0` at the same total executed rows), then carries
    /// over a fresh proven observation from the nearest shorter context class in
    /// the SAME `target_regime_id` so crossing a power-of-2 position boundary never
    /// discards proven streamed I/O timings.
    fn streamed_verify_for(&self, rows: usize) -> Option<(&TargetCosts, &Durations)> {
        let plain_rows = self.sequences.max(1);
        let is_non_plain = rows > plain_rows;
        if let Some(own) = self.own_target() {
            if let Some(d) = own.verify_for_rows(rows, self.round) {
                if !is_non_plain || d.is_fresh(self.round) {
                    return Some((own, d));
                }
            }
        }
        if self.verify_prior.is_some() {
            for prev in self.lesser_same_seq_target() {
                if let Some(d) = prev.verify_for_rows(rows, self.round) {
                    if d.proven() && d.is_fresh(self.round) {
                        return Some((prev, d));
                    }
                }
            }
        }
        None
    }

    /// Fresh verify outcomes for `pooled_streamed_estimate`: starts with all
    /// fresh pure and mixed `F > 0` outcomes in `own_target()` (keyed by total
    /// executed rows), and fills any unmeasured row width from the nearest
    /// shorter context class's fresh proven outcomes in the SAME regime.
    fn streamed_verify_outcomes(&self) -> Vec<(usize, &TargetCosts, &Durations)> {
        let mut by_rows: BTreeMap<usize, (&TargetCosts, &Durations)> = BTreeMap::new();
        if let Some(own) = self.own_target() {
            for (r, d) in own.verify_outcomes(self.round) {
                by_rows.insert(r, (own, d));
            }
        }
        if self.verify_prior.is_some() {
            for prev in self.lesser_same_seq_target() {
                for (r, d) in prev.verify_outcomes(self.round) {
                    if d.proven() && !by_rows.contains_key(&r) {
                        by_rows.insert(r, (prev, d));
                    }
                }
            }
        }
        by_rows.into_iter().map(|(r, (tc, d))| (r, tc, d)).collect()
    }

    /// Whether residency warmed up after `d` (at `rows`, owned by `source_tc`)
    /// was measured, checking:
    /// 1. Narrower proven passes in `source_tc` itself;
    /// 2. Narrower proven passes in strictly longer context classes up through
    ///    `own_target()` (when `d` was carried over from a shorter context class),
    ///    requiring either no shorter-context proven baseline at `ref_rows`,
    ///    in-bucket downward drift, or a genuine speedup (`< 0.85x`) over the
    ///    nearest shorter context class so steady-latency context crossings
    ///    never false-fire;
    /// 3. Same-width proven passes at strictly longer context classes in the
    ///    same regime that measured strictly newer and faster (`< 0.85x`),
    ///    since a longer context cannot physically be faster unless the backing
    ///    tier warmed up.
    fn is_warmed_up(
        &self,
        prior: &StreamedVerifyPrior,
        rows: usize,
        source_tc: &TargetCosts,
        d: &Durations,
    ) -> bool {
        if source_tc.is_warmed_up(prior, self.sequences, rows, d) {
            return true;
        }
        let regime = self.target_regime_id;
        let sequences = self.sequences;
        // If a strictly longer context class in the same regime already proved
        // this width strictly more recently and faster (< 0.85x), the backing
        // tier has warmed up since `d` was measured.
        let longer_faster = self
            .target_costs
            .range((regime, self.context_class.saturating_add(1), 0)..=(regime, usize::MAX, sequences))
            .filter(|&(&(_, _, shared), _)| shared == sequences)
            .any(|(_, longer)| {
                longer
                    .verify_for_rows(rows, self.round)
                    .filter(|ld| ld.proven())
                    .is_some_and(|ld| {
                        ld.settled_round > d.latest()
                            && ld.settled_round > d.confirmed_against_round
                            && ld.cost() < d.cost() * 0.85
                    })
            });
        if longer_faster {
            return true;
        }
        // Fast path: when `d` already lives in `own_target()`, no strictly
        // longer context class up to `self.context_class` exists.
        if self
            .own_target()
            .is_some_and(|own| std::ptr::eq(own, source_tc))
        {
            return false;
        }
        let Some(source_ctx) = self
            .target_costs
            .range((regime, 0, 0)..(regime, self.context_class, 0))
            .rev()
            .find_map(|(&(_, ctx, shared), tc)| {
                (shared == sequences && std::ptr::eq(tc, source_tc)).then_some(ctx)
            })
        else {
            return false;
        };
        for (&(_, ctx, _), tc) in self
            .target_costs
            .range((regime, source_ctx.saturating_add(1), 0)..=(regime, self.context_class, sequences))
            .filter(|&(&(_, _, shared), _)| shared == sequences)
        {
            for (ref_key, ref_dur) in &tc.outcomes {
                let ref_rows = ref_key.compulsory_rows + ref_key.front_rows;
                if ref_rows >= rows || !ref_dur.proven() {
                    continue;
                }
                let prev_cost = self
                    .target_costs
                    .range((regime, 0, 0)..(regime, ctx, 0))
                    .rev()
                    .filter(|&(&(_, _, shared), _)| shared == sequences)
                    .find_map(|(_, prev)| {
                        prev.verify_for_rows(ref_rows, self.round)
                            .filter(|sr| sr.proven())
                            .map(Durations::cost)
                    });
                let cross_context_drop =
                    prev_cost.is_some_and(|prev| ref_dur.cost() < prev * 0.85);
                let eligible = prev_cost.is_none()
                    || cross_context_drop
                    || ref_dur.drift.drifted_down();
                if eligible
                    && TargetCosts::is_warmed_up_against(
                        prior,
                        sequences,
                        rows,
                        d,
                        ref_rows,
                        ref_dur,
                        cross_context_drop,
                    )
                {
                    return true;
                }
            }
        }
        false
    }

    /// Single-owner check for whether `rows` currently has a proven, live
    /// (non-warmed-up, non-reprobe-due) verify measurement in this regime.
    ///
    /// Used by probe gates (`wider_unsettled`, `knee_probe_verify`,
    /// look-verify) so a stale cold/warm-up verify measurement on EITHER an
    /// unbanked/resident or streamed/banked target triggers a bounded
    /// `look = true` re-probe once `reprobe_interval()` elapses without
    /// mutating steady-state `fastest` / `kept`.
    fn has_proven_live_verify(&self, rows: usize) -> bool {
        let is_non_plain = rows > self.sequences.max(1);
        self.streamed_verify_for(rows).is_some_and(|(tc, d)| {
            d.proven()
                && d.is_fresh(self.round)
                && !(is_non_plain && d.is_reprobe_due(self.round))
                && self
                    .verify_prior
                    .is_none_or(|prior| !is_non_plain || !self.is_warmed_up(prior, rows, tc, d))
        })
    }

    /// Whether `generated`'s active draft timing (in `own_draft()`, or every
    /// inherited entry in `lesser_draft()` when `own_draft()` has none yet)
    /// has expired for a bounded staleness re-probe.
    fn is_draft_reprobe_due(&self, generated: usize) -> bool {
        if generated == 0 {
            return false;
        }
        if let Some(d) = self.own_draft().and_then(|own| own.get(&generated)) {
            return d.is_reprobe_due(self.round);
        }
        let mut found = false;
        for lesser in self.lesser_draft() {
            if let Some(d) = lesser.get(&generated) {
                found = true;
                if !d.is_reprobe_due(self.round) {
                    return false;
                }
            }
        }
        found
    }

    /// Analytical `LaunchPrices` draft duration for `generated` when valid for
    /// this target residency.
    fn launch_price_draft_seconds(&self, generated: usize) -> Option<f64> {
        self.launch_prices
            .filter(|_| self.verify_prior.is_some() || self.launch_prices_verify_valid())
            .and_then(|prices| {
                prices
                    .draft_seconds(
                        self.sequences.max(1) as u32,
                        generated.min(usize::from(u8::MAX)) as u8,
                        self.context_class as u32,
                    )
                    .ok()
                    .flatten()
            })
    }

    /// Target measurements in the current regime at no longer a context and of
    /// no more requests.
    fn lesser_target(&self) -> impl Iterator<Item = &TargetCosts> + '_ {
        let (regime, context_class, sequences) = (self.target_regime_id, self.context_class, self.sequences);
        self.target_costs
            .range((regime, 0, 0)..=(regime, context_class, sequences))
            .filter(move |&(&(r, context, shared), _)| {
                r == regime
                    && context <= context_class
                    && shared <= sequences
                    && (context, shared) != (context_class, sequences)
            })
            .map(|(_, costs)| costs)
    }

    /// Draft measurements in the current regime of as many requests at a
    /// shorter context, with how many times longer this context class is.
    fn shorter_draft(&self) -> impl Iterator<Item = (f64, &BTreeMap<usize, Durations>)> + '_ {
        let (regime, context_class, sequences) = (self.draft_regime_id, self.context_class, self.sequences);
        self.draft_costs
            .range((regime, 0, 0)..(regime, context_class, 0))
            .filter(move |&(&(r, context, shared), _)| r == regime && context < context_class && shared == sequences)
            .map(move |(&(_, context, _), costs)| (context_class as f64 / context as f64, costs))
    }

    /// Target measurements in the current regime of as many requests at a
    /// shorter context, with how many times longer this context class is.
    fn shorter_target(&self) -> impl Iterator<Item = (f64, &TargetCosts)> + '_ {
        let (regime, context_class, sequences) = (self.target_regime_id, self.context_class, self.sequences);
        self.target_costs
            .range((regime, 0, 0)..(regime, context_class, 0))
            .filter(move |&(&(r, context, shared), _)| r == regime && context < context_class && shared == sequences)
            .map(move |(&(_, context, _), costs)| (context_class as f64 / context as f64, costs))
    }

    /// These costs with a round that would switch paying `weight` of the
    /// switch (see [`Self::round`]).
    fn sharing_switches(self, weight: f64) -> Self {
        Self {
            switch_weight: weight,
            ..self
        }
    }

    /// Whether the target table is in a total cold-start `M = 1` lockout:
    /// plain decode (`verify[sequences]`) has proven fresh more recently than
    /// every measured non-plain width, and every measured non-plain width is
    /// still unproven (`!d.proven()`) and super-linear (`d.cost() > scale * plain.cost()`).
    ///
    /// When true, any non-plain width at least `d.reprobe_interval()` rounds
    /// old is superseded for re-probe so cold JIT/warmup spikes on rounds 1..3
    /// cannot permanently lock out drafting once plain decode settles warm,
    /// without re-probing a genuinely slow wide cliff when narrower widths
    /// already draft cleanly.
    fn unproven_superseded(&self, d: &Durations, scale: f64) -> bool {
        if d.proven() {
            return false;
        }
        let plain_rows = self.sequences.max(1);
        self.own_target().is_some_and(|own| {
            own.pure_verify(plain_rows).is_some_and(|plain| {
                let plain_earliest = plain.earliest();
                // Structural cold-window M=1 lockout: every measured non-plain
                // width is unproven and predates `plain`'s entire proven window
                // by at least one `COST_SAMPLES` window (proving `plain` is
                // actively locking out drafting rather than merely completing
                // its initial `plain_unsettled` burst), with at least one
                // unproven width showing super-linear cold inflation.
                let min_gap = COST_SAMPLES as u64;
                let unproven_m1_lockout = plain_earliest.saturating_sub(d.latest()) >= min_gap
                    && own.pure_verify_iter().any(|(r, other)| {
                        r > plain_rows
                            && !other.proven()
                            && other.cost() > plain.cost() * (r as f64 / plain_rows as f64)
                    })
                    && own.pure_verify_iter().all(|(r, other)| {
                        r <= plain_rows
                            || (!other.proven()
                                && plain_earliest.saturating_sub(other.latest()) >= min_gap)
                    });
                let dead_zone_lockout = d.cost() > plain.cost() * scale
                    && own.pure_verify_iter().all(|(r, other)| {
                        r <= plain_rows
                            || (!other.proven()
                                && plain.latest() > other.latest()
                                && other.cost() > plain.cost() * (r as f64 / plain_rows as f64))
                    });
                plain.proven()
                    && plain.is_fresh(self.round)
                    && plain.latest() > d.latest()
                    && (unproven_m1_lockout || dead_zone_lockout)
            })
        })
    }

    fn at_least_live(
        costs: &BTreeMap<usize, Durations>,
        size: usize,
        mut is_live: impl FnMut(usize, &Durations) -> bool,
    ) -> f64 {
        costs
            .range(..=size)
            .filter(|&(&rows, durations)| is_live(rows, durations))
            .map(|(_, durations)| durations.cost())
            .fold(0.0, f64::max)
    }

    fn draft_seconds_from_table(&self, size: usize) -> f64 {
        let own = self.own_draft();
        let banked_draft = self.is_streamed();
        let is_live = |generated: usize, d: &Durations| {
            (!banked_draft || d.is_fresh(self.round))
                && !self.unproven_superseded(d, generated.max(1) as f64)
        };
        let unproven = match own.and_then(|own| own.get(&size)).filter(|d| is_live(size, d)) {
            Some(durations) if durations.proven() => return durations.cost(),
            Some(durations) => durations.cost(),
            None => own
                .into_iter()
                .map(|own| Self::at_least_live(own, size, is_live))
                .chain(self.lesser_draft().map(|measured| Self::at_least_live(measured, size, is_live)))
                .fold(0.0, f64::max),
        };
        let larger = own
            .into_iter()
            .flat_map(|own| own.range(size + 1..))
            .filter(|(_, larger)| larger.proven() && (!banked_draft || larger.is_fresh(self.round)))
            .map(|(_, larger)| larger.cost());
        let shorter = self.shorter_draft().filter_map(|(ratio, measured)| {
            measured
                .get(&size)
                .filter(|durations| durations.proven() && (!banked_draft || durations.is_fresh(self.round)))
                .map(|durations| ratio * durations.cost())
        });
        larger.chain(shorter).fold(unproven, f64::min)
    }

    /// Whether this load is a streamed/banked MoE load (either `verify_prior`
    /// has populated or `launch_prices.is_banked()` is true).
    fn is_streamed(&self) -> bool {
        self.verify_prior.is_some()
            || self.launch_prices.is_some_and(LaunchPrices::is_banked)
    }

    /// On banked/streamed MoE before `verify_prior` populates, an unproven
    /// (`!d.proven()`) cold wider verify sample (`rows > plain_rows`) that
    /// predates a strictly narrower proven width (`ref_rows < rows`) and
    /// exceeds the sub-linear upper bound `ref_dur.cost() * (rows / ref_rows)`
    /// is structurally stale and must be invalidated for re-probe.
    fn unproven_superlinear_verify(&self, rows: usize, d: &Durations) -> bool {
        if d.proven()
            || self.verify_prior.is_some()
            || !self.launch_prices.is_some_and(LaunchPrices::is_banked)
        {
            return false;
        }
        self.own_target().is_some_and(|own| {
            own.outcomes.iter().any(|(ref_key, ref_dur)| {
                let ref_rows = ref_key.compulsory_rows + ref_key.front_rows;
                ref_rows < rows
                    && ref_dur.proven()
                    && ref_dur.settled_round > d.latest()
                    && ref_dur.settled_round > d.confirmed_against_round
                    && ref_dur.cost() * (rows as f64 / ref_rows.max(1) as f64) < d.cost()
            })
        })
    }

    fn at_least_live_verify(
        costs: &TargetCosts,
        size: usize,
        round: u64,
        mut is_live: impl FnMut(usize, &Durations) -> bool,
    ) -> f64 {
        costs
            .verify_outcomes(round)
            .into_iter()
            .filter(|&(rows, durations)| rows <= size && is_live(rows, durations))
            .map(|(_, durations)| durations.cost())
            .fold(0.0, f64::max)
    }

    fn verify_seconds_from_table(&self, size: usize) -> f64 {
        let own = self.own_target();
        let plain_rows = self.sequences.max(1);
        let is_non_plain = size > plain_rows;
        let streamed = self.is_streamed();
        let is_live = |rows: usize, durations: &Durations| {
            rows <= plain_rows
                || ((!streamed || durations.is_fresh(self.round))
                    && !self.unproven_superseded(durations, rows as f64 / plain_rows as f64)
                    && !self.unproven_superlinear_verify(rows, durations))
        };
        let unproven = match own
            .and_then(|own| own.verify_for_rows(size, self.round))
            .filter(|d| (!is_non_plain || d.is_fresh(self.round)) && is_live(size, d))
        {
            Some(durations) if durations.proven() => return durations.cost(),
            Some(durations) => durations.cost(),
            None => {
                if !streamed && is_non_plain {
                    let size_class = row_class(size);
                    let mut narrower_class_floor = 0.0f64;
                    let mut own_same_class_proven: Option<(usize, f64)> = None;
                    let mut lesser_same_class_le_proven = 0.0f64;
                    let mut own_same_class_unproven: Option<(usize, f64)> = None;
                    let mut same_class_le_unproven = 0.0f64;
                    for (is_own, measured) in own
                        .into_iter()
                        .map(|m| (true, m))
                        .chain(self.lesser_target().map(|m| (false, m)))
                    {
                        for (rows, d) in measured.verify_outcomes(self.round) {
                            if !is_live(rows, d) {
                                continue;
                            }
                            if rows > plain_rows
                                && size_class.is_some()
                                && row_class(rows) == size_class
                            {
                                if is_own {
                                    let dist = rows.abs_diff(size);
                                    let slot = if d.proven() {
                                        &mut own_same_class_proven
                                    } else {
                                        if rows <= size {
                                            same_class_le_unproven =
                                                same_class_le_unproven.max(d.cost());
                                        }
                                        &mut own_same_class_unproven
                                    };
                                    let replace = slot.is_none_or(|(best_dist, best_cost)| {
                                        dist < best_dist
                                            || (dist == best_dist && d.cost() > best_cost)
                                    });
                                    if replace {
                                        *slot = Some((dist, d.cost()));
                                    }
                                } else if rows <= size {
                                    if d.proven() {
                                        lesser_same_class_le_proven =
                                            lesser_same_class_le_proven.max(d.cost());
                                    } else {
                                        same_class_le_unproven =
                                            same_class_le_unproven.max(d.cost());
                                    }
                                }
                            } else if rows <= size {
                                narrower_class_floor = narrower_class_floor.max(d.cost());
                            }
                        }
                    }
                    if let Some((_, proven_cost)) = own_same_class_proven {
                        // Proven same-class outcome supersedes same-class
                        // singletons on either side and across lesser contexts
                        // (e.g. singleton V(10)=100 at ctx2048 or ctx4096, or
                        // V(16)=100, cannot override proven V(12)=35 for V(13)).
                        proven_cost
                            .max(lesser_same_class_le_proven)
                            .max(narrower_class_floor)
                    } else if lesser_same_class_le_proven > 0.0 {
                        lesser_same_class_le_proven.max(narrower_class_floor)
                    } else if let Some((_, unproven_cost)) = own_same_class_unproven {
                        unproven_cost
                            .max(same_class_le_unproven)
                            .max(narrower_class_floor)
                    } else {
                        same_class_le_unproven.max(narrower_class_floor)
                    }
                } else {
                    own.into_iter()
                        .chain(self.lesser_target())
                        .map(|measured| Self::at_least_live_verify(measured, size, self.round, is_live))
                        .fold(0.0, f64::max)
                }
            }
        };
        let larger = own
            .into_iter()
            .flat_map(|own| own.verify_outcomes(self.round))
            .filter(|&(rows, larger)| rows > size && larger.proven() && larger.is_fresh(self.round))
            .map(|(_, larger)| larger.cost());
        let shorter = self.shorter_target().filter_map(|(ratio, measured)| {
            measured
                .verify_for_rows(size, self.round)
                .filter(|durations| durations.proven() && (size <= plain_rows || durations.is_fresh(self.round)))
                .map(|durations| ratio * durations.cost())
        });
        larger.chain(shorter).fold(unproven, f64::min)
    }

    /// Whether GPU-only `LaunchPrices` `.resident` accurately models this target's
    /// verify cost curve: true for non-banked targets and for whole-bank resident
    /// MoE targets (`whole_bank_resident == true`, zero SSD misses); false for
    /// partially-streamed banks where `.resident` omits SSD miss service.
    fn launch_prices_verify_valid(&self) -> bool {
        self.launch_prices
            .is_some_and(|p| !p.is_banked() || self.whole_bank_resident)
    }

    /// GPU-only `LaunchPrices` `.resident` verify duration for `rows` when valid
    /// for this target residency (`launch_prices_verify_valid()`).
    fn launch_price_verify_seconds(&self, rows: usize) -> Option<f64> {
        let prices = self.launch_prices.filter(|_| self.launch_prices_verify_valid())?;
        let seq = self.sequences.max(1) as u32;
        let depth = self.context_class as u32;
        let seconds = if rows == self.sequences.max(1) {
            prices.plain_seconds(seq, depth).ok().map(|f| f.resident)
        } else {
            prices.verify_seconds(seq, rows as u32, depth).ok().map(|f| f.resident)
        }?;
        (seconds.is_finite() && seconds > 0.0).then_some(seconds)
    }

    /// Anchor `LaunchPrices` `.resident` ratios to fresh live pure verify
    /// measurements on a whole-bank resident MoE (`whole_bank_resident == true`,
    /// `verify_prior == None`) so unmeasured widths keep the analytical
    /// unique-expert DRAM curve calibrated to live hardware speed instead of
    /// flattening to `at_least_live_verify` or mixing cold prior scale against
    /// live durations.
    fn anchored_launch_price_verify(&self, rows: usize) -> Option<f64> {
        if !self.whole_bank_resident || !self.launch_prices.is_some_and(LaunchPrices::is_banked) {
            return None;
        }
        let prior_rows = self.launch_price_verify_seconds(rows)?;
        let own = self.own_target()?;
        let plain_rows = self.sequences.max(1);
        let mut ratios = Vec::new();
        let mut narrower_proven_floor = 0.0f64;
        for (r, d) in own.pure_verify_iter() {
            if !d.measured() {
                continue;
            }
            if r > plain_rows
                && (!d.is_fresh(self.round)
                    || self.unproven_superseded(d, r as f64 / plain_rows as f64)
                    || self.unproven_superlinear_verify(r, d))
            {
                continue;
            }
            if r <= rows && d.proven() {
                narrower_proven_floor = narrower_proven_floor.max(d.cost());
            }
            if let Some(prior_r) = self.launch_price_verify_seconds(r) {
                let ratio = d.cost() / prior_r;
                if ratio.is_finite() && ratio > 0.0 {
                    ratios.push(ratio);
                }
            }
        }
        if ratios.is_empty() {
            return None;
        }
        ratios.sort_by(f64::total_cmp);
        let alpha = ratios[(ratios.len() - 1) / 2];
        let est = (alpha * prior_rows).max(narrower_proven_floor);
        (est.is_finite() && est > 0.0).then_some(est)
    }

    fn draft(&self, generated: usize) -> f64 {
        if generated == 0 {
            return 0.0;
        }
        let prior = self.launch_price_draft_seconds(generated);
        let plain_rows = self.sequences.max(1);
        let banked_draft = self.draft_regime_id.0.is_some();
        let has_live_draft = self.own_draft().is_some_and(|own| {
            own.get(&generated).is_some_and(|d| {
                let draft_fresh = d.is_fresh(self.round)
                    && (!banked_draft || self.round.saturating_sub(d.latest()) < 100);
                if !draft_fresh || self.unproven_superseded(d, generated as f64) {
                    return false;
                }
                // On a banked drafter, if cold-bank draft samples were recorded before
                // plain decode warmed up, expire them once 4 rounds elapse so cold
                // DSpark rounds cannot lock out drafting while the bank warms.
                if banked_draft && self.round.saturating_sub(d.latest()) >= 4 {
                    let plain_warmed = self.own_target().is_some_and(|own_target| {
                        own_target.pure_verify(plain_rows).is_some_and(|plain| {
                            plain.proven() && plain.is_fresh(self.round) && plain.latest() > d.latest()
                        })
                    });
                    if plain_warmed && prior.is_none_or(|p| p < d.cost()) {
                        return false;
                    }
                }
                true
            })
        });
        if !has_live_draft {
            if let Some(prior) = prior {
                return prior;
            }
        }
        self.draft_seconds_from_table(generated)
    }

    fn prior_verify_seconds(prior: &StreamedVerifyPrior, sequences: usize, rows: usize) -> Option<f64> {
        if prior.verify_seconds.is_empty() {
            return None;
        }
        let k = (rows / sequences.max(1)).saturating_sub(1);
        if let Some(&seconds) = prior.verify_seconds.get(k) {
            return Some(seconds);
        }
        let last_idx = prior.verify_seconds.len() - 1;
        let last = prior.verify_seconds[last_idx];
        let slope = if last_idx > 0 {
            (last - prior.verify_seconds[last_idx - 1]).max(0.0)
        } else {
            0.0
        };
        Some(last + (k - last_idx) as f64 * slope)
    }

    /// Miss-normalized verify duration estimate for `rows` on streamed MoE
    /// across all fresh pure verify samples on the same side of
    /// `prior.vram_knee_rows` as `rows`.
    ///
    /// - When 2+ distinct widths have fresh samples on this knee side, fits a
    ///   robust Theil-Sen affine model (`intercept + slope * (rows - 1)`) using
    ///   the pairwise median exposed-miss service slope across `(r_i, t_i)` and
    ///   `(r_j, t_j)` (`r_j > r_i`). This directly tracks the live marginal SSD
    ///   cost per extra verify row (so flat or optimistic priors never
    ///   over-select rejected tail positions) while remaining immune to
    ///   single-round SSD miss bursts (`29.3%` breakdown point).
    /// - When only 1 width has fresh samples (or the empirical slope is
    ///   non-positive from noise), anchors `prior` by the pooled median scale
    ///   `alpha = median(t_i / prior(r_i))`.
    fn pooled_streamed_estimate(&self, prior: &StreamedVerifyPrior, rows: usize) -> Option<f64> {
        let outcomes = self.streamed_verify_outcomes();
        if outcomes.is_empty() {
            return None;
        }
        let above_knee = prior.vram_knee_rows.is_some_and(|knee| rows > knee);
        let mut points: Vec<(usize, f64)> = Vec::new();
        let mut ratios: Vec<f64> = Vec::new();
        let mut distinct_widths = 0usize;
        let mut plain_live_cost: Option<f64> = None;
        let mut has_proven_wider = false;
        let mut narrower_proven_floor: f64 = 0.0;
        let plain_rows = self.sequences.max(1);
        for (r, tc, d) in outcomes {
            if !d.is_fresh(self.round) {
                continue;
            }
            if r > plain_rows && self.is_warmed_up(prior, r, tc, d) {
                continue;
            }
            if r <= rows && d.proven() {
                narrower_proven_floor = narrower_proven_floor.max(d.cost());
            }
            if prior.vram_knee_rows.is_some_and(|knee| (r > knee) != above_knee) {
                continue;
            }
            let prior_r = Self::prior_verify_seconds(prior, self.sequences, r).filter(|&p| p > 0.0);
            let before = points.len();
            for sample in d.as_slice() {
                let s = d.projected_seconds(sample);
                if s > 0.0 {
                    points.push((r, s));
                    if let Some(p) = prior_r {
                        ratios.push(s / p);
                    }
                }
            }
            if points.len() > before {
                distinct_widths += 1;
                if r == plain_rows {
                    plain_live_cost = Some(d.cost());
                } else if d.proven() {
                    has_proven_wider = true;
                }
            }
        }
        let prior_rows = Self::prior_verify_seconds(prior, self.sequences, rows).filter(|&p| p > 0.0);
        // Never let wider verify widths (`r > plain_rows`) extrapolate `V(1)`
        // upward:
        // - If `V(1)` already has fresh live samples (even 1-2 unproven ones),
        //   cap `V(1)` at its own live measured cost so thrashing `V(k > 1)`
        //   never overwrites a fast live `V(1)` measurement.
        // - If `V(1)` is unmeasured and at least one wider width is proven
        //   (`>= COST_SAMPLES` samples, ruling out single-round SSD spikes),
        //   cap `V(1)` at `prior(1)` so persistent thrashing (`alpha > 1`)
        //   cannot cancel out of `V(k) / V(1)`.
        let plain_cap = if rows == plain_rows {
            if let Some(cost) = plain_live_cost {
                Some(cost)
            } else if has_proven_wider {
                prior_rows
            } else {
                None
            }
        } else {
            None
        };
        if distinct_widths >= 2 {
            let mut slopes: Vec<f64> = Vec::new();
            for i in 0..points.len() {
                for j in (i + 1)..points.len() {
                    let (r1, t1) = points[i];
                    let (r2, t2) = points[j];
                    if r1 != r2 {
                        let (lo_r, lo_t, hi_r, hi_t) = if r1 < r2 { (r1, t1, r2, t2) } else { (r2, t2, r1, t1) };
                        slopes.push((hi_t - lo_t) / (hi_r - lo_r) as f64);
                    }
                }
            }
            if !slopes.is_empty() {
                slopes.sort_by(f64::total_cmp);
                let slope = slopes[(slopes.len() - 1) / 2];
                if slope > 0.0 {
                    let mut intercepts: Vec<f64> = points
                        .iter()
                        .map(|&(r, t)| t - slope * r.saturating_sub(1) as f64)
                        .collect();
                    intercepts.sort_by(f64::total_cmp);
                    let intercept = intercepts[(intercepts.len() - 1) / 2].max(0.0);
                    let mut est =
                        (intercept + slope * rows.saturating_sub(1) as f64).max(narrower_proven_floor);
                    if let Some(cap) = plain_cap {
                        est = est.min(cap);
                    }
                    if est > 0.0 {
                        return Some(est);
                    }
                }
            }
        }
        if ratios.is_empty() {
            return None;
        }
        let prior_rows = prior_rows?;
        ratios.sort_by(f64::total_cmp);
        let alpha = ratios[(ratios.len() - 1) / 2];
        let mut est = (alpha * prior_rows).max(narrower_proven_floor);
        if let Some(cap) = plain_cap {
            est = est.min(cap);
        }
        (est > 0.0).then_some(est)
    }

    /// Derived prior duration for plain decode (`rows == self.sequences`) from
    /// the current regime's `StreamedVerifyPrior` (anchored via the pooled
    /// miss-normalized regime estimate if any fresh samples exist) or non-banked
    /// `LaunchPrices`, without falling back to stale `lesser_target()` measurements.
    fn derived_plain_prior(&self) -> Option<f64> {
        let rows = self.sequences.max(1);
        if let Some(prior) = self.verify_prior {
            if let Some(est) = self.pooled_streamed_estimate(prior, rows) {
                return Some(est);
            }
            if let Some(prior_rows) = Self::prior_verify_seconds(prior, self.sequences, rows) {
                if prior_rows > 0.0 {
                    return Some(prior_rows);
                }
            }
        }
        if self.own_target().is_none_or(|own| !own.has_any_pure()) {
            if let Some(prior) = self.launch_price_verify_seconds(rows) {
                return Some(prior);
            }
        } else if let Some(anchored) = self.anchored_launch_price_verify(rows) {
            return Some(anchored);
        }
        None
    }

    fn verify(&self, rows: usize) -> f64 {
        let is_non_plain = rows > self.sequences.max(1);
        // On streamed MoE (`verify_prior.is_some()`), single-round SSD/miss
        // bursts vary 2-4x from token to token: require a proven median
        // (`COST_SAMPLES = 3`) before overriding the anchored `StreamedVerifyPrior`
        // so one noisy verify spike or one lucky low-miss plain round cannot
        // collapse draft width to M = 1.
        let streamed = self.verify_prior.is_some();
        let plain_rows = self.sequences.max(1);
        let live_entry = self.streamed_verify_for(rows).filter(|&(tc, d)| {
            let valid = (!streamed || d.proven())
                && (!is_non_plain || d.is_fresh(self.round))
                && (!is_non_plain
                    || (!self.unproven_superseded(d, rows as f64 / plain_rows as f64)
                        && !self.unproven_superlinear_verify(rows, d)));
            if !valid {
                return false;
            }
            // On streamed MoE, invalidate non-plain verify entries structurally
            // when residency warmed up (in `tc` or a newer/longer context class).
            if streamed && is_non_plain {
                if let Some(prior) = self.verify_prior {
                    if self.is_warmed_up(prior, rows, tc, d) {
                        return false;
                    }
                }
            }
            true
        });
        let has_live = live_entry.is_some();
        if let Some(prior) = self.verify_prior {
            if let Some(prior_rows) = Self::prior_verify_seconds(prior, self.sequences, rows) {
                if let Some((_, d)) = live_entry {
                    // Once `V(1)` itself is proven and fresh, trust its
                    // live 3-sample median unconditionally — never let
                    // thrashing `V(k > 1)` pull `V(1)` upward.
                    if !is_non_plain {
                        return d.cost();
                    }
                    // Once both `V(1)` and `V(rows)` are proven and
                    // fresh, trust `V(rows)`'s proven 3-sample median
                    // directly so fast `V(1)` never pulls a proven
                    // thrashing `V(k > 1)` downward (the 3-sample
                    // median already rejects single-round SSD spikes).
                    let plain_proven = self
                        .streamed_verify_for(plain_rows)
                        .is_some_and(|(_, p)| p.proven() && p.is_fresh(self.round));
                    if plain_proven {
                        return d.cost();
                    }
                    if let Some(pooled_est) = self.pooled_streamed_estimate(prior, rows) {
                        let samples = d.as_slice();
                        let min_s = samples
                            .iter()
                            .map(|s| d.projected_seconds(s))
                            .fold(f64::INFINITY, f64::min);
                        let max_s = samples
                            .iter()
                            .map(|s| d.projected_seconds(s))
                            .fold(0.0f64, f64::max);
                        let consistent_slow_cliff = min_s > pooled_est * 1.25;
                        let consistent_fast_regime = max_s < pooled_est * 0.80;
                        if !consistent_slow_cliff && !consistent_fast_regime {
                            return pooled_est;
                        }
                    }
                    return d.cost();
                } else {
                    if let Some(anchored) = self.pooled_streamed_estimate(prior, rows) {
                        // When anchoring a wider width from plain `M = 1`
                        // decode, if a fresh re-probe already measured strictly
                        // faster than the anchored prior, trust it immediately so
                        // one successful trial exits `M = 1` without waiting for
                        // 3 separate trials.
                        if is_non_plain {
                            if let Some((_, live)) = self
                                .streamed_verify_for(rows)
                                .filter(|&(tc, d)| {
                                    d.measured()
                                        && d.is_fresh(self.round)
                                        && !self.is_warmed_up(prior, rows, tc, d)
                                        && d.cost() < anchored
                                })
                            {
                                return live.cost();
                            }
                        }
                        return anchored;
                    }
                    return prior_rows;
                }
            }
        }
        if !has_live {
            // Only use GPU-only `LaunchPrices` resident priors on cold start (before any
            // verify launch is measured) for non-banked or whole-bank resident targets;
            // partially-streamed banked MoE targets include streaming miss service that
            // `.resident` omits. Once a whole-bank resident MoE has live pure verify
            // observations, anchor unmeasured widths by median live/prior ratio so the
            // physical unique-expert DRAM curve is preserved without mixing cold prior
            // scale against live durations.
            if self.own_target().is_none_or(|own| !own.has_any_pure()) {
                if let Some(prior) = self.launch_price_verify_seconds(rows) {
                    return prior;
                }
            } else if let Some(anchored) = self.anchored_launch_price_verify(rows) {
                return anchored;
            }
        }
        self.verify_seconds_from_table(rows)
    }

    /// What changing between drafting and not costs a round beyond its
    /// launches: measured here in the current regime, or else the most it
    /// measured at no longer a context (it enters pairs and restarts a
    /// pipeline, not attention).
    fn switch(&self, switch: Switch) -> Option<f64> {
        let streamed = self.is_streamed();
        if let Some(own) = self
            .own_target()
            .map(|own| own.switch(switch))
            .filter(|durations| durations.measured() && (!streamed || durations.is_fresh(self.round)))
        {
            return Some(own.cost());
        }
        self.lesser_target()
            .map(|costs| costs.switch(switch))
            .filter(|durations| durations.measured() && (!streamed || durations.is_fresh(self.round)))
            .map(Durations::cost)
            .reduce(f64::max)
    }

    /// The switch a round drafting (or preparing to) or not makes from the
    /// request's previous round.
    fn switching(&self, drafting: bool) -> Option<Switch> {
        match (self.after_drafting, drafting) {
            (Some(false), true) => Some(Switch::Enter),
            (Some(true), false) => Some(Switch::Leave),
            _ => None,
        }
    }

    /// Seconds of a round generating `generated` and verifying `verified`,
    /// in launches whose other requests take the same rows, with its share
    /// of what changing between drafting and not costs.
    fn round(&self, generated: usize, verified: usize) -> f64 {
        let switch = self
            .switching(generated > 0)
            .and_then(|switch| self.switch(switch))
            .map_or(0.0, |switch| self.switch_weight * switch);
        (self.draft(generated) + self.verify(self.sequences * (verified + 1)) + switch).max(1e-9)
    }

    /// What a round generating `generated` that is a look pays for its
    /// switches beyond its share: a look that switches (one drafting after
    /// a round that did not, or a plain one after a round that drafted)
    /// does so for its round alone, so it switches and switches back whole.
    fn excursion(&self, generated: usize) -> f64 {
        let Some(there) = self.switching(generated > 0) else {
            return 0.0;
        };
        let back = match there {
            Switch::Enter => Switch::Leave,
            Switch::Leave => Switch::Enter,
        };
        let cost = |switch| self.switch(switch).unwrap_or(0.0);
        (1.0 - self.switch_weight) * cost(there) + cost(back)
    }

    /// Build a [`PassCostModel`] representing this round's target verify and
    /// switch costs for `verified in 0..=max_v` so `DraftController` and
    /// `share_rows` score exclusively through [`DecodePassScorer`].
    ///
    /// When `self.verify_prior` is present (banked streamed MoE), builds from
    /// [`PassCostModel::from_streamed_prior`] anchored to live `self.verify(..)`
    /// while keeping `compute` vs `io` separated so front rows (`F > 0`) earn
    /// `front_credit` only when idle path slack (`compute > io`) hides their
    /// physical transfer (`front_waste + front_credit`).
    fn pass_cost_model(&self, generated: usize, max_v: usize) -> PassCostModel {
        let switch = self
            .switching(generated > 0)
            .and_then(|switch| self.switch(switch))
            .map_or(0.0, |switch| self.switch_weight * switch);
        if let Some(prior) = self.verify_prior {
            let mut model = PassCostModel::from_streamed_prior(prior);
            let row_count = 1 + max_v;
            let mut by_rows = Vec::with_capacity(row_count);
            let mut anchored_io = Vec::with_capacity(row_count);
            let mut max_io_inflation = 1.0f64;
            for r in 1..=row_count {
                let prior_c = model.compute.seconds(r);
                let prior_io = model.io.compulsory_io_seconds(r - 1);
                let prior_total = prior_c.max(prior_io);
                let live_total = self.verify(self.sequences * r);
                if prior_total > 0.0 && live_total.is_finite() && live_total > 0.0 {
                    let scale = live_total / prior_total;
                    by_rows.push(prior_c * scale);
                    anchored_io.push(prior_io * scale);
                    if r > 1 && prior_io > 0.0 {
                        max_io_inflation = max_io_inflation.max(scale);
                    }
                } else {
                    by_rows.push(live_total.max(0.0));
                    anchored_io.push(prior_io);
                }
            }
            model.compute = ComputePricing { by_rows };
            if let RowMissPricing::ExpectedRates {
                exact_row_misses,
                verify_marginal_misses,
                front_tail_misses,
                demand_seconds_per_miss,
                ..
            } = &mut model.io
            {
                let exact = anchored_io.first().copied().unwrap_or(0.0).max(0.0);
                let marginals: Vec<f64> = anchored_io
                    .windows(2)
                    .map(|w| (w[1] - w[0]).max(0.0))
                    .collect();
                let has_io = exact > 0.0 || marginals.iter().any(|&m| m > 0.0);
                *exact_row_misses = exact;
                *verify_marginal_misses = marginals;
                if max_io_inflation > 1.0 {
                    for waste in front_tail_misses.iter_mut() {
                        *waste *= max_io_inflation;
                    }
                }
                *demand_seconds_per_miss = if has_io { 1.0 } else { 0.0 };
            }
            model.verify_host_overhead_seconds += switch;
            model.non_verify_host_overhead_seconds += switch;
            return model;
        }
        let by_rows = (0..=max_v)
            .map(|v| self.verify(self.sequences * (v + 1)))
            .collect();
        PassCostModel {
            compute: ComputePricing { by_rows },
            io: RowMissPricing::ExpectedRates {
                exact_row_misses: 0.0,
                verify_marginal_misses: Vec::new(),
                front_tail_misses: Vec::new(),
                demand_seconds_per_miss: 0.0,
                speculative_seconds_per_miss: 0.0,
                displacement_seconds_per_miss: 0.0,
                ddr_contention_seconds_per_miss: 0.0,
            },
            front_credit: FrontCreditModel::default(),
            verify_host_overhead_seconds: switch,
            verify_host_overhead_per_step_seconds: 0.0,
            non_verify_host_overhead_seconds: switch,
        }
    }

    /// The price of a round's launches when both are measured here in the
    /// current regime.
    fn steady(&self, generated: usize, rows: usize) -> Option<f64> {
        let drafted = generated == 0 || self.own_draft().is_some_and(|own| own.contains_key(&generated));
        let verified = self.own_target().is_some_and(|own| own.contains_pure(rows));
        (drafted && verified).then(|| self.draft(generated) + self.verify(rows))
    }
}

/// A request's drafted block awaiting verification, for sharing one
/// launch's rows among the requests in it.
#[derive(Clone, Debug)]
pub struct DraftOutlook {
    load: Arc<DraftLoad>,
    context_class: usize,
    /// How often its blocks are right through each depth of this block.
    right: Vec<f64>,
    /// Seconds its drafter launch took.
    draft_seconds: f64,
}

/// The target rows each of several requests takes in one verification
/// launch of at most `rows`: its anchor's and those of the proposals it
/// verifies. Delegates shared row-grant reservation and repricing to the
/// single-owner [`seal_batch_plans`], evaluating each power-of-two launch row
/// class and picking the class committing the most tokens per second.
/// `None` when fewer than two requests share the launch: one request decides
/// for itself.
pub fn share_rows(outlooks: &[DraftOutlook], rows: usize) -> Option<Vec<usize>> {
    let requests = outlooks.len();
    if requests < 2 || rows < requests {
        return None;
    }
    let context_class = outlooks.iter().map(|outlook| outlook.context_class).max()?;
    let state = outlooks[0].load.lock();
    let costs = RoundCosts::of(&state, context_class, requests, None);
    let drafted: f64 = outlooks.iter().map(|outlook| outlook.draft_seconds).sum();
    let max_proposals: usize = outlooks.iter().map(|outlook| outlook.right.len()).sum();

    let mut best: Option<(Vec<usize>, f64)> = None;
    let mut class = requests.next_power_of_two();
    loop {
        let budget = class.min(rows).min(requests + max_proposals);
        let class_verify = costs.verify(budget);
        // Within a fixed launch row class `budget`, every request shares the
        // same launch time `class_verify`, so `seal_batch_plans` allocates
        // extra rows to the highest-acceptance proposals across requests
        // without ever overbooking `budget`.
        let candidates: Vec<BatchPlanCandidate> = outlooks
            .iter()
            .enumerate()
            .map(|(idx, outlook)| BatchPlanCandidate {
                pass_id: PassId {
                    request: RequestId(idx as u64),
                    generation: 0,
                    pass: 0,
                },
                actual_generated: outlook.right.len(),
                draft_seconds_paid: 0.0,
                acceptance: AcceptanceProfile::Cumulative(outlook.right.clone()),
                horizon: HorizonLimits::UNBOUNDED,
                costs: PassCostModel {
                    compute: ComputePricing {
                        by_rows: vec![class_verify.max(1e-9); 1 + outlook.right.len()],
                    },
                    io: RowMissPricing::ExpectedRates {
                        exact_row_misses: 0.0,
                        verify_marginal_misses: Vec::new(),
                        front_tail_misses: Vec::new(),
                        demand_seconds_per_miss: 0.0,
                        speculative_seconds_per_miss: 0.0,
                        displacement_seconds_per_miss: 0.0,
                        ddr_contention_seconds_per_miss: 0.0,
                    },
                    front_credit: FrontCreditModel::default(),
                    verify_host_overhead_seconds: 0.0,
                    verify_host_overhead_per_step_seconds: 0.0,
                    non_verify_host_overhead_seconds: 0.0,
                },
                cancelled: false,
            })
            .collect();
        let sealed = seal_batch_plans(&candidates, budget).ok()?;
        let tokens: f64 = sealed
            .plans
            .iter()
            .map(|plan| plan.pricing.expected_tokens)
            .sum();
        let used_rows = sealed.total_reserved_rows;
        let rate = tokens / (drafted + costs.verify(budget)).max(1e-9);
        if best.as_ref().is_none_or(|(_, best_rate)| rate > *best_rate) {
            let shares = sealed.plans.iter().map(|plan| plan.total_rows()).collect();
            best = Some((shares, rate));
        }
        if class >= rows || used_rows == requests + max_proposals {
            break;
        }
        class *= 2;
    }
    best.map(|(shares, _)| shares)
}

/// Workload-level empirical probability that a suffix-match (`PLD`) round
/// exits back to neural drafting (`1 / E[span_len]`), observed across both
/// taken and declined matches (once a full PLD round's tokens commit) as well
/// as executed terminal spans.
///
/// Uses exact sample mean up to `1 / USUAL` (32) observations, then EMA(`USUAL`).
#[derive(Clone, Copy, Debug, Default)]
struct PldExitRate {
    rate: f64,
    samples: u32,
    covering: bool,
}

impl PldExitRate {
    fn record(&mut self, exited: bool, covering: bool) {
        if self.covering && !covering {
            *self = Self::default();
        }
        self.samples = self.samples.saturating_add(1);
        self.covering = covering;
        let outcome = if exited { 1.0 } else { 0.0 };
        let weight = (1.0 / f64::from(self.samples)).max(USUAL);
        self.rate += weight * (outcome - self.rate);
    }

    fn settle(&mut self) {
        if self.covering {
            *self = Self::default();
        }
    }

    fn rate(&self) -> f64 {
        if self.samples > 0 { self.rate } else { 1.0 }
    }
}

/// Shared mutable state of a [`DraftLoad`], guarded by a single mutex so
/// coupled fields (draft costs, regime-keyed target costs, cover state,
/// rounds, depth means + calibration, and look budgets) update atomically
/// with no nested locks.
#[derive(Clone, Debug)]
struct DraftLoadState {
    /// Drafter launch costs by `(DraftRegimeId, context_class, sequences)`:
    /// `DraftRegimeId(None)` for resident drafters (so target-bank resizes
    /// never wipe valid resident drafter measurements) and `DraftRegimeId(Some(epoch))`
    /// only when the drafter itself is banked/streamed (`LaunchPrices::is_draft_banked`).
    draft_costs: BTreeMap<(DraftRegimeId, usize, usize), BTreeMap<usize, Durations>>,
    /// Measured `TimedLaunch::Entry` replay duration on direct `PLD -> Neural`
    /// exits, keyed and migrated identically to `draft_costs`.
    pld_entry_costs: BTreeMap<(DraftRegimeId, usize, usize), Durations>,
    /// Workload-level empirical probability that a PLD match round exits back
    /// to neural drafting (`E[catchup] = pld_exit_rate.rate() * entry_cost`).
    pld_exit_rate: PldExitRate,
    /// Target verify/switch costs by `(TargetRegimeId, context_class, sequences)`:
    /// keyed to the target bank's physical [`TargetRegimeId`] so prior-regime
    /// measurements are inapplicable by construction.
    target_costs: BTreeMap<(TargetRegimeId, usize, usize), TargetCosts>,
    rounds: u64,
    /// Round of the most recent non-PLD neural target verify completion used
    /// to pace Phase 2 staleness re-probes without PLD verify rounds resetting
    /// the neural re-probe clock.
    last_neural_verify_round: u64,
    depths: Vec<(DepthMeans, Calibration)>,
    /// Online acceptance means by depth for zero-cost prompt-lookup (`PLD`)
    /// suffix proposals, calibrated independently from neural draft depths.
    pld_depths: Vec<DepthMeans>,
    /// The run of accepted rounds that earned its latest request a look.
    look_run: u32,
    look_seconds: f64,
    /// Evidence identity of the single outstanding singleton confirmation probe
    /// currently reserved across this load (`len == 1` pure verify bucket).
    active_singleton_probe: Option<SingletonEvidence>,
    /// The decode time set aside for the next plain look.
    plain_seconds: f64,
    /// The decode time set aside to confirm an unproven `pld_entry_costs`
    /// duration when zero-cost PLD would beat neural drafting (kept separate
    /// from `look_seconds` so generic wider looks on non-match rounds cannot
    /// drain it, and vice versa).
    pld_entry_look_seconds: f64,
    /// Whether `draft_costs` / `target_costs` hold a duration measured beside
    /// the expert bank's cover read ([`Self::settle`]).
    beside_cover: bool,
    /// Latest streamed verify prior from the cost model's regime. Its
    /// `regime_epoch` keys `target_costs` directly.
    verify_prior: Option<StreamedVerifyPrior>,
    /// Analytical launch-price snapshot for unmeasured `D(g)` and `V(v+1)`
    /// launches (replaced on first live observation via `Durations`) and
    /// structural `sigma_prior` for unscored depths (replaced via `DepthMeans`).
    launch_prices: Option<LaunchPrices>,
    /// Whether a banked target (`launch_prices.is_banked()`) is currently
    /// whole-resident (`!is_partial_expert_bank()`, e.g. `128/128` experts in
    /// RAM/VRAM with zero SSD misses), so `LaunchPrices` `.resident` accurately
    /// prices its unique-expert DRAM verify curve.
    whole_bank_resident: bool,
    /// Consecutive drafting rounds on a streamed target (`verify_prior.is_some()`),
    /// driving backed-off live `V(1)` calibration.
    streamed_draft_streak: u64,
    /// Exponential backoff shift (`0..=4`) for streamed `V(1)` calibration probes.
    streamed_plain_backoff: u32,
    /// Set `true` when a streamed `V(1)` probe beats the active drafting rate so
    /// `plain_unsettled` settles the remaining `COST_SAMPLES - 1` samples cleanly.
    streamed_plain_settling: bool,
    /// Consecutive non-measuring plain decode rounds (`fastest == 0`), read by
    /// runtime drafter memory yield (Trigger A).
    plain_streak: u64,
    /// Consecutive neural drafting rounds, read by runtime drafter memory yield
    /// (Trigger B).
    neural_streak: u64,
    /// EMA of committed tokens/sec during active neural drafting rounds.
    last_draft_rate_tps: f64,
    /// Latest live measured plain decode duration (`V(1)`) in seconds.
    last_plain_seconds: Option<f64>,
    /// Set by the executor when runtime adaptive control yielded the drafter's
    /// VRAM/UMA back to the expert bank: suppresses neural drafting and head
    /// priming while keeping zero-cost `PLD` active.
    drafter_yielded: bool,
    /// Whether the executor's expert bank is actively running initial SSD ->
    /// RAM/VRAM cover reads (`ExecutorDomain::expert_cover().reading`).
    /// Tracked independently of `Option<StreamedVerifyPrior>` so a transient
    /// `None` prior (e.g. after a bank resize or cover-completion regime bump)
    /// can never freeze `cover_reading = true`.
    cover_reading: bool,
}

impl Default for DraftLoadState {
    fn default() -> Self {
        Self {
            draft_costs: BTreeMap::new(),
            pld_entry_costs: BTreeMap::new(),
            pld_exit_rate: PldExitRate::default(),
            target_costs: BTreeMap::new(),
            rounds: 0,
            last_neural_verify_round: 0,
            depths: Vec::new(),
            pld_depths: Vec::new(),
            look_run: 1,
            look_seconds: 0.0,
            active_singleton_probe: None,
            plain_seconds: 0.0,
            pld_entry_look_seconds: 0.0,
            beside_cover: false,
            verify_prior: None,
            launch_prices: None,
            whole_bank_resident: false,
            streamed_draft_streak: 0,
            streamed_plain_backoff: 0,
            streamed_plain_settling: false,
            plain_streak: 0,
            neural_streak: 0,
            last_draft_rate_tps: 0.0,
            last_plain_seconds: None,
            drafter_yielded: false,
            cover_reading: false,
        }
    }
}

impl DraftLoadState {
    /// Drop every duration measured beside the bank's cover read, which a
    /// launch measured with none beside it shows ended ([`LaunchCosts::settle`]).
    fn settle(&mut self) {
        if std::mem::take(&mut self.beside_cover) {
            self.draft_costs.retain(|_, drafts| {
                drafts.retain(|_, durations| {
                    durations.settle();
                    durations.measured()
                });
                !drafts.is_empty()
            });
            self.pld_entry_costs.retain(|_, durations| {
                durations.settle();
                durations.measured()
            });
            self.pld_exit_rate.settle();
            self.target_costs.retain(|_, costs| {
                costs.settle();
                !costs.is_empty()
            });
        }
    }

    /// Single migration/invalidation policy for all draft-regime-keyed tables
    /// (`draft_costs` and `pld_entry_costs`).
    fn transition_draft_regime(
        &mut self,
        prev_draft_regime: DraftRegimeId,
        next_draft_regime: DraftRegimeId,
        carry_over: bool,
    ) {
        if prev_draft_regime == next_draft_regime {
            return;
        }
        if carry_over {
            let old_drafts = std::mem::take(&mut self.draft_costs);
            for ((regime, ctx, seq), drafts) in old_drafts {
                if regime == prev_draft_regime {
                    self.draft_costs
                        .insert((next_draft_regime, ctx, seq), drafts);
                }
            }
            let old_pld = std::mem::take(&mut self.pld_entry_costs);
            for ((regime, ctx, seq), entry) in old_pld {
                if regime == prev_draft_regime {
                    self.pld_entry_costs
                        .insert((next_draft_regime, ctx, seq), entry);
                }
            }
        } else {
            self.draft_costs
                .retain(|&(regime, ..), _| regime == next_draft_regime);
            self.pld_entry_costs
                .retain(|&(regime, ..), _| regime == next_draft_regime);
            self.pld_entry_look_seconds = 0.0;
        }
    }

    /// Expected next-action neural catch-up cost per PLD round (`P(exit) * C_entry`)
    /// and whether the underlying `C_entry` duration is proven (`>= COST_SAMPLES`).
    fn pld_catchup_estimate(&self, context_class: usize, sequences: usize) -> (f64, bool) {
        let draft_regime = self.draft_regime_id();
        let entry = self
            .pld_entry_costs
            .get(&(draft_regime, context_class, sequences))
            .filter(|d| d.measured())
            .or_else(|| {
                self.pld_entry_costs
                    .range((draft_regime, 0, 0)..=(draft_regime, context_class, sequences))
                    .rev()
                    .find(|&(&(_, ctx, seq), d)| {
                        ctx <= context_class && seq <= sequences && d.measured()
                    })
                    .map(|(_, d)| d)
            });
        match entry {
            Some(d) => (self.pld_exit_rate.rate() * d.cost(), d.proven()),
            None => (0.0, true),
        }
    }

    fn record_pld_entry(
        &mut self,
        draft_key: (DraftRegimeId, usize, usize),
        round: u64,
        catchup_s: f64,
        covering: bool,
    ) {
        self.pld_entry_costs
            .entry(draft_key)
            .or_default()
            .record(round, catchup_s.max(0.0), covering);
        while self.pld_entry_costs.len() > MAX_COST_BUCKETS {
            let Some(victim) = self
                .pld_entry_costs
                .iter()
                .filter(|&(&k, _)| k != draft_key)
                .min_by_key(|(_, d)| d.latest())
                .map(|(&k, _)| k)
            else {
                break;
            };
            self.pld_entry_costs.remove(&victim);
        }
    }

    fn target_regime_id(&self) -> TargetRegimeId {
        TargetRegimeId(self.verify_prior.as_ref().map(|p| p.regime_epoch))
    }

    fn is_draft_banked(&self) -> bool {
        self.launch_prices
            .as_ref()
            .is_some_and(LaunchPrices::is_draft_banked)
    }

    fn draft_regime_id(&self) -> DraftRegimeId {
        DraftRegimeId(
            self.is_draft_banked()
                .then(|| self.target_regime_id().0)
                .flatten(),
        )
    }
}

/// What a load's requests share: launch costs by context class and sequence
/// count, the acceptance means its latest request reached, and the decode
/// time set aside for the next look. That time carries from request to
/// request, so a load of requests each too short to earn a look by itself
/// still takes them at their share of the decode time, and drafting that
/// stopped paying is tried again.
#[derive(Debug, Default)]
pub struct DraftLoad {
    state: Mutex<DraftLoadState>,
}

impl DraftLoad {
    fn lock(&self) -> std::sync::MutexGuard<'_, DraftLoadState> {
        self.state.lock().expect("draft load state")
    }

    /// Observe the streamed target verify prior for the current round.
    /// Target verify/enter/leave durations are keyed directly by [`TargetRegimeId`].
    ///
    /// - On a **continuous partial-residency transition** (both regimes have
    ///   positive priors and expected miss time moved smoothly — either
    ///   monotonic bank growth `V_new > V_old` or smooth KV-driven bank shrink
    ///   `V_new < V_old`), carry forward widths that remained on the same side
    ///   of `vram_knee_rows` into `next_target_regime`, projecting from their
    ///   last directly measured regime (`next_prior(r) / origin_prior(r)`)
    ///   without mutating raw samples (preserving `enter`/`leave`, sample
    ///   age/count, and `A -> B -> A` zero-drift round-trips, and never wiping
    ///   resident `draft_costs`). Widths that crossed `vram_knee_rows` are
    ///   pruned per width.
    /// - On a **discontinuous regime change** (tier/whole boundary, missing
    ///   prior, or explicit epoch reset with unchanged prior), prune
    ///   prior-regime `target_costs` (and `draft_costs` only when the
    ///   drafter itself is banked/streamed via [`LaunchPrices::is_draft_banked`]).
    pub fn observe_streamed(&self, prior: Option<StreamedVerifyPrior>) {
        let mut state = self.lock();
        let prev_target_regime = state.target_regime_id();
        let prev_draft_regime = state.draft_regime_id();
        let next_target_regime = TargetRegimeId(prior.as_ref().map(|p| p.regime_epoch));
        let next_draft_regime = DraftRegimeId(
            state
                .is_draft_banked()
                .then_some(next_target_regime.0)
                .flatten(),
        );
        let continuous_transition = match (state.verify_prior.as_ref(), prior.as_ref()) {
            (Some(prev), Some(next)) if prev_target_regime != next_target_regime => {
                let prev_plain = prev.verify_seconds.first().copied().unwrap_or(0.0);
                let next_plain = next.verify_seconds.first().copied().unwrap_or(0.0);
                prev.structural_epoch == next.structural_epoch
                    && !state.cover_reading
                    && prev_plain > 0.0
                    && next_plain > 0.0
                    && (next_plain - prev_plain).abs() > 1e-12
            }
            _ => false,
        };
        if prev_target_regime != next_target_regime {
            if continuous_transition {
                let old_entries = std::mem::take(&mut state.target_costs);
                let mut carried = BTreeMap::new();
                let prev_prior = state.verify_prior.as_ref().expect("continuous_transition requires prev prior");
                let next_prior = prior.as_ref().expect("continuous_transition requires next prior");
                for ((regime, ctx, seq), mut costs) in old_entries {
                    if regime != prev_target_regime {
                        continue;
                    }
                    // Check knee side per width: retain & project widths that stayed
                    // on the same side of `vram_knee_rows`, pruning only widths that
                    // crossed a VRAM working-set knee cliff.
                    costs.outcomes.retain(|timing_key, durations| {
                        let rows = timing_key.compulsory_rows.max(1);
                        let prev_above = prev_prior.vram_knee_rows.is_some_and(|k| rows > k);
                        let next_above = next_prior.vram_knee_rows.is_some_and(|k| rows > k);
                        if prev_above != next_above {
                            return false;
                        }
                        if let (Some(p), Some(n)) = (
                            RoundCosts::prior_verify_seconds(prev_prior, seq, rows),
                            RoundCosts::prior_verify_seconds(next_prior, seq, rows),
                        ) {
                            durations.project_to(p, n);
                        }
                        true
                    });
                    if !costs.outcomes.is_empty() {
                        carried.insert((next_target_regime, ctx, seq), costs);
                    }
                }
                state.target_costs = carried;
            } else {
                state
                    .target_costs
                    .retain(|&(regime, ..), _| regime == next_target_regime);
                state.plain_seconds = 0.0;
                state.streamed_draft_streak = 0;
                state.streamed_plain_backoff = 0;
                state.streamed_plain_settling = false;
                state.last_plain_seconds = None;
                state.last_neural_verify_round = 0;
            }
        }
        let carry_over = continuous_transition && !state.target_costs.is_empty();
        state.transition_draft_regime(prev_draft_regime, next_draft_regime, carry_over);
        // `observe_streamed(None)` is only invoked by the scheduler when the load
        // is actually resident (`!is_partial_expert_bank()`), never across a
        // partial-bank cold gap or post-resize miss gap. Record that residency
        // explicitly so whole-bank resident MoE loads (`is_banked() == true`,
        // `verify_prior == None`) use GPU-only `LaunchPrices` `.resident` priors.
        state.whole_bank_resident = prior.is_none();
        state.verify_prior = prior;
    }

    /// Supply the load's analytical [`LaunchPrices`] snapshot so unmeasured
    /// `D(g)` and `V(v+1)` launches and unscored proposal depths start from
    /// the cost model's prior rather than zero-cost `UNSCORED` probing.
    pub fn observe_launch_prices(&self, prices: Option<LaunchPrices>) {
        let mut state = self.lock();
        let prev_draft_regime = state.draft_regime_id();
        state.launch_prices = prices;
        let next_draft_regime = state.draft_regime_id();
        state.transition_draft_regime(prev_draft_regime, next_draft_regime, false);
    }

    /// Notify the adaptive draft load whether the executor has runtime-yielded
    /// the drafter's memory back to the expert bank.
    pub fn set_drafter_yielded(&self, yielded: bool) {
        let mut state = self.lock();
        if state.drafter_yielded != yielded {
            if state.drafter_yielded && !yielded {
                // While yielded, non-fusing drafters (e.g. MTP with
                // `fuses_taps() == false`) skip `generate_with_pld` on
                // unanchored plain rounds, so `state.rounds` does not advance
                // across the 512+ yielded decode steps. Advance `state.rounds`
                // by `MAX_VERIFY_REPROBE_ROUNDS` on restore so the restored
                // request always runs a live re-probe instead of reusing
                // pre-yield timings.
                state.rounds = state.rounds.saturating_add(MAX_VERIFY_REPROBE_ROUNDS);
            }
            state.drafter_yielded = yielded;
            state.plain_streak = 0;
            state.neural_streak = 0;
            state.streamed_draft_streak = 0;
            state.streamed_plain_settling = false;
        }
    }

    /// Whether the drafter is currently runtime-yielded on this load.
    pub fn drafter_yielded(&self) -> bool {
        self.lock().drafter_yielded
    }

    /// Observe whether the expert bank is actively running initial SSD ->
    /// RAM/VRAM cover reads. Always called on every decode step regardless of
    /// whether `streamed_verify_prior()` is `Some` or `None`, so cover-read
    /// deferral can never freeze across a transient `None` prior.
    pub fn observe_cover_reading(&self, cover_reading: bool) {
        let mut state = self.lock();
        if state.cover_reading == cover_reading {
            return;
        }
        state.cover_reading = cover_reading;
        state.target_costs.clear();
        state.plain_seconds = 0.0;
        state.streamed_draft_streak = 0;
        state.streamed_plain_backoff = 0;
        state.streamed_plain_settling = false;
        state.last_plain_seconds = None;
        state.last_neural_verify_round = 0;
    }

    /// Whether the expert bank is currently reported as running cover reads.
    pub fn cover_reading(&self) -> bool {
        self.lock().cover_reading
    }

    /// Snapshot of live adaptive drafting streaks and throughput for runtime
    /// drafter memory yield evaluation.
    pub fn runtime_stats(&self) -> DraftRuntimeStats {
        let state = self.lock();
        DraftRuntimeStats {
            plain_streak: state.plain_streak,
            neural_streak: state.neural_streak,
            draft_tps: (state.last_draft_rate_tps > 0.0).then_some(state.last_draft_rate_tps),
            plain_seconds: state.last_plain_seconds,
        }
    }
}

/// Live adaptive drafting snapshot consumed by runtime drafter memory yield.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftRuntimeStats {
    /// Consecutive non-measuring plain decode rounds (`fastest == 0`).
    pub plain_streak: u64,
    /// Consecutive neural drafting rounds.
    pub neural_streak: u64,
    /// EMA committed tokens/sec during recent neural drafting rounds.
    pub draft_tps: Option<f64>,
    /// Latest live measured plain decode duration (`V(1)`) in seconds.
    pub plain_seconds: Option<f64>,
}

/// Per-request adaptive drafting summary for `tracing::info!` telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftSummary {
    pub plain_rounds: u64,
    pub cover_plain_rounds: u64,
    pub neural_rounds: u64,
    pub pld_rounds: u64,
    pub total_committed: u64,
    pub total_verified: u64,
    pub total_accepted: u64,
    pub plain_seconds: f64,
    pub plain_samples: u64,
    pub draft_seconds: f64,
    pub draft_samples: u64,
    pub verify_seconds: f64,
    pub verify_samples: u64,
}

impl DraftSummary {
    pub fn total_rounds(self) -> u64 {
        self.plain_rounds + self.neural_rounds + self.pld_rounds
    }
}

/// Which proposal source produced a drafted block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ProposalSource {
    #[default]
    Neural,
    Pld,
}

/// Decision returned by [`DraftController::generate_with_pld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftDecision {
    /// Run plain 1-row target decode (no proposals).
    Plain,
    /// Run the neural drafter for this many proposals.
    Neural(usize),
    /// Skip the neural drafter and verify zero-cost suffix-lookup proposals directly.
    Pld { verified: usize, front: usize },
}

/// A drafted block being scored against the tokens committed after it.
#[derive(Clone, Debug, PartialEq)]
struct Block {
    tokens: Vec<TokenId>,
    /// The drafter's confidence in each token, when it gives one.
    confidence: Option<Vec<f32>>,
    matched: usize,
    /// Drafted by a look taken on a run of accepted rounds.
    run_look: bool,
    source: ProposalSource,
    /// Optional zero-cost PLD leaf-graft appended after a `Neural` spine.
    /// Scored into `pld_depths[0..graft.len()]` ONLY once every token of the
    /// neural prefix `tokens` has matched, so a neural rejection never
    /// falsely penalizes PLD acceptance and a graft rejection never pollutes
    /// neural depths or confidence calibration.
    graft: Vec<TokenId>,
}

/// One round's choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundChoice {
    pub generated: usize,
    pub verified: usize,
    /// Whether the round is a look: wider than its kept width, to score the
    /// deeper proposals, or plain while drafting, to measure the plain
    /// decode again.
    pub look: bool,
}

impl RoundChoice {
    /// Whether the round drafts, or prepares to (see [`Switch`]).
    fn drafting(self, preparing: bool) -> bool {
        self.generated > 0 || preparing
    }
}

/// Per-depth acceptance estimate, confidence calibration, and whether a block
/// scored this depth in the current round.
#[derive(Clone, Debug)]
struct DepthSlot {
    means: DepthMeans,
    calibration: Calibration,
    scored: bool,
}

impl DepthSlot {
    const UNSCORED: Self = Self {
        means: DepthMeans::UNSCORED,
        calibration: Calibration::EMPTY,
        scored: false,
    };
}

/// The launch this round is currently expecting a [`TimedLaunch`] duration for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ExpectedLaunch {
    /// No launch is currently awaiting timing.
    #[default]
    None,
    /// Expecting the drafter's proposing launch for this many generated proposals.
    Draft(usize),
    /// Expecting the target's verification or plain-decode launch.
    Target,
}

/// Duration of drafter entry launches accumulated for the upcoming timed launch.
#[derive(Clone, Copy, Debug, PartialEq)]
enum EntryTiming {
    /// All entries so far replayed their graphs, totalling these seconds.
    Replayed(f64),
    /// At least one entry recorded its graph, so the launch it serves has no
    /// replay duration.
    Recorded,
}

impl Default for EntryTiming {
    fn default() -> Self {
        Self::Replayed(0.0)
    }
}

impl EntryTiming {
    fn record(&mut self, seconds: Option<f64>) {
        *self = match (*self, seconds) {
            (Self::Replayed(total), Some(seconds)) => Self::Replayed(total + seconds),
            _ => Self::Recorded,
        };
    }

    fn with(self, seconds: Option<f64>) -> Option<f64> {
        match (self, seconds) {
            (Self::Replayed(entered), Some(seconds)) => Some(entered + seconds),
            _ => None,
        }
    }
}

/// This round's drafter launch outcome, awaited by the target launch that
/// closes the round.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum DrafterTiming {
    /// This round did not run a timed drafter launch.
    #[default]
    None,
    /// The drafter launch (or an entry folded into it) recorded its graph,
    /// so it ran as part of this round but has no replay duration.
    Recorded,
    /// The drafter launch (and any entries folded into it) replayed in these
    /// seconds.
    Replayed(f64),
}

impl DrafterTiming {
    fn ran(self) -> bool {
        !matches!(self, Self::None)
    }

    fn seconds(self) -> Option<f64> {
        match self {
            Self::None => Some(0.0),
            Self::Recorded => None,
            Self::Replayed(seconds) => Some(seconds),
        }
    }
}

/// Timing state for the round currently in flight.
#[derive(Clone, Copy, Debug, Default)]
struct RoundTiming {
    expected: ExpectedLaunch,
    entered: EntryTiming,
    drafter: DrafterTiming,
}

/// Identity of a single (`len == 1`) pure verify observation eligible for one
/// budgeted confirmation probe on resident targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SingletonEvidence {
    target_key: (TargetRegimeId, usize, usize),
    timing_key: TargetTimingKey,
    sample_round: u64,
}

/// Proposal source for a singleton confirmation probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SingletonSource {
    Pld,
    Neural(usize),
}

/// Candidate singleton confirmation probe evaluated by `DraftController`.
#[derive(Clone, Copy, Debug)]
struct SingletonCandidate {
    evidence: SingletonEvidence,
    source: SingletonSource,
    verify: usize,
    expected_tokens: f64,
    incumbent_rate_tps: f64,
    modeled_loss: f64,
    gain: f64,
    worth: f64,
}

/// Centralized settlement outcome for a [`SingletonProbeLease`].
#[derive(Clone, Copy, Debug)]
enum SingletonSettlement {
    /// Aborted/dropped before any `Draft` or `Target` launch ran on device:
    /// refund `reserved_seconds` back to the shared `look_seconds` budget.
    AbortBeforeSubmission,
    /// A launch ran (or was sealed) but did not produce matching pure single-
    /// sequence evidence (e.g. low-confidence decline after draft, merged
    /// `sequences > 1`, covering, truncated, untimed, or regime/context change):
    /// release reservation with zero refund so free retries are impossible.
    SpentMismatch,
    /// Exact matching pure `sequences == 1` non-covering evidence was recorded
    /// (`len >= 2`), retiring the singleton: reconcile `reserved_seconds`
    /// against realized loss (including any actual switch cost in `actual_round_s`).
    MeasuredMatch { actual_round_s: f64 },
}

/// Active singleton confirmation probe owned by one or more cloned views of a
/// request's `DraftController` (e.g. across `prepare_method_transition`).
#[derive(Clone, Copy, Debug)]
struct SingletonProbe {
    evidence: SingletonEvidence,
    is_neural: bool,
    verify: usize,
    incumbent_rate_tps: f64,
    expected_tokens: f64,
    reserved_seconds: f64,
    /// Set once `Draft(G)` actually executes on device so a later low-confidence
    /// decline or abort cannot refund credit and spin free drafts.
    draft_incurred: bool,
    sealed: bool,
}

/// Shared last-owner RAII lease for one active singleton confirmation probe.
/// Cloning (`DraftController::clone` during `prepare_method_transition`) shares
/// the same lease so committing the clone transfers ownership seamlessly; only
/// when the final owner drops (if unconsumed) is the reservation settled.
#[derive(Clone, Debug)]
struct SingletonProbeLease {
    inner: Arc<SingletonProbeLeaseInner>,
}

#[derive(Debug)]
struct SingletonProbeLeaseInner {
    load: Arc<DraftLoad>,
    probe: Mutex<Option<SingletonProbe>>,
}

impl SingletonProbeLease {
    fn new(load: Arc<DraftLoad>, probe: SingletonProbe) -> Self {
        Self {
            inner: Arc::new(SingletonProbeLeaseInner {
                load,
                probe: Mutex::new(Some(probe)),
            }),
        }
    }

    fn get(&self) -> Option<SingletonProbe> {
        *self.inner.probe.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn update(&self, f: impl FnOnce(&mut SingletonProbe)) {
        let mut guard = self.inner.probe.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(probe) = guard.as_mut() {
            f(probe);
        }
    }

    fn take(&self) -> Option<SingletonProbe> {
        self.inner.probe.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Centralized settlement against the single shared `look_seconds` budget.
    fn settle_with(&self, state: &mut DraftLoadState, outcome: SingletonSettlement) {
        let Some(probe) = self.take() else {
            return;
        };
        if state.active_singleton_probe == Some(probe.evidence) {
            state.active_singleton_probe = None;
        }
        match outcome {
            SingletonSettlement::AbortBeforeSubmission => {
                if !probe.draft_incurred && !probe.sealed {
                    state.look_seconds += probe.reserved_seconds;
                }
            }
            SingletonSettlement::SpentMismatch => {}
            SingletonSettlement::MeasuredMatch { actual_round_s } => {
                let realized_loss =
                    (actual_round_s - probe.expected_tokens / probe.incumbent_rate_tps).max(0.0);
                let adjustment = (probe.reserved_seconds - realized_loss).min(probe.reserved_seconds);
                state.look_seconds += adjustment;
            }
        }
    }
}

impl Drop for SingletonProbeLeaseInner {
    fn drop(&mut self) {
        if let Some(probe) = self.probe.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let mut state = self.load.lock();
            if state.active_singleton_probe == Some(probe.evidence) {
                state.active_singleton_probe = None;
            }
            if !probe.draft_incurred && !probe.sealed {
                state.look_seconds += probe.reserved_seconds;
            }
        }
    }
}

/// Shared last-owner RAII lease for an unsettled PLD match outcome (either a
/// taken PLD round or a declined suffix match accumulating committed tokens
/// toward one full PLD round's stride).
///
/// Cloning (`DraftController::clone` during `prepare_method_transition`) shares
/// the same inner slot so dropping a temporary clone never records a spurious
/// terminal `0.0`. Only rounds that actually executed their target step
/// (`executed == true`) and match the active `DraftRegimeId` settle into
/// `pld_exit_rate`; never-executed decisions dropped before issuing a target
/// are discarded without recording.
#[derive(Clone, Debug)]
struct PldPendingOutcome(Arc<PldPendingOutcomeInner>);

#[derive(Clone, Copy, Debug)]
struct PldOutcomeState {
    origin_key: (DraftRegimeId, usize, usize),
    was_taken: bool,
    needed_tokens: usize,
    committed_tokens: usize,
    executed: bool,
}

#[derive(Debug)]
struct PldPendingOutcomeInner {
    load: Arc<DraftLoad>,
    slot: Mutex<Option<PldOutcomeState>>,
}

impl PldPendingOutcome {
    fn new(
        load: &Arc<DraftLoad>,
        origin_key: (DraftRegimeId, usize, usize),
        was_taken: bool,
        needed_tokens: usize,
    ) -> Self {
        Self(Arc::new(PldPendingOutcomeInner {
            load: Arc::clone(load),
            slot: Mutex::new(Some(PldOutcomeState {
                origin_key,
                was_taken,
                needed_tokens,
                committed_tokens: 0,
                executed: false,
            })),
        }))
    }

    fn mark_executed(&self) {
        if let Some(st) = self.0.slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            st.executed = true;
        }
    }

    fn add_committed(&self, tokens: usize) {
        if let Some(st) = self.0.slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            st.committed_tokens = st.committed_tokens.saturating_add(tokens);
        }
    }

    fn take(&self) -> Option<PldOutcomeState> {
        self.0.slot.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Inspect a pending outcome before scoring PLD on the next round:
    /// - Discard any never-executed round (`!executed`) without recording.
    /// - Settle a declined match once at least `needed_tokens` committed,
    ///   treating the round as a continuation only if the next round has a
    ///   zero-cost PLD option that actually beats the neural rate (`next_viable`).
    /// - Leave an executed taken PLD round armed for decision settlement.
    fn settle_declined_or_aborted(
        &self,
        exit_rate: &mut PldExitRate,
        drafter_yielded: bool,
        active_regime: DraftRegimeId,
        beside_cover: bool,
        next_viable: bool,
    ) -> bool {
        let mut guard = self.0.slot.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = *guard else {
            return true;
        };
        if !st.executed {
            *guard = None;
            return true;
        }
        if !st.was_taken {
            if st.committed_tokens >= st.needed_tokens {
                *guard = None;
                if !drafter_yielded && st.origin_key.0 == active_regime {
                    exit_rate.record(!next_viable, beside_cover);
                }
                return true;
            }
            return false;
        }
        false
    }

    fn is_ready_declined_or_aborted(&self) -> bool {
        let guard = self.0.slot.lock().unwrap_or_else(|e| e.into_inner());
        match *guard {
            None => true,
            Some(st) => !st.executed || (!st.was_taken && st.committed_tokens >= st.needed_tokens),
        }
    }

    fn settle_taken_non_neural(&self, state: &mut DraftLoadState) {
        if let Some(st) = self.take() {
            if st.executed
                && (st.was_taken || st.committed_tokens >= st.needed_tokens)
                && !state.drafter_yielded
                && st.origin_key.0 == state.draft_regime_id()
            {
                state.pld_exit_rate.record(false, state.beside_cover);
            }
        }
    }
}

impl Drop for PldPendingOutcomeInner {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if let Some(st) = self.slot.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            if !st.executed {
                return;
            }
            let mut state = self.load.lock();
            if !state.drafter_yielded && st.origin_key.0 == state.draft_regime_id() {
                let covering = state.beside_cover;
                state.pld_exit_rate.record(false, covering);
            }
        }
    }
}

/// State of a deferred switch from plain decoding to drafting (see [`Switch`]).
/// Carries `(choice, probe_verify, staleness_reprobe)` across unanchored rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwitchStage {
    /// No switch is in flight.
    Ready,
    /// Chosen by this round, which drafts nothing and whose queued decode
    /// publishes its feature: the next round prepares, as that decode.
    QueuedBehind(RoundChoice, Option<usize>, bool),
    /// This round is preparing to draft: its target step publishes its feature
    /// for the next round's draft.
    Preparing(RoundChoice, Option<usize>, bool),
    /// The preparing round ended; the next round drafts this choice if anchored
    /// and within its limit.
    Prepared(RoundChoice, Option<usize>, bool),
}

/// One request's draft width controller.
#[derive(Clone, Debug)]
pub struct DraftController {
    /// Candidate widths, increasing, without 0.
    ladder: Vec<usize>,
    /// Extra verification widths for block-causal lookahead tails (e.g.
    /// `5, 6, 7` inside `row_class = 8` for `5 -> 7` DSpark).
    verify_extra: Vec<usize>,
    load: Arc<DraftLoad>,
    depths: Vec<DepthSlot>,
    /// Online acceptance curve for zero-cost prompt-lookup (`PLD`) proposals.
    pld_depths: Vec<DepthSlot>,
    blocks: Vec<Block>,
    /// Rounds in a row whose verified proposals were all accepted, and the
    /// run of them that earns a look. A look that finds its block right
    /// halves that run and one that finds it wrong doubles it, so looks
    /// follow one another while they keep finding more and thin out as
    /// they find nothing.
    accepted_run: u32,
    look_run: u32,
    run_look: bool,
    /// The width last generated by the fastest pair or kept past it, and
    /// the rounds of being kept it has earned.
    kept: Option<(usize, f64)>,
    /// Launch timing state for the round in flight.
    timing: RoundTiming,
    after_drafting: Option<bool>,
    chosen: Option<bool>,
    /// How often this round's drafted block is expected to be right through
    /// each of its depths, until it is verified.
    drafted: Option<Vec<f64>>,
    context_class: usize,
    sequences: usize,
    choice: RoundChoice,
    /// Sealed single-owner [`DecodePassPlan`] from the latest `verify()` call,
    /// carrying real measured/prior costs and calibrated survival (including
    /// any `F > 0` foresight tail) to `Generation::next_round`.
    sealed_plan: Option<DecodePassPlan>,
    /// Explicit verify width selected by `generate()` for an unsettled-wider
    /// probe so `choose` and `seal` (`verify()`) agree by construction.
    probe_verify: Option<usize>,
    /// Shared last-owner RAII lease for an active singleton confirmation probe
    /// (kept separate from `probe_verify` and preserved across controller clones).
    singleton_probe: Option<SingletonProbeLease>,
    switch: SwitchStage,
    /// Per-request drafting counters for `tracing::info!` telemetry.
    summary: DraftSummary,
    /// Timing and mode tracking for the round currently in flight.
    last_round_draft_seconds: f64,
    last_round_target_seconds: f64,
    last_round_was_neural: bool,
    last_round_was_pld: bool,
    /// Shared last-owner RAII lease armed by a non-yielded PLD round to settle
    /// its realized next-action catch-up outcome (`0.0` on `PLD -> PLD`,
    /// `PLD -> Plain`, or terminal `PLD -> Drop`; measured `Entry` replay cost
    /// on `PLD -> Neural`).
    prev_round_pld: Option<PldPendingOutcome>,
    /// Set to `Some((origin_regime, pld_ctx, pld_seq))` when transitioning
    /// directly from an executed non-yielded PLD round back to a neural round
    /// so `timed(TimedLaunch::Draft)` records the realized `Entry` catch-up
    /// launch into the originating draft regime bucket.
    pld_pending_catchup: Option<(DraftRegimeId, usize, usize)>,
    last_round_was_cover_plain: bool,
    last_round_was_plain_probe: bool,
    /// Set `true` ONLY when `wider_unsettled` Phase 2 triggers an explicit
    /// staleness re-probe from `fastest == 0` (carried through `SwitchStage`
    /// when unanchored). Never set on plain looks, `Switch` transitions, PLD
    /// rounds, or active-drafting (`fastest > 0`) `look` rounds.
    last_round_was_staleness_reprobe: bool,
    /// Pass 2 follow-up of a 2-pass plain probe started from drafting
    /// (`Switch::Leave`): Pass 1 absorbs the unpipelined transition (skipped
    /// from `pure_verify(1)`), and Pass 2 pipelines behind Pass 1 to measure
    /// true steady-state `V(1)`.
    plain_probe_followup: bool,
    /// Net realized decode time saved (`tokens * plain_s - round_s`) by a
    /// winning neural look from plain decode (`fastest == 0`, `kept == 0`).
    /// While positive, the look continues drafting without paying a
    /// `Switch::Leave` + `Switch::Enter` round-trip so rising acceptance
    /// (mid-request or on a new prompt) updates `DepthMeans` and hands off to
    /// normal drafting (`fastest > 0`); losing rounds drain it back to zero,
    /// guaranteeing zero net latency loss against plain decode.
    look_surplus_seconds: f64,
}

impl DraftController {
    /// A controller choosing among widths up to `widest`, from the load's
    /// latest acceptance means. A load that has scored nothing takes every
    /// proposal as right.
    pub fn new(widest: usize, load: Arc<DraftLoad>) -> Self {
        let (depths, pld_depths, look_run) = {
            let mut state = load.lock();
            // Runtime yield streaks measure sustained plain/neural runs within
            // a single request: a new request (e.g. structured JSON right after
            // creative prose) must never inherit the prior request's streak and
            // trip Trigger A before its own acceptance rate is observed.
            state.plain_streak = 0;
            state.neural_streak = 0;
            let depths = if state.depths.len() == widest {
                state
                    .depths
                    .iter()
                    .map(|(means, calibration)| DepthSlot {
                        means: means.clone(),
                        calibration: calibration.clone(),
                        scored: false,
                    })
                    .collect()
            } else {
                vec![DepthSlot::UNSCORED; widest]
            };
            let pld_depths = if state.pld_depths.len() == widest {
                state
                    .pld_depths
                    .iter()
                    .map(|means| DepthSlot {
                        means: means.clone(),
                        calibration: Calibration::EMPTY,
                        scored: false,
                    })
                    .collect()
            } else {
                vec![DepthSlot::UNSCORED; widest]
            };
            (depths, pld_depths, state.look_run)
        };
        Self {
            ladder: draft_ladder(widest),
            verify_extra: Vec::new(),
            load,
            depths,
            pld_depths,
            blocks: Vec::new(),
            accepted_run: 0,
            look_run,
            run_look: false,
            kept: None,
            timing: RoundTiming::default(),
            after_drafting: None,
            chosen: None,
            drafted: None,
            context_class: 1,
            sequences: 1,
            choice: RoundChoice::default(),
            sealed_plan: None,
            probe_verify: None,
            singleton_probe: None,
            switch: SwitchStage::Ready,
            summary: DraftSummary::default(),
            last_round_draft_seconds: 0.0,
            last_round_target_seconds: 0.0,
            last_round_was_neural: false,
            last_round_was_pld: false,
            prev_round_pld: None,
            pld_pending_catchup: None,
            last_round_was_cover_plain: false,
            last_round_was_plain_probe: false,
            last_round_was_staleness_reprobe: false,
            plain_probe_followup: false,
            look_surplus_seconds: 0.0,
        }
    }

    /// Whether the executor has runtime-yielded the drafter's memory on this load.
    pub fn drafter_yielded(&self) -> bool {
        self.load.drafter_yielded()
    }

    /// Abort any unexecuted round decision (for example when a pending neural
    /// draft or head entry transaction is dropped after a runtime drafter
    /// yield) without mutating learned acceptance or cost statistics.
    pub fn abort_round(&mut self) {
        self.switch = SwitchStage::Ready;
        self.plain_probe_followup = false;
        self.drafted = None;
        self.sealed_plan = None;
        self.probe_verify = None;
        self.choice = RoundChoice::default();
        self.timing = RoundTiming::default();
        self.last_round_was_neural = false;
        self.last_round_was_pld = false;
        self.last_round_was_cover_plain = false;
        self.last_round_was_plain_probe = false;
        self.last_round_was_staleness_reprobe = false;
        self.pld_pending_catchup = None;
        if let Some(lease) = self.singleton_probe.take() {
            let mut load = self.load.lock();
            lease.settle_with(&mut load, SingletonSettlement::AbortBeforeSubmission);
        }
        if let Some(pending) = self.prev_round_pld.take() {
            let _ = pending.take();
        }
    }

    /// Per-request adaptive drafting summary.
    pub fn summary(&self) -> DraftSummary {
        self.summary
    }

    /// Live adaptive drafting snapshot on the shared load.
    pub fn runtime_stats(&self) -> DraftRuntimeStats {
        self.load.runtime_stats()
    }

    /// A controller for a block drafter whose native proposal count
    /// (`native_proposals`) is extended with a block-causal lookahead tail up
    /// to `widest` (e.g. `5 -> 7` inside `row_class = 8`). Preserves
    /// `draft_ladder(native_proposals)` plus `native_proposals + 1 ..= widest`
    /// in [`Self::verify_widths`] (`[0, 1, 3, 5, 6, 7]` for `5 -> 7`) so
    /// `(K=5, F=1..2)` and `(K=6, F=1)` splits remain selectable.
    pub fn with_lookahead_tail(native_proposals: usize, widest: usize, load: Arc<DraftLoad>) -> Self {
        let mut controller = Self::new(widest, load);
        let native = native_proposals.min(widest);
        let mut extra = draft_ladder(native);
        if native < widest {
            extra.extend((native + 1)..=widest);
        }
        controller.verify_extra = extra;
        controller
    }

    /// Widen the controller's zero-cost PLD acceptance curve (`pld_depths`) up
    /// to `max_verify` proposals (e.g. `VERIFY_ROWS - 1 = 15`) so standalone
    /// PLD and PLD leaf-grafting onto a narrower neural spine can verify past
    /// the neural drafter's native width without widening neural draft passes.
    pub fn with_verify_limit(mut self, max_verify: usize) -> Self {
        let target_len = max_verify.max(self.depths.len());
        if self.pld_depths.len() != target_len {
            let state = self.load.lock();
            self.pld_depths = if state.pld_depths.len() == target_len {
                state
                    .pld_depths
                    .iter()
                    .map(|means| DepthSlot {
                        means: means.clone(),
                        calibration: Calibration::EMPTY,
                        scored: false,
                    })
                    .collect()
            } else {
                vec![DepthSlot::UNSCORED; target_len]
            };
        }
        self
    }

    pub fn choice(&self) -> RoundChoice {
        self.choice
    }

    /// The single-owner [`DecodePassPlan`] sealed for the current verify round,
    /// if any.
    pub fn sealed_plan(&self) -> Option<DecodePassPlan> {
        self.sealed_plan
    }

    /// Whether this round prepares to draft: its target step publishes its
    /// feature for the next round's draft (see [`Switch`]).
    pub fn preparing(&self) -> bool {
        matches!(self.switch, SwitchStage::Preparing(..))
    }

    /// Whether the decode queued behind this round, which drafts nothing,
    /// publishes its feature: the next round prepares (see [`Switch`]).
    pub fn publishes_behind(&self) -> bool {
        matches!(self.switch, SwitchStage::QueuedBehind(..))
    }

    /// How often a block is expected to be right through each depth, from
    /// depth 1 (see [`DepthMeans`]). A block right through a depth is right
    /// through every shallower one, so no depth is rated above a shallower
    /// one. Unscored depths keep optimistic [`UNSCORED`] (`1.0`), carrying
    /// the deepest measured depth's live acceptance forward so high-acceptance
    /// workloads explore deeper widths instead of getting trapped by a
    /// pessimistic offline prior.
    pub fn right(&self) -> Vec<f64> {
        let mut bound = 1.0f64;
        let mut active: Option<(usize, f64, f64, f64)> = None;
        self.depths
            .iter()
            .enumerate()
            .map(|(idx, slot)| {
                let depth = idx + 1;
                let mut est = slot.means.estimate();
                if slot.means.blocks > 0 && slot.means.unscored_rounds == 0 {
                    bound = bound.min(est);
                    active = Some((depth, bound, slot.means.usual, slot.means.text()));
                    return bound;
                }
                if slot.means.blocks > 0
                    && (slot.means.unscored_rounds as usize) > COST_SAMPLES
                {
                    if let Some((active_depth, active_est, active_usual, active_text)) = active {
                        let stale_weight =
                            (1.0 - MEMORY).powi(slot.means.unscored_rounds.min(64) as i32);
                        if est == 0.0 && (slot.means.blocks as usize) < COST_SAMPLES {
                            // Unproven deeper depth frozen at absorbing zero (`est == 0.0`,
                            // `< COST_SAMPLES` early observations, e.g. a single 0/1 miss at
                            // depth 7 during warmup): decay stale zero toward the live
                            // prefix's geometric survival continuation so an unproven early
                            // miss cannot lock out wider drafts once the active prefix proves
                            // high acceptance.
                            let per_token =
                                active_est.clamp(0.0, 1.0).powf(1.0 / active_depth as f64);
                            let gap = depth.saturating_sub(active_depth) as i32;
                            let implied = (active_est * per_token.powi(gap)).min(active_est);
                            est = (1.0 - stale_weight) * implied;
                        } else if active_usual > 0.0 && active_est > active_usual && active_text > 0.5 {
                            // Observed positive tail or proven deeper depth: only lift on
                            // a genuine upward regime shift of the active prefix, preserving
                            // measured conditional failure (never overriding an observed
                            // positive tail or well-observed failing tail with prefix
                            // geometric survival).
                            let shifted = (est * (active_est / active_usual)).min(active_est);
                            let shift_weight = active_text * (1.0 - stale_weight);
                            est = (1.0 - shift_weight) * est + shift_weight * shifted;
                        }
                    }
                }
                bound = bound.min(est);
                bound
            })
            .collect()
    }

    /// The measured launch seconds at this round's context class and current
    /// physical regime.
    pub fn measured(&self) -> LaunchCosts {
        let state = self.load.lock();
        let draft_regime = state.draft_regime_id();
        let target_regime = state.target_regime_id();
        let draft = state
            .draft_costs
            .get(&(draft_regime, self.context_class, self.sequences))
            .cloned()
            .unwrap_or_default();
        let target = state
            .target_costs
            .get(&(target_regime, self.context_class, self.sequences))
            .cloned()
            .unwrap_or_default();
        LaunchCosts {
            draft,
            outcomes: target.outcomes,
            enter: target.enter,
            leave: target.leave,
        }
    }

    /// The costs this round chooses by. A plain decode taken to measure it
    /// changes no choice: a load drafting goes on drafting after it, so the
    /// round coming back from it is priced as one continuing to draft. A
    /// switch is shared by the weight a block has in the first depth's
    /// estimate, which every drafting round depends on.
    fn costs<'a>(&self, state: &'a DraftLoadState) -> RoundCosts<'a> {
        RoundCosts::of(state, self.context_class, self.sequences, self.chosen)
            .sharing_switches(self.depths.first().map_or(MEMORY, |slot| slot.means.weight()))
    }

    /// This round's drafted block, while it awaits verification.
    pub fn outlook(&self) -> Option<DraftOutlook> {
        let right = self.drafted.clone()?;
        let state = self.load.lock();
        let draft_seconds = self.costs(&state).draft(self.choice.generated);
        Some(DraftOutlook {
            load: self.load.clone(),
            context_class: self.context_class,
            right,
            draft_seconds,
        })
    }

    /// The candidate widths of at most `limit`, no drafting first.
    fn widths(&self, limit: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(0).chain(
            self.ladder
                .iter()
                .copied()
                .filter(move |width| *width <= limit),
        )
    }

    /// Candidate verification widths of at most `max_v`, plain decode (`0`)
    /// first: every power-of-two target verify row class (`draft_ladder(max_v)`),
    /// merged with the drafter's own ladder widths `<= max_v`, ascending and
    /// deduplicated. On streamed MoE (`streamed == true`), also includes any
    /// lookahead-tail intermediate widths (`self.verify_extra`, e.g. `5, 6, 7`
    /// inside `row_class = 8`) because each extra row incurs distinct SSD misses
    /// (unlike resident models where all rows in a power-of-two class share the
    /// same GEMM cost).
    fn verify_widths(&self, max_v: usize, streamed: bool) -> Vec<usize> {
        let mut widths = Vec::with_capacity(1 + self.ladder.len() + self.verify_extra.len() + 4);
        widths.push(0);
        widths.extend(draft_ladder(max_v));
        widths.extend(self.ladder.iter().copied().filter(|&w| w <= max_v));
        if streamed {
            widths.extend(self.verify_extra.iter().copied().filter(|&w| w <= max_v));
            let neural_max = self.depths.len();
            if max_v > neural_max {
                widths.extend((neural_max + 1)..=max_v);
            }
        }
        widths.sort_unstable();
        widths.dedup();
        widths
    }

    /// If `chosen_verify` exceeds the per-layer VRAM working-set knee
    /// (`vram_knee_rows`, where the two-step working set `W_2(k) = D(k) + M_base(k)`
    /// overflows `vram_slots`), returns the widest legal non-plain verify width
    /// strictly narrower than `chosen_verify` that has not yet been freshly
    /// proven in the current regime (stepping down one class at a time so e.g.
    /// `v = 3` / `rows = 4` is never skipped when inflated `p_0` pushes
    /// `vram_knee_rows` below `4`). Returns `None` once that narrower width
    /// (and any below-knee fallback) is freshly proven, or when `chosen_verify`
    /// already fits at or below `vram_knee_rows`.
    fn knee_probe_verify(
        &self,
        costs: &RoundCosts,
        max_v: usize,
        chosen_verify: usize,
    ) -> Option<usize> {
        let knee_rows = costs.verify_prior.and_then(|prior| prior.vram_knee_rows)?;
        if 1 + chosen_verify <= knee_rows {
            return None;
        }
        let verify_widths = self.verify_widths(max_v, costs.is_streamed());
        let is_proven = |v: usize| costs.has_proven_live_verify(self.sequences * (1 + v));
        // Step down to the immediate narrower legal verify width first (e.g.
        // `v = 3` / `rows = 4` below `v = 5` / `rows = 6`).
        let narrower = verify_widths
            .iter()
            .copied()
            .filter(|&v| v > 0 && v < chosen_verify)
            .max()?;
        if !is_proven(narrower) {
            return Some(narrower);
        }
        // If the immediate narrower width is already proven yet still above
        // `knee_rows`, probe the widest below-knee width if unproven.
        if 1 + narrower > knee_rows {
            let below = verify_widths
                .iter()
                .copied()
                .filter(|&v| v > 0 && 1 + v <= knee_rows)
                .max()?;
            if !is_proven(below) {
                return Some(below);
            }
        }
        None
    }

    /// Whether a resident target is eligible for budgeted singleton (`len == 1`)
    /// confirmation probing: excludes streamed/partially-banked targets, cover
    /// reads, and batched multi-sequence predictions.
    fn singleton_probe_eligible(&self, state: &DraftLoadState, costs: &RoundCosts) -> bool {
        self.sequences == 1
            && costs.verify_prior.is_none()
            && !state.beside_cover
            && (!costs.is_streamed() || costs.whole_bank_resident)
    }

    /// Fresh proven strictly-narrower pure verify anchor in `own_target()` for
    /// optimistic singleton probe potential (never overrides sealed costs).
    fn singleton_optimistic_anchor(costs: &RoundCosts, rows: usize) -> Option<f64> {
        let own = costs.own_target()?;
        own.pure_verify_iter()
            .filter(|&(ref_rows, ref_dur)| {
                ref_rows < rows && ref_dur.proven() && ref_dur.is_fresh(costs.round)
            })
            .map(|(_, ref_dur)| ref_dur.cost())
            .reduce(f64::max)
    }

    /// Check whether `evidence` still identifies an exact pure `len == 1`
    /// singleton bucket in `own_target()` above its fresh proven narrower anchor.
    fn singleton_evidence_live(
        costs: &RoundCosts,
        rows: usize,
        expected_round: Option<u64>,
    ) -> Option<(SingletonEvidence, f64)> {
        let own = costs.own_target()?;
        let timing_key = TargetTimingKey::pure(rows);
        let dur = own.outcomes.get(&timing_key)?;
        if usize::from(dur.len) != 1 || !dur.is_fresh(costs.round) {
            return None;
        }
        let sample_round = dur.latest();
        if expected_round.is_some_and(|expected| expected != sample_round) {
            return None;
        }
        let anchor_v = Self::singleton_optimistic_anchor(costs, rows)?;
        if !(dur.cost() > anchor_v) {
            return None;
        }
        let evidence = SingletonEvidence {
            target_key: (costs.target_regime_id, costs.context_class, costs.sequences),
            timing_key,
            sample_round,
        };
        Some((evidence, anchor_v))
    }

    /// Reprice the effective verify component (`pass_costs.compute.by_rows[v]`)
    /// to `optimistic_v` through the single-owner [`DecodePassScorer`], avoiding
    /// raw-vs-capped subtraction bugs when shorter-context caps apply.
    fn score_singleton_probe(
        draft_seconds: f64,
        v: usize,
        right: &[f64],
        pass_costs: &PassCostModel,
        optimistic_v: f64,
    ) -> Option<(PassPricing, PassPricing)> {
        let effective_v = pass_costs.compute.by_rows.get(v).copied()?;
        if !(effective_v > optimistic_v) {
            return None;
        }
        let live = DecodePassScorer::score_candidate(
            draft_seconds,
            v,
            0,
            &right[..v],
            HorizonLimits::UNBOUNDED,
            pass_costs,
        );
        let mut optimistic_costs = pass_costs.clone();
        optimistic_costs.compute.by_rows[v] = optimistic_v;
        let optimistic = DecodePassScorer::score_candidate(
            draft_seconds,
            v,
            0,
            &right[..v],
            HorizonLimits::UNBOUNDED,
            &optimistic_costs,
        );
        Some((live, optimistic))
    }

    /// Release any sealed active singleton probe as a spent mismatch (zero refund).
    fn settle_sealed_mismatch(
        slot: &mut Option<SingletonProbeLease>,
        state: &mut DraftLoadState,
    ) {
        if slot
            .as_ref()
            .and_then(SingletonProbeLease::get)
            .is_some_and(|p| p.sealed)
        {
            if let Some(lease) = slot.take() {
                lease.settle_with(state, SingletonSettlement::SpentMismatch);
            }
        }
    }

    /// Evaluate all feasible singleton (`len == 1`) confirmation opportunities
    /// across both neural and PLD sources against ONE live incumbent.
    /// Pre-filters exact live singleton buckets before building any pass models.
    #[allow(clippy::too_many_arguments)]
    fn select_singleton_candidate(
        &self,
        state: &DraftLoadState,
        costs: &RoundCosts,
        allow_neural: bool,
        neural_right: &[f64],
        pld_right: Option<&[f64]>,
        pld_entry_cost: f64,
        limit: usize,
        incumbent_rows: usize,
        incumbent_rate: f64,
        incumbent_v_cost: f64,
    ) -> Option<SingletonCandidate> {
        if !self.singleton_probe_eligible(state, costs)
            || state.active_singleton_probe.is_some()
            || !(incumbent_rate.is_finite() && incumbent_rate > 0.0)
        {
            return None;
        }
        // Fast zero-allocation pre-filter under the load lock: 99.9%+ of
        // steady rounds have no fresh pure `len == 1` singleton bucket.
        let has_live_singleton = costs.own_target().is_some_and(|own| {
            own.pure_verify_iter()
                .any(|(r, d)| r > 1 && usize::from(d.len) == 1 && d.is_fresh(costs.round))
        });
        if !has_live_singleton {
            return None;
        }

        let mut best: Option<SingletonCandidate> = None;
        let mut consider = |source: SingletonSource,
                            draft_seconds: f64,
                            excursion: f64,
                            right: &[f64],
                            max_v: usize,
                            candidate_vs: &[usize]| {
            // Check whether any candidate width actually holds a live singleton
            // before allocating a `PassCostModel`.
            let any_live = candidate_vs.iter().any(|&v| {
                v > 0
                    && v <= max_v
                    && Self::singleton_evidence_live(costs, self.sequences * (1 + v), None)
                        .is_some()
            });
            if !any_live {
                return;
            }
            let pass_costs = match source {
                SingletonSource::Pld => costs.pass_cost_model(max_v, max_v),
                SingletonSource::Neural(g) => costs.pass_cost_model(g, max_v),
            };
            for &v in candidate_vs {
                if v == 0 || v > max_v {
                    continue;
                }
                let rows = self.sequences * (1 + v);
                // If the incumbent already verifies `rows` on this round, the
                // bucket is already being measured directly — never probe it.
                if rows == incumbent_rows {
                    continue;
                }
                let Some((evidence, anchor_v)) = Self::singleton_evidence_live(costs, rows, None)
                else {
                    continue;
                };
                let optimistic_v = if incumbent_rows < rows {
                    anchor_v.max(incumbent_v_cost)
                } else {
                    anchor_v
                };
                let Some((live, optimistic)) =
                    Self::score_singleton_probe(draft_seconds, v, right, &pass_costs, optimistic_v)
                else {
                    continue;
                };
                if !(optimistic.rate_tps > incumbent_rate) {
                    continue;
                }
                let modeled_loss = (live.total_round_seconds + excursion
                    - live.expected_tokens / incumbent_rate)
                    .max(0.0);
                let gain = (optimistic.rate_tps / incumbent_rate - 1.0).max(0.0);
                let worth = gain / modeled_loss.max(1e-12);
                let candidate = SingletonCandidate {
                    evidence,
                    source,
                    verify: v,
                    expected_tokens: live.expected_tokens,
                    incumbent_rate_tps: incumbent_rate,
                    modeled_loss,
                    gain,
                    worth,
                };
                let replace = best.is_none_or(|cur| {
                    candidate.worth > cur.worth
                        || (candidate.worth == cur.worth && candidate.verify < cur.verify)
                });
                if replace {
                    best = Some(candidate);
                }
            }
        };

        let streamed_widths = costs.is_streamed();
        if allow_neural {
            let legal_vs = self.verify_widths(limit.min(neural_right.len()), streamed_widths);
            for generated in self.widths(limit).filter(|&g| g > 0) {
                let max_v = limit.min(generated).min(neural_right.len());
                if max_v == 0 {
                    continue;
                }
                let draft_seconds = costs.draft(generated);
                let excursion = costs.excursion(generated);
                let slice_end = legal_vs.partition_point(|&v| v <= max_v);
                consider(
                    SingletonSource::Neural(generated),
                    draft_seconds,
                    excursion,
                    neural_right,
                    max_v,
                    &legal_vs[..slice_end],
                );
            }
        }
        if let Some(pld_r) = pld_right {
            let max_pld = limit.min(pld_r.len());
            if max_pld > 0 {
                let legal_vs = self.verify_widths(max_pld, streamed_widths);
                consider(
                    SingletonSource::Pld,
                    pld_entry_cost,
                    0.0,
                    pld_r,
                    max_pld,
                    &legal_vs,
                );
            }
        }
        best
    }

    /// Unified reservation path for both PLD and neural singleton confirmation probes
    /// against the single shared `look_seconds` budget.
    fn reserve_singleton_probe(
        load: &Arc<DraftLoad>,
        look_seconds: &mut f64,
        active_probe: &mut Option<SingletonEvidence>,
        cand: SingletonCandidate,
        expected_tokens: f64,
        draft_incurred: bool,
        sealed: bool,
    ) -> SingletonProbeLease {
        *look_seconds -= cand.modeled_loss;
        *active_probe = Some(cand.evidence);
        SingletonProbeLease::new(
            Arc::clone(load),
            SingletonProbe {
                evidence: cand.evidence,
                is_neural: matches!(cand.source, SingletonSource::Neural(_)),
                verify: cand.verify,
                incumbent_rate_tps: cand.incumbent_rate_tps,
                expected_tokens,
                reserved_seconds: cand.modeled_loss,
                draft_incurred,
                sealed,
            },
        )
    }

    /// Finish a PLD round decision (normal or singleton confirmation probe).
    fn finish_pld_decision(
        &mut self,
        max_pld: usize,
        plan: DecodePassPlan,
        look: bool,
        arm_origin_key: Option<(DraftRegimeId, usize, usize)>,
    ) -> DraftDecision {
        self.chosen = Some(true);
        self.sealed_plan = Some(plan.clone());
        self.choice = RoundChoice {
            generated: max_pld,
            verified: plan.verify,
            look,
        };
        self.timing.drafter = DrafterTiming::None;
        self.timing.expected = ExpectedLaunch::Target;
        self.last_round_was_pld = true;
        self.prev_round_pld = arm_origin_key
            .map(|origin_key| PldPendingOutcome::new(&self.load, origin_key, true, 0));
        self.pld_pending_catchup = None;
        DraftDecision::Pld {
            verified: plan.verify,
            front: plan.front,
        }
    }

    /// The width a round generating `generated` verifies for the most
    /// tokens per second, of at most `limit`, with that rate — scored through
    /// the single-owner [`DecodePassScorer`]. Of equal rates the narrowest.
    fn verified(
        &self,
        right: &[f64],
        costs: &RoundCosts,
        generated: usize,
        limit: usize,
    ) -> (usize, f64) {
        let max_v = limit.min(generated).min(right.len());
        let horizon_len = limit.min(right.len());
        let pass_costs = costs.pass_cost_model(generated, max_v);
        // Use the full population survival horizon `right[..horizon_len]` across
        // all candidate `generated` widths so `FrontCreditModel::total_exposed_wait`
        // is evaluated on a consistent time horizon when comparing `G = 0`, narrow
        // `G`, and wider `G` with `F > 0`.
        let acceptance = AcceptanceProfile::Cumulative(right[..horizon_len].to_vec());
        // Pass `horizon_len` (not `max_v`) as `max_front` so `G = 0` does not
        // trip the `max_front == 0` verify-only suppression of `front_credit`:
        // `seal_unchained_plan_on_widths` already enforces `F == 0` for `K == 0`
        // while keeping `total_exposed_wait` consistent across `G = 0` and `G > 0`.
        let max_front = if costs.verify_prior.is_some() { horizon_len } else { 0 };
        let plan = DecodePassScorer::seal_unchained_plan_on_widths(
            PassId {
                request: RequestId(0),
                generation: 0,
                pass: 0,
            },
            max_v,
            costs.draft(generated),
            1 + max_v,
            self.verify_widths(max_v, costs.is_streamed()),
            max_front,
            &acceptance,
            HorizonLimits::UNBOUNDED,
            &pass_costs,
        )
        .expect("1 + max_v >= 1");
        (plan.verify, plan.pricing.rate_tps)
    }

    /// Monotone cumulative survival curve for zero-cost prompt-lookup (`PLD`)
    /// suffix proposals up to `len` tokens.
    pub fn pld_right(&self, len: usize) -> Vec<f64> {
        let mut bound = 1.0f64;
        self.pld_depths
            .iter()
            .take(len)
            .map(|slot| {
                bound = bound.min(slot.means.estimate());
                bound
            })
            .collect()
    }

    /// The proposals this round generates, of at most `limit`, for a round
    /// anchored at target position `position`. A drafter without its
    /// anchor's feature (`anchored` false: the round before published none)
    /// cannot draft: a round choosing to drafts nothing, the decode queued
    /// behind it publishes its feature as the next round, which prepares,
    /// and the round after drafts the choice (see [`Switch`]).
    pub fn generate(&mut self, limit: usize, position: usize, anchored: bool) -> usize {
        match self.generate_with_pld(limit, position, anchored, 0) {
            DraftDecision::Plain => 0,
            DraftDecision::Neural(generated) => generated,
            DraftDecision::Pld { .. } => unreachable!("zero PLD match cannot select PLD"),
        }
    }

    /// Choose between plain decode, neural drafting, and zero-cost prompt-lookup
    /// (`PLD`, when `pld_match_len > 0`) under the exact same `E[tokens] / step_ms`
    /// objective via [`DecodePassScorer`].
    pub fn generate_with_pld(
        &mut self,
        limit: usize,
        position: usize,
        anchored: bool,
        pld_match_len: usize,
    ) -> DraftDecision {
        self.context_class = position.max(1).next_power_of_two();
        // Entries before a round chooses are no round's: the prompt's, or
        // pairs held past their bound by rounds that drafted nothing.
        self.timing.entered = EntryTiming::default();
        self.probe_verify = None;
        self.last_round_draft_seconds = 0.0;
        self.last_round_target_seconds = 0.0;
        self.last_round_was_neural = false;
        self.last_round_was_pld = false;
        self.last_round_was_cover_plain = false;
        self.last_round_was_plain_probe = false;
        self.last_round_was_staleness_reprobe = false;
        if self.load.lock().cover_reading {
            let mut load = self.load.lock();
            if let Some(lease) = self.singleton_probe.take() {
                lease.settle_with(&mut load, SingletonSettlement::AbortBeforeSubmission);
            }
            if let Some(pending) = self.prev_round_pld.take() {
                pending.settle_taken_non_neural(&mut load);
            }
            drop(load);
            // While initial SSD -> RAM/VRAM cover reads are actively warming
            // the expert bank, run single-row plain decode so multi-row
            // verification never multiplies cold SSD misses by 4-8x while the
            // drafter's cross-attention KV cache stays warm via `taps() == true`.
            self.switch = SwitchStage::Ready;
            self.plain_probe_followup = false;
            self.pld_pending_catchup = None;
            self.chosen = Some(false);
            self.choice = RoundChoice {
                generated: 0,
                verified: 0,
                look: false,
            };
            self.timing.expected = ExpectedLaunch::Target;
            self.last_round_was_cover_plain = true;
            return DraftDecision::Plain;
        }
        if self.load.drafter_yielded() {
            self.switch = SwitchStage::Ready;
            self.plain_probe_followup = false;
            let mut load = self.load.lock();
            if let Some(lease) = self.singleton_probe.take() {
                lease.settle_with(&mut load, SingletonSettlement::AbortBeforeSubmission);
            }
            if let Some(pending) = self.prev_round_pld.take() {
                let _ = pending.take();
            }
            let state = &mut *load;
            let costs = RoundCosts::from_parts(
                &state.draft_costs,
                &state.target_costs,
                state.verify_prior.as_ref(),
                state.launch_prices.as_ref(),
                state.whole_bank_resident,
                state.rounds,
                self.context_class,
                self.sequences,
                self.chosen,
            )
            .sharing_switches(self.depths.first().map_or(MEMORY, |slot| slot.means.weight()));
            let plain_rate = 1.0 / costs.round(0, 0);
            let max_pld = if self.plain_probe_followup {
            0
        } else {
            pld_match_len.min(limit).min(self.pld_depths.len())
        };
            if max_pld > 0 {
                let pld_right = self.pld_right(max_pld);
                let pass_costs = costs.pass_cost_model(max_pld, max_pld);
                let acceptance = AcceptanceProfile::Cumulative(pld_right);
                let pass_id = PassId {
                    request: RequestId(0),
                    generation: 0,
                    pass: state.rounds,
                };
                let max_front = if costs.verify_prior.is_some() { max_pld } else { 0 };
                let pld_widths = self
                    .verify_widths(max_pld, costs.is_streamed())
                    .into_iter()
                    .filter(|&v| v > 0);
                let pld_plan = DecodePassScorer::seal_unchained_plan_on_widths(
                    pass_id,
                    max_pld,
                    0.0,
                    1 + max_pld,
                    pld_widths,
                    max_front,
                    &acceptance,
                    HorizonLimits::UNBOUNDED,
                    &pass_costs,
                )
                .expect("1 + max_pld >= 1");
                let plain_round_s = costs.round(0, 0);
                let pld_wins = pld_plan.verify > 0 && pld_plan.pricing.rate_tps > plain_rate;
                let (incumbent_rows, incumbent_rate, incumbent_round_s) = if pld_wins {
                    (
                        self.sequences * (1 + pld_plan.verify),
                        pld_plan.pricing.rate_tps,
                        pld_plan.pricing.total_round_seconds,
                    )
                } else {
                    (self.sequences, plain_rate, plain_round_s)
                };
                let incumbent_v_cost = costs.verify(incumbent_rows);
                let AcceptanceProfile::Cumulative(ref pld_slice) = acceptance else {
                    unreachable!("PLD acceptance profile is always Cumulative")
                };
                if let Some(cand) = self.select_singleton_candidate(
                    state,
                    &costs,
                    false,
                    &[],
                    Some(pld_slice),
                    0.0,
                    limit,
                    incumbent_rows,
                    incumbent_rate,
                    incumbent_v_cost,
                ) {
                    state.look_seconds += LOOK_SHARE * cand.gain.min(1.0) * incumbent_round_s;
                    if state.look_seconds >= cand.modeled_loss {
                        let probe_plan = DecodePassScorer::seal_unchained_plan_on_widths(
                            pass_id,
                            max_pld,
                            0.0,
                            1 + max_pld,
                            std::iter::once(cand.verify),
                            0,
                            &acceptance,
                            HorizonLimits::UNBOUNDED,
                            &pass_costs,
                        )
                        .expect("1 + max_pld >= 1");
                        let lease = Self::reserve_singleton_probe(
                            &self.load,
                            &mut state.look_seconds,
                            &mut state.active_singleton_probe,
                            cand,
                            probe_plan.pricing.expected_tokens,
                            false,
                            true,
                        );
                        drop(load);
                        self.singleton_probe = Some(lease);
                        return self.finish_pld_decision(max_pld, probe_plan, true, None);
                    }
                }
                if pld_wins {
                    drop(load);
                    return self.finish_pld_decision(max_pld, pld_plan, false, None);
                }
            }
            drop(load);
            self.chosen = Some(false);
            self.pld_pending_catchup = None;
            self.choice = RoundChoice {
                generated: 0,
                verified: 0,
                look: false,
            };
            self.timing.expected = ExpectedLaunch::Target;
            return DraftDecision::Plain;
        }
        match std::mem::replace(&mut self.switch, SwitchStage::Ready) {
            // The round after the choice prepares: it is the decode queued
            // publishing its feature, and drafts nothing.
            SwitchStage::QueuedBehind(choice, probe_verify, staleness_reprobe) if !anchored => {
                self.switch = SwitchStage::Preparing(choice, probe_verify, staleness_reprobe);
                self.choice = RoundChoice { generated: 0, verified: 0, look: choice.look };
                self.timing.expected = ExpectedLaunch::Target;
                return DraftDecision::Plain;
            }
            // The round after the one that prepared drafts the choice, where
            // the request still has room for it.
            SwitchStage::Preparing(choice, probe_verify, staleness_reprobe)
            | SwitchStage::Prepared(choice, probe_verify, staleness_reprobe)
                if anchored && choice.generated <= limit =>
            {
                if let Some(lease) = &self.singleton_probe {
                    lease.update(|p| p.draft_incurred = true);
                }
                self.chosen = Some(true);
                self.choice = choice;
                self.probe_verify = probe_verify;
                self.last_round_was_staleness_reprobe = staleness_reprobe;
                self.timing.expected = ExpectedLaunch::Draft(choice.generated);
                self.last_round_was_neural = true;
                return DraftDecision::Neural(choice.generated);
            }
            _ => {
                if let Some(lease) = self.singleton_probe.take() {
                    let mut load = self.load.lock();
                    lease.settle_with(&mut load, SingletonSettlement::AbortBeforeSubmission);
                }
            }
        }
        let mut load = self.load.lock();
        let state = &mut *load;
        let max_pld = if self.plain_probe_followup {
            0
        } else {
            pld_match_len.min(limit).min(self.pld_depths.len())
        };
        let active_draft_regime = state.draft_regime_id();
        let costs = RoundCosts::from_parts(
            &state.draft_costs,
            &state.target_costs,
            state.verify_prior.as_ref(),
            state.launch_prices.as_ref(),
            state.whole_bank_resident,
            state.rounds,
            self.context_class,
            self.sequences,
            self.chosen,
        )
        .sharing_switches(self.depths.first().map_or(MEMORY, |slot| slot.means.weight()));
        let right = self.right();
        // Decision Time 1 (Pre-Draft): choose the fastest legal generation
        // budget `G` on the drafter's discrete ladder using the full
        // `(K, F)`-aware rate from `DecodePassScorer`. Of equal rates the narrowest.
        let mut fastest = (0, 0, f64::NEG_INFINITY);
        for generated in self.widths(limit) {
            let (verified, rate) = self.verified(&right, &costs, generated, limit);
            if rate > fastest.2 {
                fastest = (generated, verified, rate);
            }
        }
        let (fastest, verified, rate) = fastest;
        // Build shared PLD scoring inputs once when a suffix match exists,
        // reused across declined-match viability, priced PLD competition, and
        // unproven `C_entry` confirmation.
        let pld_inputs = (max_pld > 0).then(|| {
            let pld_right = self.pld_right(max_pld);
            // PLD verifies `v >= 1` suffix proposals in a drafting round (so
            // `pass_cost_model` uses `generated = max_pld > 0` — never a
            // `Switch::Leave` — and excludes `v = 0`, which is plain decode
            // already scored as `generated = 0` above).
            let pass_costs = costs.pass_cost_model(max_pld, max_pld);
            let acceptance = AcceptanceProfile::Cumulative(pld_right);
            let pass_id = PassId {
                request: RequestId(0),
                generation: 0,
                pass: state.rounds,
            };
            let max_front = if costs.verify_prior.is_some() { max_pld } else { 0 };
            let pld_widths: Vec<usize> = self
                .verify_widths(max_pld, costs.is_streamed())
                .into_iter()
                .filter(|&v| v > 0)
                .collect();
            (pass_costs, acceptance, pass_id, max_front, pld_widths)
        });
        let pld_can_incur_catchup =
            max_pld > 0 && anchored && fastest > 0 && self.chosen != Some(false);
        let need_declined_settle = self
            .prev_round_pld
            .as_ref()
            .is_some_and(PldPendingOutcome::is_ready_declined_or_aborted);
        // Compute zero-cost optimistic PLD plan at most once when needed for
        // declined-match viability or unproven `C_entry` confirmation.
        let mut pld_opt_plan = if need_declined_settle
            || (pld_can_incur_catchup
                && !state.pld_catchup_estimate(self.context_class, self.sequences).1)
        {
            pld_inputs
                .as_ref()
                .and_then(|(pass_costs, acceptance, pass_id, max_front, pld_widths)| {
                    DecodePassScorer::seal_unchained_plan_on_widths(
                        *pass_id,
                        max_pld,
                        0.0,
                        1 + max_pld,
                        pld_widths.iter().copied(),
                        *max_front,
                        acceptance,
                        HorizonLimits::UNBOUNDED,
                        pass_costs,
                    )
                    .ok()
                })
        } else {
            None
        };
        // Settle any aborted or stride-complete declined PLD outcome before
        // pricing this round's PLD catch-up cost, checking whether a zero-cost
        // PLD option on this round is actually viable against `rate` (so a
        // non-viable 1-token suffix never counts as a continuation).
        if need_declined_settle {
            let next_viable = pld_opt_plan
                .as_ref()
                .is_some_and(|plan| plan.verify > 0 && plan.pricing.rate_tps > rate);
            if let Some(pending) = &self.prev_round_pld {
                if pending.settle_declined_or_aborted(
                    &mut state.pld_exit_rate,
                    state.drafter_yielded,
                    active_draft_regime,
                    state.beside_cover,
                    next_viable,
                ) {
                    self.prev_round_pld = None;
                }
            }
        }
        // Compete suffix-lookup (`PLD`) directly against the fastest neural
        // option under the exact same `DecodePassScorer` objective whenever a
        // suffix match is available.
        // Price and measure empirical expected next-action neural catch-up cost
        // (`P(exit) * C_entry`) under one active-neural predicate
        // (`max_pld > 0 && anchored && fastest > 0 && chosen != Some(false)`):
        // zero lock lookup on no-match rounds, zero cost and no sample dilution
        // on unanchored, after-plain, plain-winning, or yielded rounds, and
        // direct scoring through `DecodePassScorer` preserving exact `(k+f, f, k)`
        // splits.
        let pld_origin_key = (active_draft_regime, self.context_class, self.sequences);
        let pld_arm_key = pld_can_incur_catchup.then_some(pld_origin_key);
        let (pld_entry_cost, pld_entry_proven) = if pld_can_incur_catchup {
            state.pld_catchup_estimate(self.context_class, self.sequences)
        } else {
            (0.0, true)
        };
        let pld_eval = pld_inputs.map(|(pass_costs, acceptance, pass_id, max_front, pld_widths)| {
            let pld_plan = if pld_entry_cost == 0.0 {
                pld_opt_plan.take().unwrap_or_else(|| {
                    DecodePassScorer::seal_unchained_plan_on_widths(
                        pass_id,
                        max_pld,
                        0.0,
                        1 + max_pld,
                        pld_widths.iter().copied(),
                        max_front,
                        &acceptance,
                        HorizonLimits::UNBOUNDED,
                        &pass_costs,
                    )
                    .expect("1 + max_pld >= 1")
                })
            } else {
                DecodePassScorer::seal_unchained_plan_on_widths(
                    pass_id,
                    max_pld,
                    pld_entry_cost,
                    1 + max_pld,
                    pld_widths.iter().copied(),
                    max_front,
                    &acceptance,
                    HorizonLimits::UNBOUNDED,
                    &pass_costs,
                )
                .expect("1 + max_pld >= 1")
            };
            (pass_costs, acceptance, pass_id, pld_plan)
        });
        let pld_wins = pld_eval
            .as_ref()
            .is_some_and(|(_, _, _, plan)| plan.verify > 0 && plan.pricing.rate_tps > rate);
        if pld_wins {
            let (pass_costs, acceptance, pass_id, pld_plan) =
                pld_eval.expect("pld_wins implies pld_eval");
            let AcceptanceProfile::Cumulative(ref pld_slice) = acceptance else {
                unreachable!("PLD acceptance profile is always Cumulative")
            };
            let incumbent_rows = self.sequences * (1 + pld_plan.verify);
            let incumbent_v_cost = costs.verify(incumbent_rows);
            let cand = self.select_singleton_candidate(
                state,
                &costs,
                true,
                &right,
                Some(pld_slice),
                pld_entry_cost,
                limit,
                incumbent_rows,
                pld_plan.pricing.rate_tps,
                incumbent_v_cost,
            );
            if let Some(cand) = cand {
                state.look_seconds +=
                    LOOK_SHARE * cand.gain.min(1.0) * pld_plan.pricing.total_round_seconds;
                if state.look_seconds >= cand.modeled_loss {
                    match cand.source {
                        SingletonSource::Pld => {
                            let probe_plan = DecodePassScorer::seal_unchained_plan_on_widths(
                                pass_id,
                                max_pld,
                                pld_entry_cost,
                                1 + max_pld,
                                std::iter::once(cand.verify),
                                0,
                                &acceptance,
                                HorizonLimits::UNBOUNDED,
                                &pass_costs,
                            )
                            .expect("1 + max_pld >= 1");
                            let lease = Self::reserve_singleton_probe(
                                &self.load,
                                &mut state.look_seconds,
                                &mut state.active_singleton_probe,
                                cand,
                                probe_plan.pricing.expected_tokens,
                                false,
                                true,
                            );
                            state.plain_streak = 0;
                            if let Some(pending) = self.prev_round_pld.take() {
                                pending.settle_taken_non_neural(state);
                            }
                            drop(load);
                            self.singleton_probe = Some(lease);
                            return self.finish_pld_decision(
                                max_pld,
                                probe_plan,
                                true,
                                pld_arm_key,
                            );
                        }
                        SingletonSource::Neural(probe_g) => {
                            let exiting_pld = self
                                .prev_round_pld
                                .take()
                                .and_then(|pending| pending.take())
                                .filter(|st| {
                                    st.executed
                                        && st.was_taken
                                        && !state.drafter_yielded
                                        && st.origin_key.0 == state.draft_regime_id()
                                });
                            let lease = Self::reserve_singleton_probe(
                                &self.load,
                                &mut state.look_seconds,
                                &mut state.active_singleton_probe,
                                cand,
                                cand.expected_tokens,
                                anchored,
                                false,
                            );
                            state.plain_streak = 0;
                            state.neural_streak = state.neural_streak.saturating_add(1);
                            let generated = if anchored { probe_g } else { 0 };
                            if exiting_pld.is_some() {
                                state
                                    .pld_exit_rate
                                    .record(generated > 0, state.beside_cover);
                            }
                            drop(load);
                            self.singleton_probe = Some(lease);
                            self.chosen = Some(true);
                            let choice = RoundChoice {
                                generated: probe_g,
                                verified: 0,
                                look: true,
                            };
                            if choice.generated > generated {
                                self.switch = SwitchStage::QueuedBehind(choice, None, false);
                            }
                            self.choice = RoundChoice { generated, ..choice };
                            self.timing.expected = if generated > 0 {
                                ExpectedLaunch::Draft(generated)
                            } else {
                                ExpectedLaunch::Target
                            };
                            if generated > 0 {
                                self.last_round_was_neural = true;
                                self.pld_pending_catchup = exiting_pld.map(|st| st.origin_key);
                                return DraftDecision::Neural(generated);
                            }
                            self.pld_pending_catchup = None;
                            return DraftDecision::Plain;
                        }
                    }
                }
            }
            state.plain_streak = 0;
            if let Some(pending) = self.prev_round_pld.take() {
                pending.settle_taken_non_neural(state);
            }
            drop(load);
            return self.finish_pld_decision(max_pld, pld_plan, false, pld_arm_key);
        }
        // The plain decode is the one launch no wider look takes, so while
        // it is measured here but its cost is unproven or stale it is taken
        // again in place of drafting: a duration another process held up,
        // or a machine since freed, would otherwise price it for good.
        let round = state.rounds;
        let plain = costs.own_target().and_then(|own| own.pure_verify(costs.sequences));
        // On streamed MoE (`verify_prior.is_some()`), `derived_plain_prior()`
        // already prices `V(1)` in the current regime: do not hijack active
        // drafting rounds into back-to-back M = 1 plain decode bursts. Whole-bank
        // resident MoE loads (`launch_prices.is_banked() && verify_prior.is_none()`,
        // where `serving_heap::streamed_verify_prior` returns `None` because all
        // routed experts fit in memory) have no streamed regime prior, so they
        // must still settle unproven `V(1)` samples (`plain_unsettled`) and run
        // periodic `plain_look` probes to adapt to live disk-backed table latency.
        let streamed_target = costs.verify_prior.is_some();
        let plain_unsettled = fastest > 0
            && (!streamed_target || state.streamed_plain_settling)
            && plain.is_some_and(|plain| !plain.proven());
        // How much faster than the fastest pair a width could be at best:
        // its rate if every proposal it drafts were right, over the fastest
        // pair's, less one.
        // And what a round generating it loses to the fastest pair: its
        // time beyond what its tokens take at the fastest pair's rate, with
        // the whole of the switches it makes as a look.
        let all_right = vec![1.0; right.len()];
        let wider = self
            .widths(limit)
            .filter(|generated| *generated > fastest)
            .map(|generated| {
                let (_, best) = self.verified(&all_right, &costs, generated, limit);
                let (verified, _) = self.verified(&right, &costs, generated, limit);
                let expected_tokens = 1.0 + right[..verified].iter().sum::<f64>();
                let lost = costs.round(generated, verified) + costs.excursion(generated)
                    - expected_tokens / rate;
                (generated, (best / rate - 1.0).max(0.0), lost.max(0.0))
            })
            .collect::<Vec<_>>();
        let gain = |generated: usize| {
            wider
                .iter()
                .find(|(width, ..)| *width == generated)
                .map_or(0.0, |(_, gain, _)| *gain)
        };
        // Dual of `plain_unsettled`: once plain `M = 1` is proven in the
        // current regime and `M = 1` wins (`fastest == 0`), settle or
        // periodically re-probe reachable wider widths across both resident/
        // unbanked and streamed/banked targets:
        // 1. Unproven width: when no reachable width is proven yet, settle the
        //    highest optimistic-rate viable width; on unbanked/resident targets
        //    once `plain_streak >= 8`, settle the narrowest cost-locked
        //    (`gain(g) == 0.0`) unproven viable width strictly narrower than
        //    `narrowest_proven_verify` so slow wide widths (`V(8)`) never block
        //    settling `V(2)` or `V(4)` without hijacking `LOOK_SHARE` during
        //    temporary low-acceptance dips.
        // 2. Bounded periodic staleness re-probe: pace against
        //    `last_neural_verify_round` (so PLD verify rounds never starve
        //    neural re-probing), rank expired viable candidates narrowest-first
        //    `(stale_count ASC, g ASC)`, and back off using only confirmed-slow
        //    probes at widths `<= chosen_g` (`64 -> 128 -> 256 -> 512`, so slow
        //    wide `V(8)` never backs off narrow `V(2)`/`V(4)`).
        #[derive(Clone, Copy)]
        enum WiderProbe {
            Unproven(usize),
            StalenessReprobe(usize),
        }
        impl WiderProbe {
            fn width(self) -> usize {
                match self {
                    Self::Unproven(g) | Self::StalenessReprobe(g) => g,
                }
            }
        }
        let plain_proven = plain.is_some_and(|p| p.proven() && p.is_fresh(round));
        let wider_probe = (fastest == 0 && plain_proven)
            .then(|| {
                let plain_rows = costs.sequences.max(1);
                let plain_verify = costs.verify(plain_rows);
                let enter_switch_share = costs
                    .switching(true)
                    .and_then(|s| costs.switch(s))
                    .map_or(0.0, |s| costs.switch_weight * s);
                let draft_floor_for = |g: usize| {
                    if costs.is_draft_reprobe_due(g) {
                        costs.launch_price_draft_seconds(g).unwrap_or(0.0)
                    } else {
                        costs.draft(g)
                    }
                };
                let viable_widths: Vec<(usize, f64)> = self
                    .widths(limit)
                    .filter(|&g| g > 0)
                    .filter_map(|g| {
                        let expected = 1.0 + right[..g.min(right.len())].iter().sum::<f64>();
                        // Use live `D(g)` unless its draft measurement has
                        // expired for staleness re-probe, in which case fall
                        // back to the analytical prior (or 0) so a cold-
                        // poisoned draft duration cannot lock itself out of
                        // periodic re-probing.
                        let min_round =
                            (draft_floor_for(g) + plain_verify + enter_switch_share).max(1e-9);
                        let max_rate = expected / min_round;
                        (max_rate > rate).then_some((g, max_rate))
                    })
                    .collect();
                if viable_widths.is_empty() {
                    return None;
                }
                let is_proven_verify = |rows: usize| {
                    costs.streamed_verify_for(rows).is_some_and(|(tc, d)| {
                        d.proven()
                            && d.is_fresh(round)
                            && costs
                                .verify_prior
                                .is_none_or(|prior| !costs.is_warmed_up(prior, rows, tc, d))
                    })
                };
                let narrowest_proven_verify =
                    (1..=limit).find(|&v| is_proven_verify(plain_rows * (1 + v)));
                if narrowest_proven_verify.is_none() {
                    if let Some((g, _)) = viable_widths
                        .iter()
                        .copied()
                        .filter(|&(g, _)| !is_proven_verify(plain_rows * (1 + g)))
                        .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                    {
                        return Some(WiderProbe::Unproven(g));
                    }
                } else if let Some(bound) = narrowest_proven_verify
                    .filter(|_| costs.verify_prior.is_none() && state.plain_streak >= 8)
                {
                    if let Some((g, _)) = viable_widths
                        .iter()
                        .copied()
                        .filter(|&(g, _)| {
                            let rows = plain_rows * (1 + g);
                            g < bound
                                && !is_proven_verify(rows)
                                && gain(g) == 0.0
                                && (costs.verify(rows) > plain_verify
                                    || costs.is_draft_reprobe_due(g))
                        })
                        .min_by_key(|&(g, _)| g)
                    {
                        return Some(WiderProbe::Unproven(g));
                    }
                }
                let expired_candidates: Vec<(usize, u8)> = viable_widths
                    .iter()
                    .copied()
                    .filter_map(|(g, _)| {
                        let rows = plain_rows * (1 + g);
                        let v_entry = costs.streamed_verify_for(rows);
                        let v_due = v_entry.is_some_and(|(_, d)| d.is_reprobe_due(round));
                        let d_due = costs.is_draft_reprobe_due(g);
                        if !v_due && !d_due {
                            return None;
                        }
                        let v_stale = v_entry.map_or(0, |(_, d)| d.stale_probes);
                        let d_stale = costs
                            .own_draft()
                            .and_then(|own| own.get(&g))
                            .map_or(0, |d| d.stale_probes);
                        Some((g, v_stale.max(d_stale)))
                    })
                    .collect();
                let (chosen_g, chosen_stale) = expired_candidates
                    .into_iter()
                    .min_by_key(|&(g, stale_count)| (stale_count, g))?;
                // Back off using confirmed-slow probes at widths `<= chosen_g`
                // only (never wider widths like slow MoE `V(8)`), preserving
                // strict `64 -> 128 -> 256 -> 512` exponential backoff on
                // genuinely losing drafters without letting slow wide widths
                // starve narrow `V(2)` / `V(4)`.
                let narrower_or_equal_stale: u32 = (1..=chosen_g)
                    .filter_map(|v| {
                        let rows = plain_rows * (1 + v);
                        costs.streamed_verify_for(rows).and_then(|(tc, d)| {
                            (d.proven()
                                && d.is_fresh(round)
                                && costs
                                    .verify_prior
                                    .is_none_or(|prior| !costs.is_warmed_up(prior, rows, tc, d)))
                            .then_some(u32::from(d.stale_probes))
                        })
                    })
                    .sum();
                let backoff_probes = u32::from(chosen_stale).max(narrower_or_equal_stale);
                let backoff_interval = (VERIFY_REPROBE_BASE_ROUNDS << backoff_probes.min(3))
                    .min(MAX_VERIFY_REPROBE_ROUNDS);
                if round.saturating_sub(state.last_neural_verify_round) < backoff_interval {
                    return None;
                }
                Some(WiderProbe::StalenessReprobe(chosen_g))
            })
            .flatten();
        let wider_unsettled = wider_probe.map(WiderProbe::width);
        // When the fastest verify width exceeds the per-layer VRAM working-set
        // knee (`vram_knee_rows`) and no non-plain verify width at or below
        // that knee has been freshly proven in this regime, probe the widest
        // legal below-knee verify width: pick the narrowest generation width on
        // `self.ladder` that supplies at least `target_v` proposals (so a
        // block drafter with ladder `{1, 5}` generates `5` and `verify()`
        // probes `v = 3` -> `rows = 4`, while `{1, 3, 5}` generates `3`).
        let knee_probe = (!plain_unsettled)
            .then(|| self.knee_probe_verify(&costs, limit, verified))
            .flatten()
            .and_then(|target_v| {
                self.widths(limit)
                    .filter(|&w| w >= target_v)
                    .min()
            });
        // A width the text stopped supporting is kept for a while: its
        // rounds go on scoring its depths, so its return is seen at once.
        // Narrowing gives that up, and coming back then takes looks. Each
        // round a width is the fastest earns it a round of being kept, up
        // to what the looks would take to bring it back (one in
        // `LOOK_SHARE` rounds), and a kept round spends more of that the
        // less of the rate is at stake.
        let kept = if let Some(probe) = knee_probe {
            probe
        } else {
            match self.kept {
                Some((kept, earned)) if kept > limit => {
                    self.kept = Some((kept, earned));
                    fastest
                }
                Some((kept, earned)) if kept > fastest && earned > 0.0 => {
                    let stake = gain(kept) / (1.0 + gain(kept));
                    self.kept = Some((kept, earned - 1.0 / stake.max(LOOK_SHARE)));
                    kept
                }
                Some((kept, earned)) if kept == fastest => {
                    self.kept = Some((kept, (earned + 1.0).min(1.0 / LOOK_SHARE)));
                    kept
                }
                _ => {
                    self.kept = Some((fastest, 1.0));
                    fastest
                }
            }
        };
        let incumbent_round_s = costs.round(fastest, verified);
        let incumbent_rows = self.sequences * (1 + verified);
        let incumbent_v_cost = costs.verify(incumbent_rows);
        let pld_slice = pld_eval.as_ref().map(|(_, acc, ..)| match acc {
            AcceptanceProfile::Cumulative(v) => v.as_slice(),
            _ => unreachable!("PLD acceptance profile is always Cumulative"),
        });
        let singleton_cand = (!plain_unsettled && knee_probe.is_none() && wider_unsettled.is_none())
            .then(|| {
                self.select_singleton_candidate(
                    state,
                    &costs,
                    true,
                    &right,
                    pld_slice,
                    pld_entry_cost,
                    limit,
                    incumbent_rows,
                    rate,
                    incumbent_v_cost,
                )
            })
            .flatten();
        // The look: the wider width with the most to gain for the time it
        // loses. It is taken as often as the looks' share of the decode
        // time pays for it, a share scaled down where little can be gained.
        // It is also taken on a run of rounds that accepted everything they
        // verified: text that became predictable is the one case a narrow
        // width cannot see, and such a run is what it looks like from
        // there.
        let look = wider
            .iter()
            .copied()
            .filter(|(generated, gain, _)| *generated > kept && *gain > 0.0)
            .max_by(|a, b| {
                let worth = |(_, gain, lost): &(usize, f64, f64)| gain / lost.max(1e-12);
                worth(a).total_cmp(&worth(b)).then(a.0.cmp(&b.0))
            });
        // When an unproven `C_entry` estimate causes PLD to lose while the
        // zero-cost optimum (`opt_plan`) beats the incumbent neural rate,
        // reprice that exact `(opt_plan.verify, opt_plan.front)` directly via
        // `DecodePassScorer::score_candidate` (no second optimization) so the
        // budgeted loss matches the exact `(K, F)` split issued on both
        // resident and streamed targets.
        let pld_entry_probe = (!pld_wins
            && pld_can_incur_catchup
            && pld_entry_cost > 0.0
            && !pld_entry_proven)
            .then(|| {
                let opt_plan = pld_opt_plan.take()?;
                if !(opt_plan.verify > 0 && opt_plan.pricing.rate_tps > rate) {
                    return None;
                }
                let (pass_costs, acceptance, _, _) = pld_eval.as_ref()?;
                let AcceptanceProfile::Cumulative(pld_cum) = acceptance else {
                    unreachable!("PLD acceptance profile is always Cumulative")
                };
                let priced = DecodePassScorer::score_candidate(
                    pld_entry_cost,
                    opt_plan.verify,
                    opt_plan.front,
                    pld_cum,
                    HorizonLimits::UNBOUNDED,
                    pass_costs,
                );
                let gain = (opt_plan.pricing.rate_tps / rate - 1.0).max(0.0);
                let lost = (priced.total_round_seconds - priced.expected_tokens / rate).max(0.0);
                Some((opt_plan, gain, lost))
            })
            .flatten();
        // Partition ONE `LOOK_SHARE` accrual cap across `look_seconds` (generic
        // wider looks + singleton verify probes) and `pld_entry_look_seconds`
        // (unproven PLD `C_entry` confirmation) so neither balance can starve
        // the other while total pre-plain exploration stays bounded at a single
        // `LOOK_SHARE * max(look_gain, pld_gain).min(1.0) * incumbent_round_s`.
        let look_gain = look
            .map_or(0.0, |(_, gain, _)| gain)
            .max(singleton_cand.map_or(0.0, |cand| cand.gain));
        let pld_gain = pld_entry_probe.as_ref().map_or(0.0, |(_, gain, _)| *gain);
        let total_gain = look_gain.max(pld_gain).min(1.0);
        let surplus_continues = kept == 0
            && self.look_surplus_seconds > 0.0
            && !singleton_cand.is_some_and(|cand| state.look_seconds >= cand.modeled_loss)
            && look.is_some_and(|(generated, _, _)| {
                let (v, _) = self.verified(&right, &costs, generated, limit);
                let max_loss = (costs.round(generated, v) - costs.verify(self.sequences.max(1))).max(0.0);
                self.look_surplus_seconds >= max_loss
            });
        if !surplus_continues && kept == 0 {
            self.look_surplus_seconds = 0.0;
        }
        if total_gain > 0.0 && !surplus_continues {
            let total_budget = LOOK_SHARE * total_gain * incumbent_round_s;
            let weight_sum = look_gain + pld_gain;
            if look_gain > 0.0 {
                state.look_seconds += total_budget * (look_gain / weight_sum);
            }
            if pld_gain > 0.0 {
                state.pld_entry_look_seconds += total_budget * (pld_gain / weight_sum);
            }
        }
        let singleton_probe_ready =
            singleton_cand.filter(|cand| state.look_seconds >= cand.modeled_loss);
        let pld_entry_probe_ready = singleton_probe_ready.is_none()
            && pld_entry_probe
                .as_ref()
                .is_some_and(|(_, _, lost)| state.pld_entry_look_seconds >= *lost);
        let has_open_run_look = self
            .blocks
            .iter()
            .any(|b| b.run_look && b.matched < b.tokens.len());
        let generated = if knee_probe.is_some()
            || wider_unsettled.is_some()
            || singleton_probe_ready.is_some()
            || pld_entry_probe_ready
        {
            self.run_look = false;
            kept
        } else {
            match look {
                Some((generated, _, lost)) => {
                    self.run_look = false;
                    if surplus_continues {
                        generated
                    } else if singleton_cand.is_some() {
                        // Reserve the shared `look_seconds` balance while saving
                        // for a viable singleton confirmation probe so cheaper
                        // generic looks cannot repeatedly drain it; free looks
                        // (`lost == 0.0`) may still run without resetting the
                        // balance.
                        if lost == 0.0 {
                            generated
                        } else if !has_open_run_look && self.accepted_run >= self.look_run {
                            self.accepted_run = 0;
                            self.run_look = true;
                            generated
                        } else {
                            kept
                        }
                    } else if state.look_seconds >= lost {
                        state.look_seconds = 0.0;
                        generated
                    } else if !has_open_run_look && self.accepted_run >= self.look_run {
                        self.accepted_run = 0;
                        self.run_look = true;
                        generated
                    } else {
                        kept
                    }
                }
                None => {
                    self.run_look = false;
                    kept
                }
            }
        };
        // A plain decode not currently measured (or whose last sample is older
        // than the current drafting rounds) is periodically probed via the
        // decode-time look share (`LOOK_SHARE`), so a cold plain price never
        // locks drafting in forever while steady-state drafting spends at most
        // `LOOK_SHARE` of decode time verifying plain decode.
        let streamed_plain_look = if streamed_target
            && fastest > 0
            && !plain_unsettled
            && generated == kept
            && kept == fastest
        {
            let prior_1_rate = costs
                .verify_prior
                .and_then(|prior| {
                    RoundCosts::prior_verify_seconds(prior, costs.sequences, costs.sequences.max(1))
                })
                .filter(|&s| s > 0.0)
                .map(|s| 1.0 / s);
            let plain_live = costs
                .streamed_verify_for(costs.sequences.max(1))
                .is_some_and(|(_, d)| d.is_fresh(round));
            let verify_rows = costs.sequences.max(1) * (1 + verified);
            let live_verify_exceeds_prior = costs.verify_prior.is_some_and(|prior| {
                let Some(prior_v) = RoundCosts::prior_verify_seconds(prior, costs.sequences, verify_rows)
                    .filter(|&p| p > 0.0)
                else {
                    return false;
                };
                costs
                    .streamed_verify_for(verify_rows)
                    .is_some_and(|(tc, d)| {
                        d.measured()
                            && d.is_fresh(round)
                            && !costs.is_warmed_up(prior, verify_rows, tc, d)
                            && d.cost() > prior_v * 1.5
                    })
            });
            // When live `V(1)` has never been measured in this regime and either
            // drafting's margin over `prior(1)` is narrow (<1.25x) or live verify
            // already exceeds `StreamedVerifyPrior` by >1.5x (SSD thrashing /
            // miscalibrated prior), calibrate live `V(1)` after 4 rounds instead
            // of burning 16-48 slow rounds (~25 s at 532 ms/round) blind.
            // Healthy drafting (`>= 1.25x prior(1)` with on-model verify latency)
            // keeps the 48-round deferred cadence (0 probes in short bursts).
            let base_interval = if !plain_live
                && (live_verify_exceeds_prior || !prior_1_rate.is_some_and(|pr| rate >= pr * 1.25))
            {
                4u64
            } else if prior_1_rate.is_some_and(|pr| rate >= pr * 1.25) {
                48u64
            } else {
                16u64
            };
            let interval = (base_interval << state.streamed_plain_backoff.min(4)).min(256);
            if state.streamed_draft_streak >= interval {
                state.streamed_draft_streak = 0;
                true
            } else {
                false
            }
        } else {
            false
        };
        let plain_look = streamed_plain_look
            || (fastest > 0
                && !streamed_target
                && {
            let min_wider_verify = costs.own_target().and_then(|own| {
                own.pure_verify_iter()
                    .filter(|&(r, d)| r > costs.sequences && d.measured())
                    .map(|(_, d)| d.cost())
                    .reduce(f64::min)
            });
            // A smaller context's plain cost cannot validly lower-bound plain
            // decode at this context if it exceeds an already-measured wider
            // verify launch at this context (monotonicity: V(1) <= V(k > 1)).
            let measured_floor = costs
                .lesser_target()
                .flat_map(|measured| {
                    measured
                        .pure_verify_iter()
                        .filter(|&(r, _)| r <= costs.sequences)
                })
                .map(|(_, durations)| durations.cost())
                .filter(|&cost| min_wider_verify.is_none_or(|wider| cost <= wider))
                .reduce(f64::max);
            let floor = match (measured_floor, costs.derived_plain_prior()) {
                (Some(m), Some(p)) => Some(m.max(p)),
                (m, p) => m.or(p),
            };
            let (gain, budget_unit) = if plain.is_some() {
                // Plain is already proven: budget `LOOK_SHARE` per committed
                // token (`1 / rate`) rather than per multi-token drafting
                // round, so wide drafting rounds do not over-probe plain
                // decode while still periodically confirming its price.
                (1.0, 1.0 / rate)
            } else {
                (
                    floor.map_or(1.0, |floor| (1.0 / floor / rate - 1.0).min(1.0)),
                    costs.round(fastest, verified),
                )
            };
            gain > 0.0 && {
                state.plain_seconds += LOOK_SHARE * gain * budget_unit;
                let plain_round = if plain.is_none() {
                    let raw = costs.round(0, 0);
                    min_wider_verify.map_or(raw, |wider| raw.min(wider))
                } else {
                    costs.round(0, 0)
                };
                let lost = plain_round + costs.excursion(0) - 1.0 / rate;
                let due = generated == kept && kept == fastest && state.plain_seconds >= lost.max(0.0);
                if due {
                    state.plain_seconds = 0.0;
                }
                due
            }
        });
        // A plain decode taken to measure it changes no choice (see
        // [`Self::costs`]). When a plain probe begins from drafting
        // (`after_drafting == Some(true)`), Pass 1 pays the unpipelined
        // `Switch::Leave` transition (skipped from `pure_verify(1)` in
        // `timed()`) and schedules a pipelined Pass 2 follow-up so `V(1)`
        // always reflects true steady-state pipelined decode latency.
        let plain_probe_followup = std::mem::take(&mut self.plain_probe_followup);
        let measuring = plain_probe_followup || plain_unsettled || plain_look;
        if plain_look
            && !plain_probe_followup
            && self.after_drafting == Some(true)
            && (plain.is_none_or(|p| !p.proven()) || costs.switch(Switch::Leave).is_none())
        {
            self.plain_probe_followup = true;
        }
        let singleton_probe_choice = if !measuring {
            if let Some(cand) = singleton_probe_ready {
                match cand.source {
                    SingletonSource::Pld => {
                        let (pass_costs, acceptance, pass_id, _) =
                            pld_eval.expect("PLD singleton candidate requires pld_eval");
                        let probe_plan = DecodePassScorer::seal_unchained_plan_on_widths(
                            pass_id,
                            max_pld,
                            pld_entry_cost,
                            1 + max_pld,
                            std::iter::once(cand.verify),
                            0,
                            &acceptance,
                            HorizonLimits::UNBOUNDED,
                            &pass_costs,
                        )
                        .expect("1 + max_pld >= 1");
                        let lease = Self::reserve_singleton_probe(
                            &self.load,
                            &mut state.look_seconds,
                            &mut state.active_singleton_probe,
                            cand,
                            probe_plan.pricing.expected_tokens,
                            false,
                            true,
                        );
                        state.plain_streak = 0;
                        if let Some(pending) = self.prev_round_pld.take() {
                            pending.settle_taken_non_neural(state);
                        }
                        drop(load);
                        self.singleton_probe = Some(lease);
                        return self.finish_pld_decision(
                            max_pld,
                            probe_plan,
                            true,
                            pld_arm_key,
                        );
                    }
                    SingletonSource::Neural(probe_g) => {
                        let lease = Self::reserve_singleton_probe(
                            &self.load,
                            &mut state.look_seconds,
                            &mut state.active_singleton_probe,
                            cand,
                            cand.expected_tokens,
                            anchored,
                            false,
                        );
                        Some((probe_g, lease))
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let (singleton_probe_choice, new_singleton_lease) = match singleton_probe_choice {
            Some((g, lease)) => (Some(g), Some(lease)),
            None => (None, None),
        };
        if !measuring && pld_entry_probe_ready {
            if let Some((opt_plan, _, pld_lost)) = pld_entry_probe {
                state.pld_entry_look_seconds = (state.pld_entry_look_seconds - pld_lost).max(0.0);
                state.plain_streak = 0;
                if let Some(pending) = self.prev_round_pld.take() {
                    pending.settle_taken_non_neural(state);
                }
                drop(load);
                return self.finish_pld_decision(max_pld, opt_plan, true, pld_arm_key);
            }
        }
        let generated = if measuring {
            0
        } else if let Some(probe_g) = singleton_probe_choice {
            probe_g
        } else {
            knee_probe.or(wider_unsettled).unwrap_or(generated)
        };
        if !measuring {
            if generated == 0 {
                state.plain_streak = state.plain_streak.saturating_add(1);
                state.neural_streak = 0;
                state.streamed_draft_streak = 0;
                state.streamed_plain_settling = false;
            } else {
                state.plain_streak = 0;
                state.neural_streak = state.neural_streak.saturating_add(1);
                if streamed_target {
                    state.streamed_draft_streak = state.streamed_draft_streak.saturating_add(1);
                }
            }
        }
        let debug_transition = if !measuring && self.chosen != Some(generated > 0) {
            Some((
                costs.verify(costs.sequences.max(1)),
                costs.draft(generated),
                costs.verify(costs.sequences.max(1) + verified),
                costs.is_streamed(),
            ))
        } else {
            None
        };
        let exiting_pld = if self
            .prev_round_pld
            .as_ref()
            .is_some_and(|p| p.0.slot.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|st| st.was_taken))
        {
            self.prev_round_pld
                .take()
                .and_then(|pending| pending.take())
                .filter(|st| {
                    st.executed
                        && !state.drafter_yielded
                        && st.origin_key.0 == state.draft_regime_id()
                })
        } else {
            None
        };
        let generated_if_anchored = if anchored { generated } else { 0 };
        if exiting_pld.is_some() {
            state
                .pld_exit_rate
                .record(generated_if_anchored > 0, state.beside_cover);
        }
        if !measuring
            && generated_if_anchored > 0
            && pld_can_incur_catchup
            && self.prev_round_pld.is_none()
        {
            if let Some((_, _, _, ref pld_plan)) = pld_eval {
                if pld_plan.verify > 0 {
                    self.prev_round_pld = Some(PldPendingOutcome::new(
                        &self.load,
                        pld_origin_key,
                        false,
                        pld_plan.verify,
                    ));
                }
            }
        }
        drop(load);
        if let Some(lease) = new_singleton_lease {
            self.singleton_probe = Some(lease);
        }
        self.last_round_was_plain_probe =
            streamed_target && (plain_probe_followup || streamed_plain_look || plain_unsettled);
        if !measuring {
            if let Some((plain_s, draft_s, verify_s, streamed)) = debug_transition {
                tracing::debug!(
                    context_class = self.context_class,
                    position,
                    drafting = generated > 0,
                    fastest,
                    kept,
                    generated,
                    verified,
                    rate,
                    plain_s,
                    draft_s,
                    verify_s,
                    streamed,
                    "draft controller toggled drafting"
                );
            }
            self.chosen = Some(generated > 0);
        }
        let probe_verify = (!measuring && singleton_probe_choice.is_none() && knee_probe.is_none())
            .then_some(wider_unsettled)
            .flatten();
        let staleness_reprobe = !measuring
            && singleton_probe_choice.is_none()
            && knee_probe.is_none()
            && matches!(wider_probe, Some(WiderProbe::StalenessReprobe(_)));
        let choice = RoundChoice {
            generated,
            verified: 0,
            look: knee_probe.is_some()
                || wider_unsettled.is_some()
                || singleton_probe_choice.is_some()
                || generated != kept,
        };
        // Without its anchor's feature the round drafts nothing; the decode
        // queued behind it prepares, and the round after drafts this choice.
        let generated = if anchored { generated } else { 0 };
        if choice.generated > generated {
            self.switch = SwitchStage::QueuedBehind(choice, probe_verify, staleness_reprobe);
        } else {
            self.probe_verify = probe_verify;
            self.last_round_was_staleness_reprobe = staleness_reprobe;
        }
        self.choice = RoundChoice { generated, ..choice };
        self.timing.expected = if generated > 0 {
            ExpectedLaunch::Draft(generated)
        } else {
            ExpectedLaunch::Target
        };
        if generated > 0 {
            self.last_round_was_neural = true;
            self.pld_pending_catchup = exiting_pld.map(|st| st.origin_key);
            DraftDecision::Neural(generated)
        } else {
            self.pld_pending_catchup = None;
            DraftDecision::Plain
        }
    }

    /// Record a zero-cost prompt-lookup (`PLD`) proposal block for online
    /// acceptance calibration (isolated from neural `depths` and `calibration`).
    pub fn drafted_pld(&mut self, block: &[TokenId]) {
        if !block.is_empty() {
            let capped = block.len().min(self.pld_depths.len());
            self.blocks.push(Block {
                tokens: block[..capped].to_vec(),
                confidence: None,
                matched: 0,
                run_look: false,
                source: ProposalSource::Pld,
                graft: Vec::new(),
            });
        }
    }

    /// The block the drafter returned for a round that generated
    /// `generated`, with its confidence in each token when it gives one; a
    /// block cut short is wrong from where it ends.
    pub fn drafted(&mut self, generated: usize, block: &[TokenId], confidence: Option<&[f32]>) {
        self.drafted_with_graft(generated, block, confidence, &[]);
    }

    /// Record a neural draft block (`block`) optionally extended by a zero-cost
    /// `PLD` leaf-graft (`graft`) matched from the tail of `block`.
    ///
    /// Combined cumulative survival is exact by construction:
    /// - Neural depths `1..=n`: `S_neural[0..n]` (confidence-calibrated).
    /// - Grafted depths `n+1..=n+t`: `S_neural[n - 1] * S_pld[0..t]` (monotone
    ///   non-increasing, zero extra draft cost, isolated online calibration).
    pub fn drafted_with_graft(
        &mut self,
        generated: usize,
        block: &[TokenId],
        confidence: Option<&[f32]>,
        graft: &[TokenId],
    ) {
        assert!(
            confidence.is_none_or(|confidence| confidence.len() == block.len()),
            "a drafter's confidences are its block's"
        );
        for depth in block.len() + 1..=generated {
            self.score(depth, false);
        }
        let graft_len = if block.is_empty() {
            0
        } else {
            graft.len().min(self.pld_depths.len())
        };
        let graft_slice = &graft[..graft_len];
        if !block.is_empty() {
            self.blocks.push(Block {
                tokens: block.to_vec(),
                confidence: confidence.map(<[f32]>::to_vec),
                matched: 0,
                run_look: self.run_look,
                source: ProposalSource::Neural,
                graft: graft_slice.to_vec(),
            });
        }
        let mut right = self.survival(block.len(), confidence);
        if !graft_slice.is_empty() {
            if let Some(&tail_anchor) = right.last() {
                let pld_surv = self.pld_right(graft_slice.len());
                right.extend(pld_surv.into_iter().map(|s| tail_anchor * s));
            }
        }
        self.drafted = Some(right);
    }

    /// How often a drafted block of `drafted` is expected to be right
    /// through each of its depths: each depth's acceptance after the one
    /// before it, as its estimate gives it ([`Self::right`]), times how much
    /// more or less often proposals of the drafter's confidence in this one
    /// are right there ([`Calibration`]).
    fn survival(&self, drafted: usize, confidence: Option<&[f32]>) -> Vec<f64> {
        let right = self.right();
        let Some(confidence) = confidence else {
            return right[..drafted].to_vec();
        };
        let (mut before, mut survival) = (1.0, 1.0);
        right[..drafted]
            .iter()
            .zip(confidence)
            .zip(&self.depths)
            .map(|((right, confidence), slot)| {
                let after = if before > 0.0 { right / before } else { 0.0 };
                before = *right;
                survival *= (after * slot.calibration.lift(*confidence)).min(1.0);
                survival
            })
            .collect()
    }

    /// The proposals of this round's drafted block it verifies, of at most
    /// `limit`. The drafter's launch is paid whatever is verified. Seals and
    /// stores the single-owner [`DecodePassPlan`] for execution.
    pub fn verify(&mut self, limit: usize) -> usize {
        let right = self
            .drafted
            .take()
            .expect("a round verifies the block it drafted");
        let plan = {
            let mut state = self.load.lock();
            let costs = self.costs(&state);
            let max_v = limit.min(right.len());
            let pass_costs = costs.pass_cost_model(self.choice.generated, max_v);
            let acceptance = AcceptanceProfile::Cumulative(right[..max_v].to_vec());
            let pass_id = PassId {
                request: RequestId(0),
                generation: 0,
                pass: state.rounds,
            };
            let draft_seconds = costs.draft(self.choice.generated);
            let reserved = 1 + limit.min(right.len());
            let max_front = if costs.verify_prior.is_some() { max_v } else { 0 };
            let mut plan = DecodePassScorer::seal_unchained_plan_on_widths(
                pass_id,
                right.len(),
                draft_seconds,
                reserved,
                self.verify_widths(max_v, costs.is_streamed()),
                max_front,
                &acceptance,
                HorizonLimits::UNBOUNDED,
                &pass_costs,
            )
            .expect("reserved capacity >= 1");
            let look_v = self.choice.generated.min(max_v);
            let explicit_probe = self
                .probe_verify
                .take()
                .map(|v| v.min(max_v))
                .filter(|&v| v > 0);
            let mut singleton_probe_v = None;
            let mut release_singleton = false;
            if let Some(lease) = &self.singleton_probe {
                if let Some(probe) = lease.get() {
                    let target_rows = self.sequences * (1 + probe.verify);
                    let plan_rows = self.sequences * (1 + plan.verify);
                    let baseline_rate = probe.incumbent_rate_tps.max(plan.pricing.rate_tps);
                    let still_valid = self.singleton_probe_eligible(&state, &costs)
                        && probe.verify <= max_v
                        && probe.verify != plan.verify
                        && Self::singleton_evidence_live(
                            &costs,
                            target_rows,
                            Some(probe.evidence.sample_round),
                        )
                        .is_some_and(|(ev, anchor_v)| {
                            if ev != probe.evidence {
                                return false;
                            }
                            let optimistic_v = if plan_rows < target_rows {
                                anchor_v.max(costs.verify(plan_rows))
                            } else {
                                anchor_v
                            };
                            Self::score_singleton_probe(
                                draft_seconds,
                                probe.verify,
                                &right,
                                &pass_costs,
                                optimistic_v,
                            )
                            .is_some_and(|(_, optimistic)| optimistic.rate_tps > baseline_rate)
                        });
                    if still_valid {
                        lease.update(|p| {
                            p.sealed = true;
                        });
                        singleton_probe_v = Some(probe.verify);
                    } else {
                        // `Draft(G)` already executed on device; settle as spent
                        // mismatch so releasing never refunds credit.
                        release_singleton = true;
                    }
                }
            }
            let probe_v = singleton_probe_v
                .or(explicit_probe)
                .or_else(|| self.knee_probe_verify(&costs, max_v, plan.verify))
                .or_else(|| {
                    // When `choose()` explicitly scheduled a wider `look` round
                    // (`self.choice.look`) and the target verify width for
                    // `look_v` is not yet freshly proven in the current regime,
                    // verify `look_v` on that look round so live `verify(1 + look_v)`
                    // is actually measured instead of being downgraded back to
                    // `plan.verify` by a pessimistic prior forever.
                    let probe_rows = self.sequences * (1 + look_v);
                    let target_proven = costs.has_proven_live_verify(probe_rows);
                    (costs.verify_prior.is_some()
                        && self.choice.look
                        && plan.verify < look_v
                        && !target_proven)
                        .then_some(look_v)
                })
                .or_else(|| {
                    if !self.choice.look
                        || plan.verify >= look_v
                        || costs.verify_prior.is_some()
                        || right.get(plan.verify).copied().unwrap_or(0.0) > 0.0
                    {
                        return None;
                    }
                    let base_v = costs.verify(self.sequences * (1 + plan.verify));
                    if !(base_v.is_finite() && base_v > 0.0) {
                        return None;
                    }
                    let ceiling = if self.kept.is_some_and(|(k, _)| k == 0) {
                        base_v * 1.15
                    } else {
                        base_v * 1.05
                    };
                    let base_rows = self.sequences * (1 + plan.verify);
                    let ratio = ceiling / base_v;
                    self.verify_widths(look_v, costs.is_streamed()).into_iter()
                        .filter(|&v| {
                            if v <= plan.verify {
                                return false;
                            }
                            let rows = self.sequences * (1 + v);
                            if costs
                                .streamed_verify_for(rows)
                                .is_some_and(|(_, d)| d.proven() && d.is_fresh(costs.round))
                            {
                                costs.verify(rows) <= ceiling
                            } else if let (Some(p_base), Some(p_v)) = (
                                costs.launch_price_verify_seconds(base_rows),
                                costs.launch_price_verify_seconds(rows),
                            ) {
                                p_v <= p_base * ratio && costs.verify(rows) <= ceiling
                            } else {
                                false
                            }
                        })
                        .max()
                });
            if let Some(probe_v) = probe_v {
                plan = DecodePassScorer::seal_unchained_plan_on_widths(
                    pass_id,
                    right.len(),
                    draft_seconds,
                    reserved,
                    std::iter::once(probe_v),
                    max_front,
                    &acceptance,
                    HorizonLimits::UNBOUNDED,
                    &pass_costs,
                )
                .expect("reserved capacity >= 1");
            }
            if release_singleton {
                if let Some(lease) = self.singleton_probe.take() {
                    lease.settle_with(&mut state, SingletonSettlement::SpentMismatch);
                }
            }
            plan
        };
        let verified = plan.verify;
        self.sealed_plan = Some(plan);
        self.choice.verified = verified;
        self.timing.expected = ExpectedLaunch::Target;
        verified
    }

    fn score_source(&mut self, source: ProposalSource, depth: usize, right: bool) {
        let slot = match source {
            ProposalSource::Neural => &mut self.depths[depth - 1],
            ProposalSource::Pld => &mut self.pld_depths[depth - 1],
        };
        slot.means.score(right);
        slot.scored = true;
    }

    fn score(&mut self, depth: usize, right: bool) {
        self.score_source(ProposalSource::Neural, depth, right);
    }

    /// Score every open block against the tokens just committed, which end
    /// the round: a depth no block scored in it goes unscored for a round.
    pub fn committed(&mut self, tokens: &[TokenId]) {
        // The round ended: a round that does not choose prepares nothing.
        if let SwitchStage::Preparing(choice, probe_verify, staleness_reprobe) = self.switch {
            self.switch = SwitchStage::Prepared(choice, probe_verify, staleness_reprobe);
        }
        // A round that verified proposals and committed them all extends
        // the run; any other ends it.
        if self.choice.verified > 0 && tokens.len() == self.choice.verified + 1 {
            self.accepted_run = self.accepted_run.saturating_add(1);
        } else {
            self.accepted_run = 0;
        }
        let mut blocks = std::mem::take(&mut self.blocks);
        for token in tokens {
            blocks.retain_mut(|block| {
                let primary_len = block.tokens.len();
                let total_len = primary_len + block.graft.len();
                if block.matched < primary_len {
                    let right = block.tokens[block.matched] == *token;
                    if block.source == ProposalSource::Neural {
                        if let Some(confidence) = &block.confidence {
                            self.depths[block.matched]
                                .calibration
                                .score(confidence[block.matched], right);
                        }
                    }
                    if right {
                        block.matched += 1;
                        self.score_source(block.source, block.matched, true);
                        if block.matched == primary_len && block.run_look {
                            self.look_run = (self.look_run / 2).max(1);
                            block.run_look = false;
                        }
                        block.matched < total_len
                    } else {
                        for depth in block.matched + 1..=primary_len {
                            self.score_source(block.source, depth, false);
                        }
                        if block.run_look {
                            self.look_run = self.look_run.saturating_mul(2);
                        }
                        // Neural spine rejected before reaching any grafted PLD
                        // tail: drop the graft unscored so neural misses never
                        // falsely penalize `pld_depths`.
                        false
                    }
                } else {
                    let graft_idx = block.matched - primary_len;
                    let right = block.graft[graft_idx] == *token;
                    if right {
                        block.matched += 1;
                        self.score_source(ProposalSource::Pld, graft_idx + 1, true);
                        block.matched < total_len
                    } else {
                        for depth in graft_idx + 1..=block.graft.len() {
                            self.score_source(ProposalSource::Pld, depth, false);
                        }
                        false
                    }
                }
            });
        }
        self.blocks = blocks;
        for slot in &mut self.depths {
            if !std::mem::take(&mut slot.scored) {
                slot.means.unscored();
            }
        }
        for slot in &mut self.pld_depths {
            if !std::mem::take(&mut slot.scored) {
                slot.means.unscored();
            }
        }
        let accepted_proposals = tokens.len().saturating_sub(1).min(self.choice.verified);
        if let Some(pending) = &self.prev_round_pld {
            pending.add_committed(tokens.len());
        }
        self.summary.total_committed += tokens.len() as u64;
        self.summary.total_verified += self.choice.verified as u64;
        self.summary.total_accepted += accepted_proposals as u64;
        if self.last_round_was_pld {
            self.summary.pld_rounds += 1;
        } else if self.last_round_was_neural {
            self.summary.neural_rounds += 1;
        } else {
            self.summary.plain_rounds += 1;
            if self.last_round_was_cover_plain {
                self.summary.cover_plain_rounds += 1;
            }
        }
        let mut state = self.load.lock();
        if self.last_round_was_neural
            && self.last_round_draft_seconds > 0.0
            && self.last_round_target_seconds > 0.0
            && !tokens.is_empty()
        {
            let round_s = self.last_round_draft_seconds + self.last_round_target_seconds;
            let round_tps = tokens.len() as f64 / round_s;
            state.last_draft_rate_tps = if state.last_draft_rate_tps > 0.0 {
                0.75 * state.last_draft_rate_tps + 0.25 * round_tps
            } else {
                round_tps
            };
        }
        if self.last_round_was_neural && self.choice.look && self.kept.is_some_and(|(k, _)| k == 0) {
            let costs = self.costs(&state);
            let plain_s = costs.verify(self.sequences.max(1));
            let draft_s = if self.last_round_draft_seconds > 0.0 {
                self.last_round_draft_seconds
            } else {
                costs.draft(self.choice.generated)
            };
            let target_s = if self.last_round_target_seconds > 0.0 {
                self.last_round_target_seconds
            } else {
                costs.verify(self.sequences.max(1) * (1 + self.choice.verified))
            };
            let round_s = draft_s + target_s;
            if plain_s.is_finite()
                && plain_s > 0.0
                && round_s.is_finite()
                && round_s > 0.0
                && !tokens.is_empty()
            {
                let delta = tokens.len() as f64 * plain_s - round_s;
                self.look_surplus_seconds =
                    (self.look_surplus_seconds + delta).clamp(0.0, 2.0 * round_s);
            }
        } else if self.kept.is_some_and(|(k, _)| k > 0) {
            self.look_surplus_seconds = 0.0;
        }
        state.depths = self
            .depths
            .iter()
            .map(|slot| (slot.means.clone(), slot.calibration.clone()))
            .collect();
        state.pld_depths = self
            .pld_depths
            .iter()
            .map(|slot| slot.means.clone())
            .collect();
        state.look_run = self.look_run;
    }

    /// A launch of this request finished in `duration`: `rows` rows of
    /// `sequences` requests. A drafter launch is measured by the proposals
    /// it generated, a target launch by its rows. The drafter's entries for
    /// a round are part of its proposing launch, or of the target's when the
    /// round proposed nothing. A switch between drafting and not (see
    /// [`Switch`]) is paid in the launch that follows it: the discarded
    /// decode and the catch-up before the drafter proposes, or in a
    /// preparing round's target launch the taps it publishes beyond a plain
    /// decode; the decode started again in the target's launch. That
    /// launch is measured without the switch's price, and the switch by what
    /// its round took beyond the price of its launches; a preparing round's
    /// launch is its switch alone. A launch that recorded its graph
    /// (`duration` `None`) measured that recording, not itself: it carries
    /// its round on and prices nothing. A launch the expert bank's cover read
    /// beside prices its round until a launch measured with no cover read
    /// beside it shows the cover ended: then every duration measured beside
    /// it is dropped ([`LaunchCosts::settle`]), and the rounds measure their
    /// launches anew.
    pub fn timed(
        &mut self,
        launch: TimedLaunch,
        duration: Option<LaunchDuration>,
        sequences: usize,
        rows: usize,
    ) {
        let covering = duration.is_some_and(|duration| duration.covering);
        let seconds = duration.map(|duration| duration.duration.as_secs_f64());
        let mut load = self.load.lock();
        match duration {
            Some(LaunchDuration { covering: true, .. }) => load.beside_cover = true,
            Some(_) => load.settle(),
            None => {}
        }
        let size = match (launch, self.timing.expected) {
            (TimedLaunch::Entry, ExpectedLaunch::Draft(_)) => {
                self.timing.entered.record(seconds);
                return;
            }
            (TimedLaunch::Draft, ExpectedLaunch::Draft(generated)) => {
                self.timing.expected = ExpectedLaunch::None;
                generated
            }
            (TimedLaunch::Target, ExpectedLaunch::Target) => {
                self.timing.expected = ExpectedLaunch::None;
                rows
            }
            _ => return,
        };
        self.sequences = sequences.max(1);
        let drafting = self.choice.drafting(self.preparing());
        let generated_for_steady = if self.timing.drafter.ran() {
            self.choice.generated
        } else {
            0
        };
        let (switch, switch_cost, steady) = {
            let costs = RoundCosts::of(
                &load,
                self.context_class,
                self.sequences,
                self.after_drafting,
            );
            let switch = (!self.last_round_was_pld).then(|| costs.switching(drafting)).flatten();
            let switch_cost = switch.and_then(|s| costs.switch(s));
            let steady = if launch == TimedLaunch::Target {
                costs.steady(generated_for_steady, size)
            } else {
                None
            };
            (switch, switch_cost, steady)
        };
        // The switch's price, when this launch paid one. While the switch is
        // unmeasured, a drafter launch that paid it is not measured: its
        // duration would carry the discarded decode, a switch measured
        // against it would come out as nothing, and drafting measured only
        // as it enters (as looks from plain decoding are) would keep that
        // price for good. For `Switch::Leave`, the transition plain pass is
        // unpipelined behind a verify pass (so it never records into steady-
        // state `pure_verify(1)`); `plain_probe_followup` pipelines Pass 2
        // right behind it to measure true steady-state `V(1)`.
        let paid_enter = |paying: Switch| {
            if switch != Some(paying) {
                return Some(0.0);
            }
            switch_cost
        };
        let entered = std::mem::take(&mut self.timing.entered);
        let took = if switch == Some(Switch::Enter) {
            entered.with(seconds)
        } else {
            seconds
        };
        if launch == TimedLaunch::Target {
            load.rounds += 1;
            if let Some(pending) = &self.prev_round_pld {
                pending.mark_executed();
            }
        }
        let round = load.rounds;
        let draft_key = (load.draft_regime_id(), self.context_class, self.sequences);
        let target_key = (load.target_regime_id(), self.context_class, self.sequences);
        if launch == TimedLaunch::Draft {
            if let Some(origin_key) = self.pld_pending_catchup.take() {
                if switch != Some(Switch::Enter)
                    && !load.drafter_yielded
                    && origin_key.0 == load.draft_regime_id()
                {
                    if let EntryTiming::Replayed(catchup_s) = entered {
                        load.record_pld_entry(origin_key, round, catchup_s, covering);
                    }
                }
            }
            if let Some(lease) = &self.singleton_probe {
                lease.update(|p| p.draft_incurred = true);
            }
            self.timing.drafter = match took {
                Some(seconds) => DrafterTiming::Replayed(seconds),
                None => DrafterTiming::Recorded,
            };
            if let (Some(took), Some(paid)) = (took, paid_enter(Switch::Enter)) {
                let draft_s = (took - paid)
                    .max(0.0)
                    .min(seconds.unwrap_or(f64::INFINITY));
                self.last_round_draft_seconds = draft_s;
                self.summary.draft_seconds += draft_s;
                self.summary.draft_samples += 1;
                let drafts = load.draft_costs.entry(draft_key).or_default();
                LaunchCosts::record(
                    drafts,
                    round,
                    size,
                    draft_s,
                    covering,
                    self.last_round_was_staleness_reprobe,
                );
            } else if let Some(took) = took {
                // Even when `Switch::Enter` is unmeasured (so `took` may carry
                // switch overhead and must never inflate `draft_costs`), `took`
                // is a strict upper bound on the true draft duration: if it is
                // strictly faster than an existing (e.g. cold-poisoned) entry,
                // record it so a warm re-probe clears stale draft timings
                // immediately instead of waiting for another full backoff cycle.
                let upper_bound = took.min(seconds.unwrap_or(f64::INFINITY));
                let active_draft_cost = {
                    let costs = RoundCosts::of(
                        &load,
                        self.context_class,
                        self.sequences,
                        self.after_drafting,
                    );
                    costs
                        .own_draft()
                        .and_then(|own| own.get(&size))
                        .filter(|d| d.measured())
                        .map(Durations::cost)
                        .or_else(|| {
                            costs
                                .lesser_draft()
                                .filter_map(|lesser| lesser.get(&size).filter(|d| d.measured()))
                                .map(Durations::cost)
                                .reduce(f64::max)
                        })
                };
                if active_draft_cost.is_some_and(|cost| upper_bound <= cost) {
                    self.last_round_draft_seconds = upper_bound;
                    self.summary.draft_seconds += upper_bound;
                    self.summary.draft_samples += 1;
                    let drafts = load.draft_costs.entry(draft_key).or_default();
                    LaunchCosts::record(
                        drafts,
                        round,
                        size,
                        upper_bound,
                        covering,
                        self.last_round_was_staleness_reprobe,
                    );
                }
            }
            prune_draft_costs(&mut load.draft_costs, draft_key);
            return;
        }
        let drafter = std::mem::take(&mut self.timing.drafter);
        if !self.last_round_was_pld {
            self.after_drafting = Some(drafting);
        }
        // A launch that recorded its graph measured that, not itself.
        let Some(took) = took else {
            Self::settle_sealed_mismatch(&mut self.singleton_probe, &mut load);
            return;
        };
        let load_state = &mut *load;
        // Never record cold SSD cover-read latencies into steady-state
        // `target_costs` / `last_plain_seconds` (or insert empty buckets) so a
        // 32 ms cold stall cannot poison `pure_verify(1)` once warming finishes.
        if load_state.cover_reading {
            Self::settle_sealed_mismatch(&mut self.singleton_probe, load_state);
            self.last_round_target_seconds = took;
            if size <= self.sequences.max(1) && self.choice.generated == 0 {
                self.summary.plain_seconds += took;
                self.summary.plain_samples += 1;
            } else {
                self.summary.verify_seconds += took;
                self.summary.verify_samples += 1;
            }
            return;
        }
        let verify_prior = load_state.verify_prior.as_ref();
        let streamed = verify_prior.is_some()
            || load_state
                .launch_prices
                .as_ref()
                .is_some_and(LaunchPrices::is_banked);
        let paid_leave = {
            let target = load_state.target_costs.entry(target_key).or_default();
            if let (Some(switch), Some(steady), Some(drafter_took)) =
                (switch, steady, drafter.seconds())
            {
                target
                    .switch_mut(switch)
                    .record(round, (took + drafter_took - steady).max(0.0), covering);
            }
            if self.preparing() {
                Self::settle_sealed_mismatch(&mut self.singleton_probe, load_state);
                prune_target_costs(&mut load_state.target_costs, target_key);
                return;
            }
            if switch != Some(Switch::Leave) {
                Some(0.0)
            } else if self.plain_probe_followup {
                // Pass 1 of a 2-pass plain probe: skip unpipelined `Switch::Leave`
                // from `pure_verify(1)` so Pass 2 measures steady-state pipelined V(1).
                None
            } else {
                switch_cost.or_else(|| (!target.contains_pure(size)).then_some(0.0))
            }
        };
        let Some(paid) = paid_leave else {
            Self::settle_sealed_mismatch(&mut self.singleton_probe, load_state);
            prune_target_costs(&mut load_state.target_costs, target_key);
            return;
        };
        let seconds = (took - paid).max(0.0);
        self.last_round_target_seconds = seconds;
        if size <= self.sequences.max(1) && self.choice.generated == 0 {
            self.summary.plain_seconds += seconds;
            self.summary.plain_samples += 1;
        } else {
            self.summary.verify_seconds += seconds;
            self.summary.verify_samples += 1;
        }
        // Form the typed `TargetTimingKey` from the actual issued (possibly
        // budget/stop-truncated) `PassShape` BEFORE recording so:
        // 1. Truncated passes never record under their pre-truncation shape;
        // 2. Mixed `F > 0` passes record in their own `(compulsory_rows,
        //    front_rows, physical_padded_class)` bucket and NEVER contaminate
        //    pure `F == 0` verify timings on the same padded width.
        let timing_key = match self.sealed_plan {
            Some(plan) if self.sequences == 1 => {
                let issued_shape = plan
                    .shape(
                        self.choice.generated.max(plan.generated),
                        plan.total_rows().next_power_of_two(),
                    )
                    .truncate_for_budget(size, |logical| logical.next_power_of_two());
                issued_shape.target_timing_key()
            }
            _ => {
                let padded = if size == 0 { 1 } else { size.next_power_of_two() };
                let _ = PassShape::plain(padded);
                TargetTimingKey::pure(size)
            }
        };
        let total_rows = timing_key.compulsory_rows + timing_key.front_rows;
        let (staleness_reprobe, corroborated_warmup, prior_modeled_verify) =
            if total_rows > self.sequences.max(1) {
                let costs = RoundCosts::of(
                    load_state,
                    self.context_class,
                    self.sequences,
                    self.after_drafting,
                );
                let modeled = costs.verify(total_rows);
                let (reprobe, warmup) = costs
                    .own_target()
                    .and_then(|own| own.outcomes.get(&timing_key).map(|d| (own, d)))
                    .map_or((false, false), |(own, d)| {
                        let reprobe = self.last_round_was_staleness_reprobe && d.proven();
                        let warmed_up = streamed
                            && load_state
                                .verify_prior
                                .as_ref()
                                .is_some_and(|prior| costs.is_warmed_up(prior, total_rows, own, d));
                        (reprobe, reprobe || warmed_up)
                    });
                (reprobe, warmup, (modeled.is_finite() && modeled > 0.0).then_some(modeled))
            } else {
                (false, false, None)
            };
        let target = load_state.target_costs.entry(target_key).or_default();
        // Capture exact pre-record singleton evidence identity before
        // `record_inner` mutates (or drift-resets) the bucket so stale/replaced
        // evidence is settled explicitly as a mismatch.
        let singleton_evidence_matched_before_record = self
            .singleton_probe
            .as_ref()
            .and_then(SingletonProbeLease::get)
            .filter(|p| p.sealed)
            .is_some_and(|probe| {
                target_key == probe.evidence.target_key
                    && timing_key == probe.evidence.timing_key
                    && target.outcomes.get(&timing_key).is_some_and(|d| {
                        usize::from(d.len) == 1 && d.latest() == probe.evidence.sample_round
                    })
            });
        let scaled_factor = match (timing_key.compulsory_rows, timing_key.front_rows, self.choice.generated) {
            // On streamed MoE, plain decode latency varies 2-4x from token to
            // token with miss-count noise rather than GPU clock scaling: record
            // the plain duration directly without rescaling `verify(rows > 1)`
            // or `draft_costs` by `plain_new / plain_old`.
            (1, 0, 0) if streamed => {
                let entry = target
                    .outcomes
                    .entry(TargetTimingKey::pure(1))
                    .or_default();
                entry.record(round, seconds, covering);
                let proven = entry.proven();
                let cost = entry.cost();
                load_state.last_plain_seconds = Some(cost);
                if self.last_round_was_plain_probe && seconds > 0.0 {
                    let probe_tps = 1.0 / seconds;
                    let draft_tps = load_state.last_draft_rate_tps;
                    if draft_tps > 0.0 && probe_tps > draft_tps {
                        // Plain probe beat drafting: reset backoff and finish
                        // proving `COST_SAMPLES` samples so we switch to plain
                        // cleanly without single-sample jitter.
                        load_state.streamed_plain_backoff = 0;
                        load_state.streamed_plain_settling = !proven;
                    } else {
                        // Drafting confirmed faster than plain: back off
                        // exponentially and stop settling.
                        load_state.streamed_plain_backoff =
                            load_state.streamed_plain_backoff.saturating_add(1).min(4);
                        load_state.streamed_plain_settling = false;
                    }
                } else if proven {
                    load_state.streamed_plain_settling = false;
                }
                None
            }
            (1, 0, 0) => {
                let factor = target.record_plain(round, seconds, covering);
                if let Some(d) = target.pure_verify(1) {
                    load_state.last_plain_seconds = Some(d.cost());
                }
                factor
            }
            // A drafting round that verified nothing decoded one row behind
            // its drafter's launch, not in a decode pipeline.
            (1, 0, _) => None,
            // Pure (`F == 0`) and mixed (`F > 0`) verify passes: record under
            // their own typed `TargetTimingKey`, passing explicit
            // `staleness_reprobe` / `corroborated_warmup` so only Phase 2
            // staleness re-probes or corroborated streamed warm-ups clear stale
            // cold samples, and track `last_neural_verify_round` for non-PLD
            // verify completions.
            (_, _, _) => {
                target.outcomes.entry(timing_key).or_default().record_inner(
                    round,
                    seconds,
                    covering,
                    corroborated_warmup,
                    staleness_reprobe,
                );
                if !self.last_round_was_pld && total_rows > self.sequences.max(1) {
                    let improved_on_reprobe = self.last_round_was_staleness_reprobe
                        && prior_modeled_verify.is_some_and(|before| seconds < before * 0.95);
                    if !improved_on_reprobe {
                        load_state.last_neural_verify_round = round;
                    }
                }
                None
            }
        };
        if let Some(factor) = scaled_factor {
            if let Some(drafts) = load_state.draft_costs.get_mut(&draft_key) {
                for durations in drafts.values_mut() {
                    durations.scale(factor);
                }
            }
        }
        if let Some(probe) = self.singleton_probe.as_ref().and_then(SingletonProbeLease::get).filter(|p| p.sealed) {
            if let Some(lease) = self.singleton_probe.take() {
                let drafter_matches = if probe.is_neural {
                    matches!(drafter, DrafterTiming::Replayed(_))
                } else {
                    matches!(drafter, DrafterTiming::None)
                };
                let evidence_matches = singleton_evidence_matched_before_record
                    && sequences == 1
                    && !covering
                    && drafter_matches;
                let settlement = if evidence_matches {
                    // Use raw `drafter_took + took` so actual switch cost paid
                    // on this round is included in `realized_loss`.
                    let actual_round_s = drafter.seconds().unwrap_or(0.0) + took;
                    SingletonSettlement::MeasuredMatch { actual_round_s }
                } else {
                    SingletonSettlement::SpentMismatch
                };
                lease.settle_with(load_state, settlement);
            }
        }
        prune_target_costs(&mut load_state.target_costs, target_key);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pld_tests {
    use super::*;
    use std::time::Duration;

    fn dur(ms: u64) -> Option<LaunchDuration> {
        Some(LaunchDuration {
            duration: Duration::from_millis(ms),
            covering: false,
        })
    }

    #[test]
    fn pld_wins_over_neural_when_zero_draft_cost_beats_neural_rate_and_falls_back_when_rejected() {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let draft_key = (DraftRegimeId(None), 64, 1);
            let target_key = (TargetRegimeId(None), 64, 1);
            let drafts = state.draft_costs.entry(draft_key).or_default();
            drafts.insert(1, Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]));
            drafts.insert(3, Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]));
            drafts.insert(7, Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
            let target = state.target_costs.entry(target_key).or_default();
            target.outcomes.insert(
                TargetTimingKey::pure(1),
                Durations::settled(&[(1, 0.080), (2, 0.080), (3, 0.080)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(2),
                Durations::settled(&[(1, 0.085), (2, 0.085), (3, 0.085)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(4),
                Durations::settled(&[(1, 0.090), (2, 0.090), (3, 0.090)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(8),
                Durations::settled(&[(1, 0.100), (2, 0.100), (3, 0.100)]),
            );
            state.rounds = 3;
        }
        let mut ctrl = DraftController::new(7, load.clone());
        // Seed neural acceptance ~0.8 across depths via 3 rounds.
        for _ in 0..3 {
            let g = ctrl.generate(7, 64, true);
            assert_eq!(g, 7);
            ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
            let block: Vec<TokenId> = (1..=g as u32).map(TokenId).collect();
            ctrl.drafted(g, &block, None);
            let v = ctrl.verify(7);
            ctrl.timed(TimedLaunch::Target, dur(100), 1, 1 + v);
            // Commit 5 of 7 tokens right.
            let mut committed: Vec<TokenId> = (1..=5).map(TokenId).collect();
            committed.push(TokenId(999));
            ctrl.committed(&committed);
        }
        let neural_right_before = ctrl.right();
        // With a 7-token PLD match and unscored (optimistic) PLD curve + 0ms draft cost,
        // PLD strictly beats neural rate and wins without running a neural draft launch.
        let decision = ctrl.generate_with_pld(7, 64, true, 7);
        assert!(
            matches!(decision, DraftDecision::Pld { verified, .. } if verified > 0),
            "expected PLD to win when suffix match beats neural rate, got {decision:?}"
        );
        // Simulate repeated PLD rejections: PLD acceptance drops below neural rate,
        // and controller automatically falls back to neural drafting without polluting neural depths.
        for _ in 0..8 {
            let d = ctrl.generate_with_pld(7, 64, true, 7);
            if let DraftDecision::Pld { verified, .. } = d {
                let pld_block: Vec<TokenId> = (100..107).map(TokenId).collect();
                ctrl.drafted_pld(&pld_block);
                ctrl.timed(TimedLaunch::Target, dur(100), 1, 1 + verified);
                ctrl.committed(&[TokenId(777)]); // 0 matches
            } else {
                break;
            }
        }
        let fallback = ctrl.generate_with_pld(7, 64, true, 7);
        assert!(
            matches!(fallback, DraftDecision::Neural(_)),
            "expected controller to fall back to neural after PLD rejections, got {fallback:?}"
        );
        // Neural depths were never polluted by PLD rejections (only mild unscored decay).
        assert!(
            ctrl.right()[0] >= neural_right_before[0] * 0.85,
            "neural depths should remain isolated from PLD rejections: before={:?}, after={:?}",
            neural_right_before,
            ctrl.right()
        );
    }

    #[test]
    fn mixed_front_pass_invalidates_stale_cold_pure_verify() {
        let mut target = TargetCosts::default();
        // Single cold r00 pure verify(8) sample at 577ms.
        let mut cold_v8 = Durations::default();
        cold_v8.record(1, 0.5774, false);
        target.outcomes.insert(TargetTimingKey::pure(8), cold_v8);
        // Warm proven mixed pass (compulsory=4, front=1, total=5) at 210ms on rounds 8..10.
        let warm_f1 = Durations::settled(&[(8, 0.210), (9, 0.210), (10, 0.210)]);
        target.outcomes.insert(
            TargetTimingKey {
                compulsory_rows: 4,
                front_rows: 1,
                physical_padded_class: 8,
            },
            warm_f1,
        );
        let prior = StreamedVerifyPrior {
            regime_epoch: 1,
            verify_seconds: vec![0.100, 0.140, 0.175, 0.210, 0.245, 0.280, 0.315, 0.350],
            ..Default::default()
        };
        assert!(
            target.is_warmed_up(&prior, 1, 8, target.pure_verify(8).unwrap()),
            "warm proven mixed F>0 pass must invalidate stale cold pure verify(8)"
        );
        // Recording a warm re-probe at 300ms with corroborated_warmup=true drops the
        // single cold 577ms sample immediately even when count == 1 < COST_SAMPLES.
        let d = target.outcomes.get_mut(&TargetTimingKey::pure(8)).unwrap();
        d.record_inner(11, 0.300, false, true, false);
        assert_eq!(d.len, 1);
        assert!((d.cost() - 0.300).abs() < 1e-6);
    }

    #[test]
    fn leaf_graft_extends_linear_verify_spine_at_zero_draft_cost_and_respects_max_width() {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let draft_key = (DraftRegimeId(None), 64, 1);
            let target_key = (TargetRegimeId(None), 64, 1);
            let drafts = state.draft_costs.entry(draft_key).or_default();
            drafts.insert(1, Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]));
            drafts.insert(3, Durations::settled(&[(1, 0.015), (2, 0.015), (3, 0.015)]));
            drafts.insert(7, Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
            let target = state.target_costs.entry(target_key).or_default();
            target.outcomes.insert(
                TargetTimingKey::pure(1),
                Durations::settled(&[(1, 0.080), (2, 0.080), (3, 0.080)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(4),
                Durations::settled(&[(1, 0.090), (2, 0.090), (3, 0.090)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(8),
                Durations::settled(&[(1, 0.100), (2, 0.100), (3, 0.100)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(16),
                Durations::settled(&[(1, 0.120), (2, 0.120), (3, 0.120)]),
            );
            state.rounds = 3;
        }
        let mut ctrl = DraftController::with_lookahead_tail(5, 7, load.clone()).with_verify_limit(15);

        // 1. No-match round: neural G=7 without graft verifies at most 7.
        let g = ctrl.generate(15, 64, true);
        assert_eq!(g, 7, "neural generation must stay bounded by neural ladder (7)");
        ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
        let neural_block: Vec<TokenId> = (1..=7).map(TokenId).collect();
        ctrl.drafted_with_graft(g, &neural_block, None, &[]);
        let v_no_graft = ctrl.verify(15);
        assert_eq!(v_no_graft, 7);
        ctrl.timed(TimedLaunch::Target, dur(100), 1, 1 + v_no_graft);
        let mut all_neural: Vec<TokenId> = (1..=7).map(TokenId).collect();
        all_neural.push(TokenId(50));
        ctrl.committed(&all_neural);

        // 2. Grafted match round: 7 neural + 8 PLD graft = 15 linear verify tokens
        //    at 0.00ms extra draft cost! Since V(16)=120ms vs V(8)=100ms,
        //    16 / 140ms = 114 tok/s >> 8 / 120ms = 67 tok/s -> verifies all 15!
        let g = ctrl.generate(15, 64, true);
        assert_eq!(g, 7);
        ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
        let graft: Vec<TokenId> = (101..=108).map(TokenId).collect();
        ctrl.drafted_with_graft(g, &neural_block, None, &graft);
        let v_grafted = ctrl.verify(15);
        assert_eq!(
            v_grafted, 15,
            "grafted spine should extend verify from 7 -> 15 at 0.00ms extra draft cost"
        );
        // `timed()` must record cleanly under pure(16) without panicking even though
        // `choice.generated == 7 < plan.verify == 15`.
        ctrl.timed(TimedLaunch::Target, dur(120), 1, 1 + v_grafted);
        assert!(
            ctrl.measured().pure_verify_seconds(16).is_some(),
            "grafted verify(16) must record under TargetTimingKey::pure(16)"
        );
        // Commit all 15 tokens + bonus.
        let mut committed = neural_block.clone();
        committed.extend_from_slice(&graft);
        committed.push(TokenId(999));
        ctrl.committed(&committed);

        // 3. Max-width cap: when `limit = 11`, verify is capped at 11.
        let g = ctrl.generate(11, 64, true);
        assert_eq!(g, 7);
        ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
        ctrl.drafted_with_graft(g, &neural_block, None, &graft);
        let v_capped = ctrl.verify(11);
        assert_eq!(v_capped, 11, "verify must respect caller limit cap");
        ctrl.timed(TimedLaunch::Target, dur(120), 1, 1 + v_capped);
        ctrl.committed(&committed[..12]);
    }

    #[test]
    fn leaf_graft_isolates_neural_vs_pld_acceptance_on_partial_accepts() {
        let load = Arc::new(DraftLoad::default());
        {
            let mut state = load.lock();
            let draft_key = (DraftRegimeId(None), 64, 1);
            let target_key = (TargetRegimeId(None), 64, 1);
            let drafts = state.draft_costs.entry(draft_key).or_default();
            drafts.insert(7, Durations::settled(&[(1, 0.020), (2, 0.020), (3, 0.020)]));
            let target = state.target_costs.entry(target_key).or_default();
            target.outcomes.insert(
                TargetTimingKey::pure(1),
                Durations::settled(&[(1, 0.080), (2, 0.080), (3, 0.080)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(8),
                Durations::settled(&[(1, 0.100), (2, 0.100), (3, 0.100)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(16),
                Durations::settled(&[(1, 0.110), (2, 0.110), (3, 0.110)]),
            );
            state.rounds = 3;
        }
        let mut ctrl = DraftController::new(7, load.clone()).with_verify_limit(15);
        let neural: Vec<TokenId> = (1..=7).map(TokenId).collect();
        let graft: Vec<TokenId> = (101..=105).map(TokenId).collect();

        // Case A: Partial accept INSIDE neural spine (tokens 1, 2, 3 match; token 4 fails).
        // PLD graft was never reached, so `pld_depths` must NOT be penalized!
        let g = ctrl.generate(15, 64, true);
        assert_eq!(g, 7);
        ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
        ctrl.drafted_with_graft(g, &neural, None, &graft);
        let v = ctrl.verify(15);
        ctrl.timed(TimedLaunch::Target, dur(110), 1, 1 + v);
        ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(999)]);
        assert!(
            ctrl.right()[3] < 0.5,
            "neural depth 4 must record rejection: {:?}",
            ctrl.right()
        );
        assert!(
            (ctrl.pld_right(5)[0] - 1.0).abs() < 1e-9,
            "unreached PLD graft must NOT be penalized when neural spine fails early: {:?}",
            ctrl.pld_right(5)
        );

        // Case B: Full accept of neural spine + partial accept INSIDE grafted tail
        // (graft[0], graft[1] match; graft[2] fails).
        // Neural depths 1..=7 must all score true; PLD depths 1..=2 true, 3..=5 false!
        let neural_before = ctrl.right();
        let g = ctrl.generate(15, 64, true);
        assert_eq!(g, 7);
        ctrl.timed(TimedLaunch::Draft, dur(20), 1, g);
        ctrl.drafted_with_graft(g, &neural, None, &graft);
        let v = ctrl.verify(15);
        ctrl.timed(TimedLaunch::Target, dur(110), 1, 1 + v);
        let mut partial_graft = neural.clone();
        partial_graft.extend_from_slice(&[TokenId(101), TokenId(102), TokenId(888)]);
        ctrl.committed(&partial_graft);

        let neural_after = ctrl.right();
        assert!(
            neural_after[6] > neural_before[6],
            "neural depth 7 must improve when full neural spine matches despite graft rejection: before={:?}, after={:?}",
            neural_before,
            neural_after
        );
        let pld_after = ctrl.pld_right(5);
        assert!(
            (pld_after[0] - 1.0).abs() < 1e-9 && (pld_after[1] - 1.0).abs() < 1e-9,
            "accepted graft depths 1..=2 must remain 1.0: {pld_after:?}"
        );
        assert!(
            pld_after[2] < 0.5 && pld_after[4] < 0.5,
            "rejected graft depths 3..=5 must drop: {pld_after:?}"
        );
    }

    /// Reproduces the `84d40c blk-1` absorbing-state defect:
    /// 1. Single cold unproven `r0` verify sample (`1.6778 s`, `len=1`) + `M=1`
    ///    (`0.1545 s`) with no `knee_probe` must NOT lock `generated=0` forever;
    ///    `wider_unsettled` probes `7`, verifies `7`, and recovers on warm `0.70 s`.
    /// 2. Post-resize regime with proven `M=1` (`0.1545 s`), zero wider samples,
    ///    and pessimistic uniform `StreamedVerifyPrior` (`prior(8)/prior(1) = 7.45`)
    ///    must probe `7` immediately instead of starving `LOOK_SHARE` for >4000 rounds.
    /// 3. Once a wider width is genuinely proven slow (`COST_SAMPLES = 3` samples at
    ///    `2.0 s`), probing stops cleanly (`generated == 0`).
    #[test]
    fn unproven_cold_r0_and_post_resize_prior_do_not_lock_out_drafting() {
        let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();

        // Scenario 1: Single cold r0 verify(8) spike (1.18 s, len=1, below the
        // 8x superlinear guard so it stays live) + proven M=1 (0.1545 s),
        // no verify_prior / no knee_probe.
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(None), 4096, 1);
                state
                    .draft_costs
                    .entry(draft_key)
                    .or_default()
                    .insert(7, Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]));
                let target = state.target_costs.entry(target_key).or_default();
                target
                    .outcomes
                    .insert(TargetTimingKey::pure(2), Durations::settled(&[(59, 0.350)]));
                target
                    .outcomes
                    .insert(TargetTimingKey::pure(4), Durations::settled(&[(60, 0.650)]));
                target
                    .outcomes
                    .insert(TargetTimingKey::pure(8), Durations::settled(&[(61, 1.180)]));
                target.outcomes.insert(
                    TargetTimingKey::pure(1),
                    Durations::settled(&[(62, 0.1545), (63, 0.1545), (64, 0.1545)]),
                );
                state.rounds = 64;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            // Seed partial acceptance (5 accepted, 6th rejected -> expected ~6.0)
            // so cold verify(8) = 1.18 s loses to M=1 (0.1545 s) under fastest,
            // while g=7 maximizes optimistic rate under V(k) >= V(1).
            ctrl.drafted(7, &tokens, None);
            ctrl.committed(&[
                TokenId(1),
                TokenId(2),
                TokenId(3),
                TokenId(4),
                TokenId(5),
                TokenId(999),
            ]);
            let g = ctrl.generate(7, 3868, true);
            assert_eq!(g, 7, "unproven cold r0 spike must NOT permanently lock out drafting");
            assert!(ctrl.choice().look, "unsettled wider probe must set look=true");
            ctrl.timed(TimedLaunch::Draft, dur(14), 1, g);
            ctrl.drafted(g, &tokens[..g], None);
            let v = ctrl.verify(7);
            assert_eq!(v, 7, "verify() must agree with generate()'s selected probe width");
            // Feed warm profitable verify(8) samples (0.50 s) until proven, then
            // verify sustained profitable drafting with probing ended (`look == false`).
            ctrl.timed(TimedLaunch::Target, dur(500), 1, 1 + v);
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(999)]);
            for step in 0..4 {
                let g_next = ctrl.generate(7, 3874 + step * 6, true);
                assert_eq!(g_next, 7, "sustained profitable drafting must stay at g=7 (step {step})");
                assert!(!ctrl.choice().look, "probing must end once warm drafting is profitable (step {step})");
                ctrl.timed(TimedLaunch::Draft, dur(14), 1, g_next);
                ctrl.drafted(g_next, &tokens, None);
                let v_next = ctrl.verify(7);
                assert_eq!(v_next, 7);
                ctrl.timed(TimedLaunch::Target, dur(500), 1, 1 + v_next);
                ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(999)]);
            }
        }

        // Scenario 2: Post-resize streamed regime with proven M=1 (0.1545 s), zero
        // wider samples, and pessimistic uniform prior (prior(8)/prior(1) = 7.45).
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                state.verify_prior = Some(StreamedVerifyPrior {
                    regime_epoch: 1,
                    verify_seconds: vec![0.100, 0.195, 0.290, 0.385, 0.480, 0.570, 0.660, 0.745],
                    ..Default::default()
                });
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(None), 4096, 1);
                state
                    .draft_costs
                    .entry(draft_key)
                    .or_default()
                    .insert(7, Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]));
                state
                    .target_costs
                    .entry(target_key)
                    .or_default()
                    .outcomes
                    .insert(
                        TargetTimingKey::pure(1),
                        Durations::settled(&[(62, 0.1545), (63, 0.1545), (64, 0.1545)]),
                    );
                state.rounds = 64;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            let g = ctrl.generate(7, 3868, true);
            assert_eq!(g, 7, "unmeasured wider width must be probed instead of starved by pessimistic prior");
            ctrl.timed(TimedLaunch::Draft, dur(14), 1, g);
            ctrl.drafted(g, &tokens, None);
            let v = ctrl.verify(7);
            assert_eq!(v, 7);
            ctrl.timed(TimedLaunch::Target, dur(700), 1, 1 + v);
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5), TokenId(999)]);
            // Live 0.70 s < anchored 1.15 s -> RoundCosts::verify trusts live immediately!
            let g_next = ctrl.generate(7, 3874, true);
            assert_eq!(g_next, 7, "one fast live probe must exit M=1 immediately");
        }

        // Scenario 3: Mixed-evidence discriminator (`limit = 1` with fresh proven
        // slow `pure(8)` from an earlier `limit = 7`, proven `plain`, and unproven
        // pessimistic `pure(2)`): unreachable `pure(8)` must NOT suppress probing
        // reachable width `1`.
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(None), 4096, 1);
                let drafts = state.draft_costs.entry(draft_key).or_default();
                drafts.insert(1, Durations::settled(&[(1, 0.010), (2, 0.010), (3, 0.010)]));
                let target = state.target_costs.entry(target_key).or_default();
                target.outcomes.insert(
                    TargetTimingKey::pure(1),
                    Durations::settled(&[(1, 0.1545), (2, 0.1545), (3, 0.1545)]),
                );
                // Fresh proven slow `pure(8)` from earlier `limit = 7` (unreachable at `limit = 1`).
                target.outcomes.insert(
                    TargetTimingKey::pure(8),
                    Durations::settled(&[(4, 2.000), (5, 2.000), (6, 2.000)]),
                );
                // Single unproven pessimistic `pure(2)` (len=1, loses to M=1).
                target
                    .outcomes
                    .insert(TargetTimingKey::pure(2), Durations::settled(&[(6, 0.350)]));
                state.rounds = 6;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            let g = ctrl.generate(1, 3868, true);
            assert_eq!(g, 1, "unreachable proven-slow pure(8) must NOT suppress probing reachable width 1");
            assert!(ctrl.choice().look);
            ctrl.timed(TimedLaunch::Draft, dur(10), 1, g);
            ctrl.drafted(g, &tokens[..1], None);
            let v = ctrl.verify(1);
            assert_eq!(v, 1, "verify() must honor explicit probe width 1");
            // Warm pure(2) at 0.20 s -> 2.0 / 0.210 = 9.52 tok/s > 6.47 tok/s -> recovers width 1!
            ctrl.timed(TimedLaunch::Target, dur(200), 1, 1 + v);
            ctrl.committed(&[TokenId(1), TokenId(999)]);
            let g_after = ctrl.generate(1, 3870, true);
            assert_eq!(g_after, 1, "reachable width 1 must stay active after warm recovery");
            assert!(!ctrl.choice().look);
        }

        // Scenario 3: Genuinely slow verify(8) (2.0 s for all COST_SAMPLES=3 samples)
        // must cleanly stop probing once proven.
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(None), 4096, 1);
                state
                    .draft_costs
                    .entry(draft_key)
                    .or_default()
                    .insert(7, Durations::settled(&[(1, 0.014), (2, 0.014), (3, 0.014)]));
                let target = state.target_costs.entry(target_key).or_default();
                target.outcomes.insert(
                    TargetTimingKey::pure(1),
                    Durations::settled(&[(1, 0.1545), (2, 0.1545), (3, 0.1545)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(2),
                    Durations::settled(&[(4, 0.500), (5, 0.500), (6, 0.500)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(4),
                    Durations::settled(&[(4, 1.000), (5, 1.000), (6, 1.000)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(8),
                    Durations::settled(&[(4, 2.000), (5, 2.000), (6, 2.000)]),
                );
                state.rounds = 6;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            for step in 0..20 {
                let g = ctrl.generate(7, 3868 + step, true);
                assert_eq!(g, 0, "proven-slow wider widths must stay at M=1 cleanly (step {step})");
                ctrl.timed(TimedLaunch::Target, dur(155), 1, 1);
                ctrl.committed(&[TokenId(999)]);
            }
        }
    }

    #[test]
    fn miss_normalized_verify_pricing_tracks_measured_miss_slope_and_avoids_rejected_tail() {
        // Reproduces M5 Pro `65a52b` b1 (round 65): `comp=1` `[133.8, 111.5] ms`,
        // `comp=2` `[136.5, 109.9, 146.0] ms`, `comp=6` `[297.0, 291.5, 271.6] ms`,
        // `comp=7` `[758.9, 394.3, 406.5] ms` (noisy spike!), `comp=8` `[464.7] ms`.
        // Even with an overly flat `StreamedVerifyPrior` (`verify_seconds` rising
        // only ~15 ms/row at the tail), Theil-Sen median slope (~47 ms/row)
        // captures the true live exposed-miss service cost per row and stops
        // verifying low-acceptance tail positions (`right[5..7] < 0.35`) instead
        // of burning +8.5 GB of SSD reads on rejected proposals.
        let load = Arc::new(DraftLoad::default());
        let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
        {
            let mut state = load.lock();
            state.verify_prior = Some(StreamedVerifyPrior {
                // Intentionally flat tail prior (would trick flat-ratio pooling into v=7).
                verify_seconds: vec![0.100, 0.140, 0.180, 0.215, 0.245, 0.270, 0.285, 0.295],
                ..Default::default()
            });
            let draft_key = (DraftRegimeId(None), 4096, 1);
            let target_key = (TargetRegimeId(Some(0)), 4096, 1);
            let drafts = state.draft_costs.entry(draft_key).or_default();
            for g in 1..=7 {
                let s = 0.0027 * g as f64;
                drafts.insert(g, Durations::settled(&[(1, s), (2, s), (3, s)]));
            }
            let target = state.target_costs.entry(target_key).or_default();
            target.outcomes.insert(
                TargetTimingKey::pure(1),
                Durations::settled(&[(10, 0.1338), (11, 0.1115)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(2),
                Durations::settled(&[(10, 0.1365), (11, 0.1099), (12, 0.1460)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(6),
                Durations::settled(&[(10, 0.2970), (11, 0.2915), (12, 0.2716)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(7),
                Durations::settled(&[(10, 0.7589), (11, 0.3943), (12, 0.4065)]),
            );
            target.outcomes.insert(
                TargetTimingKey::pure(8),
                Durations::settled(&[(12, 0.4647)]),
            );
            state.rounds = 12;
        }
        let mut ctrl = DraftController::new(7, load.clone());
        // Seed decaying tail acceptance matching `65a52b` b1: 3 accepted, 4th rejected.
        for _ in 0..4 {
            ctrl.drafted(7, &tokens, None);
            ctrl.committed(&[TokenId(1), TokenId(2), TokenId(3), TokenId(999)]);
        }
        ctrl.accepted_run = 0;
        let g = ctrl.generate(7, 4000, true);
        ctrl.drafted(g, &tokens[..g], None);
        let v = ctrl.verify(g);
        assert!(
            (2..=4).contains(&v),
            "measured ~47 ms/row miss slope must verify high-acceptance prefix (2..=4) and never over-propose rejected tail v=6..7 (got g={g}, v={v})"
        );
    }

    #[test]
    fn miss_normalized_verify_pricing_prevents_plain_decode_trap_and_respects_consistent_cliff() {
        let tokens: Vec<TokenId> = (1..=7).map(TokenId).collect();
        // Part 1 — Reproduces M4 Pro `126a3c` b0: noisy SSD variance across
        // `comp=1` `[121.7, 172.3, 218.8]`, `comp=4` `[574.1, 319.0, 626.5]`,
        // `comp=8` `[1330.0, 1137.4, 902.3]` must NOT trap decode at `ver=0/1`
        // when `StreamedVerifyPrior` shows wide drafting beats plain decode.
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                state.verify_prior = Some(StreamedVerifyPrior {
                    verify_seconds: vec![
                        0.180, // k=0 (1 row)
                        0.320, // k=1 (2 rows)
                        0.430, // k=2 (3 rows)
                        0.520, // k=3 (4 rows)
                        0.600, // k=4 (5 rows)
                        0.670, // k=5 (6 rows)
                        0.735, // k=6 (7 rows)
                        0.795, // k=7 (8 rows)
                    ],
                    ..Default::default()
                });
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(Some(0)), 4096, 1);
                let drafts = state.draft_costs.entry(draft_key).or_default();
                for g in 1..=7 {
                    let s = 0.0021 * g as f64;
                    drafts.insert(g, Durations::settled(&[(1, s), (2, s), (3, s)]));
                }
                let target = state.target_costs.entry(target_key).or_default();
                target.outcomes.insert(
                    TargetTimingKey::pure(1),
                    Durations::settled(&[(10, 0.1217), (11, 0.1723), (12, 0.2188)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(4),
                    Durations::settled(&[(10, 0.5741), (11, 0.3190), (12, 0.6265)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(8),
                    Durations::settled(&[(10, 1.3300), (11, 1.1374), (12, 0.9023)]),
                );
                state.rounds = 12;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            for _ in 0..4 {
                ctrl.drafted(7, &tokens, None);
                ctrl.committed(&[
                    TokenId(1),
                    TokenId(2),
                    TokenId(3),
                    TokenId(4),
                    TokenId(5),
                    TokenId(6),
                    TokenId(999),
                ]);
            }
            let g = ctrl.generate(7, 4000, true);
            assert!(
                g >= 3,
                "noisy SSD bursts on slow drive must not trap decode at ver=0/1 (got g={g})"
            );
        }

        // Part 2 — A *consistent* non-miss hardware cliff where EVERY sample at
        // `comp=8` is > 1.25x above the pooled curve (e.g. `[2.50, 2.60, 2.55] s`
        // vs pooled `~0.80 s`) MUST still override the pooled curve and avoid `comp=8`.
        {
            let load = Arc::new(DraftLoad::default());
            {
                let mut state = load.lock();
                state.verify_prior = Some(StreamedVerifyPrior {
                    verify_seconds: vec![
                        0.180, 0.320, 0.430, 0.520, 0.600, 0.670, 0.735, 0.795,
                    ],
                    ..Default::default()
                });
                let draft_key = (DraftRegimeId(None), 4096, 1);
                let target_key = (TargetRegimeId(Some(0)), 4096, 1);
                let drafts = state.draft_costs.entry(draft_key).or_default();
                for g in 1..=7 {
                    let s = 0.0021 * g as f64;
                    drafts.insert(g, Durations::settled(&[(1, s), (2, s), (3, s)]));
                }
                let target = state.target_costs.entry(target_key).or_default();
                target.outcomes.insert(
                    TargetTimingKey::pure(4),
                    Durations::settled(&[(10, 0.520), (11, 0.525), (12, 0.515)]),
                );
                target.outcomes.insert(
                    TargetTimingKey::pure(8),
                    Durations::settled(&[(10, 2.500), (11, 2.600), (12, 2.550)]),
                );
                state.rounds = 12;
            }
            let mut ctrl = DraftController::new(7, load.clone());
            for _ in 0..4 {
                ctrl.drafted(7, &tokens, None);
                ctrl.committed(&[
                    TokenId(1),
                    TokenId(2),
                    TokenId(3),
                    TokenId(4),
                    TokenId(5),
                    TokenId(6),
                    TokenId(999),
                ]);
            }
            ctrl.accepted_run = 0;
            let g = ctrl.generate(7, 4000, true);
            assert!(
                g < 7,
                "consistent hardware cliff at comp=8 (every sample >1.25x pooled) must avoid g=7 (got g={g})"
            );
        }
    }
}

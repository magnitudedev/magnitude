//! The form and depth of a streamed decode pass: the regime's pass.
//!
//! A pass at depth `k` runs its exact row and `k` guessed rows on the
//! sequence's chain of guesses, in one of two forms (§7.1). Each reads the
//! same experts per token it emits; they differ in what the guessed rows
//! compute and what the pass emits.
//!
//! - **Front rows** only name the next `k` tokens' experts ahead of need:
//!   each skips what its step does not hold, and is recomputed exact by a
//!   later pass, so the pass emits one token and takes
//!
//!   `T(k) = max(C(1 + k), max_i (U_i(k) + W_i(k))·t_i) + S(k)`
//!
//!   the GPU's pass beside every other term ([`PathTerm`], one each of
//!   [`crate::Terms::each_path`]: the drive's, and beside a host tier the
//!   link's, the CPU's and host memory's), and the stall of the misses
//!   nothing named in time ([`Regime::time`]).
//! - **Verify rows** wait for every expert their tokens route to, and are
//!   accepted wherever their guesses stand: the pass emits `1 + a(k)`
//!   tokens, `a(k) = Σ_{j≤k} Π_{i≤j} σ_i` of its rows' guesses standing,
//!   `σ_i` the stand rate of row `i` given the rows before it stood. It
//!   reads every expert its rows route to, `U_i(k)·t_i` a token emitted,
//!   none missed unnamed (no `S`: every row waits); `U` counts the reads of
//!   its rows past the first fall among them, so its own waste `W'_i(k)` is
//!   only the moves no row of it reads, its rows' lookahead hints' that
//!   nothing used. Its verdict decides the next pass's tokens, so
//!   no pass is queued behind it: the host's turn between it and the next
//!   pass, which drafts the next guesses, is time the GPU idles, `O`. A
//!   token takes ([`Regime::verify_time`])
//!
//!   `V(k) = (max(C(1 + k), max_i ((1 + a(k))·U_i(k) + W'_i(k))·t_i) + O) / (1 + a(k))`
//!
//! The pass is the form and depth that take least a token emitted
//! ([`Regime::selection`]), chosen afresh at every pass the host builds.
//!
//! - **U is the ranking's, replayed at every depth.** `U(k)` is the misses
//!   of the memory the GPU computes from a token emitted, where its ranking
//!   foresees `k` tokens ahead: the live placement's own shadows at each
//!   depth, fed the step's routes as they come, counting every measure in
//!   the tokens the steps emitted (`Reuse::shadows`). A front pass emits
//!   one token, so its `U` is its pass's; a verify pass's misses are
//!   `(1 + a(k))·U`. Naming
//!   ahead lowers U only by what it keeps placed; a move named early is a
//!   move still. Each such miss holds each term its measured seconds
//!   (`U_i·t_i = U·seconds_i`): the tiers below are placed by no foresight,
//!   so the share of the misses each path carries is the one measured.
//! - **W is the moves nothing used,** by the depth of the row whose name led
//!   them (an exact row's hints at 0): a fallen guess's routes and the
//!   lookahead hints of every row, measured, of each form apart ([`Waste`]):
//!   a front pass's front and exact rows', `W`, and a verify pass's verify
//!   rows' lookahead hints, `W'` (their routes are its own reads, in `U`).
//!   `W_i(k)` and `W'_i(k)` each sum the depths a depth-`k` pass runs,
//!   `0..=k`.
//! - **S is the stall of the misses nothing named in time.** At depth 0
//!   every miss is one; at depth `k ≥ 1` the previous pass's first front
//!   row named the step's experts, and its misses go unnamed where that
//!   row's guess fell, `1 − σ_1`. Each costs the stall a miss held a plain
//!   pass. One pass of lead suffices: a move takes far less than a pass,
//!   and where a path is saturated its own term binds, not S.
//! - **Depth 0 is one pass in either form,** the plain pass, which is
//!   queued behind its predecessor as a front pass is: it is priced as
//!   front. A verify pass runs as deep as the load verifies
//!   ([`Regime::accepts`]).
//!
//! Serving requires a fully observed comparison over the offered forms.
//! Missing observations are returned per depth. The extrapolation helpers
//! support counterfactual analyses and cannot establish a serving order.

use crate::{LiveObservation, NonNegativeF64, PathKind, PositiveF64, ReadLine, Terms, UnitRate};

/// One term besides the GPU's pass ([`crate::Terms::each_path`]): `seconds`,
/// what a miss of the memory the GPU computes from holds it (`t_i` times
/// the moves over it a miss makes); and `wasted`, a pass's seconds on it
/// of moves nothing used, by its form and the depth of the rows that led
/// them ([`Waste`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PathTerm {
    pub seconds: f64,
    pub wasted: Waste,
}

/// A pass's seconds on one term of moves nothing used, of each form (Exogenous E3/E4):
/// each depth carries an explicit [`LiveObservation<NonNegativeF64>`] whose
/// unobserved cold-start prior is `0.0` (optimistic exploration lower bound).
#[derive(Clone, Debug, PartialEq)]
pub struct Waste {
    pub front: Vec<LiveObservation<NonNegativeF64>>,
    pub verify: Vec<LiveObservation<NonNegativeF64>>,
}

impl Waste {
    /// Construct an unobserved waste table with explicit `0.0` exploration priors.
    pub fn unobserved(depths: usize) -> Self {
        let zero = LiveObservation::unobserved(NonNegativeF64::ZERO);
        Self { front: vec![zero; depths], verify: vec![zero; depths] }
    }
}

/// A depth's misses per token (`Regime::needed`):
/// - `Shadow(u)`: true-route shadow before the depth has executed (misses per
///   true row, excluding discarded verify rows). A verify pass of `1 + k` rows
///   reads `(1 + k) * u` experts (`((1 + k) / emitted) * u` per emitted token).
/// - `Executed(u)`: measured once the depth has executed (`Shadows::executed`),
///   which already divides all `1 + k` rows' misses by `emitted`, so a verify
///   pass reads `emitted * u` experts (`u` per emitted token).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Needed {
    Shadow(f64),
    Executed(f64),
}

impl Needed {
    /// The numeric misses per token.
    pub fn misses(self) -> f64 {
        match self {
            Self::Shadow(u) | Self::Executed(u) => u,
        }
    }
}

/// Each form's misses per token across depths (`Regime::needed`), mirroring
/// [`Waste`]: `front` (`Form::Front`) and `verify` (`Form::Verify`), each
/// holding either the shared unexecuted true-route shadow (`Needed::Shadow`)
/// or that form's own measured misses per emitted token (`Needed::Executed`).
#[derive(Clone, Debug, PartialEq)]
pub struct NeededByForm {
    pub front: Vec<Needed>,
    pub verify: Vec<Needed>,
}

impl NeededByForm {
    /// Both forms initialized with the same `needed` vector.
    pub fn both(needed: Vec<Needed>) -> Self {
        Self { front: needed.clone(), verify: needed }
    }
}

/// Policy for fresh-expert ratio / count beyond observed lag depths (Exogenous E3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FreshTail {
    /// No lag observations yet: independent uniform fresh ratio (`1.0`).
    IndependentUniform,
    /// Carry forward the last observed lag's value.
    CarryLastObserved(f64),
}

impl FreshTail {
    pub const fn factor(self) -> f64 {
        match self {
            Self::IndependentUniform => 1.0,
            Self::CarryLastObserved(v) => v,
        }
    }
}

/// Per-layer route-sharing statistics for pricing unexecuted verify passes
/// (`Needed::Shadow`): `layers` is the number of streamed routed layers (`L`),
/// and `fresh[j - 1]` is the mean fresh experts per layer introduced by lag
/// `j >= 1` relative to the preceding `j` tokens (Exogenous E3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VerifyRoutes {
    pub layers: usize,
    pub fresh: Vec<f64>,
}

/// Per-layer VRAM working-set geometry for streamed MoE verify passes.
///
/// All quantities are per target routed MoE layer (mean across target layers
/// when heterogeneous), normalized per sequence in a concurrent batch:
/// - `vram_slots`: live VRAM expert slots per layer (e.g. `~37` on DS4 5090-128g).
/// - `total_experts`: total routed experts per layer (e.g. `256` or `384`).
/// - `selected`: experts selected per token per layer (`top_k`, e.g. `8`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VramWorkingSet {
    pub vram_slots: f64,
    pub total_experts: f64,
    pub selected: f64,
}

/// Static bank VRAM residency mode for pricing verify passes (Knowable from `PlacementPlan`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BankVram {
    /// Whole layer fits resident in VRAM (no working-set eviction thrashing).
    WholeResident,
    /// Bounded VRAM working set (`vram_slots < total_experts`).
    Bounded(VramWorkingSet),
}

/// Exogenous E4 conditional stand-rate observation for one speculative depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StandObservation {
    /// Not yet observed at this depth: carry forward the shallowest observed
    /// conditional stand rate (or explicit optimistic cold-start prior `1.0`).
    UnobservedCarryPrior,
    /// Observed conditional stand rate in `[0.0, 1.0]`.
    Observed(UnitRate),
}

impl StandObservation {
    pub const fn as_observed(self) -> Option<UnitRate> {
        match self {
            Self::Observed(rate) => Some(rate),
            Self::UnobservedCarryPrior => None,
        }
    }
}

/// Exogenous E5 live exposed park stall per miss observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StallObservation {
    /// Not yet observed for this pass depth.
    Unobserved,
    /// Observed exposed park stall seconds per miss (`>= 0.0`).
    Observed(NonNegativeF64),
}

impl StallObservation {
    pub const fn as_observed(self) -> Option<NonNegativeF64> {
        match self {
            Self::Observed(s) => Some(s),
            Self::Unobserved => None,
        }
    }
}

/// Host turn overhead after a verify pass: `fixed` seconds per turn (reconciling
/// the verify pass and preparing the next launch) plus `per_step` seconds per
/// chained drafting step executed by the head transaction (`O(k) = fixed + k * per_step`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerifyOverhead {
    pub fixed: f64,
    pub per_step: f64,
}

impl VerifyOverhead {
    pub const ZERO: Self = Self { fixed: 0.0, per_step: 0.0 };

    /// Fixed-only overhead (`per_step = 0.0`).
    pub fn fixed(seconds: f64) -> Self {
        Self { fixed: seconds, per_step: 0.0 }
    }

    /// Overhead in seconds for a verify pass at depth `k`.
    pub fn at(self, k: usize) -> f64 {
        self.fixed + k as f64 * self.per_step
    }
}

/// What the pass is decided on, each a pass's mean over the latest
/// measured decode passes:
/// - `resident` and `verify_resident`: non-empty equal-length GPU compute prices
///   at every depth `k` (knowable hardware/launch facts).
/// - `stand`, `accepts`, `stall`, `front_stall`, `verify_stall`, `overhead`,
///   `paths[*].wasted`, `routes`: explicit Exogenous E3/E4/E5 live observations
///   with typed cold-start priors (never silent `.unwrap_or(0.0)` / `.unwrap_or(1.0)`).
#[derive(Clone, Debug, PartialEq)]
pub struct Regime {
    pub resident: Vec<f64>,
    pub verify_resident: Vec<f64>,
    pub needed: NeededByForm,
    pub stand: LiveObservation<UnitRate>,
    pub accepts: Vec<StandObservation>,
    pub stall: StallObservation,
    pub front_stall: Vec<StallObservation>,
    pub verify_stall: Vec<StallObservation>,
    pub overhead: LiveObservation<VerifyOverhead>,
    pub paths: Vec<PathTerm>,
    pub routes: VerifyRoutes,
}

/// The form and depth of a pass the host builds ([`Regime::selection`]): `k`
/// front rows, or `k` verify rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Form {
    Front(usize),
    Verify(usize),
}

impl Form {
    /// The guessed rows it runs beside its exact row.
    pub fn depth(self) -> usize {
        match self {
            Self::Front(depth) | Self::Verify(depth) => depth,
        }
    }
}

/// The missing observation is attached to the exact form and depth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegimeObligation {
    pub form: Form,
    pub missing: RegimeEvidence,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegimeEvidence {
    Compute,
    ExecutedMisses,
    ExposedStall,
    Acceptance,
    HostTurn,
    PathService(usize),
    PathWaste(usize),
    TokenTime,
    EqualCost(Form),
}

impl Regime {
    /// Validate that every exogenous observation required to price `form` is
    /// strictly observed (never allowing unobserved cold-start exploration
    /// priors to leak into final admitted selection prices).
    fn verify_form_evidence(
        &self,
        form: Form,
        check_prefixes: bool,
        pending: &mut Vec<RegimeObligation>,
    ) -> bool {
        use RegimeEvidence::*;
        let depths = self.resident.len();
        let nonnegative = |x: f64| x.is_finite() && x >= 0.;
        let k = form.depth();
        let verify = matches!(form, Form::Verify(_));
        let start = pending.len();
        let mut need = |missing| pending.push(RegimeObligation { form, missing });

        let compute = if verify { &self.verify_resident } else { &self.resident };
        if k >= depths || !compute.get(k).is_some_and(|&x| nonnegative(x) && x > 0.) {
            need(Compute);
        }
        let misses = if verify { &self.needed.verify } else { &self.needed.front };
        match misses.get(k) {
            Some(Needed::Executed(x)) if nonnegative(*x) => {
                if *x > 0. {
                    let stall = match form {
                        Form::Front(0) => self.stall,
                        Form::Front(i) => self
                            .front_stall
                            .get(i - 1)
                            .copied()
                            .unwrap_or(StallObservation::Unobserved),
                        Form::Verify(i) => self
                            .verify_stall
                            .get(i - 1)
                            .copied()
                            .unwrap_or(StallObservation::Unobserved),
                    };
                    if stall.as_observed().is_none() {
                        need(ExposedStall);
                    }
                    if self.paths.is_empty() {
                        need(PathService(0));
                    }
                }
            }
            _ => need(ExecutedMisses),
        }
        if verify {
            let acceptance_ok = if k == 0 || k > self.accepts.len() {
                false
            } else if check_prefixes {
                self.accepts[..k].iter().all(|a| a.as_observed().is_some())
            } else {
                self.accepts[k - 1].as_observed().is_some()
            };
            if !acceptance_ok {
                need(Acceptance);
            }
            if !self
                .overhead
                .as_observed()
                .is_some_and(|o| nonnegative(o.fixed) && nonnegative(o.per_step))
            {
                need(HostTurn);
            }
        }
        for (i, path) in self.paths.iter().enumerate() {
            if !nonnegative(path.seconds) {
                need(PathService(i));
            }
            let waste = if verify { &path.wasted.verify } else { &path.wasted.front };
            let waste_ok = if check_prefixes {
                waste.len() > k && waste[..=k].iter().all(LiveObservation::is_observed)
            } else {
                waste.get(k).is_some_and(LiveObservation::is_observed)
            };
            if !waste_ok {
                need(PathWaste(i));
            }
        }
        pending.len() == start
    }

    /// Rank the supplied executable offers only with matching observations.
    ///
    /// A shadow measures a different history and cannot settle this order.
    /// Pending evidence obligations and exact equal-cost ties are surfaced
    /// explicitly in `Err(Vec<RegimeObligation>)`, never collapsed or resolved
    /// with exploration bounds.
    pub fn selection(&self) -> Result<(usize, Form), Vec<RegimeObligation>> {
        use RegimeEvidence::*;
        let mut pending = Vec::new();
        let depths = self.resident.len();
        let forms = || {
            (0..depths.max(1))
                .map(Form::Front)
                .chain((1..=self.accepts.len()).map(Form::Verify))
        };
        for form in forms() {
            self.verify_form_evidence(form, false, &mut pending);
        }
        if !pending.is_empty() {
            return Err(pending);
        }

        // Single-pass, zero-allocation exact tie-preserving minimization over
        // positive finite `token_time(form)`.
        let mut front: Option<(f64, Form, Option<Form>)> = None;
        let mut all: Option<(f64, Form, Option<Form>)> = None;
        let consider = |best: &mut Option<(f64, Form, Option<Form>)>, form: Form, seconds: f64| {
            match best {
                Some((min_s, _, tied)) if seconds == *min_s => *tied = Some(form),
                Some((min_s, ..)) if seconds > *min_s => {}
                _ => *best = Some((seconds, form, None)),
            }
        };
        for form in forms() {
            let seconds = self.token_time(form);
            if !seconds.is_finite() || seconds <= 0. {
                pending.push(RegimeObligation { form, missing: TokenTime });
                continue;
            }
            if matches!(form, Form::Front(_)) {
                consider(&mut front, form, seconds);
            }
            consider(&mut all, form, seconds);
        }
        if !pending.is_empty() {
            return Err(pending);
        }

        let (_, front_first, front_tied) =
            front.expect("verified non-empty front cut has at least one priced form");
        if let Some(last) = front_tied {
            pending.push(RegimeObligation {
                form: last,
                missing: EqualCost(front_first),
            });
        }
        let (_, all_first, all_tied) =
            all.expect("verified non-empty host pass cut has at least one priced form");
        if let Some(last) = all_tied {
            let tie = RegimeObligation {
                form: last,
                missing: EqualCost(all_first),
            };
            if !pending.contains(&tie) {
                pending.push(tie);
            }
        }
        if pending.is_empty() {
            Ok((front_first.depth(), all_first))
        } else {
            Err(pending)
        }
    }

    /// The front rows a front pass wants: the depth whose pass takes least
    /// ([`Self::time`]), the shallowest of equals. A pass queued behind
    /// another is front, and runs it.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn depth(&self) -> usize {
        (0..self.resident.len()).fold(0, |best, k| if self.time(k) < self.time(best) { k } else { best })
    }

    /// The pass the host builds next: the form and depth whose pass takes
    /// least a token emitted ([`Self::token_time`]), the shallowest of
    /// equals, and front of equals at a depth. Verify passes range over the
    /// depths from 1 the launch may run and the load verifies.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn pass(&self) -> Form {
        let verifies = self.accepts.len().min(self.resident.len().saturating_sub(1));
        let forms = (0..self.resident.len()).flat_map(|k| std::iter::once(Form::Front(k)).chain((1..=verifies).contains(&k).then_some(Form::Verify(k))));
        forms.fold(Form::Front(0), |best, form| if self.token_time(form) < self.token_time(best) { form } else { best })
    }

    /// The time a token `form`'s pass emits takes: a front pass's whole
    /// time ([`Self::time`]), as it emits one; a verify pass's
    /// ([`Self::verify_time`]).
    pub fn token_time(&self, form: Form) -> f64 {
        match form {
            Form::Front(k) => self.time(k),
            Form::Verify(k) => self.verify_time(k),
        }
    }

    /// Exposed park stall seconds per miss for a front pass at depth `k`:
    /// - At `k == 0` (plain decode): observed `self.stall`, or explicit `0.0`
    ///   exploration bound before a plain pass is measured.
    /// - At `k >= 1`: deepest observed front depth in `1..=k`, else shallowest
    ///   observed deeper front depth in `(k + 1)..`, else optimistic prior
    ///   `(1.0 - self.stand.copied().get()) * plain_stall`.
    fn front_stall_per_miss(&self, k: usize) -> f64 {
        let plain_stall_exploration_bound = match self.stall {
            StallObservation::Observed(s) => s.get(),
            StallObservation::Unobserved => 0.0,
        };
        if k == 0 {
            return plain_stall_exploration_bound;
        }
        let end = k.min(self.front_stall.len());
        if let Some(measured) = self.front_stall[..end].iter().rev().find_map(|s| s.as_observed()) {
            return measured.get();
        }
        if let Some(deeper) = self.front_stall[end..].iter().find_map(|s| s.as_observed()) {
            return deeper.get();
        }
        (1. - self.stand.copied().get()) * plain_stall_exploration_bound
    }

    /// Exposed park stall seconds per miss for a verify pass at depth `k >= 1`:
    /// deepest observed verify depth in `1..=k`, else shallowest observed deeper
    /// verify depth, else explicit `0.0` exploration bound before any verify
    /// depth is observed.
    fn verify_stall_per_miss(&self, k: usize) -> f64 {
        if k == 0 {
            return match self.stall {
                StallObservation::Observed(s) => s.get(),
                StallObservation::Unobserved => 0.0,
            };
        }
        let end = k.min(self.verify_stall.len());
        if let Some(measured) = self.verify_stall[..end].iter().rev().find_map(|s| s.as_observed()) {
            return measured.get();
        }
        if let Some(deeper) = self.verify_stall[end..].iter().find_map(|s| s.as_observed()) {
            return deeper.get();
        }
        0.0
    }

    /// Resident GPU compute seconds for a verify pass at depth `k`.
    /// `verify_resident.len() == resident.len()` is enforced by [`Self::priced`].
    fn verify_compute(&self, k: usize) -> f64 {
        self.verify_resident[k]
    }

    /// `T(k)`: the time of a front pass at depth `k`.
    pub fn time(&self, k: usize) -> f64 {
        let depths = self.priced(k);
        let needed = self.needed.front[k].misses();
        let exposed = needed * self.front_stall_per_miss(k);
        let paths = self.paths.iter().map(|path| path.time(needed, k, depths));
        paths.fold(self.resident[k] + exposed, f64::max)
    }

    /// Exact row plus the joint survival of each prefix of conditional
    /// acceptances. Missing observations leave demand unresolved.
    pub fn emitted_for(k: usize, accepts: &[StandObservation]) -> Option<f64> {
        let mut standing = 1.;
        let mut total = 1.;
        for &row in accepts.get(..k)? {
            standing *= row.as_observed()?.get();
            total += standing;
        }
        Some(total)
    }

    /// Expected tokens emitted by a verify pass at depth `k ≥ 1`: its exact
    /// row's, and each row's whose guess stands with every guess before it.
    /// [`StandObservation::UnobservedCarryPrior`] carries forward the last
    /// observed shallower conditional stand rate (explicit cold-start prior
    /// [`UnitRate::ONE`] before any depth is observed).
    fn verify_emitted(&self, k: usize) -> f64 {
        assert!(
            (1..=self.accepts.len()).contains(&k),
            "a regime prices verify rows at a depth its load verifies: {k} of {self:?}"
        );
        if let Some(emitted) = Self::emitted_for(k, &self.accepts) {
            return emitted;
        }
        1. + self.accepts[..k]
            .iter()
            .scan((1., UnitRate::ONE.get()), |(standing, bound), &accepts| {
                let row = match accepts {
                    StandObservation::Observed(rate) => {
                        let measured = rate.get();
                        *bound = measured;
                        measured
                    }
                    StandObservation::UnobservedCarryPrior => *bound,
                };
                *standing *= row;
                Some(*standing)
            })
            .sum::<f64>()
    }

    /// The target verify pass duration at depth `k ≥ 1` (`max(C(1 + k), read)`),
    /// without host turn `overhead` or dividing by `emitted`.
    pub fn verify_pass_time(&self, k: usize) -> f64 {
        self.verify_pass_time_in_vram(k, BankVram::WholeResident)
    }

    /// The target verify pass duration at depth `k ≥ 1` (`max(C(1 + k), read)`),
    /// accounting for VRAM working-set thrashing under [`BankVram`].
    pub fn verify_pass_time_in_vram(&self, k: usize, vram: BankVram) -> f64 {
        self.verify_pass_and_emitted_in_vram(k, vram).0
    }

    /// Prior target-launch durations for plain decode (`index 0`) and
    /// `1 + k`-row verify passes (`index k` for `1..=max_k`).
    pub fn verify_prior(&self, max_k: usize) -> Vec<f64> {
        self.verify_prior_in_vram(max_k, BankVram::WholeResident)
    }

    /// Prior target-launch durations for plain decode (`index 0`) and
    /// `1 + k`-row verify passes (`index k` for `1..=max_k`), accounting for
    /// VRAM working-set thrashing under [`BankVram`].
    pub fn verify_prior_in_vram(&self, max_k: usize, vram: BankVram) -> Vec<f64> {
        let mut prior = Vec::with_capacity(1 + max_k);
        prior.push(self.time(0));
        for k in 1..=max_k {
            prior.push(self.verify_pass_time_in_vram(k, vram));
        }
        prior
    }

    /// Exposed path I/O seconds for plain decode (`k == 0`) or a `1 + k`-row
    /// verify pass (`k >= 1`), without taking `max` with resident compute.
    /// Returns `0.0` when `self.paths` is empty (resident / whole bank).
    pub fn verify_io_seconds(&self, k: usize) -> f64 {
        self.verify_io_seconds_in_vram(k, BankVram::WholeResident)
    }

    /// Exposed path I/O seconds for plain decode (`k == 0`) or a `1 + k`-row
    /// verify pass (`k >= 1`), accounting for VRAM working-set thrashing under
    /// [`BankVram`]. Returns `0.0` when `self.paths` is empty.
    pub fn verify_io_seconds_in_vram(&self, k: usize, vram: BankVram) -> f64 {
        let depths = self.priced(k);
        if k == 0 {
            let needed = self.needed.front[0].misses();
            return self
                .paths
                .iter()
                .map(|path| path.time(needed, 0, depths))
                .fold(0., f64::max);
        }
        let emitted = self.verify_emitted(k);
        let pass_misses = match self.needed.verify[k] {
            Needed::Shadow(u) => self.shadow_verify_misses_in_vram(u, k, vram),
            Needed::Executed(u) => emitted * u,
        };
        self.paths
            .iter()
            .map(|path| path.read(pass_misses, depths) + sum(&path.wasted.verify[..=k]))
            .fold(0., f64::max)
    }

    fn front_step_overlap(&self) -> f64 {
        assert!(!self.resident.is_empty(), "invariant violated: Regime::resident must be non-empty");
        let max_path_secs = self
            .paths
            .iter()
            .map(|path| path.seconds)
            .fold(0.0, f64::max)
            .max(0.0);
        let plain_per_miss = match self.stall {
            StallObservation::Observed(s) => s.get(),
            StallObservation::Unobserved => max_path_secs,
        };
        let c_step = self.resident[0].max(0.0);
        let needed_0 = self.needed.front[0].misses().max(0.0);
        let d_wire = needed_0 * max_path_secs;
        let idle_drive = (c_step - d_wire).max(0.0);
        if max_path_secs > 0.0 {
            idle_drive * (plain_per_miss / max_path_secs).min(1.0)
        } else {
            idle_drive
        }
    }

    pub fn front_stall_saved_by_row(&self, max_front: usize) -> Vec<f64> {
        if max_front == 0 || self.paths.is_empty() || self.needed.front.is_empty() {
            return Vec::new();
        }
        let needed_0 = self.needed.front[0].misses().max(0.0);
        let max_path_secs = self
            .paths
            .iter()
            .map(|path| path.seconds)
            .fold(0.0, f64::max)
            .max(0.0);
        let plain_per_miss = match self.stall {
            StallObservation::Observed(s) => s.get(),
            StallObservation::Unobserved => max_path_secs,
        };
        let step_overlap = self.front_step_overlap();
        let fresh_ratios: Vec<f64> = match self.routes.fresh.first().copied().filter(|&f0| f0 > 0.0) {
            Some(f0) => self
                .routes
                .fresh
                .iter()
                .map(|&fm| (fm / f0).clamp(0.0, 1.0))
                .collect(),
            None => Vec::new(),
        };
        let deepest_measured = self
            .front_stall
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, s)| s.as_observed().map(|_| i + 1));

        let Some(deepest) = deepest_measured else {
            let total_exposed = needed_0 * plain_per_miss;
            return pipeline_front_stall_saved(total_exposed, step_overlap, &fresh_ratios, max_front);
        };

        let tail = match fresh_ratios.last() {
            Some(&last) => FreshTail::CarryLastObserved(last),
            None => FreshTail::IndependentUniform,
        };
        let mut prev_exposed = plain_per_miss;
        let mut out = Vec::with_capacity(max_front);
        for d in 1..=max_front {
            let stall_saved = if d <= deepest {
                let cur_exposed = self.front_stall_per_miss(d).clamp(0.0, prev_exposed);
                let delta = needed_0 * (prev_exposed - cur_exposed).max(0.0);
                prev_exposed = cur_exposed;
                delta
            } else {
                let m = d - 1;
                let ratio = match fresh_ratios.get(m) {
                    Some(&r) => r,
                    None => tail.factor(),
                }
                .clamp(0.0, 1.0);
                let remaining_secs = needed_0 * prev_exposed;
                let delta = remaining_secs.min(step_overlap * ratio).max(0.0);
                prev_exposed = if needed_0 > 0.0 {
                    ((remaining_secs - delta) / needed_0).max(0.0)
                } else {
                    0.0
                };
                delta
            };
            let u_prev = self.needed.front.get(d - 1).map_or(needed_0, |n| n.misses());
            let u_cur = self.needed.front.get(d).map_or(u_prev, |n| n.misses());
            let placement_saved = (u_prev - u_cur).max(0.0) * max_path_secs;
            out.push(stall_saved + placement_saved);
        }
        out
    }

    /// Expected stall seconds saved by the first trailing front row (`m = 0`)
    /// whose guess stands, derived from [`Self::front_stall_saved_by_row`].
    /// Returns `0.0` when resident.
    pub fn front_stall_saved_per_row(&self) -> f64 {
        match self.front_stall_saved_by_row(1).first() {
            Some(&saved) => saved,
            None => 0.0,
        }
    }

    /// Cumulative branch survival `S_d = Π_{i=1..=d} σ_i` at 1-based `depth`,
    /// using observed `accepts` (falling back to observed `stand` at depth 1
    /// and carrying forward the last observed conditional rate, with explicit
    /// cold-start prior [`UnitRate::ONE`]).
    fn cumulative_stand(&self, depth: usize) -> f64 {
        let mut standing = 1.0f64;
        let mut bound = UnitRate::ONE.get();
        for idx in 0..depth {
            let observed = self
                .accepts
                .get(idx)
                .copied()
                .and_then(StandObservation::as_observed)
                .or_else(|| if idx == 0 { self.stand.as_observed().copied() } else { None });
            let row = match observed {
                Some(rate) => {
                    let r = rate.get();
                    bound = r;
                    r
                }
                None => bound,
            };
            standing *= row;
        }
        standing
    }

    /// Expected wasted path seconds of one trailing front row at `depth >= 1`
    /// whose guess falls: uses observed `PathTerm::wasted.front[depth]`, or the
    /// explicit cold-start wire-window bound `(1 - S_depth) * min(needed_0 * path.seconds, step_overlap)`
    /// when unobserved. Returns `0.0` when resident.
    pub fn front_waste_per_row(&self, depth: usize) -> f64 {
        if self.paths.is_empty() || self.needed.front.is_empty() {
            return 0.0;
        }
        let needed_0 = self.needed.front[0].misses();
        let fall_prob = (1.0 - self.cumulative_stand(depth)).clamp(0.0, 1.0);
        let step_overlap = self.front_step_overlap();
        self.paths
            .iter()
            .map(|path| match path.wasted.front.get(depth).and_then(LiveObservation::as_observed) {
                Some(observed) => observed.get(),
                None => {
                    let full = needed_0 * path.seconds;
                    let issued = if step_overlap > 0.0 { full.min(step_overlap) } else { full };
                    fall_prob * issued
                }
            })
            .fold(0.0, f64::max)
    }

    /// Expected distinct experts touched per target layer by a `1 + k`-row
    /// verify pass. Returns `None` when route-sharing stats are absent.
    pub fn distinct_experts_per_layer(&self, k: usize, selected: f64, total_experts: f64) -> Option<f64> {
        let &f1 = self.routes.fresh.first()?;
        if self.routes.layers == 0 || f1 <= 0.0 || total_experts <= 0.0 {
            return None;
        }
        let tail = FreshTail::CarryLastObserved(*self.routes.fresh.last().expect("non-empty"));
        let fresh_sum: f64 = (1..=k)
            .map(|j| match self.routes.fresh.get(j - 1) {
                Some(&v) => v,
                None => tail.factor(),
            })
            .sum();
        let d0 = selected.max(f1);
        Some((d0 + fresh_sum).min(total_experts))
    }

    fn two_step_working_set(&self, u: f64, k: usize, vram: VramWorkingSet) -> Option<(f64, f64, f64)> {
        let &f1 = self.routes.fresh.first()?;
        if self.routes.layers == 0 || f1 <= 0.0 || vram.total_experts <= 0.0 {
            return None;
        }
        let layers = self.routes.layers as f64;
        let u_l = u / layers;
        let p_miss = (u_l / f1).min(1.0);
        let tail = FreshTail::CarryLastObserved(*self.routes.fresh.last().expect("non-empty"));
        let fresh_sum: f64 = (1..=k)
            .map(|j| match self.routes.fresh.get(j - 1) {
                Some(&v) => v,
                None => tail.factor(),
            })
            .sum();
        let m_base = u_l + fresh_sum * p_miss;
        let distinct = (vram.selected.max(f1) + fresh_sum).min(vram.total_experts);
        Some((distinct, m_base, distinct + m_base))
    }

    /// Largest per-sequence row count `1 + k` (`k in 0..=max_k`) whose
    /// two-step active working set fits in per-layer VRAM without evicting
    /// the preceding step's experts (`W_2(k) = D(k) + M_base(k) <= vram.vram_slots`),
    /// using the exact same two-step boundary as [`Self::shadow_verify_misses_in_vram`].
    ///
    /// Returns `None` when VRAM holds the whole layer (`vram_slots >= total_experts`),
    /// when route-sharing stats are absent, or when even the widest priced
    /// verify pass (`1 + max_k` rows) fits in VRAM without two-step thrashing.
    pub fn vram_knee_rows(&self, max_k: usize, vram: VramWorkingSet) -> Option<usize> {
        if vram.vram_slots <= 0.0 || vram.total_experts <= vram.vram_slots {
            return None;
        }
        let fallback_u = self.needed.front.first().map_or(0.0, |n| n.misses());
        let u_at = |k: usize| {
            self.needed
                .verify
                .get(k)
                .map_or(fallback_u, |n| n.misses())
        };
        let (_, _, widest_w2) = self.two_step_working_set(u_at(max_k), max_k, vram)?;
        if widest_w2 <= vram.vram_slots {
            return None;
        }
        let mut best_k = 0usize;
        for k in 0..=max_k {
            if let Some((_, _, w2)) = self.two_step_working_set(u_at(k), k, vram) {
                if w2 <= vram.vram_slots {
                    best_k = k;
                } else {
                    break;
                }
            }
        }
        Some(1 + best_k)
    }

    /// Total distinct misses across all `1 + k` rows of an unexecuted verify
    /// pass whose single-token shadow misses are `u`.
    ///
    /// With `L = routes.layers` streamed layers and `fresh[j - 1]` the mean
    /// fresh experts per layer at lag `j >= 1`, row 0 incurs `u_l = u / L`
    /// misses and each subsequent row `j in 1..=k` adds
    /// `fresh_at(j) * (u_l / fresh_at(1)).min(1.0)` distinct misses (carrying
    /// forward the last measured `fresh` for lags past `fresh.len()`).
    /// Degrades cleanly to `(1 + k) * u` when `layers == 0`, `fresh` is empty,
    /// or `fresh[0] <= 0.0`.
    pub fn shadow_verify_misses(&self, u: f64, k: usize) -> f64 {
        self.shadow_verify_misses_in_vram(u, k, BankVram::WholeResident)
    }

    pub fn shadow_verify_misses_in_vram(&self, u: f64, k: usize, vram: BankVram) -> f64 {
        let Some(&f1) = self.routes.fresh.first() else {
            return (1 + k) as f64 * u;
        };
        if self.routes.layers == 0 || f1 <= 0.0 {
            return (1 + k) as f64 * u;
        }
        let layers = self.routes.layers as f64;
        let u_l = u / layers;
        let p_miss = (u_l / f1).min(1.0);
        let tail = FreshTail::CarryLastObserved(*self.routes.fresh.last().expect("non-empty"));
        let fresh_sum: f64 = (1..=k)
            .map(|j| match self.routes.fresh.get(j - 1) {
                Some(&v) => v,
                None => tail.factor(),
            })
            .sum();
        let m_base = u_l + fresh_sum * p_miss;
        let BankVram::Bounded(v) = vram else {
            return layers * m_base;
        };
        if v.vram_slots <= 0.0 || v.total_experts <= v.vram_slots {
            return layers * m_base;
        }
        let Some((distinct, m_base, two_step)) = self.two_step_working_set(u, k, v) else {
            return layers * m_base;
        };
        if two_step <= v.vram_slots || distinct <= 0.0 {
            return layers * m_base;
        }
        let phi = ((two_step - v.vram_slots) / distinct).min(1.0);
        let p_cold = (1.0 - v.vram_slots / v.total_experts).clamp(0.0, 1.0);
        let m_cold = distinct * p_cold;
        let m_thrash = m_base + phi * (m_cold - m_base).max(0.0);
        let capacity_floor = (distinct - v.vram_slots).max(0.0);
        layers * m_thrash.max(capacity_floor).min(distinct)
    }

    fn verify_pass_and_emitted(&self, k: usize) -> (f64, f64) {
        self.verify_pass_and_emitted_in_vram(k, BankVram::WholeResident)
    }

    fn verify_pass_and_emitted_in_vram(&self, k: usize, vram: BankVram) -> (f64, f64) {
        let depths = self.priced(k);
        let emitted = self.verify_emitted(k);
        let pass_misses = match self.needed.verify[k] {
            Needed::Shadow(u) => self.shadow_verify_misses_in_vram(u, k, vram),
            Needed::Executed(u) => emitted * u,
        };
        let exposed = pass_misses * self.verify_stall_per_miss(k);
        let read = self
            .paths
            .iter()
            .map(|path| path.read(pass_misses, depths) + sum(&path.wasted.verify[..=k]))
            .fold(0., f64::max);
        ((self.verify_compute(k) + exposed).max(read), emitted)
    }

    /// `V(k)`: the time a token of a verify pass at depth `k ≥ 1` takes,
    /// its pass's plus depth-scaled host turn overhead over the tokens it emits.
    pub fn verify_time(&self, k: usize) -> f64 {
        let overhead = self.overhead.copied();
        assert!(
            overhead.fixed >= 0. && overhead.per_step >= 0.,
            "a regime prices verify rows with non-negative overhead: {k} of {self:?}"
        );
        let (pass, emitted) = self.verify_pass_and_emitted(k);
        (pass + overhead.at(k)) / emitted
    }

    /// The decode form's depths, once `k` is checked among those the
    /// launch may run and every figure is checked a rate or a time.
    fn priced(&self, k: usize) -> usize {
        let depths = self.needed.front.len();
        assert!(
            !self.resident.is_empty()
                && self.verify_resident.len() == self.resident.len()
                && self.needed.verify.len() > self.accepts.len()
                && k < self.resident.len()
                && self.resident.len() <= depths
                && self.accepts.len() < depths
                && self.front_stall.len() < depths
                && self.verify_stall.len() < depths,
            "a regime prices depth {k} among those its launch may run: {self:?}"
        );
        depths
    }
}

pub fn pipeline_front_stall_saved(
    remaining_exposed: f64,
    step_overlap: f64,
    fresh_ratios: &[f64],
    max_front: usize,
) -> Vec<f64> {
    if !remaining_exposed.is_finite()
        || remaining_exposed <= 0.0
        || !step_overlap.is_finite()
        || step_overlap < 0.0
        || max_front == 0
    {
        return Vec::new();
    }
    let tail = match fresh_ratios.last() {
        Some(&last) => FreshTail::CarryLastObserved(last),
        None => FreshTail::IndependentUniform,
    };
    let mut remaining = remaining_exposed;
    let mut out = Vec::with_capacity(max_front);
    for m in 0..max_front {
        let ratio = match fresh_ratios.get(m) {
            Some(&r) => r,
            None => tail.factor(),
        }
        .clamp(0.0, 1.0);
        let saved = remaining.min(step_overlap * ratio).max(0.0);
        remaining = (remaining - saved).max(0.0);
        out.push(saved);
    }
    out
}

impl PathTerm {
    /// `(U(k) + W(k))·t` on this term, at `needed` misses a token at depth
    /// `k`, of a decode form `depths` deep: a front pass's, which emits one.
    fn time(&self, needed: f64, k: usize, depths: usize) -> f64 {
        self.read(needed, depths) + sum(&self.wasted.front[..=k])
    }

    /// `U·t` on this term, at `needed` misses a token emitted, of a decode
    /// form `depths` deep.
    fn read(&self, needed: f64, depths: usize) -> f64 {
        assert!(self.wasted.front.len() >= depths && self.seconds >= 0., "a term priced at every depth: {self:?}");
        needed * self.seconds
    }
}

/// Waste's seconds over depths using each observation's value (observed or explicit prior).
fn sum(wasted: &[LiveObservation<NonNegativeF64>]) -> f64 {
    wasted.iter().map(|w| w.copied().get()).sum()
}

/// A speculative read may be ranked only with the relevant service facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadObligation {
    Transfer,
    HostMemory,
    Demand,
    Probability,
}

#[derive(Clone, Copy)]
struct ReadCost {
    demand: f64,
    benefit: f64,
    service: f64,
}

impl ReadCost {
    fn saving(self, probability: f64) -> Result<Seconds, ReadObligation> {
        if !(0. ..=1.).contains(&probability) {
            return Err(ReadObligation::Probability);
        }
        Ok(Seconds::new(probability * self.benefit - self.service))
    }
}

/// Static host memory topology for pricing DDR contention on `PathKind::Drive` landings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostMemoryDomain {
    /// Unified memory (Apple Silicon, DGX Spark): no separate discrete host DDR bus.
    Unified,
    /// Discrete host DDR bus with calibrated per-byte transfer time (`1 / B_host > 0`).
    DiscreteDdr { secs_per_byte: PositiveF64 },
}

/// Exogenous E5 live exposed demand-miss park stall observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DemandStall {
    /// Neither live nor plain demand-miss park stall has been observed yet.
    Unobserved,
    /// Plain-decode exposed stall per miss (fallback when current pass has 100% prefetch hit rate).
    PlainObserved(NonNegativeF64),
    /// Live demand-miss exposed park stall per miss on the active pass.
    LiveObserved(NonNegativeF64),
}

impl DemandStall {
    /// Observed stall in seconds if either live or plain stall was observed.
    pub const fn observed_seconds(self) -> Option<f64> {
        match self {
            Self::LiveObserved(s) | Self::PlainObserved(s) => Some(s.get()),
            Self::Unobserved => None,
        }
    }

    /// Whether a strictly positive live demand stall is actively observed.
    pub const fn has_live_exposed_stall(self) -> bool {
        match self {
            Self::LiveObserved(s) => s.get() > 0.0,
            Self::PlainObserved(_) | Self::Unobserved => false,
        }
    }
}

/// Explicit fallback policy when [`PathAdmission::layer_stall`] is queried
/// while [`DemandStall::Unobserved`], preventing silent `0.0` free pricing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnobservedStallPolicy {
    /// Price unobserved demand misses at the calibrated path's unpipelined wire time `λ + b / P_peak`.
    WireTime(Bytes),
    /// Explicit caller-supplied stall prior per miss.
    ExplicitPrior(Seconds),
}

/// The single owner of speculative transfer admission and demand-miss stall
/// pricing across any streaming path (`PathKind::Drive` for NVMe -> RAM and
/// `PathKind::Link` for RAM / peer -> VRAM).
///
/// Hardware path `line` ([`ReadLine`]) and static [`HostMemoryDomain`] are
/// non-optional calibrated facts; live exposed park stall ([`DemandStall`]) is
/// an explicit Exogenous E5 observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathAdmission {
    pub path: PathKind,
    pub terms: Terms,
    /// Calibrated hardware path transfer line (`ReadLine`, non-optional).
    pub line: ReadLine,
    /// Exogenous E5 live exposed demand-miss park stall observation.
    pub stall: DemandStall,
    /// Static host memory domain (Unified vs Discrete DDR with calibrated `1 / B_host`).
    pub host_memory: HostMemoryDomain,
}

/// Backward-compatible alias for [`PathAdmission`].
pub type ReadAdmission = PathAdmission;

impl PathAdmission {
    /// Construct a Drive-path (`NVMe -> RAM`) admission pricer from calibrated hardware facts.
    pub fn drive(terms: Terms, line: ReadLine, stall: DemandStall, host_memory: HostMemoryDomain) -> Self {
        Self { path: PathKind::Drive, terms, line, stall, host_memory }
    }

    /// Construct a Link-path (`RAM / peer -> VRAM`) admission pricer from calibrated hardware facts.
    pub fn link(terms: Terms, line: ReadLine, stall: DemandStall, host_memory: HostMemoryDomain) -> Self {
        Self { path: PathKind::Link, terms, line, stall, host_memory }
    }

    /// Host DDR transfer time `bytes / B_host` (`0.0` on [`HostMemoryDomain::Unified`]).
    pub fn host_memory_seconds(&self, bytes: u64) -> f64 {
        match self.host_memory {
            HostMemoryDomain::Unified => 0.0,
            HostMemoryDomain::DiscreteDdr { secs_per_byte } => bytes as f64 * secs_per_byte.get(),
        }
    }

    /// Pipelined marginal bandwidth time `t_bw = b / P_peak` for `bytes`.
    pub fn transfer_seconds(&self, bytes: u64) -> f64 {
        self.line.transfer_seconds(bytes as f64)
    }

    /// Whether this path (via its own transport domain or a shared physical
    /// contention domain such as Host DDR5) is the binding resource.
    pub fn binds(&self) -> bool {
        self.terms.binds_path(self.path)
    }

    /// Whether the shared `ContentionDomain::HostMemory` (DDR5) is itself a
    /// binding resource (`terms.time() > 0.0 && terms.memory >= terms.time()`).
    pub fn host_memory_binds(&self) -> bool {
        let peak = self.terms.time();
        peak > 0.0 && self.terms.memory >= peak
    }

    /// Whether the `PathKind::Drive` transport itself (NVMe / storage) is the
    /// binding resource (`terms.time() > 0.0 && terms.drive >= terms.time()`).
    pub fn drive_binds(&self) -> bool {
        let peak = self.terms.time();
        peak > 0.0 && self.terms.drive >= peak
    }

    /// Whether exposed synchronous demand misses on this path are actively
    /// parking decode steps (`LiveObserved(s > 0)`), even when pipelined
    /// `terms.drive < terms.compute`.
    pub fn has_exposed_stall(&self) -> bool {
        self.stall.has_live_exposed_stall()
    }

    /// Remaining idle overlap window across `rem_layers` of `layers` when this
    /// path has genuine compute slack.
    pub fn shared_idle_window(&self, rem_layers: usize, layers: usize) -> f64 {
        if self.binds() || layers == 0 {
            0.0
        } else {
            (rem_layers as f64 / layers as f64) * self.slack_seconds()
        }
    }

    /// Per-step idle path slack `(T - path_term).max(0.0)`.
    pub fn slack_seconds(&self) -> f64 {
        (self.terms.time() - self.terms.path_term(self.path)).max(0.0)
    }

    /// Per-layer idle path slack `((T - path_term).max(0.0)) / L`.
    pub fn layer_idle(&self, layers: usize) -> f64 {
        if layers == 0 {
            0.0
        } else {
            self.slack_seconds() / layers as f64
        }
    }

    /// Maximum speculative prefetch bytes per step that fit inside the idle
    /// path slack without pushing `(U + W) * t_bw` past `T = terms.time()`.
    pub fn prefetch_byte_budget(&self) -> u64 {
        let slack = self.slack_seconds();
        if slack <= 0.0 {
            return 0;
        }
        let secs_per_byte = self.line.seconds_per_byte();
        if secs_per_byte <= 0.0 {
            return 0;
        }
        let bytes = (slack / secs_per_byte).floor();
        if bytes.is_finite() && bytes > 0.0 {
            bytes.min(u64::MAX as f64) as u64
        } else {
            0
        }
    }
}

/// Typed byte count crossing the speculative-read admission boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bytes(pub u64);

impl Bytes {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Typed duration (or signed critical-path saving) in seconds crossing the
/// speculative-read admission boundary. Inner value is private so callers
/// cannot bypass finiteness / non-negativity constructors.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Seconds(f64);

impl Seconds {
    pub const ZERO: Self = Self(0.0);

    #[inline]
    pub fn new(seconds: f64) -> Self {
        assert!(seconds.is_finite(), "seconds must be finite, got {seconds}");
        Self(seconds)
    }

    #[inline]
    pub fn non_negative(seconds: f64) -> Self {
        assert!(
            seconds.is_finite() && seconds >= 0.0,
            "seconds must be finite and non-negative, got {seconds}"
        );
        Self(seconds)
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn is_positive(self) -> bool {
        self.0 > 0.0
    }
}

/// Typed throughput in bytes per second. Inner value is private and guaranteed
/// finite and strictly positive by [`Self::new`].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct BytesPerSecond(f64);

impl BytesPerSecond {
    #[inline]
    pub fn new(bps: f64) -> Option<Self> {
        (bps.is_finite() && bps > 0.0).then_some(Self(bps))
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn to_seconds_per_byte(self) -> SecondsPerByte {
        SecondsPerByte(1.0 / self.0)
    }
}

/// Typed marginal wire time in seconds per byte (`1 / BytesPerSecond`). Inner
/// value is private and guaranteed finite and non-negative by [`Self::new`].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct SecondsPerByte(f64);

impl SecondsPerByte {
    #[inline]
    pub fn new(spb: f64) -> Option<Self> {
        (spb.is_finite() && spb >= 0.0).then_some(Self(spb))
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn for_bytes(self, bytes: Bytes) -> Seconds {
        Seconds::non_negative(bytes.0 as f64 * self.0)
    }
}

/// Executor-owned snapshot of a streaming path's remaining idle window and
/// already-queued mandatory + speculative wire service.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathQueueSnapshot {
    /// Remaining idle window on the path (e.g. `DraftWindow` or measured
    /// inter-layer compute gap when no active demand reads occupy the path).
    pub idle_window: Seconds,
    /// Total remaining wire service of ALL unfinished inbound reads on the
    /// path (both active mandatory demand and already-issued speculative reads,
    /// each counted once).
    pub queued_service: Seconds,
}

impl PathQueueSnapshot {
    #[inline]
    pub fn new(idle_window: Seconds, queued_service: Seconds) -> Self {
        assert!(idle_window.0 >= 0.0 && queued_service.0 >= 0.0);
        Self { idle_window, queued_service }
    }

    /// Remaining free slack after all already-queued mandatory and speculative
    /// service drains (`(idle_window - queued_service).max(0.0)`).
    #[inline]
    pub fn free_slack(&self) -> Seconds {
        Seconds((self.idle_window.0 - self.queued_service.0).max(0.0))
    }

    /// Consume `service` seconds of newly-admitted speculative wire time.
    #[inline]
    pub fn consume(&mut self, service: Seconds) {
        assert!(service.0.is_finite() && service.0 >= 0.0);
        self.queued_service = Seconds(self.queued_service.0 + service.0);
    }
}

/// Expected critical-path stall saved by avoiding one demand miss of
/// `bytes`: live `demand_stall`, falling back to `plain_stall` (so 100%
/// prefetch hit rate never collapses to `break_even == 1.0`), then to the
/// unpipelined path transfer time `λ + b / P_peak`.
impl PathAdmission {
    /// Whether `PathKind::Drive` exceeds GPU compute (`drive >= compute`) with
    /// live exposed per-layer demand stalls (`LiveObserved(s > 0)`), even when
    /// another transport dominates the step so `self.binds()` is false.
    pub fn drive_exceeds_compute(&self) -> bool {
        self.path == PathKind::Drive
            && self.terms.drive > 0.0
            && self.terms.drive >= self.terms.compute
            && self.stall.has_live_exposed_stall()
    }

    /// Unhidden critical-path service in seconds incurred by issuing a
    /// speculative transfer of `bytes` given `free_slack`.
    pub fn unhidden_service_seconds(&self, bytes: Bytes, free_slack: Seconds) -> Result<Seconds, ReadObligation> {
        if bytes.0 == 0 {
            return Ok(Seconds::ZERO);
        }
        if self.line.seconds_per_byte() <= 0.0 {
            return Err(ReadObligation::Transfer);
        }
        let slack = free_slack.0;
        let transfer = self.line.transfer_seconds(bytes.0 as f64);
        let path = (transfer - slack).max(0.);
        let memory = if self.path == PathKind::Drive && self.host_memory_binds() {
            match self.host_memory {
                HostMemoryDomain::DiscreteDdr { secs_per_byte } => secs_per_byte.get() * bytes.0 as f64,
                HostMemoryDomain::Unified => return Err(ReadObligation::HostMemory),
            }
        } else {
            0.
        };
        Ok(Seconds::non_negative(path.max(memory)))
    }

    /// Expected critical-path stall saved by avoiding one demand miss of
    /// `bytes`: observed live or plain stall, else the calibrated path's
    /// unpipelined wire time `λ + b / P_peak`.
    pub fn effective_stall(&self, bytes: Bytes) -> Seconds {
        match self.stall.observed_seconds() {
            Some(observed) => Seconds::non_negative(observed),
            None => Seconds::non_negative(self.line.seconds(bytes.0)),
        }
    }

    fn read_cost(&self, bytes: Bytes, free_slack: Seconds) -> Result<ReadCost, ReadObligation> {
        let service = self.unhidden_service_seconds(bytes, free_slack)?.0;
        // An isolated read cannot establish the exposed stall of a pipeline.
        let demand = self
            .stall
            .observed_seconds()
            .filter(|&s| s.is_finite() && s > 0.)
            .ok_or(ReadObligation::Demand)?;
        let benefit = if !self.binds() && self.drive_exceeds_compute() {
            demand + service
        } else {
            demand
        };
        Ok(ReadCost { demand, benefit, service })
    }

    /// Expected seconds saved relative to waiting for demand.
    pub fn expected_saving_seconds(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> Result<Seconds, ReadObligation> {
        self.read_cost(bytes, free_slack)?.saving(p)
    }

    /// Expected saving in equivalent demand misses.
    pub fn expected_saving_uses(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> Result<f64, ReadObligation> {
        let cost = self.read_cost(bytes, free_slack)?;
        Ok(cost.saving(p)?.0 / cost.demand)
    }

    /// No threshold is offered for an unpriced or never profitable transfer.
    pub fn break_even(&self, bytes: Bytes, free_slack: Seconds) -> Option<f64> {
        let cost = self.read_cost(bytes, free_slack).ok()?;
        (cost.service <= cost.benefit).then(|| cost.service / cost.benefit)
    }

    /// Admit a speculative transfer iff `p >= break_even`.
    pub fn admits(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> bool {
        if !(0. ..=1.).contains(&p) {
            return false;
        }
        let Some(be) = self.break_even(bytes, free_slack) else {
            return false;
        };
        p >= be
    }

    /// One-shot latency `λ` of this path's calibrated [`ReadLine`].
    pub fn latency_seconds(&self) -> Seconds {
        Seconds::non_negative(self.line.latency_seconds())
    }

    /// Critical-path stall of `reads` demand misses fetched together at a
    /// layer. When [`DemandStall::Unobserved`], applies the explicit
    /// `on_unobserved` policy ([`UnobservedStallPolicy`]) rather than silently
    /// pricing unobserved demand misses as `0.0`.
    ///
    /// # Panics
    /// Where `reads` is non-finite or negative.
    pub fn layer_stall(&self, reads: f64, on_unobserved: UnobservedStallPolicy) -> Seconds {
        assert!(reads.is_finite() && reads >= 0.0, "layer_stall reads must be finite and non-negative, got {reads}");
        let per_miss = match self.stall.observed_seconds() {
            Some(observed) => observed,
            None => match on_unobserved {
                UnobservedStallPolicy::WireTime(bytes) => self.line.seconds(bytes.0),
                UnobservedStallPolicy::ExplicitPrior(prior) => prior.as_f64(),
            },
        };
        Seconds::non_negative(reads * per_miss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code's measured pass (multi-front-cost.md §3): C(1..8).
    const CODE: [f64; 8] = [0.0334, 0.0356, 0.0375, 0.0396, 0.0419, 0.0445, 0.0475, 0.0508];

    fn obs_nn(v: f64) -> LiveObservation<NonNegativeF64> {
        LiveObservation::observed(NonNegativeF64::new(v).unwrap())
    }

    fn unobs_nn() -> LiveObservation<NonNegativeF64> {
        LiveObservation::unobserved(NonNegativeF64::ZERO)
    }

    fn obs_stand(v: f64) -> StandObservation {
        StandObservation::Observed(UnitRate::new(v).unwrap())
    }

    fn obs_stall(v: f64) -> StallObservation {
        StallObservation::Observed(NonNegativeF64::new(v).unwrap())
    }

    fn live_stall(v: f64) -> DemandStall {
        DemandStall::LiveObserved(NonNegativeF64::new(v).unwrap())
    }

    fn plain_stall(v: f64) -> DemandStall {
        DemandStall::PlainObserved(NonNegativeF64::new(v).unwrap())
    }

    fn path(seconds: f64, unused: impl Fn(usize) -> Option<f64>) -> PathTerm {
        PathTerm {
            seconds,
            wasted: Waste {
                front: (0..8)
                    .map(|depth| match unused(depth) {
                        Some(moves) => obs_nn(moves * seconds),
                        None => unobs_nn(),
                    })
                    .collect(),
                verify: vec![unobs_nn(); 8],
            },
        }
    }

    fn regime(needed: impl Fn(usize) -> f64, stand: Option<f64>, paths: Vec<PathTerm>) -> Regime {
        Regime {
            resident: CODE.to_vec(),
            verify_resident: CODE.to_vec(),
            needed: NeededByForm::both((0..8).map(|k| Needed::Executed(needed(k))).collect()),
            stand: match stand {
                Some(s) => LiveObservation::observed(UnitRate::new(s).unwrap()),
                None => LiveObservation::unobserved(UnitRate::ONE),
            },
            accepts: vec![StandObservation::UnobservedCarryPrior; 7],
            stall: StallObservation::Unobserved,
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
            paths,
            routes: VerifyRoutes::default(),
        }
    }

    #[test]
    fn regime_evidence_covers_only_executable_depths_and_never_borrows_prices() {
        assert_eq!(Regime::emitted_for(2, &[obs_stand(0.5), obs_stand(0.5)]), Some(1.75));
        assert_eq!(Regime::emitted_for(2, &[StandObservation::UnobservedCarryPrior, obs_stand(0.5)]), None);
        assert!(UnitRate::new(f64::NAN).is_none());
        let mut r = regime(|_| 0., None, vec![]);
        r.accepts = vec![obs_stand(1.)];
        r.needed.verify.truncate(2);
        r.overhead = LiveObservation::observed(VerifyOverhead::fixed(0.));
        assert_eq!(r.selection(), Ok((0, Form::Verify(1))));
        r.accepts[0] = StandObservation::UnobservedCarryPrior;
        assert_eq!(r.selection(), Err(vec![RegimeObligation {
            form: Form::Verify(1), missing: RegimeEvidence::Acceptance,
        }]));
        r.accepts[0] = obs_stand(1.);
        r.needed.front[5] = Needed::Shadow(0.);
        assert_eq!(r.selection(), Err(vec![RegimeObligation {
            form: Form::Front(5), missing: RegimeEvidence::ExecutedMisses,
        }]));
        r.needed.front[5] = Needed::Executed(0.);
        r.resident[5] = r.resident[0];
        assert!(matches!(r.selection(), Err(missing) if missing[0].missing
            == RegimeEvidence::EqualCost(Form::Front(0))));
    }

    /// A drive-bound decode (245 misses of 1 ms a step plain, the ranking
    /// keeping 4 more placed at each depth it foresees) whose rows waste
    /// little runs every front row the decode form holds.
    #[test]
    fn a_drive_bound_decode_whose_names_keep_experts_placed_runs_every_row() {
        let drive = path(1e-3, |_| Some(0.5));
        assert_eq!(regime(|k| 245. - 4. * k as f64, Some(0.997), vec![drive]).depth(), 7);
    }

    /// A GPU-bound decode (1.5 ms of moves against a 33 ms pass) runs no
    /// row, however its guesses stand and before any is judged.
    #[test]
    fn a_gpu_bound_decode_runs_no_row() {
        for stand in [Some(0.95), Some(0.3), None] {
            assert_eq!(regime(|_| 1.5, stand, vec![path(1e-3, |_| None)]).depth(), 0, "at {stand:?}");
        }
    }

    /// Rows whose names waste more moves than they keep placed stop the
    /// depth: on code's measured run (245.3 moves plain, 214.6 at seven,
    /// 115.5 unused a token, about 16 a depth, the hints' 15.5% precision),
    /// each row saves about 4.4 moves and wastes 16, so the pass runs none;
    /// where the falls' and hints' waste starts only past depth two, it
    /// runs two.
    #[test]
    fn waste_past_what_a_row_keeps_placed_stops_the_depth() {
        let needed = |k: usize| 245.3 - (245.3 - 214.6) * k as f64 / 7.;
        let code = path(1e-3, |depth| Some(if depth == 0 { 3.5 } else { 16. }));
        assert_eq!(regime(needed, Some(0.997), vec![code]).depth(), 0);
        let late = regime(needed, Some(0.997), vec![path(1e-3, |depth| Some(if depth <= 2 { 0. } else { 16. }))]);
        assert_eq!(late.depth(), 2, "{:?}", (0..8).map(|k| late.time(k)).collect::<Vec<_>>());
    }

    /// A discrete host's terms, the drive's to host memory and the link's
    /// to the device, each a miss's share of its seconds: the busiest
    /// decides. Bound by the link (1 ms a miss, against the drive's 0.2 ms,
    /// a tenth of the misses reaching it at 2 ms), the depth is priced as a
    /// unified drive's would be; bound by the drive (1.5 ms a miss, its
    /// rows past two wasting 8 reads each), the drive's waste stops the
    /// depth at two whatever the link's.
    #[test]
    fn a_discrete_host_prices_the_depth_on_its_busiest_term() {
        let needed = |k: usize| 150. - 4. * k as f64;
        let link = path(1e-3, |_| Some(0.5));
        let linked = regime(needed, Some(0.997), vec![path(0.2e-3, |_| Some(1.)), link.clone()]);
        let alone = regime(needed, Some(0.997), vec![link]);
        assert_eq!(linked.depth(), 7);
        assert_eq!((0..8).map(|k| linked.time(k)).collect::<Vec<_>>(), (0..8).map(|k| alone.time(k)).collect::<Vec<_>>(), "the drive never binds");
        let drive = path(1.5e-3, |depth| Some(if depth <= 2 { 0. } else { 8. }));
        let driven = regime(|k| 100. - 2. * k as f64, Some(0.997), vec![drive, path(0.3e-3, |_| Some(1.))]);
        assert_eq!(driven.depth(), 2, "{:?}", (0..8).map(|k| driven.time(k)).collect::<Vec<_>>());
    }

    /// Naming in time pays where the GPU binds: 30 misses of 1 ms a step
    /// under a 33.4 ms pass, each unnamed miss stalling 0.5 ms, cost the
    /// plain pass 15 ms of stall; one row whose guess stands 0.9 leaves a
    /// tenth of them unnamed (1.5 ms) for 2.2 ms more of pass, so the pass
    /// runs one row; a guess standing 0.1 leaves 13.5 ms of stall, and it
    /// runs none. No plain pass measured, no stall is priced, and it runs
    /// none, the one pass that measures it.
    #[test]
    fn misses_named_in_time_pay_against_the_rows_they_cost() {
        let stalled = |stand: f64, stall: StallObservation| Regime { stall, ..regime(|_| 30., Some(stand), vec![path(1e-3, |_| Some(0.))]) }.depth();
        assert_eq!((stalled(0.9, obs_stall(0.5e-3)), stalled(0.1, obs_stall(0.5e-3))), (1, 0));
        assert_eq!(stalled(0.9, StallObservation::Unobserved), 0);
    }

    /// A depth no pass ran is priced at its bound: its waste as none and
    /// its stands as standing, so a drive-bound decode whose ranking keeps
    /// more placed deeper tries it; its measured waste then prices it.
    #[test]
    fn an_unmeasured_depth_is_priced_at_its_bound() {
        let needed = |k: usize| 245. - 4. * k as f64;
        assert_eq!(regime(needed, None, vec![path(1e-3, |depth| (depth <= 1).then_some(0.5))]).depth(), 7);
        assert_eq!(regime(needed, Some(0.997), vec![path(1e-3, |depth| Some(if depth <= 1 { 0.5 } else { 16. }))]).depth(), 1);
    }

    fn verifying(regime: Regime, accepts: Option<f64>, overhead: Option<f64>) -> Regime {
        Regime {
            accepts: vec![
                match accepts {
                    Some(a) => obs_stand(a),
                    None => StandObservation::UnobservedCarryPrior,
                };
                7
            ],
            overhead: match overhead {
                Some(o) => LiveObservation::observed(VerifyOverhead::fixed(o)),
                None => LiveObservation::unobserved(VerifyOverhead::ZERO),
            },
            ..regime
        }
    }

    #[test]
    fn a_compute_bound_decode_whose_guesses_stand_verifies_at_depth() {
        let prose = verifying(regime(|_| 1.3, Some(0.8), vec![path(1e-3, |_| Some(0.))]), Some(0.8), Some(5e-3));
        assert_eq!(prose.depth(), 0);
        assert_eq!(prose.pass(), Form::Verify(6), "{:?}", (1..8).map(|k| prose.verify_time(k)).collect::<Vec<_>>());
        assert!((prose.verify_time(6) - (0.0475 + 5e-3) / (1. + (1..=6).map(|j| 0.8f64.powi(j)).sum::<f64>())).abs() < 1e-12);
        let three = Regime { accepts: vec![obs_stand(0.8); 3], ..prose.clone() };
        assert_eq!(three.pass(), Form::Verify(3));
    }

    /// A drive-bound decode (245 misses of 1 ms a step plain, the ranking
    /// keeping 4 more placed at each depth it foresees, its names wasting
    /// nothing) reads as much a token in either form, however its verify
    /// rows stand: its verify pass pays the host turn beside, so it runs
    /// every front row.
    #[test]
    fn a_drive_bound_decode_fronts() {
        for accepts in [Some(0.95), Some(0.5)] {
            let drive = verifying(regime(|k| 245. - 4. * k as f64, Some(0.997), vec![path(1e-3, |_| Some(0.))]), accepts, Some(2e-3));
            assert_eq!(drive.pass(), Form::Front(7), "at {accepts:?}");
            assert!((1..8).all(|k| drive.verify_time(k) > drive.time(7)), "at {accepts:?}");
        }
    }

    /// A drive-bound decode (245 misses of 1 ms a step plain, the ranking
    /// keeping 4 more placed at each depth it foresees) whose front rows
    /// waste 16 moves a depth fronts nothing, 245 ms a token. Its verify
    /// rows, standing 0.5 each, read as much a token less what the ranking
    /// keeps placed: before their waste is measured seven emit 1.99 tokens
    /// at 217 ms of reads each and a 2 ms turn, 218 ms a token, and it
    /// verifies seven. Measured, its rows' lookahead hints that nothing
    /// used, 16 moves a depth, cost more than that saves (seven: 274 ms a
    /// token; one: 253), and it runs the plain pass.
    #[test]
    fn a_drive_bound_decode_whose_verify_rows_fall_early_fronts_once_their_waste_is_measured() {
        let wasting = |verify: Option<f64>| {
            let mut drive = path(1e-3, |depth| Some(if depth == 0 { 0. } else { 16. }));
            drive.wasted.verify = (0..8)
                .map(|depth| match verify.filter(|_| depth > 0) {
                    Some(moves) => obs_nn(moves * 1e-3),
                    None => unobs_nn(),
                })
                .collect();
            verifying(regime(|k| 245. - 4. * k as f64, Some(0.997), vec![drive]), Some(0.5), Some(2e-3))
        };
        let unmeasured = wasting(None);
        assert_eq!(unmeasured.pass(), Form::Verify(7), "{:?}", (1..8).map(|k| unmeasured.verify_time(k)).collect::<Vec<_>>());
        assert!((unmeasured.verify_time(7) - (0.217 + 2e-3 / (2. - 0.5f64.powi(7)))).abs() < 1e-12);
        let measured = wasting(Some(16.));
        assert_eq!(measured.pass(), Form::Front(0), "{:?}", (1..8).map(|k| measured.verify_time(k)).collect::<Vec<_>>());
        assert!((measured.verify_time(7) - (0.217 + (0.112 + 2e-3) / (2. - 0.5f64.powi(7)))).abs() < 1e-12);
    }

    /// A host turn longer than what the verify rows' tokens save leaves the
    /// compute-bound decode plain: 100 ms beside the pass, against 33.4 ms
    /// for a plain pass's token, is 37 ms a token at best.
    #[test]
    fn a_long_host_turn_fronts() {
        let prose = verifying(regime(|_| 1.3, Some(0.8), vec![path(1e-3, |_| Some(0.))]), Some(0.8), Some(0.1));
        assert_eq!(prose.pass(), Form::Front(0));
        assert!((1..8).all(|k| prose.verify_time(k) > prose.time(0)));
    }

    /// Before any verify row is judged or turn timed, a compute-bound
    /// decode prices its verify rows at their bound, every guess standing
    /// and no turn: it tries the deepest verify pass, whose passes measure
    /// them. Equal times take the shallower and the front form: a regime
    /// pricing every pass alike runs a plain pass.
    #[test]
    fn unjudged_verify_rows_are_priced_at_their_bound_and_ties_front() {
        let prose = verifying(regime(|_| 1.3, None, vec![path(1e-3, |_| None)]), None, None);
        assert_eq!(prose.pass(), Form::Verify(7));
        assert!((prose.verify_time(7) - 0.0508 / 8.).abs() < 1e-15);
        let flat = Regime {
            resident: vec![0.04; 8],
            verify_resident: vec![0.04; 8],
            ..verifying(regime(|_| 40., Some(1.), vec![path(1e-3, |_| Some(0.))]), Some(0.), Some(0.))
        };
        assert_eq!(flat.pass(), Form::Front(0), "{:?}", (1..8).map(|k| flat.verify_time(k)).collect::<Vec<_>>());
    }

    #[test]
    fn unmeasured_deeper_verify_rows_carry_forward_last_measured_acceptance() {
        let partial = Regime {
            accepts: vec![
                obs_stand(0.8),
                obs_stand(0.5),
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
            ],
            ..verifying(regime(|_| 1.3, Some(0.8), vec![path(1e-3, |_| Some(0.))]), None, Some(5e-3))
        };
        let emitted = 1. + 0.8 + 0.4 + 0.2 + 0.1;
        assert!((partial.verify_time(4) - (CODE[4] + 5e-3) / emitted).abs() < 1e-12);
    }

    #[test]
    fn unexecuted_shadow_prices_all_verify_rows_while_executed_does_not_double_count() {
        let mut needed = vec![Needed::Shadow(108.); 8];
        needed[0] = Needed::Executed(120.);
        needed[1] = Needed::Executed(108.);
        let mut accepts = vec![StandObservation::UnobservedCarryPrior; 7];
        accepts[0] = obs_stand(0.875);
        let reg = Regime {
            resident: vec![0.05; 8],
            verify_resident: vec![0.05; 8],
            needed: NeededByForm::both(needed),
            stand: LiveObservation::observed(UnitRate::new(0.875).unwrap()),
            accepts,
            stall: obs_stall(1e-3),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.022)),
            paths: vec![PathTerm {
                seconds: 1e-3,
                wasted: Waste {
                    front: vec![obs_nn(0.03); 8],
                    verify: vec![obs_nn(0.), obs_nn(0.003), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn()],
                },
            }],
            routes: VerifyRoutes::default(),
        };
        let emitted_7: f64 = 1. + (1..=7).map(|j| 0.875f64.powi(j)).sum::<f64>();
        let expected_v7 = (8. * 108. * 1e-3 + 0.003 + 0.022) / emitted_7;
        assert!((reg.verify_time(7) - expected_v7).abs() < 1e-12);
        let expected_v1 = (1.875 * 108. * 1e-3 + 0.003 + 0.022) / 1.875;
        assert!((reg.verify_time(1) - expected_v1).abs() < 1e-12);
        assert!(reg.verify_time(7) > reg.verify_time(1));
        assert_eq!(reg.pass(), Form::Verify(1));
    }

    #[test]
    fn verify_misses_do_not_overwrite_front_misses() {
        let mut front = vec![Needed::Shadow(75.); 8];
        front[0] = Needed::Executed(94.);
        front[1] = Needed::Executed(64.);
        let mut verify = vec![Needed::Shadow(75.); 8];
        verify[0] = Needed::Executed(94.);
        verify[1] = Needed::Executed(94.);
        let mut accepts = vec![StandObservation::UnobservedCarryPrior; 7];
        accepts[0] = obs_stand(0.65);
        let reg = Regime {
            resident: vec![0.05; 8],
            verify_resident: vec![0.05; 8],
            needed: NeededByForm { front, verify },
            stand: LiveObservation::observed(UnitRate::new(0.97).unwrap()),
            accepts,
            stall: obs_stall(1e-3),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.0173)),
            paths: vec![PathTerm {
                seconds: 1.02e-3,
                wasted: Waste {
                    front: vec![obs_nn(0.0024), obs_nn(0.015), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn()],
                    verify: vec![obs_nn(0.0024), obs_nn(0.0035), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn()],
                },
            }],
            routes: VerifyRoutes::default(),
        };
        assert!(reg.time(1) < reg.verify_time(1), "front(1) {} must beat verify(1) {}", reg.time(1), reg.verify_time(1));
        assert_eq!(reg.pass(), Form::Front(1));
    }

    #[test]
    fn verify_pass_time_matches_verify_time_without_overhead_or_emitted_division() {
        let mut needed = vec![Needed::Shadow(80.); 8];
        needed[0] = Needed::Executed(90.);
        needed[1] = Needed::Executed(85.);
        let accepts = vec![
            obs_stand(0.8),
            obs_stand(0.5),
            StandObservation::UnobservedCarryPrior,
            StandObservation::UnobservedCarryPrior,
            StandObservation::UnobservedCarryPrior,
            StandObservation::UnobservedCarryPrior,
            StandObservation::UnobservedCarryPrior,
        ];
        let reg = Regime {
            resident: CODE.to_vec(),
            verify_resident: CODE.to_vec(),
            needed: NeededByForm::both(needed),
            stand: LiveObservation::observed(UnitRate::new(0.8).unwrap()),
            accepts,
            stall: obs_stall(1e-3),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.012)),
            paths: vec![PathTerm {
                seconds: 1e-3,
                wasted: Waste {
                    front: vec![obs_nn(0.002); 8],
                    verify: vec![obs_nn(0.), obs_nn(0.004), obs_nn(0.003), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn()],
                },
            }],
            routes: VerifyRoutes::default(),
        };
        for k in 1..=7 {
            let emitted = reg.verify_emitted(k);
            let pass = reg.verify_pass_time(k);
            let expected = (pass + 0.012) / emitted;
            assert!(
                (reg.verify_time(k) - expected).abs() < 1e-12,
                "k={k}: verify_time {} vs (verify_pass_time {pass} + overhead) / emitted {emitted}",
                reg.verify_time(k)
            );
        }
        // `verify_prior(7)` matches `[time(0), verify_pass_time(1), ..., verify_pass_time(7)]`.
        let prior = reg.verify_prior(7);
        assert_eq!(prior.len(), 8);
        assert!((prior[0] - reg.time(0)).abs() < 1e-15);
        for (k, &prior_k) in prior.iter().enumerate().skip(1) {
            assert!((prior_k - reg.verify_pass_time(k)).abs() < 1e-15);
        }
        // Compute-bound regime: verify_pass_time(k) == resident[k].
        let compute = verifying(regime(|_| 1.3, Some(0.8), vec![path(1e-3, |_| Some(0.))]), Some(0.8), Some(5e-3));
        for (k, &code_k) in CODE.iter().enumerate().skip(1) {
            assert!((compute.verify_pass_time(k) - code_k).abs() < 1e-12);
        }
    }

    /// `shadow_verify_misses` deduplicates shared experts across verify rows
    /// via `VerifyRoutes` on prose, code, and thrashing (`u_l >= fresh[0]`),
    /// and degrades cleanly to `(1 + k) * u` when `routes` is empty or `layers == 0`.
    #[test]
    fn shadow_verify_misses_deduplicates_prose_code_thrashing_and_empty_fallback() {
        let with_routes = |routes: VerifyRoutes| Regime {
            routes,
            ..regime(|_| 0., Some(0.9), vec![path(1e-3, |_| Some(0.))])
        };

        // 1. Prose: L = 48, fresh = [3.10, 1.73, 1.33, 1.07, 0.91, 0.80, 0.71], u = 1.9.
        let prose_fresh = vec![3.10, 1.73, 1.33, 1.07, 0.91, 0.80, 0.71];
        let prose = with_routes(VerifyRoutes { layers: 48, fresh: prose_fresh.clone() });
        let u_prose = 1.9;
        let u_l = u_prose / 48.0;
        let p_miss = u_l / 3.10;
        // k = 1: row 0 (u_l) + row 1 (3.10 * u_l / 3.10 = u_l) = 2 * u.
        assert!((prose.shadow_verify_misses(u_prose, 1) - 2.0 * u_prose).abs() < 1e-12);
        // k = 4: strictly less than 5 * u_prose because fresh decays sharply on prose.
        let expected_prose_4 = 48.0 * (u_l + (3.10 + 1.73 + 1.33 + 1.07) * p_miss);
        assert!((prose.shadow_verify_misses(u_prose, 4) - expected_prose_4).abs() < 1e-12);
        assert!(prose.shadow_verify_misses(u_prose, 4) < 5.0 * u_prose);
        // Lag past fresh.len() carries forward the last measured fresh (0.71).
        let expected_prose_8 = 48.0 * (u_l + (prose_fresh.iter().sum::<f64>() + 0.71) * p_miss);
        assert!((prose.shadow_verify_misses(u_prose, 8) - expected_prose_8).abs() < 1e-12);

        // 2. Code: L = 48, fresh = [8.18, 7.16, 6.56, 6.09, 5.71, 5.37, 5.10], u = 240.0 (u_l = 5.0).
        let code_fresh = vec![8.18, 7.16, 6.56, 6.09, 5.71, 5.37, 5.10];
        let code = with_routes(VerifyRoutes { layers: 48, fresh: code_fresh });
        let expected_code_3 = 48.0 * (5.0 + (8.18 + 7.16 + 6.56) * (5.0 / 8.18));
        assert!((code.shadow_verify_misses(240.0, 3) - expected_code_3).abs() < 1e-12);
        assert!(code.shadow_verify_misses(240.0, 3) < 4.0 * 240.0);

        // 3. Thrashing: u_l >= fresh[0] clamps p_miss to 1.0 (every fresh expert misses).
        let thrash = with_routes(VerifyRoutes { layers: 48, fresh: vec![3.10, 1.73, 1.33] });
        let u_thrash = 48.0 * 5.0; // u_l = 5.0 >= 3.10
        let expected_thrash_3 = 48.0 * (5.0 + 3.10 + 1.73 + 1.33);
        assert!((thrash.shadow_verify_misses(u_thrash, 3) - expected_thrash_3).abs() < 1e-12);
        assert!(thrash.shadow_verify_misses(u_thrash, 3) < 4.0 * u_thrash);

        // 4. Empty fresh or layers == 0 degrades cleanly to (1 + k) * u.
        let empty = with_routes(VerifyRoutes::default());
        assert!((empty.shadow_verify_misses(100.0, 4) - 500.0).abs() < 1e-12);
        let zero_layers = with_routes(VerifyRoutes { layers: 0, fresh: vec![3.10, 1.73] });
        assert!((zero_layers.shadow_verify_misses(100.0, 4) - 500.0).abs() < 1e-12);
    }

    /// VRAM working-set thrashing in `shadow_verify_misses_in_vram`:
    /// - On DS4 (`vram_slots = 37`, `total_experts = 256`, `selected = 8`),
    ///   `rows = 4` (`k = 3`, `distinct ≈ 24.5 < 37`) fits in VRAM with zero
    ///   thrashing penalty, while `rows = 6` (`k = 5`, `distinct ≈ 38 > 37`)
    ///   overflows VRAM and predicts a strictly higher miss rate per row
    ///   (approaching `1 - vram_slots / total_experts`), lowering
    ///   `prior(4) / prior(6)` below the constant-`p_miss` ratio.
    /// - On Qwen3.8 (`vram_slots = 344`, `total_experts = 512`, `selected = 8`),
    ///   even `k = 15` (`rows = 16`, `distinct << 344`) incurs zero thrashing
    ///   penalty and `vram_knee_rows` is `None`.
    #[test]
    fn shadow_verify_misses_vram_thrashing_penalizes_ds4_overflow_and_preserves_qwen_wide() {
        // 1. DS4 on 5090-128g: 40 target MoE layers, ~37 VRAM slots/layer, 256 experts, top-8.
        let ds4_fresh = vec![6.0, 5.5, 5.0, 7.0, 6.5];
        let ds4_vram = VramWorkingSet {
            vram_slots: 37.0,
            total_experts: 256.0,
            selected: 8.0,
        };
        let ds4 = Regime {
            resident: vec![0.015; 6],
            verify_resident: vec![0.015; 6],
            needed: NeededByForm::both(vec![Needed::Shadow(40.0 * 3.0); 6]),
            stand: LiveObservation::observed(UnitRate::new(0.85).unwrap()),
            accepts: vec![obs_stand(0.85); 5],
            stall: obs_stall(0.0),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.0)),
            paths: vec![PathTerm {
                seconds: 3e-4,
                wasted: Waste {
                    front: vec![obs_nn(0.0); 6],
                    verify: vec![obs_nn(0.0); 6],
                },
            }],
            routes: VerifyRoutes {
                layers: 40,
                fresh: ds4_fresh,
            },
        };
        let u_ds4 = 40.0 * 3.0;

        let m4_base = ds4.shadow_verify_misses(u_ds4, 3);
        let m4_vram = ds4.shadow_verify_misses_in_vram(u_ds4, 3, BankVram::Bounded(ds4_vram));
        assert!(
            (m4_vram - m4_base).abs() < 1e-12,
            "rows=4 fits in 37 VRAM slots -> zero thrashing penalty (base={m4_base}, vram={m4_vram})"
        );

        let m6_base = ds4.shadow_verify_misses(u_ds4, 5);
        let m6_vram = ds4.shadow_verify_misses_in_vram(u_ds4, 5, BankVram::Bounded(ds4_vram));
        assert!(
            m6_vram > m6_base * 1.25,
            "rows=6 (distinct=38 > 37) must incur substantial thrashing penalty (base={m6_base}, vram={m6_vram})"
        );
        assert!(
            m6_vram / 6.0 > m4_vram / 4.0,
            "thrashing rows=6 must have higher misses/row ({}) than fitting rows=4 ({})",
            m6_vram / 6.0,
            m4_vram / 4.0
        );

        let prior_base = ds4.verify_prior(5);
        let prior_vram = ds4.verify_prior_in_vram(5, BankVram::Bounded(ds4_vram));
        assert!(
            prior_vram[3] / prior_vram[5] < prior_base[3] / prior_base[5],
            "VRAM-aware prior(4)/prior(6) ({:.3}) must be strictly lower than constant-p_miss ({:.3})",
            prior_vram[3] / prior_vram[5],
            prior_base[3] / prior_base[5]
        );
        assert_eq!(ds4.vram_knee_rows(5, ds4_vram), Some(4));

        let ds4_tight = Regime {
            routes: VerifyRoutes {
                layers: 40,
                fresh: vec![6.0, 5.5, 5.0, 5.8, 5.7],
            },
            ..ds4.clone()
        };
        assert!(
            ds4_tight
                .distinct_experts_per_layer(5, ds4_vram.selected, ds4_vram.total_experts)
                .unwrap()
                <= ds4_vram.vram_slots
        );
        assert_eq!(ds4_tight.vram_knee_rows(5, ds4_vram), Some(4));

        let qwen_vram = VramWorkingSet {
            vram_slots: 344.0,
            total_experts: 512.0,
            selected: 8.0,
        };
        let qwen = Regime {
            resident: vec![0.015; 16],
            verify_resident: vec![0.015; 16],
            needed: NeededByForm::both(vec![Needed::Shadow(48.0 * 2.0); 16]),
            stand: LiveObservation::observed(UnitRate::new(0.95).unwrap()),
            accepts: vec![obs_stand(0.95); 15],
            stall: obs_stall(0.0),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.0)),
            paths: vec![PathTerm {
                seconds: 2e-4,
                wasted: Waste {
                    front: vec![obs_nn(0.0); 16],
                    verify: vec![obs_nn(0.0); 16],
                },
            }],
            routes: VerifyRoutes {
                layers: 48,
                fresh: vec![5.5; 15],
            },
        };
        let u_qwen = 48.0 * 2.0;
        for k in 1..=15 {
            let base = qwen.shadow_verify_misses(u_qwen, k);
            let with_vram = qwen.shadow_verify_misses_in_vram(u_qwen, k, BankVram::Bounded(qwen_vram));
            assert!(
                (with_vram - base).abs() < 1e-12,
                "Qwen3.8 k={k} (distinct << 344) must have zero thrashing penalty (base={base}, vram={with_vram})"
            );
        }
        assert_eq!(qwen.vram_knee_rows(15, qwen_vram), None);

        let whole_vram = VramWorkingSet {
            vram_slots: 256.0,
            total_experts: 256.0,
            selected: 8.0,
        };
        assert!((ds4.shadow_verify_misses_in_vram(u_ds4, 5, BankVram::Bounded(whole_vram)) - m6_base).abs() < 1e-12);
        assert_eq!(ds4.vram_knee_rows(5, whole_vram), None);
    }

    #[test]
    fn read_admission_prices_every_hardware_regime_without_cliff() {
        let bytes = Bytes(3_090_000_u64);
        let drive_bound = Terms { compute: 0.032, drive: 0.160, ..Terms::default() };

        let m4_line = ReadLine::new(0.14e-3, 0.67e-3 / bytes.0 as f64).unwrap();
        let m4 = PathAdmission::drive(drive_bound, m4_line, live_stall(0.81e-3), HostMemoryDomain::Unified);
        assert!(m4.binds());
        assert!((m4.transfer_seconds(bytes.0) - 0.67e-3).abs() < 1e-12);
        let p_m4 = m4.break_even(bytes, Seconds::ZERO).unwrap();
        assert!((p_m4 - 0.67 / 0.81).abs() < 1e-9, "M4 Pro p* = {p_m4}");
        assert!(m4.admits(0.83, bytes, Seconds::ZERO) && !m4.admits(0.82, bytes, Seconds::ZERO));
        assert!((m4.break_even(bytes, Seconds(0.27e-3)).unwrap() - 0.40 / 0.81).abs() < 1e-9);
        assert_eq!(m4.break_even(bytes, Seconds(0.67e-3)), Some(0.0));
        assert_eq!(m4.break_even(bytes, Seconds(1.0e-3)), Some(0.0));

        let gb10_line = ReadLine::new(0.32e-3, 0.08e-3 / bytes.0 as f64).unwrap();
        let gb10 = PathAdmission::drive(drive_bound, gb10_line, live_stall(0.40e-3), HostMemoryDomain::Unified);
        let p_gb10 = gb10.break_even(bytes, Seconds::ZERO).unwrap();
        assert!((p_gb10 - 0.20).abs() < 1e-9, "GB10 p* = {p_gb10}");
        assert!(gb10.admits(0.20, bytes, Seconds::ZERO) && !gb10.admits(0.19, bytes, Seconds::ZERO));

        let rtx_line = ReadLine::new(0.20e-3, 0.40e-3 / bytes.0 as f64).unwrap();
        let rtx = PathAdmission::drive(
            Terms { compute: 0.020, drive: 0.090, link: 0.040, cpu: 0.025, memory: 0.015 },
            rtx_line,
            live_stall(0.60e-3),
            HostMemoryDomain::DiscreteDdr { secs_per_byte: PositiveF64::new(1.0 / 80e9).unwrap() },
        );
        let p_rtx = rtx.break_even(bytes, Seconds::ZERO).unwrap();
        assert!((p_rtx - 2.0 / 3.0).abs() < 1e-9, "RTX 3090 p* = {p_rtx}");

        let gpu_bound = PathAdmission {
            terms: Terms { compute: 0.032, drive: 0.002, ..Terms::default() },
            ..m4
        };
        assert!(!gpu_bound.binds());
        assert_eq!(gpu_bound.break_even(bytes, Seconds::ZERO), Some(p_m4));
        assert_eq!(gpu_bound.break_even(bytes, Seconds(gpu_bound.slack_seconds())), Some(0.0));

        let full_hit = PathAdmission { stall: plain_stall(0.81e-3), ..m4 };
        assert!((full_hit.break_even(bytes, Seconds::ZERO).unwrap() - 0.67 / 0.81).abs() < 1e-9);
        assert!((full_hit.layer_stall(3.0, UnobservedStallPolicy::WireTime(bytes)).as_f64() - 3.0 * 0.81e-3).abs() < 1e-12);

        // Unobserved stall: strict admission returns Err(Demand), while layer_stall uses explicit WireTime prior (NEVER free 0.0!).
        let line_only = PathAdmission { stall: DemandStall::Unobserved, ..m4 };
        assert_eq!(line_only.break_even(bytes, Seconds::ZERO), None);
        assert_eq!(line_only.expected_saving_uses(1., bytes, Seconds::ZERO), Err(ReadObligation::Demand));
        assert!((line_only.layer_stall(3.0, UnobservedStallPolicy::WireTime(bytes)).as_f64() - 3.0 * m4_line.seconds(bytes.0)).abs() < 1e-12);

        // Zero-bandwidth memory line cannot establish a free transfer.
        let zero_bw = PathAdmission::drive(Terms::default(), ReadLine::new(0.0, 0.0).unwrap(), DemandStall::Unobserved, HostMemoryDomain::Unified);
        assert_eq!(zero_bw.break_even(bytes, Seconds::ZERO), None);
        assert!(!zero_bw.admits(1., bytes, Seconds::ZERO));
        assert_eq!(zero_bw.expected_saving_uses(1., bytes, Seconds::ZERO), Err(ReadObligation::Transfer));

        let unprofitable = PathAdmission::drive(drive_bound, m4_line, live_stall(0.50e-3), HostMemoryDomain::Unified);
        assert_eq!(unprofitable.break_even(bytes, Seconds::ZERO), None);
        assert!(!unprofitable.admits(1.0, bytes, Seconds::ZERO));
        assert!(unprofitable.expected_saving_seconds(1.0, bytes, Seconds::ZERO).unwrap().as_f64() < 0.0);
        assert!(unprofitable.expected_saving_uses(1.0, bytes, Seconds::ZERO).unwrap() < 0.0);
    }

    #[test]
    fn read_admission_slack_and_prefetch_byte_budget() {
        let bytes = Bytes(3_090_000_u64);
        let peak_bps = BytesPerSecond::new(4.6e9_f64).unwrap();
        let line = ReadLine::new(0.14e-3, peak_bps.to_seconds_per_byte().as_f64()).unwrap();

        let slack_regime = PathAdmission::drive(
            Terms { compute: 0.075, drive: 0.035, ..Terms::default() },
            line,
            live_stall(0.81e-3),
            HostMemoryDomain::Unified,
        );
        assert!(!slack_regime.binds());
        assert!((slack_regime.slack_seconds() - 0.040).abs() < 1e-12);
        assert!((slack_regime.layer_idle(48) - 0.040 / 48.0).abs() < 1e-12);
        assert_eq!(slack_regime.layer_idle(0), 0.0);
        let budget = slack_regime.prefetch_byte_budget();
        assert!((budget as f64 - 184_000_000.0).abs() <= 1.0, "expected ~184 MB budget, got {budget}");
        assert_eq!(
            slack_regime.break_even(bytes, Seconds(slack_regime.layer_idle(48))),
            Some(0.0)
        );

        let drive_bound = PathAdmission {
            terms: Terms { compute: 0.032, drive: 0.100, ..Terms::default() },
            ..slack_regime
        };
        assert!(drive_bound.binds());
        assert_eq!(drive_bound.slack_seconds(), 0.0);
        assert_eq!(drive_bound.layer_idle(48), 0.0);
        assert_eq!(drive_bound.prefetch_byte_budget(), 0);
        assert_eq!(drive_bound.break_even(bytes, Seconds(0.019)), Some(0.0));
        assert!(drive_bound.admits(0.0, bytes, Seconds(0.019)));
    }

    #[test]
    fn path_admission_handles_drive_link_and_shared_ddr5_contention() {
        let bytes = Bytes(2_000_000_u64);
        let pcie_line = ReadLine::new(5e-6, 40e-6 / bytes.0 as f64).unwrap();
        let nvme_line = ReadLine::new(100e-6, 300e-6 / bytes.0 as f64).unwrap();
        let ddr = HostMemoryDomain::DiscreteDdr { secs_per_byte: PositiveF64::new(1. / 80e9).unwrap() };

        let link_bound = Terms { compute: 0.020, drive: 0.0, link: 0.045, cpu: 0.030, memory: 0.012 };
        let link_adm = PathAdmission::link(link_bound, pcie_line, live_stall(80e-6), ddr);
        let drive_adm = PathAdmission::drive(link_bound, nvme_line, live_stall(400e-6), ddr);
        assert!(link_adm.binds(), "Link binds on 100%-RAM discrete GPU");
        assert!(!drive_adm.binds(), "Drive does not bind when Link is the bottleneck");
        assert!((link_adm.break_even(bytes, Seconds::ZERO).unwrap() - 0.5).abs() < 1e-9, "40 us / 80 us = 0.5");
        assert_eq!(drive_adm.break_even(bytes, Seconds(drive_adm.slack_seconds())), Some(0.0));

        let ddr5_bound = Terms { compute: 0.020, drive: 0.015, link: 0.035, cpu: 0.040, memory: 0.055 };
        let link_ddr5 = PathAdmission::link(ddr5_bound, pcie_line, live_stall(80e-6), ddr);
        let drive_unified_mismatch = PathAdmission::drive(ddr5_bound, nvme_line, live_stall(400e-6), HostMemoryDomain::Unified);
        assert_eq!(drive_unified_mismatch.expected_saving_uses(1., bytes, Seconds::ZERO), Err(ReadObligation::HostMemory));
        let drive_ddr5 = PathAdmission::drive(ddr5_bound, nvme_line, live_stall(400e-6), ddr);
        assert!(link_ddr5.binds(), "Link binds when shared Host DDR5 binds");
        assert!(drive_ddr5.binds(), "Drive binds when shared Host DDR5 binds");
        assert!((link_ddr5.break_even(bytes, Seconds::ZERO).unwrap() - 0.5).abs() < 1e-9);
        assert!((drive_ddr5.break_even(bytes, Seconds::ZERO).unwrap() - 0.75).abs() < 1e-9);
        assert_eq!(link_adm.break_even(bytes, Seconds(14.0e-3)), Some(0.0));
    }

    #[test]
    fn carryover_net_benefit_prices_drive_waste_without_magic_cutoff() {
        let bytes = Bytes(8_800_000u64);
        let line = ReadLine::new(0.50e-3, 0.50e-3 / bytes.0 as f64).unwrap();
        let drive_bound = Terms { compute: 0.030, drive: 0.120, link: 0.0, cpu: 0.0, memory: 0.0 };
        let adm = PathAdmission::drive(drive_bound, line, live_stall(1.00e-3), HostMemoryDomain::Unified);
        assert!(adm.binds());

        assert!(adm.expected_saving_uses(0.09, bytes, Seconds::ZERO).unwrap() < 0.0);
        assert!(adm.expected_saving_uses(0.40, bytes, Seconds::ZERO).unwrap() < 0.0);
        assert!(adm.expected_saving_uses(0.50, bytes, Seconds::ZERO).unwrap().abs() < 1e-12);
        assert!((adm.expected_saving_uses(0.60, bytes, Seconds::ZERO).unwrap() - 0.10).abs() < 1e-12);

        let pipelined_adm = PathAdmission::drive(drive_bound, line, live_stall(0.50e-3), HostMemoryDomain::Unified);
        assert_eq!(pipelined_adm.break_even(bytes, Seconds::ZERO), Some(1.0));
        assert!(pipelined_adm.expected_saving_uses(0.60, bytes, Seconds::ZERO).unwrap() < 0.0);
        assert!(pipelined_adm.expected_saving_uses(0.90, bytes, Seconds::ZERO).unwrap() < 0.0);
        assert!(pipelined_adm.expected_saving_uses(1.0, bytes, Seconds::ZERO).unwrap().abs() < 1e-12);
        assert!((pipelined_adm.expected_saving_uses(0.25, bytes, Seconds(1.0e-3)).unwrap() - 0.25).abs() < 1e-12);
        assert!((adm.expected_saving_uses(0.25, bytes, Seconds(1.0e-3)).unwrap() - 0.25).abs() < 1e-12);

        let link_bound = Terms { compute: 0.050, drive: 0.015, link: 0.080, cpu: 0.0, memory: 0.0 };
        let non_binding_adm = PathAdmission::drive(link_bound, line, live_stall(1.00e-3), HostMemoryDomain::Unified);
        assert!(!non_binding_adm.binds());
        assert_eq!(non_binding_adm.break_even(bytes, Seconds::ZERO), Some(0.5));
        assert!((non_binding_adm.expected_saving_uses(0.09, bytes, Seconds::ZERO).unwrap() + 0.41).abs() < 1e-12);
        assert!((non_binding_adm.expected_saving_uses(0.60, bytes, Seconds::ZERO).unwrap() - 0.10).abs() < 1e-12);
        assert!((non_binding_adm.expected_saving_uses(0.25, bytes, Seconds(1.0e-3)).unwrap() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn host_memory_binds_zeros_shared_idle_window_and_couples_both_paths() {
        let bytes = 8_000_000u64;
        let pcie = ReadLine::new(20e-6, 40e-6 / bytes as f64).unwrap();
        let nvme = ReadLine::new(200e-6, 300e-6 / bytes as f64).unwrap();
        let ddr = HostMemoryDomain::DiscreteDdr { secs_per_byte: PositiveF64::new(1.0 / 80e9).unwrap() };

        let compute_bound = Terms { compute: 0.050, drive: 0.010, link: 0.015, cpu: 0.005, memory: 0.020 };
        let link_slack = PathAdmission::link(compute_bound, pcie, live_stall(80e-6), ddr);
        assert!(!link_slack.binds());
        assert!(!link_slack.host_memory_binds());
        assert!((link_slack.shared_idle_window(10, 40) - 0.25 * 0.030).abs() < 1e-12);
        assert_eq!(link_slack.shared_idle_window(10, 0), 0.0);

        let mem_bound = Terms { compute: 0.050, drive: 0.025, link: 0.035, cpu: 0.010, memory: 0.060 };
        let link_mem = PathAdmission::link(mem_bound, pcie, live_stall(80e-6), ddr);
        let drive_mem = PathAdmission::drive(mem_bound, nvme, live_stall(400e-6), ddr);
        assert!(link_mem.binds());
        assert!(link_mem.host_memory_binds());
        assert!(drive_mem.binds());
        assert!(drive_mem.host_memory_binds());
        assert_eq!(link_mem.shared_idle_window(20, 40), 0.0);
        assert_eq!(drive_mem.shared_idle_window(20, 40), 0.0);

        let link_only = Terms { compute: 0.050, drive: 0.010, link: 0.060, cpu: 0.0, memory: 0.030 };
        let link_adm = PathAdmission::link(link_only, pcie, live_stall(80e-6), ddr);
        let drive_adm = PathAdmission::drive(link_only, nvme, live_stall(400e-6), ddr);
        assert!(link_adm.binds());
        assert!(!link_adm.host_memory_binds());
        assert_eq!(link_adm.shared_idle_window(20, 40), 0.0);
        assert!(!drive_adm.binds());
        assert!(!drive_adm.host_memory_binds());
        assert!((drive_adm.shared_idle_window(20, 40) - 0.5 * 0.030).abs() < 1e-12);

        let pcie_over_drive = Terms { compute: 0.030, drive: 0.070, link: 0.160, cpu: 0.010, memory: 0.050 };
        let drive_pcie = PathAdmission::drive(pcie_over_drive, nvme, live_stall(400e-6), ddr);
        assert!(!drive_pcie.binds() && !drive_pcie.drive_binds() && !drive_pcie.host_memory_binds());
        assert!((drive_pcie.slack_seconds() - 0.090).abs() < 1e-12);
        assert!(drive_pcie.prefetch_byte_budget() > 0);

        let empty = PathAdmission::link(Terms::default(), pcie, DemandStall::Unobserved, ddr);
        assert!(!empty.host_memory_binds());
        assert_eq!(empty.shared_idle_window(10, 40), 0.0);
    }

    #[test]
    fn drive_under_host_memory_binds_prices_actual_ddr_contention_against_drive_stall() {
        let bytes = Bytes(9_000_000u64);
        let drive_bw = 6.0e9;
        let host_bw = 80.0e9;
        let nvme = ReadLine::new(0.15e-3, 1.0 / drive_bw).unwrap();
        let ddr = HostMemoryDomain::DiscreteDdr { secs_per_byte: PositiveF64::new(1.0 / host_bw).unwrap() };
        let mem_bound = Terms { compute: 0.050, drive: 0.025, link: 0.035, cpu: 0.010, memory: 0.060 };
        let adm = PathAdmission::drive(mem_bound, nvme, live_stall(1.5e-3), ddr);
        assert!(adm.binds() && adm.host_memory_binds() && !adm.drive_binds());
        assert!((mem_bound.non_drive_time() - 0.060).abs() < 1e-12);

        let expected_be = drive_bw / host_bw;
        assert!((adm.break_even(bytes, Seconds(5.0e-3)).unwrap() - expected_be).abs() < 1e-12);
        assert!(adm.admits(0.10, bytes, Seconds(5.0e-3)));
        assert!(!adm.admits(0.05, bytes, Seconds(5.0e-3)));

        assert!(adm.expected_saving_uses(0.05, bytes, Seconds(5.0e-3)).unwrap() < 0.0);
        let expected_benefit = 0.20 - expected_be;
        assert!((adm.expected_saving_uses(0.20, bytes, Seconds(5.0e-3)).unwrap() - expected_benefit).abs() < 1e-12);

        assert_eq!(adm.break_even(bytes, Seconds::ZERO), Some(1.0));
        assert!(!adm.admits(0.60, bytes, Seconds::ZERO));
        assert!(adm.expected_saving_seconds(0.60, bytes, Seconds::ZERO).unwrap().as_f64() < 0.0);
        assert!(adm.expected_saving_uses(0.60, bytes, Seconds::ZERO).unwrap() < 0.0);
        assert!(adm.expected_saving_uses(0.40, bytes, Seconds::ZERO).unwrap() < 0.0);

        let mut snap = PathQueueSnapshot::new(Seconds(5.0e-3), Seconds(4.0e-3));
        assert!((snap.free_slack().as_f64() - 1.0e-3).abs() < 1e-12);
        snap.consume(Seconds(1.5e-3));
        assert_eq!(snap.free_slack(), Seconds::ZERO);

        let ssd_unified = PathAdmission::drive(
            Terms { compute: 0.050, drive: 0.150, link: 0.0, cpu: 0.0, memory: 0.0 },
            nvme,
            live_stall(1.5e-3),
            HostMemoryDomain::Unified,
        );
        assert!(ssd_unified.binds() && ssd_unified.drive_binds() && !ssd_unified.host_memory_binds());

        let ssd_discrete = PathAdmission::drive(
            Terms { compute: 0.030, drive: 0.150, link: 0.040, cpu: 0.010, memory: 0.050 },
            nvme,
            live_stall(1.5e-3),
            ddr,
        );
        assert!(ssd_discrete.binds() && ssd_discrete.drive_binds() && !ssd_discrete.host_memory_binds());

        assert!(!PathAdmission::drive(Terms::default(), nvme, DemandStall::Unobserved, HostMemoryDomain::Unified).drive_binds());
    }

    #[test]
    fn depth_scaled_verify_overhead_prevents_slow_verify15_from_poisoning_shallow_verify() {
        let depths = 16;
        let resident: Vec<f64> = (0..depths).map(|k| 0.060 + 0.005 * k as f64).collect();
        let accepts = [
            0.85, 0.80, 0.75, 0.70, 0.65,
            0.50, 0.40, 0.30, 0.20, 0.10,
            0.05, 0.05, 0.05, 0.05, 0.05,
        ]
        .into_iter()
        .map(obs_stand)
        .collect::<Vec<_>>();
        let base = |overhead: VerifyOverhead| Regime {
            resident: resident.clone(),
            verify_resident: resident.clone(),
            needed: NeededByForm::both(vec![Needed::Executed(0.0); depths]),
            stand: LiveObservation::observed(UnitRate::new(0.85).unwrap()),
            accepts: accepts.clone(),
            stall: StallObservation::Unobserved,
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::observed(overhead),
            paths: Vec::new(),
            routes: VerifyRoutes::default(),
        };

        // Flat scalar overhead (227 ms from Verify(15) applied to every k) collapses to Front(0).
        let poisoned = base(VerifyOverhead::fixed(0.227));
        assert_eq!(poisoned.pass(), Form::Front(0));

        // Depth-scaled overhead (`2 ms + k * 15 ms`, identical 227 ms at k = 15) selects Verify(2..=5).
        let scaled = base(VerifyOverhead { fixed: 0.002, per_step: 0.015 });
        for (k, &res_k) in resident.iter().enumerate().skip(1) {
            let emitted = scaled.verify_emitted(k);
            let expected = (res_k + 0.002 + k as f64 * 0.015) / emitted;
            assert!(
                (scaled.verify_time(k) - expected).abs() < 1e-12,
                "k={k}: verify_time {} != expected {expected}",
                scaled.verify_time(k)
            );
        }
        assert!(
            (scaled.verify_time(15) - poisoned.verify_time(15)).abs() < 1e-12,
            "k=15 has the exact same 227 ms overhead in both models"
        );
        let chosen = scaled.pass();
        assert!(
            matches!(chosen, Form::Verify(k) if (2..=5).contains(&k)),
            "expected Verify(2..=5) to beat Front(0), got {chosen:?}"
        );
        assert!(scaled.token_time(chosen) < scaled.time(0));
    }

    /// Reproduces `9d9db2` (Apple M5 Pro GLM-5.3 `blk0`, Metal `Placer::Bank`):
    /// - `C(1) = 56.7 ms`, `C(7) = 202.6 ms`, `D(1) = 140.4 ms`, `D_hidden(6) = 9.8 ms`
    ///   (`D_exposed(6) = 130.6 ms`).
    /// - Plain decode (`Front(0)`) takes `C(1) + D(1) = 197.1 ms` (never double-counting
    ///   `D(1)` as `max(C(1), D(1)) + D(1) = 280.8 ms`).
    /// - `Front(6)` serializes `C(7)` with `D_exposed(6)`, taking `202.6 + 130.6 = 333.2 ms`,
    ///   so `Regime::pass()` selects `Form::Front(0)` instead of `Form::Front(6)`.
    /// - When `D_hidden(k) > C(1 + k) - C(1)`, `Regime::pass()` still selects `Form::Front(k)`.
    /// - `Verify(k)` (which emits `1 + E[accepted]` tokens per pass) is not harmed.
    #[test]
    fn non_overlapped_front_pricing_reproduces_9d9db2_and_preserves_paying_front_and_verify() {
        let depths = 8; // k = 0..=7
        let c1 = 0.0567;
        let c7 = 0.2026;
        let d1 = 0.1404;
        let d_hidden_6 = 0.0098;
        let d_exposed_6 = d1 - d_hidden_6; // 0.1306
        let misses = 140.4; // 1.0 ms/miss -> D(1) = 140.4 ms
        let resident: Vec<f64> = (0..depths)
            .map(|k| c1 + (c7 - c1) * (k as f64 / 6.0))
            .collect();
        let drive = PathTerm {
            seconds: d1 / misses,
            wasted: Waste {
                front: vec![obs_nn(0.0); depths],
                verify: vec![obs_nn(0.0); depths],
            },
        };

        let mut front_stall = vec![StallObservation::Unobserved; depths - 1];
        front_stall[0] = obs_stall(d_exposed_6 / misses);
        front_stall[5] = obs_stall(d_exposed_6 / misses);
        let reg_9d9db2 = Regime {
            resident: resident.clone(),
            verify_resident: resident.clone(),
            needed: NeededByForm::both(vec![Needed::Executed(misses); depths]),
            stand: LiveObservation::observed(UnitRate::ONE),
            accepts: vec![],
            stall: obs_stall(d1 / misses),
            front_stall,
            verify_stall: Vec::new(),
            overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
            paths: vec![drive.clone()],
            routes: VerifyRoutes::default(),
        };
        assert!((reg_9d9db2.time(0) - (c1 + d1)).abs() < 1e-12, "Front(0) must be 197.1 ms, got {}", reg_9d9db2.time(0));
        assert!((reg_9d9db2.time(6) - (c7 + d_exposed_6)).abs() < 1e-12, "Front(6) must be 333.2 ms, got {}", reg_9d9db2.time(6));
        assert_eq!(reg_9d9db2.depth(), 0);
        assert_eq!(reg_9d9db2.pass(), Form::Front(0));
        assert!(
            (reg_9d9db2.front_stall_saved_per_row() - d_hidden_6).abs() < 1e-12,
            "front_stall_saved_per_row must reflect honest 9.8 ms hidden, got {}",
            reg_9d9db2.front_stall_saved_per_row()
        );

        let reg_unmeasured = Regime {
            front_stall: Vec::new(),
            ..reg_9d9db2.clone()
        };
        assert!((reg_unmeasured.time(0) - 0.1971).abs() < 1e-12);
        assert!((reg_unmeasured.time(6) - 0.2026).abs() < 1e-12);
        assert!(reg_unmeasured.time(6) > reg_unmeasured.time(0));

        let cheap_resident: Vec<f64> = (0..depths).map(|k| c1 + 0.0033 * k as f64).collect();
        let d_hidden_paying = 0.050;
        let d_exposed_paying = d1 - d_hidden_paying;
        let reg_paying = Regime {
            resident: cheap_resident.clone(),
            verify_resident: cheap_resident.clone(),
            front_stall: vec![obs_stall(d_exposed_paying / misses); depths - 1],
            ..reg_9d9db2.clone()
        };
        assert!((reg_paying.time(1) - (0.0600 + d_exposed_paying)).abs() < 1e-12);
        assert!(reg_paying.time(1) < reg_paying.time(0));
        assert_eq!(reg_paying.depth(), 1);
        assert_eq!(reg_paying.pass(), Form::Front(1));

        let reg_verify = Regime {
            accepts: vec![obs_stand(0.85); depths - 1],
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.005)),
            ..reg_9d9db2.clone()
        };
        let chosen = reg_verify.pass();
        assert!(
            matches!(chosen, Form::Verify(k) if k >= 1),
            "Verify(k) must still beat Front(0) when acceptance pays, got {chosen:?}"
        );
        assert!(reg_verify.token_time(chosen) < reg_verify.time(0));
    }

    #[test]
    fn front_stall_carries_backward_from_deeper_measured_depth() {
        let depths = 16;
        let misses = 100.0;
        let resident: Vec<f64> = (0..depths).map(|k| 0.060 + 0.015 * k as f64).collect();
        let plain_stall = 0.136 / misses;
        let deep_stall = 0.130 / misses;
        let mut front_stall = vec![StallObservation::Unobserved; depths - 1];
        front_stall[14] = obs_stall(deep_stall);
        let reg = Regime {
            resident: resident.clone(),
            verify_resident: resident,
            needed: NeededByForm::both(vec![Needed::Executed(misses); depths]),
            stand: LiveObservation::observed(UnitRate::ONE),
            accepts: vec![],
            stall: obs_stall(plain_stall),
            front_stall,
            verify_stall: Vec::new(),
            overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
            paths: vec![PathTerm {
                seconds: 0.120 / misses,
                wasted: Waste { front: vec![obs_nn(0.0); depths], verify: vec![unobs_nn(); depths] },
            }],
            routes: VerifyRoutes::default(),
        };
        let expected_14 = 0.060 + 0.015 * 14.0 + 0.130;
        assert!(
            (reg.time(14) - expected_14).abs() < 1e-12,
            "Front(14) must inherit deeper front_stall: got {} vs {}",
            reg.time(14),
            expected_14
        );
        assert_eq!(reg.depth(), 0);
        assert_eq!(reg.pass(), Form::Front(0));
    }

    #[test]
    fn verify_prices_exposed_park_and_verify_resident_consistently() {
        let depths = 4;
        let misses = 100.0;
        let front_resident = vec![0.050, 0.060, 0.070, 0.080];
        let verify_resident = vec![0.050, 0.090, 0.130, 0.170];
        let reg = Regime {
            resident: front_resident,
            verify_resident,
            needed: NeededByForm::both(vec![Needed::Executed(misses); depths]),
            stand: LiveObservation::observed(UnitRate::new(0.9).unwrap()),
            accepts: vec![obs_stand(0.5); depths - 1],
            stall: obs_stall(0.100 / misses),
            front_stall: vec![obs_stall(0.100 / misses); depths - 1],
            verify_stall: vec![obs_stall(0.120 / misses), StallObservation::Unobserved, StallObservation::Unobserved],
            overhead: LiveObservation::observed(VerifyOverhead::fixed(0.010)),
            paths: vec![PathTerm {
                seconds: 0.080 / misses,
                wasted: Waste { front: vec![obs_nn(0.0); depths], verify: vec![obs_nn(0.0); depths] },
            }],
            routes: VerifyRoutes::default(),
        };
        let expected_v1 = (0.090 + 0.180 + 0.010) / 1.5;
        assert!(
            (reg.verify_time(1) - expected_v1).abs() < 1e-12,
            "Verify(1) must include verify_resident + verify_stall: got {} vs {}",
            reg.verify_time(1),
            expected_v1
        );
        assert_eq!(reg.pass(), Form::Front(0));
    }

    #[test]
    fn front_stall_saved_by_row_covers_resident_cold_measured_plateau_and_partial() {
        let depths = 6;
        let misses = 50.0;
        let path_secs = 0.0010;
        let drive = PathTerm {
            seconds: path_secs,
            wasted: Waste {
                front: vec![obs_nn(0.0); depths],
                verify: vec![obs_nn(0.0); depths],
            },
        };
        let base_res = vec![0.070, 0.072, 0.074, 0.076, 0.078, 0.080];
        let base_reg = Regime {
            resident: base_res.clone(),
            verify_resident: base_res,
            needed: NeededByForm::both(vec![Needed::Executed(misses); depths]),
            stand: LiveObservation::observed(UnitRate::new(0.9).unwrap()),
            accepts: vec![obs_stand(0.9); depths - 1],
            stall: obs_stall(path_secs),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
            paths: vec![drive],
            routes: VerifyRoutes::default(),
        };

        let resident = Regime { paths: Vec::new(), ..base_reg.clone() };
        assert!(resident.front_stall_saved_by_row(4).is_empty());
        assert_eq!(resident.front_stall_saved_per_row(), 0.0);

        let saturated = Regime {
            resident: vec![0.030; depths],
            verify_resident: vec![0.030; depths],
            needed: NeededByForm::both(vec![Needed::Executed(140.0); depths]),
            ..base_reg.clone()
        };
        let sat_saved = saturated.front_stall_saved_by_row(6);
        assert!(sat_saved.iter().all(|&s| s.abs() < 1e-12), "saturated drive must not hallucinate front credit: {sat_saved:?}");

        let cold = base_reg.front_stall_saved_by_row(6);
        assert_eq!(cold.len(), 6);
        assert!((cold[0] - 0.020).abs() < 1e-12);
        assert!((cold[1] - 0.020).abs() < 1e-12);
        assert!((cold[2] - 0.010).abs() < 1e-12);
        assert!(cold[3].abs() < 1e-12);
        assert!((cold.iter().sum::<f64>() - 0.050).abs() < 1e-12);

        let fast_io = Regime {
            stall: obs_stall(0.0003),
            ..base_reg.clone()
        }
        .front_stall_saved_by_row(4);
        assert!(fast_io.iter().sum::<f64>() <= 0.015 + 1e-12);

        let cold_routed = Regime {
            routes: VerifyRoutes { layers: 48, fresh: vec![8.0, 6.0, 4.0] },
            ..base_reg.clone()
        }
        .front_stall_saved_by_row(3);
        assert!((cold_routed[0] - 0.020).abs() < 1e-12);
        assert!((cold_routed[1] - 0.020 * 0.75).abs() < 1e-12);
        assert!((cold_routed[2] - 0.020 * 0.50).abs() < 1e-12);

        let progressive = Regime {
            needed: NeededByForm {
                front: vec![
                    Needed::Executed(50.0),
                    Needed::Executed(46.0),
                    Needed::Executed(44.0),
                    Needed::Executed(44.0),
                    Needed::Executed(44.0),
                    Needed::Executed(44.0),
                ],
                verify: vec![Needed::Executed(50.0); depths],
            },
            front_stall: vec![
                obs_stall(0.030 / misses),
                obs_stall(0.015 / misses),
                obs_stall(0.010 / misses),
                StallObservation::Unobserved,
                StallObservation::Unobserved,
            ],
            ..base_reg.clone()
        };
        let prog = progressive.front_stall_saved_by_row(5);
        assert!((prog[0] - (0.020 + 4.0 * path_secs)).abs() < 1e-12);
        assert!((prog[1] - (0.015 + 2.0 * path_secs)).abs() < 1e-12);
        assert!((prog[2] - 0.005).abs() < 1e-12);
        assert!((prog[3] - 0.010).abs() < 1e-12);
        assert!(prog[4].abs() < 1e-12);
        let stall_only_sum = (prog[0] - 4.0 * path_secs) + (prog[1] - 2.0 * path_secs) + prog[2] + prog[3] + prog[4];
        assert!(stall_only_sum <= 0.050 + 1e-12);

        let plateau = Regime {
            front_stall: vec![
                obs_stall(0.040 / misses),
                StallObservation::Unobserved,
                StallObservation::Unobserved,
                StallObservation::Unobserved,
                obs_stall(0.040 / misses),
            ],
            ..base_reg
        };
        let plat = plateau.front_stall_saved_by_row(5);
        assert!((plat[0] - 0.010).abs() < 1e-12);
        for &s in &plat[1..] {
            assert!(s.abs() < 1e-12, "measured plateau must not hallucinate deeper savings: {plat:?}");
        }
    }

    #[test]
    fn cold_front_waste_per_row_charges_only_expected_fall_fraction() {
        let misses = 30.0;
        let path_secs = 0.0010;
        let reg = Regime {
            resident: vec![0.050; 6],
            verify_resident: vec![0.050; 6],
            needed: NeededByForm::both(vec![Needed::Executed(misses); 6]),
            stand: LiveObservation::observed(UnitRate::new(0.95).unwrap()),
            accepts: vec![
                obs_stand(0.95),
                obs_stand(0.90),
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
                StandObservation::UnobservedCarryPrior,
            ],
            stall: obs_stall(path_secs),
            front_stall: Vec::new(),
            verify_stall: Vec::new(),
            overhead: LiveObservation::unobserved(VerifyOverhead::ZERO),
            paths: vec![PathTerm {
                seconds: path_secs,
                wasted: Waste::unobserved(6),
            }],
            routes: VerifyRoutes::default(),
        };
        let w1 = reg.front_waste_per_row(1);
        assert!((w1 - 0.05 * 0.020).abs() < 1e-12, "got {w1}");
        let w2 = reg.front_waste_per_row(2);
        assert!((w2 - (1.0 - 0.855) * 0.020).abs() < 1e-12, "got {w2}");
        let measured_reg = Regime {
            paths: vec![PathTerm {
                seconds: path_secs,
                wasted: Waste {
                    front: vec![unobs_nn(), obs_nn(0.012), unobs_nn(), unobs_nn(), unobs_nn(), unobs_nn()],
                    verify: vec![unobs_nn(); 6],
                },
            }],
            ..reg
        };
        assert!((measured_reg.front_waste_per_row(1) - 0.012).abs() < 1e-12);
    }

    #[test]
    fn break_even_prices_exposed_drive_demand_stall_even_when_link_dominates_step() {
        let line = ReadLine::new(0.0, 1.0 / 10.0e9).unwrap();
        let bytes = 10_000_000u64;
        let admission = PathAdmission::drive(
            Terms {
                compute: 0.030,
                drive: 0.090,
                link: 0.200,
                cpu: 0.0,
                memory: 0.0,
            },
            line,
            live_stall(0.002),
            HostMemoryDomain::Unified,
        );
        assert!(!admission.binds(), "link dominates whole-step time");
        // With zero idle window (active decode layer), break-even must be
        // w_net / (s_demand + w_net) = 0.001 / (0.002 + 0.001) = 1/3, not 0.0.
        let be_active = admission.break_even(Bytes(bytes), Seconds::ZERO).expect("profitable");
        let expected = 0.001 / (0.002 + 0.001);
        assert!(
            (be_active - expected).abs() < 1e-9,
            "active decode layer must price exposed drive stall: got {be_active}, expected {expected}"
        );
        assert!(!admission.admits(0.10, Bytes(bytes), Seconds::ZERO), "low-p hint must be rejected during active layer");
        assert!(admission.admits(0.50, Bytes(bytes), Seconds::ZERO), "high-p hint must be admitted");
        // Inside a DraftWindow whose idle slack covers t_bw (1.0 ms), break-even drops to 0.0.
        assert_eq!(admission.break_even(Bytes(bytes), Seconds(0.002)), Some(0.0));
    }
}

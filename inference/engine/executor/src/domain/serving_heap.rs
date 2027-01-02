//! The serving heap: a loaded model's cache on its stores' ledgers. Its
//! expert bank follows its derived target
//! ([`ExecutorDomain::follow_cache_targets`]), each holding's slots the
//! room its store's ledger leaves (`experts::derived`); every other kind
//! frees what the ledger took of it ([`ExecutorDomain::release_yielded`]).
//! Each kind holds its value on the ledger ([`ExecutorDomain::value_cache`]):
//! the seconds its holding saves per byte, counted over its uses since it
//! was retained and never decayed, the order the ledger takes cache in.

use super::{BankHolding, BankStep, ComponentLoader, DomainError, ExecutorDomain, OptionalComponent, ProgramFamily, StateBindings};
use crate::experts::derived::BankMove;
use crate::memory::ledger::{CacheKind, Cached, Claim, CommittedKind, Keeping, Value};
use magnitude_cost_model::WorkloadRates;
use std::time::Instant;

/// What the form and depth of a decode launch's guessed rows are decided
/// on ([`ExecutorDomain::two_row_pricing`]): the decode's passes as the
/// bank's watcher measured them (none before one is timed), the load's
/// launch prices as they stand, the counted decode's context, the rows a
/// launch of chained decode passes holds
/// (`crate::ResourceLimits::chained_rows`), the acceptable rows a pass of
/// the load's method may verify (its draft rows), whether the bank holds
/// every streamed layer's experts (`whole`), and the host's turn after a
/// verify pass (`overhead`, none before one is timed).
pub struct TwoRowPricing {
    measured: Option<crate::experts::Measured>,
    prices: magnitude_cost_model::LaunchPrices,
    depth: u32,
    rows: usize,
    verifies: usize,
    whole: bool,
    yielded: bool,
    pub(super) overhead: Option<magnitude_cost_model::VerifyOverhead>,
}

/// A decode launch's pass as the regime decides it
/// ([`TwoRowPricing::regime`]): what it is decided on, the depth the latest
/// pass ran (within the launch's), the front depth chosen (a queued pass's,
/// [`magnitude_cost_model::Regime::depth`]), and the form and depth a pass
/// the host builds wants ([`magnitude_cost_model::Regime::pass`]).
#[derive(Clone, Debug, PartialEq)]
pub struct FrontRegime {
    pub regime: magnitude_cost_model::Regime,
    pub running: usize,
    pub depth: usize,
    pub pass: magnitude_cost_model::Form,
    /// Observational shadow coverage depth count (`0..observational_coverage_depths`
    /// observed by `Shadows`). Strictly distinct from launch feasibility
    /// (`regime.resident.len()`): legal widths beyond `observational_coverage_depths`
    /// remain feasible and receive explicit unmeasured priors instead of being
    /// suppressed.
    pub observational_coverage_depths: usize,
}

/// Prior target-launch durations for streamed decode verification at a
/// physical tier/residency regime ([`ExecutorDomain::streamed_verify_prior`]):
/// the cost model's regime prices plain decode (`index 0`) and `1 + k`-row
/// verify passes (`index k >= 1`) so an adaptive draft controller does not
/// probe wide verify widths blindly when streaming makes them expensive, and
/// keys target verify measurements to `regime_epoch` so prior-regime
/// measurements become inapplicable by construction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamedVerifyPrior {
    pub regime_epoch: u64,
    /// Structural service-path regime epoch from `horizon::Times`: changes on
    /// discontinuous residency/tier/policy/link-staging or partial<->whole
    /// transitions, stays constant across smooth partial-residency slot changes.
    pub structural_epoch: u64,
    /// Prior target-launch seconds for `1 + k` rows per sequence:
    /// index 0 = plain decode `regime.time(0)`,
    /// index `k >= 1` = `regime.verify_pass_time(k)`.
    pub verify_seconds: Vec<f64>,
    /// Live resident compute seconds `C(1 + m)` for `m = 0..=max_rows`
    /// (from `regime.resident`).
    pub compute_seconds: Vec<f64>,
    /// Live path I/O seconds `I/O(k, 0)` for `k = 0..=max_k`
    /// (from `regime.verify_io_seconds(k)`).
    pub io_seconds: Vec<f64>,
    /// Live expected stall seconds saved by the first standing trailing front
    /// row (`regime.front_stall_saved_per_row()`).
    pub front_stall_saved_per_row: f64,
    /// Live marginal exposed future wait (in seconds) that front row `m`
    /// (`index m`, 0-indexed: `m = 0` is the first front row at depth `K + 1`)
    /// eliminates if its branch survives (`regime.front_stall_saved_by_row(max_front)`).
    /// When empty (e.g. fixtures that only populate `front_stall_saved_per_row`),
    /// `PassCostModel::from_streamed_prior` derives the diminishing curve via
    /// `magnitude_cost_model::diminishing_front_stall_saved`.
    pub front_stall_saved_by_row: Vec<f64>,
    /// Live exposed future demand wait (in seconds) at front row `m` already
    /// covered by existing carryover / in-flight prefetch. Subtracted before
    /// crediting `F`.
    pub carryover_covered_by_front: Vec<f64>,
    /// Live expected wasted path seconds per falling trailing front row at
    /// depth `d >= 1` (`index d - 1`, from `regime.front_waste_per_row(d)`).
    pub front_waste_per_row: Vec<f64>,
    /// Live measured fixed host turn overhead after a verify pass in seconds
    /// (`regime.overhead.map_or(0.0, |o| o.fixed)`).
    pub verify_host_overhead_seconds: f64,
    /// Live measured per-draft-step head overhead inside a verify turn in
    /// seconds (`regime.overhead.map_or(0.0, |o| o.per_step)`).
    pub verify_host_overhead_per_step_seconds: f64,
    /// Live empirical per-depth conditional stand rates from the watcher
    /// (`regime.accepts`: index `d - 1` is `P(depth d stands | depths < d stood)`).
    pub accepts: Vec<Option<f64>>,
    /// Live empirical stand rate of a front pass's first row (`regime.stand`).
    pub stand: Option<f64>,
    /// Largest per-sequence row count `1 + k` whose single-step distinct expert
    /// working set fits in per-layer VRAM (`distinct(1 + k) <= vram_slots`);
    /// `None` when the widest priced verify pass fits in VRAM or bank capacity
    /// is unavailable.
    pub vram_knee_rows: Option<usize>,
}

impl TwoRowPricing {
    /// Of a pass the host builds of `requests`, each decoding a row,
    /// `fronted` of them able to run guessed rows (`crate::TwoRowDecode`)
    /// in the order they take them, the form and the most guessed rows each
    /// runs ([`crate::FrontPass::Built`]; none of one absent): the regime's pass
    /// ([`Self::regime`]), deeper than the latest pass ran by one at most
    /// after a front pass (the head lengthens a chain by one a pass; after
    /// a verify pass the head transaction drafts the chain to the pass's
    /// depth), run by as many of `fronted`, first first, as the launch's
    /// rows hold beside every exact row at it
    /// ([`crate::two_row::fronted_requests`]); front passes of no guessed
    /// row before the regime is measured.
    pub fn built(
        &self,
        requests: &[crate::RequestId],
        fronted: &[crate::RequestId],
    ) -> Result<crate::FrontPass, DomainError> {
        let Some(FrontRegime { running, pass, .. }) = self.regime(requests.len(), fronted.len())? else {
            return Ok(crate::FrontPass::Built { form: crate::BuiltForm::Front, depths: std::collections::BTreeMap::new() });
        };
        let measured = self.measured.as_ref();
        let verifying = measured.is_some_and(|measured| measured.verifying);
        let plain_reprobe = self.verifies > 0
            && measured.is_some_and(crate::experts::Measured::plain_reprobe_due);
        let verify_reprobe = measured
            .is_some_and(|measured| measured.verify_reprobe_due() || measured.verify_reprobe_active);
        let reach = |depth: usize| if verifying { depth } else { depth.min(running + 1) };
        let (form, depth) = match pass {
            magnitude_cost_model::Form::Front(0) if plain_reprobe => (crate::BuiltForm::Verify, 1),
            magnitude_cost_model::Form::Front(0) => (crate::BuiltForm::Plain, 0),
            magnitude_cost_model::Form::Front(_) if verify_reprobe => (crate::BuiltForm::Plain, 0),
            magnitude_cost_model::Form::Front(depth) => (crate::BuiltForm::Front, reach(depth)),
            magnitude_cost_model::Form::Verify(_) if verify_reprobe => (crate::BuiltForm::Plain, 0),
            magnitude_cost_model::Form::Verify(depth) => (crate::BuiltForm::Verify, reach(depth)),
        };
        let count = crate::two_row::fronted_requests(self.rows, requests.len(), depth).min(fronted.len());
        Ok(crate::FrontPass::Built { form, depths: fronted[..count].iter().map(|&request| (request, depth)).collect() })
    }

    /// Whether a plain pipelined decode continuation (`Behind::Continuation`
    /// without a head chain) should stop queuing so the next launch returns to
    /// [`ExecutorDomain::front_pass`]: true once the regime prefers a non-plain
    /// pass (`Form::Verify(_)` or `Form::Front(depth > 0)`) or a backed-off
    /// [`crate::experts::Measured::plain_reprobe_due`] probe is ready. Returns
    /// `false` when plain decode is optimal and no re-probe is due, before any
    /// pass is timed, or on Pass 1 of a `verify_reprobe_due()` burst so Pass 2
    /// pipelines right behind Pass 1 and measures true steady-state `T(0)`.
    pub fn breaks_plain_continuation(&self, requests: usize) -> Result<bool, DomainError> {
        if self.yielded || (self.verifies == 0 && self.whole) {
            return Ok(false);
        }
        let Some(measured) = self.measured.as_ref() else {
            return Ok(false);
        };
        if measured.verify_reprobe_due() {
            // Pass 1 of a verify->plain re-probe: pipeline Pass 2 behind Pass 1
            // so Pass 2 measures steady-state pipelined `T(0)` without unpipelined
            // transition overhead.
            return Ok(false);
        }
        let Some(regime) = self.regime(requests, requests)? else {
            return Ok(false);
        };
        let reprobe = self.verifies > 0 && measured.plain_reprobe_due();
        Ok(!matches!(regime.pass, magnitude_cost_model::Form::Front(0)) || reprobe)
    }

    /// The regime a launch of `requests` requests, `fronted` of them able
    /// to run guessed rows, is decided by
    /// (`magnitude_cost_model::Regime::pass`, the one owner of it); none
    /// where no request can, before a decode pass is timed, or on a partial
    /// bank with measured misses before the ranking's shadows read a decode
    /// step.
    ///
    /// At a whole bank (or a partial bank whose measured window missed
    /// nothing), every path term and stall is zero, so no front row pays
    /// and the regime prices verify passes against plain decode on resident
    /// compute, verify stand rates, and the host's turn after a verify pass.
    /// Otherwise the regime is the measured passes': their resident compute
    /// at each depth the launch may run, measured where the window holds
    /// passes of it, else the measured depth's nearest below it (or above)
    /// scaled by the launch prices' compute at the two (the prior a
    /// measurement refines); the ranking's misses at each depth of foresight
    /// (`Reuse::shadows`); the first front row's stand rate; the stall a
    /// miss held a plain pass; and every term besides the GPU's
    /// (`magnitude_cost_model::Terms::each_path`), each its seconds a miss
    /// and, on the drive, the reads ahead nothing used each depth led; and
    /// a verify pass's rows' stand rates at each depth the load verifies,
    /// and the host's turn after one.
    pub fn regime(&self, requests: usize, fronted: usize) -> Result<Option<FrontRegime>, DomainError> {
        let Some(measured) = self.measured.as_ref().filter(|_| fronted > 0) else {
            return Ok(None);
        };
        let deepest = (1..crate::experts::DEPTHS)
            .rev()
            .find(|&depth| crate::two_row::fronted_requests(self.rows, requests, depth).min(fronted) > 0)
            .unwrap_or(0);
        let active_depths = deepest + 1;
        let (paths, needed, stall, front_stall, verify_stall, observational_coverage_depths) = match (!self.whole).then(|| measured.paths.clone()).flatten() {
            Some(mut paths) => {
                // `Shadows` depth is observational coverage, NEVER launch
                // feasibility: depths `0..shadow_depths` carry their observed
                // `Needed`, while legal widths beyond learned shadow depth
                // (`shadow_depths..active_depths`) receive an explicit
                // unmeasured prior (`Needed::Shadow(last_observed)` with
                // `wasted = None` and `stall = None`) instead of suppressing
                // the entire regime with `Ok(None)`.
                let shadow_depths = measured.needed[0]
                    .iter()
                    .zip(measured.needed[1].iter())
                    .take(active_depths)
                    .take_while(|(f, v)| f.is_some() && v.is_some())
                    .count();
                if shadow_depths == 0 {
                    return Ok(None);
                }
                let mut front: Vec<_> = measured.needed[0][..shadow_depths]
                    .iter()
                    .map(|n| n.expect("contiguous populated front shadow prefix"))
                    .collect();
                let mut verify: Vec<_> = measured.needed[1][..shadow_depths]
                    .iter()
                    .map(|n| n.expect("contiguous populated verify shadow prefix"))
                    .collect();
                if shadow_depths < active_depths {
                    let prior_front = magnitude_cost_model::Needed::Shadow(front[shadow_depths - 1].misses());
                    let prior_verify = magnitude_cost_model::Needed::Shadow(verify[shadow_depths - 1].misses());
                    front.resize(active_depths, prior_front);
                    verify.resize(active_depths, prior_verify);
                }
                for path in &mut paths {
                    path.wasted.front.resize(active_depths, None);
                    path.wasted.verify.resize(active_depths, None);
                    for d in shadow_depths..active_depths {
                        path.wasted.front[d] = None;
                        path.wasted.verify[d] = None;
                    }
                }
                let mut f_stall = measured.front_stall[..deepest.min(measured.front_stall.len())].to_vec();
                f_stall.resize(deepest, None);
                let mut v_stall = measured.verify_stall[..deepest.min(measured.verify_stall.len())].to_vec();
                v_stall.resize(deepest, None);
                (
                    paths,
                    magnitude_cost_model::NeededByForm { front, verify },
                    measured.stall,
                    f_stall,
                    v_stall,
                    shadow_depths,
                )
            }
            None => (
                Vec::new(),
                magnitude_cost_model::NeededByForm::both(vec![magnitude_cost_model::Needed::Executed(0.); active_depths]),
                None,
                Vec::new(),
                Vec::new(),
                active_depths,
            ),
        };
        let rows = |rows: usize| u32::try_from(rows).map_err(|_| DomainError::invariant("a decode launch's rows exceed u32"));
        // A launch at `depth` holds its requests' exact rows and the front
        // rows of those that front at it, which read their experts as the
        // decode's routes measured them.
        let routes = measured.routes();
        let price = |depth: usize| {
            let fronting = crate::two_row::fronted_requests(self.rows, requests, depth).min(fronted);
            self.prices
                .front(rows(requests)?, rows(fronting)?, rows(depth)?, self.depth, &routes)
                .map(|form| if self.whole { form.resident } else { form.streamed })
                .map_err(|error| DomainError::invariant(format!("the decode launch: {error}")))
        };
        let build_resident = |verify: bool| -> Result<Vec<f64>, DomainError> {
            let measured_at = |depth: usize| measured.terms_for(verify && depth > 0, depth).map(|terms| terms.compute);
            (0..=deepest)
                .map(|depth| match measured_at(depth) {
                    Some(resident) => Ok(resident),
                    None => {
                        let nearest = (0..=depth).rev().chain(depth + 1..crate::experts::DEPTHS).find(|&at| measured_at(at).is_some());
                        let at = nearest.expect("a timed pass has a depth");
                        let resident = measured_at(at).expect("the nearest measured depth");
                        Ok(resident * price(depth)? / price(at.min(deepest))?)
                    }
                })
                .collect()
        };
        let resident = build_resident(false)?;
        let verify_resident = build_resident(true)?;
        let accepts = measured.accepts[..self.verifies.min(deepest).min(measured.accepts.len())].to_vec();
        let verify_routes = magnitude_cost_model::VerifyRoutes { layers: measured.layers, fresh: routes.fresh };
        let regime = magnitude_cost_model::Regime {
            resident,
            verify_resident,
            needed,
            stand: measured.stand,
            accepts,
            stall,
            front_stall,
            verify_stall,
            overhead: self.overhead,
            paths,
            routes: verify_routes,
        };
        let (depth, pass) = (regime.depth(), regime.pass());
        Ok(Some(FrontRegime {
            regime,
            running: measured.depth.min(deepest),
            depth,
            pass,
            observational_coverage_depths,
        }))
    }
}

/// What following the bank's target did
/// ([`ExecutorDomain::follow_cache_targets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Followed {
    /// The bank holds its target: nothing to resize.
    Holds,
    /// A growth toward the target, and how far it got.
    Grew(BankStep),
    /// A shrink to the target, and how far it got.
    Shrank(BankStep),
}

/// What freeing the cache the ledger took came to
/// ([`ExecutorDomain::release_yielded`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Yielded {
    /// Memory was freed now: of it, `released` bytes of granules the state
    /// stores released, of which the state's pool returned `returned` bytes
    /// to the OS (`ExecutorDomain::yield_state`); both none where only
    /// other kinds were freed.
    Released { released: u64, returned: u64 },
    /// Memory frees off the submitting thread (idle graph slots releasing,
    /// or the expert bank's shrink the owner follows beside this): a later
    /// flight boundary finishes it.
    Pending,
    /// Nothing was taken that this load can free now.
    Nothing,
}

/// The claims of a bound optional component held as cache while no request
/// is resident: its weights' claims, which its loader keeps while it is in
/// use, and its binding's.
pub(super) struct IdleCache {
    pub(super) weights: Vec<Cached>,
    pub(super) binding: Vec<Cached>,
    /// Per-binding-claim non-shrinking reservation floors stripped when
    /// idling (parallel to `binding`; 0 when the claim held no reserve).
    /// Restored via [`Claim::restore_reserve`] when the component is kept
    /// active again.
    pub(super) binding_floors: Vec<u64>,
}

/// Why an optional component's weights were parked in host RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParkReason {
    /// Temporarily parked during wide single-stream target prefill (or vision
    /// encode): reserves `parked_bytes` from elastic expert bank growth so the
    /// bank does not expand into the drafter's VRAM before decode handoff.
    Prefill,
    /// Yielded by runtime adaptive draft control because plain decode / larger
    /// expert bank beats drafting: reserves 0 bytes so the elastic expert bank
    /// immediately grows into the freed VRAM.
    RuntimeYield,
}

/// Input from runtime adaptive draft control (`DraftController` or
/// `TwoRowPricing`) for evaluating runtime drafter memory yield.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrafterYieldSignal {
    /// Consecutive non-measuring plain decode rounds/passes.
    pub plain_streak: u64,
    /// Consecutive active drafting rounds/passes.
    pub draft_streak: u64,
    /// Live committed tokens/sec during active drafting, if measured.
    pub draft_tps: Option<f64>,
    /// Live measured plain decode step duration `V(1)` in seconds, if measured.
    pub plain_seconds: Option<f64>,
}

/// Consecutive plain decode rounds/passes before Trigger A yields a resident
/// drafter on a partial expert bank.
pub(super) const RUNTIME_YIELD_PLAIN_STREAK: u64 = 32;
/// Consecutive drafting rounds/passes before Trigger B evaluates the
/// memory-rent counterfactual on a partial expert bank, and before sustained
/// winning drafting resets `RuntimeDrafterYield::backoff` back to `0`.
pub(super) const RUNTIME_YIELD_DRAFT_STREAK: u64 = 16;
/// Minimum distinct post-plain verify probes that returned to plain without
/// establishing sustained drafting (`Measured::plain_confirmed_probes`) before
/// mid-request `TwoRowPricing` Trigger A can irreversibly unload the drafter
/// during an active stream.
pub(super) const MIN_MID_REQUEST_YIELD_PROBES: u32 = 2;
/// Initial backed-off re-probe cadence (in decode steps) after runtime yield.
pub(super) const RUNTIME_YIELD_REPROBE_BASE_STEPS: u64 = 512;
/// Plain steps measured after bank growth during a Trigger B counterfactual
/// trial before confirming or reverting the yield.
const COUNTERFACTUAL_MEASURE_STEPS: u64 = 16;
/// Required predicted speedup margin (`>= 5%` faster) before Trigger B yields
/// an actively drafting drafter for a counterfactual trial.
const COUNTERFACTUAL_MARGIN: f64 = 0.95;

#[derive(Clone, Copy, Debug)]
struct CounterfactualTrial {
    baseline_draft_tps: f64,
    slots_before: u64,
    target_slots: u64,
    plain_samples: u64,
    plain_seconds_sum: f64,
}

/// Persisted outcome of a reverted Trigger B counterfactual trial, keyed on the
/// structural service-path regime epoch (never `bank_regime_epoch`, which bumps
/// on every drafter park/restore and would otherwise immediately invalidate the
/// rejection on the very next request).
#[derive(Clone, Copy, Debug)]
struct CounterfactualRejection {
    structural_epoch: u64,
    slots_before: u64,
    target_slots: u64,
    measured_plain_seconds: f64,
}

/// Pure single-owner admission rule for Trigger B (memory-rent counterfactual):
/// returns `Some(pred_plain_tps)` iff growing the expert bank from
/// `current_slots` to `s_without` is predicted to beat active drafting by at
/// least `COUNTERFACTUAL_MARGIN` and has not already been rejected in the same
/// `structural_epoch` for a dominated `(slots_before, target_slots)` envelope.
#[allow(clippy::too_many_arguments)]
fn counterfactual_predicted_plain_tps(
    structural_epoch: u64,
    current_slots: u64,
    s_without: u64,
    draft_tps: f64,
    signal_plain_seconds: Option<f64>,
    t_model_with: f64,
    t_model_without: f64,
    rejected: Option<CounterfactualRejection>,
) -> Option<f64> {
    if s_without <= current_slots
        || !(draft_tps.is_finite() && draft_tps > 0.0)
        || !(t_model_with.is_finite() && t_model_with > 0.0)
        || !(t_model_without.is_finite() && t_model_without > 0.0)
    {
        return None;
    }
    if rejected.is_some_and(|r| {
        r.structural_epoch == structural_epoch
            && current_slots >= r.slots_before
            && s_without <= r.target_slots
    }) {
        return None;
    }
    let t_draft_tok = 1.0 / draft_tps;
    let measured_plain = signal_plain_seconds
        .filter(|&s| s.is_finite() && s > 0.0)
        .or_else(|| {
            rejected
                .filter(|r| {
                    r.structural_epoch == structural_epoch
                        && r.measured_plain_seconds.is_finite()
                        && r.measured_plain_seconds > 0.0
                })
                .map(|r| r.measured_plain_seconds)
        });
    // While drafting is actively winning (`draft_streak >= RUNTIME_YIELD_DRAFT_STREAK`),
    // Trigger B tests strictly whether the extra bank slots (`s_without - current_slots`)
    // save enough time to beat active drafting. Never fall back to uncalibrated
    // `t_model_with` below `t_draft_tok` (which can hallucinate faster plain decode
    // for a negligible +1 slot gain); anchor `t_plain_with` at least at `t_draft_tok`
    // so Trigger B fires only when the modeled bank-growth speedup alone overcomes
    // both any empirical drafting advantage and `COUNTERFACTUAL_MARGIN`.
    let t_plain_with = measured_plain.unwrap_or(t_draft_tok).max(t_draft_tok);
    // Growing the bank from `current_slots` to `s_without` can at most
    // eliminate the modeled streaming stall; floor at
    // `min(t_plain_with, t_model_without)` so a low-miss or prior-epoch
    // `plain_seconds` never predicts faster than resident compute.
    let t_plain_pred = (t_plain_with * (t_model_without / t_model_with))
        .max(t_plain_with.min(t_model_without));
    (t_plain_pred < t_draft_tok * COUNTERFACTUAL_MARGIN).then_some(1.0 / t_plain_pred)
}

/// Single-owner lifecycle phase of [`RuntimeDrafterYield`], making invalid
/// boolean combinations (e.g. `pressure_yielded` while active, or pending
/// restore reclaim while still yielded) unrepresentable by construction.
#[derive(Clone, Debug)]
pub(super) enum DrafterYieldPhase {
    /// Drafter is eligible/active (not runtime-yielded) with no pending
    /// bank-first restore reclaim.
    Active {
        reprobe_opened_at_steps: u64,
    },
    /// Drafter was runtime-yielded (freed `yielded_bytes` of device VRAM at
    /// `yielded_at_steps` and `host_tier_epoch`), awaiting counterfactual
    /// resolution or an idle re-probe window.
    Yielded {
        reason: YieldReason,
        /// Device VRAM bytes freed when the drafter was yielded, preserved
        /// across full unloads (where `loader.own_bytes()` drops to `0` on
        /// UMA/CPU) so `drafter_fits_without_pressure` knows the restore size.
        yielded_bytes: u64,
        yielded_at_steps: u64,
        host_tier_epoch: u64,
    },
    /// Idle re-probe window opened with an elastic bank reclaim budget
    /// (`restore_bank_reclaim_bytes > 0`) to reclaim from `Spare` / `Table` /
    /// `Bank` before `claim_growth` restores the drafter without evicting
    /// `GraphSlots` (`IdleClass`) or `Prefix`.
    Reprobing {
        opened_at_steps: u64,
        restore_bank_reclaim_bytes: u64,
        allows_whole_bank: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) enum YieldReason {
    /// Device memory pressure yield (`ParkReason::RuntimeYield`): idle re-probe
    /// is gated on `drafter_fits_without_pressure()` and allows whole-bank reclaim.
    Pressure { next_reprobe_at_steps: u64 },
    /// Empirical Trigger A (sustained plain) or confirmed Trigger B yield:
    /// idle re-probe protects `Whole` residency unless `drafter_fits_beside_whole_bank()`.
    SustainedPlain { next_reprobe_at_steps: u64 },
    /// Active Trigger B memory-rent counterfactual trial measuring plain
    /// throughput after the bank grows into the yielded drafter's memory.
    Counterfactual(CounterfactualTrial),
    /// Trigger B counterfactual rejected (drafting beat the larger bank):
    /// forced restore at the next idle boundary (allowing whole-bank reclaim).
    CounterfactualRevert,
}

/// Demand passed to [`ExecutorDomain::reclaim_elastic_bank_before_drafter_yield`],
/// consolidating the byte-need calculation across OS pressure shortages,
/// bank-ceiling relief, capacity shortfalls, and pre-claim eviction guards.
#[derive(Clone, Copy, Debug)]
pub(super) enum BankReclaimNeed {
    /// Reclaim the exact byte amount (capacity shortfall, bank hold-ceiling
    /// excess, or what an upcoming claim would itself reclaim).
    Exact(u64),
    /// Reclaim the excess of `held()` above `cap()` when standing under OS
    /// `Cause::Pressure` (0 otherwise).
    PressureShortage,
}

/// Single-owner runtime drafter memory yield state on [`ExecutorDomain`].
#[derive(Clone, Debug)]
pub(super) struct RuntimeDrafterYield {
    phase: DrafterYieldPhase,
    last_structural_epoch: Option<u64>,
    backoff: u32,
    counterfactual_rejected: Option<CounterfactualRejection>,
}

impl Default for RuntimeDrafterYield {
    fn default() -> Self {
        Self {
            phase: DrafterYieldPhase::Active {
                reprobe_opened_at_steps: 0,
            },
            last_structural_epoch: None,
            backoff: 0,
            counterfactual_rejected: None,
        }
    }
}

impl RuntimeDrafterYield {
    pub(super) fn is_yielded(&self) -> bool {
        matches!(self.phase, DrafterYieldPhase::Yielded { .. })
    }

    #[cfg(test)]
    pub(super) fn is_pressure_yielded(&self) -> bool {
        matches!(
            self.phase,
            DrafterYieldPhase::Yielded {
                reason: YieldReason::Pressure { .. },
                ..
            }
        )
    }

    fn yielded_bytes(&self) -> u64 {
        match self.phase {
            DrafterYieldPhase::Yielded { yielded_bytes, .. } => yielded_bytes,
            DrafterYieldPhase::Active { .. } | DrafterYieldPhase::Reprobing { .. } => 0,
        }
    }

    pub(super) fn reprobe_opened_at_steps(&self) -> u64 {
        match self.phase {
            DrafterYieldPhase::Active {
                reprobe_opened_at_steps,
            } => reprobe_opened_at_steps,
            DrafterYieldPhase::Reprobing { opened_at_steps, .. } => opened_at_steps,
            DrafterYieldPhase::Yielded { .. } => 0,
        }
    }

    fn set_reprobe_opened_at_steps(&mut self, steps: u64) {
        match &mut self.phase {
            DrafterYieldPhase::Active {
                reprobe_opened_at_steps,
            } => *reprobe_opened_at_steps = steps,
            DrafterYieldPhase::Reprobing { opened_at_steps, .. } => *opened_at_steps = steps,
            DrafterYieldPhase::Yielded { .. } => {}
        }
    }

    pub(super) fn next_reprobe_at_steps(&self) -> Option<u64> {
        match self.phase {
            DrafterYieldPhase::Yielded {
                reason:
                    YieldReason::Pressure {
                        next_reprobe_at_steps,
                    }
                    | YieldReason::SustainedPlain {
                        next_reprobe_at_steps,
                    },
                ..
            } => Some(next_reprobe_at_steps),
            _ => None,
        }
    }

    fn restore_bank_reclaim(&self) -> Option<(u64, bool)> {
        match self.phase {
            DrafterYieldPhase::Reprobing {
                restore_bank_reclaim_bytes,
                allows_whole_bank,
                ..
            } if restore_bank_reclaim_bytes > 0 => {
                Some((restore_bank_reclaim_bytes, allows_whole_bank))
            }
            _ => None,
        }
    }

    #[cfg(test)]
    pub(super) fn restore_bank_reclaim_bytes(&self) -> u64 {
        self.restore_bank_reclaim().map_or(0, |(bytes, _)| bytes)
    }

    fn consume_restore_bank_reclaim(&mut self, reclaimed: u64) {
        if let DrafterYieldPhase::Reprobing {
            opened_at_steps,
            restore_bank_reclaim_bytes,
            ..
        } = &mut self.phase
        {
            *restore_bank_reclaim_bytes = restore_bank_reclaim_bytes.saturating_sub(reclaimed);
            if *restore_bank_reclaim_bytes == 0 {
                let opened = *opened_at_steps;
                self.phase = DrafterYieldPhase::Active {
                    reprobe_opened_at_steps: opened,
                };
            }
        }
    }

    pub(super) fn clear_restore_bank_reclaim(&mut self) {
        if let DrafterYieldPhase::Reprobing { opened_at_steps, .. } = self.phase {
            self.phase = DrafterYieldPhase::Active {
                reprobe_opened_at_steps: opened_at_steps,
            };
        }
    }

    fn enter_yield(
        &mut self,
        reason: YieldReason,
        yielded_bytes: u64,
        decode_steps: u64,
        host_tier_epoch: u64,
    ) {
        self.phase = DrafterYieldPhase::Yielded {
            reason,
            yielded_bytes,
            yielded_at_steps: decode_steps,
            host_tier_epoch,
        };
    }

    fn on_host_tier_epoch_change(&mut self, host_tier_epoch: u64, decode_steps: u64) {
        let DrafterYieldPhase::Yielded {
            reason,
            host_tier_epoch: prev_epoch,
            ..
        } = &mut self.phase
        else {
            return;
        };
        if *prev_epoch == host_tier_epoch {
            return;
        }
        *prev_epoch = host_tier_epoch;
        self.backoff = 0;
        *reason = match *reason {
            YieldReason::Pressure { .. } => YieldReason::Pressure {
                next_reprobe_at_steps: decode_steps,
            },
            YieldReason::SustainedPlain { .. } | YieldReason::Counterfactual(_) => {
                YieldReason::SustainedPlain {
                    next_reprobe_at_steps: decode_steps,
                }
            }
            YieldReason::CounterfactualRevert => YieldReason::CounterfactualRevert,
        };
    }

    fn open_reprobe(
        &mut self,
        decode_steps: u64,
        restore_bank_reclaim_bytes: u64,
        allows_whole_bank: bool,
        counterfactual_revert: bool,
    ) {
        self.phase = if restore_bank_reclaim_bytes > 0 {
            DrafterYieldPhase::Reprobing {
                opened_at_steps: decode_steps,
                restore_bank_reclaim_bytes,
                allows_whole_bank,
            }
        } else {
            DrafterYieldPhase::Active {
                reprobe_opened_at_steps: decode_steps,
            }
        };
        if !counterfactual_revert {
            self.backoff = self.backoff.saturating_add(1).min(3);
        }
    }

    #[cfg(test)]
    pub(super) fn set_next_reprobe_at_steps_for_test(&mut self, steps: u64) {
        if let DrafterYieldPhase::Yielded { reason, .. } = &mut self.phase {
            match reason {
                YieldReason::Pressure {
                    next_reprobe_at_steps,
                }
                | YieldReason::SustainedPlain {
                    next_reprobe_at_steps,
                } => *next_reprobe_at_steps = steps,
                YieldReason::Counterfactual(_) | YieldReason::CounterfactualRevert => {}
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_reprobing_for_test(&mut self, bytes: u64, allows_whole_bank: bool) {
        let opened_at_steps = self.reprobe_opened_at_steps();
        self.phase = if bytes > 0 {
            DrafterYieldPhase::Reprobing {
                opened_at_steps,
                restore_bank_reclaim_bytes: bytes,
                allows_whole_bank,
            }
        } else {
            DrafterYieldPhase::Active {
                reprobe_opened_at_steps: opened_at_steps,
            }
        };
    }
}

/// Lifecycle state of an optional component (drafter head or vision encoder).
/// A component without a loader is [`Self::Absent`] and can never hold
/// binding claims or idle cache.
pub(super) enum OptionalSlotState {
    /// This load has no such optional component.
    Absent,
    /// Present in the load, not currently bound.
    Unloaded,
    /// Imported and bound for active use.
    Bound {
        binding: Vec<Claim>,
    },
    /// Bound while no request is resident; its weight and binding claims
    /// are held as cache on the ledger so they may be yielded under pressure.
    Idle {
        cache: IdleCache,
    },
    /// Temporarily kept in an open's keep phase before it either activates
    /// (`Bound`) or rolls back (`Idle`).
    Kept {
        weights: Vec<Claim>,
        binding: Vec<Claim>,
        binding_floors: Vec<u64>,
    },
    /// Parked in host RAM so its device VRAM can serve `IdleClass` (prefill)
    /// or elastic expert bank growth (runtime yield), without resetting
    /// `Served` or forcing disk re-import when restored.
    Parked {
        parked: crate::residency::ParkedComponent,
        reason: ParkReason,
    },
}

pub(super) struct OptionalSlotInner<T: Clone> {
    pub(super) loader: Option<std::rc::Rc<ComponentLoader<T>>>,
    pub(super) state: OptionalSlotState,
    /// Monotonic counter incremented on every heavy optional-component
    /// lifecycle transition (host-RAM park/restore, fresh bind, or unload) —
    /// never on lightweight `Bound <-> Idle` cache-flag toggles. Any open
    /// [`HostTurn`] or [`VerifyTurns`] spanning a transition is dropped by
    /// construction so one-time PCIe copy or disk import latency is never
    /// charged into per-round `draft_ms`, `verify_ms`, `plain_ms`, or `O(k)`.
    pub(super) lifecycle_epoch: u64,
}

pub(super) struct OptionalSlot<T: Clone> {
    loader: Option<std::rc::Rc<ComponentLoader<T>>>,
    inner: std::rc::Rc<std::cell::RefCell<OptionalSlotInner<T>>>,
    device_reclaimer: Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>,
    host_reclaimer: Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>,
}

/// What the load served since it opened, counted and never decayed: the
/// uses each cache holding's value counts since it was retained
/// (`memory::ledger::Value::recompute`). A component's count starts again
/// as it loads again.
/// Live valuation summary of unsubmitted retained prefixes across both state
/// pools (`HistoryState` and `RecurrentState`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefixValuation {
    /// Expected prefill tokens lost by evicting the single least-valuable
    /// unsubmitted entry (`min_e (e.saved_tokens * chance(e))`): prices one
    /// `RecurrentState` bank.
    pub entry_expected_tokens: f64,
    /// Minimum subtree-propagated hit probability across unsubmitted entries
    /// (`min_e max_{d in subtree(e)} chance(d)`): prices shared `HistoryState`
    /// KV rows without diluting them behind short leaf checkpoints or stale
    /// ancestors on an active conversation path.
    pub min_history_chance: f64,
    /// Total unique history tokens across all unsubmitted entries
    /// (`sum_e e.saved_tokens`).
    pub total_history_tokens: u64,
    /// Unique history tokens held by the smallest disjoint unsubmitted root
    /// path, used as the minimum `HistoryState` release unit in
    /// `ExecutorDomain::value_cache`'s marginal bank counterfactual.
    pub min_history_path_tokens: u64,
    /// Number of unsubmitted retained entries represented by this valuation.
    pub entries: usize,
}

impl PrefixValuation {
    /// Single-entry valuation from saved tokens and observed hits (at least 1).
    pub fn from_tokens_hits(tokens: u64, hits: u64) -> Self {
        let uses = hits.max(1) as f64;
        Self {
            entry_expected_tokens: tokens as f64 * uses,
            min_history_chance: uses,
            total_history_tokens: tokens,
            min_history_path_tokens: tokens,
            entries: 1,
        }
    }
}

/// Exact per-token `HistoryState` KV bytes across full/block-indexed history
/// domains of `plan` (excluding fixed-length sliding windows and shared views).
pub(super) fn history_bytes_per_token(plan: &crate::planning::ResourcePlan) -> f64 {
    plan.target_state()
        .domains
        .iter()
        .map(|d| match d.kind {
            magnitude_state::HistoryDomainKind::Token => d.row_bytes as f64,
            magnitude_state::HistoryDomainKind::Block { rate } if rate > 0 => d.row_bytes as f64 / rate as f64,
            magnitude_state::HistoryDomainKind::Window { .. }
            | magnitude_state::HistoryDomainKind::Block { .. }
            | magnitude_state::HistoryDomainKind::Shared { .. } => 0.0,
        })
        .sum()
}

/// Single owner for stamping `CacheKind::Prefix` per-byte `Value` onto both
/// `HistoryState` and `RecurrentState` slabs from `valuation` and the load's
/// effective prefill cost (`seconds_per_token`). Called both by
/// `ExecutorDomain::value_cache` and after each eviction inside
/// `make_prefix_reclaimer` so `BankIdle` reclaim re-checks live remaining
/// prefix value immediately.
pub(super) fn apply_prefix_valuation(
    slabs: &super::state::StateSlabsInner,
    valuation: Option<PrefixValuation>,
    seconds_per_token: Option<f64>,
    history_row_bytes_per_token: f64,
    retained_entry_bytes: u64,
) {
    let Some(val) = valuation else {
        slabs.value_prefix_pools(Value::NONE, Value::NONE);
        return;
    };
    let Some(s_per_tok) = seconds_per_token.filter(|&s| s.is_finite() && s > 0.0) else {
        return;
    };
    let history_held = slabs.history_prefix_held();
    let recurrent_held = slabs.recurrent_prefix_held();

    let recurrent_val = if let Some(unit) = std::num::NonZeroU64::new(retained_entry_bytes) {
        let entry_bytes = if recurrent_held > 0 {
            std::num::NonZeroU64::new(unit.get().min(recurrent_held)).unwrap_or(unit)
        } else {
            unit
        };
        let seconds = (val.entry_expected_tokens * s_per_tok).max(0.0);
        if seconds.is_finite() {
            Value::per_byte(seconds, entry_bytes)
        } else {
            Value::NONE
        }
    } else {
        Value::NONE
    };

    let history_val = if val.total_history_tokens > 0 && history_held > 0 {
        let tokens_f = val.total_history_tokens as f64;
        let bytes_per_token = (history_held as f64 / tokens_f).max(history_row_bytes_per_token);
        let denom = (bytes_per_token * tokens_f).ceil().max(1.0) as u64;
        let seconds = (val.min_history_chance * tokens_f * s_per_tok).max(0.0);
        if let Some(bytes) = std::num::NonZeroU64::new(denom) {
            if seconds.is_finite() {
                Value::per_byte(seconds, bytes)
            } else {
                Value::NONE
            }
        } else {
            Value::NONE
        }
    } else {
        recurrent_val
    };

    slabs.value_prefix_pools(history_val, recurrent_val);
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Served {
    /// Decode rounds: used for drafter-yield streaks and round-level counters.
    decode_steps: u64,
    /// Decode target rows evaluated across completed `WorkKind::Generation`
    /// launches (1 per plain decode round, `verify_rows` per speculative
    /// verify round), commensurate with single-row `DecodePrice::step`.
    decode_rows: u64,
    /// Multi-place prompt groups opened: warm `GraphSlots` save their rebuild.
    pub(super) prompt_groups: u64,
    /// Total requests served by this load (including short prefix-hit turns
    /// that do not open a `GroupClass`): used alongside `prompt_groups` to
    /// derive the per-turn decode horizon (`prefix_bank_uses`).
    pub(super) requests: u64,
    /// Token-weighted EWMA of observed prefill seconds per token across
    /// completed multi-row target forwards (`None` until measured).
    prefill_seconds_per_token: Option<f64>,
    /// Last modeled prior prefill seconds per token from `serving_prior_at`,
    /// used as fallback until real prefill is observed and by synchronous
    /// `BankIdle` prefix re-valuation inside `make_prefix_reclaimer`.
    prior_prefill_seconds_per_token: Option<f64>,
    /// Exposed host wall `(observed_device_bytes, observed_seconds)` spent
    /// detaching/surrendering `GraphSlots` on the last release (`None` until
    /// measured at runtime). Discrete CUDA scales proportionally by
    /// `bytes / observed_device_bytes`; other backends preserve raw
    /// `observed_seconds`.
    graph_slots_surrender: Option<(u64, f64)>,
    /// Requests since the drafter was imported: each would load it again.
    pub(super) drafter: u64,
    /// Requests with images since the projector was imported.
    pub(super) vision: u64,
    /// Measured wall-clock seconds to import and bind the drafter from cold.
    pub(super) drafter_import_seconds: f64,
    /// Measured wall-clock seconds to import and bind the vision projector from cold.
    pub(super) vision_import_seconds: f64,
    /// Persistent measured round-trip wall-clock seconds to rebuild `IdleClass`
    /// after eviction (buffer alloc + synchronous bank shrink/regrow + graph
    /// re-recording across the rebuilt request), preserved across `IdleClass`
    /// releases so an evicted class never forgets its true rebuild cost.
    pub(super) idle_class_rebuild_seconds: Option<f64>,
    /// Number of times `claim_group_class` allocated/rebuilt `IdleClass`.
    pub(super) idle_class_rebuilds: u64,
    /// Number of times `IdleClass` was detached/evicted.
    pub(super) idle_class_evictions: u64,
}

impl Served {
    /// Record target rows evaluated by a completed `WorkKind::Generation`
    /// launch so speculative multi-row verify rounds weight `CacheKind::Bank`
    /// commensurately with single-row `DecodePrice::step`.
    pub(super) fn record_decode_rows(&mut self, rows: u64) {
        self.decode_rows = self.decode_rows.saturating_add(rows);
    }

    /// Record an observed multi-row prefill forward (`tokens > 1`, positive
    /// finite wall `seconds`) into the token-weighted EWMA of prefill cost so
    /// deep/streamed prefix valuation tracks real recompute time rather than an
    /// optimistic short-depth resident prior.
    pub(super) fn record_prefill(&mut self, tokens: u64, seconds: f64) {
        if tokens > 1 && seconds.is_finite() && seconds > 0.0 {
            let sample = seconds / tokens as f64;
            self.prefill_seconds_per_token = Some(match self.prefill_seconds_per_token {
                None => sample,
                Some(prev) => {
                    let alpha = (tokens as f64 / (tokens as f64 + 4096.0)).clamp(0.05, 0.5);
                    prev + alpha * (sample - prev)
                }
            });
        }
    }

    pub(super) fn record_prior_prefill_rate(&mut self, prefill_tokens_per_s: f64) {
        if prefill_tokens_per_s.is_finite() && prefill_tokens_per_s > 0.0 {
            self.prior_prefill_seconds_per_token = Some(1.0 / prefill_tokens_per_s);
        }
    }

    /// Effective prefill seconds per token: takes the slower (larger seconds
    /// per token) of the observed prefill EWMA and the modeled resident prior,
    /// so streamed/deep-context prefill slowdown is reflected faithfully without
    /// short warm/toy launches undercutting the resident compute floor.
    pub(super) fn effective_prefill_seconds_per_token(&self) -> Option<f64> {
        match (self.prefill_seconds_per_token, self.prior_prefill_seconds_per_token) {
            (Some(obs), Some(prior)) => Some(obs.max(prior)),
            (Some(obs), None) => Some(obs),
            (None, Some(prior)) => Some(prior),
            (None, None) => None,
        }
    }

    /// Record an observed round-trip wall-clock rebuild penalty (seconds) for
    /// `IdleClass`, keeping the learned cost across future evictions.
    pub(super) fn record_idle_class_rebuild(&mut self, seconds: f64) {
        if seconds.is_finite() && seconds > 0.0 {
            self.idle_class_rebuild_seconds = Some(match self.idle_class_rebuild_seconds {
                Some(prev) => prev.max(seconds),
                None => seconds,
            });
        }
    }

    /// Record an observed `GraphSlots` detach with its detached device
    /// `IdleClass` byte size (`detached_bytes`) and exposed wall time
    /// (`detach_seconds`).
    pub(super) fn record_graph_slots_surrender(&mut self, detach_seconds: f64, detached_bytes: u64) {
        if detach_seconds.is_finite() && detach_seconds >= 0.0 {
            self.graph_slots_surrender = Some((detached_bytes, detach_seconds));
        }
    }

    /// Measured surrender rate (seconds / device byte) when
    /// `observed_device_bytes > 0`, so discrete CUDA scales later valuations
    /// proportionally across class sizes.
    pub(super) fn graph_slots_surrender_s_per_byte(&self) -> Option<f64> {
        self.graph_slots_surrender
            .and_then(|(bytes, seconds)| (bytes > 0).then(|| seconds / bytes as f64))
    }

    /// Raw measured surrender seconds from the last release.
    pub(super) fn graph_slots_surrender_raw_seconds(&self) -> Option<f64> {
        self.graph_slots_surrender.map(|(_, seconds)| seconds)
    }

    /// Measured surrender seconds for `bytes`: byte-normalized proportional
    /// scaling when `scale_by_bytes` (discrete CUDA), or raw `observed_seconds`
    /// on linked Vulkan / UMA. Returns `None` until measured at runtime.
    pub(super) fn graph_slots_surrender_seconds_for(
        &self,
        bytes: u64,
        scale_by_bytes: bool,
    ) -> Option<f64> {
        if scale_by_bytes {
            self.graph_slots_surrender_s_per_byte()
                .map(|rate| bytes as f64 * rate)
        } else {
            self.graph_slots_surrender_raw_seconds()
        }
    }
}

impl IdleCache {
    /// `kind` idling as cache: its weights' and binding's claims turned in
    /// place, so the ledger may take them; none where it holds neither.
    ///
    /// Any binding claim carrying an intentional unallocated runtime-scratch
    /// reserve (`reserved_floor > 0`, e.g. RNN DSpark per-graph I/O headroom)
    /// shrinks to its physically allocated bytes before entering cache —
    /// `Holding::Cache` only holds allocated memory — and records its floor in
    /// `binding_floors` so re-activation restores the reserve.
    fn of(
        kind: CacheKind,
        weights: Vec<Claim>,
        binding: Vec<Claim>,
        prior_floors: Vec<u64>,
        device_store: &seismic::StoreIdentity,
        device_reclaim: &crate::memory::ledger::Reclaim,
        host_reclaim: &crate::memory::ledger::Reclaim,
    ) -> Option<Self> {
        if weights.is_empty() && binding.is_empty() {
            return None;
        }
        let policy_for = |claim: &Claim| {
            if claim.store() == *device_store {
                device_reclaim.clone()
            } else {
                host_reclaim.clone()
            }
        };
        let weights = weights
            .into_iter()
            .map(|claim| {
                let reclaim = policy_for(&claim);
                claim.into_cache(kind, reclaim)
            })
            .collect();
        let mut cached_binding = Vec::with_capacity(binding.len());
        let mut binding_floors = Vec::with_capacity(binding.len());
        for (i, mut claim) in binding.into_iter().enumerate() {
            let current_floor = claim.reserved_floor();
            let prior_floor = prior_floors.get(i).copied().unwrap_or(0);
            if current_floor > 0 {
                claim.fit_allocated();
            }
            binding_floors.push(current_floor.max(prior_floor));
            let reclaim = policy_for(&claim);
            cached_binding.push(claim.into_cache(kind, reclaim));
        }
        Some(Self {
            weights,
            binding: cached_binding,
            binding_floors,
        })
    }

    /// Its bytes on the ledger.
    pub(super) fn bytes(&self) -> u64 {
        self.weights.iter().chain(&self.binding).map(Cached::bytes).sum()
    }

    /// Its bytes in `store` (including bytes already moved to `releasing` by
    /// an in-flight logical yield).
    pub(super) fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.weights
            .iter()
            .chain(&self.binding)
            .filter(|cached| cached.store() == *store)
            .map(|cached| cached.bytes().saturating_add(cached.releasing()))
            .sum()
    }

    /// Whether the ledger took any of it: its holder frees it whole.
    pub(super) fn taken(&self) -> bool {
        self.weights.iter().chain(&self.binding).any(|cached| cached.releasing() > 0)
    }

    /// Value every cached claim held for this component.
    fn value(&self, value: Value) {
        self.weights.iter().chain(&self.binding).for_each(|cached| cached.value(value));
    }
}

impl<T: Clone> OptionalSlotInner<T> {
    pub(super) fn park_to_host(
        &mut self,
        host_claim: Option<Claim>,
        reason: ParkReason,
    ) -> Result<Option<u64>, crate::ResidencyError> {
        if !matches!(self.state, OptionalSlotState::Bound { .. } | OptionalSlotState::Idle { .. }) {
            return Ok(None);
        }
        let Some(loader) = self.loader.as_deref() else {
            return Ok(None);
        };
        let Some(parked) = loader.park_to_host(host_claim)? else {
            return Ok(None);
        };
        let bytes = parked.total_bytes();
        match std::mem::replace(&mut self.state, OptionalSlotState::Unloaded) {
            OptionalSlotState::Bound { binding } => drop(binding),
            OptionalSlotState::Idle { cache } => drop(cache),
            _ => unreachable!(),
        }
        self.state = OptionalSlotState::Parked { parked, reason };
        self.lifecycle_epoch = self.lifecycle_epoch.wrapping_add(1);
        Ok(Some(bytes))
    }

    pub(super) fn take_idle(&mut self) -> Option<IdleCache> {
        if !matches!(self.state, OptionalSlotState::Idle { .. }) {
            return None;
        }
        let OptionalSlotState::Idle { cache } = std::mem::replace(&mut self.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        Some(cache)
    }

    pub(super) fn unload(&mut self) {
        match &self.state {
            OptionalSlotState::Bound { .. }
            | OptionalSlotState::Idle { .. }
            | OptionalSlotState::Parked { .. } => {
                self.state = OptionalSlotState::Unloaded;
                self.lifecycle_epoch = self.lifecycle_epoch.wrapping_add(1);
            }
            _ => {}
        }
        if let Some(loader) = self.loader.as_deref() {
            loader.unload();
        }
    }
}

impl<T: Clone> OptionalSlot<T> {
    pub(super) fn from_loader(loader: Option<ComponentLoader<T>>) -> Self {
        let loader = loader.map(std::rc::Rc::new);
        let state = match &loader {
            Some(_) => OptionalSlotState::Unloaded,
            None => OptionalSlotState::Absent,
        };
        Self {
            loader: loader.clone(),
            inner: std::rc::Rc::new(std::cell::RefCell::new(OptionalSlotInner {
                loader,
                state,
                lifecycle_epoch: 0,
            })),
            device_reclaimer: None,
            host_reclaimer: None,
        }
    }

    pub(super) fn weak(&self) -> std::rc::Weak<std::cell::RefCell<OptionalSlotInner<T>>> {
        std::rc::Rc::downgrade(&self.inner)
    }

    pub(super) fn attach_reclaimers(
        &mut self,
        device_store: &seismic::StoreIdentity,
        device: std::sync::Arc<crate::memory::ledger::LocalReclaimer>,
        host: std::sync::Arc<crate::memory::ledger::LocalReclaimer>,
    ) {
        let _ = device_store;
        self.device_reclaimer = Some(device);
        self.host_reclaimer = Some(host);
        #[cfg(any(test, feature = "fixtures"))]
        {
            let (dev_policy, host_policy) = self.reclaim_policies();
            if let OptionalSlotState::Idle { cache } = &self.inner.borrow().state {
                for cached in cache.weights.iter().chain(&cache.binding) {
                    let policy = if cached.store() == *device_store {
                        dev_policy.clone()
                    } else {
                        host_policy.clone()
                    };
                    cached.set_reclaim(policy);
                }
            }
        }
    }

    pub(super) fn revoke_reclaimers(&self) {
        if let Some(reclaimer) = &self.device_reclaimer {
            reclaimer.revoke();
        }
        if let Some(reclaimer) = &self.host_reclaimer {
            reclaimer.revoke();
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(super) fn detach_reclaimers(&mut self) {
        self.revoke_reclaimers();
        self.device_reclaimer = None;
        self.host_reclaimer = None;
    }

    fn reclaim_policies(&self) -> (crate::memory::ledger::Reclaim, crate::memory::ledger::Reclaim) {
        let policy = |slot: &Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>| match slot {
            Some(reclaimer) => crate::memory::ledger::Reclaim::Backed(
                std::sync::Arc::downgrade(reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
            ),
            None => crate::memory::ledger::Reclaim::Unbacked,
        };
        (policy(&self.device_reclaimer), policy(&self.host_reclaimer))
    }

    pub(super) fn loader(&self) -> Option<&ComponentLoader<T>> {
        self.loader.as_deref()
    }

    pub(super) fn is_bound(&self) -> bool {
        matches!(self.inner.borrow().state, OptionalSlotState::Bound { .. })
    }

    pub(super) fn is_parked(&self) -> bool {
        matches!(self.inner.borrow().state, OptionalSlotState::Parked { .. })
    }

    /// Device VRAM bytes reserved from elastic bank growth for a temporarily
    /// parked component (`ParkReason::Prefill`). Returns `0` when parked for
    /// `ParkReason::RuntimeYield` so the expert bank immediately grows into
    /// the yielded VRAM.
    pub(super) fn parked_bytes(&self) -> u64 {
        match &self.inner.borrow().state {
            OptionalSlotState::Parked { parked, reason: ParkReason::Prefill } => parked.total_bytes(),
            _ => 0,
        }
    }

    pub(super) fn is_bound_or_idle(&self) -> bool {
        matches!(
            self.inner.borrow().state,
            OptionalSlotState::Bound { .. } | OptionalSlotState::Idle { .. }
        )
    }

    /// Total device VRAM bytes currently held by this optional component
    /// (resident weights plus device binding claims) when `Bound` or `Idle`;
    /// `0` otherwise.
    pub(super) fn resident_device_bytes(&self, device_store: &seismic::StoreIdentity) -> u64 {
        let inner = self.inner.borrow();
        match &inner.state {
            OptionalSlotState::Idle { cache } => cache.bytes_in(device_store),
            OptionalSlotState::Bound { binding } => {
                let binding_bytes: u64 = binding
                    .iter()
                    .filter(|claim| claim.store() == *device_store)
                    .map(Claim::bytes)
                    .sum();
                let weight_bytes = inner
                    .loader
                    .as_deref()
                    .and_then(|loader| loader.own_bytes().ok())
                    .unwrap_or(0);
                weight_bytes.saturating_add(binding_bytes)
            }
            _ => 0,
        }
    }

    pub(super) fn idle_taken(&self) -> bool {
        matches!(&self.inner.borrow().state, OptionalSlotState::Idle { cache } if cache.taken())
    }

    pub(super) fn idle_bytes(&self) -> Option<u64> {
        match &self.inner.borrow().state {
            OptionalSlotState::Idle { cache } => Some(cache.bytes()),
            _ => None,
        }
    }

    pub(super) fn value_idle(&self, value: Value) {
        if let OptionalSlotState::Idle { cache } = &self.inner.borrow().state {
            cache.value(value);
        }
    }

    #[cfg(test)]
    pub(super) fn idle_binding_floors(&self) -> Option<Vec<u64>> {
        match &self.inner.borrow().state {
            OptionalSlotState::Idle { cache } => Some(cache.binding_floors.clone()),
            _ => None,
        }
    }

    pub(super) fn has_idle_cache(&self) -> bool {
        matches!(self.inner.borrow().state, OptionalSlotState::Idle { .. })
    }

    #[cfg(test)]
    pub(super) fn bound_binding_first_stats(&self) -> (u64, u64, u64) {
        let inner = self.inner.borrow();
        let OptionalSlotState::Bound { binding } = &inner.state else {
            panic!("drafter must be Bound");
        };
        let c = &binding[0];
        (c.bytes(), c.allocated_bytes(), c.reserved_floor())
    }

    /// Reversibly park this slot's imported weights in host RAM, releasing its
    /// device weights and binding claims while leaving `Served` untouched.
    /// Caller must have already unbound the component on the family.
    pub(super) fn park_to_host(
        &mut self,
        host_claim: Option<Claim>,
        reason: ParkReason,
    ) -> Result<Option<u64>, crate::ResidencyError> {
        self.inner.borrow_mut().park_to_host(host_claim, reason)
    }

    pub(super) fn lifecycle_epoch(&self) -> u64 {
        self.inner.borrow().lifecycle_epoch
    }

    pub(super) fn take_parked(&mut self) -> Option<(crate::residency::ParkedComponent, ParkReason)> {
        let mut inner = self.inner.borrow_mut();
        if !matches!(inner.state, OptionalSlotState::Parked { .. }) {
            return None;
        }
        let OptionalSlotState::Parked { parked, reason } = std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        inner.lifecycle_epoch = inner.lifecycle_epoch.wrapping_add(1);
        Some((parked, reason))
    }

    pub(super) fn put_parked(&mut self, parked: crate::residency::ParkedComponent, reason: ParkReason) {
        let mut inner = self.inner.borrow_mut();
        assert!(
            matches!(inner.state, OptionalSlotState::Unloaded),
            "invariant violated: returning parked weights to a slot that is not unloaded"
        );
        inner.state = OptionalSlotState::Parked { parked, reason };
    }

    pub(super) fn imported(&self) -> bool {
        self.loader.as_deref().is_some_and(ComponentLoader::imported)
    }

    pub(super) fn own_bytes(&self) -> Result<u64, &'static str> {
        self.loader.as_deref().map_or(Ok(0), ComponentLoader::own_bytes)
    }

    pub(super) fn mark_bound(&mut self, binding: Vec<Claim>) {
        let mut inner = self.inner.borrow_mut();
        assert!(
            matches!(inner.state, OptionalSlotState::Unloaded),
            "invariant violated: binding an optional component that is not unloaded"
        );
        inner.state = OptionalSlotState::Bound { binding };
        inner.lifecycle_epoch = inner.lifecycle_epoch.wrapping_add(1);
    }

    pub(super) fn extend_binding(&mut self, claims: Vec<Claim>) {
        let mut inner = self.inner.borrow_mut();
        let OptionalSlotState::Bound { binding } = &mut inner.state else {
            panic!("invariant violated: extending binding claims of an unbound optional component");
        };
        binding.extend(claims);
    }

    pub(super) fn clear_binding(&mut self) {
        let mut inner = self.inner.borrow_mut();
        if matches!(inner.state, OptionalSlotState::Bound { .. }) {
            inner.state = OptionalSlotState::Unloaded;
        }
    }

    pub(super) fn unload(&mut self) {
        self.inner.borrow_mut().unload();
    }

    pub(super) fn idle(&mut self, kind: CacheKind, device_store: &seismic::StoreIdentity) {
        let (device_reclaim, host_reclaim) = self.reclaim_policies();
        let mut inner = self.inner.borrow_mut();
        if !matches!(inner.state, OptionalSlotState::Bound { .. }) {
            return;
        }
        let OptionalSlotState::Bound { binding } = std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        let weights = inner
            .loader
            .as_deref()
            .expect("bound optional component holds a loader")
            .take_claims();
        inner.state = match IdleCache::of(
            kind,
            weights,
            binding,
            Vec::new(),
            device_store,
            &device_reclaim,
            &host_reclaim,
        ) {
            Some(cache) => OptionalSlotState::Idle { cache },
            None => OptionalSlotState::Bound { binding: Vec::new() },
        };
    }

    pub(super) fn take_idle_if(&mut self, predicate: impl FnOnce(&IdleCache) -> bool) -> Option<IdleCache> {
        let mut inner = self.inner.borrow_mut();
        if !matches!(&inner.state, OptionalSlotState::Idle { cache } if predicate(cache)) {
            return None;
        }
        let OptionalSlotState::Idle { cache } = std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        Some(cache)
    }

    pub(super) fn keep(&mut self, keeping: &Keeping) -> Option<Vec<Cached>> {
        let mut inner = self.inner.borrow_mut();
        if !matches!(inner.state, OptionalSlotState::Idle { .. }) {
            return None;
        }
        let OptionalSlotState::Idle {
            cache: IdleCache { weights, binding, binding_floors },
        } = std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        let split = weights.len();
        match keeping.keep(weights.into_iter().chain(binding).collect(), CommittedKind::Component) {
            Ok(mut weights) => {
                let binding = weights.split_off(split);
                inner.state = OptionalSlotState::Kept { weights, binding, binding_floors };
                None
            }
            Err(taken) => Some(taken),
        }
    }

    /// Re-establish any unallocated runtime-scratch reserves stripped when
    /// this component idled. Returns the kept claims for unloading if the
    /// ledger cannot admit the reserve right now.
    pub(super) fn restore_reserves(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
    ) -> Option<Vec<Claim>> {
        let mut inner = self.inner.borrow_mut();
        let OptionalSlotState::Kept { binding, binding_floors, .. } = &mut inner.state else {
            return None;
        };
        for (claim, &floor) in binding.iter_mut().zip(binding_floors.iter()) {
            if floor > 0 && claim.restore_reserve(claiming, floor).is_err() {
                let OptionalSlotState::Kept { mut weights, binding, .. } =
                    std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded)
                else {
                    unreachable!()
                };
                weights.extend(binding);
                return Some(weights);
            }
        }
        None
    }

    pub(super) fn activate(&mut self) {
        let mut inner = self.inner.borrow_mut();
        if !matches!(inner.state, OptionalSlotState::Kept { .. }) {
            return;
        }
        let OptionalSlotState::Kept { weights, binding, .. } = std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded) else {
            unreachable!()
        };
        inner
            .loader
            .as_deref()
            .expect("kept optional component holds a loader")
            .restore_claims(weights);
        inner.state = OptionalSlotState::Bound { binding };
        inner.lifecycle_epoch = inner.lifecycle_epoch.wrapping_add(1);
    }

    pub(super) fn idle_kept(&mut self, kind: CacheKind, device_store: &seismic::StoreIdentity) {
        let (device_reclaim, host_reclaim) = self.reclaim_policies();
        let mut inner = self.inner.borrow_mut();
        if !matches!(inner.state, OptionalSlotState::Kept { .. }) {
            return;
        }
        let OptionalSlotState::Kept { weights, binding, binding_floors } =
            std::mem::replace(&mut inner.state, OptionalSlotState::Unloaded)
        else {
            unreachable!()
        };
        inner.state = match IdleCache::of(
            kind,
            weights,
            binding,
            binding_floors,
            device_store,
            &device_reclaim,
            &host_reclaim,
        ) {
            Some(cache) => OptionalSlotState::Idle { cache },
            None => OptionalSlotState::Bound { binding: Vec::new() },
        };
    }
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Follow the bank's derived target: each of its holdings
    /// (`ElasticBank::targets`) derived from its store's ledger now
    /// (`experts::derived::derive`), and the one resize toward them begun. Nothing is stored between calls: every call
    /// derives afresh, so the owner calls it at every reading and flight
    /// boundary, and a resize deferred or running is followed again at the
    /// next.
    pub fn follow_cache_targets(
        &mut self,
        bindings: &mut StateBindings,
        wake: crate::CompletionWake,
        slot_wake: crate::CompletionWake,
    ) -> Result<Followed, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            // On Windows WDDM discrete GPUs, DXGI `Budget` is a soft VidMm
            // ceiling with zero hard enforcement — dense resident models must
            // also reclaim `Spare`, yieldable optional `Drafter`, `GraphSlots`,
            // and `Prefix` when DWM/apps squeeze live DXGI headroom below
            // `wddm_local_resident_reserve`.
            if self.resources.ledgers().device().estimate().is_wddm_local() {
                self.wants_idle_class_gap.set(false);
                let _ = self.reclaim_over_bank_ceiling(bindings)?;
            }
            return Ok(Followed::Holds);
        };
        // When no bank resize or async records-pool block release is in flight,
        // reconcile any residual `PoolClass::Records(rank)` `releasing` bytes
        // left behind by an `InFlight` logical yield or a partial-block shrink
        // so `self.releasing` / `shed` / `active_shrink` never leak across turns.
        if !self.resize_held.runs() && bank.running_begun().is_none() {
            for tier in [crate::planning::BankTier::Bank, crate::planning::BankTier::Host] {
                if !bank.records_releasing(tier) {
                    let ledger = self.resources.ledgers().of(tier);
                    ledger.reconcile_pool_releasing(ledger.records_class());
                }
            }
        }
        // Clear any prior gap request before re-deriving; `GraphSlotsReclaimer`
        // sets it again only if synchronous reclaim at this boundary needs a
        // quiet gap to detach `IdleClass` (`CacheKind::GraphSlots`).
        self.wants_idle_class_gap.set(false);
        // Before deriving the next bank move, synchronously reclaim any
        // lower-value yielding caches (`Spare`, `GraphSlots`, `Table`, `Prefix`)
        // and already-free `Records` pool blocks when holdings sit above the
        // elastic bank hold ceiling (`min(bank_hold_ceiling, cap)`). Running
        // this BEFORE `next_bank_move` ensures an over-ceiling store with
        // yielding cache or unreturned `bank_spare` never skips reclamation
        // and loops on doomed `BankMove::Grow` attempts.
        let _ = self.reclaim_over_bank_ceiling(bindings)?;
        let bank = self.family.expert_bank().expect("checked above");
        let next = self.next_bank_move(bank)?;
        if let Some((BankHolding::Experts, BankMove::Shrink { to })) = next {
            return self
                .shrink_expert_bank_to(bindings, BankHolding::Experts, to, wake)
                .map(Followed::Shrank);
        }
        // When an elastic bank has grown enough VRAM slots for a group to fit
        // all of its experts and we are at a quiet step boundary, launch
        // preemptible background rehoming and missing-expert home filling on
        // the bank's storage thread (`0 ms` on the scheduler owner thread)
        // BEFORE shrinking HostTier or growing further.
        let allow_disk_fill = self.requests.is_empty();
        if bank.in_gap() && bank.can_begin_settle_homes(self.resources.ledgers(), allow_disk_fill) {
            let _ = bank.begin_settle_homes(self.resources.ledgers(), allow_disk_fill, wake)?;
            return Ok(Followed::Holds);
        }
        match next {
            None => Ok(Followed::Holds),
            Some((holding, BankMove::Shrink { to })) => self.shrink_expert_bank_to(bindings, holding, to, wake).map(Followed::Shrank),
            Some((holding, BankMove::Grow { to })) => self.grow_expert_bank(holding, to, super::GrowthMode::Serving, wake, slot_wake).map(Followed::Grew),
        }
    }

    /// Harvest a completed background expert-bank rehome pass. Returns `true`
    /// when experts moved/loaded or UMA slab-fault headroom paused the fill,
    /// signalling the scheduler owner to take a fresh memory reading.
    pub fn advance_expert_rehome(&self) -> Result<bool, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            return Ok(false);
        };
        bank.advance_rehome()
    }

    /// Non-blocking preemption signal for any background idle rehome running
    /// on the expert bank's storage thread (called on incoming request
    /// admission or OS memory pressure).
    pub fn stop_expert_rehome(&self) {
        if let Some(bank) = self.family.expert_bank() {
            bank.stop_rehome();
        }
    }

    fn is_bank_whole_resident(&self, bank: &dyn super::ElasticBank) -> bool {
        if bank.all_whole_published() {
            return true;
        }
        match self.expert_bank_plan() {
            Some(plan) => plan.whole_at(bank.slots()),
            None => bank
                .residency()
                .ok()
                .is_some_and(|r| r.slots >= r.ceiling && r.slots > r.floor),
        }
    }

    /// Whether a live wholly-resident (`RunStage::Resident`) expert bank's
    /// device store currently sits past its hold ceiling
    /// (`min(bank_hold_ceiling, cap)` or `bank_reserve_excess > 0`). Returns
    /// `false` for non-banked loads and partial streamed MoEs so `#532`
    /// pass-aligned periodic checkpoints remain active on streamed MoEs.
    pub fn resident_bank_exceeds_headroom(&self) -> bool {
        let Some(bank) = self.family.expert_bank() else {
            return false;
        };
        if !self.is_bank_whole_resident(bank) {
            return false;
        }
        let dev_est = self.resources.ledgers().device().estimate();
        let dev_ceiling = dev_est.bank_hold_ceiling();
        let dev_limit = dev_est.cap().map_or(dev_ceiling, |cap| dev_ceiling.min(cap));
        dev_est.held_now() > dev_limit || dev_est.bank_reserve_excess() > 0
    }

    /// Whether retaining additional unspared prefix checkpoints currently pushes
    /// an elastic expert bank's device store past its hold ceiling
    /// (`min(bank_hold_ceiling, cap)` or `bank_reserve_excess > 0`) while
    /// defending whole residency or outvaluing `CacheKind::Prefix`. Returns
    /// `false` for non-banked loads and for streamed MoEs whose active prefixes
    /// outvalue marginal partial-bank slots.
    pub fn prefix_exceeds_bank_headroom(&self) -> bool {
        let Some(bank) = self.family.expert_bank() else {
            return false;
        };
        let dev_est = self.resources.ledgers().device().estimate();
        let dev_ceiling = dev_est.bank_hold_ceiling();
        let dev_limit = dev_est.cap().map_or(dev_ceiling, |cap| dev_ceiling.min(cap));
        let over_limit = dev_est.held_now() > dev_limit || dev_est.bank_reserve_excess() > 0;
        over_limit && (self.is_bank_whole_resident(bank) || dev_est.prefix_yields_to_bank())
    }

    /// Synchronously reclaim yielding caches (`Spare`, `GraphSlots`, `Table`,
    /// `Prefix`) and flush any already-free whole `Records` pool blocks when
    /// total store holdings or live physical residency sit above the elastic
    /// bank hold ceiling (`min(bank_hold_ceiling, cap)` / `min(pinned_budget, cap)`).
    /// Concludes any pending speculative `Queue::Successor` before reclaiming
    /// `Spare` / `Table` / `Prefix` so `queue_pinned` / `steps_idle()` never
    /// deflect synchronous reclaim into `ReclaimOutcome::Pending` and force
    /// `BankMove::Shrink`. Returns the total bytes reclaimed.
    fn reclaim_over_bank_ceiling(&mut self, bindings: &mut StateBindings) -> Result<u64, DomainError> {
        let mut reclaimed = 0u64;
        let has_bank = self.family.expert_bank().is_some();
        let compute_dev_pressure = |domain: &Self, reclaimed_so_far: u64| {
            let device = domain.resources.ledgers().device();
            let dev_est = device.estimate();
            let dev_ceiling = if has_bank {
                dev_est.bank_hold_ceiling()
            } else {
                dev_est.wddm_resident_budget()
            };
            let dev_limit = dev_est.cap().map_or(dev_ceiling, |cap| dev_ceiling.min(cap));
            let wddm_live_excess = if dev_est.is_wddm_local() {
                domain.domain.device().device_local_headroom().map_or(0, |live| {
                    let reserve = if has_bank {
                        crate::memory::supply::wddm_local_cache_reserve(live.budget)
                    } else {
                        crate::memory::supply::wddm_local_resident_reserve(live.budget)
                    };
                    reserve
                        .saturating_sub(live.left)
                        .saturating_sub(reclaimed_so_far)
                })
            } else {
                0
            };
            let reserve_excess = if has_bank {
                dev_est.bank_reserve_excess()
            } else {
                dev_est.wddm_resident_reserve_excess()
            };
            let dev_over = dev_est
                .held_now()
                .saturating_sub(dev_limit)
                .max(reserve_excess)
                .max(wddm_live_excess);
            let (spare_yields, gs_yields, prefix_yields) = if has_bank {
                (
                    dev_est.releasable_spare() > 0,
                    dev_est.graph_slots_yield_to_bank(),
                    dev_est.prefix_yields_to_bank(),
                )
            } else {
                (
                    dev_est.releasable_spare() > 0 || dev_est.cache_of(CacheKind::Spare) > 0,
                    dev_est.cache_of(CacheKind::GraphSlots) > 0,
                    dev_est.releasable_prefix() > 0,
                )
            };
            (
                dev_over,
                wddm_live_excess,
                spare_yields,
                gs_yields,
                dev_est.cache_of(CacheKind::Table) > 0,
                prefix_yields,
            )
        };
        let (dev_over, wddm_live_excess, spare_yields, _, table_yields, prefix_yields) =
            compute_dev_pressure(self, 0);
        if dev_over > 0 {
            if (spare_yields || table_yields || prefix_yields)
                && matches!(self.queue, super::queue::Queue::Successor(_))
            {
                self.conclude_chain()?;
            }
            // 1. Reclaim zero-cost `Spare` and cheap rebuildable `Table` first.
            if spare_yields || table_yields {
                let device = self.resources.ledgers().device();
                reclaimed = reclaimed.saturating_add(device.reclaim_kinds(
                    dev_over,
                    crate::memory::ledger::ReliefBoundary::BankIdle,
                    |ck| {
                        (spare_yields && ck == CacheKind::Spare)
                            || (table_yields && ck == CacheKind::Table)
                    },
                ));
            }
            let (mut remaining_over, mut gs_yields, mut prefix_yields) = {
                let (over, _, _, gs, _, pfx) = compute_dev_pressure(self, reclaimed);
                (over, gs, pfx)
            };
            if !has_bank {
                // Dense (non-banked) WDDM resident load: yield any resident,
                // runtime-yieldable optional drafter BEFORE detaching warm
                // `IdleClass` (`GraphSlots`) or evicting retained KV `Prefix`
                // (and even when no `GraphSlots`/`Prefix` sit in VRAM).
                if remaining_over > 0 && self.drafter_is_runtime_yieldable() {
                    let freed = self.yield_drafter_under_pressure(bindings, "wddm ceiling")?;
                    if freed > 0 {
                        reclaimed = reclaimed.saturating_add(freed);
                        let (over, _, _, gs, _, pfx) = compute_dev_pressure(self, reclaimed);
                        remaining_over = over;
                        gs_yields = gs;
                        prefix_yields = pfx;
                    }
                }
                if remaining_over > 0 && (gs_yields || prefix_yields) {
                    let device = self.resources.ledgers().device();
                    reclaimed = reclaimed.saturating_add(device.reclaim_kinds(
                        remaining_over,
                        crate::memory::ledger::ReliefBoundary::Idle,
                        |ck| {
                            (gs_yields && ck == CacheKind::GraphSlots)
                                || (prefix_yields && ck == CacheKind::Prefix)
                        },
                    ));
                }
            } else {
                // 2. On banked loads, reclaim lower-value yielding `GraphSlots`
                //    and `Prefix` (`Value <= Value(Bank)`) BEFORE shrinking
                //    `CacheKind::Bank` or yielding the drafter.
                //    `Estimate::yielding_cache()` already assigns these bytes
                //    to `CacheKind::Bank` in `derive_with_device_reserve` /
                //    `grow_room()`, so shrinking `Bank` while leaving yielding
                //    `GraphSlots`/`Prefix` intact creates an endless idle
                //    shrink->regrow sawtooth as `next_bank_move` immediately
                //    regrows back into them. Higher-value caches (`!gs_yields`,
                //    `!prefix_yields`, e.g. hot KV prefixes) are never touched.
                if remaining_over > 0 && (gs_yields || prefix_yields) {
                    let device = self.resources.ledgers().device();
                    reclaimed = reclaimed.saturating_add(device.reclaim_kinds(
                        remaining_over,
                        crate::memory::ledger::ReliefBoundary::BankIdle,
                        |ck| {
                            (gs_yields && ck == CacheKind::GraphSlots)
                                || (prefix_yields && ck == CacheKind::Prefix)
                        },
                    ));
                }
                // 3. Flush any already-free whole `Records` pool blocks
                //    (`bank_spare`) before shrinking live expert slots or
                //    considering a drafter yield.
                if let Some(bank) = self.family.expert_bank() {
                    if !bank.records_releasing(crate::planning::BankTier::Bank) {
                        let device = self.resources.ledgers().device();
                        let after = device.estimate();
                        let remaining = after
                            .bank_reserve_excess()
                            .max(wddm_live_excess.saturating_sub(reclaimed));
                        if remaining > 0 && after.bank_spare() > 0 {
                            reclaimed = reclaimed.saturating_add(
                                bank.return_free_blocks(crate::planning::BankTier::Bank, remaining)?,
                            );
                        }
                    }
                }
                // 4. Only if genuine non-yielding over-ceiling pressure STILL
                //    exceeds all shrinkable elastic `CacheKind::Bank` slots
                //    above `floor` (and any `IdleClass` already waiting on a
                //    quiet gap to detach), shrink elastic `Bank` to `floor` and
                //    yield any resident runtime-yieldable optional drafter.
                //    When elastic `Bank` alone covers the non-yielding excess,
                //    leave the shrink to `next_bank_move` (single-owner target
                //    derivation) so the drafter stays resident and zero
                //    shrink->regrow oscillation occurs.
                let (remaining_over, _, _, _, _, _) = compute_dev_pressure(self, reclaimed);
                let pending_idle = if self.wants_idle_class_gap.get() {
                    let device_store = self.resources.ledgers().device().store();
                    self.idle_class.bytes_in(&device_store)
                } else {
                    0
                };
                let net_over = remaining_over.saturating_sub(pending_idle);
                if net_over > 0 && self.drafter_is_runtime_yieldable() {
                    let bank_cache = self
                        .resources
                        .ledgers()
                        .device()
                        .estimate()
                        .cache_of(CacheKind::Bank);
                    if net_over > bank_cache {
                        if bank_cache > 0 {
                            let bank_freed = self.reclaim_elastic_bank_before_drafter_yield(
                                BankReclaimNeed::Exact(net_over),
                                crate::memory::ledger::ReliefBoundary::BankIdle,
                            )?;
                            reclaimed = reclaimed.saturating_add(bank_freed);
                        }
                        let (still_over, _, _, _, _, _) = compute_dev_pressure(self, reclaimed);
                        if still_over.saturating_sub(pending_idle) > 0 {
                            let freed = self.yield_drafter_under_pressure(bindings, "bank hold ceiling")?;
                            reclaimed = reclaimed.saturating_add(freed);
                        }
                    }
                }
            }
        }
        let separate_host = {
            let ledgers = self.resources.ledgers();
            ledgers.host().store() != ledgers.device().store()
        };
        if separate_host {
            let (host_over, gs_yields, table_yields) = {
                let host = self.resources.ledgers().host();
                let host_est = host.estimate();
                let host_slots = self.family.expert_bank().map_or(0, |b| b.host_slots());
                let has_host_cache = host_est.cache_of(CacheKind::Table) > 0 || host_slots > 0;
                if has_host_cache {
                    let host_limit = host_est
                        .cap()
                        .map_or(host_est.pinned_budget(), |cap| host_est.pinned_budget().min(cap));
                    (
                        host_est.held_now().saturating_sub(host_limit),
                        host_est.graph_slots_yield_to_bank(),
                        host_est.cache_of(CacheKind::Table) > 0,
                    )
                } else {
                    (0, false, false)
                }
            };
            if host_over > 0 && (table_yields || gs_yields) {
                if table_yields && matches!(self.queue, super::queue::Queue::Successor(_)) {
                    self.conclude_chain()?;
                }
                let host = self.resources.ledgers().host();
                reclaimed = reclaimed.saturating_add(host.reclaim_kinds(
                    host_over,
                    crate::memory::ledger::ReliefBoundary::BankIdle,
                    |ck| (table_yields && ck == CacheKind::Table) || (gs_yields && ck == CacheKind::GraphSlots),
                ));
            }
        }
        Ok(reclaimed)
    }

    /// Shrink the state stores and return vacated physical state-pool blocks to
    /// the OS after prefix entries are evicted for the expert bank, registering
    /// `wake` if any pool block drop is asynchronously fenced.
    pub fn release_spare_state(
        &mut self,
        bindings: &mut StateBindings,
        wake: crate::CompletionWake,
    ) -> Result<Yielded, DomainError> {
        let Some(mut unchained) = self.unchained(bindings) else {
            return Ok(Yielded::Nothing);
        };
        let state = self.yield_state(&mut unchained)?;
        if self.state_pools().any(|pool| pool.releasing()) || self.state_pool_release.is_some() {
            self.watch_state_pool_release(wake);
            return Ok(Yielded::Pending);
        }
        if state.released + state.returned > 0 {
            Ok(Yielded::Released { released: state.released, returned: state.returned })
        } else {
            Ok(Yielded::Nothing)
        }
    }

    /// The one resize toward `bank`'s derived targets, at the decode's price
    /// now: a shrink before any growth, filtering out sub-noise partial grows
    /// on small-slot banks so a suppressed growth never starves another
    /// holding (such as the host tier or a table) while deciding every shrink
    /// and growth from the ledger's valuation alone with zero cooldown
    /// hysteresis.
    fn next_bank_move(&self, bank: &dyn super::ElasticBank) -> Result<Option<(BankHolding, BankMove)>, DomainError> {
        let serving = !self.requests.is_empty();
        let now = Instant::now();
        let grow_pauses = self
            .last_grow_pause
            .map(|pause| super::effective_grow_pause_seconds(pause, now));
        let group_class_open = self.group_class.is_some();
        let drafter_yielded = self.drafter_yield.is_yielded();
        self.derive_bank(bank, |derived| {
            // Two single-owner anti-thrash filters on `HostTier`:
            // 1. While a temporary prefill `GroupClass` is open, defer cold
            //    `0 -> N` `HostTier` growth (e.g. a whole bank that transiently
            //    dipped 256 -> 253 for a single prefill): once `GroupClass`
            //    closes moments later, VRAM either regrows back to whole or
            //    stays partial and grows `HostTier` cleanly.
            // 2. While the drafter is temporarily runtime-yielded, retain an
            //    already-warm `HostTier` when `HostRam` has no deficit
            //    (`owed == 0`): restoring the drafter at idle will shrink VRAM
            //    back below whole, and dropping 9+ GB of warm host experts
            //    only to re-allocate and re-read from SSD seconds later stalls
            //    decode by >2 s.
            let filtered: Vec<_> = derived
                .iter()
                .copied()
                .filter(|&(target, slots)| {
                    if group_class_open
                        && matches!(target.holding, BankHolding::Host)
                        && target.at == 0
                        && slots > 0
                    {
                        return false;
                    }
                    if drafter_yielded
                        && matches!(target.holding, BankHolding::Host)
                        && target.at > 0
                        && slots == 0
                        && target.owed == 0
                    {
                        return false;
                    }
                    true
                })
                .collect();
            let mut idle_class_bytes = [0u64; crate::planning::BankTier::COUNT];
            for tier in [crate::planning::BankTier::Bank, crate::planning::BankTier::Host] {
                let store = self.resources.ledgers().of(tier).store();
                idle_class_bytes[tier.index()] = self.idle_class.bytes_in(&store);
            }
            select_bank_move(
                &filtered,
                |tier| self.resources.ledgers().of(tier),
                &self.growth_refused,
                &grow_pauses,
                &idle_class_bytes,
                serving,
                now,
            )
        })
    }

    /// Begin one growth of `holding` to `to`, its derived target
    /// (`ElasticBank::grow`, which takes the growth's cache first via
    /// `Ledger::backing` / `backing_pinned`, synchronously reclaiming any
    /// yielding `Spare`, `GraphSlots`, or `Prefix` in `Value` order).
    fn grow_expert_bank(
        &mut self,
        holding: BankHolding,
        to: u64,
        mode: super::GrowthMode,
        wake: crate::CompletionWake,
        _slot_wake: crate::CompletionWake,
    ) -> Result<BankStep, DomainError> {
        let started = Instant::now();
        // On Linux CUDA unified memory (`Placer::Bank` + `BackendName::Cuda`),
        // growing the expert bank allocates large device slabs from the shared
        // OS page pool, which near memory capacity triggers multi-second Linux
        // direct page reclaim and freezes active GPU decode launches (e.g.
        // 3.76 s mid-decode stalls on DGX Spark). Defer CUDA UMA bank growth
        // until no requests are active (load time and idle gaps); on Metal UMA
        // (e.g. Apple Silicon), allow immediate mid-decode reclaim of freed
        // prefill arena while unpressured, but defer mid-decode growth whenever
        // a boundary cap stands or macOS reports memory pressure (`Warn` /
        // `Critical`) so `Mapping::back()` + `MTLResidencySet::commit()` never
        // stalls active decode or `expert-exchange-pulse` near the wired wall.
        // Shrinks always run immediately under pressure.
        if holding == BankHolding::Experts
            && !self.requests.is_empty()
            && self
                .expert_bank_plan()
                .is_some_and(|plan| plan.placer() == crate::planning::Placer::Bank)
        {
            let backend = self.execution_backend();
            if backend == seismic::BackendName::Cuda {
                return Ok(BankStep::Deferred);
            }
            if backend == seismic::BackendName::Metal {
                let est = self.resources.ledgers().of(crate::planning::BankTier::Bank).estimate();
                let pressured = matches!(
                    est.pressure(),
                    Some(seismic::PressureLevel::Warn | seismic::PressureLevel::Critical)
                );
                if est.cap().is_some() || pressured {
                    return Ok(BankStep::Deferred);
                }
            }
        }
        let bank = self.family.expert_bank().expect("invariant violated: a growth of a load without a bank");
        let bank_tier = match (holding, bank.holding_storage(holding)?) {
            (BankHolding::Experts, crate::planning::BankTier::Bank) => Some(crate::planning::BankTier::Bank),
            (BankHolding::Host, crate::planning::BankTier::Host) => Some(crate::planning::BankTier::Host),
            _ => None,
        };
        if bank_tier.is_some() && self.resources.releasing_slots() {
            return Ok(BankStep::Deferred);
        }
        // `bank.grow` claims via `Ledger::backing` / `backing_pinned`, which
        // synchronously reclaims yielding `Spare`, `GraphSlots`, and `Prefix`
        // in `Value` order. If full `to` still defers because a reclaimer
        // reported `AtFloor` (e.g. pinned prefix slabs) without waiting on an
        // idle-class gap, retry once clamped to immediate headroom so the bank
        // makes partial progress rather than stranding.
        let shared_wake = std::sync::Arc::new(std::sync::Mutex::new(Some(wake)));
        let make_wake = || {
            let shared = std::sync::Arc::clone(&shared_wake);
            crate::CompletionWake::new(move || {
                if let Some(wake) = shared.lock().expect("grow wake").take() {
                    wake.complete();
                }
            })
        };
        let mut step = bank.grow(self.resources.ledgers(), holding, to, mode, make_wake())?;
        if matches!(step, BankStep::Deferred)
            && !self.wants_idle_class_gap.get()
            && !self.resources.releasing_slots()
        {
            if let Some(tier) = bank_tier {
                let targets = bank.targets()?;
                if let Some(t) = targets.iter().find(|t| t.holding == holding) {
                    let ledger = self.resources.ledgers().of(tier);
                    let est = ledger.estimate();
                    let budget = match tier {
                        crate::planning::BankTier::Host => est.pinned_budget(),
                        crate::planning::BankTier::Bank => est.bank_budget(),
                    };
                    let limit = est.cap().map_or(budget, |cap| budget.min(cap));
                    let occupied = est.held_now().max(est.physical_resident());
                    let immediate_headroom = limit
                        .saturating_sub(occupied)
                        .saturating_sub(est.guarantee());
                    let idle_bytes_in_store = self.idle_class.bytes_in(&ledger.store());
                    let mut tried_to = to;
                    if idle_bytes_in_store > 0 && est.graph_slots_yield_to_bank() {
                        let with_idle = immediate_headroom.saturating_add(idle_bytes_in_store);
                        let clamped_with_idle = crate::experts::derived::slots_within(
                            with_idle,
                            (t.at, to),
                            &|s| Ok::<_, std::convert::Infallible>((t.charge)(s)),
                        )
                        .unwrap_or_else(|never| match never {});
                        let clamped_bytes =
                            (t.charge)(clamped_with_idle).saturating_sub((t.charge)(t.at));
                        if clamped_with_idle > t.at
                            && clamped_with_idle < to
                            && clamped_bytes >= t.shape.block_bytes()
                        {
                            tried_to = clamped_with_idle;
                            step = bank.grow(
                                self.resources.ledgers(),
                                holding,
                                clamped_with_idle,
                                mode,
                                make_wake(),
                            )?;
                        }
                    }
                    if matches!(step, BankStep::Deferred)
                        && !self.wants_idle_class_gap.get()
                        && !self.resources.releasing_slots()
                    {
                        let clamped = crate::experts::derived::slots_within(
                            immediate_headroom,
                            (t.at, tried_to),
                            &|s| Ok::<_, std::convert::Infallible>((t.charge)(s)),
                        )
                        .unwrap_or_else(|never| match never {});
                        let clamped_bytes = (t.charge)(clamped).saturating_sub((t.charge)(t.at));
                        if clamped > t.at
                            && clamped < tried_to
                            && clamped_bytes >= t.shape.block_bytes()
                        {
                            step = bank.grow(
                                self.resources.ledgers(),
                                holding,
                                clamped,
                                mode,
                                make_wake(),
                            )?;
                        }
                    }
                }
            }
        }
        if let BankStep::Begun(tier) = step {
            self.resize_held.begin(tier, started);
            self.pending_grow_seconds[tier.index()] = Some(started.elapsed().as_secs_f64());
        }
        Ok(step)
    }

    /// Begin one shrink of `holding` to `to`, its derived target
    /// (`ElasticBank::shrink`), the queued steps orphaned first, as they
    /// may name records it retires; its memory is released at later flight
    /// boundaries ([`Self::advance_expert_bank`]), `wake` completed as it
    /// progresses. Where decode graphs are recorded ahead (CUDA's), the
    /// shrink's step records no graph: the decode launch's were recorded as
    /// its slots were made (`NativeGraphPool::grow`); elsewhere it records
    /// its graphs at first use, as any new shape's. A
    /// load without an elastic bank is at its limit. While a chain is under
    /// way ([`Self::chain_holder`]) nothing begins: its queued chunks are its
    /// holder's to claim, never orphaned, so the shrink is deferred
    /// ([`BankStep::Deferred`]) and its caller decides again once the chain
    /// ends.
    pub(crate) fn shrink_expert_bank_to(
        &mut self,
        bindings: &mut StateBindings,
        holding: BankHolding,
        to: u64,
        wake: crate::CompletionWake,
    ) -> Result<BankStep, DomainError> {
        let started = std::time::Instant::now();
        let Some(bank) = self.family.expert_bank() else {
            return Ok(BankStep::AtLimit);
        };
        let step = match self.unchained(bindings) {
            None => BankStep::Deferred,
            Some(_) => {
                let experts = self.measures.as_ref().and_then(|measures| measures.experts.as_ref());
                let queue_pinned = &self.queue_pinned;
                bank.shrink(
                    holding,
                    to,
                    &mut || {
                        let out = self.queue.conclude(&mut self.requests, experts, Some(bank));
                        queue_pinned.set(false);
                        out
                    },
                    wake,
                )?
            }
        };
        match step {
            BankStep::Begun(tier) => {
                self.resize_held.begin(tier, started);
                self.shrink_step = true;
            }
            _ => self.resize_held.hold(started, super::HeldSource::Decision),
        }
        Ok(step)
    }

    /// A round served: a decode step counts a use of the bank's slots.
    pub fn served_round(&mut self, decode: bool) {
        if decode {
            self.served.borrow_mut().decode_steps += 1;
        }
    }

    /// A request arrived, its input encoded by the vision projector where
    /// `vision`: a use of the drafter, and of the projector with images.
    pub fn served_request(&mut self, vision: bool) {
        let mut served = self.served.borrow_mut();
        served.requests = served.requests.saturating_add(1);
        served.drafter += u64::from(self.head_component.imported());
        served.vision += u64::from(vision && self.vision_component.imported());
    }

    /// The slots the bank and its host tier hold now, as the decode
    /// prices them.
    fn held_slots(&self) -> Result<Option<magnitude_cost_model::HeldSlots>, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            return Ok(None);
        };
        if let Some(plan) = self.expert_bank_plan() {
            let slots = if bank.all_whole_published() {
                bank.slots().max(plan.max_slots())
            } else {
                bank.slots()
            };
            return Ok(Some(plan.held_slots_runtime(slots, bank.host_slots())));
        }
        let count = |value: u64| usize::try_from(value).expect("invariant violated: a bank's slots exceed the host's");
        Ok(Some(magnitude_cost_model::HeldSlots::tiered(count(bank.slots()), count(bank.host_slots()))))
    }

    /// The workload prior of the load's planned context and limits
    /// (`planning::Prior`).
    fn prior(&self) -> Result<magnitude_cost_model::Prior, DomainError> {
        let context = self.execution.resources().target_state().context_rows as u64;
        crate::planning::prior(context, self.execution.policy().limits())
            .map_err(|error| DomainError::invariant(format!("the workload prior: {error}")))
    }

    /// Value each kind of the load's cache on its stores' ledgers
    /// (`Cached::value`), the seconds a holding saves per byte times its uses
    /// since it was retained (`Value::recompute`), no time decay:
    /// - the bank's slots above its floor: the decode step they save, at
    ///   the decode's price, over the decode steps served (`ElasticBank::value`);
    /// - the retained prefixes: the prefill of the tokens the entry worth
    ///   least saves, at the prefill rate the load's step prices, over its
    ///   hits (at least 1, since a freshly retained prefix has already paid
    ///   its prefill), `prefix` (its holder's figures: saved tokens and hits);
    /// - an idle drafter or projector: the read of its weights a use would
    ///   pay again, along the model store's read line, over its uses.
    /// A kind whose figures are not priced yet keeps the ledger's value of a
    /// new entry.
    pub fn value_cache(&mut self, prefix: Option<PrefixValuation>) -> Result<(), DomainError> {
        let mut held_step_seconds = None;
        if let Some(bank) = self.family.expert_bank() {
            let device_ledger = self.resources.ledgers().device().clone();
            // Value the bank over the session's observed decode steps so it is
            // compared against `CacheKind::GraphSlots` (`IdleClass`, priced over
            // `prompt_groups`) on the actual observed workload rather than
            // permanently pinning to `prompt_groups * (context / 2)` (which on
            // 64K-262K models overvalues the bank by 100x-500x). Only at decode
            // start before the first decode step (`decode_steps == 0` with
            // `prompt_groups > 0`) fall back to a bounded single-turn prior so
            // `Bank` is not priced at `Value::NONE`.
            let served_snapshot = *self.served.borrow();
            let prior = self.prior()?;
            let prior_turn_steps = prior.decode_steps().min(prior.region_rows).max(1);
            let bank_uses = if served_snapshot.decode_steps > 0 {
                served_snapshot.decode_rows.max(served_snapshot.decode_steps)
            } else if served_snapshot.prompt_groups > 0 {
                prior_turn_steps
            } else {
                0
            };
            // `CacheKind::Prefix` is valued per retained entry (`hits.max(1)`),
            // not cumulatively across all turns, so its marginal bank
            // counterfactual and partial-bank eviction value must be priced
            // over a commensurate per-request decode horizon
            // (`bank_uses / max(prompt_groups, requests)`) rather than
            // unbounded lifetime cumulative `bank_uses`.
            let prefix_turns = served_snapshot.prompt_groups.max(served_snapshot.requests);
            let prefix_bank_uses = if prefix_turns == 0 {
                bank_uses
            } else {
                bank_uses.div_ceil(prefix_turns).max(1)
            };
            let read_line = self
                .expert_measures()
                .and_then(|measures| measures.read.measured().copied());
            let max_launch_rows = self.execution.policy().limits().max_launch_rows as u64;
            let eviction_ssd_seconds =
                |plan: &crate::planning::ExpertBankPlan, lo_slots: u64, hi_slots: u64, host_slots: u64| -> f64 {
                    if plan.whole_at(lo_slots) || hi_slots <= lo_slots {
                        return 0.0;
                    }
                    let Some(line) = read_line else {
                        return 0.0;
                    };
                    let max_slots = plan.max_slots();
                    let before_ssd = max_slots.saturating_sub(hi_slots.saturating_add(host_slots));
                    let after_ssd = max_slots.saturating_sub(lo_slots.saturating_add(host_slots));
                    let added_ssd_slots = after_ssd.saturating_sub(before_ssd);
                    if added_ssd_slots == 0 {
                        return 0.0;
                    }
                    let charge = |slots| {
                        plan.resident_charge(slots)
                            .expect("invariant violated: a bank plan charges every size within its ceiling")
                    };
                    let added_ssd_bytes = charge(hi_slots)
                        .saturating_sub(charge(hi_slots.saturating_sub(added_ssd_slots)));
                    if added_ssd_bytes == 0 {
                        return 0.0;
                    }
                    let pass_rows = plan.places.saturating_mul(max_launch_rows).max(1);
                    let prefill_passes = prior.prefill_tokens().div_ceil(pass_rows).max(1);
                    // Streaming `added_ssd_bytes` across every prefill pass of
                    // one prior prompt plus one SSD refill to restore the
                    // evicted slots.
                    line.seconds(added_ssd_bytes) * (prefill_passes.saturating_add(1) as f64)
                };
            let mut bank_whole_saved: Option<(f64, std::num::NonZeroU64)> = None;
            let mut whole_resident_defense: Option<Value> = None;
            let mut marginal_evict_defense_gs: Option<Value> = None;
            let mut marginal_evict_defense_prefix: Option<Value> = None;
            if let Some(bytes) = std::num::NonZeroU64::new(device_ledger.estimate().cache_of(CacheKind::Bank)) {
                if let Some(held) = self.held_slots()? {
                    let floor_held = match self.expert_bank_plan() {
                        Some(plan) => plan.held_slots_runtime(plan.floor(), bank.host_slots()),
                        None => {
                            let floor = usize::try_from(bank.residency()?.floor)
                                .expect("invariant violated: a bank's floor exceeds the host's");
                            let host = usize::try_from(bank.host_slots())
                                .expect("invariant violated: a bank's host slots exceed the host's");
                            magnitude_cost_model::HeldSlots::tiered(floor, host)
                        }
                    };
                    if let Some(at_held) = self.decode_step_seconds(&held)? {
                        let saved = if floor_held == held {
                            0.0
                        } else {
                            held_step_seconds = Some(at_held);
                            self.decode_step_seconds(&floor_held)?
                                .expect("cached decode_price is available")
                                - at_held
                        };
                        let marginal_evict = self
                            .expert_bank_plan()
                            .and_then(|plan| {
                                let current = bank.slots();
                                let floor = plan.floor();
                                if current <= floor {
                                    return None;
                                }
                                let at_held = held_step_seconds?;
                                let charge = |slots| {
                                    plan.resident_charge(slots)
                                        .expect("invariant violated: a bank plan charges every size within its ceiling")
                                };
                                let cur_charge = charge(current);
                                let block = plan.tier_block_bytes(crate::planning::BankTier::Bank).max(1);
                                let target_charge = cur_charge.saturating_sub(block);
                                let below = crate::experts::derived::slots_within(
                                    target_charge.saturating_sub(charge(floor)),
                                    (floor, current - 1),
                                    &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                                )
                                .unwrap_or_else(|never| match never {});
                                let evict_bytes = std::num::NonZeroU64::new(cur_charge.saturating_sub(charge(below)))?;
                                let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                                let below_held = plan.held_slots_runtime(below, host_slots);
                                Some((below, host_slots, below_held, at_held, evict_bytes))
                            })
                            .map(|(below, host_slots, below_held, at_held, evict_bytes)| -> Result<_, DomainError> {
                                let at_below = self
                                    .decode_step_seconds(&below_held)?
                                    .expect("cached decode_price is available");
                                let evict_saved = (at_below - at_held).max(0.0);
                                Ok(Some((below, host_slots, evict_saved, evict_bytes)))
                            })
                            .transpose()?
                            .flatten();
                        bank_whole_saved = Some((saved.max(0.0), bytes));
                        let whole_resident_plan = self
                            .expert_bank_plan()
                            .filter(|plan| bank.all_whole_published() || plan.whole_at(bank.slots()));
                        let fake_whole_resident =
                            self.expert_bank_plan().is_none() && self.is_bank_whole_resident(bank);
                        if let Some(plan) = whole_resident_plan {
                            // Defending a live `RunStage::Resident` bank from
                            // being kicked to SSD prices the full serving
                            // workload's decode + prefill SSD streaming +
                            // refill cost (`prior.decode_steps()` floor), so
                            // `plan_relief`, `admit_units`, and
                            // `reclaim_over_bank_ceiling` drop cold/unhit
                            // prefixes before breaking whole residency.
                            let current = bank.slots();
                            let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                            let defense_uses = bank_uses.max(prior.decode_steps()).max(1);
                            let whole_ssd = eviction_ssd_seconds(plan, plan.floor(), current, host_slots);
                            let whole_val = Value::per_byte(
                                (saved.max(0.0) * defense_uses as f64 + whole_ssd).max(0.0),
                                bytes,
                            );
                            whole_resident_defense = Some(whole_val);
                            let mut val = whole_val;
                            if let Some((below, host_slots, evict_saved, evict_bytes)) = marginal_evict {
                                let block_ssd = eviction_ssd_seconds(plan, below, current, host_slots);
                                let block_gs_val = Value::per_byte(
                                    (evict_saved * defense_uses as f64 + block_ssd).max(0.0),
                                    evict_bytes,
                                );
                                marginal_evict_defense_gs = Some(block_gs_val);
                                marginal_evict_defense_prefix = Some(block_gs_val.max(whole_val));
                                val = val.max(block_gs_val);
                            } else {
                                marginal_evict_defense_gs = Some(whole_val);
                                marginal_evict_defense_prefix = Some(whole_val);
                            }
                            bank.value(val);
                        } else if fake_whole_resident {
                            let defense_uses = bank_uses.max(prior.decode_steps()).max(1);
                            let prefill_passes = prior
                                .prefill_tokens()
                                .div_ceil(max_launch_rows.max(1))
                                .max(1);
                            let whole_ssd = read_line.map_or(0.0, |line| {
                                line.seconds(bytes.get()) * (prefill_passes.saturating_add(1) as f64)
                            });
                            let whole_val = Value::per_byte(
                                (saved.max(0.0) * defense_uses as f64 + whole_ssd).max(0.0),
                                bytes,
                            );
                            whole_resident_defense = Some(whole_val);
                            bank.value(whole_val);
                        } else {
                            // Partial streamed bank (`!whole_resident`): shrinking
                            // drops only the marginal tail block, and relief /
                            // admission competes directly against per-entry
                            // `CacheKind::Prefix`. Price `bank.value(...)` on the
                            // commensurate per-turn horizon (`prefix_bank_uses`)
                            // instead of unbounded lifetime `bank_uses` so
                            // sustained multi-turn decoding cannot permanently
                            // make partial streamed `Bank` dominate active
                            // `Prefix` in `plan_relief_excluding` or
                            // `reclaim_candidates`, while keeping
                            // `marginal_evict_defense_gs` on `bank_uses`
                            // commensurate with `GraphSlots`'s `prompt_groups`.
                            let partial_val = if let Some(plan) = self.expert_bank_plan() {
                                if let Some((below, host_slots, evict_saved, evict_bytes)) = marginal_evict {
                                    let block_ssd = eviction_ssd_seconds(plan, below, bank.slots(), host_slots);
                                    marginal_evict_defense_gs = Some(Value::per_byte(
                                        (evict_saved * bank_uses.max(1) as f64 + block_ssd).max(0.0),
                                        evict_bytes,
                                    ));
                                    let prefix_defense = Value::per_byte(
                                        (evict_saved * prefix_bank_uses.max(1) as f64 + block_ssd).max(0.0),
                                        evict_bytes,
                                    );
                                    marginal_evict_defense_prefix = Some(prefix_defense);
                                    if prefix_bank_uses > 0 {
                                        prefix_defense
                                    } else {
                                        Value::per_byte(block_ssd.max(0.0), evict_bytes)
                                    }
                                } else {
                                    Value::recompute(saved.max(0.0), prefix_bank_uses, bytes)
                                }
                            } else {
                                Value::recompute(saved.max(0.0), prefix_bank_uses, bytes)
                            };
                            bank.value(partial_val);
                        }
                    }
                }
            }
            // Price the marginal value of bank growth separately for each
            // evictable cache kind (`GraphSlots` and `Prefix`) on the device
            // store, using `Estimate::bank_growth_room` (the exact admissible
            // growth room including unwired-UMA immediate supply, critical/harm
            // `grows` gate, peak guarantee, and `prefill_idle_class_bytes`).
            // Published unconditionally once per valuation so unavailable
            // observations (`decode_price == None`) never leave a stale price.
            let (gs_marginal, prefix_marginal) = if let Some(plan) = self.expert_bank_plan() {
                let charge = |slots| {
                    plan.resident_charge(slots)
                        .expect("invariant violated: a bank plan charges every size within its ceiling")
                };
                let est = device_ledger.estimate();
                let prefill_reserve = plan.prefill_idle_class_bytes;
                let parked_drafter_bytes = self.head_component.parked_bytes();
                let base_room = est
                    .bank_growth_room(0, false, prefill_reserve)
                    .saturating_sub(parked_drafter_bytes);
                let floor = plan.floor();
                let current = bank.slots().max(floor);
                let floor_charge = charge(floor);
                let current_charge = charge(current);
                let current_above_floor = current_charge.saturating_sub(floor_charge);
                let reserve_excess = est.bank_reserve_excess();
                let free_base = crate::experts::derived::slots_within(
                    base_room,
                    (current, plan.ceiling),
                    &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                )
                .unwrap_or_else(|never| match never {});
                // Also evaluate the retention counterfactual: when `C + Bank + V`
                // exceeds `bank_budget()` (or `cap()` / `bank_hold_ceiling()`),
                // keeping victim cache `V` forces the bank to shrink from
                // `current` down to `hold_without`, while evicting `V` defends
                // `hold_with_victim` (and may also unlock growth up to
                // `with_victim_grow`). Pricing `[lo_slots, hi_slots]`
                // continuously across hold and growth prevents marginal value
                // from collapsing to `Value::NONE` the instant the bank reaches
                // `bank_budget()`.
                let hold_room_0 = est
                    .hold_room_with(0)
                    .min(current_above_floor.saturating_sub(reserve_excess));
                let hold_without = crate::experts::derived::slots_within(
                    hold_room_0,
                    (floor, current),
                    &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                )
                .unwrap_or_else(|never| match never {});
                let releasable_gs = self.idle_class.bytes().min(est.cache_of(CacheKind::GraphSlots));
                let prefix_total = est
                    .releasable_prefix()
                    .saturating_add(est.prefix_unlocked_spare());
                if current >= plan.ceiling && hold_without >= current {
                    // Already at ceiling (`RunStage::Resident` when whole) and
                    // currently fitting: never publish `Some(Value::NONE)` so a
                    // subsequent budget drop, `other_cache` rise, or prefill
                    // `GroupClass` claim sees the bank's genuine eviction
                    // defense value instead of `0.0`.
                    (
                        Some(marginal_evict_defense_gs.unwrap_or(Value::NONE)),
                        Some(marginal_evict_defense_prefix.unwrap_or(Value::NONE)),
                    )
                } else if releasable_gs == 0 && prefix_total == 0 {
                    (
                        Some(marginal_evict_defense_gs.unwrap_or(Value::NONE)),
                        Some(marginal_evict_defense_prefix.unwrap_or(Value::NONE)),
                    )
                } else if free_base >= plan.ceiling && hold_without >= current {
                    (Some(Value::NONE), Some(Value::NONE))
                } else {
                    // On discrete tiered devices, device-store eviction leaves
                    // `host_slots` fixed; on UMA (`!plan.tiered()`), `host_slots`
                    // is 0 (`HeldSlots::unified`).
                    let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                    let host_reload_seconds = if plan.tiered() && host_slots > 0 {
                        plan.host_charge(host_slots)
                            .ok()
                            .zip(read_line)
                            .map_or(0.0, |(host_bytes, line)| line.seconds(host_bytes))
                    } else {
                        0.0
                    };
                    let history_held = self.state_slabs.history_prefix_held();
                    let recurrent_held = self.state_slabs.recurrent_prefix_held();
                    let min_history_path_bytes = prefix
                        .filter(|v| v.total_history_tokens > 0 && history_held > 0)
                        .map_or(0, |v| {
                            ((u128::from(history_held) * u128::from(v.min_history_path_tokens))
                                / u128::from(v.total_history_tokens)) as u64
                        });
                    let lo_slots = if hold_without < current { hold_without } else { free_base };
                    let lo_held = plan.held_slots_runtime(lo_slots, host_slots);
                    if let Some(at_lo) = self.decode_step_seconds(&lo_held)? {
                        // Price the physically surrendered victim extent:
                        // - `GraphSlots` (`evicts_graph_slots = true`) releases whole
                        //   (`release_unit == victim_bytes`).
                        // - `Prefix` (`evicts_graph_slots = false`) drops whole retained
                        //   prefix entries (or whole shared history paths when the
                        //   shortfall exceeds `RecurrentState` holdings), so even a
                        //   1-byte shortfall pays at least one full `release_unit`!
                        let marginal_for = |victim_bytes: u64, release_unit: u64, evicts_graph_slots: bool, uses: u64| -> Result<(Value, u64), DomainError> {
                            if victim_bytes == 0 {
                                return Ok((Value::NONE, lo_slots));
                            }
                            let with_victim_room = est
                                .bank_growth_room(victim_bytes, evicts_graph_slots, prefill_reserve)
                                .saturating_sub(parked_drafter_bytes);
                            let with_victim_grow = crate::experts::derived::slots_within(
                                with_victim_room,
                                (current, plan.ceiling),
                                &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let hold_room_v = est.hold_room_with(victim_bytes).min(
                                current_above_floor
                                    .saturating_sub(reserve_excess.saturating_sub(victim_bytes)),
                            );
                            let hold_with_victim = crate::experts::derived::slots_within(
                                hold_room_v,
                                (floor, current),
                                &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let hi_slots = hold_with_victim.max(with_victim_grow);
                            if hi_slots <= lo_slots {
                                return Ok((Value::NONE, hi_slots));
                            }
                            let surrendered = if evicts_graph_slots {
                                victim_bytes
                            } else if hi_slots > current {
                                let needed_growth = charge(hi_slots).saturating_sub(current_charge);
                                let unit = if needed_growth > recurrent_held && min_history_path_bytes > 0 {
                                    release_unit.max(min_history_path_bytes).min(victim_bytes)
                                } else {
                                    release_unit
                                };
                                est.min_prefix_release(needed_growth, victim_bytes, unit, prefill_reserve)
                                    .unwrap_or(0)
                            } else {
                                let target_above_floor = charge(hi_slots).saturating_sub(floor_charge);
                                let unit = if target_above_floor > recurrent_held && min_history_path_bytes > 0 {
                                    release_unit.max(min_history_path_bytes).min(victim_bytes)
                                } else {
                                    release_unit
                                };
                                est.min_prefix_hold_release(target_above_floor, victim_bytes, unit)
                                    .unwrap_or(0)
                            };
                            let Some(bytes) = std::num::NonZeroU64::new(surrendered) else {
                                return Ok((Value::NONE, hi_slots));
                            };
                            let victim_held = plan.held_slots_runtime(hi_slots, host_slots);
                            let at_victim = self
                                .decode_step_seconds(&victim_held)?
                                .expect("cached decode_price is available");
                            let saved = (at_lo - at_victim).max(0.0);
                            if lo_slots < current {
                                // Defending live bank slots against eviction:
                                // only a whole-resident (`RunStage::Resident`)
                                // bank uses the full serving-workload
                                // `prior.decode_steps()` floor; partial
                                // streamed banks stay on their commensurate
                                // horizon (`uses`: `bank_uses` for
                                // `GraphSlots`, per-turn `prefix_bank_uses` for
                                // `Prefix`), plus any genuinely added SSD spill
                                // cost.
                                let defending_whole = (bank.all_whole_published() || plan.whole_at(current))
                                    && !plan.whole_at(lo_slots)
                                    && (plan.whole_at(hi_slots) || hi_slots >= current);
                                let effective_uses = if defending_whole {
                                    uses.max(prior.decode_steps()).max(1)
                                } else {
                                    uses.max(1)
                                };
                                let ssd_cost = eviction_ssd_seconds(plan, lo_slots, hi_slots, host_slots);
                                let net_saved_total = (saved * effective_uses as f64 + ssd_cost).max(0.0);
                                let mut val = Value::per_byte(net_saved_total, bytes);
                                if defending_whole && !evicts_graph_slots {
                                    if let Some(whole_defense) = whole_resident_defense {
                                        val = val.max(whole_defense);
                                    }
                                }
                                return Ok((val, hi_slots));
                            }
                            // Crossing the `Streamed -> Resident` cliff (`whole_at(hi_slots)`)
                            // accelerates every future decode step across all turns when
                            // competing against idle `GraphSlots` (`evicts_graph_slots`).
                            // Against active `Prefix` (`!evicts_graph_slots`), keep the
                            // per-turn horizon `uses` AND deduct measured `HostTier` SSD
                            // reload cost so transient idle excursions never wipe deep
                            // conversation history or thrash a warm `HostTier`.
                            let effective_uses = if evicts_graph_slots && !plan.whole_at(lo_slots) && plan.whole_at(hi_slots) {
                                bank_uses.max(uses).max(1)
                            } else {
                                uses.max(1)
                            };
                            let teardown_penalty = if !evicts_graph_slots
                                && hi_slots > current
                                && !plan.whole_at(current)
                                && plan.whole_at(hi_slots)
                            {
                                host_reload_seconds
                            } else {
                                0.0
                            };
                            let net_saved_total = (saved * effective_uses as f64 - teardown_penalty).max(0.0);
                            Ok((Value::per_byte(net_saved_total, bytes), hi_slots))
                        };
                        let prefix_entry = self.retained_entry_bytes().min(prefix_total);
                        let prefix_unit = if prefix_entry > 0 { prefix_entry } else { prefix_total };
                        let (mut gs_val, gs_hi) = marginal_for(releasable_gs, releasable_gs, true, bank_uses)?;
                        let (mut prefix_val, prefix_hi) = marginal_for(prefix_total, prefix_unit, false, prefix_bank_uses)?;
                        // Non-convex `Streamed -> Resident` cliff coalition: when
                        // the bank's ceiling reaches `RunStage::Resident`
                        // (`plan.whole_at(plan.ceiling)`) and both `GraphSlots` and
                        // `Prefix` are held simultaneously, neither cache alone may
                        // unlock `whole` even though evicting both together does.
                        // Price the coalition only when neither cache alone reaches
                        // `whole` and both contribute (`prefix_needed > 0`), so
                        // warm `Prefix` is never elevated when `GraphSlots` alone
                        // already unlocks `RunStage::Resident`.
                        if releasable_gs > 0
                            && prefix_total > 0
                            && !plan.whole_at(lo_slots)
                            && !plan.whole_at(gs_hi)
                            && !plan.whole_at(prefix_hi)
                            && plan.whole_at(plan.ceiling)
                        {
                            let combined_bytes = releasable_gs.saturating_add(prefix_total);
                            let combined_room = est
                                .bank_growth_room(combined_bytes, true, prefill_reserve)
                                .saturating_sub(parked_drafter_bytes);
                            let combined_grow = crate::experts::derived::slots_within(
                                combined_room,
                                (current, plan.ceiling),
                                &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let combined_hold = crate::experts::derived::slots_within(
                                est.hold_room_with(combined_bytes),
                                (floor, current),
                                &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let combined_hi = combined_hold.max(combined_grow);
                            if combined_hi > lo_slots && plan.whole_at(combined_hi) {
                                let prefix_needed = if combined_hi > current {
                                    let needed_growth = charge(combined_hi).saturating_sub(current_charge);
                                    let gs_room = est
                                        .bank_growth_room(releasable_gs, true, prefill_reserve)
                                        .saturating_sub(parked_drafter_bytes);
                                    let residual = needed_growth.saturating_sub(gs_room);
                                    if residual == 0 {
                                        0
                                    } else {
                                        est.min_prefix_release(residual, prefix_total, prefix_unit, prefill_reserve)
                                            .unwrap_or(prefix_total)
                                    }
                                } else {
                                    let target_above_floor = charge(combined_hi).saturating_sub(floor_charge);
                                    if est.hold_room_with(releasable_gs) >= target_above_floor {
                                        0
                                    } else {
                                        est.min_prefix_hold_release(target_above_floor, prefix_total, prefix_unit)
                                            .unwrap_or(prefix_total)
                                    }
                                };
                                if prefix_needed > 0 {
                                    if let Some(total_surrendered) =
                                        std::num::NonZeroU64::new(releasable_gs.saturating_add(prefix_needed))
                                    {
                                        let whole_held = plan.held_slots_runtime(combined_hi, host_slots);
                                        let at_whole = self
                                            .decode_step_seconds(&whole_held)?
                                            .expect("cached decode_price is available");
                                        let saved = (at_lo - at_whole).max(0.0);
                                        if saved > 0.0 {
                                            let cliff_val_gs = Value::recompute(saved, bank_uses.max(1), total_surrendered);
                                            gs_val = gs_val.max(cliff_val_gs);
                                            let teardown_penalty = if combined_hi > current && !plan.whole_at(current) {
                                                host_reload_seconds
                                            } else {
                                                0.0
                                            };
                                            let net_saved_prefix =
                                                (saved * prefix_bank_uses.max(1) as f64 - teardown_penalty).max(0.0);
                                            if net_saved_prefix > 0.0 {
                                                let cliff_val_prefix = Value::per_byte(net_saved_prefix, total_surrendered);
                                                prefix_val = prefix_val.max(cliff_val_prefix);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        (Some(gs_val), Some(prefix_val))
                    } else {
                        (Some(Value::NONE), Some(Value::NONE))
                    }
                }
            } else {
                let prefix_fallback = whole_resident_defense.or_else(|| {
                    bank_whole_saved
                        .map(|(saved, bytes)| Value::recompute(saved, prefix_bank_uses, bytes))
                });
                (None, prefix_fallback)
            };
            device_ledger.set_bank_marginal_values(gs_marginal, prefix_marginal);
            let host_ledger = self.resources.ledgers().host();
            if host_ledger.store() != device_ledger.store() {
                let host_gs_marginal = if let Some(plan) = self.expert_bank_plan() {
                    if let Some(host_ceiling) = plan.host_ceiling().filter(|&c| c > 0) {
                        let host_charge = |slots| {
                            plan.host_charge(slots)
                                .expect("invariant violated: a bank plan charges every host size within its ceiling")
                        };
                        let host_est = host_ledger.estimate();
                        let host_prefill = plan.prefill_idle_host_bytes;
                        let base_room = host_est.pinned_bank_growth_room(0, false, host_prefill);
                        let current_host = bank.host_slots();
                        let free_base = crate::experts::derived::slots_within(
                            base_room,
                            (current_host, host_ceiling),
                            &|s| Ok::<_, std::convert::Infallible>(host_charge(s)),
                        )
                        .unwrap_or_else(|never| match never {});
                        let hold_without = crate::experts::derived::slots_within(
                            host_est.pinned_hold_room_with(0),
                            (0, current_host),
                            &|s| Ok::<_, std::convert::Infallible>(host_charge(s)),
                        )
                        .unwrap_or_else(|never| match never {});
                        let releasable_gs = self.idle_class.bytes().min(host_est.cache_of(CacheKind::GraphSlots));
                        if (free_base >= host_ceiling && hold_without >= current_host) || releasable_gs == 0 {
                            Some(Value::NONE)
                        } else {
                            let total_gs = self.idle_class.bytes();
                            let lo_host = if hold_without < current_host { hold_without } else { free_base };
                            let with_victim_room =
                                host_est.pinned_bank_growth_room(releasable_gs, true, host_prefill);
                            let with_victim_grow = crate::experts::derived::slots_within(
                                with_victim_room,
                                (current_host, host_ceiling),
                                &|s| Ok::<_, std::convert::Infallible>(host_charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let hold_with_victim = crate::experts::derived::slots_within(
                                host_est.pinned_hold_room_with(releasable_gs),
                                (0, current_host),
                                &|s| Ok::<_, std::convert::Infallible>(host_charge(s)),
                            )
                            .unwrap_or_else(|never| match never {});
                            let hi_host = hold_with_victim.max(with_victim_grow);
                            let value = if hi_host <= lo_host {
                                Value::NONE
                            } else if let Some(bytes) = std::num::NonZeroU64::new(total_gs) {
                                let lo_held = plan.held_slots_runtime(bank.slots(), lo_host);
                                if let Some(at_lo) = self.decode_step_seconds(&lo_held)? {
                                    let victim_held = plan.held_slots_runtime(bank.slots(), hi_host);
                                    let at_victim = self
                                        .decode_step_seconds(&victim_held)?
                                        .expect("cached decode_price is available");
                                    let saved = (at_lo - at_victim).max(0.0);
                                    Value::recompute(saved, bank_uses.max(1), bytes)
                                } else {
                                    Value::NONE
                                }
                            } else {
                                Value::NONE
                            };
                            Some(value)
                        }
                    } else {
                        Some(Value::NONE)
                    }
                } else {
                    None
                };
                host_ledger.set_bank_marginal_values(host_gs_marginal, None);
            }
        }
        self.value_idle_class();
        if let Some(prefix_val) = prefix {
            let rates = match held_step_seconds {
                Some(seconds) => self.serving_prior_at(Some(seconds))?,
                None => self.serving_prior()?,
            };
            if let Some(rates) = rates {
                self.served.borrow_mut().record_prior_prefill_rate(rates.prefill_tokens_per_s);
            }
            let seconds_per_token = self.served.borrow().effective_prefill_seconds_per_token();
            let history_row_bytes = history_bytes_per_token(self.execution.resources());
            let retained_entry_bytes = self.retained_entry_bytes();
            let slabs_rc = self.state_slabs.weak().upgrade();
            if let Some(slabs_rc) = slabs_rc {
                apply_prefix_valuation(
                    &slabs_rc.borrow(),
                    Some(prefix_val),
                    seconds_per_token,
                    history_row_bytes,
                    retained_entry_bytes,
                );
            }
        }
        let read = self.expert_measures().and_then(|measures| measures.read.measured().copied());
        let served = *self.served.borrow();
        if let Some(bytes) = self.head_component.idle_bytes().and_then(std::num::NonZeroU64::new) {
            let read_seconds = read.map_or(0.0, |line| line.seconds(bytes.get()));
            let reload_seconds = served.drafter_import_seconds.max(read_seconds);
            if reload_seconds > 0.0 {
                self.head_component.value_idle(Value::recompute(reload_seconds, served.drafter.max(1), bytes));
            }
        }
        if let Some(bytes) = self.vision_component.idle_bytes().and_then(std::num::NonZeroU64::new) {
            let read_seconds = read.map_or(0.0, |line| line.seconds(bytes.get()));
            let reload_seconds = served.vision_import_seconds.max(read_seconds);
            if reload_seconds > 0.0 {
                self.vision_component.value_idle(Value::recompute(reload_seconds, served.vision.max(1), bytes));
            }
        }
        Ok(())
    }

    /// Value idle `CacheKind::GraphSlots` on the ledger from its measured
    /// rebuild time over prompt groups served, in the same seconds-per-byte
    /// units as `CacheKind::Bank`.
    pub(super) fn value_idle_class(&self) {
        let linked_host =
            self.execution.device().host_tier() == Some(crate::planning::HostTier::Linked);
        let graphs_update_in_flight =
            self.execution.device().backend().graphs_update_in_flight();
        let scale_by_bytes = !graphs_update_in_flight && linked_host;
        let ledgers = self.resources.ledgers();
        let device_store = ledgers.device().store();
        let host_store = ledgers.host().store();
        let device_bytes = self.idle_class.bytes_in(&device_store);
        let served = *self.served.borrow();
        let rebuild_s = self
            .idle_class
            .measured_rebuild_seconds()
            .map(|m| {
                if served.idle_class_evictions > 0 {
                    served.idle_class_rebuild_seconds.map_or(m, |learned| m.max(learned))
                } else {
                    m
                }
            })
            .or_else(|| (served.idle_class_evictions > 0).then_some(served.idle_class_rebuild_seconds).flatten())
            .unwrap_or(0.0);
        let total_cost = rebuild_s
            + served
                .graph_slots_surrender_seconds_for(device_bytes, scale_by_bytes)
                .unwrap_or(0.0);
        if total_cost <= 0.0 {
            return;
        }
        let uses = served.prompt_groups.max(1);
        if let Some(bytes) = std::num::NonZeroU64::new(device_bytes) {
            self.idle_class.value_in(&device_store, Value::recompute(total_cost, uses, bytes));
        }
        if host_store != device_store {
            if let Some(host_bytes) = std::num::NonZeroU64::new(self.idle_class.bytes_in(&host_store)) {
                self.idle_class.value_in(&host_store, Value::recompute(total_cost, uses, host_bytes));
            }
        }
    }

    /// Detach any held prompt-group graph-slot buffers, record the observed
    /// detach wall time for idle valuation, and start async release of
    /// `idle_class`'s claims (`true` if the async release worker started).
    ///
    /// Takes disjoint field references so callers holding an immutable borrow of
    /// `self.family` (such as `grow_expert_bank_to`) can release idle slots
    /// without conflicting with `bank`.
    pub(super) fn detach_idle_class_group(
        family: &F,
        resources: &super::AllocatedResources,
        idle_class: &super::state::IdleClassInner,
        served: &std::cell::RefCell<Served>,
        quiet: super::Quiet,
    ) -> Result<Option<Box<dyn FnOnce() + Send>>, DomainError> {
        let detach_began = std::time::Instant::now();
        let changes = resources.ledgers().changes().clone();
        let retired =
            changes.change(|_| family.release_group(quiet).map_err(DomainError::invariant))?;
        if retired.is_some() {
            let detach_s = detach_began.elapsed().as_secs_f64();
            let device_store = resources.ledgers().device().store();
            let detached_bytes = idle_class.detached_bytes_in(&device_store);
            if detached_bytes > 0 {
                let dev_est = resources.ledgers().device().estimate();
                let mut s = served.borrow_mut();
                s.idle_class_evictions += 1;
                s.record_graph_slots_surrender(detach_s, detached_bytes);
                tracing::info!(
                    detach_micros = (detach_s * 1e6) as u64,
                    detached_bytes,
                    rebuild_s = idle_class.rebuild_seconds.unwrap_or(0.0),
                    learned_rebuild_s = s.idle_class_rebuild_seconds.unwrap_or(0.0),
                    prompt_groups = s.prompt_groups,
                    decode_steps = s.decode_steps,
                    evictions = s.idle_class_evictions,
                    bank_spb = dev_est.bank_value().seconds_per_byte(),
                    gs_yields = dev_est.graph_slots_yield_to_bank(),
                    "detached retired prompt group buffers"
                );
            }
        }
        Ok(retired)
    }

    fn release_idle_class_slots(
        family: &F,
        resources: &super::AllocatedResources,
        idle_class: &mut super::state::IdleClass,
        served: &std::cell::RefCell<Served>,
        quiet: Option<super::Quiet>,
        wake: crate::CompletionWake,
    ) -> Result<bool, DomainError> {
        let retired = if idle_class.held_places().is_some() {
            let quiet = quiet.expect("invariant violated: detaching held graph-slot places requires a quiet bank gap");
            let inner = idle_class.weak().upgrade().expect("live IdleClass");
            let retired = Self::detach_idle_class_group(family, resources, &inner.borrow(), served, quiet)?;
            retired
        } else {
            None
        };
        Ok(resources.release_idle_slots(idle_class.release(), retired, wake))
    }

    /// Free what the ledger took of the load's cache during an in-flight
    /// logical yield (`ReliefBoundary::InFlight`) and finish any async
    /// state-pool or slot releases: idle optional components, spare slabs,
    /// and idle graph slots. Between flights only (`ReliefBoundary::Idle`
    /// already reclaims synchronously inside the ledger).
    pub fn release_yielded(&mut self, bindings: &mut StateBindings, wake: crate::CompletionWake) -> Result<Yielded, DomainError> {
        self.idle_optional();
        let mut freed = self.take_finished_state_pool_release();
        if self.head_component.idle_taken() {
            self.reclaim_taken_optional(OptionalComponent::Drafter);
            freed = true;
        }
        if self.vision_component.idle_taken() {
            self.reclaim_taken_optional(OptionalComponent::Vision);
            freed = true;
        }
        let (mut released, mut returned) = (0, 0);
        let device_ledger = self.resources.ledgers().device();
        let state_pool_releasing = device_ledger.pool_releasing(crate::memory::ledger::PoolClass::HistoryState)
            + device_ledger.pool_releasing(crate::memory::ledger::PoolClass::RecurrentState);
        if let Some(mut unchained) = self
            .unchained(bindings)
            .filter(|_| self.state_slabs.spare_owed() > 0 || state_pool_releasing > 0)
        {
            // The stores release the slabs beyond the live requests' next
            // steps, moving no row, and each state pool returns what they freed.
            let state = self.yield_state(&mut unchained)?;
            (released, returned) = (state.released, state.returned);
            freed |= released + returned > 0;
        }
        // Only report `Yielded::Pending` for the state pool(s) when an async
        // block drop or fence waiter is genuinely in flight (`pool.releasing()`
        // or an uncompleted watch). A non-zero `pool.owed()` with
        // `!pool.releasing()` means freed granules sit in partially-occupied
        // blocks that cannot vacate right now; nothing async is under way, so
        // `relieve` must retry (when granules were released) or continue to
        // remaining cache tiers rather than parking on an unwakeable wait.
        if self.state_pools().any(|pool| pool.releasing()) || self.state_pool_release.is_some() {
            self.watch_state_pool_release(wake);
            return Ok(Yielded::Pending);
        }
        // Once unchained with all owed prefixes evicted and no async state-pool
        // block drop in flight, any residual `HistoryState` / `RecurrentState`
        // `releasing` bytes sit in partially-occupied blocks (or unshrinkable
        // live slabs) for which no `entry_freed` callback will arrive.
        // Reconcile them back into each pool's `allocated` (`own_spare`) so
        // `shed` never leaks across turns.
        if self.unchained(bindings).is_some() {
            let ledger = self.resources.ledgers().device();
            if self.state_slabs.history_prefix_owed() == 0 {
                ledger.reconcile_pool_releasing(crate::memory::ledger::PoolClass::HistoryState);
            }
            if self.state_slabs.recurrent_prefix_owed() == 0 {
                ledger.reconcile_pool_releasing(crate::memory::ledger::PoolClass::RecurrentState);
            }
            if let Some(bank) = self.family.expert_bank() {
                if !self.resize_held.runs() && bank.running_begun().is_none() {
                    for tier in [crate::planning::BankTier::Bank, crate::planning::BankTier::Host] {
                        if !bank.records_releasing(tier) {
                            let tier_ledger = self.resources.ledgers().of(tier);
                            tier_ledger.reconcile_pool_releasing(tier_ledger.records_class());
                        }
                    }
                }
            }
        }
        if freed {
            return Ok(Yielded::Released { released, returned });
        }
        if self.resources.releasing_slots() {
            return Ok(Yielded::Pending);
        }
        if self.idle_class.taken() {
            // Release warm group buffers first (between flights) before
            // releasing the idle graph slots on the release thread; with no
            // slot idling any more, their cache is let go at once. If the
            // expert bank is not yet in a gap (`self.quiet().is_none()`),
            // return `Yielded::Nothing` (never `Yielded::Pending`, since no
            // background release or wakeup was started) so `owner.relieve()`
            // can continue to remaining cache tiers (e.g. `CacheKind::Bank`)
            // without parking an idle owner in an unwakeable `WaitsOn::Memory`.
            let quiet = if self.idle_class.held_places().is_some() {
                if self.quiet().is_none() && self.unchained(bindings).is_some() {
                    self.conclude_chain()?;
                }
                let Some(quiet) = self.quiet() else {
                    if self.resources.vision_graph().is_some_and(crate::VisionGraphPool::has_taken_idle_slots) {
                        self.resources.release_idle_vision_slots_now();
                        return Ok(Yielded::Released { released: 0, returned: 0 });
                    }
                    self.wants_idle_class_gap.set(true);
                    return Ok(Yielded::Nothing);
                };
                Some(quiet)
            } else {
                None
            };
            self.wants_idle_class_gap.set(false);
            return Ok(match Self::release_idle_class_slots(
                &self.family,
                &self.resources,
                &mut self.idle_class,
                &self.served,
                quiet,
                wake,
            )? {
                true => Yielded::Pending,
                false => Yielded::Released { released: 0, returned: 0 },
            });
        }
        if self.resources.vision_graph().is_some_and(crate::VisionGraphPool::has_taken_idle_slots) {
            self.resources.release_idle_vision_slots_now();
            return Ok(Yielded::Released { released: 0, returned: 0 });
        }
        Ok(Yielded::Nothing)
    }

    /// What the ledger took of the retained prefixes' cache that the slabs
    /// still hold: their holder evicts entries, worth least first, while
    /// any is owed, settling the slabs after each ([`Self::settle_state`]).
    pub fn prefix_owed(&self) -> u64 {
        self.state_slabs.prefix_owed()
    }

    /// The device's ledger settled with the slabs the stores hold now: what
    /// an evicted prefix's rows gave back is freed.
    pub fn settle_state(&mut self) {
        self.change_state(|_, _| ());
    }

    /// Hold bound optional components as cache when unused: the drafter head
    /// ([`CacheKind::Drafter`]) where no request is open, and the vision
    /// encoder ([`CacheKind::Vision`]) where no open request carries images.
    /// Their weights' and binding's claims turn in place so the ledger may
    /// take them, worth least first, until a request that needs them opens
    /// again ([`Self::activate_components`]).
    /// Transition any free (unlent) `VisionGraphPool` activation/output slots
    /// into evictable `CacheKind::GraphSlots` backed by the `IdleClass`
    /// synchronous reclaimers so ledger admission and relief can reclaim them
    /// even when no prompt-group `IdleClass` is held.
    pub(super) fn idle_vision_slots(&self) {
        let Some(vision) = self.resources.vision_graph() else {
            return;
        };
        let device_store = self.resources.ledgers().device().store();
        let (device_reclaim, host_reclaim) = self.idle_class.reclaim_policies();
        vision.idle_free_slots(&device_store, &device_reclaim, &host_reclaim);
    }

    pub(super) fn idle_optional(&mut self) {
        let device_store = self.resources.ledgers().device().store();
        if self.optional_idle() {
            self.head_component.idle(CacheKind::Drafter, &device_store);
        }
        if self.vision_idle() {
            self.vision_component.idle(CacheKind::Vision, &device_store);
        }
        self.idle_vision_slots();
    }

    /// As a request opens, in its change's keep phase, before its
    /// reservation claims: keep the idle drafter head (and, when
    /// `keep_vision` is true, the idle vision encoder) committed again in
    /// place ([`Keeping::keep`]), each whole where an earlier claim took
    /// none of it; one it took any of is unloaded whole, and its next use
    /// loads it again. Text-only requests (`keep_vision == false`) leave an
    /// idle vision encoder as warm evictable `CacheKind::Vision`.
    pub(super) fn keep_components(&mut self, keeping: &Keeping, keep_vision: bool) {
        if let Some(taken) = self.head_component.keep(keeping) {
            self.unload_component(OptionalComponent::Drafter, taken);
        }
        if keep_vision {
            if let Some(taken) = self.vision_component.keep(keeping) {
                self.unload_component(OptionalComponent::Vision, taken);
            }
        }
    }

    /// Re-establish any unallocated runtime-scratch reserves stripped when
    /// kept optional components idled. If a component's reserve cannot be
    /// admitted, unload that optional component cleanly rather than failing
    /// the request or running without its scratch budget.
    pub(super) fn restore_kept_reserves(&mut self, claiming: &crate::memory::ledger::Claiming) {
        if let Some(failed) = self.head_component.restore_reserves(claiming) {
            self.unload_component(OptionalComponent::Drafter, failed);
        }
        if let Some(failed) = self.vision_component.restore_reserves(claiming) {
            self.unload_component(OptionalComponent::Vision, failed);
        }
    }

    /// Synchronously reclaim an idle optional component that was logically
    /// taken during an `InFlight` yield, using the same park-or-unload helper
    /// that backs its synchronous `CacheReclaimer`.
    pub(super) fn reclaim_taken_optional(&mut self, component: OptionalComponent) {
        match component {
            OptionalComponent::Drafter => {
                if let Some(slot) = self.head_component.weak().upgrade() {
                    let vision = self.vision_component.weak().upgrade();
                    let _ = super::reclaim_idle_optional(
                        &*self.family,
                        &self.resources,
                        &self.served,
                        &slot,
                        vision.as_deref(),
                        OptionalComponent::Drafter,
                        super::ParkPolicy::PreferPark,
                        true,
                    );
                }
            }
            OptionalComponent::Vision => {
                if let Some(slot) = self.vision_component.weak().upgrade() {
                    let _ = super::reclaim_idle_optional(
                        &*self.family,
                        &self.resources,
                        &self.served,
                        &slot,
                        None,
                        OptionalComponent::Vision,
                        super::ParkPolicy::ParkIfFreeHost,
                        true,
                    );
                }
            }
        }
    }

    /// The open stands: the kept components are its loaders' and
    /// bindings' again, to draft and encode with.
    pub(super) fn activate_components(&mut self) {
        self.head_component.activate();
        self.vision_component.activate();
    }

    /// The open is refused: the kept components idle as cache again, as
    /// they were, values and all.
    pub(super) fn idle_kept(&mut self) {
        let device_store = self.resources.ledgers().device().store();
        self.head_component.idle_kept(CacheKind::Drafter, &device_store);
        self.vision_component.idle_kept(CacheKind::Vision, &device_store);
    }

    /// Unload `component` whole: unbound, its imports released, and `held`,
    /// what the ledger holds of it, let go, as one change. Its uses count
    /// again from its next import.
    pub(super) fn unload_component<H>(&mut self, component: OptionalComponent, held: H) {
        match component {
            OptionalComponent::Drafter => self.served.borrow_mut().drafter = 0,
            OptionalComponent::Vision => self.served.borrow_mut().vision = 0,
        }
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|_| {
            self.unbind(component);
            match component {
                OptionalComponent::Drafter => self.head_component.unload(),
                OptionalComponent::Vision => {
                    self.vision_component.unload();
                    self.resources.release_idle_vision_slots_now();
                }
            }
            drop(held);
        });
    }

    /// Synchronously release any idle prompt-group buffers and graph slots
    /// held in `IdleClass` so their device VRAM is physically available
    /// immediately. Must be called outside any active `Changes::change`.
    pub(super) fn release_idle_class_now(&mut self) -> Result<(), DomainError> {
        let retired = if self.idle_class.held_places().is_some() {
            let Some(quiet) = self.quiet() else {
                return Ok(());
            };
            let inner = self.idle_class.weak().upgrade().expect("live IdleClass");
            let retired = Self::detach_idle_class_group(
                &*self.family,
                &self.resources,
                &inner.borrow(),
                &self.served,
                quiet,
            )?;
            retired
        } else {
            None
        };
        self.wants_idle_class_gap.set(false);
        let cache = self.idle_class.release();
        self.resources.release_idle_slots_now(cache, retired);
        Ok(())
    }

    /// The marginal state one retained prefix holds, what each cached
    /// prefix's bytes are (`ResourcePlan::retained_entry_bytes`).
    pub fn retained_entry_bytes(&self) -> u64 {
        self.execution.resources().retained_entry_bytes()
    }

    /// The load's serving rates before it serves: the workload prior the
    /// plan priced its holdings with (`planning::Prior`), its prefill on
    /// the measured step's resident form, as the plan priced it, and its
    /// decode steps a banked load's the decode step the bank holds now, a
    /// load without a bank its one form's step at the prior's depth. A
    /// bank whose decode is not priced yet (its read line unmeasured) decodes
    /// no faster than the resident form: its rates are the prior's at that
    /// step until the load serves its own. None before the load's step is
    /// measured.
    pub fn serving_prior(&self) -> Result<Option<WorkloadRates>, DomainError> {
        if self.launch_prices().is_none() {
            return Ok(None);
        }
        let priced = match self.held_slots()? {
            Some(held) => self.decode_step_seconds(&held)?,
            None => None,
        };
        self.serving_prior_at(priced)
    }

    fn serving_prior_at(&self, priced: Option<f64>) -> Result<Option<WorkloadRates>, DomainError> {
        let Some(prices) = self.launch_prices() else {
            return Ok(None);
        };
        let prior = self.prior()?;
        let resident = |rows: u32, depth: u32| {
            prices
                .launch(rows, depth)
                .map(|forms| forms.resident)
                .map_err(|error| DomainError::invariant(format!("the decode step: {error}")))
        };
        let step_seconds = match priced {
            Some(seconds) => seconds,
            None => resident(1, prior.decode_depth)?,
        };
        prior.rates(step_seconds, resident).map(Some)
    }

    /// What a decode launch now prices its guessed rows on
    /// ([`TwoRowPricing`]): none without a priced bank. Taken afresh for
    /// every launch from the bank's live size (including whether it is
    /// whole, where no front row pays and verify passes are priced against
    /// plain decode on resident compute without waiting on disk
    /// `StorageCosts`), its watcher's measured passes, and the host's turns
    /// after verify passes.
    pub fn two_row_pricing(&self) -> Result<Option<TwoRowPricing>, DomainError> {
        let (Some(prices), Some(bank)) = (self.launch_prices(), self.family.expert_bank()) else {
            return Ok(None);
        };
        let whole = if bank.all_whole_published() {
            true
        } else {
            match self.expert_bank_plan() {
                Some(plan) => plan.whole_at(bank.slots()),
                None => match (&self.streamed_layers, self.held_slots()?) {
                    (Some(layers), Some(held)) => layers.whole(&held),
                    _ => return Ok(None),
                },
            }
        };
        let depth = if whole {
            bank.live().map_or(0, |live| live.depth)
        } else {
            let Some(depth) = self.decode_price_depth()? else {
                return Ok(None);
            };
            depth
        };
        Ok(Some(TwoRowPricing {
            measured: bank.measured(),
            prices: prices.clone(),
            depth,
            rows: self.chained_rows(),
            verifies: self.execution.policy().method().draft_rows(),
            whole,
            yielded: self.drafter_yield.is_yielded(),
            overhead: self.verify_turns.overhead(bank.regime_epoch(), bank.bank_epoch()),
        }))
    }

    /// Whether this domain currently serves a partial (streamed) expert bank
    /// (`!all_whole_published() && !plan.whole_at(bank.slots())`).
    pub fn is_partial_expert_bank(&self) -> bool {
        self.family
            .expert_bank()
            .zip(self.expert_bank_plan())
            .is_some_and(|(bank, plan)| !bank.all_whole_published() && !plan.whole_at(bank.slots()))
    }

    /// Prior target-launch durations for a streamed decode launch of
    /// `sequences` requests, tagged with the expert bank's live physical
    /// `regime_epoch`. Returns `Ok(None)` for unbanked or whole-bank loads
    /// (or before the regime has measured a miss), leaving fully-resident
    /// loads untouched.
    pub fn streamed_verify_prior(&self, sequences: usize) -> Result<Option<StreamedVerifyPrior>, DomainError> {
        if sequences == 0 {
            return Ok(None);
        }
        let Some(bank) = self.family.expert_bank() else {
            return Ok(None);
        };
        if self.is_bank_whole_resident(bank) {
            return Ok(None);
        }
        let Some(pricing) = self.two_row_pricing()? else {
            return Ok(None);
        };
        let Some(FrontRegime { regime, .. }) = pricing.regime(sequences, sequences)? else {
            return Ok(None);
        };
        let verifies = regime.accepts.len().min(regime.resident.len().saturating_sub(1));
        let max_front = regime.resident.len().saturating_sub(1);
        let vram = self.expert_bank_plan().and_then(|plan| {
            let slots = bank.slots();
            let mut count = 0usize;
            let mut vram_slots_sum = 0u64;
            let mut total_experts_sum = 0u64;
            let mut selected_sum = 0u64;
            for layer in plan.layers().iter().filter(|layer| !layer.is_draft()) {
                count += 1;
                vram_slots_sum += plan.layer_vram_slots(layer, slots);
                total_experts_sum += layer.experts;
                selected_sum += layer.selected;
            }
            if count == 0 {
                return None;
            }
            Some(magnitude_cost_model::VramWorkingSet {
                vram_slots: (vram_slots_sum as f64 / count as f64) / sequences as f64,
                total_experts: total_experts_sum as f64 / count as f64,
                selected: selected_sum as f64 / count as f64,
            })
        });
        let vram_knee_rows = vram.and_then(|v| regime.vram_knee_rows(verifies, v));
        let front_stall_saved_by_row = regime.front_stall_saved_by_row(max_front);
        let front_stall_saved_per_row = front_stall_saved_by_row.first().copied().unwrap_or(0.0);
        Ok(Some(StreamedVerifyPrior {
            regime_epoch: bank.regime_epoch(),
            structural_epoch: bank.structural_regime_epoch(),
            verify_seconds: regime.verify_prior_in_vram(verifies, vram),
            compute_seconds: if regime.verify_resident.is_empty() {
                regime.resident.clone()
            } else {
                regime.verify_resident.clone()
            },
            io_seconds: (0..=verifies)
                .map(|k| regime.verify_io_seconds_in_vram(k, vram))
                .collect(),
            front_stall_saved_per_row,
            front_stall_saved_by_row,
            carryover_covered_by_front: Vec::new(),
            front_waste_per_row: (1..=max_front)
                .map(|depth| regime.front_waste_per_row(depth))
                .collect(),
            verify_host_overhead_seconds: regime.overhead.map_or(0.0, |o| o.fixed).max(0.0),
            verify_host_overhead_per_step_seconds: regime.overhead.map_or(0.0, |o| o.per_step).max(0.0),
            accepts: regime.accepts,
            stand: regime.stand,
            vram_knee_rows,
        }))
    }

    /// The front rows of a launch of chained decode passes of `requests`,
    /// `fronted` of them able to run front rows in the order they take
    /// them. A launch of exactly the requests of the pass queued behind the
    /// last flight claims it, as deep as it was queued
    /// (`ExecutorDomain::claim_slots`), whether or not a regime prices
    /// launches now, so no queued pass is orphaned by its depth. Any other
    /// the host builds, in the form and as deep as the regime grants
    /// ([`TwoRowPricing::built`]), front passes of no guessed row without
    /// one.
    pub fn front_pass(
        &self,
        requests: &[crate::RequestId],
        fronted: &[crate::RequestId],
    ) -> Result<crate::FrontPass, DomainError> {
        let launched = requests.iter().collect::<std::collections::BTreeSet<_>>();
        if let Some(queued) = self
            .queue
            .queued_fronts()
            .filter(|queued| queued.iter().map(|(request, _)| request).collect::<std::collections::BTreeSet<_>>() == launched)
        {
            return Ok(crate::FrontPass::Claim(queued.into_iter().collect()));
        }
        if self.drafter_yield.is_yielded() {
            return Ok(crate::FrontPass::Built {
                form: crate::BuiltForm::Plain,
                depths: std::collections::BTreeMap::new(),
            });
        }
        Ok(match self.two_row_pricing()? {
            Some(_) if fronted.is_empty() => {
                crate::FrontPass::Built { form: crate::BuiltForm::Front, depths: std::collections::BTreeMap::new() }
            }
            Some(pricing) => pricing.built(requests, fronted)?,
            None => crate::FrontPass::Built { form: crate::BuiltForm::Plain, depths: std::collections::BTreeMap::new() },
        })
    }

    /// Whether runtime adaptive control has yielded the drafter's VRAM/UMA back
    /// to the elastic expert bank or memory-pressure relief.
    pub fn drafter_is_runtime_yielded(&self) -> bool {
        self.drafter_yield.is_yielded()
    }

    /// Whether this load holds a resident (`Bound` or `Idle`), runtime-yieldable
    /// optional drafter (adaptive width control or fronting decode — preserving
    /// any explicitly user-pinned `DraftWidths::Fixed(_)` policy).
    pub fn drafter_is_runtime_yieldable(&self) -> bool {
        if !self.head_component.is_bound_or_idle() {
            return false;
        }
        let adaptive_method = match self.execution.policy().method() {
            crate::PlannedMethod::Mtp { widths, .. }
            | crate::PlannedMethod::DFlash { widths, .. } => {
                !matches!(widths, crate::DraftWidths::Fixed(_))
            }
            crate::PlannedMethod::Plain => false,
        };
        adaptive_method || self.fronts()
    }

    /// Single-owner pre-yield bank relief: synchronously reclaim zero-cost
    /// caches (`Spare`, `Table`) and shrinkable elastic `CacheKind::Bank` slots
    /// Compute the elastic bank reclaim byte demand for `need` against the
    /// live device ledger estimate.
    fn elastic_bank_reclaim_bytes(&self, need: BankReclaimNeed) -> u64 {
        match need {
            BankReclaimNeed::Exact(bytes) => bytes,
            BankReclaimNeed::PressureShortage => {
                let device = self.resources.ledgers().device();
                match device.standing() {
                    Some(crate::memory::ledger::Standing::Shortage(
                        crate::memory::shortage::Cause::Pressure(_),
                    )) => {
                        let est = device.estimate();
                        est.cap().map_or(0, |cap| est.held().saturating_sub(cap))
                    }
                    _ => 0,
                }
            }
        }
    }

    /// Synchronously reclaim shrinkable elastic `CacheKind::Bank` slots
    /// above `floor` up to `need` before considering a runtime pressure
    /// yield of an optional drafter (`yield_drafter_under_pressure`).
    ///
    /// Concludes any queued speculative `Queue::Successor` first so synchronous
    /// bank reclaim never returns `ReclaimOutcome::Pending` while shrinkable
    /// MoE expert slots sit untouched above `floor`.
    pub(super) fn reclaim_elastic_bank_before_drafter_yield(
        &mut self,
        need: BankReclaimNeed,
        boundary: crate::memory::ledger::ReliefBoundary,
    ) -> Result<u64, DomainError> {
        let need_bytes = self.elastic_bank_reclaim_bytes(need);
        if need_bytes == 0 || boundary == crate::memory::ledger::ReliefBoundary::InFlight {
            return Ok(0);
        }
        let has_bank = self
            .resources
            .ledgers()
            .device()
            .estimate()
            .cache_of(CacheKind::Bank)
            > 0;
        if !has_bank {
            return Ok(0);
        }
        if matches!(self.queue, super::queue::Queue::Successor(_)) {
            self.conclude_chain()?;
        }
        let device = self.resources.ledgers().device();
        let reclaimed = device.reclaim_kinds(need_bytes, boundary, |ck| {
            matches!(ck, CacheKind::Spare | CacheKind::Table | CacheKind::Bank)
        });
        if reclaimed > 0 {
            tracing::info!(
                need = need_bytes,
                reclaimed,
                remaining_bank_cache = device.estimate().cache_of(CacheKind::Bank),
                "reclaimed elastic expert bank above floor instead of yielding drafter"
            );
        }
        Ok(reclaimed)
    }

    /// Single-owner memory-pressure drafter yield: atomically parks (discrete
    /// GPU, `ParkReason::RuntimeYield` reserving `0` VRAM bytes) or unloads
    /// (UMA / tight host RAM) a resident, runtime-yieldable optional drafter
    /// BEFORE detaching `IdleClass` (`CacheKind::GraphSlots`) or evicting
    /// retained KV prefix cache (`CacheKind::Prefix`).
    ///
    /// Transitions `drafter_yield` into `DrafterYieldPhase::Yielded` with
    /// `YieldReason::Pressure` and backed-off idle re-probe gated on headroom
    /// (`drafter_fits_without_pressure`) so the drafter never oscillates while
    /// tight VRAM pressure stands.
    ///
    /// Returns `Ok(freed_bytes)` (`> 0` when device VRAM was freed, `0` when
    /// not yieldable or while a chain holds active bindings).
    pub fn yield_drafter_under_pressure(
        &mut self,
        bindings: &mut StateBindings,
        reason: &'static str,
    ) -> Result<u64, DomainError> {
        if !self.drafter_is_runtime_yieldable() {
            return Ok(0);
        }
        let device_store = self.resources.ledgers().device().store();
        let expected_bytes = self.head_component.resident_device_bytes(&device_store);
        if expected_bytes == 0 {
            return Ok(0);
        }
        let before = self.resources.ledgers().device().estimate().held_now();
        if !self.yield_drafter_for_bank(bindings)? {
            return Ok(0);
        }
        let after = self.resources.ledgers().device().estimate().held_now();
        let freed_bytes = before.saturating_sub(after).max(expected_bytes);
        let decode_steps = self.served.borrow().decode_steps;
        let host_tier_epoch = self
            .family
            .expert_bank()
            .map_or(0, |bank| bank.host_tier_regime_epoch());
        let interval =
            (RUNTIME_YIELD_REPROBE_BASE_STEPS << self.drafter_yield.backoff.min(3)).min(4096);
        let next_reprobe_at_steps = decode_steps.saturating_add(interval);
        self.drafter_yield.enter_yield(
            YieldReason::Pressure {
                next_reprobe_at_steps,
            },
            freed_bytes,
            decode_steps,
            host_tier_epoch,
        );
        tracing::info!(
            reason,
            freed_bytes,
            held_before = before,
            held_after = after,
            decode_steps,
            next_reprobe_at_steps,
            "runtime-yielded drafter under memory pressure"
        );
        Ok(freed_bytes)
    }

    /// Yield a runtime-yieldable optional drafter under memory pressure. If
    /// VRAM was freed while `requires_head` is true, returns
    /// `Err(DomainError::Capacity)` so the caller aborts the head-requiring
    /// operation and the scheduler immediately re-selects plain work without
    /// evicting `IdleClass` or `Prefix`.
    pub(super) fn yield_drafter_for_pressure_or_abort_head(
        &mut self,
        bindings: &mut StateBindings,
        reason: &'static str,
        requires_head: bool,
    ) -> Result<u64, DomainError> {
        let freed = self.yield_drafter_under_pressure(bindings, reason)?;
        if freed > 0 && requires_head {
            return Err(DomainError::Capacity(crate::CapacityError::new(
                crate::ResourceKind::DeviceMemory,
                freed,
                0,
            )));
        }
        Ok(freed)
    }

    /// Evaluate runtime drafter yield between flights:
    /// - **Trigger A (all loads — dense, whole-bank MoE, and partial-bank MoE):**
    ///   when adaptive draft control proves sustained plain decode
    ///   (`plain_streak >= RUNTIME_YIELD_PLAIN_STREAK`), yield the drafter
    ///   (park to host RAM on discrete GPUs or unload on UMA) so prefill skips
    ///   target feature fusion and head KV injection (`suppresses_head_work()`)
    ///   and the freed VRAM/UMA returns to KV/prefix caches or expert-bank growth.
    /// - **Trigger B (partial expert banks only):** memory-rent counterfactual
    ///   checking whether growing the expert bank into the drafter's footprint
    ///   beats active drafting.
    ///
    /// Returns whether the drafter is currently runtime-yielded so the owner
    /// can propagate the flag into active generations (`DraftLoad` / `FrontState`).
    pub fn evaluate_drafter_yield(
        &mut self,
        bindings: &mut StateBindings,
        external_signal: Option<DrafterYieldSignal>,
        plain_step_seconds: Option<f64>,
    ) -> Result<bool, DomainError> {
        if self.head_component.loader().is_none() {
            return Ok(false);
        }
        let (current_slots, structural_epoch, host_tier_epoch, cover_reading, partial_bank) =
            match self.family.expert_bank() {
                Some(bank) => (
                    bank.slots(),
                    bank.structural_regime_epoch(),
                    bank.host_tier_regime_epoch(),
                    bank.cover().reading,
                    !self.is_bank_whole_resident(bank),
                ),
                None => (0, 0, 0, false, false),
            };
        let decode_steps = self.served.borrow().decode_steps;

        if self.drafter_yield.is_yielded() {
            // An external host-tier warmup transition (e.g., a discrete GPU's
            // `Placer::Tier` host tier finishing SSD cover into RAM, or async
            // DMA link staging activating) invalidates a cold-regime yield:
            // reset backoff and schedule an immediate re-probe window at the
            // next idle boundary. Never trigger on the device bank's own
            // `partial -> whole` growth achieved by yielding the drafter.
            self.drafter_yield
                .on_host_tier_epoch_change(host_tier_epoch, decode_steps);
            // Trigger B counterfactual verification: measure actual plain
            // throughput after the bank grew into the yielded drafter's memory.
            let backoff = self.drafter_yield.backoff;
            let mut rejection = None;
            if let DrafterYieldPhase::Yielded {
                reason,
                yielded_at_steps,
                ..
            } = &mut self.drafter_yield.phase
            {
                if let YieldReason::Counterfactual(mut trial) = *reason {
                    let bank_grew = current_slots > trial.slots_before;
                    let timed_out = decode_steps >= *yielded_at_steps + 12;
                    if bank_grew || timed_out {
                        if let Some(step_s) =
                            plain_step_seconds.filter(|&s| s.is_finite() && s > 0.0)
                        {
                            trial.plain_samples += 1;
                            trial.plain_seconds_sum += step_s;
                        }
                        if trial.plain_samples >= COUNTERFACTUAL_MEASURE_STEPS {
                            let measured_plain_tps =
                                trial.plain_samples as f64 / trial.plain_seconds_sum.max(1e-9);
                            if measured_plain_tps >= trial.baseline_draft_tps {
                                let interval =
                                    (RUNTIME_YIELD_REPROBE_BASE_STEPS << backoff.min(3)).min(4096);
                                let next_reprobe_at_steps = decode_steps.saturating_add(interval);
                                *reason = YieldReason::SustainedPlain {
                                    next_reprobe_at_steps,
                                };
                                tracing::info!(
                                    measured_plain_tps,
                                    baseline_draft_tps = trial.baseline_draft_tps,
                                    slots_before = trial.slots_before,
                                    current_slots,
                                    next_reprobe_at_steps,
                                    "runtime drafter yield counterfactual confirmed: plain with larger bank beats drafting"
                                );
                            } else {
                                let measured_plain_seconds =
                                    trial.plain_seconds_sum / trial.plain_samples as f64;
                                rejection = Some(CounterfactualRejection {
                                    structural_epoch,
                                    slots_before: trial.slots_before,
                                    target_slots: trial.target_slots,
                                    measured_plain_seconds,
                                });
                                *reason = YieldReason::CounterfactualRevert;
                                tracing::info!(
                                    measured_plain_tps,
                                    baseline_draft_tps = trial.baseline_draft_tps,
                                    slots_before = trial.slots_before,
                                    target_slots = trial.target_slots,
                                    current_slots,
                                    "runtime drafter yield counterfactual reverted: drafting beats larger bank; restoring at idle"
                                );
                            }
                        } else {
                            *reason = YieldReason::Counterfactual(trial);
                        }
                    }
                }
            }
            if let Some(rejected) = rejection {
                self.drafter_yield.counterfactual_rejected = Some(rejected);
            }
            self.maybe_open_drafter_reprobe_at_idle();
            return Ok(self.drafter_yield.is_yielded());
        }

        // Only yield while the drafter is resident and initial SSD cover reads
        // are not actively warming an expert bank. Advance `reprobe_opened_at_steps`
        // across cold cover reads and structural regime transitions so a cold-SSD
        // `plain_streak` cannot immediately fire Trigger A the moment warming
        // finishes into RAM.
        let regime_changed = self
            .drafter_yield
            .last_structural_epoch
            .is_some_and(|prev| prev != structural_epoch);
        self.drafter_yield.last_structural_epoch = Some(structural_epoch);
        if cover_reading || regime_changed {
            self.drafter_yield.set_reprobe_opened_at_steps(decode_steps);
        }
        if !self.head_component.is_bound_or_idle() || cover_reading {
            return Ok(false);
        }
        // Only yield between unchained flights so no active chain holds head bindings.
        if self.unchained(bindings).is_none() {
            return Ok(false);
        }

        // Gather signal from external adaptive controller (`DraftController`)
        // or derive directly from `TwoRowPricing` (`Passes` on the bank watcher).
        let signal = match external_signal {
            Some(sig) => sig,
            None => {
                let Some(pricing) = self.two_row_pricing()? else {
                    self.drafter_yield.set_reprobe_opened_at_steps(decode_steps);
                    return Ok(false);
                };
                let Some(measured) = pricing.measured.as_ref() else {
                    self.drafter_yield.set_reprobe_opened_at_steps(decode_steps);
                    return Ok(false);
                };
                // Waiting for `Shadows` (`shadow_depths == 0` -> `regime == None`)
                // must never accumulate Trigger A plain steps or yield the drafter.
                let Some(front_regime) = pricing.regime(1, 1)? else {
                    self.drafter_yield.set_reprobe_opened_at_steps(decode_steps);
                    return Ok(false);
                };
                let t0 = front_regime.regime.time(0);
                let plain_seconds = (t0.is_finite() && t0 > 0.0).then_some(t0);
                let draft_tps = match front_regime.pass {
                    magnitude_cost_model::Form::Verify(depth) => {
                        let tok_s = front_regime.regime.verify_time(depth);
                        (tok_s.is_finite() && tok_s > 0.0).then_some(1.0 / tok_s)
                    }
                    magnitude_cost_model::Form::Front(_) => None,
                };
                // Trigger A on `TwoRowPricing` requires a live `Form::Front(0)`
                // regime decision, empirically proven verify passes
                // (`>= MIN_VERIFY_SAMPLES`), and no verify re-probe or
                // `FrontEntry::Verify` -> `Operation::Head` re-anchor in flight.
                // Mid-request (where unloading is irreversible until idle
                // because `maybe_open_drafter_reprobe_at_idle()` requires
                // `self.requests.is_empty()`), also require sustained
                // multi-probe plain dominance (`plain_confirmed_probes >=
                // MIN_MID_REQUEST_YIELD_PROBES`) so a transient dip or single
                // warm `Verify(1)` probe (which does not beat its own warm
                // average by 10%) can never kill MTP mid-request.
                let plain_regime = matches!(front_regime.pass, magnitude_cost_model::Form::Front(0));
                let verify_proven =
                    measured.verify_samples.iter().sum::<u64>() >= crate::experts::MIN_VERIFY_SAMPLES;
                let mid_verify_transition = measured.plain_reprobe_due()
                    || self.verify_turns.is_open_for(|id| self.requests.contains_key(id));
                let reprobe_confirmed_if_serving = self.requests.is_empty()
                    || measured.plain_confirmed_probes >= MIN_MID_REQUEST_YIELD_PROBES;
                let plain_streak = if plain_regime
                    && verify_proven
                    && !mid_verify_transition
                    && reprobe_confirmed_if_serving
                {
                    measured.plain_streak
                } else {
                    0
                };
                DrafterYieldSignal {
                    plain_streak,
                    draft_streak: measured.verify_streak,
                    draft_tps,
                    plain_seconds,
                }
            }
        };

        // Trigger A: sustained plain decode -> yield drafter so freed VRAM/UMA
        // grows a partial expert bank meaningfully (or unlocks `Whole`), or at
        // an idle boundary on a resident/dense model so subsequent prefills
        // skip target feature fusion and head KV injection.
        // Require at least `RUNTIME_YIELD_PLAIN_STREAK` fresh decode steps
        // since the last re-probe window opened so plain steps accumulated
        // while yielded never immediately re-trigger a yield before probing.
        if signal.plain_streak >= RUNTIME_YIELD_PLAIN_STREAK
            && decode_steps >= self.drafter_yield.reprobe_opened_at_steps().saturating_add(RUNTIME_YIELD_PLAIN_STREAK)
        {
            let freed_bytes = self.head_component.own_bytes().unwrap_or(0);
            let should_yield = if let Some(plan) = self.expert_bank_plan().filter(|_| partial_bank) {
                if self.requests.is_empty() {
                    // At a clean idle boundary, yielding an unprofitable drafter
                    // incurs zero mid-request park stall and lets subsequent
                    // prefills skip target feature fusion, tap writes, and head
                    // KV injection (`suppresses_head_work()`), including for
                    // banked MoE drafters (e.g. DSpark) whose non-banked
                    // `head_component.own_bytes()` is smaller than one target
                    // bank slot.
                    true
                } else {
                    // On a partial expert bank mid-request, only park the
                    // drafter for sustained plain decode when freeing its VRAM
                    // relieves an active hold deficit, unlocks full `Whole`
                    // residency, or converts at least half of `freed_bytes`
                    // into new bank slots: parking 660 MB for 0-2 slots near
                    // the ceiling burns ~400-500 ms synchronously while
                    // stranding subsequent high-acceptance requests (e.g.
                    // structured JSON) off the drafter.
                    let charge = |slots| {
                        plan.resident_charge(slots)
                            .expect("invariant violated: a bank plan charges every size within its ceiling")
                    };
                    let est = self.resources.ledgers().device().estimate();
                    let baseline_slots = Self::bank_slots_in_release(&est, plan, current_slots, 0, 0, false);
                    let slots_with_yield = self.bank_slots_after_drafter_yield(plan, current_slots, freed_bytes);
                    let net_gained_bytes = charge(slots_with_yield).saturating_sub(charge(baseline_slots));
                    freed_bytes > 0
                        && ((plan.whole_at(slots_with_yield) && !plan.whole_at(baseline_slots))
                            || (slots_with_yield > baseline_slots
                                && net_gained_bytes.saturating_mul(2) >= freed_bytes))
                }
            } else {
                // On a resident (`Whole`) MoE or dense model there is no
                // partial expert bank waiting for VRAM, and plain decode with
                // the drafter resident already runs at full target speed. Never
                // inject a ~500 ms synchronous mid-request park stall while a
                // request is actively streaming; only yield proactively at an
                // idle boundary (or on-demand via ledger reclaim under VRAM
                // pressure).
                self.requests.is_empty()
            };
            if should_yield {
                let device_store = self.resources.ledgers().device().store();
                let expected_bytes = self
                    .head_component
                    .resident_device_bytes(&device_store)
                    .max(freed_bytes);
                let before = self.resources.ledgers().device().estimate().held_now();
                if self.yield_drafter_for_bank(bindings)? {
                    let after = self.resources.ledgers().device().estimate().held_now();
                    let yielded_bytes = before.saturating_sub(after).max(expected_bytes);
                    let interval =
                        (RUNTIME_YIELD_REPROBE_BASE_STEPS << self.drafter_yield.backoff.min(3)).min(4096);
                    let next_reprobe_at_steps = decode_steps.saturating_add(interval);
                    self.drafter_yield.enter_yield(
                        YieldReason::SustainedPlain {
                            next_reprobe_at_steps,
                        },
                        yielded_bytes,
                        decode_steps,
                        host_tier_epoch,
                    );
                    tracing::info!(
                        plain_streak = signal.plain_streak,
                        partial_bank,
                        slots = current_slots,
                        freed_bytes = yielded_bytes,
                        next_reprobe_at_steps,
                        "runtime-yielded drafter after sustained plain decode"
                    );
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        // Trigger B: memory-rent counterfactual — while drafting on a partial
        // bank, check whether handing the drafter's footprint to the expert
        // bank is predicted (via `decode_price()`) to beat active drafting by
        // at least 5%.
        if let Some((bank, plan)) = self.family.expert_bank().zip(self.expert_bank_plan()).filter(|_| partial_bank) {
            if signal.draft_streak >= RUNTIME_YIELD_DRAFT_STREAK {
                if let Some(draft_tps) = signal.draft_tps.filter(|&r| r.is_finite() && r > 0.0) {
                    let draft_bytes = self.head_component.own_bytes().unwrap_or(0);
                    if draft_bytes > 0 {
                        let est = self.resources.ledgers().device().estimate();
                        let baseline_slots = Self::bank_slots_in_release(&est, plan, current_slots, 0, 0, false);
                        let s_without = self.bank_slots_after_drafter_yield(plan, current_slots, draft_bytes);
                        if s_without > baseline_slots.max(current_slots) {
                            let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                            let held_with = plan.held_slots_runtime(current_slots, host_slots);
                            let held_without = plan.held_slots_runtime(s_without, host_slots);
                            if let Some(t_model_with) = self.decode_step_seconds(&held_with)? {
                                let t_model_without = self
                                    .decode_step_seconds(&held_without)?
                                    .expect("cached decode_price is available");
                                if let Some(pred_plain_tps) = counterfactual_predicted_plain_tps(
                                    structural_epoch,
                                    current_slots,
                                    s_without,
                                    draft_tps,
                                    signal.plain_seconds,
                                    t_model_with,
                                    t_model_without,
                                    self.drafter_yield.counterfactual_rejected,
                                ) {
                                    let device_store = self.resources.ledgers().device().store();
                                    let expected_bytes = self
                                        .head_component
                                        .resident_device_bytes(&device_store)
                                        .max(draft_bytes);
                                    let before = self.resources.ledgers().device().estimate().held_now();
                                    if self.yield_drafter_for_bank(bindings)? {
                                        let after = self.resources.ledgers().device().estimate().held_now();
                                        let yielded_bytes = before.saturating_sub(after).max(expected_bytes);
                                        self.drafter_yield.enter_yield(
                                            YieldReason::Counterfactual(CounterfactualTrial {
                                                baseline_draft_tps: draft_tps,
                                                slots_before: current_slots,
                                                target_slots: s_without,
                                                plain_samples: 0,
                                                plain_seconds_sum: 0.0,
                                            }),
                                            yielded_bytes,
                                            decode_steps,
                                            host_tier_epoch,
                                        );
                                        tracing::info!(
                                            slots_before = current_slots,
                                            target_slots = s_without,
                                            draft_bytes = yielded_bytes,
                                            draft_tps,
                                            pred_plain_tps,
                                            "runtime-yielded drafter for memory-rent counterfactual trial"
                                        );
                                        return Ok(true);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sustained winning drafting (surviving both Trigger A and Trigger B
        // with at least `RUNTIME_YIELD_DRAFT_STREAK` fresh decode steps since
        // the last re-probe window opened) clears prior yield backoff so a
        // later yield starts fresh at `RUNTIME_YIELD_REPROBE_BASE_STEPS` (512)
        // instead of ratcheting permanently toward 4096.
        if signal.draft_streak >= RUNTIME_YIELD_DRAFT_STREAK
            && decode_steps >= self.drafter_yield.reprobe_opened_at_steps().saturating_add(RUNTIME_YIELD_DRAFT_STREAK)
        {
            self.drafter_yield.backoff = 0;
        }

        Ok(false)
    }

    /// Reachable expert-bank slot count under counterfactual release of
    /// `released_committed` committed bytes and `reclaimed_cache` non-bank
    /// cache bytes, spanning both hold-deficit relief (`[floor, current]`) and
    /// gated growth (`[current, ceiling]`).
    fn bank_slots_in_release(
        est: &crate::memory::ledger::Estimate,
        plan: &crate::planning::ExpertBankPlan,
        current_slots: u64,
        released_committed: u64,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
    ) -> u64 {
        let charge = |slots| {
            plan.resident_charge(slots)
                .expect("invariant violated: a bank plan charges every size within its ceiling")
        };
        let floor = plan.floor();
        let current = current_slots.max(floor);
        let hold_slots = crate::experts::derived::slots_within(
            est.hold_room_after_release(released_committed, reclaimed_cache),
            (floor, current),
            &|s| Ok::<_, std::convert::Infallible>(charge(s)),
        )
        .unwrap_or_else(|never| match never {});
        let grow_room = est.bank_growth_room_after_release(
            released_committed,
            reclaimed_cache,
            evicts_graph_slots,
            plan.prefill_idle_class_bytes,
        );
        if hold_slots >= current && grow_room > 0 {
            crate::experts::derived::slots_within(
                grow_room,
                (current, plan.ceiling),
                &|s| Ok::<_, std::convert::Infallible>(charge(s)),
            )
            .unwrap_or_else(|never| match never {})
        } else {
            hold_slots
        }
    }

    /// Reachable expert-bank slot count if the drafter yields `freed_bytes`
    /// (splitting `freed_bytes` across `CacheKind::Drafter` when idle and
    /// `committed` when bound).
    ///
    /// Never hallucinates slot growth past [`Estimate::bank_growth_room_after_release`]
    /// when the store is over ceiling or `!admits_growth()`. When the bank
    /// ceiling is `Whole` (`plan.whole_at(plan.ceiling)`) and the drafter alone
    /// does not reach `Whole`, credits releasable `GraphSlots`/`Prefix`
    /// coalition room ONLY when those caches actually yield (`requests.is_empty()`
    /// or `*_yields_to_bank()`), the coalition crosses `Whole`, and the same
    /// caches without the drafter do NOT already cross `Whole`.
    fn bank_slots_after_drafter_yield(
        &self,
        plan: &crate::planning::ExpertBankPlan,
        current_slots: u64,
        freed_bytes: u64,
    ) -> u64 {
        let est = self.resources.ledgers().device().estimate();
        if freed_bytes == 0 {
            return Self::bank_slots_in_release(&est, plan, current_slots, 0, 0, false);
        }
        let drafter_cache = freed_bytes.min(est.cache_of(CacheKind::Drafter));
        let drafter_committed = freed_bytes.saturating_sub(drafter_cache);
        let direct = Self::bank_slots_in_release(
            &est,
            plan,
            current_slots,
            drafter_committed,
            drafter_cache,
            false,
        );
        if plan.whole_at(plan.ceiling) && !plan.whole_at(direct) {
            let releasable_gs = if self.requests.is_empty() || est.graph_slots_yield_to_bank() {
                self.idle_class.bytes().min(est.cache_of(CacheKind::GraphSlots))
            } else {
                0
            };
            let releasable_prefix = if self.requests.is_empty() || est.prefix_yields_to_bank() {
                est.releasable_prefix()
                    .saturating_add(est.prefix_unlocked_spare())
            } else {
                0
            };
            let coalition_cache = releasable_gs.saturating_add(releasable_prefix);
            if coalition_cache > 0 {
                let coalition_without = Self::bank_slots_in_release(
                    &est,
                    plan,
                    current_slots,
                    0,
                    coalition_cache,
                    releasable_gs > 0,
                );
                if !plan.whole_at(coalition_without) {
                    let coalition_with = Self::bank_slots_in_release(
                        &est,
                        plan,
                        current_slots,
                        drafter_committed,
                        drafter_cache.saturating_add(coalition_cache),
                        releasable_gs > 0,
                    );
                    if plan.whole_at(coalition_with) {
                        return coalition_with;
                    }
                }
            }
        }
        direct
    }

    /// Device VRAM footprint required to restore the runtime-yielded drafter.
    fn drafter_restore_bytes(&self) -> u64 {
        self.head_component
            .own_bytes()
            .unwrap_or(0)
            .max(self.drafter_yield.yielded_bytes())
    }

    /// Additional device prefill-arena headroom still needed beyond any
    /// currently held `IdleClass` or open `GroupClass` device claims.
    fn extra_prefill_reserve(&self) -> u64 {
        let prefill_reserve = self
            .expert_bank_plan()
            .map_or(0, |plan| plan.prefill_idle_class_bytes);
        if prefill_reserve == 0 {
            return 0;
        }
        let device_store = self.resources.ledgers().device().store();
        let group_bytes: u64 = self.group_class.as_ref().map_or(0, |class| {
            class
                .claims
                .iter()
                .chain(&class.idle)
                .filter(|claim| claim.store() == device_store)
                .map(crate::memory::ledger::Claim::bytes)
                .sum()
        });
        let held_prefill = self.idle_class.bytes().saturating_add(group_bytes);
        prefill_reserve.saturating_sub(held_prefill)
    }

    /// Reclaimable elastic `CacheKind::Bank` bytes above the bank's `floor`,
    /// clamped to live `CacheKind::Bank` holdings and `max_reclaim` (typically
    /// `drafter_bytes + extra_prefill_reserve`).
    ///
    /// - When `allow_whole` is `true` (used for `YieldReason::Pressure` and
    ///   Trigger B `YieldReason::CounterfactualRevert` restores), credits
    ///   elastic bank slots above `floor` even if the bank grew into `Whole`
    ///   residency, so transient pressure never causes a one-way permanent
    ///   drafter lockout while letting counterfactual Trigger A/B decide
    ///   honestly once the drafter is back.
    /// - When `allow_whole` is `false` (used for speculative re-probe after an
    ///   empirical Trigger A/B yield proved plain + larger bank beat drafting),
    ///   protects `Whole` (`RunStage::Resident`) residency by returning `0`.
    ///
    /// Capping at `drafter_bytes + extra_prefill_reserve` preserves zero
    /// oscillation under standing non-bank pressure: whenever
    /// `held_now - cheap_non_bank > limit`, `(held_now - cheap - R) + drafter_bytes
    /// > limit - extra_prefill_reserve` for every
    /// `R <= drafter_bytes + extra_prefill_reserve`.
    fn reclaimable_elastic_bank_bytes(&self, max_reclaim: u64, allow_whole: bool) -> u64 {
        if max_reclaim == 0 {
            return 0;
        }
        let Some(bank) = self.family.expert_bank() else {
            return 0;
        };
        if !allow_whole && self.is_bank_whole_resident(bank) {
            return 0;
        }
        let current_slots = bank.slots();
        let elastic_above_floor = match self.expert_bank_plan() {
            Some(plan) => {
                let floor = plan.floor();
                let current = current_slots.min(plan.ceiling);
                if current <= floor {
                    return 0;
                }
                let charge = |slots| {
                    plan.resident_charge(slots)
                        .expect("invariant violated: a bank plan charges every size within its ceiling")
                };
                charge(current).saturating_sub(charge(floor))
            }
            None => {
                let Ok(targets) = bank.targets() else {
                    return 0;
                };
                let Some(target) = targets
                    .into_iter()
                    .find(|t| t.holding == BankHolding::Experts)
                else {
                    return 0;
                };
                let floor = target.shape.floor_slots();
                let ceiling = target.shape.saturation_slots();
                let current = current_slots.min(ceiling);
                if current <= floor {
                    return 0;
                }
                (target.charge)(current).saturating_sub((target.charge)(floor))
            }
        };
        let est = self.resources.ledgers().device().estimate();
        elastic_above_floor
            .min(est.cache_of(CacheKind::Bank))
            .min(max_reclaim)
    }

    /// Before `try_bind_component(ReservationLane::Head)` calls `claim_growth`,
    /// synchronously reclaim up to `restore_bank_reclaim_bytes` from cheap
    /// caches (`Spare`, `Table`) and elastic `CacheKind::Bank` slots above
    /// `floor` whenever restoring the drafter would otherwise push holdings
    /// past the device hold limit (`min(bank_hold_ceiling, cap) - extra_prefill_reserve`).
    ///
    /// Without this bank-first step, `claim_growth` reclaims in ascending
    /// `Value` order — where a warm `Bank` often outvalues `GraphSlots`
    /// (`IdleClass`) and `Prefix` — either evicting `GraphSlots`/`Prefix`
    /// instead of shrinking back elastic bank slots, or leaving
    /// `held_now > bank_hold_ceiling` so the next flight boundary immediately
    /// re-fires `reclaim_over_bank_ceiling`.
    pub(super) fn reclaim_bank_growth_for_drafter_restore(&mut self, need: u64) {
        let Some((budget, allows_whole_bank)) = self.drafter_yield.restore_bank_reclaim() else {
            return;
        };
        if need == 0 {
            return;
        }
        let Some(bank) = self.family.expert_bank() else {
            self.drafter_yield.clear_restore_bank_reclaim();
            return;
        };
        if self.is_bank_whole_resident(bank) && !allows_whole_bank {
            self.drafter_yield.clear_restore_bank_reclaim();
            return;
        }
        let device = self.resources.ledgers().device();
        let est = device.estimate();
        let ceiling = est.bank_hold_ceiling();
        let limit = est.cap().map_or(ceiling, |cap| ceiling.min(cap));
        let target_limit = limit.saturating_sub(self.extra_prefill_reserve());
        let reclaim_need = est
            .held_now()
            .max(est.physical_resident())
            .saturating_add(need)
            .saturating_sub(target_limit);
        let to_reclaim = reclaim_need.min(budget);
        if to_reclaim == 0 {
            return;
        }
        let reclaimed = device.reclaim_kinds(
            to_reclaim,
            crate::memory::ledger::ReliefBoundary::Idle,
            |ck| matches!(ck, CacheKind::Spare | CacheKind::Table | CacheKind::Bank),
        );
        self.drafter_yield.consume_restore_bank_reclaim(reclaimed);
        tracing::info!(
            need,
            reclaim_need,
            budget,
            reclaimed,
            remaining_budget = self.drafter_yield.restore_bank_reclaim().map_or(0, |(b, _)| b),
            allows_whole = allows_whole_bank,
            "reclaimed elastic bank slots before restoring drafter"
        );
    }

    /// Whether restoring a non-pressure (empirical Trigger A/B) yielded
    /// drafter's device footprint fits within the device store's hold ceiling
    /// alongside a live `Whole` (`RunStage::Resident`) expert bank (after
    /// yielding lower-value caches `Spare`, `GraphSlots`, and releasable
    /// `Prefix`) without shrinking the `Whole` bank back to `Partial` SSD
    /// streaming.
    fn drafter_fits_beside_whole_bank(&self) -> bool {
        let drafter_bytes = self.drafter_restore_bytes();
        if drafter_bytes == 0 {
            return true;
        }
        let prefill_reserve = self
            .expert_bank_plan()
            .map_or(0, |plan| plan.prefill_idle_class_bytes);
        let est = self.resources.ledgers().device().estimate();
        if est.bank_reserve_excess() > 0 {
            return false;
        }
        let ceiling = est.bank_hold_ceiling();
        let limit = est.cap().map_or(ceiling, |cap| ceiling.min(cap));
        let releasable = est
            .cache_of(CacheKind::Spare)
            .saturating_add(est.cache_of(CacheKind::GraphSlots))
            .saturating_add(est.releasable_prefix())
            .saturating_add(est.prefix_unlocked_spare());
        let needed_after = est
            .held_now()
            .saturating_sub(releasable)
            .saturating_add(drafter_bytes);
        needed_after <= limit.saturating_sub(prefill_reserve)
    }

    /// Whether restoring a pressure-yielded drafter's device footprint fits
    /// within the device store's hold limit (`min(bank_hold_ceiling, cap)` for
    /// banked loads, or `min(budget, cap)` for unbanked loads) WITHOUT
    /// detaching warm `IdleClass` (`CacheKind::GraphSlots`) or evicting
    /// retained `CacheKind::Prefix`, while crediting reclaimable elastic
    /// `CacheKind::Bank` slots above `floor` (both `Partial` and `Whole`,
    /// capped at `drafter_bytes + extra_prefill_reserve` so standing non-bank
    /// pressure above `limit` still stays `false` with zero oscillation).
    fn drafter_fits_without_pressure(&self) -> bool {
        let drafter_bytes = self.drafter_restore_bytes();
        if drafter_bytes == 0 {
            return true;
        }
        let est = self.resources.ledgers().device().estimate();
        let has_bank = self.family.expert_bank().is_some();
        let reserve_excess = if has_bank {
            est.bank_reserve_excess()
        } else if est.is_wddm_local() {
            est.wddm_resident_reserve_excess()
        } else {
            est.bank_reserve_excess()
        };
        if reserve_excess > 0 {
            return false;
        }
        let base_ceiling = if has_bank {
            est.bank_hold_ceiling()
        } else if est.is_wddm_local() {
            est.wddm_resident_budget()
        } else {
            est.budget()
        };
        let limit = est.cap().map_or(base_ceiling, |cap| base_ceiling.min(cap));
        let extra_prefill = self.extra_prefill_reserve();
        let max_bank_reclaim = drafter_bytes.saturating_add(extra_prefill);
        let cheap_releasable = est
            .releasable_spare()
            .saturating_add(est.cache_of(CacheKind::Table))
            .saturating_add(self.reclaimable_elastic_bank_bytes(max_bank_reclaim, true));
        let needed_after = est
            .held_now()
            .saturating_sub(cheap_releasable)
            .saturating_add(drafter_bytes);
        needed_after <= limit.saturating_sub(extra_prefill)
    }

    /// Open a pending runtime-yield restore or backed-off re-probe window at
    /// a clean idle request boundary (`self.requests.is_empty()`), so restoring
    /// the drafter never interrupts an active decode stream with a synchronous
    /// bank shrink / `IdleClass` eviction / CUDA graph re-recording stall.
    pub(super) fn maybe_open_drafter_reprobe_at_idle(&mut self) {
        if !self.drafter_yield.is_yielded() || !self.requests.is_empty() {
            return;
        }
        let decode_steps = self.served.borrow().decode_steps;
        let current_slots = self.family.expert_bank().map_or(0, |b| b.slots());
        if let Some(bank) = self.family.expert_bank() {
            let host_tier_epoch = bank.host_tier_regime_epoch();
            self.drafter_yield
                .on_host_tier_epoch_change(host_tier_epoch, decode_steps);
        }
        let DrafterYieldPhase::Yielded { reason, .. } = self.drafter_yield.phase else {
            return;
        };
        let (allow_whole_reclaim, counterfactual_revert) = match reason {
            YieldReason::CounterfactualRevert => (true, true),
            YieldReason::Counterfactual(_) => return,
            YieldReason::Pressure {
                next_reprobe_at_steps,
            } => {
                if decode_steps < next_reprobe_at_steps || !self.drafter_fits_without_pressure() {
                    return;
                }
                (true, false)
            }
            YieldReason::SustainedPlain {
                next_reprobe_at_steps,
            } => {
                if decode_steps < next_reprobe_at_steps {
                    return;
                }
                if self
                    .family
                    .expert_bank()
                    .is_some_and(|bank| self.is_bank_whole_resident(bank))
                    && !self.drafter_fits_beside_whole_bank()
                {
                    return;
                }
                (false, false)
            }
        };
        let restore_bank_reclaim = self.reclaimable_elastic_bank_bytes(
            self.drafter_restore_bytes()
                .saturating_add(self.extra_prefill_reserve()),
            allow_whole_reclaim,
        );
        self.drafter_yield.open_reprobe(
            decode_steps,
            restore_bank_reclaim,
            allow_whole_reclaim,
            counterfactual_revert,
        );
        tracing::info!(
            decode_steps,
            current_slots,
            restore_bank_reclaim,
            allow_whole_reclaim,
            forced_restore = counterfactual_revert,
            backoff = self.drafter_yield.backoff,
            "runtime drafter yield re-probe window opened at idle"
        );
    }

    /// Park (discrete GPU, `ParkReason::RuntimeYield`, reserving 0 VRAM bytes)
    /// or unload (UMA / tight host RAM) the drafter head atomically so the
    /// elastic expert bank immediately grows into its footprint.
    fn yield_drafter_for_bank(&mut self, bindings: &mut StateBindings) -> Result<bool, DomainError> {
        if self.unchained(bindings).is_none() {
            return Ok(false);
        }
        self.conclude_chain()?;
        let changes = self.resources.ledgers().changes().clone();
        let freed = changes.change(|keeping| {
            self.evict_optional_component_with_reason(
                &keeping.claims(),
                OptionalComponent::Drafter,
                super::ParkPolicy::PreferPark,
                ParkReason::RuntimeYield,
            )
        })?;
        if freed {
            self.invalidate_decode_price_cache();
            self.memory.borrow().settled_read_after(self.resources.ledgers(), false);
        }
        Ok(freed)
    }

    /// Take a settled post-startup reading (`after_idle = true`) and grow the
    /// device expert bank synchronously into any headroom freed by releasing
    /// transient startup reserves (`head_upload_reserve`, `drafter_reserve`)
    /// and head import kernels after [`Self::bind_head`] (while
    /// `recorded_graphs_reserve` remains held on the ledger).
    ///
    /// Runs before `measure_load` and `warm_up` so the first request starts
    /// with the full post-startup bank capacity rather than waiting for
    /// background runtime growth.
    pub fn settle_bank_after_startup(&mut self) -> Result<(), DomainError> {
        if self.family.expert_bank().is_none() {
            return Ok(());
        }
        self.memory.borrow().settled_read_after(self.resources.ledgers(), true);
        let target_to = {
            let Some(bank) = self.family.expert_bank() else {
                return Ok(());
            };
            let targets = bank.targets()?;
            let parked = self.head_component.parked_bytes();
            targets
                .iter()
                .find(|t| t.holding == BankHolding::Experts)
                .and_then(|t| {
                    let est = self.resources.ledgers().of(t.tier).estimate();
                    let room = est.startup_bank_room(t.prefill_reserve, parked);
                    let to = crate::experts::derived::target_slots(room, &t.shape, &*t.charge);
                    let gained = (t.charge)(to).saturating_sub((t.charge)(t.at));
                    (to > t.at && gained >= t.shape.block_bytes()).then_some(to)
                })
        };
        if let Some(to) = target_to {
            let (tx, rx) = std::sync::mpsc::channel();
            let wake = crate::CompletionWake::new(move || {
                let _ = tx.send(());
            });
            if let BankStep::Begun(_) =
                self.grow_expert_bank(BankHolding::Experts, to, super::GrowthMode::Startup, wake, crate::CompletionWake::new(|| {}))?
            {
                let mut current_rx = rx;
                let finished = loop {
                    let _ = current_rx.recv_timeout(std::time::Duration::from_millis(10));
                    let (next_tx, next_rx) = std::sync::mpsc::channel();
                    let next_wake = crate::CompletionWake::new(move || {
                        let _ = next_tx.send(());
                    });
                    if let Some((done, _)) = self.advance_expert_bank(next_wake)? {
                        break done;
                    }
                    current_rx = next_rx;
                };
                if matches!(finished, super::BankResized::Grown { .. }) {
                    self.memory.borrow().settled_read_after(self.resources.ledgers(), true);
                }
            }
        }
        if let Some(bank) = self.family.expert_bank() {
            let _ = bank.settle_homes(self.resources.ledgers(), true)?;
        }
        Ok(())
    }

    /// A test's growth toward the bank's target, at a fresh probe: what the
    /// owner's follow begins where the target lies above the bank.
    #[cfg(test)]
    pub(crate) fn grow_settled(&mut self, wake: crate::CompletionWake) -> Result<BankStep, DomainError> {
        self.observe_memory();
        let bank = self.family.expert_bank().expect("a test grows a banked load");
        match self.next_bank_move(bank)? {
            Some((holding, BankMove::Grow { to })) => {
                self.grow_expert_bank(holding, to, super::GrowthMode::Serving, wake, crate::CompletionWake::new(|| {}))
            }
            _ => Ok(BankStep::AtLimit),
        }
    }

    /// A test's shrink of the experts' slots as a fall of their target by
    /// `bytes` makes it: to the shallowest size releasing them, down to the
    /// floor (`ElasticBank::released_to`), the bank answering as a shrink
    /// to its size where it is there: a resize still running is
    /// [`BankStep::Running`], not its destination read as the floor.
    #[cfg(test)]
    pub(crate) fn shrink_expert_bank_by(&mut self, bindings: &mut StateBindings, bytes: u64, wake: crate::CompletionWake) -> Result<BankStep, DomainError> {
        let bank = self.family.expert_bank().expect("a test shrinks a banked load");
        let to = bank.released_to(bytes)?.unwrap_or_else(|| bank.slots());
        self.shrink_expert_bank_to(bindings, BankHolding::Experts, to, wake)
    }
}

/// Whether growing `holding` on `tier` by `target_bytes` will first release
/// retired `IdleClass` (`CacheKind::GraphSlots`) buffers before allocating new
/// bank blocks.
///
/// Single owner shared by [`allow_bank_grow`] (so a standing [`GrowthRefusal`]
/// latch reopens only when `IdleClass` eviction is genuinely actionable, never
/// spinning) and [`ExecutorDomain::grow_expert_bank`] (which performs that
/// eviction).
fn growth_releases_idle_class(
    holding: BankHolding,
    tier: crate::planning::BankTier,
    target_bytes: u64,
    est: &crate::memory::ledger::Estimate,
    idle_class_bytes: u64,
) -> bool {
    let eligible = matches!(
        (holding, tier),
        (BankHolding::Experts, crate::planning::BankTier::Bank)
            | (BankHolding::Host, crate::planning::BankTier::Host)
    );
    if !eligible || idle_class_bytes == 0 {
        return false;
    }
    let free_headroom = match tier {
        crate::planning::BankTier::Host => est.pinned_free(),
        crate::planning::BankTier::Bank => est.bank_free(),
    }
    .saturating_sub(est.guarantee())
    .saturating_add(est.bank_spare());
    target_bytes > free_headroom
        && est.cache_of(CacheKind::GraphSlots) > 0
        && est.graph_slots_yield_to_bank()
}

/// Choose the next eligible resize toward `derived` targets: the first shrink
/// unconditionally, else the first growth passing [`allow_bank_grow`].
fn select_bank_move<'a>(
    derived: &[(&crate::experts::derived::HoldingTarget<'_>, u64)],
    ledger_of: impl Fn(crate::planning::BankTier) -> &'a crate::memory::ledger::Ledger,
    growth_refused: &[Option<super::GrowthRefusal>; crate::planning::BankTier::COUNT],
    last_grow_seconds: &[f64; crate::planning::BankTier::COUNT],
    idle_class_bytes: &[u64; crate::planning::BankTier::COUNT],
    serving: bool,
    now: Instant,
) -> Option<(BankHolding, BankMove)> {
    let mut first_grow = None;
    for &(target, slots) in derived {
        match crate::experts::derived::bank_move(slots, target.at) {
            None => continue,
            Some(mv @ BankMove::Shrink { .. }) => return Some((target.holding, mv)),
            Some(mv @ BankMove::Grow { to }) => {
                if first_grow.is_none()
                    && allow_bank_grow(
                        target,
                        to,
                        ledger_of(target.tier),
                        growth_refused[target.tier.index()].as_ref(),
                        last_grow_seconds[target.tier.index()],
                        idle_class_bytes[target.tier.index()],
                        serving,
                        now,
                    )
                {
                    first_grow = Some((target.holding, mv));
                }
            }
        }
    }
    first_grow
}

/// Whether a derived growth of `target` to `to` is worth taking:
/// - Defers `BankHolding::Table` growth while requests are active (`serving`),
///   because `resize_table` runs synchronously on the serving thread (stalling
///   active decode) and regrows cleanly at idle (`!serving`) instead.
/// - Requires at least one pool block (`gained >= block_bytes`), and for
///   partial `BankHolding::Table` growth (`to < sat`), at least the store's
///   `block_unit` so small wired jitter never fires tiny partial table resizes.
/// - For partial growth (`to < sat`), when both a live ledger `CacheKind::Bank`
///   valuation (`saved_seconds_per_byte > 0`) and an observed one-time resize
///   pause (`grow_pause_seconds > 0`) are known, admits iff the gained bytes'
///   expected saved seconds (`gained * saved_seconds_per_byte`) exceeds the
///   one-time resize pause cost (`grow_pause_seconds`), with zero arbitrary
///   byte caps (`256 MiB` / `sat_charge / 64`).
/// - Honors the per-tier allocator-refusal latch on `ledger`, reopening on
///   non-bank memory release, a genuine budget increase above the refusal
///   high-water mark, actionable yielding `IdleClass` eviction, or expiry of
///   the exponential probe backoff.
#[allow(clippy::too_many_arguments)]
fn allow_bank_grow(
    target: &crate::experts::derived::HoldingTarget<'_>,
    to: u64,
    ledger: &crate::memory::ledger::Ledger,
    growth_refused: Option<&super::GrowthRefusal>,
    grow_pause_seconds: f64,
    idle_class_bytes: u64,
    serving: bool,
    now: Instant,
) -> bool {
    if serving && matches!(target.holding, BankHolding::Table { .. }) {
        return false;
    }
    let sat = target.shape.saturation_slots();
    let gained = (target.charge)(to).saturating_sub((target.charge)(target.at));
    let est = ledger.estimate();
    let min_gain = match target.holding {
        BankHolding::Table { .. } if to < sat => target.shape.block_bytes().max(est.block_unit()),
        _ => target.shape.block_bytes(),
    };
    if gained < min_gain {
        return false;
    }
    if to < sat {
        let saved_per_byte = est.bank_value().seconds_per_byte();
        if saved_per_byte > 0.0 && grow_pause_seconds > 0.0 {
            let expected_saved = gained as f64 * saved_per_byte;
            if expected_saved <= grow_pause_seconds {
                return false;
            }
        }
    }
    if let Some(refusal) = growth_refused {
        let unit = target.shape.block_bytes().max(1);
        let budget_now = match target.tier {
            crate::planning::BankTier::Host => est.pinned_budget(),
            crate::planning::BankTier::Bank => est.bank_budget(),
        };
        let released = refusal.non_bank_held.saturating_sub(super::non_bank_held(&est)) >= unit;
        let budget_grew = budget_now.saturating_sub(refusal.budget) >= unit;
        let will_release_idle_class = !refusal.idle_class_yielded
            && growth_releases_idle_class(target.holding, target.tier, gained, &est, idle_class_bytes);
        let probe_due = now.saturating_duration_since(refusal.at) >= refusal.backoff;
        if !released && !budget_grew && !will_release_idle_class && !probe_due {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;

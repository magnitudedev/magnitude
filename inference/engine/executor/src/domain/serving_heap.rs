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
use crate::memory::ledger::{CacheKind, Cached, Claim, CommittedKind, Keeping, Value, ValueExt};
use magnitude_cost_model::WorkloadRates;
use std::time::Instant;

/// Project the observed marginal rows per lookup onto the bytes the
/// ledger can actually reclaim. A miss is measured zero work.
fn observed_prefix_value(tokens: f64, rate: f64, bytes: std::num::NonZeroU64) -> Value {
    Value::per_byte(tokens / rate, bytes)
}

/// Evidence for a single decode chain. A launch price for a different
/// shape or form cannot complete an unobserved alternative.
#[derive(Clone, Debug)]
pub struct TwoRowPricing {
    measured: Option<crate::experts::Measured>,
    rows: usize,
    verifies: usize,
    whole: bool,
    yielded: bool,
    pub(super) overhead: Option<magnitude_cost_model::VerifyOverhead>,
}

/// What still prevents a measured comparison. The plain service path
/// remains executable while the ranking is pending.
#[derive(Clone, Debug, PartialEq)]
pub enum FrontPending {
    NoMeasurements,
    JointDemand,
    Missing(Vec<magnitude_cost_model::Form>),
    Regime(Vec<magnitude_cost_model::RegimeObligation>),
}

/// The outcome of comparing all feasible measured forms.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontRegime {
    pub regime: magnitude_cost_model::Regime,
    pub running: usize,
    pub depth: usize,
    pub pass: magnitude_cost_model::Form,
    /// Number of covered front depths including plain.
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
    pub fn built(
        &self,
        requests: &[crate::RequestId],
        fronted: &[crate::RequestId],
    ) -> Result<crate::FrontPass, DomainError> {
        if let ([request], [candidate]) = (requests, fronted) {
            if request != candidate {
                return Err(DomainError::Input("front candidate is outside this launch".into()));
            }
            if !self.yielded {
                match self.selection(1, 1) {
                    Ok(selected) => return Ok(Self::single(*request, selected.pass)),
                    Err(pending) => {
                        tracing::debug!(?pending, "two-row pricing has pending obligations; serving plain pass");
                    }
                }
            }
        }
        Ok(crate::FrontPass::Built {
            form: crate::BuiltForm::Plain,
            depths: Default::default(),
        })
    }

    fn single(request: crate::RequestId, pass: magnitude_cost_model::Form) -> crate::FrontPass {
        use magnitude_cost_model::Form;
        let form = match pass {
            Form::Front(0) => crate::BuiltForm::Plain,
            Form::Front(_) => crate::BuiltForm::Front,
            Form::Verify(_) => crate::BuiltForm::Verify,
        };
        let depths = (pass.depth() > 0).then_some((request, pass.depth())).into_iter().collect();
        crate::FrontPass::Built { form, depths }
    }

    /// A measurement owner can request a particular feasible single-chain
    /// trial before ranking is possible. Only the observed launch contributes
    /// evidence. Serving never selects this path in response to missing data.
    pub fn trial(
        &self,
        request: crate::RequestId,
        available_guesses: usize,
        pass: magnitude_cost_model::Form,
    ) -> Result<crate::FrontPass, DomainError> {
        let depth = pass.depth();
        if depth >= self.rows || depth >= crate::experts::DEPTHS || depth > available_guesses
            || (self.yielded && depth > 0)
            || matches!(pass, magnitude_cost_model::Form::Verify(d) if d == 0 || d > self.verifies)
        {
            return Err(DomainError::Input(format!("infeasible single-chain trial {pass:?}")));
        }
        Ok(Self::single(request, pass))
    }

    /// Inspect the typed pending obligations (if any) preventing a final
    /// `Regime::selection` ranking, so producers able to discharge missing
    /// evidence or equal-cost ties see the exact [`FrontPending`] reason.
    pub fn pending_obligations(&self, requests: usize, fronted: usize) -> Option<FrontPending> {
        self.selection(requests, fronted).err()
    }

    /// A pending comparison never schedules a speculative re-probe.
    pub fn breaks_plain_continuation(&self, requests: usize) -> Result<bool, DomainError> {
        if self.yielded {
            return Ok(false);
        }
        match self.selection(requests, requests) {
            Ok(selected) => Ok(selected.pass != magnitude_cost_model::Form::Front(0)),
            Err(pending) => {
                tracing::debug!(?pending, requests, "two-row pricing pending; keeping plain continuation");
                Ok(false)
            }
        }
    }

    /// Callers consuming only resolved prices from a completed [`Regime::selection`].
    pub fn regime(&self, requests: usize, fronted: usize) -> Result<Option<FrontRegime>, DomainError> {
        match self.selection(requests, fronted) {
            Ok(selected) => Ok(Some(selected)),
            Err(pending) => {
                tracing::debug!(?pending, requests, fronted, "two-row pricing pending; no resolved regime");
                Ok(None)
            }
        }
    }

    /// Build the live measured [`magnitude_cost_model::Regime`] for one
    /// single-request world, failing closed with [`FrontPending`] if required
    /// per-depth observations are missing.
    pub fn build_regime(
        &self,
        requests: usize,
        fronted: usize,
    ) -> Result<(magnitude_cost_model::Regime, usize, usize), FrontPending> {
        use magnitude_cost_model::{
            Form, FreshLagModel, LiveObservation, Needed, NeededByForm, NonNegativeF64,
            StallObservation, StandObservation, UnitRate, VerifyOverhead,
        };
        if requests != 1 || fronted > 1 {
            return Err(FrontPending::JointDemand);
        }
        let m = self.measured.as_ref().filter(|_| fronted == 1)
            .ok_or(FrontPending::NoMeasurements)?;
        let deepest = self.rows.saturating_sub(1).min(crate::experts::DEPTHS - 1);
        let verifies = self.verifies.min(deepest);
        let mut missing = Vec::new();
        let mut observations = |verify: bool, limit: usize| {
            let mut compute = Vec::with_capacity(limit + 1);
            let mut needed = Vec::with_capacity(limit + 1);
            for d in 0..=limit {
                // Depth zero is the one shared plain pass.
                let verifying = verify && d > 0;
                let terms = m.terms_for(verifying, d);
                let uses = if self.whole {
                    Some(Needed::Executed(0.))
                } else {
                    m.needed[usize::from(verifying)][d]
                };
                if let (Some(t), Some(n)) = (terms, uses) {
                    compute.push(t.compute);
                    needed.push(n);
                } else if !verify || d > 0 {
                    missing.push(if verifying { Form::Verify(d) } else { Form::Front(d) });
                }
            }
            (compute, needed)
        };
        let (resident, front) = observations(false, deepest);
        let (mut verify_resident, verify) = observations(true, verifies);
        if !missing.is_empty() {
            return Err(FrontPending::Missing(missing));
        }
        // `Regime::priced` requires `verify_resident.len() == resident.len()`.
        // Depths past `verifies` are never queried as `Form::Verify` (`accepts.len() == verifies`).
        if verify_resident.len() < resident.len() {
            verify_resident.extend_from_slice(&resident[verify_resident.len()..]);
        }
        let mut paths = if self.whole {
            Vec::new()
        } else {
            m.paths.clone().ok_or(FrontPending::NoMeasurements)?
        };
        let unobserved_waste = LiveObservation::unobserved(NonNegativeF64::ZERO);
        for path in &mut paths {
            path.wasted.front.resize(deepest + 1, unobserved_waste);
            path.wasted.verify.resize(verifies + 1, unobserved_waste);
        }
        let stand = match m.stand.and_then(UnitRate::new) {
            Some(rate) => LiveObservation::observed(rate),
            None => LiveObservation::unobserved(UnitRate::ONE),
        };
        let accepts = m.accepts[..verifies]
            .iter()
            .map(|&a| match a.and_then(UnitRate::new) {
                Some(rate) => StandObservation::Observed(rate),
                None => StandObservation::UnobservedCarryPrior,
            })
            .collect();
        let to_stall = |s: Option<f64>| match s.and_then(NonNegativeF64::new) {
            Some(v) => StallObservation::Observed(v),
            None => StallObservation::Unobserved,
        };
        let overhead = match self.overhead {
            Some(o) => LiveObservation::observed(o),
            None => LiveObservation::unobserved(VerifyOverhead::ZERO),
        };
        let fresh = match m.routes().fresh {
            FreshLagModel::ObservedWithIndependentTail(v) => v,
            FreshLagModel::IndependentUniform => Vec::new(),
        };
        let regime = magnitude_cost_model::Regime {
            resident,
            verify_resident,
            needed: NeededByForm { front, verify },
            stand,
            accepts,
            stall: to_stall(m.stall),
            front_stall: m.front_stall[..deepest].iter().copied().map(to_stall).collect(),
            verify_stall: m.verify_stall[..verifies].iter().copied().map(to_stall).collect(),
            overhead,
            paths,
            routes: magnitude_cost_model::VerifyRoutes { layers: m.layers, fresh },
        };
        Ok((regime, m.depth.min(deepest), deepest))
    }

    /// Single-request telemetry cannot distinguish assignments of the
    /// remaining rows between different requests. Keep that question open
    /// until the joint demand and acceptance observations exist.
    pub fn selection(&self, requests: usize, fronted: usize) -> Result<FrontRegime, FrontPending> {
        let (regime, running, deepest) = self.build_regime(requests, fronted)?;
        let (depth, pass) = regime.selection().map_err(FrontPending::Regime)?;
        Ok(FrontRegime {
            regime,
            running,
            depth,
            pass,
            observational_coverage_depths: deepest + 1,
        })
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
/// memory-rent counterfactual on a partial expert bank.
const RUNTIME_YIELD_DRAFT_STREAK: u64 = 16;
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

/// Single-owner runtime drafter memory yield state on [`ExecutorDomain`].
#[derive(Clone, Debug, Default)]
pub(super) struct RuntimeDrafterYield {
    yielded: bool,
    yielded_at_steps: u64,
    yielded_structural_epoch: u64,
    reprobe_opened_at_steps: u64,
    next_reprobe_at_steps: u64,
    backoff: u32,
    pending_restore_at_idle: bool,
    counterfactual: Option<CounterfactualTrial>,
    counterfactual_rejected: Option<CounterfactualRejection>,
}

impl RuntimeDrafterYield {
    pub(super) fn is_yielded(&self) -> bool {
        self.yielded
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
#[derive(Clone, Debug, Default)]
pub(super) struct Served {
    /// Decode steps: the bank's slots above its floor serve each.
    decode_steps: u64,
    /// Multi-place prompt groups opened: warm `GraphSlots` save their rebuild.
    pub(super) prompt_groups: u64,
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

    #[cfg(test)]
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
        match crate::memory::ledger::keep_cached(keeping, weights.into_iter().chain(binding).collect(), CommittedKind::Component) {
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
        // When an elastic bank has grown enough VRAM slots for a group to fit
        // all of its experts and we are at a quiet step boundary, rehome and
        // fill home slots BEFORE deriving targets so missing experts are copied
        // from HostTier before HostTier shrinks to 0.
        if bank.in_gap() {
            let allow_disk_fill = self.requests.is_empty();
            let _ = bank.settle_homes(self.resources.ledgers(), allow_disk_fill)?;
        }
        let mut next = self.next_bank_move(bank)?;
        if matches!(next, Some((_, BankMove::Shrink { .. })))
            && self.reclaim_over_bank_ceiling() > 0
        {
            next = self.next_bank_move(bank)?;
        }
        match next {
            None => {
                let _ = self.reclaim_over_bank_ceiling();
                Ok(Followed::Holds)
            }
            Some((holding, BankMove::Shrink { to })) => self.shrink_expert_bank_to(bindings, holding, to, wake).map(Followed::Shrank),
            Some((holding, BankMove::Grow { to })) => self.grow_expert_bank(holding, to, wake, slot_wake).map(Followed::Grew),
        }
    }

    /// Synchronously reclaim yielding caches (`GraphSlots`, `Prefix`) through
    /// the uniform ledger reclaimer when total store holdings sit above the
    /// elastic bank hold ceiling (`min(bank_hold_ceiling, cap)` /
    /// `min(pinned_budget, cap)`). Returns the total bytes reclaimed.
    fn reclaim_over_bank_ceiling(&self) -> u64 {
        let mut reclaimed = 0u64;
        let ledgers = self.resources.ledgers();
        let device = ledgers.device();
        let dev_est = device.estimate();
        let dev_ceiling = dev_est.bank_hold_ceiling();
        let dev_limit = dev_est.cap().map_or(dev_ceiling, |cap| dev_ceiling.min(cap));
        let dev_over = dev_est.held_now().saturating_sub(dev_limit);
        if dev_over > 0 {
            let gs_yields = dev_est.graph_slots_yield_to_bank();
            let prefix_yields = dev_est.prefix_yields_to_bank();
            if gs_yields || prefix_yields {
                reclaimed = reclaimed.saturating_add(device.reclaim_kinds(
                    dev_over,
                    crate::memory::ledger::ReliefBoundary::Idle,
                    |ck| (gs_yields && ck == CacheKind::GraphSlots) || (prefix_yields && ck == CacheKind::Prefix),
                ));
            }
        }
        let host = ledgers.host();
        if host.store() != device.store() {
            let host_est = host.estimate();
            let has_host_cache = host_est.cache_of(CacheKind::Table) > 0
                || self.family.expert_bank().is_some_and(|bank| bank.host_slots() > 0);
            if has_host_cache {
                let host_limit = host_est
                    .cap()
                    .map_or(host_est.pinned_budget(), |cap| host_est.pinned_budget().min(cap));
                let host_over = host_est.held_now().saturating_sub(host_limit);
                let gs_yields = host_est.graph_slots_yield_to_bank();
                let table_yields = host_est.cache_of(CacheKind::Table) > 0;
                if host_over > 0 && (table_yields || gs_yields) {
                    reclaimed = reclaimed.saturating_add(host.reclaim_kinds(
                        host_over,
                        crate::memory::ledger::ReliefBoundary::Idle,
                        |ck| (table_yields && ck == CacheKind::Table) || (gs_yields && ck == CacheKind::GraphSlots),
                    ));
                }
            }
        }
        reclaimed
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

    /// Compare retaining the bank's current holding against growing `holding`
    /// to `to`, amortizing `grow_pause_seconds` over the observed decode horizon.
    ///
    /// Returns `Ok(None)` when measured `DecodePrice` evidence is not yet
    /// available (cold startup), or `Ok(Some(admit))` when measured step times
    /// settle whether growing beats retaining current slots.
    pub(crate) fn admit_bank_growth(
        &self,
        bank: &dyn super::ElasticBank,
        holding: BankHolding,
        to: u64,
        sat: u64,
        grow_pause_seconds: f64,
    ) -> Result<Option<bool>, DomainError> {
        let cur_vram = bank.slots();
        let cur_host = bank.host_slots();
        let (tgt_vram, tgt_host) = match holding {
            BankHolding::Experts => (to, cur_host),
            BankHolding::Host => (cur_vram, to),
            BankHolding::Table { .. } => return Ok(None),
        };
        let (held_current, held_target) = match self.expert_bank_plan() {
            Some(plan) => {
                let host_c = if plan.tiered() { cur_host } else { 0 };
                let host_t = if plan.tiered() { tgt_host } else { 0 };
                (
                    plan.held_slots_runtime(cur_vram, host_c),
                    plan.held_slots_runtime(tgt_vram, host_t),
                )
            }
            None => {
                let to_usize = |v: u64| {
                    usize::try_from(v).expect("invariant violated: a bank's slots exceed usize")
                };
                (
                    magnitude_cost_model::HeldSlots::tiered(to_usize(cur_vram), to_usize(cur_host)),
                    magnitude_cost_model::HeldSlots::tiered(to_usize(tgt_vram), to_usize(tgt_host)),
                )
            }
        };
        if held_current == held_target {
            return Ok(None);
        }
        let Some(price) = self.decode_price_for_demand(None)? else {
            return Ok(None);
        };
        let current_s = price.step(&held_current).total_seconds;
        let target_s = price.step(&held_target).total_seconds;
        if !current_s.is_finite() || !target_s.is_finite() {
            return Err(DomainError::invariant(format!(
                "non-finite decode step price when comparing bank growth: current={current_s}, target={target_s}"
            )));
        }
        let decode_steps = self.served.borrow().decode_steps;
        let prior_steps = self.prior()?.decode_steps();
        let horizon_steps = if decode_steps > 0 { decode_steps } else { prior_steps }.max(1);
        let pause_per_step = if to < sat
            && grow_pause_seconds.is_finite()
            && grow_pause_seconds > 0.0
        {
            grow_pause_seconds / horizon_steps as f64
        } else {
            0.0
        };
        let admit = if pause_per_step > 0.0 {
            target_s + pause_per_step < current_s
        } else {
            target_s <= current_s
        };
        Ok(Some(admit))
    }

    /// The one resize toward `bank`'s derived targets, at the decode's price
    /// now: a shrink before any growth, filtering out sub-noise partial grows
    /// directly via measured `DecodePrice` (falling back to ledger valuation
    /// before `DecodePrice` is measured) so a suppressed growth never starves
    /// another holding.
    fn next_bank_move(&self, bank: &dyn super::ElasticBank) -> Result<Option<(BankHolding, BankMove)>, DomainError> {
        let serving = !self.requests.is_empty();
        let now = Instant::now();
        let grow_pauses = self
            .last_grow_pause
            .map(|pause| super::effective_grow_pause_seconds(pause, now));
        self.derive_bank(bank, |derived| {
            select_bank_move_with_policy(
                derived,
                |tier| self.resources.ledgers().of(tier),
                &self.growth_refused,
                &grow_pauses,
                self.idle_class.bytes(),
                serving,
                now,
                |holding, to, sat, pause| {
                    self.admit_bank_growth(bank, holding, to, sat, pause)
                },
            )
        })?
    }

    /// Begin one growth of `holding` to `to`, its derived target
    /// (`ElasticBank::grow`, which takes the growth's cache first via
    /// `Ledger::backing` / `backing_pinned`, synchronously reclaiming any
    /// yielding `Spare`, `GraphSlots`, or `Prefix` in `Value` order).
    fn grow_expert_bank(
        &mut self,
        holding: BankHolding,
        to: u64,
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
        let mut step = bank.grow(self.resources.ledgers(), holding, to, make_wake())?;
        if matches!(step, BankStep::Deferred)
            && !self.wants_idle_class_gap.get()
            && !self.resources.releasing_slots()
        {
            if let Some(tier) = bank_tier {
                let targets = bank.targets()?;
                if let Some(t) = targets.iter().find(|t| t.holding == holding) {
                    let est = self.resources.ledgers().of(tier).estimate();
                    let budget = match tier {
                        crate::planning::BankTier::Host => est.pinned_budget(),
                        crate::planning::BankTier::Bank => est.bank_budget(),
                    };
                    let limit = est.cap().map_or(budget, |cap| budget.min(cap));
                    let immediate_headroom = limit
                        .saturating_sub(est.held_now())
                        .saturating_sub(est.guarantee())
                        .saturating_add(est.bank_spare());
                    let clamped = crate::experts::derived::slots_within(
                        immediate_headroom,
                        (t.at, to),
                        &|s| Ok::<_, std::convert::Infallible>((t.charge)(s)),
                    )
                    .unwrap_or_else(|never| match never {});
                    let clamped_bytes = (t.charge)(clamped).saturating_sub((t.charge)(t.at));
                    if clamped > t.at && clamped < to && t.shape.admits_increment(clamped_bytes) {
                        step = bank.grow(self.resources.ledgers(), holding, clamped, make_wake())?;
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
    /// its slots were made (`SlotPool::grow`); elsewhere it records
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
            return Ok(Some(plan.held_slots_runtime(bank.slots(), bank.host_slots())));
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
    ///   its prefill), `prefix` (saved tokens per observed lookup);
    /// - an idle drafter or projector: the read of its weights a use would
    ///   pay again, along the model store's read line, over its uses.
    /// A kind whose figures are not priced yet keeps the ledger's value of a
    /// new entry.
    pub fn value_cache(&mut self, prefix: Option<f64>) -> Result<(), DomainError> {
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
            let (served_decode_steps, served_prompt_groups) = {
                let s = self.served.borrow();
                (s.decode_steps, s.prompt_groups)
            };
            let prior = self.prior()?;
            let prior_turn_steps = prior.decode_steps();
            let bank_uses = if served_decode_steps > 0 {
                served_decode_steps
            } else if served_prompt_groups > 0 {
                prior_turn_steps
            } else {
                0
            };
            // `CacheKind::Prefix` is valued per observed lookup,
            // not cumulatively across all prompt groups, so its marginal bank
            // counterfactual must be priced over a commensurate per-request
            // decode horizon (`bank_uses / prompt_groups`) rather than lifetime
            // cumulative `bank_uses`.
            let prefix_bank_uses = if served_prompt_groups == 0 {
                bank_uses
            } else {
                bank_uses.div_ceil(served_prompt_groups).max(1)
            };
            let mut bank_whole_saved: Option<(f64, std::num::NonZeroU64)> = None;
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
                                if !plan.whole_at(current) || current <= floor {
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
                                Some((below_held, at_held, evict_bytes))
                            })
                            .map(|(below_held, at_held, evict_bytes)| -> Result<_, DomainError> {
                                let at_below = self
                                    .decode_step_seconds(&below_held)?
                                    .expect("cached decode_price is available");
                                let evict_saved = (at_below - at_held).max(0.0);
                                Ok((evict_saved > 0.0).then_some((evict_saved, evict_bytes)))
                            })
                            .transpose()?
                            .flatten();
                        bank_whole_saved = Some((saved.max(0.0), bytes));
                        let mut val = Value::recompute(saved.max(0.0), bank_uses, bytes);
                        if let Some((evict_saved, evict_bytes)) = marginal_evict {
                            val = val.max(Value::recompute(evict_saved, bank_uses, evict_bytes));
                        }
                        bank.value(val);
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
                let free_base = crate::experts::derived::slots_within(
                    base_room,
                    (current, plan.ceiling),
                    &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                )
                .unwrap_or_else(|never| match never {});
                // Also evaluate the retention counterfactual: when `C + Bank + V`
                // exceeds `bank_budget()` (or `cap()`), keeping victim cache `V`
                // forces the bank to shrink from `current` down to `hold_without`,
                // while evicting `V` defends `hold_with_victim` (and may also
                // unlock growth up to `with_victim_grow`). Pricing `[lo_slots, hi_slots]`
                // continuously across hold and growth prevents marginal value from
                // collapsing to `Value::NONE` the instant the bank reaches
                // `bank_budget()`.
                let hold_without = crate::experts::derived::slots_within(
                    est.hold_room_with(0),
                    (floor, current),
                    &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                )
                .unwrap_or_else(|never| match never {});
                let releasable_gs = self.idle_class.bytes().min(est.cache_of(CacheKind::GraphSlots));
                let prefix_total = est.releasable_prefix();
                if (free_base >= plan.ceiling && hold_without >= current)
                    || (releasable_gs == 0 && prefix_total == 0)
                {
                    (Some(Value::NONE), Some(Value::NONE))
                } else {
                    // On discrete tiered devices, device-store eviction leaves
                    // `host_slots` fixed; on UMA (`!plan.tiered()`), `host_slots`
                    // is 0 (`HeldSlots::unified`).
                    let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                    let floor_charge = charge(floor);
                    let current_charge = charge(current);
                    let lo_slots = if hold_without < current { hold_without } else { free_base };
                    let lo_held = plan.held_slots_runtime(lo_slots, host_slots);
                    if let Some(at_lo) = self.decode_step_seconds(&lo_held)? {
                        // Price the physically surrendered victim extent:
                        // - `GraphSlots` (`evicts_graph_slots = true`) releases whole
                        //   (`release_unit == victim_bytes`).
                        // - `Prefix` (`evicts_graph_slots = false`) uses `Reclaim::Deferred`
                        //   and drops whole retained prefix entries (`release_unit`), so even
                        //   a 1-byte shortfall pays at least one full `release_unit`!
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
                            let hold_with_victim = crate::experts::derived::slots_within(
                                est.hold_room_with(victim_bytes),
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
                                est.min_prefix_release(needed_growth, victim_bytes, release_unit, prefill_reserve)
                                    .unwrap_or(0)
                            } else {
                                let target_above_floor = charge(hi_slots).saturating_sub(floor_charge);
                                est.min_prefix_hold_release(target_above_floor, victim_bytes, release_unit)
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
                            Ok((Value::recompute(saved, uses.max(1), bytes), hi_slots))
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
                                            gs_val = gs_val.max(Value::recompute(saved, bank_uses.max(1), total_surrendered));
                                            prefix_val = prefix_val.max(Value::recompute(
                                                saved,
                                                prefix_bank_uses.max(1),
                                                total_surrendered,
                                            ));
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
                let prefix_fallback = bank_whole_saved
                    .map(|(saved, bytes)| Value::recompute(saved, prefix_bank_uses, bytes));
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
        if let (Some(tokens), Some(bytes)) = (prefix, std::num::NonZeroU64::new(self.retained_entry_bytes())) {
            let prefix_held = self.resources.ledgers().device().estimate().cache_of(CacheKind::Prefix);
            let entry_bytes = if prefix_held > 0 {
                std::num::NonZeroU64::new(bytes.get().min(prefix_held)).unwrap_or(bytes)
            } else {
                bytes
            };
            let rates = match held_step_seconds {
                Some(seconds) => self.serving_prior_at(Some(seconds))?,
                None => self.serving_prior()?,
            };
            if let Some(rates) = rates {
                self.state_slabs.value_prefix(observed_prefix_value(
                    tokens, rates.prefill_tokens_per_s, entry_bytes,
                ));
            }
        }
        let read = self.expert_measures().and_then(|measures| measures.read.measured().copied());
        let (drafter_import_seconds, served_drafter, vision_import_seconds, served_vision) = {
            let s = self.served.borrow();
            (s.drafter_import_seconds, s.drafter, s.vision_import_seconds, s.vision)
        };
        if let Some(bytes) = self.head_component.idle_bytes().and_then(std::num::NonZeroU64::new) {
            let read_seconds = read.map_or(0.0, |line| line.seconds(bytes.get()));
            let reload_seconds = drafter_import_seconds.max(read_seconds);
            if reload_seconds > 0.0 {
                self.head_component.value_idle(Value::recompute(reload_seconds, served_drafter.max(1), bytes));
            }
        }
        if let Some(bytes) = self.vision_component.idle_bytes().and_then(std::num::NonZeroU64::new) {
            let read_seconds = read.map_or(0.0, |line| line.seconds(bytes.get()));
            let reload_seconds = vision_import_seconds.max(read_seconds);
            if reload_seconds > 0.0 {
                self.vision_component.value_idle(Value::recompute(reload_seconds, served_vision.max(1), bytes));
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
        let served = self.served.borrow();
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
        let uses = served.prompt_groups.max(1);
        drop(served);
        if total_cost <= 0.0 {
            return;
        }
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
                    if self.resources.vision_graph().is_some_and(crate::VisionPool::has_taken_idle_slots) {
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
        if self.resources.vision_graph().is_some_and(crate::VisionPool::has_taken_idle_slots) {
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
    /// Transition any free (unlent) `VisionPool` activation/output slots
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
            None => resident(1, prior.decode_depth())?,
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
        let (Some(_), Some(bank)) = (self.launch_prices(), self.family.expert_bank()) else {
            return Ok(None);
        };
        let whole = match self.expert_bank_plan() {
            Some(plan) => plan.whole_at(bank.slots()),
            None => match (&self.streamed_layers, self.held_slots()?) {
                (Some(layers), Some(held)) => layers.whole(&held),
                _ => return Ok(None),
            },
        };
        if !whole && self.decode_price_depth()?.is_none() {
            return Ok(None);
        }
        let rows = self.chained_rows();
        let verifies = self.execution.policy().method().draft_rows();
        let regime_epoch = bank.regime_epoch();
        let bank_epoch = bank.bank_epoch();
        Ok(Some(TwoRowPricing {
            measured: bank.measured(),
            rows,
            verifies,
            whole,
            yielded: self.drafter_yield.is_yielded(),
            overhead: self.verify_turns.overhead(regime_epoch, bank_epoch),
        }))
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
        if self
            .expert_bank_plan()
            .is_some_and(|plan| plan.whole_at(bank.slots()))
        {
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
        let bank_vram = match vram {
            Some(v) => magnitude_cost_model::BankVram::Bounded(v),
            None => magnitude_cost_model::BankVram::WholeResident,
        };
        let vram_knee_rows = vram.and_then(|v| regime.vram_knee_rows(verifies, v));
        let front_stall_saved_by_row = regime.front_stall_saved_by_row(max_front);
        let front_stall_saved_per_row = front_stall_saved_by_row.first().copied().unwrap_or(0.0);
        let overhead = regime.overhead.copied();
        Ok(Some(StreamedVerifyPrior {
            regime_epoch: bank.regime_epoch(),
            structural_epoch: bank.structural_regime_epoch(),
            verify_seconds: regime.verify_prior_in_vram(verifies, bank_vram),
            compute_seconds: if regime.verify_resident.is_empty() {
                regime.resident.clone()
            } else {
                regime.verify_resident.clone()
            },
            io_seconds: (0..=verifies)
                .map(|k| regime.verify_io_seconds_in_vram(k, bank_vram))
                .collect(),
            front_stall_saved_per_row,
            front_stall_saved_by_row,
            carryover_covered_by_front: Vec::new(),
            front_waste_per_row: (1..=max_front)
                .map(|depth| regime.front_waste_per_row(depth))
                .collect(),
            verify_host_overhead_seconds: overhead.fixed.max(0.0),
            verify_host_overhead_per_step_seconds: overhead.per_step.max(0.0),
            accepts: regime
                .accepts
                .iter()
                .map(|obs| obs.as_observed().map(magnitude_cost_model::UnitRate::get))
                .collect(),
            stand: regime.stand.as_observed().map(|r| r.get()),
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
        match self.two_row_pricing()? {
            Some(pricing) => pricing.built(requests, fronted),
            None => Ok(crate::FrontPass::Built {
                form: crate::BuiltForm::Plain,
                depths: std::collections::BTreeMap::new(),
            }),
        }
    }

    /// Whether runtime adaptive control has yielded the drafter's VRAM/UMA back
    /// to the elastic expert bank.
    pub fn drafter_is_runtime_yielded(&self) -> bool {
        self.drafter_yield.is_yielded()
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
        let bank_info = self.family.expert_bank().zip(self.expert_bank_plan());
        let current_slots = bank_info.map_or(0, |(bank, _)| bank.slots());
        let structural_epoch = bank_info.map_or(0, |(bank, _)| bank.structural_regime_epoch());
        let cover_reading = bank_info.is_some_and(|(bank, _)| bank.cover().reading);
        let partial_bank = bank_info.is_some_and(|(bank, plan)| !plan.whole_at(bank.slots()));
        let decode_steps = self.served.borrow().decode_steps;

        if self.drafter_yield.yielded {
            // A structural service-path regime transition (e.g., cold SSD host
            // tier finishing warmup into RAM) invalidates a cold-regime yield:
            // reset backoff and restore cleanly at the next idle boundary.
            if structural_epoch != self.drafter_yield.yielded_structural_epoch {
                self.drafter_yield.counterfactual = None;
                self.drafter_yield.backoff = 0;
                self.drafter_yield.pending_restore_at_idle = true;
                self.drafter_yield.next_reprobe_at_steps = decode_steps;
            }
            // Trigger B counterfactual verification: measure actual plain
            // throughput after the bank grew into the yielded drafter's memory.
            if let Some(mut trial) = self.drafter_yield.counterfactual {
                let bank_grew = current_slots > trial.slots_before;
                let timed_out = decode_steps >= self.drafter_yield.yielded_at_steps + 12;
                if bank_grew || timed_out {
                    if let Some(step_s) = plain_step_seconds.filter(|&s| s.is_finite() && s > 0.0) {
                        trial.plain_samples += 1;
                        trial.plain_seconds_sum += step_s;
                    }
                    if trial.plain_samples >= COUNTERFACTUAL_MEASURE_STEPS {
                        let measured_plain_tps = trial.plain_samples as f64 / trial.plain_seconds_sum.max(1e-9);
                        if measured_plain_tps >= trial.baseline_draft_tps {
                            let interval = (RUNTIME_YIELD_REPROBE_BASE_STEPS << self.drafter_yield.backoff.min(3)).min(4096);
                            self.drafter_yield.counterfactual = None;
                            self.drafter_yield.next_reprobe_at_steps = decode_steps.saturating_add(interval);
                            tracing::info!(
                                measured_plain_tps,
                                baseline_draft_tps = trial.baseline_draft_tps,
                                slots_before = trial.slots_before,
                                current_slots,
                                next_reprobe_at_steps = self.drafter_yield.next_reprobe_at_steps,
                                "runtime drafter yield counterfactual confirmed: plain with larger bank beats drafting"
                            );
                        } else {
                            let measured_plain_seconds = trial.plain_seconds_sum / trial.plain_samples as f64;
                            self.drafter_yield.counterfactual = None;
                            self.drafter_yield.counterfactual_rejected = Some(CounterfactualRejection {
                                structural_epoch,
                                slots_before: trial.slots_before,
                                target_slots: trial.target_slots,
                                measured_plain_seconds,
                            });
                            self.drafter_yield.pending_restore_at_idle = true;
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
                        self.drafter_yield.counterfactual = Some(trial);
                    }
                }
            }
            self.maybe_open_drafter_reprobe_at_idle();
            return Ok(self.drafter_yield.yielded);
        }

        // Only yield while the drafter is resident and initial SSD cover reads
        // are not actively warming an expert bank.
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
                    return Ok(false);
                };
                let Some(measured) = pricing.measured.as_ref() else {
                    return Ok(false);
                };
                let mut draft_tps = None;
                let mut plain_seconds = None;
                let Some(front_regime) = pricing.regime(1, 1)? else {
                    return Ok(false);
                };
                {
                    let t0 = front_regime.regime.time(0);
                    if t0.is_finite() && t0 > 0.0 {
                        plain_seconds = Some(t0);
                    }
                    if let magnitude_cost_model::Form::Verify(depth) = front_regime.pass {
                        let tok_s = front_regime.regime.verify_time(depth);
                        if tok_s.is_finite() && tok_s > 0.0 {
                            draft_tps = Some(1.0 / tok_s);
                        }
                    }
                }
                DrafterYieldSignal {
                    plain_streak: measured.plain_streak,
                    draft_streak: measured.verify_streak,
                    draft_tps,
                    plain_seconds,
                }
            }
        };

        // Trigger A: sustained plain decode -> yield drafter so prefill skips
        // target feature fusion and head KV injection and freed VRAM/UMA serves
        // KV/prefix caches or elastic expert-bank growth.
        // Require at least `RUNTIME_YIELD_PLAIN_STREAK` fresh decode steps
        // since the last re-probe window opened so plain steps accumulated
        // while yielded never immediately re-trigger a yield before probing.
        if signal.plain_streak >= RUNTIME_YIELD_PLAIN_STREAK
            && decode_steps >= self.drafter_yield.reprobe_opened_at_steps.saturating_add(RUNTIME_YIELD_PLAIN_STREAK)
        {
            let freed_bytes = self.head_component.own_bytes().unwrap_or(0);
            if self.yield_drafter_for_bank(bindings)? {
                let interval = (RUNTIME_YIELD_REPROBE_BASE_STEPS << self.drafter_yield.backoff.min(3)).min(4096);
                self.drafter_yield.yielded = true;
                self.drafter_yield.yielded_at_steps = decode_steps;
                self.drafter_yield.yielded_structural_epoch = structural_epoch;
                self.drafter_yield.pending_restore_at_idle = false;
                self.drafter_yield.next_reprobe_at_steps = decode_steps.saturating_add(interval);
                self.drafter_yield.counterfactual = None;
                tracing::info!(
                    plain_streak = signal.plain_streak,
                    partial_bank,
                    slots = current_slots,
                    freed_bytes,
                    next_reprobe_at_steps = self.drafter_yield.next_reprobe_at_steps,
                    "runtime-yielded drafter after sustained plain decode"
                );
                return Ok(true);
            }
            return Ok(false);
        }

        // Trigger B: memory-rent counterfactual — while drafting on a partial
        // bank, check whether handing the drafter's footprint to the expert
        // bank is predicted (via `decode_price()`) to beat active drafting by
        // at least 5%.
        let Some((bank, plan)) = bank_info.filter(|_| partial_bank) else {
            return Ok(false);
        };
        if signal.draft_streak >= RUNTIME_YIELD_DRAFT_STREAK {
            if let Some(draft_tps) = signal.draft_tps.filter(|&r| r.is_finite() && r > 0.0) {
                let draft_bytes = self.head_component.own_bytes().unwrap_or(0);
                if draft_bytes > 0 {
                    let charge = |slots| {
                        plan.resident_charge(slots)
                            .expect("invariant violated: a bank plan charges every size within its ceiling")
                    };
                    let s_without = crate::experts::derived::slots_within(
                        draft_bytes,
                        (current_slots, plan.ceiling),
                        &|s| Ok::<_, std::convert::Infallible>(charge(s)),
                    )
                    .unwrap_or_else(|never| match never {});
                    if s_without > current_slots {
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
                                if self.yield_drafter_for_bank(bindings)? {
                                    self.drafter_yield.yielded = true;
                                    self.drafter_yield.yielded_at_steps = decode_steps;
                                    self.drafter_yield.yielded_structural_epoch = structural_epoch;
                                    self.drafter_yield.pending_restore_at_idle = false;
                                    self.drafter_yield.counterfactual = Some(CounterfactualTrial {
                                        baseline_draft_tps: draft_tps,
                                        slots_before: current_slots,
                                        target_slots: s_without,
                                        plain_samples: 0,
                                        plain_seconds_sum: 0.0,
                                    });
                                    tracing::info!(
                                        slots_before = current_slots,
                                        target_slots = s_without,
                                        draft_bytes,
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

        Ok(false)
    }

    /// Open a pending runtime-yield restore or backed-off re-probe window at
    /// a clean idle request boundary (`self.requests.is_empty()`), so restoring
    /// the drafter never interrupts an active decode stream with a synchronous
    /// bank shrink / `IdleClass` eviction / CUDA graph re-recording stall.
    pub(super) fn maybe_open_drafter_reprobe_at_idle(&mut self) {
        if !self.drafter_yield.yielded || !self.requests.is_empty() {
            return;
        }
        let decode_steps = self.served.borrow().decode_steps;
        let current_slots = self.family.expert_bank().map_or(0, |b| b.slots());
        if let Some(bank) = self.family.expert_bank() {
            if bank.structural_regime_epoch() != self.drafter_yield.yielded_structural_epoch {
                self.drafter_yield.counterfactual = None;
                self.drafter_yield.backoff = 0;
                self.drafter_yield.pending_restore_at_idle = true;
                self.drafter_yield.next_reprobe_at_steps = decode_steps;
            }
        }
        if self.drafter_yield.pending_restore_at_idle
            || (self.drafter_yield.counterfactual.is_none()
                && decode_steps >= self.drafter_yield.next_reprobe_at_steps)
        {
            let forced_restore = self.drafter_yield.pending_restore_at_idle;
            self.drafter_yield.yielded = false;
            self.drafter_yield.pending_restore_at_idle = false;
            self.drafter_yield.reprobe_opened_at_steps = decode_steps;
            if !forced_restore {
                self.drafter_yield.backoff = self.drafter_yield.backoff.saturating_add(1).min(3);
            }
            tracing::info!(
                decode_steps,
                current_slots,
                forced_restore,
                backoff = self.drafter_yield.backoff,
                "runtime drafter yield re-probe window opened at idle"
            );
        }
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
                    (to > t.at && t.shape.admits_increment(gained)).then_some(to)
                })
        };
        if let Some(to) = target_to {
            let (tx, rx) = std::sync::mpsc::channel();
            let wake = crate::CompletionWake::new(move || {
                let _ = tx.send(());
            });
            if let BankStep::Begun(_) =
                self.grow_expert_bank(BankHolding::Experts, to, wake, crate::CompletionWake::new(|| {}))?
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
                self.grow_expert_bank(holding, to, wake, crate::CompletionWake::new(|| {}))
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
/// unconditionally, else the first growth passing [`allow_bank_grow`] and the
/// `S7` streamed-holding policy gate.
#[cfg(test)]
fn select_bank_move<'a>(
    derived: &[(&crate::experts::derived::HoldingTarget<'_>, u64)],
    ledger_of: impl Fn(crate::planning::BankTier) -> &'a crate::memory::ledger::Ledger,
    growth_refused: &[Option<super::GrowthRefusal>; crate::planning::BankTier::COUNT],
    last_grow_seconds: &[f64; crate::planning::BankTier::COUNT],
    idle_class_bytes: u64,
    serving: bool,
    now: Instant,
) -> Option<(BankHolding, BankMove)> {
    select_bank_move_with_policy(
        derived,
        ledger_of,
        growth_refused,
        last_grow_seconds,
        idle_class_bytes,
        serving,
        now,
        |_, _, _, _| Ok(None),
    )
    .expect("infallible unmeasured policy gate")
}

#[allow(clippy::too_many_arguments)]
fn select_bank_move_with_policy<'a>(
    derived: &[(&crate::experts::derived::HoldingTarget<'_>, u64)],
    ledger_of: impl Fn(crate::planning::BankTier) -> &'a crate::memory::ledger::Ledger,
    growth_refused: &[Option<super::GrowthRefusal>; crate::planning::BankTier::COUNT],
    last_grow_seconds: &[f64; crate::planning::BankTier::COUNT],
    idle_class_bytes: u64,
    serving: bool,
    now: Instant,
    mut holding_policy_admits: impl FnMut(BankHolding, u64, u64, f64) -> Result<Option<bool>, DomainError>,
) -> Result<Option<(BankHolding, BankMove)>, DomainError> {
    let mut first_grow = None;
    for &(target, slots) in derived {
        match crate::experts::derived::bank_move(slots, target.at) {
            None => continue,
            Some(mv @ BankMove::Shrink { .. }) => return Ok(Some((target.holding, mv))),
            Some(mv @ BankMove::Grow { to }) => {
                if first_grow.is_none() {
                    let pause = last_grow_seconds[target.tier.index()];
                    let policy_verdict = holding_policy_admits(
                        target.holding,
                        to,
                        target.shape.saturation_slots(),
                        pause,
                    )?;
                    let (policy_admits, effective_pause) = match policy_verdict {
                        Some(true) => (true, 0.0),
                        Some(false) => (false, 0.0),
                        None => (true, pause),
                    };
                    if policy_admits
                        && allow_bank_grow(
                            target,
                            to,
                            ledger_of(target.tier),
                            growth_refused[target.tier.index()].as_ref(),
                            effective_pause,
                            idle_class_bytes,
                            serving,
                            now,
                        )
                    {
                        first_grow = Some((target.holding, mv));
                    }
                }
            }
        }
    }
    Ok(first_grow)
}

/// Whether a derived growth of `target` to `to` is worth taking:
/// - Defers `BankHolding::Table` growth while requests are active (`serving`),
///   because `resize_table` runs synchronously on the serving thread (stalling
///   active decode) and regrows cleanly at idle (`!serving`) instead.
/// - Allows a free record join within existing pooled capacity. Positive
///   charge requires at least one pool block, and for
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
    if !target.shape.admits_increment(gained) {
        return false;
    }
    if matches!(target.holding, BankHolding::Table { .. })
        && (gained == 0 || (to < sat && gained < est.block_unit()))
    {
        return false;
    }
    if to < sat && gained > 0 {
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
        let will_release_idle_class =
            growth_releases_idle_class(target.holding, target.tier, gained, &est, idle_class_bytes);
        let probe_due = now.saturating_duration_since(refusal.at) >= refusal.backoff;
        if !released && !budget_grew && !will_release_idle_class && !probe_due {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;

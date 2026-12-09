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
        if self.verifies == 0 && self.whole {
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

/// Lifecycle of an optional component (drafter head or vision encoder).
/// A component without a loader is [`Self::Absent`] and can never hold
/// binding claims or idle cache.
pub(super) enum OptionalSlot<T: Clone> {
    /// This load has no such optional component.
    Absent,
    /// Present in the load, not currently bound.
    Unloaded(ComponentLoader<T>),
    /// Imported and bound for active use.
    Bound {
        loader: ComponentLoader<T>,
        binding: Vec<Claim>,
    },
    /// Bound while no request is resident; its weight and binding claims
    /// are held as cache on the ledger so they may be yielded under pressure.
    Idle {
        loader: ComponentLoader<T>,
        cache: IdleCache,
    },
    /// Temporarily kept in an open's keep phase before it either activates
    /// (`Bound`) or rolls back (`Idle`).
    Kept {
        loader: ComponentLoader<T>,
        weights: Vec<Claim>,
        binding: Vec<Claim>,
        binding_floors: Vec<u64>,
    },
    /// Temporarily parked in host RAM during wide single-stream target prefill
    /// so its device VRAM can serve `IdleClass`, without resetting `Served` or
    /// forcing disk re-import at the prefill→decode handoff.
    Parked {
        loader: ComponentLoader<T>,
        parked: crate::residency::ParkedComponent,
    },
}

/// What the load served since it opened, counted and never decayed: the
/// uses each cache holding's value counts since it was retained
/// (`memory::ledger::Value::recompute`). A component's count starts again
/// as it loads again.
#[derive(Clone, Copy, Debug, Default)]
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
    drafter: u64,
    /// Requests with images since the projector was imported.
    vision: u64,
    /// Measured wall-clock seconds to import and bind the drafter from cold.
    pub(super) drafter_import_seconds: f64,
    /// Measured wall-clock seconds to import and bind the vision projector from cold.
    pub(super) vision_import_seconds: f64,
}

impl Served {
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
    fn of(kind: CacheKind, weights: Vec<Claim>, binding: Vec<Claim>, prior_floors: Vec<u64>) -> Option<Self> {
        if weights.is_empty() && binding.is_empty() {
            return None;
        }
        let weights = weights
            .into_iter()
            .map(|claim| claim.into_cache(kind, crate::memory::ledger::Reclaim::Deferred))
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
            cached_binding.push(claim.into_cache(kind, crate::memory::ledger::Reclaim::Deferred));
        }
        Some(Self {
            weights,
            binding: cached_binding,
            binding_floors,
        })
    }

    /// Its bytes on the ledger.
    fn bytes(&self) -> u64 {
        self.weights.iter().chain(&self.binding).map(Cached::bytes).sum()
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

impl<T: Clone> OptionalSlot<T> {
    pub(super) fn from_loader(loader: Option<ComponentLoader<T>>) -> Self {
        match loader {
            Some(loader) => Self::Unloaded(loader),
            None => Self::Absent,
        }
    }

    pub(super) fn loader(&self) -> Option<&ComponentLoader<T>> {
        match self {
            Self::Absent => None,
            Self::Unloaded(loader)
            | Self::Bound { loader, .. }
            | Self::Idle { loader, .. }
            | Self::Kept { loader, .. }
            | Self::Parked { loader, .. } => Some(loader),
        }
    }

    pub(super) fn is_parked(&self) -> bool {
        matches!(self, Self::Parked { .. })
    }

    pub(super) fn parked_bytes(&self) -> u64 {
        match self {
            Self::Parked { parked, .. } => parked.total_bytes(),
            _ => 0,
        }
    }

    pub(super) fn is_bound_or_idle(&self) -> bool {
        matches!(self, Self::Bound { .. } | Self::Idle { .. })
    }

    /// Reversibly park this slot's imported weights in host RAM, releasing its
    /// device weights and binding claims while leaving `Served` untouched.
    /// Caller must have already unbound the component on the family.
    pub(super) fn park_to_host(
        &mut self,
        host_claim: Option<Claim>,
    ) -> Result<Option<u64>, crate::ResidencyError> {
        if !matches!(self, Self::Bound { .. } | Self::Idle { .. }) {
            return Ok(None);
        }
        let Some(loader) = self.loader() else {
            return Ok(None);
        };
        let Some(parked) = loader.park_to_host(host_claim)? else {
            return Ok(None);
        };
        let bytes = parked.total_bytes();
        let loader = match std::mem::replace(self, Self::Absent) {
            Self::Bound { loader, binding } => {
                drop(binding);
                loader
            }
            Self::Idle { loader, cache } => {
                drop(cache);
                loader
            }
            _ => unreachable!(),
        };
        *self = Self::Parked { loader, parked };
        Ok(Some(bytes))
    }

    pub(super) fn take_parked(&mut self) -> Option<crate::residency::ParkedComponent> {
        if !matches!(self, Self::Parked { .. }) {
            return None;
        }
        let Self::Parked { loader, parked } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        *self = Self::Unloaded(loader);
        Some(parked)
    }

    pub(super) fn put_parked(&mut self, parked: crate::residency::ParkedComponent) {
        let Self::Unloaded(loader) = std::mem::replace(self, Self::Absent) else {
            panic!("invariant violated: returning parked weights to a slot that is not unloaded");
        };
        *self = Self::Parked { loader, parked };
    }

    pub(super) fn imported(&self) -> bool {
        self.loader().is_some_and(ComponentLoader::imported)
    }

    pub(super) fn own_bytes(&self) -> Result<u64, &'static str> {
        self.loader().map_or(Ok(0), ComponentLoader::own_bytes)
    }

    pub(super) fn mark_bound(&mut self, binding: Vec<Claim>) {
        let Self::Unloaded(loader) = std::mem::replace(self, Self::Absent) else {
            panic!("invariant violated: binding an optional component that is not unloaded");
        };
        *self = Self::Bound { loader, binding };
    }

    pub(super) fn extend_binding(&mut self, claims: Vec<Claim>) {
        let Self::Bound { binding, .. } = self else {
            panic!("invariant violated: extending binding claims of an unbound optional component");
        };
        binding.extend(claims);
    }

    pub(super) fn clear_binding(&mut self) {
        if !matches!(self, Self::Bound { .. }) {
            return;
        }
        let Self::Bound { loader, .. } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        *self = Self::Unloaded(loader);
    }

    pub(super) fn unload(&mut self) {
        self.clear_binding();
        let _ = self.take_parked();
        if let Some(loader) = self.loader() {
            loader.unload();
        }
    }

    pub(super) fn idle(&mut self, kind: CacheKind) {
        if !matches!(self, Self::Bound { .. }) {
            return;
        }
        let Self::Bound { loader, binding } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        let weights = loader.take_claims();
        *self = match IdleCache::of(kind, weights, binding, Vec::new()) {
            Some(cache) => Self::Idle { loader, cache },
            None => Self::Bound { loader, binding: Vec::new() },
        };
    }

    pub(super) fn idle_cache(&self) -> Option<&IdleCache> {
        match self {
            Self::Idle { cache, .. } => Some(cache),
            _ => None,
        }
    }

    pub(super) fn take_idle_if(&mut self, predicate: impl FnOnce(&IdleCache) -> bool) -> Option<IdleCache> {
        if !matches!(self, Self::Idle { cache, .. } if predicate(cache)) {
            return None;
        }
        let Self::Idle { loader, cache } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        *self = Self::Unloaded(loader);
        Some(cache)
    }

    pub(super) fn keep(&mut self, keeping: &Keeping) -> Option<Vec<Cached>> {
        if !matches!(self, Self::Idle { .. }) {
            return None;
        }
        let Self::Idle {
            loader,
            cache: IdleCache { weights, binding, binding_floors },
        } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        let split = weights.len();
        match keeping.keep(weights.into_iter().chain(binding).collect(), CommittedKind::Component) {
            Ok(mut weights) => {
                let binding = weights.split_off(split);
                *self = Self::Kept { loader, weights, binding, binding_floors };
                None
            }
            Err(taken) => {
                *self = Self::Unloaded(loader);
                Some(taken)
            }
        }
    }

    /// Re-establish any unallocated runtime-scratch reserves stripped when
    /// this component idled. Returns the kept claims for unloading if the
    /// ledger cannot admit the reserve right now.
    pub(super) fn restore_reserves(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
    ) -> Option<Vec<Claim>> {
        let Self::Kept { binding, binding_floors, .. } = self else {
            return None;
        };
        for (claim, &floor) in binding.iter_mut().zip(binding_floors.iter()) {
            if floor > 0 && claim.restore_reserve(claiming, floor).is_err() {
                let Self::Kept { loader, mut weights, binding, .. } =
                    std::mem::replace(self, Self::Absent)
                else {
                    unreachable!()
                };
                *self = Self::Unloaded(loader);
                weights.extend(binding);
                return Some(weights);
            }
        }
        None
    }

    pub(super) fn activate(&mut self) {
        if !matches!(self, Self::Kept { .. }) {
            return;
        }
        let Self::Kept { loader, weights, binding, .. } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        loader.restore_claims(weights);
        *self = Self::Bound { loader, binding };
    }

    pub(super) fn idle_kept(&mut self, kind: CacheKind) {
        if !matches!(self, Self::Kept { .. }) {
            return;
        }
        let Self::Kept { loader, weights, binding, binding_floors } = std::mem::replace(self, Self::Absent) else {
            unreachable!()
        };
        *self = match IdleCache::of(kind, weights, binding, binding_floors) {
            Some(cache) => Self::Idle { loader, cache },
            None => Self::Bound { loader, binding: Vec::new() },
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
        // Clear any per-tier growth-refusal latch invalidated by synchronous
        // bank/table reclaim since the refusal was recorded.
        for tier in [crate::planning::BankTier::Bank, crate::planning::BankTier::Host] {
            if self.growth_refused[tier.index()]
                .is_some_and(|refusal| refusal.reclaim_epoch != bank.reclaim_epoch(tier))
            {
                self.growth_refused[tier.index()] = None;
            }
        }
        // Clear any prior gap request before re-deriving; `grow_expert_bank`
        // sets it again only if this flight boundary still needs a quiet gap
        // to release `IdleClass` (`CacheKind::GraphSlots`).
        self.wants_idle_class_gap = false;
        let next = self.next_bank_move(bank)?;
        match next {
            None => {
                self.release_over_budget_idle_class(slot_wake)?;
                Ok(Followed::Holds)
            }
            Some((holding, BankMove::Shrink { to })) => self.shrink_expert_bank_to(bindings, holding, to, wake).map(Followed::Shrank),
            Some((holding, BankMove::Grow { to })) => self.grow_expert_bank(holding, to, wake, slot_wake).map(Followed::Grew),
        }
    }

    /// Release yielding `IdleClass` (`CacheKind::GraphSlots`) when the expert
    /// bank is already holding its target yet total store holdings exceed the
    /// elastic bank ceiling (`min(bank_budget, cap)` / `min(pinned_budget, cap)`),
    /// preventing idle prompt-group buffers from lingering in the WDDM/TTM
    /// safety reserve band.
    fn release_over_budget_idle_class(&mut self, slot_wake: crate::CompletionWake) -> Result<(), DomainError> {
        if self.idle_class.bytes() == 0 || self.resources.releasing_slots() {
            return Ok(());
        }
        let ledgers = self.resources.ledgers();
        let device_est = ledgers.device().estimate();
        let device_limit = device_est
            .cap()
            .map_or(device_est.bank_budget(), |cap| device_est.bank_budget().min(cap));
        let device_over = device_est.held_now() > device_limit
            && device_est.cache_of(CacheKind::GraphSlots) > 0
            && device_est.graph_slots_yield_to_bank();
        let host_over = ledgers.host().store() != ledgers.device().store()
            && self.family.expert_bank().is_some_and(|bank| bank.host_slots() > 0)
            && {
                let host_est = ledgers.host().estimate();
                let host_limit = host_est
                    .cap()
                    .map_or(host_est.pinned_budget(), |cap| host_est.pinned_budget().min(cap));
                host_est.held_now() > host_limit
                    && host_est.cache_of(CacheKind::GraphSlots) > 0
                    && host_est.graph_slots_yield_to_bank()
            };
        if !device_over && !host_over {
            return Ok(());
        }
        let quiet = if self.idle_class.held_places().is_some() {
            let Some(quiet) = self.quiet() else {
                self.wants_idle_class_gap = true;
                return Ok(());
            };
            Some(quiet)
        } else {
            None
        };
        self.wants_idle_class_gap = false;
        let _ = Self::release_idle_class_slots(
            &self.family,
            &mut self.resources,
            &mut self.idle_class,
            &mut self.served,
            quiet,
            slot_wake,
        )?;
        Ok(())
    }

    /// Bytes of yielding `CacheKind::Prefix` on the device store that must be
    /// evicted before following the expert bank's target: either because total
    /// holdings exceed the device bank ceiling (`min(bank_budget, cap)`) while
    /// `Prefix` yields to `Bank`, or because a derived `BankHolding::Experts`
    /// growth requires `Prefix`'s room beyond free headroom, bank spare, and
    /// any `IdleClass` release.
    pub fn bank_prefix_deficit(&self) -> Result<u64, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            return Ok(0);
        };
        let est = self.resources.ledgers().device().estimate();
        let prefix_bytes = est.cache_of(CacheKind::Prefix);
        if prefix_bytes == 0 || !est.prefix_yields_to_bank() {
            return Ok(0);
        }
        let limit = est.cap().map_or(est.bank_budget(), |cap| est.bank_budget().min(cap));
        let over_limit = est.held_now().saturating_sub(limit);
        let grow_shortfall = if self.resources.releasing_slots() {
            0
        } else if let Some((BankHolding::Experts, BankMove::Grow { to })) = self.next_bank_move(bank)? {
            let target_bytes = bank
                .targets()?
                .into_iter()
                .find(|t| t.holding == BankHolding::Experts)
                .map_or(0, |t| (t.charge)(to).saturating_sub((t.charge)(t.at)));
            let free_headroom = limit
                .saturating_sub(est.held_now())
                .saturating_sub(est.guarantee())
                .saturating_add(est.bank_spare());
            let mut shortfall = target_bytes.saturating_sub(free_headroom);
            if growth_releases_idle_class(
                BankHolding::Experts,
                crate::planning::BankTier::Bank,
                target_bytes,
                &est,
                self.idle_class.bytes(),
            ) {
                shortfall = shortfall.saturating_sub(
                    self.idle_class.bytes().min(est.cache_of(CacheKind::GraphSlots)),
                );
            }
            shortfall
        } else {
            0
        };
        Ok(over_limit.max(grow_shortfall).min(prefix_bytes))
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
        self.derive_bank(bank, |derived| {
            select_bank_move(
                derived,
                |tier| self.resources.ledgers().of(tier),
                &self.growth_refused,
                &self.last_grow_seconds,
                self.idle_class.bytes(),
                serving,
            )
        })
    }

    /// Begin one growth of `holding` to `to`, its derived target
    /// (`ElasticBank::grow`, which takes the growth's cache first).
    fn grow_expert_bank(
        &mut self,
        holding: BankHolding,
        to: u64,
        wake: crate::CompletionWake,
        slot_wake: crate::CompletionWake,
    ) -> Result<BankStep, DomainError> {
        let started = Instant::now();
        // Runtime `BankTier::Host` growth yields to active decode steps with a
        // 500 ms idle debounce (`Shared::backing_slot`), so starting one while
        // requests are active leaves a sleeping resize that holds
        // `resize_held.runs() == true` and poisons `launch_epoch()` for the
        // entire request. Defer host-tier growth until no requests are active.
        if holding == BankHolding::Host && !self.requests.is_empty() {
            return Ok(BankStep::Deferred);
        }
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
        // If the ledger derived this bank/host growth by pricing
        // `CacheKind::GraphSlots` below `CacheKind::Bank`, release `IdleClass`
        // and wait for its buffers to finish dropping on the release thread
        // before calling `bank.grow` so device VRAM or pinned host RAM never
        // holds both the idle graph slots and the newly allocated bank blocks
        // simultaneously. Auxiliary `Table` holdings never evict warm
        // `GraphSlots` (only `CacheKind::Bank` is valued against it).
        let bank_tier = match (holding, bank.holding_storage(holding)?) {
            (BankHolding::Experts, crate::planning::BankTier::Bank) => Some(crate::planning::BankTier::Bank),
            (BankHolding::Host, crate::planning::BankTier::Host) => Some(crate::planning::BankTier::Host),
            _ => None,
        };
        let mut to = to;
        if let Some(tier) = bank_tier {
            // Wait for any in-flight async `IdleClass` slot/buffer release to
            // finish before beginning a bank/host growth, even if current free
            // headroom would cover a partial growth: otherwise `bank.grow`
            // races the release worker, overlaps peak memory with retiring
            // prompt-group buffers, and fragments growth into a smaller step
            // that can strand slots below `block_bytes`.
            if self.resources.releasing_slots() {
                return Ok(BankStep::Deferred);
            }
            let est = self.resources.ledgers().of(tier).estimate();
            let targets = bank.targets()?;
            let target = targets.iter().find(|t| t.holding == holding);
            let target_bytes = target.map_or(0, |t| (t.charge)(to).saturating_sub((t.charge)(t.at)));
            if growth_releases_idle_class(holding, tier, target_bytes, &est, self.idle_class.bytes()) {
                let Some(quiet) = self.quiet() else {
                    self.wants_idle_class_gap = true;
                    return Ok(BankStep::Deferred);
                };
                self.wants_idle_class_gap = false;
                if Self::release_idle_class_slots(
                    &self.family,
                    &mut self.resources,
                    &mut self.idle_class,
                    &mut self.served,
                    Some(quiet),
                    slot_wake,
                )? {
                    return Ok(BankStep::Deferred);
                }
            }
            // If `derived::derive` credited yielding `Reclaim::Deferred` cache
            // (e.g. `CacheKind::Prefix`) that could not be evicted at this
            // boundary (such as mid-chain decode or a shared state-pool block),
            // clamp `to` to what immediately fits inside `min(budget, cap)`
            // instead of letting `Ledger::backing` refuse the full target and
            // stranding the bank at its lower slot count for the whole request.
            if let Some(t) = target {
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
                if target_bytes > immediate_headroom {
                    let clamped = crate::experts::derived::slots_within(
                        immediate_headroom,
                        (t.at, to),
                        &|s| Ok::<_, std::convert::Infallible>((t.charge)(s)),
                    )
                    .unwrap_or_else(|never| match never {});
                    let clamped_bytes = (t.charge)(clamped).saturating_sub((t.charge)(t.at));
                    if clamped <= t.at || clamped_bytes < t.shape.block_bytes() {
                        return Ok(BankStep::Deferred);
                    }
                    to = clamped;
                }
            }
        }
        let start_reclaim_epoch = bank.reclaim_epoch(bank.holding_storage(holding)?);
        let step = bank.grow(self.resources.ledgers(), holding, to, wake)?;
        if let BankStep::Begun(tier) = step {
            self.resize_held.begin(tier, started);
            self.growth_refused[tier.index()] = None;
            self.growth_reclaim_epoch[tier.index()] = Some(start_reclaim_epoch);
            self.last_grow_seconds[tier.index()] = started.elapsed().as_secs_f64();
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
                bank.shrink(holding, to, &mut || self.queue.conclude(&mut self.requests, experts, Some(bank)), wake)?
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
            self.served.decode_steps += 1;
        }
    }

    /// A request arrived, its input encoded by the vision projector where
    /// `vision`: a use of the drafter, and of the projector with images.
    pub fn served_request(&mut self, vision: bool) {
        self.served.drafter += u64::from(self.head_component.imported());
        self.served.vision += u64::from(vision && self.vision_component.imported());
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
    ///   its prefill), `prefix` (its holder's figures: saved tokens and hits);
    /// - an idle drafter or projector: the read of its weights a use would
    ///   pay again, along the model store's read line, over its uses.
    /// A kind whose figures are not priced yet keeps the ledger's value of a
    /// new entry.
    pub fn value_cache(&mut self, prefix: Option<(u64, u64)>) -> Result<(), DomainError> {
        let mut held_step_seconds = None;
        if let Some(bank) = self.family.expert_bank() {
            let device_ledger = self.resources.ledgers().device().clone();
            // Value the bank over at least the workload prior's expected
            // decode steps for the prompt groups already admitted, so at
            // decode start (`decode_steps == 0`, `prompt_groups >= 1`) and
            // during early drafted decode `CacheKind::Bank` is compared to
            // `CacheKind::GraphSlots` (`IdleClass`) on a commensurate
            // per-request horizon instead of `0` uses.
            let prior_steps = self.served.prompt_groups.saturating_mul(self.prior()?.decode_steps());
            let bank_uses = self.served.decode_steps.max(prior_steps);
            if let Some(bytes) = std::num::NonZeroU64::new(device_ledger.estimate().cache_of(CacheKind::Bank)) {
                if let Some(held) = self.held_slots()? {
                    let live_steps = bank.live_steps();
                    let measures_generation = self.measures_generation;
                    if let Some(cached) = self.bank_value_cache.as_ref().filter(|c| {
                        c.measures_generation == measures_generation
                            && c.held == held
                            && c.live_steps == live_steps
                    }) {
                        held_step_seconds = cached.held_step_seconds;
                        bank.value(Value::recompute(cached.saved.max(0.0), bank_uses, bytes));
                    } else if let Some(price) = self.decode_price()? {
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
                        let saved = if floor_held == held {
                            0.0
                        } else {
                            let at_held = price.step(&held).total_seconds;
                            held_step_seconds = Some(at_held);
                            price.step(&floor_held).total_seconds - at_held
                        };
                        bank.value(Value::recompute(saved.max(0.0), bank_uses, bytes));
                        self.bank_value_cache = Some(super::BankValueCache {
                            measures_generation,
                            held,
                            live_steps,
                            held_step_seconds,
                            saved,
                        });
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
                if free_base >= plan.ceiling && hold_without >= current {
                    (Some(Value::NONE), Some(Value::NONE))
                } else if let Some(price) = self.decode_price()? {
                    // On discrete tiered devices, device-store eviction leaves
                    // `host_slots` fixed; on UMA (`!plan.tiered()`), `host_slots`
                    // is 0 (`HeldSlots::unified`).
                    let host_slots = if plan.tiered() { bank.host_slots() } else { 0 };
                    let floor_charge = charge(floor);
                    let current_charge = charge(current);
                    let lo_slots = if hold_without < current { hold_without } else { free_base };
                    let lo_held = plan.held_slots_runtime(lo_slots, host_slots);
                    let at_lo = if lo_slots == current {
                        held_step_seconds.unwrap_or_else(|| price.step(&lo_held).total_seconds)
                    } else {
                        price.step(&lo_held).total_seconds
                    };
                    // Price the physically surrendered victim extent:
                    // - `GraphSlots` (`evicts_graph_slots = true`) releases whole
                    //   (`release_unit == victim_bytes`).
                    // - `Prefix` (`evicts_graph_slots = false`) uses `Reclaim::Deferred`
                    //   and drops whole retained prefix entries (`release_unit`), so even
                    //   a 1-byte shortfall pays at least one full `release_unit`!
                    let marginal_for = |victim_bytes: u64, release_unit: u64, evicts_graph_slots: bool| -> Value {
                        if victim_bytes == 0 {
                            return Value::NONE;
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
                            return Value::NONE;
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
                            return Value::NONE;
                        };
                        let victim_held = plan.held_slots_runtime(hi_slots, host_slots);
                        let saved = (at_lo - price.step(&victim_held).total_seconds).max(0.0);
                        Value::recompute(saved, bank_uses.max(1), bytes)
                    };
                    let releasable_gs = self.idle_class.bytes().min(est.cache_of(CacheKind::GraphSlots));
                    let prefix_total = est.cache_of(CacheKind::Prefix);
                    let prefix_entry = self.retained_entry_bytes().min(prefix_total);
                    let prefix_unit = if prefix_entry > 0 { prefix_entry } else { prefix_total };
                    (
                        Some(marginal_for(releasable_gs, releasable_gs, true)),
                        Some(marginal_for(prefix_total, prefix_unit, false)),
                    )
                } else {
                    (Some(Value::NONE), Some(Value::NONE))
                }
            } else {
                (None, None)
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
                        if free_base >= host_ceiling && hold_without >= current_host {
                            Some(Value::NONE)
                        } else if let Some(price) = self.decode_price()? {
                            let releasable_gs = self.idle_class.bytes().min(host_est.cache_of(CacheKind::GraphSlots));
                            let total_gs = self.idle_class.bytes();
                            let lo_host = if hold_without < current_host { hold_without } else { free_base };
                            let value = if releasable_gs == 0 {
                                Value::NONE
                            } else {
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
                                if hi_host <= lo_host {
                                    Value::NONE
                                } else if let Some(bytes) = std::num::NonZeroU64::new(total_gs) {
                                    let lo_held = plan.held_slots_runtime(bank.slots(), lo_host);
                                    let at_lo = if lo_host == current_host {
                                        held_step_seconds.unwrap_or_else(|| price.step(&lo_held).total_seconds)
                                    } else {
                                        price.step(&lo_held).total_seconds
                                    };
                                    let victim_held = plan.held_slots_runtime(bank.slots(), hi_host);
                                    let saved = (at_lo - price.step(&victim_held).total_seconds).max(0.0);
                                    Value::recompute(saved, bank_uses.max(1), bytes)
                                } else {
                                    Value::NONE
                                }
                            };
                            Some(value)
                        } else {
                            Some(Value::NONE)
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
        if let (Some((tokens, hits)), Some(bytes)) = (prefix, std::num::NonZeroU64::new(self.retained_entry_bytes())) {
            let rates = match held_step_seconds {
                Some(seconds) => self.serving_prior_at(Some(seconds))?,
                None => self.serving_prior()?,
            };
            if let Some(rates) = rates {
                let seconds = tokens as f64 / rates.prefill_tokens_per_s;
                self.state_slabs.value_prefix(Value::recompute(seconds, hits.max(1), bytes));
            }
        }
        let read = self.expert_measures().and_then(|measures| measures.read.measured().copied());
        let served = self.served;
        for (cache, uses, measured_import) in [
            (self.head_component.idle_cache(), served.drafter, served.drafter_import_seconds),
            (self.vision_component.idle_cache(), served.vision, served.vision_import_seconds),
        ] {
            let Some(cache) = cache else { continue };
            let Some(bytes) = std::num::NonZeroU64::new(cache.bytes()) else { continue };
            let read_seconds = read.map_or(0.0, |line| line.seconds(bytes.get()));
            let reload_seconds = measured_import.max(read_seconds);
            if reload_seconds > 0.0 {
                cache.value(Value::recompute(reload_seconds, uses.max(1), bytes));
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
        let total_cost = self.idle_class.rebuild_seconds()
            + self
                .served
                .graph_slots_surrender_seconds_for(device_bytes, scale_by_bytes)
                .unwrap_or(0.0);
        if total_cost <= 0.0 {
            return;
        }
        let uses = self.served.prompt_groups.max(1);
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
    fn detach_idle_class_group(
        family: &F,
        resources: &super::AllocatedResources,
        idle_class: &super::state::IdleClass,
        served: &mut Served,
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
                served.record_graph_slots_surrender(detach_s, detached_bytes);
                tracing::info!(
                    detach_micros = (detach_s * 1e6) as u64,
                    detached_bytes,
                    "detached retired prompt group buffers"
                );
            }
        }
        Ok(retired)
    }

    fn release_idle_class_slots(
        family: &F,
        resources: &mut super::AllocatedResources,
        idle_class: &mut super::state::IdleClass,
        served: &mut Served,
        quiet: Option<super::Quiet>,
        wake: crate::CompletionWake,
    ) -> Result<bool, DomainError> {
        let retired = if idle_class.held_places().is_some() {
            let quiet = quiet.expect("invariant violated: detaching held graph-slot places requires a quiet bank gap");
            Self::detach_idle_class_group(family, resources, idle_class, served, quiet)?
        } else {
            None
        };
        Ok(resources.release_idle_slots(idle_class.release(), retired, wake))
    }

    /// Free what the ledger took of the load's cache other than the bank's
    /// (which follows its target) and the retained prefixes' (which their
    /// holder evicts, [`Self::prefix_owed`]): the spare slabs' empty slabs,
    /// the idle graph slots off this thread (`wake` completed once they
    /// are), an idle optional component whole. An optional component idles
    /// as cache first where no request is resident. Between flights only:
    /// the queued steps are orphaned where slabs leave the stores, so spare
    /// slabs wait while a chain is under way ([`Self::chain_holder`]).
    pub fn release_yielded(&mut self, bindings: &mut StateBindings, wake: crate::CompletionWake) -> Result<Yielded, DomainError> {
        self.idle_optional();
        let mut freed = self.take_finished_state_pool_release();
        if self.head_component.idle_cache().is_some_and(IdleCache::taken) {
            if !self.try_park_idle_drafter() {
                if let Some(cache) = self.head_component.take_idle_if(IdleCache::taken) {
                    self.unload_component(OptionalComponent::Drafter, cache);
                }
            }
            freed = true;
        }
        if let Some(cache) = self.vision_component.take_idle_if(IdleCache::taken) {
            self.unload_component(OptionalComponent::Vision, cache);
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
                    self.wants_idle_class_gap = true;
                    return Ok(Yielded::Nothing);
                };
                Some(quiet)
            } else {
                None
            };
            self.wants_idle_class_gap = false;
            return Ok(match Self::release_idle_class_slots(
                &self.family,
                &mut self.resources,
                &mut self.idle_class,
                &mut self.served,
                quiet,
                wake,
            )? {
                true => Yielded::Pending,
                false => Yielded::Released { released: 0, returned: 0 },
            });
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
    pub(super) fn idle_optional(&mut self) {
        if self.optional_idle() {
            self.head_component.idle(CacheKind::Drafter);
        }
        if self.vision_idle() {
            self.vision_component.idle(CacheKind::Vision);
        }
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

    /// Park a taken idle drafter head into host RAM on discrete GPUs so its
    /// VRAM frees immediately while later restoration (`restore_from_parked`)
    /// needs zero `head_upload_peak_bytes` staging and zero disk re-import.
    /// Returns `true` when parked in host RAM; returns `false` on unified
    /// stores, when host RAM cannot admit the park, or when unparkable so the
    /// caller falls back to unloading it.
    pub(super) fn try_park_idle_drafter(&mut self) -> bool {
        if !self.head_component.idle_cache().is_some_and(IdleCache::taken) {
            return false;
        }
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|keeping| {
            let claiming = keeping.claims();
            let ledgers = self.resources.ledgers();
            if ledgers.host().store() == ledgers.device().store() {
                return false;
            }
            let Ok(own_bytes) = self.head_component.own_bytes() else {
                return false;
            };
            let Some(unit) = std::num::NonZeroU64::new(own_bytes) else {
                return false;
            };
            let (host_claim, units) = ledgers.host().claim_units(
                &claiming,
                crate::memory::ledger::CommittedKind::Component,
                unit,
                1,
            );
            if units != 1 {
                return false;
            }
            let began = std::time::Instant::now();
            self.family.unbind_optional(OptionalComponent::Drafter);
            match self.head_component.park_to_host(Some(host_claim)) {
                Ok(Some(bytes)) => {
                    tracing::info!(
                        bytes,
                        park_ms = began.elapsed().as_secs_f64() * 1000.0,
                        "parked evicted drafter head to host RAM"
                    );
                    true
                }
                Ok(None) => false,
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "failed to park evicted drafter head to host RAM; falling back to unload"
                    );
                    false
                }
            }
        })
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
        self.head_component.idle_kept(CacheKind::Drafter);
        self.vision_component.idle_kept(CacheKind::Vision);
    }

    /// Unload `component` whole: unbound, its imports released, and `held`,
    /// what the ledger holds of it, let go, as one change. Its uses count
    /// again from its next import.
    pub(super) fn unload_component<H>(&mut self, component: OptionalComponent, held: H) {
        match component {
            OptionalComponent::Drafter => self.served.drafter = 0,
            OptionalComponent::Vision => self.served.vision = 0,
        }
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|_| {
            self.unbind(component);
            match component {
                OptionalComponent::Drafter => self.head_component.unload(),
                OptionalComponent::Vision => self.vision_component.unload(),
            }
            drop(held);
        });
    }

    /// Synchronously release any idle prompt-group buffers and graph slots
    /// held in `IdleClass` so their device VRAM is physically available
    /// immediately (e.g. before restoring a parked drafter at the
    /// prefill→decode handoff). Must be called outside any active
    /// `Changes::change`.
    pub(super) fn release_idle_class_now(&mut self) -> Result<(), DomainError> {
        let retired = if self.idle_class.held_places().is_some() {
            let Some(quiet) = self.quiet() else {
                return Ok(());
            };
            Self::detach_idle_class_group(
                &self.family,
                &self.resources,
                &self.idle_class,
                &mut self.served,
                quiet,
            )?
        } else {
            None
        };
        self.wants_idle_class_gap = false;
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
        let priced = match self.family.expert_bank() {
            Some(_) => self.decode_price()?.zip(self.held_slots()?).map(|(price, held)| price.step(&held).total_seconds),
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
        let whole = match self.expert_bank_plan() {
            Some(plan) => plan.whole_at(bank.slots()),
            None => match (&self.streamed_layers, self.held_slots()?) {
                (Some(layers), Some(held)) => layers.whole(&held),
                _ => return Ok(None),
            },
        };
        let depth = if whole {
            bank.live().map_or(0, |live| live.depth)
        } else {
            let Some(price) = self.decode_price()? else {
                return Ok(None);
            };
            price.depth()
        };
        Ok(Some(TwoRowPricing {
            measured: bank.measured(),
            prices: prices.clone(),
            depth,
            rows: self.chained_rows(),
            verifies: self.execution.policy().method().draft_rows(),
            whole,
            overhead: self.verify_turns.overhead(bank.regime_epoch(), bank.bank_epoch()),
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
        Ok(match self.two_row_pricing()? {
            Some(_) if fronted.is_empty() => {
                crate::FrontPass::Built { form: crate::BuiltForm::Front, depths: std::collections::BTreeMap::new() }
            }
            Some(pricing) => pricing.built(requests, fronted)?,
            None => crate::FrontPass::Built { form: crate::BuiltForm::Plain, depths: std::collections::BTreeMap::new() },
        })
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
        loop {
            let Some(bank) = self.family.expert_bank() else {
                return Ok(());
            };
            let Some((BankHolding::Experts, BankMove::Grow { to })) = self.next_bank_move(bank)? else {
                break;
            };
            let (tx, rx) = std::sync::mpsc::channel();
            let wake = crate::CompletionWake::new(move || {
                let _ = tx.send(());
            });
            let BankStep::Begun(_) = self.grow_expert_bank(BankHolding::Experts, to, wake, crate::CompletionWake::new(|| {}))? else {
                break;
            };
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
            match finished {
                super::BankResized::Grown { refused: None, .. } => {
                    self.memory.borrow().settled_read_after(self.resources.ledgers(), true);
                }
                _ => break,
            }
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
/// unconditionally, else the first growth passing [`allow_bank_grow`].
fn select_bank_move<'a>(
    derived: &[(&crate::experts::derived::HoldingTarget<'_>, u64)],
    ledger_of: impl Fn(crate::planning::BankTier) -> &'a crate::memory::ledger::Ledger,
    growth_refused: &[Option<super::GrowthRefusal>; crate::planning::BankTier::COUNT],
    last_grow_seconds: &[f64; crate::planning::BankTier::COUNT],
    idle_class_bytes: u64,
    serving: bool,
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
                        idle_class_bytes,
                        serving,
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
/// - Defers `BankHolding::Host` growth while requests are active (`serving`),
///   so a yielding host-tier growth never sleeps across active decode or
///   starves `BankHolding::Experts` growth.
/// - Requires at least one pool block (`gained >= block_bytes`).
/// - For partial growth (`to < sat`), when both a live ledger `CacheKind::Bank`
///   valuation (`saved_seconds_per_byte > 0`) and an observed one-time resize
///   pause (`grow_pause_seconds > 0`) are known, admits iff the gained bytes'
///   expected saved seconds (`gained * saved_seconds_per_byte`) exceeds the
///   one-time resize pause cost (`grow_pause_seconds`), with zero arbitrary
///   byte caps (`256 MiB` / `sat_charge / 64`).
/// - Honors the per-tier allocator-refusal latch on `ledger`.
fn allow_bank_grow(
    target: &crate::experts::derived::HoldingTarget<'_>,
    to: u64,
    ledger: &crate::memory::ledger::Ledger,
    growth_refused: Option<&super::GrowthRefusal>,
    grow_pause_seconds: f64,
    idle_class_bytes: u64,
    serving: bool,
) -> bool {
    if serving && target.holding == BankHolding::Host {
        return false;
    }
    let sat = target.shape.saturation_slots();
    let gained = (target.charge)(to).saturating_sub((target.charge)(target.at));
    if gained < target.shape.block_bytes() {
        return false;
    }
    let est = ledger.estimate();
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
        let (free_now, budget_now) = match target.tier {
            crate::planning::BankTier::Host => (est.pinned_free(), est.pinned_budget()),
            crate::planning::BankTier::Bank => (est.bank_free(), est.bank_budget()),
        };
        let released = refusal.allocated.saturating_sub(est.allocated()) >= unit;
        let free_grew = free_now.saturating_sub(refusal.free) >= unit;
        let budget_grew = budget_now.saturating_sub(refusal.budget) >= unit;
        let will_release_idle_class =
            growth_releases_idle_class(target.holding, target.tier, gained, &est, idle_class_bytes);
        if !released && !free_grew && !budget_grew && !will_release_idle_class {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;

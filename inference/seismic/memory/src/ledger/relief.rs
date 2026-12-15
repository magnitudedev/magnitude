//! Relief transactions, cross-owner [`ReliefOffer`] authorization, and
//! [`WakeToken`] retirement wakeups.
//!
//! Core invariants:
//! - Relief plans are built whole or not at all (`Option<ReliefPlan>`).
//! - Backed [`CacheReclaimer`] callbacks are **NEVER** invoked under store or
//!   pool locks; locks are dropped before invoking reclaimers and re-acquired
//!   afterward.
//! - Credits follow actual `Entry` / `State` transitions observed after
//!   re-locking — never a callback's returned byte estimate.
//! - Cross-owner guarantee relief requires an explicit [`ReliefOffer`] from
//!   the owning policy.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use seismic_topology::StoreIdentity;

use super::changes::Claiming;
use super::charges::Ledger;
use super::registry::LedgersInner;
use super::state::{
    EntryClass, EntryId, GuaranteeId, OwnerId, Reclaim, ReclaimClass, ReclaimError, ReclaimOutcome,
    ReliefBoundary, State, Store, Value,
};

/// Explicit cross-owner authorization allowing another owner's admission or
/// relief transaction to reclaim specified cache classes or draw from
/// specified guarantees owned by [`Self::owner`].
///
/// Without a matching [`ReliefOffer`], a caller can **never** volunteer
/// another owner's guarantees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReliefOffer {
    pub owner: OwnerId,
    /// Cache reclaim classes of `owner` that may be reclaimed. `None` permits
    /// all cache classes of `owner`.
    pub allowed_classes: Option<BTreeSet<ReclaimClass>>,
    /// Specific guarantees of `owner` explicitly offered for cross-owner
    /// lending or release.
    pub allowed_guarantees: BTreeSet<GuaranteeId>,
}

impl ReliefOffer {
    /// Offer all cache classes of `owner` (no guarantees).
    pub fn cache_all(owner: OwnerId) -> Self {
        Self {
            owner,
            allowed_classes: None,
            allowed_guarantees: BTreeSet::new(),
        }
    }

    /// Offer specific guarantees of `owner` (and optionally cache classes).
    pub fn guarantees(
        owner: OwnerId,
        guarantees: impl IntoIterator<Item = GuaranteeId>,
    ) -> Self {
        Self {
            owner,
            allowed_classes: Some(BTreeSet::new()),
            allowed_guarantees: guarantees.into_iter().collect(),
        }
    }

    pub fn allows_cache_class(&self, class: ReclaimClass) -> bool {
        match &self.allowed_classes {
            None => true,
            Some(set) => set.contains(&class),
        }
    }

    pub fn allows_guarantee(&self, guarantee: &GuaranteeId) -> bool {
        self.allowed_guarantees.contains(guarantee)
    }
}

/// Check whether `caller` is permitted to reclaim cache entry `(owner, class)`
/// given `offers`:
/// - `caller` may always reclaim its own cache and its own pool spares.
/// - Another owner's cache or pool spares strictly require a matching
///   [`ReliefOffer`] from `entry_owner`.
pub(crate) fn cache_entry_allowed(
    caller: OwnerId,
    entry_owner: OwnerId,
    class: ReclaimClass,
    offers: &[ReliefOffer],
) -> bool {
    if entry_owner == caller {
        return true;
    }
    offers
        .iter()
        .any(|offer| offer.owner == entry_owner && offer.allows_cache_class(class))
}

/// Check whether `caller` is permitted to draw from or volunteer `guarantee`
/// owned by `guarantee_owner`.
///
/// A caller may ALWAYS use its own guarantees, and may NEVER volunteer another
/// owner's guarantee without an explicit [`ReliefOffer`] from `guarantee_owner`
/// naming `guarantee`.
pub(crate) fn guarantee_allowed(
    caller: OwnerId,
    guarantee_owner: OwnerId,
    guarantee: &GuaranteeId,
    offers: &[ReliefOffer],
) -> bool {
    if guarantee_owner == caller {
        return true;
    }
    offers
        .iter()
        .any(|offer| offer.owner == guarantee_owner && offer.allows_guarantee(guarantee))
}

/// Wakeup handle returned with [`super::admission::AdmitOutcome::Pending`] when
/// synchronous reclaim encountered fenced retirement still in flight.
///
/// Holds strong `Arc<Store>` references so the store remains alive until
/// retirement completes, and wakes when any tracked store frees/retires bytes
/// without ever waiting for an OS sample inside a `Change`.
#[derive(Clone)]
pub struct WakeToken {
    stores: Vec<(Arc<Store>, u64)>,
    registry: Option<Arc<LedgersInner>>,
}

impl WakeToken {
    pub(crate) fn capture(stores: Vec<(Arc<Store>, u64)>) -> Self {
        let registry = stores.first().and_then(|(s, _)| s.registry.clone()).filter(|reg| {
            stores
                .iter()
                .all(|(s, _)| s.registry.as_ref().is_some_and(|r| Arc::ptr_eq(r, reg)))
        });
        Self { stores, registry }
    }

    pub(crate) fn for_store(store: Arc<Store>, epoch: u64) -> Self {
        let registry = store.registry.clone();
        Self {
            stores: vec![(store, epoch)],
            registry,
        }
    }

    /// Non-blocking check: returns `true` once any tracked store has retired
    /// or freed bytes since this token was created.
    pub fn is_ready(&self) -> bool {
        self.stores
            .iter()
            .any(|(store, epoch)| store.retire_epoch() != *epoch)
    }

    /// Wait up to `timeout` for any tracked store to retire/free bytes.
    /// Returns `true` if a retirement occurred, `false` on timeout.
    pub fn wait(&self, timeout: Duration) -> bool {
        if self.is_ready() {
            return true;
        }
        match self.stores.as_slice() {
            [] => false,
            [(store, epoch)] => store.wait_retired_since(*epoch, timeout),
            _ => match &self.registry {
                Some(registry) => registry.wait_retired_until(timeout, || self.is_ready()),
                None => false,
            },
        }
    }
}

/// Relief plan known to cover `need` in one store, built whole or not at all.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct ReliefPlan {
    store: StoreIdentity,
    yields: Vec<(EntryId, u64)>,
    covers: u64,
}

impl ReliefPlan {
    pub fn store(&self) -> &StoreIdentity {
        &self.store
    }

    pub fn covers(&self) -> u64 {
        self.covers
    }

    pub fn yields(&self) -> &[(EntryId, u64)] {
        &self.yields
    }
}

/// Result of executing a [`ReliefPlan`] via [`ReliefTransaction::execute`].
#[derive(Clone)]
pub struct Owed {
    /// Bytes logically yielded or physically reclaimed (reconciled from real
    /// `Entry` / `State` transitions, never a callback's byte estimate).
    pub yielded: u64,
    /// Bytes physically freed (observed `State::allocated` reduction).
    pub reclaimed: u64,
    /// True when at least one synchronous reclaimer reported
    /// [`ReclaimOutcome::Pending`].
    pub pending: bool,
    /// Entries whose reclaimers reached floor, reported `Pending`, or made no
    /// observable progress in the ledger.
    pub exhausted: Vec<EntryId>,
    /// Wakeup token when `pending == true`.
    pub wake_token: Option<WakeToken>,
}

/// Stateless coordinator for planning and executing whole relief transactions
/// outside ledger locks.
pub struct ReliefTransaction;

impl ReliefTransaction {
    /// Build a complete relief plan covering `need` bytes in `ledger` for
    /// `caller` (honoring `offers`, `exclude_classes`, `exclude_entries`, and
    /// `exhausted`), or return `None` if available cache cannot cover `need`.
    pub fn plan(
        ledger: &Ledger,
        caller: OwnerId,
        need: u64,
        offers: &[ReliefOffer],
        exclude_classes: &BTreeSet<ReclaimClass>,
        exclude_entries: &BTreeSet<EntryId>,
        exhausted: &BTreeSet<EntryId>,
        boundary: ReliefBoundary,
    ) -> Option<ReliefPlan> {
        let state = ledger.store.lock();
        plan_in_state(
            &state,
            &ledger.store.identity,
            caller,
            need,
            offers,
            exclude_classes,
            exclude_entries,
            exhausted,
            boundary,
        )
    }

    /// Execute `plan` in `claiming` at `boundary`:
    /// - At [`ReliefBoundary::Idle`], unlocks before invoking each
    ///   [`Reclaim::Backed`] reclaimer and reconciles actual freed bytes from
    ///   real `State` / `Entry` transitions after re-locking (never trusting
    ///   the callback's byte estimate).
    /// - At [`ReliefBoundary::InFlight`], never invokes blocking backed
    ///   reclaimers; records logical yields only.
    ///
    /// # Panics
    /// For a plan belonging to another store or a `Claiming` of another scope.
    pub fn execute(
        ledger: &Ledger,
        claiming: &Claiming,
        plan: ReliefPlan,
        boundary: ReliefBoundary,
    ) -> Owed {
        claiming.of_scope(&ledger.store.changes);
        assert_eq!(
            plan.store, ledger.store.identity,
            "invariant violated: a relief plan executes in its own store"
        );
        let mut yielded = 0u64;
        let mut reclaimed = 0u64;
        let mut pending = false;
        let mut exhausted = Vec::new();
        let mut pending_epoch: Option<u64> = None;

        for (id, bytes) in plan.yields {
            let action = {
                let mut state = ledger.store.lock();
                let Some(entry) = state.held.get(&id).copied() else {
                    continue;
                };
                let need = bytes.min(entry.bytes);
                if need == 0 || !matches!(entry.class, EntryClass::Cache(_, _) | EntryClass::Pool(_))
                {
                    continue;
                }
                match (boundary, state.reclaim.get(&id)) {
                    (ReliefBoundary::Idle, Some(Reclaim::Backed(weak))) => match weak.upgrade() {
                        Some(reclaimer) => {
                            let before_alloc = state.allocated;
                            let before_held = state.held_now();
                            Some((reclaimer, need, before_alloc, before_held))
                        }
                        None => {
                            exhausted.push(id);
                            None
                        }
                    },
                    (ReliefBoundary::InFlight, Some(Reclaim::Backed(_))) => {
                        // Never logically yield a backed cache entry in-flight;
                        // physical reclaim requires `ReliefBoundary::Idle`.
                        exhausted.push(id);
                        None
                    }
                    (_, Some(Reclaim::Unbacked) | None) => {
                        state.yields(id, need, false, false);
                        yielded = yielded.saturating_add(need);
                        None
                    }
                }
            };

            if let Some((reclaimer, need, before_alloc, before_held)) = action {
                let epoch_before = ledger.store.retire_epoch();
                match reclaimer.reclaim(need, boundary) {
                    Ok(ReclaimOutcome::AtFloor) => {
                        exhausted.push(id);
                    }
                    Ok(ReclaimOutcome::Pending) => {
                        pending = true;
                        pending_epoch.get_or_insert(epoch_before);
                        exhausted.push(id);
                    }
                    Ok(ReclaimOutcome::Reclaimed(_reported)) => {
                        // Reconcile strictly from real Entry/State transitions,
                        // NEVER trusting the callback's byte estimate.
                        let (actual_alloc_freed, actual_held_freed) = {
                            let state = ledger.store.lock();
                            (
                                before_alloc.saturating_sub(state.allocated),
                                before_held.saturating_sub(state.held_now()),
                            )
                        };
                        let actual_yielded = actual_alloc_freed.max(actual_held_freed);
                        if actual_yielded == 0 {
                            exhausted.push(id);
                        } else {
                            reclaimed = reclaimed.saturating_add(actual_alloc_freed);
                            yielded = yielded.saturating_add(actual_yielded);
                        }
                    }
                    Err(ReclaimError(reason)) => {
                        panic!(
                            "invariant violated: relief cache reclaim failed for entry {id} (need {need} bytes): {reason}"
                        );
                    }
                }
            }
        }

        let wake_token = pending_epoch.map(|ep| WakeToken::for_store(ledger.store.clone(), ep));
        Owed {
            yielded,
            reclaimed,
            pending,
            exhausted,
            wake_token,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_in_state(
    state: &State,
    store: &StoreIdentity,
    caller: OwnerId,
    need: u64,
    offers: &[ReliefOffer],
    exclude_classes: &BTreeSet<ReclaimClass>,
    exclude_entries: &BTreeSet<EntryId>,
    exhausted: &BTreeSet<EntryId>,
    boundary: ReliefBoundary,
) -> Option<ReliefPlan> {
    let mut order: Vec<(Value, ReclaimClass, EntryId, u64)> = state
        .held
        .iter()
        .filter(|(id, _)| !exhausted.contains(id) && !exclude_entries.contains(id))
        .filter_map(|(&id, entry)| {
            if entry.bytes == 0 {
                return None;
            }
            if boundary == ReliefBoundary::InFlight
                && matches!(state.reclaim.get(&id), Some(Reclaim::Backed(_)))
            {
                return None;
            }
            let (owner, class) = match entry.class {
                EntryClass::Cache(tag, class) => (tag.owner, class),
                EntryClass::Pool(pool_id) => (pool_id.owner, ReclaimClass::SPARE),
                EntryClass::Committed(_) => return None,
            };
            if exclude_classes.contains(&class) {
                return None;
            }
            if !cache_entry_allowed(caller, owner, class, offers) {
                return None;
            }
            Some((entry.value, class, id, entry.bytes))
        })
        .collect();
    order.sort();

    let mut plan = ReliefPlan {
        store: store.clone(),
        yields: Vec::new(),
        covers: 0,
    };
    for (_, _, id, bytes) in order {
        if plan.covers >= need {
            break;
        }
        let take = bytes.min(need - plan.covers);
        plan.yields.push((id, take));
        plan.covers = plan.covers.saturating_add(take);
    }
    (plan.covers >= need).then_some(plan)
}

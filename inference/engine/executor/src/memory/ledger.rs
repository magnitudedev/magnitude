//! Thin ML and device facade over the single process-wide
//! [`seismic::memory::ledger`] authority and pure [`crate::memory::policy`]
//! economics/admission rules.
//!
//! Zero store state, zero ledger mutexes, and zero duplicated accounting live
//! here:
//! - [`Ledgers::process()`] delegates directly to
//!   [`MemoryScope::process()`] (atomic single-process
//!   `SystemFootprints` + `DiscoveryPressureSource` + `Ledgers::process()`).
//! - [`Sample`] is [`seismic::memory::DeviceSample`].
//! - [`Ledger`], [`Claim`], [`Cached`], and [`Estimate`] are thin ML-shaped
//!   wrappers over [`StoreAccount`],
//!   [`seismic::memory::ledger::Claim`], [`seismic::memory::ledger::Cached`],
//!   [`seismic::memory::ledger::StoreEstimate`], and
//!   [`seismic::memory::ledger::StoreSnapshot`].

mod reservation;
pub use reservation::Reservation;

pub use seismic::memory::{aperture_absolute_limit, own_lag, DeviceSample as Sample, SystemFootprints};
#[cfg(any(test, feature = "fixtures"))]
pub use seismic::memory::DeviceGrant;
pub use seismic::memory::ledger::{
    AdmitBudget, AdmitIntent, AdmitOutcome, CacheReclaimer, Changes, Changing, Claiming, EntryId,
    Footprints, Grant, Keeping, LocalReclaimer, OpenChange, Owner, OwnerId, PressureWatch, Reclaim,
    ReclaimError, ReclaimOutcome, ReliefBoundary, Sampled, Short, Standing, StoreEstimate,
    ScopedGroup, StoreRequirement, StoreSnapshot, Value, WakeToken,
};

pub use crate::memory::policy::{
    size, BankEconomics, BankMarginals, CacheKind, CommittedKind, EstimateExt, Frees, GrantRole,
    LoadShape, Need, OwnerReportExt, PoolClass, Relief, RequestRows, StoreShape, ValueExt,
};

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use seismic::memory::ledger::{
    EntryClass, GrantMode, PoolDraw, ReclaimClass, MemoryScope, StoreAccount,
};

use crate::memory::shortage::{self, Shortage};
#[cfg(any(test, feature = "fixtures"))]
use crate::memory::supply::Reading;
use crate::operation::RequestId;
use crate::planning::BankTier;

// ---------------------------------------------------------------------------
// Read-only ML entry / holding / charge-class projections over StoreSnapshot
// ---------------------------------------------------------------------------

/// Whether an entry is committed, cache, or a granule pool's physical blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Holding {
    Committed(CommittedKind),
    Cache(CacheKind),
    Pool(PoolClass),
}

impl Holding {
    /// Whether this holding's granules are allocated by a granule pool entry
    /// rather than charged directly to this entry.
    pub const fn pooled(self) -> bool {
        match self {
            Self::Committed(kind) => kind.is_pooled(),
            Self::Cache(kind) => kind.is_pooled(),
            Self::Pool(_) => false,
        }
    }
}

/// Snapshot view of one entry in a store's ledger ([`Ledger::entries`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub holding: Holding,
    pub bytes: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
    pub value: Value,
}

/// Aggregate allocated bytes grouped by ML charge class ([`Ledger::charge_classes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChargeClasses {
    pub model: u64,
    pub context: u64,
    pub compute: u64,
    pub auxiliary: u64,
}

impl ChargeClasses {
    pub fn allocated(self) -> u64 {
        self.model + self.context + self.compute + self.auxiliary
    }
}

/// Result of executing a [`ReliefPlan`] via [`Ledger::execute`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Owed {
    pub yielded: u64,
    pub reclaimed: u64,
    pub preempt: Vec<RequestId>,
    pub pending: bool,
    pub exhausted: Vec<EntryId>,
}

// ---------------------------------------------------------------------------
// Scope / registry facade: Ledgers
// ---------------------------------------------------------------------------

/// Thin handle to a [`MemoryScope`] scope.
///
/// [`Self::process`] returns the single process-wide [`MemoryScope::process()`]
/// authority with [`SystemFootprints`] and [`seismic::memory::DiscoveryPressureSource`]
/// atomically registered.
#[derive(Clone)]
pub struct Ledgers {
    inner: MemoryScope,
}

impl Ledgers {
    pub fn process() -> &'static Self {
        static PROCESS: OnceLock<Ledgers> = OnceLock::new();
        PROCESS.get_or_init(|| Self { inner: MemoryScope::process() })
    }

    pub fn isolated() -> Self {
        Self { inner: MemoryScope::isolated() }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn new() -> Self {
        Self::scripted(std::time::Instant::now)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn scripted(clock: impl Fn() -> std::time::Instant + Send + Sync + 'static) -> Self {
        Self { inner: MemoryScope::scripted(clock) }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn footprinted(footprints: Arc<dyn Footprints>) -> Self {
        Self { inner: MemoryScope::footprinted(footprints) }
    }

    #[cfg(test)]
    pub(crate) fn strict() -> Self { Self::isolated() }

    pub fn scope(&self) -> &MemoryScope { &self.inner }

    /// The changes coordinator of this scope.
    pub fn changes(&self) -> &Arc<Changes> {
        self.inner.changes()
    }

    /// Stores for `seismic::Devices::open_in`.
    pub fn stores(&self, stores: Vec<seismic::StoreIdentity>) -> Vec<Arc<dyn seismic::memory::Store>> {
        self.inner.stores(stores)
    }

    /// Test helper: open one store's ML-shaped [`Ledger`] in this scope.
    #[cfg(test)]
    pub(crate) fn ledger(&self, store: seismic::StoreIdentity, shape: Arc<LoadShape>) -> Ledger {
        let group = ScopedGroup::isolated(self.inner.fixture_registry(), [store.clone()]);
        Ledger::new(group.account(&store), shape, 0)
    }
}

// ---------------------------------------------------------------------------
// Estimate: StoreEstimate + StoreSnapshot + pure policy::BankEconomics
// ---------------------------------------------------------------------------

/// One store's estimate at a reading, pairing the core [`StoreEstimate`] with
/// its [`StoreSnapshot`] so every ML bank-economics query delegates directly
/// to [`BankEconomics`] with zero duplicated formulas.
#[derive(Clone, Debug)]
pub struct Estimate {
    inner: StoreEstimate,
    snapshot: StoreSnapshot,
    owner: OwnerId,
    rank: u32,
    marginals: BankMarginals,
}

impl Deref for Estimate {
    type Target = StoreEstimate;

    fn deref(&self) -> &StoreEstimate {
        &self.inner
    }
}

impl Estimate {
    fn from_parts(
        inner: StoreEstimate,
        snapshot: StoreSnapshot,
        owner: OwnerId,
        rank: u32,
        marginals: BankMarginals,
    ) -> Self {
        Self { inner, snapshot, owner, rank, marginals }
    }

    pub fn store_estimate(&self) -> &StoreEstimate {
        &self.inner
    }

    pub fn snapshot(&self) -> &StoreSnapshot {
        &self.snapshot
    }

    /// Mesh decoder scratch is committed on this owner, unlike the idle
    /// graph slots of a single-device load. Price it from the same snapshot
    /// that decided the bank's room on this store.
    pub(crate) fn rank_workspace_gap(&self, planned: u64) -> u64 {
        if planned == 0 {
            return 0;
        }
        // Polling the bank needs one bucket, without allocating a complete owner report.
        let scratch = EntryClass::Committed(CommittedKind::Scratch.owner_tag(self.owner));
        self.snapshot.entries.iter()
            .filter(|entry| entry.class == scratch)
            .fold(planned, |gap, entry| gap.saturating_sub(entry.bytes))
    }

    pub fn economics(&self) -> BankEconomics<'_> {
        BankEconomics::from_snapshot_with_estimate(
            &self.snapshot,
            &self.inner,
            self.owner,
            self.rank,
            self.marginals,
        )
    }

    pub fn cache_of(&self, kind: CacheKind) -> u64 {
        self.economics().cache_of(kind)
    }

    pub fn bank_budget(&self) -> u64 {
        self.economics().bank_budget()
    }

    pub fn bank_free(&self) -> u64 {
        self.economics().bank_free()
    }

    pub fn bank_spare(&self) -> u64 {
        self.economics().bank_spare()
    }

    pub fn bank_value(&self) -> Value {
        self.economics().bank_value()
    }

    pub fn target(&self) -> u64 {
        self.economics().target()
    }

    pub fn hold_room(&self) -> u64 {
        self.economics().hold_room()
    }

    pub fn hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.economics().hold_room_with(reclaimed_cache)
    }

    pub fn import_room(&self) -> u64 {
        self.economics().import_room()
    }

    pub fn startup_bank_room(
        &self,
        prefill_idle_class_bytes: u64,
        device_growth_reserve: u64,
    ) -> u64 {
        self.economics()
            .startup_bank_room(prefill_idle_class_bytes, device_growth_reserve)
    }

    pub fn grow_room(&self) -> u64 {
        self.economics().grow_room()
    }

    pub fn pinned_budget(&self) -> u64 {
        self.economics().pinned_budget()
    }

    pub fn pinned_free(&self) -> u64 {
        self.economics().pinned_free()
    }

    pub fn pinned_room(&self) -> u64 {
        self.economics().pinned_room()
    }

    pub fn pinned_import_room(&self) -> u64 {
        self.economics().pinned_import_room()
    }

    pub fn pinned_hold_room(&self) -> u64 {
        self.economics().pinned_hold_room()
    }

    pub fn pinned_hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.economics().pinned_hold_room_with(reclaimed_cache)
    }

    pub fn pinned_target(&self) -> u64 {
        self.economics().pinned_target()
    }

    pub fn pinned_grow_room(&self) -> u64 {
        self.economics().pinned_grow_room()
    }

    pub fn live_pinned_headroom(&self, sample: &seismic::HostSample) -> u64 {
        self.economics().live_pinned_headroom(sample)
    }

    pub fn graph_slots_yield_to_bank(&self) -> bool {
        self.economics().graph_slots_yield_to_bank()
    }

    pub fn prefix_yields_to_bank(&self) -> bool {
        self.economics().prefix_yields_to_bank()
    }

    pub fn releasable_prefix(&self) -> u64 {
        self.economics().releasable_prefix()
    }

    pub fn unwired_uma_settlement_room(&self) -> u64 {
        self.economics().unwired_uma_settlement_room()
    }

    pub fn unwired_uma_import_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        self.economics()
            .unwired_uma_import_room(planned_prefill_reserve, remaining_non_bank_load)
    }

    pub fn unwired_uma_grow_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        self.economics()
            .unwired_uma_grow_room(planned_prefill_reserve, remaining_non_bank_load)
    }

    pub fn live_uma_bank_headroom(
        &self,
        sample: &seismic::HostSample,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.economics().live_uma_bank_headroom(
            sample,
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
        )
    }

    pub fn live_uma_bank_headroom_with_grant(
        &self,
        sample: &seismic::HostSample,
        live_grant: Option<seismic::memory::Grant>,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.economics().live_uma_bank_headroom_with_grant(
            sample,
            live_grant,
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
        )
    }

    pub fn live_wired_bank_headroom(
        &self,
        sample: &seismic::HostSample,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.economics()
            .live_wired_bank_headroom(sample, self_reserved_unbacked)
    }

    pub fn bank_growth_room(
        &self,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        self.economics()
            .bank_growth_room(reclaimed_cache, evicts_graph_slots, prefill_reserve)
    }

    pub fn pinned_bank_growth_room(
        &self,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        self.economics()
            .pinned_bank_growth_room(reclaimed_cache, evicts_graph_slots, prefill_reserve)
    }

    pub fn min_prefix_release(
        &self,
        needed_growth: u64,
        victim_bytes: u64,
        release_unit: u64,
        prefill_reserve: u64,
    ) -> Option<u64> {
        self.economics().min_prefix_release(
            needed_growth,
            victim_bytes,
            release_unit,
            prefill_reserve,
        )
    }

    pub fn min_prefix_hold_release(
        &self,
        target_above_floor: u64,
        victim_bytes: u64,
        release_unit: u64,
    ) -> Option<u64> {
        self.economics()
            .min_prefix_hold_release(target_above_floor, victim_bytes, release_unit)
    }

    pub fn unallocated_prefill_reserve(&self, planned_prefill_reserve: u64) -> u64 {
        self.economics()
            .unallocated_prefill_reserve(planned_prefill_reserve)
    }

    pub fn yielding_cache(&self) -> u64 {
        self.economics().yielding_cache()
    }

    pub fn held_non_yielding(&self) -> u64 {
        self.economics().held_non_yielding()
    }
}

// ---------------------------------------------------------------------------
// ReliefPlan: ML relief plan over policy::PolicyReliefPlan
// ---------------------------------------------------------------------------

/// Relief plan built whole by [`Ledger::plan_relief`] and executed via
/// [`Ledger::execute`], carrying the original exclusions and preemption list
/// through a fresh account-scoped reclaim decision so execution can
/// never widen exclusions or perform futile preemption.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct ReliefPlan {
    store: seismic::StoreIdentity,
    need: u64,
    covers: u64,
    cache_need: u64,
    preempt_covers: u64,
    preempt: Vec<RequestId>,
    exclude_classes: BTreeSet<ReclaimClass>,
    exhausted: BTreeSet<EntryId>,
}

impl ReliefPlan {
    pub fn preempt(&self) -> &[RequestId] {
        &self.preempt
    }

    pub fn covers(&self) -> u64 {
        self.covers
    }

    pub fn store(&self) -> seismic::StoreIdentity {
        self.store.clone()
    }
}

/// Outcome of single-store claim admission preserving [`WakeToken`] for
/// out-of-`Change` fenced retirement waits.
pub enum AdmitClaimOutcome {
    Admitted(Claim),
    Pending(WakeToken),
    Short(Short),
}

// ---------------------------------------------------------------------------
// Ledger: thin ML-shaped handle over StoreAccount
// ---------------------------------------------------------------------------

/// Thin ML-shaped handle to one store's authoritative
/// [`StoreAccount`].
#[derive(Clone)]
pub struct Ledger {
    inner: StoreAccount,
    pub(crate) owner: OwnerId,
    pub(crate) shape: Arc<LoadShape>,
    pub(crate) rank: u32,
    marginals: Arc<Mutex<BankMarginals>>,
}

impl Ledger {
    fn new(inner: StoreAccount, shape: Arc<LoadShape>, rank: u32) -> Self {
        Self { owner: inner.owner(), inner, shape, rank, marginals: Arc::new(Mutex::new(BankMarginals::default())) }
    }

    pub fn account(&self) -> &StoreAccount { &self.inner }

    pub fn owner(&self) -> OwnerId {
        self.owner
    }

    pub fn store(&self) -> seismic::StoreIdentity {
        self.inner.store_identity().clone()
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn records_class(&self) -> PoolClass {
        PoolClass::Records(self.rank)
    }

    pub fn changes(&self) -> &Arc<Changes> {
        self.inner.changes()
    }

    pub fn change<R>(&self, change: impl FnOnce(Keeping<'_>) -> R) -> R {
        self.changes().change(change)
    }

    pub fn allocated(&self) -> u64 {
        self.inner.allocated()
    }

    pub fn wired(&self) -> u64 {
        self.inner.wired()
    }

    pub fn generation(&self) -> u64 {
        self.inner.generation()
    }

    pub fn holdings_generation(&self) -> u64 {
        self.inner.holdings_generation()
    }

    pub fn byte_holdings_generation(&self) -> u64 {
        self.inner.byte_holdings_generation()
    }

    pub fn readings(&self) -> u64 {
        self.inner.readings()
    }

    pub fn standing(&self) -> Option<Standing> {
        self.inner.standing()
    }

    pub fn others_interval(&self) -> Option<Duration> {
        self.inner.others_interval()
    }

    pub fn watch_pressure(&self, wake: impl Fn() + Send + Sync + 'static) -> Option<PressureWatch> {
        self.inner.watch_pressure(Arc::new(wake))
    }

    pub fn pressure_lost(&self) -> u64 {
        self.inner.pressure_lost()
    }

    /// Synchronously reclaim up to `need` bytes of cache at `boundary`.
    pub fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> u64 {
        self.reclaim_kinds(need, boundary, |_| true)
    }

    /// Synchronously reclaim up to `need` bytes of cache matching `predicate`
    /// at `boundary`.
    pub fn reclaim_kinds(
        &self,
        need: u64,
        boundary: ReliefBoundary,
        predicate: impl Fn(CacheKind) -> bool,
    ) -> u64 {
        if need == 0 {
            return 0;
        }
        let exclude: BTreeSet<ReclaimClass> = CacheKind::ALL
            .into_iter()
            .filter(|&k| !predicate(k))
            .map(CacheKind::reclaim_class)
            .collect();
        let Some(plan) = self.inner.relief(
            need,
            &exclude,
            &BTreeSet::new(),
            boundary,
        ) else {
            return 0;
        };
        let owed = self.change(|keeping| {
            plan.execute(&keeping.claims(), boundary)
        });
        owed.yielded
    }

    pub fn pool_releasing(&self, class: PoolClass) -> u64 {
        self.inner.pool_releasing(class.pool_id(self.owner))
    }

    pub fn reconcile_pool_releasing(&self, class: PoolClass) -> u64 {
        self.inner.reconcile_pool_releasing(class.pool_id(self.owner))
    }

    pub fn register_pool_reclaimer(&self, class: PoolClass, reclaimer: Arc<dyn CacheReclaimer>) {
        self.inner
            .register_pool_reclaimer(class.pool_id(self.owner), reclaimer);
    }

    pub fn pool_block(&self, class: PoolClass, block: NonZeroU64) -> PoolEntries {
        let (blocks, absent) = self.inner.open_pool(
            class.pool_id(self.owner), block,
            CommittedKind::Absent(class).owner_tag(self.owner), None,
        );
        PoolEntries { blocks, absent }
    }

    pub(crate) fn pool_block_with_absent(
        &self,
        class: PoolClass,
        block: NonZeroU64,
        absent: Claim,
    ) -> PoolEntries {
        let (blocks, absent) =
            self.inner
                .open_pool(class.pool_id(self.owner), block, CommittedKind::Absent(class).owner_tag(self.owner), Some(absent.inner));
        PoolEntries { blocks, absent }
    }

    pub fn set_bank_marginal_value(&self, value: Option<Value>) {
        self.set_bank_marginal_values(value, value);
    }

    pub fn set_bank_marginal_values(&self, graph_slots: Option<Value>, prefix: Option<Value>) {
        let mut m = self.marginals.lock().expect("ledger marginals lock poisoned");
        m.graph_slots = graph_slots;
        m.prefix = prefix;
    }

    fn current_marginals(&self) -> BankMarginals {
        *self.marginals.lock().expect("ledger marginals lock poisoned")
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn read(&self, at: Sampled, reading: Reading) -> Estimate {
        self.read_after(at, reading, false)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn read_after(&self, at: Sampled, reading: Reading, after_idle: bool) -> Estimate {
        let est = self.inner.read_after(at, reading, after_idle);
        let snap = self.inner.snapshot();
        Estimate::from_parts(est, snap, self.owner, self.rank, self.current_marginals())
    }

    pub fn estimate(&self) -> Estimate {
        let snap = self.inner.snapshot();
        let est = snap.estimate.clone().unwrap_or_else(|| self.inner.estimate());
        Estimate::from_parts(est, snap, self.owner, self.rank, self.current_marginals())
    }

    pub fn room_after(&self, held: &Estimate) -> Estimate {
        let est = self.inner.room_after(&held.inner);
        let snap = self.inner.snapshot();
        Estimate::from_parts(est, snap, self.owner, self.rank, self.current_marginals())
    }

    pub fn bytes(&self, need: &Need) -> u64 {
        size(&self.shape, need)
    }

    pub fn history_pool_state_bytes(&self, rows: u64) -> u64 {
        self.shape.history_state_bytes(rows)
    }

    pub fn recurrent_pool_state_bytes(&self, rows: u64) -> u64 {
        self.shape.separate_recurrent_state_bytes(rows)
    }

    pub fn covers(&self, held: Option<&Estimate>, bytes: u64) -> Result<(), Short> {
        self.inner.check_covers(held.map(|e| &e.inner), bytes)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn sampled(&self, at: std::time::Instant) -> Sampled {
        self.inner.sampled(at)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn pressure_event(&self) {
        self.inner.pressure_event();
    }

    pub fn entries(&self) -> Vec<Entry> {
        let snap = self.inner.snapshot();
        snap.entries
            .into_iter()
            .map(|e| {
                let holding = match e.class {
                    EntryClass::Committed(tag) => Holding::Committed(
                        CommittedKind::from_owner_tag(tag)
                            .unwrap_or_else(|| panic!("unrecognized ledger committed owner tag: {tag:?}")),
                    ),
                    EntryClass::Cache(_, rc) => Holding::Cache(
                        CacheKind::from_reclaim_class(rc)
                            .unwrap_or_else(|| panic!("unrecognized ledger cache reclaim class: {rc:?}")),
                    ),
                    EntryClass::Pool(pid) => Holding::Pool(
                        PoolClass::from_pool_id(pid)
                            .unwrap_or_else(|| panic!("unrecognized ledger pool id: {pid:?}")),
                    ),
                };
                Entry {
                    holding,
                    bytes: e.bytes,
                    allocated: e.allocated,
                    wired: e.wired,
                    releasing: e.releasing,
                    value: e.value,
                }
            })
            .collect()
    }

    pub fn charge_classes(&self) -> ChargeClasses {
        let mut out = ChargeClasses::default();
        for entry in self.entries() {
            let alloc = entry.allocated.saturating_add(entry.releasing);
            match entry.holding {
                Holding::Committed(
                    CommittedKind::Load
                    | CommittedKind::Component
                    | CommittedKind::BankFloor
                    | CommittedKind::Landing
                    | CommittedKind::Backing(PoolClass::Records(_))
                    | CommittedKind::Absent(PoolClass::Records(_)),
                )
                | Holding::Pool(PoolClass::Records(_))
                | Holding::Cache(CacheKind::Bank | CacheKind::Table | CacheKind::Drafter | CacheKind::Vision) => {
                    out.model += alloc;
                }
                Holding::Committed(
                    CommittedKind::Request(_)
                    | CommittedKind::RequestSlot
                    | CommittedKind::StateTables
                    | CommittedKind::Backing(PoolClass::HistoryState | PoolClass::RecurrentState)
                    | CommittedKind::Absent(PoolClass::HistoryState | PoolClass::RecurrentState),
                )
                | Holding::Pool(PoolClass::HistoryState | PoolClass::RecurrentState)
                | Holding::Cache(CacheKind::Prefix) => {
                    out.context += alloc;
                }
                Holding::Committed(
                    CommittedKind::Arena | CommittedKind::GroupClass | CommittedKind::Scratch | CommittedKind::Outputs,
                )
                | Holding::Cache(CacheKind::GraphSlots) => {
                    out.compute += alloc;
                }
                _ => out.auxiliary += alloc,
            }
        }
        out
    }

    fn pool_draws_for_committed(&self, kind: CommittedKind, bytes: u64) -> Vec<PoolDraw> {
        if bytes == 0 {
            return Vec::new();
        }
        if kind == CommittedKind::RequestSlot {
            let rec = self.shape.startup_recurrent_slot_bytes().min(bytes);
            let hist = bytes.saturating_sub(rec);
            let mut draws = Vec::new();
            if hist > 0 {
                draws.push(PoolDraw::new(PoolClass::HistoryState.pool_id(self.owner), hist));
            }
            if rec > 0 {
                draws.push(PoolDraw::new(PoolClass::RecurrentState.pool_id(self.owner), rec));
            }
            return draws;
        }
        match kind.default_pool_class(self.rank) {
            Some(class) => vec![PoolDraw::new(class.pool_id(self.owner), bytes)],
            None => Vec::new(),
        }
    }

    /// Admit a single-store [`StoreRequirement`], preserving
    /// [`AdmitOutcome::Pending`] with its [`WakeToken`] so callers outside a
    /// `Change` can release locks/changes, wait on retirement, and retry.
    pub fn admit_or_pending(
        &self,
        claiming: &Claiming,
        req: StoreRequirement,
        kind: CommittedKind,
    ) -> AdmitClaimOutcome {
        let intent = AdmitIntent::new(self.owner, vec![req]);
        match self.inner.admit(claiming, intent) {
            AdmitOutcome::Admitted(group) => {
                let claim = group
                    .into_claims()
                    .into_iter()
                    .next()
                    .expect("single-store admit yields one claim");
                AdmitClaimOutcome::Admitted(Claim {
                    inner: claim,
                    ledger: self.clone(),
                    kind,
                })
            }
            AdmitOutcome::Short(short) => AdmitClaimOutcome::Short(short),
            AdmitOutcome::Pending(wake) => AdmitClaimOutcome::Pending(wake),
        }
    }

    fn admit_single_req(
        &self,
        claiming: &Claiming,
        req: StoreRequirement,
        kind: CommittedKind,
    ) -> Result<Claim, Short> {
        let intent = AdmitIntent::new(self.owner, vec![req]);
        loop {
            match self.inner.admit(claiming, intent.clone()) {
                AdmitOutcome::Admitted(group) => {
                    let claim = group
                        .into_claims()
                        .into_iter()
                        .next()
                        .expect("single-store admit yields one claim");
                    return Ok(Claim {
                        inner: claim,
                        ledger: self.clone(),
                        kind,
                    });
                }
                AdmitOutcome::Short(short) => return Err(short),
                AdmitOutcome::Pending(wake) => {
                    while !wake.wait(Duration::from_millis(50)) {}
                }
            }
        }
    }

    pub fn claim_at(
        &self,
        claiming: &Claiming,
        held: Option<&Estimate>,
        kind: CommittedKind,
        bytes: u64,
    ) -> Result<Claim, Short> {
        if let Some(est) = held {
            self.covers(Some(est), bytes)?;
        }
        let tag = kind.owner_tag(self.owner);
        let mut req = StoreRequirement::committed(self.store(), tag, bytes);
        req.behavior = kind.behavior();
        req.pool_draws = self.pool_draws_for_committed(kind, bytes);
        self.admit_single_req(claiming, req, kind)
    }

    pub fn claim(&self, claiming: &Claiming, need: Need) -> Result<Claim, Short> {
        let kind = need.kind();
        assert!(
            !matches!(kind, CommittedKind::Request(_)),
            "invariant violated: request state is reserved via Ledger::reserve"
        );
        let bytes = size(&self.shape, &need);
        self.claim_at(claiming, None, kind, bytes)
    }

    pub fn grant(&self, claiming: &Claiming, role: GrantRole, bytes: u64) -> Result<Grant, Short> {
        let tag = CommittedKind::Grant(role).owner_tag(self.owner);
        let mode = match role {
            GrantRole::Measurement => GrantMode::WholeProcess,
            GrantRole::Tuning => GrantMode::DeltaAboveCharged,
        };
        self.inner.grant(claiming, tag, bytes, mode)
    }

    /// Take as many whole `unit`-byte units of `kind` as yield immediately (up
    /// to `most`), never preempting a sequence and never failing.
    pub fn claim_units(
        &self,
        claiming: &Claiming,
        kind: CommittedKind,
        unit: NonZeroU64,
        most: u64,
    ) -> (Claim, u64) {
        claiming.of_scope(self.changes());
        let tag = kind.owner_tag(self.owner);
        let behavior = kind.behavior();
        if most == 0 {
            let claim = self.inner.empty_claim(tag, behavior);
            return (Claim { inner: claim, ledger: self.clone(), kind }, 0);
        }
        let unit_bytes = unit.get();
        let make_req = |count: u64| -> Option<StoreRequirement> {
            let bytes = count.checked_mul(unit_bytes)?;
            let mut req = StoreRequirement::committed(self.store(), tag, bytes);
            req.behavior = behavior;
            req.pool_draws = self.pool_draws_for_committed(kind, bytes);
            Some(req)
        };
        let try_count = |count: u64| -> bool {
            let Some(req) = make_req(count) else {
                return false;
            };
            let intent = AdmitIntent::new(self.owner, vec![req]);
            matches!(
                self.inner.preview(intent),
                seismic::memory::ledger::PreviewOutcome::Fits { .. }
            )
        };
        let mut lo = 0u64;
        let mut hi = most;
        if try_count(most) {
            lo = most;
        } else {
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if try_count(mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
        }
        // Attempt commit at `lo`; if stale preview returns `Short`, jump
        // directly to `short.available() / unit_bytes` (O(1), never linear
        // `lo -= 1`). On `Pending`, stop immediately (never block).
        let mut candidate = lo;
        for _ in 0..2 {
            if candidate == 0 {
                break;
            }
            let Some(req) = make_req(candidate) else {
                break;
            };
            match self.admit_or_pending(claiming, req, kind) {
                AdmitClaimOutcome::Admitted(claim) => return (claim, candidate),
                AdmitClaimOutcome::Short(short) => {
                    let next = (short.available() / unit_bytes).min(candidate.saturating_sub(1));
                    candidate = next;
                }
                AdmitClaimOutcome::Pending(_) => break,
            }
        }
        let claim = self.inner.empty_claim(tag, behavior);
        (Claim { inner: claim, ledger: self.clone(), kind }, 0)
    }

    pub fn cache(&self, kind: CacheKind, bytes: u64, reclaim: Reclaim) -> Result<Cached, Short> {
        let pool_draws = match kind.default_pool_class(self.rank) {
            Some(class) if bytes > 0 => vec![PoolDraw::new(class.pool_id(self.owner), bytes)],
            _ => Vec::new(),
        };
        let budget = match kind {
            CacheKind::Prefix | CacheKind::Bank | CacheKind::Table => AdmitBudget::Immediate,
            _ => AdmitBudget::Store,
        };
        let cached = self.inner.cache(
            kind.owner_tag(self.owner),
            kind.reclaim_class(),
            bytes,
            &pool_draws,
            budget,
            reclaim,
        )?;
        Ok(Cached { inner: cached, ledger: self.clone(), kind })
    }

    pub fn cache_in_pool(
        &self,
        kind: CacheKind,
        class: PoolClass,
        bytes: u64,
        reclaim: Reclaim,
    ) -> Result<Cached, Short> {
        let pool_draws = if bytes > 0 {
            vec![PoolDraw::new(class.pool_id(self.owner), bytes)]
        } else {
            Vec::new()
        };
        let budget = match kind {
            CacheKind::Prefix | CacheKind::Bank | CacheKind::Table => AdmitBudget::Immediate,
            _ => AdmitBudget::Store,
        };
        let cached = self.inner.cache(
            kind.owner_tag(self.owner),
            kind.reclaim_class(),
            bytes,
            &pool_draws,
            budget,
            reclaim,
        )?;
        Ok(Cached { inner: cached, ledger: self.clone(), kind })
    }

    #[cfg(test)]
    pub(crate) fn cached(&self, kind: CacheKind, bytes: u64) -> Result<Cached, Short> {
        self.cache(kind, bytes, Reclaim::Unbacked)
    }

    pub fn backing(
        &self,
        claiming: &Claiming,
        class: PoolClass,
        bytes: u64,
    ) -> Result<Claim, Short> {
        let kind = CommittedKind::Backing(class);
        let tag = kind.owner_tag(self.owner);
        let mut req = StoreRequirement::committed(self.store(), tag, bytes);
        req.behavior = kind.behavior();
        req.budget = AdmitBudget::Elastic;
        if bytes > 0 {
            req.pool_draws = vec![PoolDraw::new(class.pool_id(self.owner), bytes)];
        }
        self.admit_single_req(claiming, req, kind)
    }

    pub fn backing_pinned(&self, claiming: &Claiming, bytes: u64) -> Result<Claim, Short> {
        let class = self.records_class();
        let kind = CommittedKind::Backing(class);
        let tag = kind.owner_tag(self.owner);
        let mut req = StoreRequirement::committed(self.store(), tag, bytes);
        req.behavior = kind.behavior();
        req.budget = AdmitBudget::Pinned;
        if bytes > 0 {
            req.pool_draws = vec![PoolDraw::new(class.pool_id(self.owner), bytes)];
        }
        self.admit_single_req(claiming, req, kind)
    }

    pub fn reserve_pool_backing(
        &self,
        claiming: &Claiming,
        class: PoolClass,
        alloc_bytes: u64,
    ) -> Result<Option<Claim>, Short> {
        if alloc_bytes == 0 {
            return Ok(None);
        }
        let pool = class.pool_id(self.owner);
        let draw = self.inner.pool_growth_hold(pool, alloc_bytes);
        let kind = CommittedKind::Backing(class);
        let tag = kind.owner_tag(self.owner);
        let mut req = StoreRequirement::committed(self.store(), tag, draw);
        req.behavior = kind.behavior();
        // Even a fully covered growth needs physical allocation room.
        req.exact_alloc = Some(alloc_bytes);
        req.pool_draws = vec![PoolDraw::new(pool, draw)];
        let claim = self.admit_single_req(claiming, req, kind)?;
        Ok((draw != 0).then_some(claim))
    }

    pub(crate) fn admit_request_state(
        &self,
        claiming: &Claiming,
        slot: &Claim,
        kind: CommittedKind,
        bytes: u64,
        recurrent: u64,
    ) -> Result<Claim, Short> {
        let tag = kind.owner_tag(self.owner);
        let behavior = kind.behavior();
        let history_pool = PoolClass::HistoryState.pool_id(self.owner);
        let recurrent_pool = PoolClass::RecurrentState.pool_id(self.owner);
        let history = bytes.saturating_sub(recurrent);

        // Draw from `slot` (the load's RequestSlot guarantee) across BOTH
        // `HistoryState` and `RecurrentState` pools under one grouped transaction.
        let slot_hist_avail = slot.inner.pool_draw_bytes(history_pool);
        let slot_rec_avail = slot.inner.pool_draw_bytes(recurrent_pool);
        let from_slot_hist = history.min(slot_hist_avail);
        let from_slot_rec = recurrent.min(slot_rec_avail);

        let mut pool_draws = Vec::new();
        if history > 0 {
            pool_draws.push(PoolDraw::new(history_pool, history));
        }
        if recurrent > 0 {
            pool_draws.push(PoolDraw::new(recurrent_pool, recurrent));
        }
        let mut lend_from = Vec::new();
        if from_slot_hist > 0 {
            lend_from.push((slot.inner.guarantee_id(), history_pool, from_slot_hist));
        }
        if from_slot_rec > 0 {
            lend_from.push((slot.inner.guarantee_id(), recurrent_pool, from_slot_rec));
        }
        let mut req = StoreRequirement::committed(self.store(), tag, bytes);
        req.behavior = behavior;
        req.within_boundary = true;
        req.pool_draws = pool_draws;
        req.lend_from = lend_from;
        self.admit_single_req(claiming, req, kind)
    }

    pub fn plan_relief(&self, need: u64, allow: Relief<'_>, frees: Frees) -> Option<ReliefPlan> {
        self.plan_relief_excluding(need, allow, frees, &BTreeSet::new())
    }

    pub fn plan_relief_excluding(
        &self,
        need: u64,
        allow: Relief<'_>,
        frees: Frees,
        exhausted: &BTreeSet<EntryId>,
    ) -> Option<ReliefPlan> {
        let snap = self.inner.snapshot();
        // Feed actual lent-from-slot bytes per request into `Frees::Room`.
        let mut lent_by_seq: std::collections::BTreeMap<RequestId, u64> =
            std::collections::BTreeMap::new();
        for entry in &snap.entries {
            if entry.lent_bytes == 0 {
                continue;
            }
            if let EntryClass::Committed(tag) = entry.class {
                if tag.owner == self.owner {
                    if let Some(CommittedKind::Request(seq)) = CommittedKind::from_owner_tag(tag) {
                        *lent_by_seq.entry(seq).or_default() += entry.lent_bytes;
                    }
                }
            }
        }
        let policy_plan = crate::memory::policy::plan_relief(
            &snap,
            self.owner,
            need,
            allow,
            frees,
            &[],
            exhausted,
            |seq| lent_by_seq.get(&seq).copied().unwrap_or(0),
        )?;
        let exclude_classes = allow.excluded_reclaim_classes();
        let cache_need: u64 = policy_plan.yields.iter().map(|(_, b)| *b).sum();
        let preempt_covers = policy_plan.covers.saturating_sub(cache_need);
        if cache_need > 0 {
            self.inner
                .relief(cache_need, &exclude_classes, exhausted, ReliefBoundary::Idle)?;
        }
        Some(ReliefPlan {
            store: self.store(),
            need,
            covers: policy_plan.covers,
            cache_need,
            preempt_covers,
            preempt: policy_plan.preempt,
            exclude_classes,
            exhausted: exhausted.clone(),
        })
    }

    pub fn execute(
        &self,
        claiming: &Claiming,
        plan: ReliefPlan,
        boundary: ReliefBoundary,
    ) -> Owed {
        claiming.of_scope(self.changes());
        assert_eq!(
            plan.store,
            self.store(),
            "invariant violated: relief plan for {:?} executed on {:?}",
            plan.store,
            self.store()
        );
        if plan.cache_need == 0 {
            return Owed {
                yielded: 0,
                reclaimed: 0,
                preempt: plan.preempt,
                pending: false,
                exhausted: Vec::new(),
            };
        }
        // Re-validate strictly under the ORIGINAL `exclude_classes` and
        // `exhausted` set before executing so disappeared/shrunk victims never
        // fall back to protected or exhausted entries and never trigger futile
        // preemption.
        let Some(fresh_core) = self.inner.relief(
            plan.cache_need,
            &plan.exclude_classes,
            &plan.exhausted,
            boundary,
        ) else {
            return Owed {
                yielded: 0,
                reclaimed: 0,
                preempt: Vec::new(),
                pending: false,
                exhausted: Vec::new(),
            };
        };
        let core = fresh_core.execute(claiming, boundary);
        // Only return preemption targets when executed relief + preemption
        // actually covers the planned need (never futile preemption).
        let preempt = if core.yielded.saturating_add(plan.preempt_covers) >= plan.need {
            plan.preempt
        } else {
            Vec::new()
        };
        Owed {
            yielded: core.yielded,
            reclaimed: core.reclaimed,
            preempt,
            pending: core.pending,
            exhausted: core.exhausted,
        }
    }

    pub fn shortage(&self, evictable: &BTreeSet<RequestId>) -> Option<Shortage> {
        let (est, harmed, pressed, _prev_since) = self.inner.poll_shortage_reading()?;
        let snap = self.inner.snapshot();
        let estimate = Estimate::from_parts(est, snap, self.owner, self.rank, self.current_marginals());
        let cause = shortage::cause(&estimate, harmed, pressed);
        let since = self
            .inner
            .observe_shortage_persistence(estimate.at(), cause.is_some());
        let cause = cause?;
        let need = shortage::lacks(&estimate, cause);
        let allow = shortage::allows(cause, evictable);
        let relief = self
            .plan_relief(need, allow, Frees::Room)
            .or_else(|| {
                let cache = estimate.cache();
                (cache > 0).then(|| self.plan_relief(cache, Relief::CacheOnly, Frees::Room)).flatten()
            });
        let persistence = shortage::Persistence { since };
        Some(shortage::respond(&estimate, cause, relief, &persistence))
    }

    pub(crate) fn growing(&self, kind: CommittedKind) -> Arc<dyn seismic::memory::Entry> {
        self.inner.growing_entry(
            kind.owner_tag(self.owner),
            kind.behavior(),
        )
    }
}

impl DeviceLedgers {
    /// Dynamic growing [`seismic::Charges`] backed by this domain's real
    /// device and host ledgers (`Ledger::growing(kind)`), used for runtime
    /// per-row-class step scratch, arenas, and output pools whose lifetime is
    /// distinct from fixed startup binding constants.
    pub fn growing_charges(
        &self,
        device: &seismic::Device,
        kind: CommittedKind,
    ) -> seismic::Charges {
        let dev_entry = self.device().growing(kind);
        let host_entry = self.host().growing(kind);
        let device_store = self.device().store();
        device.charges(|store| {
            if *store == device_store {
                dev_entry.clone()
            } else {
                host_entry.clone()
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Claim, Cached, ArenaClaim: thin ML wrappers over seismic::memory::ledger
// ---------------------------------------------------------------------------

/// Thin ML wrapper over [`seismic::memory::ledger::Claim`].
#[must_use]
pub struct Claim {
    pub(crate) inner: seismic::memory::ledger::Claim,
    ledger: Ledger,
    kind: CommittedKind,
}

impl Claim {
    pub fn id(&self) -> EntryId {
        self.inner.id()
    }

    pub fn kind(&self) -> CommittedKind {
        self.kind
    }

    pub fn store(&self) -> seismic::StoreIdentity {
        self.inner.store().clone()
    }

    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.inner.allocated_bytes()
    }

    pub fn recurrent_bytes(&self) -> u64 {
        self.inner
            .pool_draw_bytes(PoolClass::RecurrentState.pool_id(self.ledger.owner))
    }

    pub fn history_bytes(&self) -> u64 {
        self.bytes().saturating_sub(self.recurrent_bytes())
    }

    pub fn entry(&self) -> Arc<dyn seismic::memory::Entry> {
        self.inner.entry()
    }

    pub fn fit_allocated(&mut self) {
        self.inner.fit_allocated();
    }

    pub fn fit_allocated_with_reserve(&mut self, reserve: u64) -> u64 {
        self.inner.fit_allocated_with_reserve(reserve)
    }

    pub fn reserved_floor(&self) -> u64 {
        self.inner.reserved_floor()
    }

    pub fn set_value(&self, value: Value) {
        self.inner.set_value(value);
    }

    pub fn merge_from(&mut self, other: Claim) {
        self.inner.merge_from(other.inner);
    }

    pub fn restore_reserve(&mut self, claiming: &Claiming, floor: u64) -> Result<(), Short> {
        claiming.of_scope(self.ledger.changes());
        let current = self.bytes();
        let lack = floor.saturating_sub(current);
        if lack > 0 {
            let extra = self.ledger.claim_at(claiming, None, self.kind, lack)?;
            self.merge_from(extra);
        }
        self.inner.set_reserved_floor(floor);
        Ok(())
    }

    pub fn into_cache(self, kind: CacheKind, reclaim: Reclaim) -> Cached {
        let value = self.inner.value();
        let cached = self
            .inner
            .into_cache(kind.reclaim_class(), value, reclaim);
        Cached {
            inner: cached,
            ledger: self.ledger,
            kind,
        }
    }

    pub fn into_backed_cache(self, kind: CacheKind, reclaim: Reclaim) -> Cached {
        assert!(
            matches!(self.kind, CommittedKind::Backing(_)),
            "invariant violated: a {:?} claim ends as a backing",
            self.kind
        );
        self.into_cache(kind, reclaim)
    }

    pub(crate) fn split_backing(&mut self, bytes: u64) -> Claim {
        let class = self.ledger.records_class();
        let kind = CommittedKind::Backing(class);
        let draws = if bytes > 0 {
            vec![PoolDraw::new(class.pool_id(self.ledger.owner), bytes)]
        } else {
            Vec::new()
        };
        let split = self.inner.split_to(
            bytes,
            kind.owner_tag(self.ledger.owner),
            &draws,
            kind.behavior(),
        );
        Claim {
            inner: split,
            ledger: self.ledger.clone(),
            kind,
        }
    }
}

/// Thin ML wrapper over [`seismic::memory::ledger::Cached`].
#[must_use]
pub struct Cached {
    inner: seismic::memory::ledger::Cached,
    ledger: Ledger,
    kind: CacheKind,
}

impl Cached {
    pub fn id(&self) -> EntryId {
        self.inner.id()
    }

    pub fn kind(&self) -> CacheKind {
        self.kind
    }

    pub fn store(&self) -> seismic::StoreIdentity {
        self.inner.store().clone()
    }

    pub fn entry(&self) -> Arc<dyn seismic::memory::Entry> {
        self.inner.entry()
    }

    pub fn value(&self, value: Value) {
        assert!(
            self.kind.valued(),
            "invariant violated: {:?} cache is valued",
            self.kind
        );
        self.inner.set_value(value);
    }

    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    pub fn releasing(&self) -> u64 {
        self.inner.released()
    }

    pub fn total_bytes(&self) -> u64 {
        self.inner.total_bytes()
    }

    pub fn recurrent_bytes(&self) -> u64 {
        self.inner
            .pool_draw_bytes(PoolClass::RecurrentState.pool_id(self.ledger.owner))
    }

    pub fn history_bytes(&self) -> u64 {
        self.bytes().saturating_sub(self.recurrent_bytes())
    }

    pub fn shrink_to(&mut self, bytes: u64) {
        self.inner.shrink_to(bytes);
    }

    pub fn merge_from(&mut self, other: Cached) {
        self.inner.merge_from(other.inner);
    }

    pub fn split(&mut self, bytes: u64, kind: CacheKind) -> Cached {
        let pool_class = kind
            .default_pool_class(self.ledger.rank)
            .expect("invariant violated: split target cache kind must be pooled");
        let split = self.inner.split_pooled(
            bytes,
            kind.owner_tag(self.ledger.owner),
            kind.reclaim_class(),
            pool_class.pool_id(self.ledger.owner),
        );
        Cached {
            inner: split,
            ledger: self.ledger.clone(),
            kind,
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn set_reclaim(&self, reclaim: Reclaim) {
        self.inner.set_reclaim(reclaim);
    }
}

/// Re-commit a set of [`Cached`] entries atomically during a change's
/// [`Keeping`] phase; if any entry was partially taken by another change,
/// rolls back the already-committed entries and returns the whole vector as
/// `Err`.
pub fn keep_cached(
    keeping: &Keeping<'_>,
    holding: Vec<Cached>,
    kind: CommittedKind,
) -> Result<Vec<Claim>, Vec<Cached>> {
    let mut kept: Vec<(Claim, CacheKind)> = Vec::with_capacity(holding.len());
    let mut iter = holding.into_iter();
    while let Some(cached) = iter.next() {
        let was = cached.kind;
        let ledger = cached.ledger;
        match cached
            .inner
            .try_keep(keeping, kind.owner_tag(ledger.owner), kind.behavior())
        {
            Ok(claim) => kept.push((Claim { inner: claim, ledger, kind }, was)),
            Err(taken) => {
                let mut rolled_back: Vec<Cached> = kept
                    .into_iter()
                    .map(|(c, was_kind)| c.into_cache(was_kind, Reclaim::Unbacked))
                    .collect();
                rolled_back.push(Cached { inner: taken, ledger, kind: was });
                rolled_back.extend(iter);
                return Err(rolled_back);
            }
        }
    }
    Ok(kept.into_iter().map(|(c, _)| c).collect())
}

/// The load's arena claim(s) gathered from [`Recorded::into_domain`].
#[must_use]
pub struct ArenaClaim {
    claims: Vec<Claim>,
}

impl ArenaClaim {
    pub(crate) fn of(claims: Vec<Claim>) -> Self {
        Self { claims }
    }

    pub fn bytes(&self) -> u64 {
        self.claims.iter().map(Claim::bytes).sum()
    }

    pub(crate) fn allocated(&self) -> u64 {
        self.claims.iter().map(Claim::allocated_bytes).sum()
    }
}

// ---------------------------------------------------------------------------
// DeviceLedgers / UnreadLedgers / DeviceReading / Held / Recorded
// ---------------------------------------------------------------------------

/// The ledgers of the stores one opened device reaches before their first
/// reading ([`DeviceLedgers::open`]).
#[must_use = "a device's ledgers claim only once read"]
pub struct UnreadLedgers(DeviceLedgers);

impl UnreadLedgers {
    pub fn changes(&self) -> &Arc<Changes> {
        self.0.changes()
    }

    pub fn read(self, device: &seismic::Device, sample: &Sample) -> (DeviceLedgers, DeviceReading) {
        let reading = self.0.read(device, sample);
        (self.0, reading)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn read_granted(
        self,
        sample: &Sample,
        grant: DeviceGrant,
    ) -> (DeviceLedgers, DeviceReading) {
        let reading = self.0.read_granted(sample, grant);
        (self.0, reading)
    }

    #[cfg(test)]
    pub(crate) fn read_scripted(self, reading: Reading) -> (DeviceLedgers, DeviceReading) {
        let at = self.0.device.sampled(std::time::Instant::now());
        let device = self.0.device.read(at, reading);
        let host = (!self.0.device.inner.same_store(&self.0.host.inner))
            .then(|| self.0.host.read(at, reading));
        (self.0, DeviceReading { device, host, host_aperture_room: None })
    }
}

/// The ledgers of the stores one opened device reaches: its own memory and
/// host RAM (the same store on unified memory).
#[derive(Clone)]
pub struct DeviceLedgers {
    group: ScopedGroup,
    pub(crate) device: Ledger,
    pub(crate) host: Ledger,
    pub(crate) reached_host: Option<Ledger>,
}

impl DeviceLedgers {
    pub fn open(device: &seismic::Device, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::open_for_rank(device, shape, 0)
    }

    pub fn open_for_rank(
        device: &seismic::Device,
        shape: Arc<LoadShape>,
        rank: u32,
    ) -> UnreadLedgers {
        Self::open_in_rank(Ledgers::process(), device, shape, rank)
    }

    pub fn open_in(
        scope: &Ledgers,
        device: &seismic::Device,
        shape: Arc<LoadShape>,
    ) -> UnreadLedgers {
        Self::open_in_rank(scope, device, shape, 0)
    }

    pub fn open_in_rank(
        scope: &Ledgers,
        device: &seismic::Device,
        shape: Arc<LoadShape>,
        rank: u32,
    ) -> UnreadLedgers {
        let group = device.memory_group(scope.scope());
        let view = |store| Ledger::new(group.account(&store), shape.clone(), rank);
        let own = view(device.placed_store(seismic::Contract::DeviceOnly));
        let host = view(device.placed_store(seismic::Contract::Shared));
        let reached_host = (own.inner.same_store(&host.inner) && own.store() != seismic::StoreIdentity::HostRam)
            .then(|| view(seismic::StoreIdentity::HostRam));
        UnreadLedgers(Self { group, device: own, host, reached_host })
    }

    pub fn shaped(&self, shape: Arc<LoadShape>) -> Self {
        let view = |ledger: &Ledger| Ledger {
            inner: ledger.inner.clone(),
            owner: ledger.owner,
            shape: shape.clone(),
            rank: ledger.rank,
            marginals: ledger.marginals.clone(),
        };
        Self {
            group: self.group.clone(),
            device: view(&self.device),
            host: view(&self.host),
            reached_host: self.reached_host.as_ref().map(view),
        }
    }

    /// Coalesced [`ScopedGroup`] view over every store reached by this
    /// device in the owning [`Ledgers`] authority, for multi-store admission
    /// (e.g. `PreparedStep::admit_residual`).
    pub fn store_group(&self) -> ScopedGroup {
        self.group.clone()
    }

    #[cfg(test)]
    pub(crate) fn with_split_host_store(&self, total: u64, free: u64) -> (Self, Ledger) {
        let id = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xD5; 16]));
        let group = self.group.with_fixture_store(id.clone());
        let host = Ledger::new(group.account(&id), self.host.shape.clone(), self.host.rank);
        let at = std::time::Instant::now();
        host.read(
            host.sampled(at),
            Reading::device(
                total,
                free,
                seismic::Lag {
                    release: Duration::ZERO,
                    growth: Duration::ZERO,
                },
            ),
        );
        (
            Self {
                group,
                device: self.device.clone(),
                host: host.clone(),
                reached_host: self.reached_host.clone(),
            },
            host,
        )
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn unified_in(scope: &Ledgers, shape: Arc<LoadShape>) -> UnreadLedgers {
        let id = seismic::StoreIdentity::HostRam;
        let group = ScopedGroup::isolated(scope.inner.fixture_registry(), [id.clone()]);
        let host = Ledger::new(group.account(&id), shape, 0);
        UnreadLedgers(Self {
            group,
            device: host.clone(),
            host,
            reached_host: None,
        })
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn discrete_in(scope: &Ledgers, shape: Arc<LoadShape>) -> UnreadLedgers {
        Self::discrete_in_rank(scope, shape, 0)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn discrete_in_rank(
        scope: &Ledgers,
        shape: Arc<LoadShape>,
        rank: u32,
    ) -> UnreadLedgers {
        let mut uuid = [0u8; 16];
        uuid[0..4].copy_from_slice(&rank.to_le_bytes());
        let id = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid(uuid));
        let group = ScopedGroup::isolated(scope.inner.fixture_registry(), [id.clone(), seismic::StoreIdentity::HostRam]);
        let device = Ledger::new(group.account(&id), shape.clone(), rank);
        let host = Ledger::new(group.account(&seismic::StoreIdentity::HostRam), shape, rank);
        UnreadLedgers(Self {
            group,
            device,
            host,
            reached_host: None,
        })
    }

    pub fn changes(&self) -> &Arc<Changes> {
        self.device.changes()
    }

    pub fn device(&self) -> &Ledger {
        &self.device
    }

    pub fn host(&self) -> &Ledger {
        &self.host
    }

    pub fn has_separate_host(&self) -> bool {
        !self.device.inner.same_store(&self.host.inner)
    }

    pub fn of(&self, tier: BankTier) -> &Ledger {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => &self.host,
        }
    }

    pub fn of_contract(&self, device: &seismic::Device, contract: seismic::Contract) -> &Ledger {
        let store = device.placed_store(contract);
        self.keeping(&store).unwrap_or_else(|| {
            panic!(
                "invariant violated: {contract:?} storage lies in a store the device's ledgers do not keep"
            )
        })
    }

    pub fn keeping(&self, store: &seismic::StoreIdentity) -> Option<&Ledger> {
        [Some(&self.device), Some(&self.host), self.reached_host.as_ref()]
            .into_iter()
            .flatten()
            .find(|ledger| ledger.store() == *store)
    }

    fn judged<'a>(&'a self, reading: Option<&'a DeviceReading>) -> [(&'a Ledger, Option<&'a Estimate>); 2] {
        let host = reading.map(|reading| reading.host.as_ref().unwrap_or(&reading.device));
        [(&self.device, reading.map(|reading| &reading.device)), (&self.host, host)]
    }

    fn fits(
        &self,
        reading: &DeviceReading,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<(), Short> {
        let (on_device, on_host) = self.placed(device, demand);
        for ((ledger, held), bytes) in self.judged(Some(reading)).into_iter().zip([on_device, on_host]) {
            if bytes > 0 {
                ledger.covers(held, bytes)?;
            }
        }
        Ok(())
    }

    pub fn placed(&self, device: &seismic::Device, demand: crate::memory::ClaimDemand) -> (u64, u64) {
        let (mut on_device, mut on_host) = (0u64, 0u64);
        let mut place = |contract, bytes: u64| {
            if bytes == 0 {
                return;
            }
            let into = match self.of_contract(device, contract).inner.same_store(&self.device.inner) {
                true => &mut on_device,
                false => &mut on_host,
            };
            *into = into.checked_add(bytes).expect("a load's demand fits u64");
        };
        place(seismic::Contract::DeviceOnly, demand.device);
        place(seismic::Contract::Upload, demand.upload);
        place(
            seismic::Contract::Shared,
            demand.shared.checked_add(demand.host).expect("a load's demand fits u64"),
        );
        if self.has_separate_host() {
            on_host = on_host.checked_add(demand.staged).expect("a load's demand fits u64");
        }
        (on_device, on_host)
    }

    pub fn placed_in(
        &self,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
        tier: BankTier,
    ) -> u64 {
        let (on_device, on_host) = self.placed(device, demand);
        match self.of(tier).inner.same_store(&self.device.inner) {
            true => on_device,
            false => on_host,
        }
    }

    pub fn claim(
        &self,
        claiming: &Claiming,
        device: &seismic::Device,
        kind: CommittedKind,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Held, Short> {
        self.claim_judged(claiming, None, device, kind, demand)
    }

    pub fn claim_at(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Held, Short> {
        self.claim_judged(claiming, Some(reading), device, kind, demand)
    }

    fn claim_judged(
        &self,
        claiming: &Claiming,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        kind: CommittedKind,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Held, Short> {
        assert!(
            !matches!(kind, CommittedKind::Request(_) | CommittedKind::Grant(_)),
            "a {kind:?} claim is taken by its own path"
        );
        assert!(
            !kind.is_pooled(),
            "invariant violated: a pooled {kind:?} holding is claimed by its own path"
        );
        let (on_device, on_host) = self.placed(device, demand);
        let unified = !self.has_separate_host();
        let mut reqs = Vec::new();
        let mut req_ledgers = Vec::new();
        let mut unclaimed = Vec::new();
        for (index, ((ledger, held), bytes)) in self
            .judged(reading)
            .into_iter()
            .zip([on_device, on_host])
            .enumerate()
        {
            if bytes > 0 {
                if let Some(est) = held {
                    ledger.covers(Some(est), bytes)?;
                }
                let mut req = StoreRequirement::committed(
                    ledger.store(),
                    kind.owner_tag(ledger.owner),
                    bytes,
                );
                req.behavior = kind.behavior();
                reqs.push(req);
                req_ledgers.push(ledger.clone());
            } else if !(unified && index == 1) {
                unclaimed.push((ledger.clone(), kind));
            }
        }
        if let Some(extra) = &self.reached_host {
            unclaimed.push((extra.clone(), kind));
        }
        let claims = if reqs.is_empty() {
            Vec::new()
        } else {
            let group = self.store_group();
            let intent = AdmitIntent::new(self.device.owner, reqs);
            loop {
                match group.admit(claiming, intent.clone()) {
                    AdmitOutcome::Admitted(grouped) => {
                        break grouped
                            .into_claims()
                            .into_iter()
                            .zip(req_ledgers)
                            .map(|(inner, ledger)| Claim { inner, ledger, kind })
                            .collect();
                    }
                    AdmitOutcome::Short(short) => return Err(short),
                    AdmitOutcome::Pending(wake) => {
                        while !wake.wait(Duration::from_millis(50)) {}
                    }
                }
            }
        };
        Ok(Held {
            claims,
            unclaimed,
            changes: self.changes().clone(),
        })
    }

    pub fn holding(&self, kind: CommittedKind, claims: Vec<Claim>) -> Held {
        assert!(
            !kind.is_pooled(),
            "invariant violated: a pooled {kind:?} holding allocates through its pool's entry"
        );
        let ledgers = if !self.has_separate_host() {
            vec![&self.device]
        } else {
            vec![&self.device, &self.host]
        };
        for claim in &claims {
            assert_eq!(
                claim.kind(),
                kind,
                "invariant violated: a {:?} claim in a {kind:?} holding",
                claim.kind()
            );
            assert!(
                ledgers.iter().any(|ledger| ledger.store() == claim.store()),
                "invariant violated: a holding's claim in a store its device does not reach"
            );
        }
        let mut unclaimed: Vec<_> = ledgers
            .into_iter()
            .filter(|ledger| !claims.iter().any(|claim| claim.store() == ledger.store()))
            .map(|ledger| (ledger.clone(), kind))
            .collect();
        if let Some(extra) = &self.reached_host {
            if !claims.iter().any(|claim| claim.store() == extra.store()) {
                unclaimed.push((extra.clone(), kind));
            }
        }
        Held {
            claims,
            unclaimed,
            changes: self.changes().clone(),
        }
    }

    pub fn claim_request_slot(
        &self,
        claiming: &Claiming,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, None, device, demand)
    }

    pub fn claim_request_slot_at(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Claim, Short> {
        self.claim_request_slot_judged(claiming, Some(reading), device, demand)
    }

    fn claim_request_slot_judged(
        &self,
        claiming: &Claiming,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<Claim, Short> {
        let (on_device, on_host) = self.placed(device, demand);
        let mut placed = self
            .judged(reading)
            .into_iter()
            .zip([on_device, on_host])
            .filter(|(_, bytes)| *bytes > 0);
        let (Some(((ledger, held), bytes)), None) = (placed.next(), placed.next()) else {
            panic!("invariant violated: a request slot is claimed in other than one store");
        };
        ledger.claim_at(claiming, held, CommittedKind::RequestSlot, bytes)
    }

    fn fit_most<E>(
        &self,
        reading: &DeviceReading,
        device: &seismic::Device,
        least: u64,
        most: u64,
        demand: &impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<u64, Short>, E> {
        assert!(least <= most, "invariant violated: an admission's least count exceeds its most");
        if self.fits(reading, device, demand(most)?).is_ok() {
            return Ok(Ok(most));
        }
        if let Err(short) = self.fits(reading, device, demand(least)?) {
            return Ok(Err(short));
        }
        let (mut fitting, mut over) = (least, most);
        while over - fitting > 1 {
            let middle = fitting + (over - fitting) / 2;
            match self.fits(reading, device, demand(middle)?) {
                Ok(()) => fitting = middle,
                Err(_) => over = middle,
            }
        }
        Ok(Ok(fitting))
    }

    pub fn admit_most<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        least: u64,
        most: u64,
        demand: impl Fn(u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, Held), Short>, E> {
        let fitting = match self.fit_most(reading, device, least, most, &demand)? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        Ok(self
            .claim_at(claiming, reading, device, kind, demand(fitting)?)
            .map(|held| (fitting, held)))
    }

    pub fn admit_most_pair<E>(
        &self,
        claiming: &Claiming,
        reading: &DeviceReading,
        device: &seismic::Device,
        kind: CommittedKind,
        (least_a, most_a): (u64, u64),
        (least_b, most_b): (u64, u64),
        demand: impl Fn(u64, u64) -> Result<crate::memory::ClaimDemand, E>,
    ) -> Result<Result<(u64, u64, Held), Short>, E> {
        let fitting_a = match self.fit_most(reading, device, least_a, most_a, &|a| demand(a, least_b))? {
            Ok(fitting) => fitting,
            Err(short) => return Ok(Err(short)),
        };
        match self.admit_most(claiming, reading, device, kind, least_b, most_b, |b| {
            demand(fitting_a, b)
        })? {
            Ok((fitting_b, held)) => Ok(Ok((fitting_a, fitting_b, held))),
            Err(short) => Ok(Err(short)),
        }
    }

    pub fn read(&self, device: &seismic::Device, sample: &Sample) -> DeviceReading {
        self.read_after(device, sample, false)
    }

    pub fn read_after(
        &self,
        device: &seismic::Device,
        sample: &Sample,
        after_idle: bool,
    ) -> DeviceReading {
        #[cfg(test)]
        if self.host.store() == seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xD5; 16])) {
            // This fixture gives a unified device an independently scripted
            // host budget that the real device's sample must not overwrite.
            return DeviceReading {
                device: self.device.read_after(sample.at(), Reading::host(sample.host()), after_idle),
                host: Some(self.host.estimate()),
                host_aperture_room: None,
            };
        }
        self.project(device.read_memory(sample, &self.device.inner, &self.host.inner, after_idle))
    }

    fn project(&self, readings: seismic::memory::StoreReadings) -> DeviceReading {
        let estimate = |ledger: &Ledger, (reading, snapshot)| {
            Estimate::from_parts(reading, snapshot, ledger.owner, ledger.rank, ledger.current_marginals())
        };
        DeviceReading {
            device: estimate(if self.has_separate_host() { &self.device } else { &self.host }, readings.device),
            host: readings.host.map(|pair| estimate(&self.host, pair)),
            host_aperture_room: readings.host_aperture_room,
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn read_granted(&self, sample: &Sample, grant: DeviceGrant) -> DeviceReading {
        self.project(sample.read_granted(&self.device.inner, &self.host.inner, grant))
    }

    pub fn open_pool(
        &self,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
    ) -> Result<seismic::Pool, String> {
        self.open_pool_at(None, device, contract, class, granule)
            .map_err(|error| error.to_string())
    }

    pub fn open_pool_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
    ) -> Result<seismic::Pool, OpenPoolError> {
        let mut pools = self.open_pools_at(
            reading,
            device,
            contract,
            class,
            &[granule],
            device.native_allocations(),
        )?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_pool_with_allocations(
        &self,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granule: u64,
        allocations: seismic::NativeAllocations,
    ) -> Result<seismic::Pool, String> {
        let mut pools = self
            .open_pools_at(None, device, contract, class, &[granule], allocations)
            .map_err(|error| error.to_string())?;
        Ok(pools.pop().expect("one granule opens one pool"))
    }

    pub fn open_state_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        history_granule: u64,
        recurrent_granule: Option<u64>,
    ) -> Result<(seismic::Pool, Option<seismic::Pool>), OpenPoolError> {
        let allocations = device.native_allocations();
        let mut history_pools = self.open_pools_at(
            reading,
            device,
            contract,
            PoolClass::HistoryState,
            &[history_granule],
            allocations,
        )?;
        let history = history_pools.pop().expect("history pool");
        let recurrent = match recurrent_granule {
            Some(granule) => {
                let mut recurrent_pools = self.open_pools_at(
                    reading,
                    device,
                    contract,
                    PoolClass::RecurrentState,
                    &[granule],
                    allocations,
                )?;
                Some(recurrent_pools.pop().expect("recurrent pool"))
            }
            None => None,
        };
        Ok((history, recurrent))
    }

    pub fn open_records_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        granules: &[u64],
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        let class = self.of_contract(device, contract).records_class();
        self.open_pools_at(
            reading,
            device,
            contract,
            class,
            granules,
            device.native_allocations(),
        )
    }

    fn open_pools_at(
        &self,
        reading: Option<&DeviceReading>,
        device: &seismic::Device,
        contract: seismic::Contract,
        class: PoolClass,
        granules: &[u64],
        allocations: seismic::NativeAllocations,
    ) -> Result<Vec<seismic::Pool>, OpenPoolError> {
        assert!(!granules.is_empty(), "invariant violated: open_pools_at called with no granules");
        let blocks = granules
            .iter()
            .map(|&granule| {
                seismic::block_bytes(seismic::BlockSizing { granule, allocations }).map_err(
                    |error| {
                        OpenPoolError::Internal(format!(
                            "the {contract:?} store's {class:?} pool blocks: {error:?}"
                        ))
                    },
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ledger = self.of_contract(device, contract);
        let held = self
            .judged(reading)
            .into_iter()
            .find_map(|(candidate, estimate)| {
                candidate.inner.same_store(&ledger.inner).then_some(estimate)
            })
            .flatten();
        let mut absents = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let absent = self
                .changes()
                .change(|keeping| {
                    ledger.claim_at(&keeping.claims(), held, CommittedKind::Absent(class), block.absent)
                })
                .map_err(|short| OpenPoolError::Short {
                    purpose: format!("the {contract:?} store's {class:?} pool"),
                    short,
                })?;
            absents.push(absent);
        }
        let largest_block = blocks
            .iter()
            .map(|block| block.held)
            .max()
            .expect("non-empty blocks");
        let mut absents_iter = absents.into_iter();
        let first_absent = absents_iter.next().expect("non-empty absents");
        let first_entries = ledger.pool_block_with_absent(
            class,
            NonZeroU64::new(largest_block).expect("a block holds a granule"),
            first_absent,
        );
        let shared_blocks = first_entries.blocks.clone();
        let mut pools = Vec::with_capacity(granules.len());
        let first_pool = seismic::Pool::open(
            &first_entries.charges(device, contract),
            contract,
            granules[0],
            blocks[0].bytes,
        )
        .map_err(|error| {
            OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}"))
        })?;
        pools.push(first_pool);
        for ((&granule, block), absent) in granules[1..]
            .iter()
            .zip(&blocks[1..])
            .zip(absents_iter)
        {
            let entries = PoolEntries {
                blocks: shared_blocks.clone(),
                absent: absent.entry(),
            };
            let pool = seismic::Pool::open(
                &entries.charges(device, contract),
                contract,
                granule,
                block.bytes,
            )
            .map_err(|error| {
                OpenPoolError::Internal(format!("the {contract:?} store's {class:?} pool: {error}"))
            })?;
            pools.push(pool);
        }
        let mut order: Vec<usize> = (0..pools.len()).collect();
        order.sort_by(|&a, &b| blocks[b].held.cmp(&blocks[a].held).then_with(|| b.cmp(&a)));
        let reclaim_pools = order
            .into_iter()
            .map(|i| pools[i].downgrade_reclaimable())
            .collect();
        ledger.register_pool_reclaimer(
            class,
            Arc::new(seismic::memory::ledger::PoolReclaimer::new(reclaim_pools)),
        );
        Ok(pools)
    }

    pub fn claim_measurement(
        &self,
        device: &seismic::Device,
        demand: crate::memory::ClaimDemand,
    ) -> Result<MeasurementCharges, Short> {
        let held = self
            .changes()
            .back(|claiming| self.claim(&claiming, device, CommittedKind::Measurement, demand))?;
        let charges = device.charges(|store| {
            if let Some(claim) = held.claims.iter().find(|claim| claim.store() == *store) {
                claim.entry()
            } else {
                let ledger = self.keeping(store).unwrap_or_else(|| {
                    panic!(
                        "invariant violated: a measurement job's device reaches {store:?}, a store its ledgers do not keep"
                    )
                });
                ledger.growing(CommittedKind::Measurement)
            }
        });
        Ok(MeasurementCharges { charges, _held: held })
    }

    pub fn with_transient_charges<T>(
        &self,
        device: &seismic::Device,
        kind: CommittedKind,
        f: impl FnOnce(&seismic::Charges) -> T,
    ) -> T {
        let charges = device.charges(|store| {
            let ledger = self.keeping(store).unwrap_or_else(|| {
                panic!(
                    "invariant violated: device reaches {store:?}, a store its ledgers do not keep"
                )
            });
            ledger.growing(kind)
        });
        f(&charges)
    }

    pub fn host_backing(
        &self,
        weights: &mut Held,
        load: &crate::planning::ModelLoadPlan,
    ) -> Result<Option<Claim>, String> {
        if load.expert_bank().is_none_or(|bank| bank.host_slots == 0) {
            return Ok(None);
        }
        Ok(Some(weights.split_backing(&self.host, load.host_tier_bytes()?)))
    }

    pub fn split_records(
        &self,
        weights: &mut Held,
        load: &crate::planning::ModelLoadPlan,
    ) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let initial_slots = if bank.whole() { bank.slots } else { bank.floor() };
        let on_bank = bank
            .resident_charge(initial_slots)?
            .checked_add(bank.tables_charge()?)
            .ok_or_else(|| "bank record charge overflows".to_owned())?;
        if on_bank > 0 {
            let backing = weights.split_backing(self.of(BankTier::Bank), on_bank);
            weights.claims.push(backing);
        }
        let on_host = bank.host_charge(0)?;
        if on_host > 0 {
            let backing = weights.split_backing(self.of(BankTier::Host), on_host);
            weights.claims.push(backing);
        }
        Ok(())
    }

    pub fn split_bank_growth_records(
        &self,
        growth: &mut Held,
        load: &crate::planning::ModelLoadPlan,
    ) -> Result<(), String> {
        let Some(bank) = load.expert_bank() else {
            return Ok(());
        };
        let initial_slots = if bank.whole() { bank.slots } else { bank.floor() };
        let above = bank
            .resident_charge(initial_slots)?
            .checked_sub(bank.resident_charge(bank.floor())?)
            .ok_or_else(|| "bank growth record charge underflows floor".to_owned())?;
        if above > 0 {
            let backing = growth.split_backing(self.of(BankTier::Bank), above);
            growth.claims.push(backing);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum OpenPoolError {
    Short { purpose: String, short: Short },
    Internal(String),
}

impl std::fmt::Display for OpenPoolError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Short { purpose, short } => {
                let available = short.required.saturating_sub(short.over);
                write!(
                    formatter,
                    "{purpose}: allocation requires {} bytes; {available} bytes available",
                    short.required
                )
            }
            Self::Internal(reason) => formatter.write_str(reason),
        }
    }
}

pub struct PoolEntries {
    pub blocks: Arc<dyn seismic::memory::Entry>,
    pub absent: Arc<dyn seismic::memory::Entry>,
}

impl PoolEntries {
    pub fn charges(
        self,
        device: &seismic::Device,
        contract: seismic::Contract,
    ) -> seismic::PoolCharges {
        seismic::PoolCharges::apart(
            &device.charges_in(contract, self.blocks),
            &device.charges_in(contract, self.absent),
        )
    }
}

#[derive(Clone, Debug)]
pub struct DeviceReading {
    pub(crate) device: Estimate,
    pub(crate) host: Option<Estimate>,
    pub(crate) host_aperture_room: Option<u64>,
}

impl DeviceReading {
    #[cfg(any(test, feature = "fixtures"))]
    pub fn of(device: Estimate, host: Option<Estimate>) -> Self {
        Self {
            device,
            host,
            host_aperture_room: None,
        }
    }

    pub fn host_aperture_room(&self) -> Option<u64> {
        self.host_aperture_room
    }

    #[cfg(test)]
    pub fn with_host_aperture_room(mut self, room: u64) -> Self {
        self.host_aperture_room = Some(room);
        self
    }

    pub fn room_after(&self, ledgers: &DeviceLedgers) -> LoadEstimate {
        let device = ledgers.device.room_after(&self.device);
        let host = self.host.as_ref().map(|host| ledgers.host.room_after(host));
        LoadEstimate { device, host }
    }
}

#[derive(Clone, Debug)]
pub struct LoadEstimate {
    pub device: Estimate,
    pub host: Option<Estimate>,
}

impl LoadEstimate {
    pub fn of(&self, tier: BankTier) -> &Estimate {
        match tier {
            BankTier::Bank => &self.device,
            BankTier::Host => self.host.as_ref().unwrap_or(&self.device),
        }
    }
}

#[must_use]
pub struct MeasurementCharges {
    charges: seismic::Charges,
    _held: Held,
}

impl MeasurementCharges {
    pub fn charges(&self) -> &seismic::Charges {
        &self.charges
    }
}

#[must_use]
pub struct Held {
    claims: Vec<Claim>,
    unclaimed: Vec<(Ledger, CommittedKind)>,
    changes: Arc<Changes>,
}

impl Held {
    pub fn allocate<T>(
        &mut self,
        device: &seismic::Device,
        make: impl FnOnce(&seismic::Charges) -> T,
    ) -> T {
        let changes = self.changes.clone();
        changes.change(|keeping| {
            let _claiming = keeping.claims();
            let (charges, mut extra) = self.begin_charges(device);
            let outcome = make(&charges);
            drop(charges);
            self.finish_charges(&mut extra);
            outcome
        })
    }

    /// Build two independent [`seismic::Charges`] views from two [`Held`]
    /// claims under a single [`Changes`] lock, so an operation that allocates
    /// surviving storage under `self` and transient storage under `other`
    /// charges each against its own bounded claim without nested locking.
    pub fn allocate_pair<T>(
        &mut self,
        other: &mut Held,
        device: &seismic::Device,
        make: impl FnOnce(&seismic::Charges, &seismic::Charges) -> T,
    ) -> T {
        assert!(
            Arc::ptr_eq(&self.changes, &other.changes),
            "invariant violated: allocate_pair requires claims from the same Changes coordinator"
        );
        let changes = self.changes.clone();
        changes.change(|keeping| {
            let _claiming = keeping.claims();
            let (charges_a, mut extra_a) = self.begin_charges(device);
            let (charges_b, mut extra_b) = other.begin_charges(device);
            let outcome = make(&charges_a, &charges_b);
            drop(charges_a);
            drop(charges_b);
            self.finish_charges(&mut extra_a);
            other.finish_charges(&mut extra_b);
            outcome
        })
    }

    fn begin_charges(&self, device: &seismic::Device) -> (seismic::Charges, Vec<Claim>) {
        let extra: Vec<Claim> = self
            .unclaimed
            .iter()
            .map(|(ledger, kind)| {
                let claim = ledger.inner.empty_claim(
                    kind.owner_tag(ledger.owner),
                    kind.behavior(),
                );
                Claim {
                    inner: claim,
                    ledger: ledger.clone(),
                    kind: *kind,
                }
            })
            .collect();
        let charges = device.charges(|store| {
            self.claims
                .iter()
                .chain(extra.iter())
                .find(|claim| claim.store() == *store)
                .unwrap_or_else(|| {
                    panic!(
                        "invariant violated: a holding names no claim in {store:?}, a store its device reaches"
                    )
                })
                .entry()
        });
        (charges, extra)
    }

    fn finish_charges(&mut self, extra: &mut Vec<Claim>) {
        let mut retained = Vec::new();
        for (claim, slot) in extra.drain(..).zip(std::mem::take(&mut self.unclaimed)) {
            if claim.allocated_bytes() > 0 || claim.bytes() > 0 {
                self.claims.push(claim);
            } else {
                drop(claim);
                retained.push(slot);
            }
        }
        self.unclaimed = retained;
    }

    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    pub fn into_claims(self) -> Vec<Claim> {
        self.claims
    }

    #[cfg(test)]
    pub(crate) fn made(&self) {
        self.changes.change(|_| {
            for claim in &self.claims {
                claim
                    .entry()
                    .take(
                        &claim.entry().change(),
                        claim.bytes(),
                        seismic::memory::Wiring::Pageable,
                    )
                    .expect("a claim's own bytes are admitted");
            }
        });
    }

    pub fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.claims
            .iter()
            .filter(|claim| claim.store() == *store)
            .map(Claim::bytes)
            .sum()
    }

    pub fn split_backing(&mut self, ledger: &Ledger, bytes: u64) -> Claim {
        match self.claims.iter_mut().find(|claim| claim.store() == ledger.store()) {
            Some(claim) => claim.split_backing(bytes),
            None => {
                assert_eq!(
                    bytes,
                    0,
                    "invariant violated: a backing split from an allocation claiming nothing in {:?}",
                    ledger.store()
                );
                let kind = CommittedKind::Backing(ledger.records_class());
                let claim = ledger.inner.empty_claim(
                    kind.owner_tag(ledger.owner),
                    kind.behavior(),
                );
                Claim {
                    inner: claim,
                    ledger: ledger.clone(),
                    kind,
                }
            }
        }
    }
}

pub fn free<R>(claims: Vec<Claim>, free: impl FnOnce() -> R) -> R {
    let Some(changes) = claims.first().map(|claim| claim.inner.changes().clone()) else {
        return free();
    };
    changes.change(|_| {
        let freed = free();
        drop(claims);
        freed
    })
}

#[derive(Default)]
pub struct Recorded {
    claims: Vec<Claim>,
}

impl Recorded {
    pub fn record(&mut self, held: Held) {
        for claim in held.claims {
            assert!(
                matches!(
                    claim.kind(),
                    CommittedKind::Load
                        | CommittedKind::Arena
                        | CommittedKind::StateTables
                        | CommittedKind::Backing(PoolClass::Records(_))
                ),
                "invariant violated: a load records only its own, its arena's, its state tables' and its record backings' allocations, not {:?}",
                claim.kind()
            );
            self.claims.push(claim);
        }
    }

    pub fn carve(
        &mut self,
        store: &seismic::StoreIdentity,
        kind: CommittedKind,
        bytes: u64,
    ) -> Claim {
        assert!(
            kind.is_pooled(),
            "invariant violated: {kind:?} is charged where it is allocated, never carved"
        );
        let ledger = self.claims.iter().find(|claim| claim.store() == *store)
            .expect("a load records the store it carves from").ledger.clone();
        let draws = ledger.pool_draws_for_committed(kind, bytes);
        let mut sources: Vec<_> = self.claims.iter_mut().filter(|c| c.store() == *store && matches!(c.kind(),
            CommittedKind::Backing(PoolClass::Records(_)) | CommittedKind::Load)).collect();
        sources.sort_by_key(|c| c.kind() == CommittedKind::Load);
        let claim = ledger.inner.carve(sources.into_iter().map(|c| &mut c.inner), kind.owner_tag(ledger.owner), bytes, &draws, kind.behavior());
        self.claims.retain(|claim| {
            !(matches!(claim.kind(), CommittedKind::Backing(PoolClass::Records(_)))
                && claim.bytes() == 0)
        });
        Claim {
            inner: claim,
            ledger,
            kind,
        }
    }

    /// Hand the domain only the actual startup allocations. Fit all
    /// stores, including Upload and Shared on split-memory devices, before
    /// handing the decoder its own runtime charges for lazy row buffers.
    pub(crate) fn into_domain(self, ledger: &Ledger) -> (ArenaClaim, Vec<Claim>) {
        let store = ledger.store();
        let (arena, retained) = self.claims.into_iter()
            .map(|mut claim| {
                if claim.kind() == CommittedKind::Arena {
                    claim.fit_allocated();
                }
                claim
            })
            .partition(|claim| claim.kind() == CommittedKind::Arena && claim.store() == store);
        (ArenaClaim::of(arena), retained)
    }
}

// ---------------------------------------------------------------------------
// Device grant / topology helpers
// ---------------------------------------------------------------------------

pub(crate) fn shares_host(device: &seismic::Device) -> bool {
    device.placed_store(seismic::Contract::DeviceOnly)
        == device.placed_store(seismic::Contract::Shared)
}

#[cfg(test)]
const IN_STEP: seismic::Lag = seismic::Lag {
    release: Duration::ZERO,
    growth: Duration::ZERO,
};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::time::Instant;

    pub(crate) fn host_sample(total: u64, available: u64) -> seismic::HostSample {
        let at = Instant::now();
        seismic::HostSample {
            at,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(available).expect("bytes fit i64"),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted {
                at,
                lag: Duration::ZERO,
            },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm {
                machine: 0,
                own: 0,
            }),
            pressure: Some(seismic::PressureLevel::Normal),
            lag: IN_STEP,
            user_reserve: 0,
            user_cap: None,
        }
    }

    #[test]
    fn process_ledgers_shares_single_seismic_memory_authority() {
        let exec = Ledgers::process();
        let seismic = seismic::memory::process_ledgers();
        let l1 = exec.scope().fixture_registry().ledger(seismic::StoreIdentity::HostRam);
        let l2 = seismic.ledger(seismic::StoreIdentity::HostRam);
        assert!(
            l1.same_store(&l2),
            "executor Ledgers::process() and MemoryScope::process() must share the exact same physical Store"
        );
    }

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn domain_handoff_releases_lazy_decoder_reserves_on_both_stores() {
        use seismic::memory::Wiring::Pageable;
        let (ledgers, _) = DeviceLedgers::discrete_in(
            &Ledgers::new(), Arc::new(LoadShape { stores: Vec::new() }),
        ).read_scripted(Reading::device(16 * GIB, 12 * GIB, IN_STEP));
        let claim = |ledger: &Ledger, kind| {
            ledger.change(|k| ledger.claim_at(&k.claims(), None, kind, 2 * MIB)).unwrap()
        };
        let device = claim(ledgers.device(), CommittedKind::Arena);
        let host = claim(ledgers.host(), CommittedKind::Arena);
        let load = claim(ledgers.host(), CommittedKind::Load);
        let entry = host.entry();
        entry.take(&entry.change(), MIB, Pageable).unwrap();
        let recorded = Recorded { claims: vec![device, host, load] };
        let (arena, retained) = recorded.into_domain(ledgers.device());
        assert_eq!(arena.bytes(), 0);
        assert_eq!(retained.len(), 2);
        assert_eq!(retained[0].bytes(), MIB);
        assert_eq!(retained[1].bytes(), 2 * MIB);
        entry.freed(&entry.change(), MIB, Pageable);
    }

    fn host_sample_at(at: Instant, total: u64, available: u64, lag: seismic::Lag) -> seismic::HostSample {
        seismic::HostSample {
            at,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(available).expect("bytes fit i64"),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            lag,
            user_reserve: 0,
            user_cap: None,
        }
    }

    /// Preserved regression: OS pressure event sets boundary cap B to shed cache,
    /// and once pressure clears and exogenous supply recovers, cap lifts and
    /// bank target regrows.
    #[test]
    fn pressure_then_recovery_lifts_cap_and_allows_regrowth() {
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let t0 = Instant::now();
        let e0 = ledger.read(ledger.sampled(t0), Reading::host(&host_sample_at(t0, 16 * GIB, 12 * GIB, IN_STEP)));
        assert_eq!(e0.cap(), None);

        let _load = ledger
            .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, 4 * GIB))
            .expect("load fits");
        let _bank = ledger.cached(CacheKind::Bank, 4 * GIB).expect("bank fits");

        // Pressure event arrives at t1 with OS level Warn -> boundary cap B engages.
        ledger.pressure_event();
        let t1 = t0 + Duration::from_secs(1);
        let mut s1 = host_sample_at(t1, 16 * GIB, 4 * GIB, IN_STEP);
        s1.pressure = Some(seismic::PressureLevel::Warn);
        let e1 = ledger.read(ledger.sampled(t1), Reading::host(&s1));
        assert!(e1.cap().is_some(), "pressure event must engage boundary cap");
        let shortage = ledger.shortage(&BTreeSet::new()).expect("pressure triggers shortage");
        assert!(matches!(shortage.cause, shortage::Cause::Pressure(seismic::PressureLevel::Warn)));
        assert!(!shortage.response.unload, "pressure never unloads the model");

        // Pressure clears and supply recovers -> cap lifts and bank can regrow.
        drop(_bank);
        let t2 = t1 + Duration::from_secs(30);
        let s2 = host_sample_at(t2, 16 * GIB, 12 * GIB, IN_STEP);
        let e2 = ledger.read(ledger.sampled(t2), Reading::host(&s2));
        assert!(e2.target() >= 4 * GIB, "bank target regrows after recovery: {}", e2.target());
    }

    /// Preserved regression: steady decode with unchanged supply and committed
    /// holdings produces stable bank target and hold room (zero resize churn).
    #[test]
    fn steady_decode_zero_resize_under_unchanged_supply() {
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let t0 = Instant::now();
        ledger.read(ledger.sampled(t0), Reading::host(&host_sample_at(t0, 32 * GIB, 24 * GIB, IN_STEP)));
        let _load = ledger
            .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, 8 * GIB))
            .expect("load fits");
        let _bank = ledger.cached(CacheKind::Bank, 8 * GIB).expect("bank fits");

        let e1 = ledger.read(
            ledger.sampled(t0 + Duration::from_secs(1)),
            Reading::host(&host_sample_at(t0 + Duration::from_secs(1), 32 * GIB, 24 * GIB, IN_STEP)),
        );
        let e2 = ledger.read(
            ledger.sampled(t0 + Duration::from_secs(2)),
            Reading::host(&host_sample_at(t0 + Duration::from_secs(2), 32 * GIB, 24 * GIB, IN_STEP)),
        );
        assert_eq!(e1.target(), e2.target(), "steady decode must not churn bank target");
        assert_eq!(e1.hold_room(), e2.hold_room(), "steady decode must not churn hold room");
        assert!(ledger.shortage(&BTreeSet::new()).is_none(), "steady decode has no shortage");
    }

    /// Preserved regression: own allocation free within the store's release lag
    /// stays credited in `allocated_visible` so `others` does not spike or dip
    /// spuriously while the OS has not yet observed the free.
    #[test]
    fn delayed_own_free_and_cgroup_lag_do_not_poison_others_or_guarantee() {
        use seismic::memory::Wiring::Pageable;
        let lag = seismic::Lag {
            release: Duration::from_secs(2),
            growth: Duration::from_secs(2),
        };
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let t0 = Instant::now();
        let e0 = ledger.read(ledger.sampled(t0), Reading::host(&host_sample_at(t0, 16 * GIB, 12 * GIB, lag)));
        let others0 = e0.others();

        // Allocate 2 GiB under a committed claim, then free it immediately.
        let claim = ledger
            .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, 2 * GIB))
            .expect("claim fits");
        let entry = claim.entry();
        let ch = entry.change();
        entry.take(&ch, 2 * GIB, Pageable).expect("take");
        drop(ch);
        let ch = entry.change();
        entry.freed(&ch, 2 * GIB, Pageable);
        drop(ch);
        drop(claim);

        // Reading 100ms later (well inside 2s release/growth lag) where OS still
        // shows the same free memory: `guarantee` must stay 0 (no false others rise).
        let t1 = t0 + Duration::from_millis(100);
        let e1 = ledger.read(ledger.sampled(t1), Reading::host(&host_sample_at(t1, 16 * GIB, 12 * GIB, lag)));
        assert_eq!(e1.others(), others0, "lagged own alloc/free must not move others");
        assert_eq!(e1.guarantee(), 0, "lagged own alloc/free must not poison guarantee");
    }

    /// Preserved regression: wired unified GPU (Apple Silicon Metal) enforces
    /// both `recommendedMaxWorkingSetSize` and the kernel `wired` ceiling.
    #[test]
    fn wired_cap_bounds_unified_metal_budget_and_headroom() {
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let t0 = Instant::now();
        let mut sample = host_sample_at(t0, 32 * GIB, 24 * GIB, IN_STEP);
        sample.wired = Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::Set(20 * GIB),
            wire_count: 4 * GIB,
            at: t0,
        });
        let est = ledger.read(
            ledger.sampled(t0),
            Reading::unified_with_left(&sample, 24 * GIB, Some(22 * GIB)),
        );
        // Wired ceiling leaves at most 20 - 4 = 16 GiB for wired allocations.
        assert!(est.wired_limit().is_some());
        assert!(
            est.budget() <= 16 * GIB,
            "wired ceiling must cap budget to <= 16 GiB, got {}",
            est.budget()
        );
        assert!(
            est.bank_budget() <= est.budget(),
            "elastic bank budget must never exceed wired-capped budget"
        );
    }
}

//! Read-only views and immutable snapshots of one store's ledger:
//! [`StoreSnapshot`], [`OwnerReport`], [`Standing`], and query/reading methods
//! on [`Ledger`].
//!
//! Embedder policy runs purely over borrowed/cloned [`StoreSnapshot`]s
//! **outside** ledger locks, with zero client-maintained byte counters.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use seismic_topology::{ConstraintId, StoreIdentity};

use super::changes::{Changes, Keeping, Sampled};
use super::charges::Ledger;
use super::estimate::StoreEstimate;
use super::pressure::PressureWatch;
use super::state::{
    CacheReclaimer, EntryBehavior, EntryClass, EntryId, GuaranteeId, OwnerId, OwnerTag, PoolId,
    Reclaim, ReclaimClass, State, Value,
};
use super::supply::Reading;

/// What stands in a store that only a later reading can answer
/// ([`Ledger::standing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Held bytes exceed the store's budget, or the boundary recorded paging
    /// harm / active OS pressure.
    Shortage,
    /// A claim was refused since the latest reading and waits for freed memory
    /// or a subsequent reading.
    Wait,
    /// A growth step's observation window is open.
    Step,
    /// The boundary cap B stands until exogenous memory release lifts it.
    Deficit,
}

/// Immutable summary of one entry in a [`StoreSnapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntrySummary {
    pub id: EntryId,
    pub class: EntryClass,
    pub bytes: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
    pub reserved_floor: u64,
    pub value: Value,
    pub behavior: EntryBehavior,
    pub pool_draws: Vec<(PoolId, u64)>,
    /// Total bytes currently lent to this entry from guarantee entries.
    pub lent_bytes: u64,
    pub constraints: BTreeSet<ConstraintId>,
    pub has_backed_reclaimer: bool,
}

/// Immutable summary of one open granule pool in a [`StoreSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolSummary {
    pub pool_id: PoolId,
    pub entry_id: EntryId,
    pub block: NonZeroU64,
    pub allocated: u64,
    pub releasing: u64,
    pub held: u64,
    pub spare: u64,
    pub has_reclaimer: bool,
}

/// Per-tag byte breakdown inside an [`OwnerReport`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TagBytes {
    pub committed: u64,
    pub cache: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
}

/// Byte accounting report for one [`OwnerId`], derived directly from a
/// [`StoreSnapshot`] with zero client-maintained counters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerReport {
    pub owner: OwnerId,
    pub committed: u64,
    pub cache: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
    pub by_tag: BTreeMap<OwnerTag, TagBytes>,
    pub by_reclaim_class: BTreeMap<ReclaimClass, u64>,
    pub pools: BTreeMap<PoolId, PoolSummary>,
}

impl OwnerReport {
    pub fn empty(owner: OwnerId) -> Self {
        Self {
            owner,
            committed: 0,
            cache: 0,
            allocated: 0,
            wired: 0,
            releasing: 0,
            by_tag: BTreeMap::new(),
            by_reclaim_class: BTreeMap::new(),
            pools: BTreeMap::new(),
        }
    }

    pub fn held(&self) -> u64 {
        self.committed.saturating_add(self.cache)
    }
}

/// Immutable cloned snapshot of a store's authoritative state taken in one
/// lock acquisition so embedder policy runs completely outside ledger locks.
#[derive(Clone, Debug)]
pub struct StoreSnapshot {
    pub identity: StoreIdentity,
    pub estimate: Option<StoreEstimate>,
    pub holdings_generation: u64,
    pub byte_holdings_generation: u64,
    pub readings: u64,
    pub committed: u64,
    pub cache: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
    pub shed: u64,
    pub cache_by_class: BTreeMap<ReclaimClass, u64>,
    pub entries: Vec<EntrySummary>,
    pub pools: BTreeMap<PoolId, PoolSummary>,
    /// Live committed guarantee entries (`!pins_pool_blocks`) and their
    /// remaining unlent pool draws.
    pub guarantees: BTreeMap<GuaranteeId, (OwnerId, Vec<(PoolId, u64)>)>,
    /// Held bytes in this store per applicable [`ConstraintId`].
    pub constraint_held: BTreeMap<ConstraintId, u64>,
}

impl StoreSnapshot {
    pub(crate) fn capture(identity: &StoreIdentity, state: &State) -> Self {
        let mut entries = Vec::with_capacity(state.held.len());
        let mut guarantees = BTreeMap::new();
        for (&id, entry) in &state.held {
            let pool_draws = state.entry_pool_draws(id).to_vec();
            let constraints = state
                .entry_constraints(id)
                .cloned()
                .unwrap_or_default();
            let has_backed_reclaimer = matches!(
                state.reclaim.get(&id),
                Some(Reclaim::Backed(weak)) if weak.strong_count() > 0
            );
            if matches!(entry.class, EntryClass::Committed(_))
                && !entry.behavior.pins_pool_blocks
                && !pool_draws.is_empty()
            {
                guarantees.insert(
                    GuaranteeId::new(identity.clone(), id),
                    (entry.class.owner(), pool_draws.clone()),
                );
            }
            let lent_bytes = state
                .lent
                .get(&id)
                .map_or(0u64, |loans| loans.iter().fold(0u64, |acc, (_, _, b)| acc.saturating_add(*b)));
            entries.push(EntrySummary {
                id,
                class: entry.class,
                bytes: entry.bytes,
                allocated: entry.allocated,
                wired: entry.wired,
                releasing: entry.releasing,
                reserved_floor: entry.reserved_floor,
                value: entry.value,
                behavior: entry.behavior,
                pool_draws,
                lent_bytes,
                constraints,
                has_backed_reclaimer,
            });
        }
        let mut pools = BTreeMap::new();
        for (&pool_id, slot) in &state.pools {
            let Some(pool) = &slot.pool else {
                continue;
            };
            let pool_entry = state.held[&pool.entry];
            pools.insert(
                pool_id,
                PoolSummary {
                    pool_id,
                    entry_id: pool.entry,
                    block: pool.block,
                    allocated: pool_entry.allocated,
                    releasing: pool_entry.releasing,
                    held: slot.held,
                    spare: pool_entry.bytes,
                    has_reclaimer: pool.reclaimer.is_some(),
                },
            );
        }
        Self {
            identity: identity.clone(),
            estimate: state.estimate(),
            holdings_generation: state.holdings,
            byte_holdings_generation: state.byte_holdings,
            readings: state.readings,
            committed: state.committed,
            cache: state.cache,
            allocated: state.allocated,
            wired: state.wired,
            releasing: state.releasing,
            shed: state.releasing.saturating_sub(state.taken),
            cache_by_class: state.cache_by_class.clone(),
            entries,
            pools,
            guarantees,
            constraint_held: state.constraint_held.clone(),
        }
    }

    pub fn estimate(&self) -> Option<&StoreEstimate> {
        self.estimate.as_ref()
    }

    pub fn pool(&self, pool_id: PoolId) -> Option<&PoolSummary> {
        self.pools.get(&pool_id)
    }

    pub fn spare_of(&self, pool_id: PoolId) -> u64 {
        self.pools.get(&pool_id).map_or(0, |p| p.spare)
    }

    pub fn cache_of_class(&self, class: ReclaimClass) -> u64 {
        self.cache_by_class.get(&class).copied().unwrap_or(0)
    }

    /// Derive a complete [`OwnerReport`] for `owner` directly from this
    /// snapshot (zero client-maintained counters).
    pub fn owner_report(&self, owner: OwnerId) -> OwnerReport {
        let mut report = OwnerReport::empty(owner);
        for entry in &self.entries {
            if entry.class.owner() != owner {
                continue;
            }
            report.allocated = report.allocated.saturating_add(entry.allocated);
            report.wired = report.wired.saturating_add(entry.wired);
            report.releasing = report.releasing.saturating_add(entry.releasing);
            match entry.class {
                EntryClass::Committed(tag) => {
                    report.committed = report.committed.saturating_add(entry.bytes);
                    let bucket = report.by_tag.entry(tag).or_default();
                    bucket.committed = bucket.committed.saturating_add(entry.bytes);
                    bucket.allocated = bucket.allocated.saturating_add(entry.allocated);
                    bucket.wired = bucket.wired.saturating_add(entry.wired);
                    bucket.releasing = bucket.releasing.saturating_add(entry.releasing);
                }
                EntryClass::Cache(tag, reclaim_class) => {
                    report.cache = report.cache.saturating_add(entry.bytes);
                    let bucket = report.by_tag.entry(tag).or_default();
                    bucket.cache = bucket.cache.saturating_add(entry.bytes);
                    bucket.allocated = bucket.allocated.saturating_add(entry.allocated);
                    bucket.wired = bucket.wired.saturating_add(entry.wired);
                    bucket.releasing = bucket.releasing.saturating_add(entry.releasing);
                    *report.by_reclaim_class.entry(reclaim_class).or_default() += entry.bytes;
                }
                EntryClass::Pool(_) => {
                    report.cache = report.cache.saturating_add(entry.bytes);
                    *report
                        .by_reclaim_class
                        .entry(ReclaimClass::SPARE)
                        .or_default() += entry.bytes;
                }
            }
        }
        for (&pool_id, &summary) in &self.pools {
            if pool_id.owner == owner {
                report.pools.insert(pool_id, summary);
            }
        }
        report
    }

    /// Derive [`OwnerReport`]s for every owner currently present in this
    /// snapshot.
    pub fn all_owner_reports(&self) -> BTreeMap<OwnerId, OwnerReport> {
        let mut owners = std::collections::BTreeSet::new();
        for entry in &self.entries {
            owners.insert(entry.class.owner());
        }
        for pool_id in self.pools.keys() {
            owners.insert(pool_id.owner);
        }
        owners
            .into_iter()
            .map(|owner| (owner, self.owner_report(owner)))
            .collect()
    }

    /// Pure mirror of `State::releasable_bytes` operating on this snapshot
    /// outside ledger locks.
    pub fn releasable_bytes(&self, is_target: impl Fn(&EntrySummary) -> bool) -> u64 {
        super::state::compute_releasable_bytes(
            self.entries.iter().map(|entry| super::state::ReleasableEntry {
                class: entry.class,
                bytes: entry.bytes,
                draws: &entry.pool_draws,
                has_backed: entry.has_backed_reclaimer,
                pins_pool_blocks: entry.behavior.pins_pool_blocks,
                is_target: is_target(entry),
            }),
            |pool_id| {
                self.pools.get(&pool_id).map(|pool| super::state::ReleasablePoolInfo {
                    allocated: pool.allocated,
                    held: pool.held,
                    block: pool.block.get(),
                })
            },
        )
    }
}

impl Ledger {
    /// Run `change` as one owner-thread allocation change handed in its keep
    /// phase ([`Keeping`]).
    pub fn change<R>(&self, change: impl FnOnce(Keeping<'_>) -> R) -> R {
        self.store.changes.change(change)
    }

    /// The scope's allocation-change coordinator ([`Changes`]).
    pub fn changes(&self) -> &Arc<Changes> {
        self.store.changes()
    }

    /// Fold in `reading`, sampled at `at`, reading external grant footprints
    /// outside the store's state lock and rejecting out-of-order samples.
    pub fn read(&self, at: Sampled, reading: Reading) -> StoreEstimate {
        self.read_after(at, reading, false)
    }

    /// Like [`Self::read`], with `after_idle` marking the first unpressured
    /// reading after an unmonitored idle sleep.
    pub fn read_after(&self, at: Sampled, reading: Reading, after_idle: bool) -> StoreEstimate {
        let footprints = self.store.sample_footprints();
        let mut state = self.store.lock();
        if !state
            .folded
            .is_some_and(|latest| !latest.read.at.precedes(&at))
        {
            state.read(
                &self.store.identity,
                at,
                reading,
                self.store.pressure.take(),
                after_idle,
                &footprints,
            );
        }
        state.judged(&self.store.identity)
    }

    /// The store's estimate now.
    ///
    /// # Panics
    /// Before the store's first reading.
    pub fn estimate(&self) -> StoreEstimate {
        self.store.lock().judged(&self.store.identity)
    }

    /// The store's estimate now, or `None` before its first reading.
    pub fn try_estimate(&self) -> Option<StoreEstimate> {
        self.store.lock().estimate()
    }

    /// Capture an immutable [`StoreSnapshot`] in one lock acquisition so
    /// embedder policy runs completely outside ledger locks.
    pub fn snapshot(&self) -> StoreSnapshot {
        let state = self.store.lock();
        StoreSnapshot::capture(&self.store.identity, &state)
    }

    /// Derive an [`OwnerReport`] for `owner` directly from the store's live
    /// state.
    pub fn owner_report(&self, owner: OwnerId) -> OwnerReport {
        self.snapshot().owner_report(owner)
    }

    /// The store's estimate at `held`'s OS figures with every holding since
    /// counted (reads no OS figure).
    pub fn room_after(&self, held: &StoreEstimate) -> StoreEstimate {
        self.store.lock().estimate_at(held.read)
    }

    /// What stands in the store at its latest reading that only a later
    /// reading can answer; `None` before the first reading or when calm.
    pub fn standing(&self) -> Option<Standing> {
        let state = self.store.lock();
        let estimate = state.estimate()?;
        if estimate.over_budget() > 0
            || state.boundary.harmed().is_some()
            || state.boundary.pressed().is_some()
        {
            return Some(Standing::Shortage);
        }
        if state.waiting {
            return Some(Standing::Wait);
        }
        if state.boundary.step_open() {
            return Some(Standing::Step);
        }
        state.boundary.cap().is_some().then_some(Standing::Deficit)
    }

    /// Set or clear the authoritative byte limit for shared constraint `id` in
    /// this ledger's owning registry.
    pub fn set_constraint_limit(&self, id: ConstraintId, limit: Option<u64>) {
        self.registry.set_constraint_limit(id, limit);
    }

    /// Construct a [`super::registry::StoreGroupLedgers`] view over `stores`
    /// owned by this ledger's registry.
    pub fn group(
        &self,
        stores: impl IntoIterator<Item = StoreIdentity>,
    ) -> super::registry::StoreGroupLedgers {
        let mut coalesced = BTreeMap::new();
        for id in stores {
            coalesced
                .entry(id.clone())
                .or_insert_with(|| self.registry.ledger(id));
        }
        super::registry::StoreGroupLedgers {
            registry: self.registry.clone(),
            stores: coalesced,
        }
    }

    /// Number of OS pressure watch loss events observed on this store.
    pub fn pressure_lost(&self) -> u64 {
        self.store.pressure.lost()
    }

    /// Pure out-of-lock preview of `intent` against this store's current
    /// snapshot and owning registry's shared constraint snapshots.
    pub fn preview(&self, intent: &super::admission::AdmitIntent) -> super::admission::PreviewOutcome {
        let mut snapshots = BTreeMap::new();
        snapshots.insert(self.store.identity.clone(), self.snapshot());
        let constraints = self.registry.constraint_snapshots();
        super::admission::preview(&snapshots, &constraints, intent)
    }

    /// Watch OS memory pressure events on this store, keeping the physical
    /// `Arc<Store>` alive until the returned [`PressureWatch`] drops.
    pub fn watch_pressure(&self, wake: Arc<dyn Fn() + Send + Sync>) -> Option<PressureWatch> {
        self.store
            .pressure
            .watch(wake, Some(self.store.clone()))
    }

    /// Register `reclaimer` for `pool_id`'s open granule pool, owned for the
    /// pool's lifetime and stored as [`Reclaim::Backed`].
    pub fn register_pool_reclaimer(&self, pool_id: PoolId, reclaimer: Arc<dyn CacheReclaimer>) {
        let mut state = self.store.lock();
        if let Some(pool) = state.pool_mut(pool_id) {
            let entry = pool.entry;
            let weak = Arc::downgrade(&reclaimer);
            pool.reclaimer = Some(reclaimer);
            state.reclaim.insert(entry, Reclaim::Backed(weak));
        }
    }

    /// The store's generation: moves on every entry/value change and every
    /// reading.
    pub fn generation(&self) -> u64 {
        let state = self.store.lock();
        state.holdings + state.readings
    }

    /// Generation of what the process holds in the store.
    pub fn holdings_generation(&self) -> u64 {
        self.store.lock().holdings
    }

    /// Generation moving only when held/allocated bytes or attached process
    /// grants change (never on ranking-only `value` updates).
    pub fn byte_holdings_generation(&self) -> u64 {
        self.store.lock().byte_holdings
    }

    /// Readings folded into the store so far.
    pub fn readings(&self) -> u64 {
        self.store.lock().readings
    }

    /// Bytes the process currently wires in the store.
    pub fn wired(&self) -> u64 {
        self.store.lock().wired
    }

    /// Bytes the process has currently allocated in the store.
    pub fn allocated(&self) -> u64 {
        self.store.lock().allocated
    }

    /// Logical draw needed to cover a physical extension of an open pool.
    /// Spare bytes occupy existing blocks. The draw first absorbs that spare
    /// and then covers the added blocks. Conversely, claims already ahead
    /// of the allocation cover new blocks up to their unbacked balance.
    pub fn pool_growth_hold(&self, pool_id: PoolId, bytes: u64) -> u64 {
        let state = self.store.lock();
        let pool = state.pool(pool_id).expect("physical growth requires an open pool");
        let allocated = state.held[&pool.entry].allocated;
        state.spare_at(pool_id, allocated.checked_add(bytes).expect("pool allocation fits u64"))
    }

    /// Read-only check whether `bytes` fits in this store's room at `held`
    /// (if pinned) or at the store's latest folded reading.
    pub fn check_covers(
        &self,
        held: Option<&StoreEstimate>,
        bytes: u64,
    ) -> Result<(), super::admission::Short> {
        let estimate = match held {
            Some(h) => self.room_after(h),
            None => self.estimate(),
        };
        let room = estimate.room();
        if bytes <= room {
            Ok(())
        } else {
            Err(super::admission::Short {
                store: self.store.identity.clone(),
                constraint: None,
                required: bytes,
                over: bytes - room,
            })
        }
    }

    /// Poll this store's latest reading once for shortage evaluation: returns
    /// `None` if the store has no reading yet or the latest reading was already
    /// answered; otherwise latches `answered` for this reading and returns
    /// `(estimate, harmed_bytes, pressure_level, persistence_since)`.
    pub fn poll_shortage_reading(
        &self,
    ) -> Option<(
        StoreEstimate,
        Option<u64>,
        Option<crate::observation::PressureLevel>,
        Option<Sampled>,
    )> {
        let mut state = self.store.lock();
        let folded = state.folded?;
        if folded.answered == Some(folded.read.at) {
            return None;
        }
        let estimate = state.estimate_at(folded.read);
        let harmed = state.boundary.harmed();
        let pressed = state.boundary.pressed();
        if let Some(f) = state.folded.as_mut() {
            f.answered = Some(folded.read.at);
        }
        Some((estimate, harmed, pressed, state.persistence.since))
    }

    /// Update this store's shortage persistence across readings: records `at`
    /// when `active` is true (preserving the earliest active reading), or
    /// clears persistence when `active` is false.
    pub fn observe_shortage_persistence(&self, at: Sampled, active: bool) -> Option<Sampled> {
        let mut state = self.store.lock();
        state.persistence.since = if active {
            Some(state.persistence.since.unwrap_or(at))
        } else {
            None
        };
        state.persistence.since
    }

    /// Spare granules held by `pool_id` (`0` before it opens).
    pub fn spare_of(&self, pool_id: PoolId) -> u64 {
        self.store.lock().spare_of(pool_id)
    }

    /// Bytes currently releasing on `pool_id`'s granule pool entry.
    pub fn pool_releasing(&self, pool_id: PoolId) -> u64 {
        self.store.lock().pool_releasing(pool_id)
    }

    /// Reconcile any unreleasable residual `releasing` bytes on `pool_id`'s
    /// granule pool entry back into `allocated` and spare granules.
    pub fn reconcile_pool_releasing(&self, pool_id: PoolId) -> u64 {
        self.store.lock().reconcile_pool_releasing(pool_id)
    }

    /// Shortest measured interval between two readings across which others'
    /// memory moved.
    pub fn others_interval(&self) -> Option<Duration> {
        self.store.lock().others_interval
    }

    /// Deliver a synthetic OS pressure event in tests.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn pressure_event(&self) {
        self.store.pressure.event_now();
    }

    /// Stamp a test sample at `at` against this store's `Changes` epoch.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn sampled(&self, at: std::time::Instant) -> Sampled {
        Sampled::sampled_now(&self.store.changes, at)
    }
}

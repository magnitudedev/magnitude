//! A bank's cache on its stores' ledgers: at most ONE unified [`Cached`] entry
//! per [`BankHolding`] (`Experts`, `Host`, `Table`), holding everything the
//! holding backs above its floor.
//!
//! Slots lie in granules of the store's pool, whose entry the backend charges
//! each block once (`memory::ledger::Ledger::pool_block`): each [`Cached`]
//! entry holds logical granules and allocates none directly. A growth merges
//! its backing grant straight into the holding's single [`Cached`] entry (with
//! its installed synchronous [`CacheReclaimer`] active immediately), and
//! [`BankCache::fit`] trims it in place to the exact slots left after any
//! shrink, stop, or partial growth.

use crate::domain::BankHolding;
use crate::memory::ledger::{CacheKind, CacheReclaimer, Cached, Changes, Claim, DeviceLedgers, Ledger, Reclaim, Value};
use crate::planning::BankTier;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) struct BankCache {
    /// At most ONE unified [`Cached`] entry per [`BankHolding`].
    held: Mutex<BTreeMap<BankHolding, Cached>>,
    /// What its expert/host slots are worth per byte, as the domain last
    /// valued them ([`Self::value`]): applied to existing and future entries.
    value: Mutex<Value>,
    /// Synchronous reclaimers for each tier's bank cache entries, owned here
    /// (each holding only a weak reference to `ExpertBank`, so no cycle).
    reclaimers: Mutex<[Option<Arc<dyn CacheReclaimer>>; 2]>,
    /// Synchronous reclaimers for each held auxiliary table (`BankHolding::Table`),
    /// indexed by table index (weak refs only, so no cycle).
    table_reclaimers: Mutex<Vec<Option<Arc<dyn CacheReclaimer>>>>,
    /// Whether the host tier's open backing was registered via [`Self::open_host`].
    host_opened: AtomicBool,
    /// Per-tier ledger handles attached when the bank is served or settled,
    /// used to reconcile unreturnable residual `PoolClass::Records(rank)`
    /// `releasing` bytes after shrinks return every whole empty pool block.
    ledgers: Mutex<[Option<Ledger>; 2]>,
    /// The changes of the ledgers' scope it holds its cache in, from the
    /// bank's open: every memory change of the bank is recorded under this scope.
    changes: Arc<Changes>,
}

/// Its last holder may be a resize's or release's work on a thread of its own,
/// which outlives the bank: drop its cache entries inside a background change
/// so strict ledger scopes never observe an untracked drop.
impl Drop for BankCache {
    fn drop(&mut self) {
        let held = std::mem::take(self.held.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner));
        self.changes.clone().back(|_| drop(held));
    }
}

impl BankCache {
    fn tier_of(holding: BankHolding) -> Option<BankTier> {
        match holding {
            BankHolding::Experts => Some(BankTier::Bank),
            BankHolding::Host => Some(BankTier::Host),
            BankHolding::Table { .. } => None,
        }
    }

    /// The [`CacheKind`] representing `holding` in the single ordered reclaim
    /// priority (`Spare < GraphSlots < Table < Bank < Prefix < Drafter < Vision`).
    pub(crate) fn cache_kind(holding: BankHolding) -> CacheKind {
        match holding {
            BankHolding::Experts | BankHolding::Host => CacheKind::Bank,
            BankHolding::Table { .. } => CacheKind::Table,
        }
    }

    /// A bank's cache on the ledgers of `changes`' scope, holding nothing.
    pub(crate) fn new(changes: Arc<Changes>) -> Self {
        Self {
            held: Mutex::default(),
            value: Mutex::new(Value::NONE),
            reclaimers: Mutex::new([None, None]),
            table_reclaimers: Mutex::default(),
            host_opened: AtomicBool::new(false),
            ledgers: Mutex::new([None, None]),
            changes,
        }
    }

    /// Attach `ledgers` for reconciling unreturnable residual
    /// `PoolClass::Records(rank)` `releasing` bytes after shrink returns.
    pub(crate) fn attach_ledgers(&self, ledgers: &DeviceLedgers) {
        let mut guard = self.ledgers.lock().expect("bank ledgers");
        guard[BankTier::Bank.index()] = Some(ledgers.of(BankTier::Bank).clone());
        guard[BankTier::Host.index()] = Some(ledgers.of(BankTier::Host).clone());
    }

    /// Reconcile any unreturnable residual `releasing` bytes on `tier`'s
    /// `PoolClass::Records(rank)` entry back into `allocated` (`own_spare`)
    /// once all whole empty blocks have returned and no async release is in
    /// flight, so `self.releasing` / `shed` / `active_shrink` never leak.
    pub(crate) fn reconcile_records_releasing(&self, tier: BankTier) {
        let ledger = self.ledgers.lock().expect("bank ledgers")[tier.index()].clone();
        if let Some(ledger) = ledger {
            ledger.reconcile_pool_releasing(ledger.records_class());
        }
    }

    /// Install `reclaimer` for `tier` before any cache entry of `tier` is
    /// created, so every `Bank` cache entry carries its [`Reclaim::Backed`]
    /// reclaimer from creation.
    pub(crate) fn set_reclaimer(&self, tier: BankTier, reclaimer: Arc<dyn CacheReclaimer>) {
        self.reclaimers.lock().expect("bank reclaimers")[tier.index()] = Some(reclaimer);
    }

    /// Install `reclaimer` for stored table `table` (`BankHolding::Table`) so
    /// synchronous admission reclaim can shrink lower-priority `CacheKind::Table`
    /// entries before evicting resident routed experts (`CacheKind::Bank`).
    pub(crate) fn set_table_reclaimer(&self, table: usize, reclaimer: Arc<dyn CacheReclaimer>) {
        let mut reclaimers = self.table_reclaimers.lock().expect("table reclaimers");
        if reclaimers.len() <= table {
            reclaimers.resize_with(table + 1, || None);
        }
        reclaimers[table] = Some(reclaimer);
    }

    /// The [`Reclaim`] policy for a cache entry of `holding`: `Reclaim::Backed`
    /// with the tier's installed reclaimer for `Experts`/`Host`, and the
    /// table's installed reclaimer for `Table` (falling back to `Unbacked` in
    /// unit tests without tables).
    pub(crate) fn reclaim_for(&self, holding: BankHolding) -> Reclaim {
        match holding {
            BankHolding::Experts | BankHolding::Host => {
                let tier = Self::tier_of(holding).expect("Experts/Host have a BankTier");
                let guard = self.reclaimers.lock().expect("bank reclaimers");
                let reclaimer = guard[tier.index()]
                    .as_ref()
                    .unwrap_or_else(|| panic!("invariant violated: {tier:?} bank cache created before its reclaimer was installed"));
                Reclaim::Backed(Arc::downgrade(reclaimer))
            }
            BankHolding::Table { table } => {
                let guard = self.table_reclaimers.lock().expect("table reclaimers");
                match guard.get(table).and_then(Option::as_ref) {
                    Some(reclaimer) => Reclaim::Backed(Arc::downgrade(reclaimer)),
                    None => Reclaim::Unbacked,
                }
            }
        }
    }

    /// Turn a host tier's open backing claim (`host`) into [`CacheKind::Bank`]
    /// with its installed host reclaimer immediately so host admissions can
    /// reclaim it even while `back_host` is still running.
    ///
    /// # Panics
    /// Where a host tier has no backing's claim, a claim has no host tier, or
    /// the host tier's backing is opened more than once.
    pub(crate) fn open_host(&self, host_slots: u64, host: Option<Claim>) {
        match (host_slots > 0, host) {
            (true, Some(claim)) => {
                assert!(
                    !self.host_opened.swap(true, Ordering::AcqRel),
                    "invariant violated: a host tier's backing opened twice"
                );
                let reclaim = self.reclaim_for(BankHolding::Host);
                let cached = self.changes.back(|_| claim.into_backed_cache(CacheKind::Bank, reclaim));
                self.hold(BankHolding::Host, cached);
            }
            (false, None) => {}
            (true, None) => panic!("invariant violated: a host tier opened without its backing's claim"),
            (false, Some(_)) => panic!("invariant violated: a host tier's backing claimed for a bank without one"),
        }
    }

    /// Whether the host tier's open backing has been registered via [`Self::open_host`].
    pub(crate) fn host_opened(&self) -> bool {
        self.host_opened.load(Ordering::Acquire)
    }

    /// The cache as a served bank takes it on `ledgers`: of the scope it
    /// opened on, with its host tier's open backing registered if and only if
    /// `host_slots > 0`.
    ///
    /// # Panics
    /// Where either does not hold.
    pub(crate) fn served_on(&self, ledgers: &DeviceLedgers, host_slots: u64) {
        assert!(
            Arc::ptr_eq(&self.changes, ledgers.changes()),
            "invariant violated: a bank served on ledgers of another scope than it opened on"
        );
        let host_opened = self.host_opened.load(Ordering::Acquire);
        if host_slots > 0 {
            assert!(host_opened, "invariant violated: a host tier served without its backing opened");
        } else {
            assert!(!host_opened, "invariant violated: a bank without host slots served with a host backing opened");
        }
        self.attach_ledgers(ledgers);
    }

    /// The changes of the scope it holds its cache in.
    pub(crate) fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    /// Fold `cache` into `holding`'s single [`Cached`] entry on the ledger (or
    /// drop it immediately if 0 bytes), preserving `self.value` for expert and
    /// host tiers.
    pub(crate) fn hold(&self, holding: BankHolding, cache: Cached) {
        if cache.bytes() == 0 {
            self.changes.back(|_| drop(cache));
            return;
        }
        let value = *self.value.lock().expect("bank cache value");
        let mut held = self.held.lock().expect("bank cache");
        if let Some(existing) = held.get_mut(&holding) {
            if existing.bytes() == 0 {
                if Self::tier_of(holding).is_some() {
                    cache.value(value);
                }
                let old = std::mem::replace(existing, cache);
                drop(held);
                self.changes.back(|_| drop(old));
                return;
            }
            // Merge under `changes.back` so dropping the emptied source entry
            // is recorded inside a change.
            self.changes.back(|_| existing.merge_from(cache));
            if Self::tier_of(holding).is_some() {
                existing.value(value);
            }
        } else {
            if Self::tier_of(holding).is_some() {
                cache.value(value);
            }
            held.insert(holding, cache);
        }
    }

    /// Value its expert/host slots at `value` per byte (`memory::ledger::Cached::value`).
    /// Auxiliary tables (`CacheKind::Table`) stay at `Value::NONE` so they
    /// always reclaim before resident routed experts.
    pub(crate) fn value(&self, value: Value) {
        *self.value.lock().expect("bank cache value") = value;
        let held = self.held.lock().expect("bank cache");
        for (holding, cached) in held.iter() {
            if Self::tier_of(*holding).is_some() && cached.bytes() > 0 {
                cached.value(value);
            }
        }
    }

    /// Reserve the precise increase in whole-block charge before waking
    /// the resize worker. Joining free granules in an already owned block
    /// does not need a new ledger entry or a reclaim attempt.
    pub(super) fn admit_growth(&self, ledger: &Ledger, tier: BankTier, holding: BankHolding, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let Ok(claim) = ledger.change(|keeping| match tier {
            BankTier::Host => ledger.backing_pinned(&keeping.claims(), bytes),
            BankTier::Bank => ledger.backing(&keeping.claims(), ledger.records_class(), bytes),
        }) else {
            return false;
        };
        self.grow(holding, claim);
        true
    }

    /// Turn a growth backing `claim` (`Ledger::backing` / `backing_pinned`)
    /// into [`CacheKind::Bank`] / [`CacheKind::Table`] with its installed
    /// [`Reclaim::Backed`] reclaimer and merge it straight into `holding`'s
    /// single [`Cached`] entry so synchronous admission reclaim can reclaim
    /// running growths immediately without waiting for `advance()`.
    pub(crate) fn grow(&self, holding: BankHolding, claim: Claim) {
        let reclaim = self.reclaim_for(holding);
        let kind = Self::cache_kind(holding);
        let cached = self.changes.back(|_| claim.into_backed_cache(kind, reclaim));
        self.hold(holding, cached);
    }

    /// Trim `holding`'s single [`Cached`] entry in place to hold at most
    /// `above` bytes (the exact charge of slots currently backed above floor),
    /// removing and dropping the entry once it reaches 0 bytes.
    pub(crate) fn fit(&self, holding: BankHolding, above: u64) {
        let dropped = {
            let mut held = self.held.lock().expect("bank cache");
            if above == 0 {
                held.remove(&holding)
            } else if let Some(cached) = held.get_mut(&holding) {
                if cached.bytes() == 0 {
                    held.remove(&holding)
                } else {
                    cached.shrink_to(above);
                    None
                }
            } else {
                None
            }
        };
        if let Some(dropped) = dropped {
            self.changes.back(|_| drop(dropped));
        }
    }

    /// Live cache bytes currently held on the ledger for `holding`.
    pub(crate) fn bytes(&self, holding: BankHolding) -> u64 {
        self.held
            .lock()
            .expect("bank cache")
            .get(&holding)
            .map_or(0, Cached::bytes)
    }

    /// Bytes by which `holding`'s backed slots above floor (`above`) exceed its
    /// live ledger cache entry (e.g. after an `InFlight` shortage relief or
    /// unconditional driver overshoot logically yielded bytes from the entry).
    /// Derived directly from the single ledger entry — zero shadow
    /// `owed`/`shortage_shed` bookkeeping.
    pub(crate) fn deficit(&self, holding: BankHolding, above: u64) -> u64 {
        above.saturating_sub(self.bytes(holding))
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.held.lock().expect("bank cache").len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::fixtures::NO_LAG;
    use crate::memory::ledger::{DeviceLedgers, Ledger, Ledgers, LoadShape};
    use crate::memory::supply::Reading;

    const GB: u64 = 1 << 30;

    /// Host RAM's ledger in a scope of its own, read with 64 GB free, its
    /// pool open with blocks of 1 GB.
    fn ledger() -> (Ledgers, Ledger, std::sync::Arc<dyn seismic::memory::Entry>) {
        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(LoadShape { stores: Vec::new() }));
        let at = std::time::Instant::now();
        ledger.read(ledger.sampled(at), Reading::device(64 * GB, 64 * GB, NO_LAG));
        let pool = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(GB).expect("a block")).blocks;
        (scope, ledger, pool)
    }

    /// A bank's cache whose last holder is a release's work on its own
    /// thread, after the owner let go of the bank: what it holds is let go
    /// there as a change, under the process's rule, and the ledger records
    /// it: its granules are the pool's spare, allocated still until the
    /// pool returns its blocks.
    #[test]
    fn a_cache_last_held_off_the_owners_thread_lets_go_in_a_change() {
        let scope = Ledgers::strict();
        let _owner = scope.changes().own();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(LoadShape { stores: Vec::new() }));
        ledger.read(ledger.sampled(std::time::Instant::now()), Reading::device(64 * GB, 64 * GB, NO_LAG));
        let cache = Arc::new(BankCache::new(scope.changes().clone()));
        let pool = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(GB).expect("a block")).blocks;
        let piece = ledger.cached(CacheKind::Bank, 8 * GB).expect("room");
        cache.hold(BankHolding::Experts, piece);
        let release = crate::storage_thread::Releases::start().expect("a release thread");
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let held = cache.clone();
        let done = release.run(crate::CompletionWake::new(|| {}), move || {
            wait.recv().expect("the owner lets go first");
            drop(held);
        });
        scope.changes().change(|_| drop(cache));
        go.send(()).expect("the release waits");
        drop(release);
        assert!(done.lock().expect("the release's outcome").is_some(), "the release let go of the cache");
        let estimate = ledger.estimate();
        assert_eq!(estimate.cache_of(CacheKind::Bank), 0, "and the ledger recorded it");
        assert_eq!((estimate.cache_of(CacheKind::Spare), estimate.allocated()), (8 * GB, 8 * GB), "its granules spare in the pool");
        scope.changes().change(|_| drop(pool));
        assert_eq!(ledger.estimate().allocated(), 0, "the pool's close freed its granules");
    }

    /// The ledgers of `device`, the CPU's, in `scope`, read with all their
    /// room free.
    fn device_ledgers(scope: &Ledgers) -> DeviceLedgers {
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).expect("the CPU backend opens");
        DeviceLedgers::open_in(scope, &device, std::sync::Arc::new(LoadShape { stores: Vec::new() })).read_scripted(Reading::device(64 * GB, 64 * GB, NO_LAG)).0
    }

    struct NoopReclaimer;
    impl CacheReclaimer for NoopReclaimer {
        fn reclaim(
            &self,
            _need: u64,
            _boundary: crate::memory::ledger::ReliefBoundary,
        ) -> Result<crate::memory::ledger::ReclaimOutcome, crate::memory::ledger::ReclaimError> {
            Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
        }
    }

    fn cache_with_reclaimers(changes: Arc<Changes>) -> BankCache {
        let cache = BankCache::new(changes);
        cache.set_reclaimer(BankTier::Bank, Arc::new(NoopReclaimer));
        cache.set_reclaimer(BankTier::Host, Arc::new(NoopReclaimer));
        cache
    }

    /// A bank opens, then is served: its host tier's backing claim, held
    /// from the open as `CacheKind::Bank`, is found on the ledgers of the
    /// scope it opened on.
    #[test]
    fn a_bank_served_after_its_open_finds_its_host_backing() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let claim = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(claim));
        cache.served_on(&ledgers, 4);
        assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Bank), 8 * GB);
    }

    /// An expert growth merges straight into its single `Cached` entry beside
    /// the host tier's backing, and `fit` trims it back cleanly on stop.
    #[test]
    fn an_expert_growth_runs_beside_the_host_backing() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let backing = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(backing));
        let ledger = ledgers.of(BankTier::Bank);
        assert!(cache.admit_growth(ledger, BankTier::Bank, BankHolding::Experts, 0));
        assert!(!cache.held.lock().unwrap().contains_key(&BankHolding::Experts));
        assert!(cache.admit_growth(ledger, BankTier::Bank, BankHolding::Experts, GB));
        assert!(cache.admit_growth(ledger, BankTier::Bank, BankHolding::Experts, 0));
        assert_eq!(cache.bytes(BankHolding::Experts), GB);
        cache.fit(BankHolding::Experts, 0);
        assert_eq!(cache.bytes(BankHolding::Experts), 0);
        assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Bank), 8 * GB);
    }

    #[test]
    #[should_panic(expected = "a bank served on ledgers of another scope")]
    fn a_bank_served_on_another_scopes_ledgers_panics() {
        let (opened, served) = (Ledgers::new(), Ledgers::new());
        let cache = cache_with_reclaimers(opened.changes().clone());
        cache.open_host(0, None);
        cache.served_on(&device_ledgers(&served), 0);
    }

    #[test]
    #[should_panic(expected = "a host tier opened without its backing's claim")]
    fn host_slots_without_a_claim_panic() {
        let scope = Ledgers::new();
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, None);
    }

    /// Multiple growths for the same holding merge into ONE unified `Cached`
    /// entry on the ledger (zero Vec fragmentation) and `fit` trims in place.
    #[test]
    fn repeated_growths_merge_into_single_unified_cached_entry() {
        let (scope, ledger, pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;

        for i in 1..=5u64 {
            let claim = ledger
                .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, GB))
                .expect("room");
            ledger
                .change(|_| {
                    let entry = &pool;
                    entry.take(&entry.change(), GB, seismic::memory::Wiring::Pageable)
                })
                .expect("pool backs slot");
            cache.grow(holding, claim);
            assert_eq!(cache.entry_count(), 1, "holding must own at most one unified Cached entry");
            let bank_entries = ledger
                .entries()
                .into_iter()
                .filter(|e| e.holding == crate::memory::ledger::Holding::Cache(CacheKind::Bank))
                .count();
            assert_eq!(bank_entries, 1, "ledger must hold exactly one CacheKind::Bank entry after growth #{i}");
            assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), i * GB);
        }

        // Partial shrink trims the single entry in place; shrinking to 0 drops it.
        cache.fit(holding, 2 * GB);
        assert_eq!(cache.entry_count(), 1);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 2 * GB);

        cache.fit(holding, 0);
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 0);
    }

    /// A partial growth that backed fewer slots than planned holds no phantom
    /// `CacheKind::Bank` bytes once fitted to the slots actually backed.
    #[test]
    fn partial_growth_fitted_holds_no_phantom_cache() {
        let (scope, ledger, pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;
        let claim = ledger
            .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 4 * GB))
            .expect("room");
        ledger
            .change(|_| {
                let entry = &pool;
                entry.take(&entry.change(), 2 * GB, seismic::memory::Wiring::Pageable)
            })
            .expect("pool backs 2 GB");
        cache.grow(holding, claim);
        cache.fit(holding, 2 * GB);
        let estimate = ledger.estimate();
        assert_eq!(estimate.cache_of(CacheKind::Bank), 2 * GB, "no phantom bank cache past backed slots");
        assert_eq!(estimate.allocated(), 2 * GB);
    }

    /// 0-byte `Cached` entries are never retained in `BankCache::held`.
    #[test]
    fn zero_byte_entries_are_not_retained() {
        let (scope, ledger, _pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;
        for _ in 0..50 {
            let piece = ledger.cached(CacheKind::Bank, GB).expect("room");
            cache.hold(holding, piece);
            cache.fit(holding, 0);
        }
        assert_eq!(cache.entry_count(), 0, "fit to 0 removes entry");

        let empty = ledger.cached(CacheKind::Bank, 0).expect("zero bytes");
        cache.hold(holding, empty);
        assert_eq!(cache.entry_count(), 0, "0-byte hold is not retained");
    }

    /// A host tier whose first slots cost 0 bytes beyond its floor's landing
    /// reserve opens with a 0-byte backing claim and serves cleanly.
    #[test]
    fn a_host_tier_with_zero_byte_backing_serves_cleanly() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let claim = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 0)).expect("zero bytes");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(claim));
        assert_eq!(cache.entry_count(), 0, "0-byte host backing is not retained in held");
        cache.served_on(&ledgers, 4);
        assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Bank), 0);
    }

    /// A host tier whose open backing is synchronously reclaimed down to floor
    /// before `ServedBank::new` runs still serves cleanly.
    #[test]
    fn a_host_tier_reclaimed_to_floor_before_serving_serves_cleanly() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let claim = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(claim));
        cache.fit(BankHolding::Host, 0);
        assert_eq!(cache.entry_count(), 0, "reclaim to floor empties held");
        cache.served_on(&ledgers, 4);
        assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Bank), 0);
    }

    #[test]
    #[should_panic(expected = "a host tier served without its backing opened")]
    fn a_host_tier_served_without_opening_panics() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(0, None);
        cache.served_on(&ledgers, 4);
    }

    #[test]
    #[should_panic(expected = "a host tier's backing opened twice")]
    fn a_host_tier_opened_twice_panics() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let first = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 0)).expect("zero bytes");
        let second = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 0)).expect("zero bytes");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(first));
        cache.open_host(4, Some(second));
    }

    /// Deferring `open_host` until `begin_host_backing` (after `bind_head`
    /// releases `head_upload_peak_bytes`) guarantees unbacked elastic host
    /// slots never starve a startup `HostRam` upload claim.
    #[test]
    fn deferred_host_backing_leaves_head_upload_unstarved() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let host = ledgers.host();
        let cache = cache_with_reclaimers(scope.changes().clone());
        assert!(!cache.host_opened(), "deferred host tier starts unopened");
        cache.served_on(&ledgers, 0);

        let head_upload_peak = 472 * 1024 * 1024u64;
        let upload = host
            .change(|keeping| {
                host.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Upload, head_upload_peak)
            })
            .expect("head upload fits HostRam without competing unbacked host-slot claim");
        drop(upload);

        let backing_bytes = 512 * 1024 * 1024u64;
        let claim = host
            .change(|keeping| host.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, backing_bytes))
            .expect("host backing fits after head upload release");
        cache.open_host(8, Some(claim));
        assert!(cache.host_opened());
        cache.served_on(&ledgers, 8);
        assert_eq!(host.estimate().cache_of(CacheKind::Bank), backing_bytes);
    }
}

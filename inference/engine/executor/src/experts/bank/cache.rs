//! A bank's cache on its stores' ledgers: what its holdings hold above
//! their floors, in the pieces its growths took, each running growth's apart
//! as a claim of its holding, until an advance reports what it grew (an
//! expert growth runs beside the host tier's backing, so two can run). Its slots lie in
//! granules of the store's pool, whose entry the backend charges each block
//! once (`memory::ledger::Ledger::pool_block`): the pieces hold granules and
//! allocate none, a yield lowers what they hold at once, and a shrink cuts
//! them to the slots left ([`BankCache::fit`]). The one bookkeeping every
//! bank keeps of it, the served bank's and a test's alike.

use crate::domain::{BankHolding, BankResized};
use crate::memory::ledger::{CacheKind, CacheReclaimer, Cached, Changes, Claim, DeviceLedgers, Reclaim, Value};
use crate::planning::BankTier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) struct BankCache {
    held: Mutex<Vec<(BankHolding, Cached)>>,
    /// What its slots are worth per byte, as the domain last valued them
    /// ([`Self::value`]): every piece holds it, a piece held later too.
    value: Mutex<Value>,
    /// The running growths, at most one per holding.
    growing: Mutex<Vec<Growing>>,
    /// What each holding owes claims that took its cache ([`Self::owed`]).
    owed: Mutex<Vec<(BankHolding, u64)>>,
    /// Synchronous reclaimers for each tier's bank cache entries, owned here
    /// (each holding only a weak reference to `ExpertBank`, so no cycle).
    reclaimers: Mutex<[Option<Arc<dyn CacheReclaimer>>; 2]>,
    /// Synchronous reclaimers for each held auxiliary table (`BankHolding::Table`),
    /// indexed by table index (weak refs only, so no cycle).
    table_reclaimers: Mutex<Vec<Option<Arc<dyn CacheReclaimer>>>>,
    /// Whether the host tier's open backing was registered via [`Self::open_host`].
    /// Tracked independently of `held`, because a 0-byte backing (when the first
    /// host slots fit within the floor's landing reserve) is pruned immediately
    /// on `hold`, and synchronous admission reclaim can shrink a host tier to
    /// its floor before [`Self::served_on`] runs.
    host_opened: AtomicBool,
    /// The changes of the ledgers' scope it holds its cache in, from the
    /// bank's open: every memory change of the bank, the load's own
    /// backing too, is one change with its record ([`Changes::change`]).
    changes: Arc<Changes>,
}

/// Its last holder may be a resize's or release's work on a thread of its
/// own, which outlives the bank (a domain torn down with a shrink's release
/// in flight): what it holds is let go as a change of its own there, joined
/// to the one its thread has under way, the owner's teardown or the step
/// that ends the release.
impl Drop for BankCache {
    fn drop(&mut self) {
        let held = std::mem::take(self.held.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner));
        let growing = std::mem::take(self.growing.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner));
        self.changes.clone().back(|_| drop((held, growing)));
    }
}

/// How a running growth's backing is held in the ledger until [`BankCache::settle`].
enum GrowingBacking {
    /// Held as `CacheKind::Bank` with its installed `Reclaim::Backed` reclaimer
    /// from the moment growth begins so admissions (`GroupClass`, `State`,
    /// `Measurement`) can synchronously reclaim running bank growths.
    Cached(Cached),
    /// Stored tables resize synchronously on the domain thread (`Reclaim::Deferred`).
    Claim(Claim),
}

impl GrowingBacking {
    fn bytes(&self) -> u64 {
        match self {
            Self::Cached(cached) => cached.bytes(),
            Self::Claim(claim) => claim.bytes(),
        }
    }

    fn take_claimed(&self) -> u64 {
        match self {
            Self::Cached(cached) => cached.take_claimed(),
            Self::Claim(_) => 0,
        }
    }
}

/// A running growth: its holding and its backing (`Ledger::backing`), which
/// holds its slots' granules as the pool backs them.
struct Growing {
    holding: BankHolding,
    backing: GrowingBacking,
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
            growing: Mutex::default(),
            owed: Mutex::default(),
            reclaimers: Mutex::new([None, None]),
            table_reclaimers: Mutex::default(),
            host_opened: AtomicBool::new(false),
            changes,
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
    /// table's installed reclaimer for `Table` (falling back to `Deferred` in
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
        assert!(Arc::ptr_eq(&self.changes, ledgers.changes()), "invariant violated: a bank served on ledgers of another scope than it opened on");
        let host_opened = self.host_opened.load(Ordering::Acquire);
        if host_slots > 0 {
            assert!(host_opened, "invariant violated: a host tier served without its backing opened");
        } else {
            assert!(!host_opened, "invariant violated: a bank without host slots served with a host backing opened");
        }
    }

    /// The changes of the scope it holds its cache in.
    pub(crate) fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    /// Remove 0-byte entries from `held`, harvesting any uncollected `claimed`
    /// bytes into `self.owed` before returning them to be dropped outside the
    /// lock. Keeps one 0-byte anchor per holding while `self.owed` is non-zero
    /// so [`Self::restore_owed`] can re-admit freed room even if 100% of a
    /// holding's cache was transiently yielded.
    fn prune_empty(&self, held: &mut Vec<(BankHolding, Cached)>) -> Vec<Cached> {
        let mut pruned = Vec::new();
        let mut anchored: Vec<BankHolding> = Vec::new();
        let mut i = 0;
        while i < held.len() {
            if held[i].1.bytes() == 0 {
                let holding = held[i].0;
                let claimed = held[i].1.take_claimed();
                let owes = {
                    let mut owed = self.owed.lock().expect("bank owed");
                    if claimed > 0 {
                        match owed.iter_mut().find(|(of, _)| *of == holding) {
                            Some((_, owes)) => *owes += claimed,
                            None => owed.push((holding, claimed)),
                        }
                    }
                    owed.iter().find(|(of, _)| *of == holding).map_or(0, |(_, owes)| *owes)
                };
                let has_other = held.iter().enumerate().any(|(j, (of, c))| j != i && *of == holding && c.bytes() > 0);
                if owes > 0 && !has_other && !anchored.contains(&holding) {
                    anchored.push(holding);
                    i += 1;
                } else {
                    let (_, cached) = held.remove(i);
                    pruned.push(cached);
                }
            } else {
                i += 1;
            }
        }
        pruned
    }

    fn drop_pruned(&self, pruned: Vec<Cached>) {
        if !pruned.is_empty() {
            self.changes.back(|_| drop(pruned));
        }
    }

    /// `cache` held for `holding` from now: what it holds above its floor.
    pub(crate) fn hold(&self, holding: BankHolding, cache: Cached) {
        let value = *self.value.lock().expect("bank cache value");
        let pruned = {
            let mut held = self.held.lock().expect("bank cache");
            let mut pruned = self.prune_empty(&mut held);
            if cache.bytes() == 0 {
                let claimed = cache.take_claimed();
                if claimed > 0 {
                    let mut owed = self.owed.lock().expect("bank owed");
                    match owed.iter_mut().find(|(of, _)| *of == holding) {
                        Some((_, owes)) => *owes += claimed,
                        None => owed.push((holding, claimed)),
                    }
                }
                pruned.push(cache);
            } else {
                if Self::tier_of(holding).is_some() {
                    cache.value(value);
                }
                held.push((holding, cache));
            }
            pruned
        };
        self.drop_pruned(pruned);
    }

    /// Value its expert/host slots at `value` per byte (`memory::ledger::Cached::value`):
    /// the order the ledger takes cache in. Auxiliary tables (`CacheKind::Table`)
    /// stay at `Value::NONE` so they always reclaim before resident routed experts.
    pub(crate) fn value(&self, value: Value) {
        *self.value.lock().expect("bank cache value") = value;
        let pruned = {
            let mut held = self.held.lock().expect("bank cache");
            let pruned = self.prune_empty(&mut held);
            held.iter()
                .filter(|(holding, _)| Self::tier_of(*holding).is_some())
                .for_each(|(_, cached)| cached.value(value));
            pruned
        };
        for running in self.growing.lock().expect("bank growth").iter() {
            if let GrowingBacking::Cached(cached) = &running.backing {
                cached.value(value);
            }
        }
        self.drop_pruned(pruned);
    }

    /// `claim` (`Ledger::backing`) taken for a growth of `holding`: it
    /// holds the granules the pool backs for its slots, until an advance
    /// reports what it grew ([`Self::settle`]). For backed bank/host tiers,
    /// `claim` is immediately turned into `CacheKind::Bank` with its installed
    /// `Reclaim::Backed` reclaimer so admissions (`GroupClass`, `State`,
    /// `Measurement`) can synchronously reclaim a running growth without
    /// waiting for `advance()`.
    pub(crate) fn grow(&self, holding: BankHolding, claim: Claim) {
        let backing = match Self::tier_of(holding) {
            Some(_) => {
                let reclaim = self.reclaim_for(holding);
                let cached = self.changes.back(|_| claim.into_backed_cache(CacheKind::Bank, reclaim));
                let value = *self.value.lock().expect("bank cache value");
                cached.value(value);
                GrowingBacking::Cached(cached)
            }
            None => GrowingBacking::Claim(claim),
        };
        let mut growing = self.growing.lock().expect("bank growth");
        assert!(growing.iter().all(|running| running.holding != holding), "invariant violated: a growth of {holding:?} began beside another of it");
        growing.push(Growing { holding, backing });
    }

    /// `holding`'s growth, where one runs, taken: its claim.
    fn take(&self, holding: BankHolding) -> Option<Growing> {
        let mut growing = self.growing.lock().expect("bank growth");
        growing.iter().position(|running| running.holding == holding).map(|at| growing.swap_remove(at))
    }

    /// The growth of `holding` held for did not begin: its claim is let go,
    /// nothing of it backed.
    pub(crate) fn abandon(&self, holding: BankHolding) {
        let growing = self.take(holding);
        self.changes.back(|_| drop(growing));
    }

    /// Whether a growth of `holding` runs.
    pub(crate) fn growing(&self, holding: BankHolding) -> bool {
        self.growing.lock().expect("bank growth").iter().any(|running| running.holding == holding)
    }

    /// What `holding`, holding `above` bytes of slots above its floor,
    /// owes claims of the process: what they took of its pieces in process
    /// (`Cached::take_claimed`), which they allocate only once its slots
    /// free it, at most what its slots hold past its cache (its pieces and
    /// its running growth's claim), so none once a shrink paid it. Its
    /// target sheds it whatever the room's threshold says
    /// (`experts::derived::held_target`); what a shortage took of it is no
    /// part of it.
    pub(crate) fn owed(&self, holding: BankHolding, above: u64) -> u64 {
        let (owes, pruned) = {
            let mut held = self.held.lock().expect("bank cache");
            let owes = self.settle_owed(&held, holding, above);
            let owes = if owes > 0 {
                self.restore_owed(&held, holding, owes)
            } else {
                0
            };
            let pruned = self.prune_empty(&mut held);
            (owes, pruned)
        };
        self.drop_pruned(pruned);
        owes
    }

    /// Re-admit up to `owes` bytes of previously yielded pooled cache back into
    /// `holding` when free room beside `guarantee` (and any `cap`) now covers
    /// them, clearing stale debt from transient claims that already freed their
    /// memory before the bank shrank.
    fn restore_owed(&self, held: &[(BankHolding, Cached)], holding: BankHolding, owes: u64) -> u64 {
        let pinned = holding == BankHolding::Host;
        let restored = if let Some((_, cached)) = held.iter().find(|(of, _)| *of == holding) {
            cached.restore_claimed(owes, pinned)
        } else {
            let growing = self.growing.lock().expect("bank growth");
            match growing.iter().find(|running| running.holding == holding).map(|running| &running.backing) {
                Some(GrowingBacking::Cached(cached)) => cached.restore_claimed(owes, pinned),
                _ => 0,
            }
        };
        if restored == 0 {
            return owes;
        }
        let mut owed = self.owed.lock().expect("bank owed");
        if let Some((_, entry)) = owed.iter_mut().find(|(of, _)| *of == holding) {
            *entry = entry.saturating_sub(restored);
            *entry
        } else {
            owes.saturating_sub(restored)
        }
    }

    /// Bytes taken from `holding`'s cache by shortage relief beyond what is
    /// already owed to in-process claims (`claimed_owed`).
    pub(crate) fn shortage_shed(&self, holding: BankHolding, above: u64, claimed_owed: u64) -> u64 {
        let held = self.held.lock().expect("bank cache");
        let growing = self.growing.lock().expect("bank growth");
        let cached = held
            .iter()
            .filter(|(of, _)| *of == holding)
            .map(|(_, cached)| cached.bytes())
            .sum::<u64>()
            + growing
                .iter()
                .filter(|running| running.holding == holding)
                .map(|running| running.backing.bytes())
                .sum::<u64>();
        above.saturating_sub(cached).saturating_sub(claimed_owed)
    }

    /// [`Self::owed`], with `held` the pieces: what claims took of them
    /// since read joins what `holding` owes, which its slots past its cache
    /// bound.
    fn settle_owed(&self, held: &[(BankHolding, Cached)], holding: BankHolding, above: u64) -> u64 {
        let pieces = held.iter().filter(|(of, _)| *of == holding);
        let growing_guard = self.growing.lock().expect("bank growth");
        let claimed = pieces.clone().map(|(_, cached)| cached.take_claimed()).sum::<u64>()
            + growing_guard.iter().filter(|running| running.holding == holding).map(|running| running.backing.take_claimed()).sum::<u64>();
        let cached = pieces.map(|(_, cached)| cached.bytes()).sum::<u64>()
            + growing_guard.iter().filter(|running| running.holding == holding).map(|running| running.backing.bytes()).sum::<u64>();
        drop(growing_guard);
        let mut owed = self.owed.lock().expect("bank owed");
        let at = match owed.iter().position(|(of, _)| *of == holding) {
            Some(at) => at,
            None => {
                owed.push((holding, 0));
                owed.len() - 1
            }
        };
        owed[at].1 = (owed[at].1 + claimed).min(above.saturating_sub(cached));
        owed[at].1
    }

    /// A shrink of `holding` left it `above` bytes of slots above its floor:
    /// its pieces hold no more, the latest cut first. What yields took of
    /// them they hold no more already; what claims took is read before any
    /// piece is cut, and what the holding still owes is what its slots left
    /// hold past its cache ([`Self::owed`]).
    pub(crate) fn fit(&self, holding: BankHolding, above: u64) {
        let mut held = self.held.lock().expect("bank cache");
        let claimed = held.iter().filter(|(of, _)| *of == holding).map(|(_, cached)| cached.take_claimed()).sum::<u64>();
        if claimed > 0 {
            let mut owed = self.owed.lock().expect("bank owed");
            match owed.iter_mut().find(|(of, _)| *of == holding) {
                Some((_, owes)) => *owes += claimed,
                None => owed.push((holding, claimed)),
            }
        }
        let mut holds = held.iter().filter(|(of, _)| *of == holding).map(|(_, cached)| cached.bytes()).sum::<u64>();
        let mut cut = Vec::new();
        while holds > above {
            let at = held.iter().rposition(|(of, _)| *of == holding).expect("a holding holding bytes has a piece");
            let has = held[at].1.bytes();
            let less = (holds - above).min(has);
            match less == has {
                true => cut.push(held.remove(at).1),
                false => cut.push(held[at].1.split(less, Self::cache_kind(holding))),
            }
            holds -= less;
        }
        self.settle_owed(&held, holding, above);
        cut.extend(self.prune_empty(&mut held));
        drop(held);
        self.drop_pruned(cut);
    }

    /// The cache of the resize an advance reports finished: a growth's
    /// claim turns cache of the granules it holds, one stopped or refused
    /// frees it all. A shrink cut the pieces as it freed its slots
    /// ([`Self::fit`]). A host tier's open backing (`back_host`) already
    /// holds its cache entry in `held`, so settling it without a `Growing`
    /// claim leaves that entry in place.
    pub(crate) fn settle(&self, resized: &BankResized) {
        match *resized {
            BankResized::Shrunk { .. } => {}
            BankResized::Grown { holding, .. } => {
                if let Some(growing) = self.take(holding) {
                    let cache = match growing.backing {
                        GrowingBacking::Cached(cached) => cached,
                        GrowingBacking::Claim(claim) => {
                            let reclaim = self.reclaim_for(holding);
                            self.changes.back(|_| claim.into_backed_cache(Self::cache_kind(holding), reclaim))
                        }
                    };
                    self.hold(holding, cache);
                }
            }
            // What its slots backed is freed with them.
            BankResized::Stopped { holding, .. } | BankResized::GrowthRefused { holding, .. } => {
                if self.growing(holding) {
                    self.abandon(holding);
                }
            }
        }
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

    fn times() -> crate::domain::ResizeTimes {
        let now = std::time::Instant::now();
        let zero = std::time::Duration::ZERO;
        crate::domain::ResizeTimes {
            decided: now,
            queued: zero,
            planned: zero,
            trips: Default::default(),
            prepared: now,
            installed: now,
            released: now,
        }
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
        // The pool returns its blocks as it closes: a free of its own, as
        // the process makes it.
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

    /// An expert growth begins beside the host tier's backing, held as
    /// `CacheKind::Bank` from the open, and settles independently.
    #[test]
    fn an_expert_growth_runs_beside_the_host_backing() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let backing = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(backing));
        let claim = ledgers.of(crate::planning::BankTier::Bank).change(|keeping| ledgers.of(crate::planning::BankTier::Bank).backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, GB)).expect("room");
        cache.grow(BankHolding::Experts, claim);
        assert!(cache.growing(BankHolding::Experts));
        cache.settle(&BankResized::Stopped { holding: BankHolding::Experts, at: 10, preempted: true });
        assert!(!cache.growing(BankHolding::Experts));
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

    /// A growth's claim holds its slots' granules as the pool backs them,
    /// charging the pool's entry; ended, it holds them as cache.
    #[test]
    fn a_growth_holds_what_its_slots_backed() {
        let (scope, ledger, pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;
        let claim = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 3 * GB)).expect("room");
        assert_eq!(ledger.estimate().allocated(), 0, "nothing backs it yet");
        ledger.change(|_| { let entry = &pool; entry.take(&entry.change(), 3 * GB, seismic::memory::Wiring::Pageable) }).expect("the pool backs its slots");
        cache.grow(holding, claim);
        assert!(cache.growing(holding));
        assert_eq!(ledger.estimate().allocated(), 3 * GB, "its backed slots, the pool's allocation");
        cache.settle(&BankResized::Grown { holding, from: 10, to: 13, grown: 3 * GB, refused: None, times: times() });
        let estimate = ledger.estimate();
        assert_eq!((estimate.allocated(), estimate.cache_of(CacheKind::Bank), estimate.committed()), (3 * GB, 3 * GB, 0));
        assert!(!cache.growing(holding));
    }

    /// A partial growth that backed fewer slots than planned holds no phantom
    /// `CacheKind::Bank` bytes once settled and fitted to the slots actually
    /// backed.
    #[test]
    fn partial_growth_fitted_holds_no_phantom_cache() {
        let (scope, ledger, pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;
        let claim = ledger
            .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 4 * GB))
            .expect("room");
        // Only 2 GB of the planned 4 GB were actually backed before refusal/stop.
        ledger
            .change(|_| {
                let entry = &pool;
                entry.take(&entry.change(), 2 * GB, seismic::memory::Wiring::Pageable)
            })
            .expect("pool backs 2 GB");
        cache.grow(holding, claim);
        cache.settle(&BankResized::Grown { holding, from: 10, to: 12, grown: 2 * GB, refused: None, times: times() });
        cache.fit(holding, 2 * GB);
        let estimate = ledger.estimate();
        assert_eq!(estimate.cache_of(CacheKind::Bank), 2 * GB, "no phantom bank cache past backed slots");
        assert_eq!(estimate.allocated(), 2 * GB);
    }

    /// 0-byte `Cached` entries (whether pushed empty or drained to 0 by the
    /// ledger) are pruned so `BankCache::held` never grows over engine lifetime.
    #[test]
    fn zero_byte_entries_are_pruned_from_held() {
        let (scope, ledger, _pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;
        for _ in 0..50 {
            let piece = ledger.cached(CacheKind::Bank, GB).expect("room");
            cache.hold(holding, piece);
            // Reclaim all bytes of the piece via a higher-priority claim or fit.
            cache.fit(holding, 0);
        }
        assert_eq!(cache.held.lock().unwrap().len(), 0, "fit prunes drained entries");

        // Explicitly holding a 0-byte piece never adds a dead entry to `held`.
        let empty = ledger.cached(CacheKind::Bank, 0).expect("zero bytes");
        cache.hold(holding, empty);
        assert_eq!(cache.held.lock().unwrap().len(), 0, "0-byte hold is not retained");

        // A piece drained in place to 0 bytes by split/reclaim is pruned on owed/value.
        let mut piece = ledger.cached(CacheKind::Bank, GB).expect("room");
        let split_all = piece.split(GB, CacheKind::Bank);
        assert_eq!(piece.bytes(), 0);
        cache.held.lock().unwrap().push((holding, piece));
        assert_eq!(cache.owed(holding, 0), 0);
        assert_eq!(cache.held.lock().unwrap().len(), 0, "owed prunes 0-byte entries");
        scope.changes().back(|_| drop(split_all));
    }

    /// A host tier whose first slots cost 0 bytes beyond its floor's landing
    /// reserve opens with a 0-byte backing claim: `hold` prunes the 0-byte
    /// cache entry, and `served_on` still succeeds because `open_host` ran.
    #[test]
    fn a_host_tier_with_zero_byte_backing_serves_cleanly() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let claim = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 0)).expect("zero bytes");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(claim));
        assert_eq!(cache.held.lock().unwrap().len(), 0, "0-byte host backing is not retained in held");
        cache.served_on(&ledgers, 4);
        assert_eq!(ledgers.host().estimate().cache_of(CacheKind::Bank), 0);
    }

    /// A host tier whose open backing is synchronously reclaimed down to floor
    /// (0 bytes above floor) before `ServedBank::new` runs still serves cleanly.
    #[test]
    fn a_host_tier_reclaimed_to_floor_before_serving_serves_cleanly() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let claim = ledgers.host().change(|keeping| ledgers.host().backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
        let cache = cache_with_reclaimers(scope.changes().clone());
        cache.open_host(4, Some(claim));
        cache.fit(BankHolding::Host, 0);
        assert_eq!(cache.held.lock().unwrap().len(), 0, "reclaim to floor empties held");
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

    /// Regression test: a transient in-process allocation (e.g. prefill scratch
    /// or graph capture via `entry_take`) that logically yields `CacheKind::Bank`
    /// and is then freed before `follow_cache_targets` runs must NOT trigger a
    /// spurious bank shrink-then-immediate-regrow oscillation.
    ///
    /// - While the transient claim is still held (`free == 0`), `BankCache::owed`
    ///   reports the full debt so OOM safety / shrinking stays intact.
    /// - Once the transient claim is freed (`free` covers the debt),
    ///   `BankCache::owed` restores the yielded bytes back into `CacheKind::Bank`
    ///   and `PoolClass::Records`, returning `owed == 0` and `shortage_shed == 0`
    ///   (including when 100% of the holding's cache was yielded).
    #[test]
    fn transient_claim_release_restores_bank_cache_without_shrink() {
        let (scope, ledger, _pool) = ledger();
        let cache = cache_with_reclaimers(scope.changes().clone());
        let holding = BankHolding::Experts;

        // Fill the 64 GB store: 40 GB committed floor + 20 GB bank cache + 4 GB free.
        let floor = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, 40 * GB))
            .expect("floor fits");
        ledger
            .change(|_| {
                let entry = floor.entry();
                entry.take(&entry.change(), 40 * GB, seismic::memory::Wiring::Pageable)
            })
            .expect("floor allocates");
        let above = 20 * GB;
        let bank_piece = ledger
            .cached_with(CacheKind::Bank, above, crate::memory::ledger::Reclaim::Unbacked)
            .expect("bank fits");
        cache.hold(holding, bank_piece);
        let allocated_before = ledger.estimate().allocated();

        // A transient 10 GB prefill allocation takes 4 GB free room + 6 GB logically
        // yielded from `CacheKind::Bank` (via `entry.took`, the unconditional driver
        // allocation path that sets `claimed` debt on pooled cache).
        let prefill = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, 4 * GB))
            .expect("4 GB claim fits free room");
        ledger.change(|_| {
            let entry = prefill.entry();
            entry.took(&entry.change(), 10 * GB, seismic::memory::Wiring::Pageable);
        });
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 14 * GB, "6 GB logically yielded from bank");

        // While the transient prefill claim is still alive (`free == 0`), `owed` MUST report 6 GB!
        assert_eq!(cache.owed(holding, above), 6 * GB, "live claim keeps 6 GB owed for OOM safety");
        assert_eq!(cache.shortage_shed(holding, above, 6 * GB), 0);

        // Now prefill finishes and drops its transient claim: free room rebounds to 10 GB >= 6 GB.
        drop(prefill);
        assert_eq!(cache.owed(holding, above), 0, "freed transient claim restores stale bank debt to 0");
        assert_eq!(cache.shortage_shed(holding, above, 0), 0, "no residual shortage_shed after restore");
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), above, "ledger bank cache fully restored");
        assert_eq!(ledger.estimate().allocated(), allocated_before, "total allocated invariant preserved");

        // Also verify the 100%-yielded case: a 24 GB transient allocation drains all 20 GB of `CacheKind::Bank`
        // to 0 bytes while alive, `owed` keeps a 0-byte anchor, and dropping the claim restores all 20 GB.
        let full_prefill = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Load, 4 * GB))
            .expect("4 GB claim fits free room");
        ledger.change(|_| {
            let entry = full_prefill.entry();
            entry.took(&entry.change(), 24 * GB, seismic::memory::Wiring::Pageable);
        });
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 0);
        assert_eq!(cache.owed(holding, above), above, "100%-yielded live claim reports full 20 GB owed");
        drop(full_prefill);
        assert_eq!(cache.owed(holding, above), 0, "100%-yielded bank cache restores completely once claim drops");
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), above);
        assert_eq!(ledger.estimate().allocated(), allocated_before);
    }

    /// Deferring `open_host` until `begin_host_backing` (after `bind_head`
    /// releases `head_upload_peak_bytes`) guarantees unbacked elastic host
    /// slots never starve a startup `HostRam` upload claim even when one-time
    /// bank-open host RSS reduces headroom after target import.
    #[test]
    fn deferred_host_backing_leaves_head_upload_unstarved() {
        let scope = Ledgers::new();
        let ledgers = device_ledgers(&scope);
        let host = ledgers.host();
        let cache = cache_with_reclaimers(scope.changes().clone());
        assert!(!cache.host_opened(), "deferred host tier starts unopened");
        // ServedBank::new checks `served_on(..., 0)` when deferred.
        cache.served_on(&ledgers, 0);

        // Simulate startup head upload claiming 472 MiB on HostRam after
        // target bank open (no unbacked elastic host-slot claim competes).
        let head_upload_peak = 472 * 1024 * 1024u64;
        let upload = host
            .change(|keeping| {
                host.claim_at(&keeping.claims(), None, crate::memory::ledger::CommittedKind::Upload, head_upload_peak)
            })
            .expect("head upload fits HostRam without competing unbacked host-slot claim");
        drop(upload);

        // Once `bind_head` releases its upload peak, `begin_host_backing`
        // claims and opens host-tier backing as the single owner.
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

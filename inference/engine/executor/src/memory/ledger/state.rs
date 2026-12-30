//! A store's record: its entries and their totals, and the hold a view takes of
//! it.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::memory::journal::{Journal, Own};
use crate::memory::shortage::Persistence;
use crate::memory::supply::Boundary;
use crate::operation::RequestId;

use super::changes::{Changes, Sampled};
use super::estimate::Read;
use super::pressure;
use super::view::Ledger;
use super::vocabulary::{CacheKind, CommittedKind, Entry, Holding, PoolClass, Value};

/// One store's record, and the changes of its scope.
pub(super) struct Store {
    pub(super) identity: seismic::StoreIdentity,
    pub(super) state: Mutex<State>,
    pub(super) changes: Arc<Changes>,
    /// The OS's pressure events in the store ([`Ledger::watch_pressure`]).
    pub(super) pressure: Arc<pressure::Pressure>,
    /// Where the footprints of grants' processes are read
    /// ([`super::Footprints`]).
    pub(super) footprints: Arc<dyn super::Footprints>,
}

/// Which entry of a store.
pub type EntryId = u64;

/// Store-internal pool slot identity: partitions state and records granule
/// pools by `(PoolClass, rank)` so multiple mesh ranks sharing `HostRam` (both
/// discrete-GPU host-tier `Records(rank)` pools and simulated CPU multi-rank
/// tests opening state pools on `HostRam`) never collide on one pool slot
/// while sharing aggregate store accounting, budget, and cross-rank reclaim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum PoolKey {
    HistoryState(u32),
    RecurrentState(u32),
    Records(u32),
}

impl PoolKey {
    pub(super) fn of(class: PoolClass, rank: u32) -> Self {
        match class {
            PoolClass::HistoryState => Self::HistoryState(rank),
            PoolClass::RecurrentState => Self::RecurrentState(rank),
            PoolClass::Records(r) => Self::Records(r),
        }
    }

    pub(super) fn rank(self) -> u32 {
        match self {
            Self::HistoryState(r) | Self::RecurrentState(r) | Self::Records(r) => r,
        }
    }

    pub(super) fn is_records(self) -> bool {
        matches!(self, Self::Records(_))
    }
}

/// A store's entries and its latest reading. The totals are the entries'
/// sums, kept with them.
#[derive(Default)]
pub(super) struct State {
    pub(super) held: BTreeMap<EntryId, Entry>,
    next: EntryId,
    pub(super) committed: u64,
    pub(super) cache: u64,
    /// What entries' holders allocated of them, and what cache that
    /// yielded still releases: the process's memory a reading shows.
    pub(super) allocated: u64,
    /// Of `allocated`, what the OS wires while the process holds it
    /// (`seismic::memory::Wiring::Wired`): what a wired ceiling's count
    /// shows of the process (§4.3).
    pub(super) wired: u64,
    /// The most `allocated` has been since the last restart
    /// ([`seismic::memory::Store::restart_high_water`]).
    pub(super) high_water: u64,
    /// What cache yielded to claims in process and its holders have not
    /// freed yet ([`Entry::releasing`]).
    pub(super) releasing: u64,
    /// Cache by kind ([`CacheKind::ALL`]'s order).
    pub(super) cache_of: [u64; CacheKind::ALL.len()],
    /// Each request's reservation, by admission.
    pub(super) state_of: BTreeMap<RequestId, u64>,
    /// The reservations that drew on a request slot, each with the slot's
    /// entry, total bytes drawn, and recurrent-pool share drawn
    /// ([`Ledger::reserve`], [`Ledger::extend`]), which go back to the slot as
    /// it drops.
    pub(super) lent: HashMap<EntryId, (EntryId, u64, u64)>,
    /// Per-entry pool slot assignment for every pooled holding and pool entry
    /// (`Holding::Pool`), recording exact `(PoolClass, rank)` ownership so
    /// multi-rank holdings sharing `HostRam` track their own pool granules.
    pub(super) entry_pool: HashMap<EntryId, PoolKey>,
    /// Per-entry [`PoolClass::RecurrentState`] byte share for state holdings
    /// (`CommittedKind::Request(_)` / `CommittedKind::RequestSlot`) that span
    /// both `HistoryState` and a dedicated `RecurrentState` pool. Always
    /// `<= entry.bytes`; absent when `0`.
    pub(super) recurrent_share: HashMap<EntryId, u64>,
    /// The grants, and the process each one's growth is credited from
    /// ([`Grant`]).
    pub(super) grants: BTreeMap<EntryId, super::grant::Granted>,
    /// The process's own changes no sample shows yet.
    pub(super) journal: Journal,
    /// The latest folded reading and its per-reading state; none before the
    /// first reading.
    pub(super) folded: Option<FoldedReading>,
    /// Where others' working set lies, from the store's paging signals.
    pub(super) boundary: Boundary,
    /// The store's shortage across readings.
    pub(super) persistence: Persistence,
    /// The store's granule pool slots, keyed by `(class, rank)` ([`PoolKey`],
    /// [`Ledger::pool_block`]), each pairing its open pool (if opened) with
    /// the sum of bytes held by pooled holdings of that slot.
    pub(super) pools: BTreeMap<PoolKey, PoolSlot>,
    /// Moves on every change of the entries or a value
    /// ([`Ledger::holdings_generation`]).
    pub(super) holdings: u64,
    /// Moves only when held or allocated bytes or attached child grants change
    /// ([`Ledger::byte_holdings_generation`]), never on ranking-only `value()`
    /// updates that do not alter OS or device memory footprint.
    pub(super) byte_holdings: u64,
    /// The readings folded in ([`Ledger::generation`]).
    pub(super) readings: u64,
    /// A claim was refused since the latest reading: it waits for the next
    /// ([`Standing::Wait`]).
    pub(super) waiting: bool,
    /// Of what is releasing, what claims took in process
    /// ([`Self::yields`]): held by them already. The rest was shed to a
    /// shortage, held by no entry and allocated still, so it is not free
    /// ([`Estimate::free`]).
    pub(super) taken: u64,
    /// The shortest interval between two readings across which others'
    /// memory moved ([`Ledger::others_interval`]).
    pub(super) others_interval: Option<Duration>,
    /// The readings at which some of the process's bytes were neither in
    /// what the store used nor reported outside RAM by the OS
    /// ([`Estimate::unobserved_resident`]).
    pub(super) unobserved_readings: u64,
    /// The readings at which the process's bytes the store's use does not
    /// hold exceeded what an exact OS count of its bytes out of RAM allows:
    /// an accounting error ([`Estimate::accounting_violations`]).
    pub(super) accounting_violations: u64,
    /// The readings at which the wire count showed less than the process
    /// wires ([`Estimate::unwired_shortfall`]).
    pub(super) unwired_readings: u64,
    /// Bytes of this process's own ledger-charged `in_use` allocations that
    /// grew without a corresponding increase in OS `used = total - supply`
    /// (e.g. lazy/unfaulted Linux RADV / `amdgpu` TTM GTT buffers allocated
    /// during load before first GPU submission faults them into `GPUActive`),
    /// tracked on non-exact-reclamation paged stores so faulting or freeing
    /// those own pages is never misattributed as a competing-process `rise`
    /// (`RiseShort`, #961). Always bounded by `in_use`.
    pub(super) deferred_fault: u64,
    /// Reclamation strategy for every cache and pool entry, keyed by `EntryId`,
    /// set at entry creation and removed on [`Self::release`].
    pub(super) reclaim: HashMap<EntryId, super::admission::Reclaim>,
    /// Marginal value per byte of growing `CacheKind::Bank` into the bytes
    /// actually freed by evicting `CacheKind::GraphSlots`, priced at
    /// `free_room -> free_room + graph_slots_bytes`.
    pub(super) bank_marginal_graph_slots: Option<Value>,
    /// Marginal value per byte of growing `CacheKind::Bank` into the bytes
    /// actually freed by evicting `CacheKind::Prefix`, priced at
    /// `free_room -> free_room + prefix_bytes`.
    pub(super) bank_marginal_prefix: Option<Value>,
}

/// The store's latest folded reading and the per-reading state that only
/// exists once at least one reading has been folded.
#[derive(Clone, Copy)]
pub(super) struct FoldedReading {
    /// The latest reading, as the ledger estimated it.
    pub(super) read: Read,
    /// Others' wired bytes at the latest reading that showed them, where the
    /// store has a wired ceiling.
    pub(super) wired_others: Option<u64>,
    /// The latest reading a shortage was answered at ([`Ledger::shortage`]):
    /// each reading is answered once.
    pub(super) answered: Option<Sampled>,
}

/// One granule pool class's state in a store: its open pool (once opened) and
/// the sum of bytes held by pooled holdings of its class.
#[derive(Default)]
pub(super) struct PoolSlot {
    pub(super) pool: Option<Pool>,
    /// What pooled holdings of this class hold ([`Holding::pool_class`]),
    /// summed.
    held: u64,
}

/// One of a store's granule pools: its entry, which every block is charged
/// to, its block, the unit a shrink returns to the OS, and its optional
/// reclaimer owned for the pool's lifetime (holding only a weak pool handle).
pub(super) struct Pool {
    pub(super) entry: EntryId,
    pub(super) block: NonZeroU64,
    pub(super) reclaimer: Option<Arc<dyn super::admission::CacheReclaimer>>,
}

/// Drop guard declared after [`Locked::state`] so its check runs only after
/// the [`MutexGuard`] has been released, keeping the ledger unpoisoned if the
/// out-of-change invariant assertion panics.
struct PostUnlock<'a> {
    ledger: &'a Ledger,
    verify_alone: bool,
}

impl Drop for PostUnlock<'_> {
    fn drop(&mut self) {
        if !self.verify_alone || self.ledger.store.state.is_poisoned() {
            return;
        }
        assert!(
            self.ledger.store.changes.alone(),
            "invariant violated: an allocation change recorded outside a change of its memory"
        );
    }
}

/// A view's hold of its store's state: every change of what the process
/// allocated that one hold makes is journaled, net, as it ends
/// (`memory::journal`), so no path that allocates or frees escapes the
/// journal: in the change its thread has under way, or, a holder's drop
/// letting its bytes go, in one of its own.
pub(super) struct Locked<'a> {
    /// Dropped first after [`Self::drop`] finishes, releasing the mutex
    /// before `post_unlock` runs its invariant check.
    state: MutexGuard<'a, State>,
    /// Dropped second, once the mutex is unlocked.
    post_unlock: PostUnlock<'a>,
    /// The process's own figures as the hold began.
    own: Own,
}

impl std::ops::Deref for Locked<'_> {
    type Target = State;

    fn deref(&self) -> &State {
        &self.state
    }
}

impl std::ops::DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.state
    }
}

impl Drop for Locked<'_> {
    /// A record outside any change is journaled as one of its own, the
    /// state let go, and then panics: the ledger stays whole and
    /// unpoisoned, so the violation reports itself. Where a panic under
    /// this hold poisoned the ledger as the state was let go, that panic is
    /// the report.
    fn drop(&mut self) {
        let (before, now) = (self.own, self.state.own());
        if before == now {
            return;
        }
        let changes = &self.post_unlock.ledger.store.changes;
        let open = changes.open_here();
        let number = open.unwrap_or_else(|| changes.begin(false).number);
        self.state.journal.record(number, changes.now(), before, now);
        self.post_unlock.verify_alone = open.is_none();
    }
}

impl Ledger {
    pub(super) fn state(&self) -> Locked<'_> {
        self.hold(self.store.state.lock().expect("ledger lock poisoned"))
    }

    /// The state a release records in: every release is recorded, an
    /// unwind's included, so a domain that panics leaves none of its bytes
    /// held in the process's ledger. None where a panic under the lock
    /// poisoned it: that panic is the report, and the release is not
    /// recorded in a state the panic left half made. An invariant a release
    /// finds violated panics, unwinding or not: during an unwind that
    /// aborts the process, the one end for it, since the ledger outlives
    /// the domain whose release found it wrong and would admit every later
    /// load by it.
    pub(super) fn unpoisoned(&self) -> Option<Locked<'_>> {
        self.store.state.lock().ok().map(|state| self.hold(state))
    }

    fn hold<'a>(&'a self, state: MutexGuard<'a, State>) -> Locked<'a> {
        let own = state.own();
        Locked { state, post_unlock: PostUnlock { ledger: self, verify_alone: false }, own }
    }
}

impl State {
    /// The process's own figures in the store now.
    pub(super) fn own(&self) -> Own {
        Own { allocated: self.allocated, wired: self.wired }
    }

    /// The open granule pool of `key`, if opened.
    pub(super) fn pool(&self, key: PoolKey) -> Option<&Pool> {
        self.pools.get(&key).and_then(|slot| slot.pool.as_ref())
    }

    /// Mutable access to the open granule pool of `key`, if opened.
    pub(super) fn pool_mut(&mut self, key: PoolKey) -> Option<&mut Pool> {
        self.pools.get_mut(&key).and_then(|slot| slot.pool.as_mut())
    }

    /// Effective pool slot key of entry `id`, honoring its recorded
    /// [`Self::entry_pool`] assignment.
    pub(super) fn entry_pool_key(&self, id: EntryId, holding: Holding) -> Option<PoolKey> {
        self.entry_pool
            .get(&id)
            .copied()
            .or_else(|| holding.pool_class().map(|class| PoolKey::of(class, 0)))
    }

    /// Bytes of entry `id` accounted to [`PoolClass::RecurrentState`] (`0`
    /// unless `id` is a hybrid `Request` / `RequestSlot` entry spanning both
    /// `HistoryState` and `RecurrentState`).
    pub(super) fn entry_recurrent_share(&self, id: EntryId) -> u64 {
        self.recurrent_share.get(&id).copied().unwrap_or(0)
    }

    /// The store's block granularity: the largest open pool's block size, or
    /// the largest non-pooled cache entry where no pool is open (`0` when
    /// neither exists). Used as the allocation/reclaim granularity in
    /// `Reading::pinned_reserve` even before the first block is filled.
    ///
    /// # Panics
    /// Where pooled cache is held in a store whose pool of that slot is not
    /// open.
    pub(super) fn block_unit(&self) -> u64 {
        for (id, entry) in &self.held {
            if entry.bytes > 0 && entry.holding.pooled() {
                let key = self.entry_pool_key(*id, entry.holding);
                let rank = key.map_or(0, PoolKey::rank);
                let recurrent = self.entry_recurrent_share(*id);
                if recurrent > 0 {
                    assert!(
                        self.pool(PoolKey::RecurrentState(rank)).is_some(),
                        "invariant violated: {:?} ({recurrent} recurrent bytes) held in a store whose RecurrentState({rank}) pool never opened",
                        entry.holding,
                    );
                    if entry.bytes > recurrent {
                        assert!(
                            self.pool(PoolKey::HistoryState(rank)).is_some(),
                            "invariant violated: {:?} ({} history bytes) held in a store whose HistoryState({rank}) pool never opened",
                            entry.holding,
                            entry.bytes - recurrent
                        );
                    }
                } else if let Some(key) = key {
                    assert!(
                        self.pool(key).is_some(),
                        "invariant violated: {:?} ({} bytes) held in a store whose {key:?} pool never opened",
                        entry.holding,
                        entry.bytes
                    );
                }
            }
        }
        self.pools
            .values()
            .filter_map(|slot| slot.pool.as_ref())
            .map(|pool| pool.block.get())
            .max()
            .or_else(|| {
                self.held
                    .values()
                    .filter(|entry| matches!(entry.holding, Holding::Cache(_)) && !entry.holding.pooled())
                    .map(|entry| entry.bytes)
                    .max()
            })
            .unwrap_or(0)
    }

    /// What one pressure event lowers B by: one block of the store's pool (or
    /// largest non-pooled cache entry), bounded by the cache currently held.
    pub(super) fn unit(&self) -> u64 {
        self.block_unit().min(self.cache)
    }

    /// What pooled holdings of `key` hold: the granules the slot's
    /// pool's allocation serves.
    fn pooled_held(&self, key: PoolKey) -> u64 {
        self.pools.get(&key).map_or(0, |slot| slot.held)
    }

    /// The spare granules `key`'s pool allocating `allocated` holds: what
    /// no pooled holding of its slot holds of it.
    pub(super) fn spare_at(&self, key: PoolKey, allocated: u64) -> u64 {
        allocated.saturating_sub(self.pooled_held(key))
    }

    /// The free granules of the pool of `key`: its entry's bytes, none
    /// before it opens.
    pub(super) fn spare_of(&self, key: PoolKey) -> u64 {
        self.pool(key).map_or(0, |pool| self.held[&pool.entry].bytes)
    }

    /// Keep `key`'s pool's entry holding its spare granules: what it
    /// allocated that no pooled holding of its slot holds. Called on every
    /// change of either.
    fn repool(&mut self, key: PoolKey) {
        let Some(entry_id) = self.pool(key).map(|pool| pool.entry) else {
            return;
        };
        let entry = self.held[&entry_id];
        let spare = self.spare_at(key, entry.allocated);
        if spare != entry.bytes {
            self.count_with_pool(entry.holding, entry.bytes, Some(key), 0, false);
            self.count_with_pool(entry.holding, spare, Some(key), 0, true);
            self.entry(entry_id).bytes = spare;
        }
    }

    /// `bytes` of the pool's granules a yield let go of: allocated still,
    /// held no more, until the pool frees them (`entry_freed`), taken by a
    /// claim in process or shed to a shortage. Only what the pool allocated
    /// releases; none without a pool of `key`.
    fn release_pooled(&mut self, key: PoolKey, bytes: u64, taken: bool) {
        let Some(entry_id) = self.pool(key).map(|pool| pool.entry) else {
            return;
        };
        let released = {
            let entry = self.entry(entry_id);
            let released = bytes.min(entry.allocated);
            entry.allocated -= released;
            entry.releasing += released;
            if taken {
                entry.releasing_taken += released;
            }
            released
        };
        self.releasing += released;
        if taken {
            self.taken += released;
        }
        self.repool(key);
    }

    /// Bytes currently releasing on `key`'s pool entry (0 before it opens).
    pub(super) fn pool_releasing(&self, key: PoolKey) -> u64 {
        self.pool(key).map_or(0, |pool| self.held[&pool.entry].releasing)
    }

    /// Reconcile any unreleasable residual `releasing` bytes on `key`'s pool
    /// entry back into `allocated` (and spare pool granules via [`Self::repool`])
    /// once its holder has finished shrinking and no asynchronous pool block
    /// drop is in flight.
    ///
    /// Preserves `self.allocated` (`entry.allocated + entry.releasing`
    /// unchanged), `self.releasing == sum(entry.releasing)`, and
    /// `self.taken == sum(entry.releasing_taken)` so `self.shed` never leaks
    /// across turns for granules remaining in partially-occupied pool blocks.
    pub(super) fn reconcile_pool_releasing(&mut self, key: PoolKey) -> u64 {
        let Some(entry_id) = self.pool(key).map(|pool| pool.entry) else {
            return 0;
        };
        let (releasing, taken) = {
            let entry = self.entry(entry_id);
            (entry.releasing, entry.releasing_taken)
        };
        if releasing == 0 {
            return 0;
        }
        let entry = self.entry(entry_id);
        entry.releasing = 0;
        entry.releasing_taken = 0;
        entry.allocated += releasing;
        self.released(releasing, taken);
        self.holdings += 1;
        self.byte_holdings += 1;
        self.repool(key);
        releasing
    }

    /// Account for `bytes` of entry `id`'s `releasing` bytes being freed or
    /// restored: what claims took from this entry goes first, as they allocate
    /// it only once freed.
    pub(super) fn release_from_entry(&mut self, id: EntryId, bytes: u64) {
        let entry = self.entry(id);
        let taken = bytes.min(entry.releasing_taken);
        entry.releasing -= bytes;
        entry.releasing_taken -= taken;
        self.released(bytes, taken);
    }

    /// `releasing` bytes (of which `taken` were taken by claims in process)
    /// left `self.releasing`.
    pub(super) fn released(&mut self, releasing: u64, taken: u64) {
        self.releasing -= releasing;
        self.taken -= taken;
    }

    /// Highest live per-byte [`Value`] across held `CacheKind::Bank` entries
    /// (seconds saved per byte held), or [`Value::NONE`] when unvalued.
    pub(super) fn bank_value(&self) -> Value {
        self.held
            .values()
            .filter(|entry| entry.bytes > 0 && entry.holding == Holding::Cache(CacheKind::Bank))
            .map(|entry| entry.value)
            .max()
            .unwrap_or(Value::NONE)
    }

    /// Whether idle `CacheKind::GraphSlots` should yield to `CacheKind::Bank`
    /// growth: true when the bank's value per byte meets or exceeds idle graph
    /// slots' rebuild value per byte (or when graph slots are unvalued).
    pub(super) fn graph_slots_yield_to_bank(&self) -> bool {
        self.cache_kind_yields_to_bank(CacheKind::GraphSlots)
    }

    /// Whether retained `CacheKind::Prefix` cache should yield to
    /// `CacheKind::Bank` growth under the ledger's per-byte `Value` comparison:
    /// true when the bank's value per byte meets or exceeds the prefix cache's
    /// value per byte (or when prefix cache is unvalued), preserving hot
    /// prefix entries while preventing lower-value cold prefixes from stealing
    /// slots from an actively streaming expert bank.
    pub(super) fn prefix_yields_to_bank(&self) -> bool {
        self.cache_kind_yields_to_bank(CacheKind::Prefix)
    }

    /// Maximum net bytes evicting `CacheKind::Prefix` can actually release from
    /// `held()` across all state pools, honoring each pool's physical block
    /// floor ([`Self::releasable_pooled_caches`]).
    pub(super) fn releasable_prefix(&self) -> u64 {
        self.releasable_pooled_caches().1
    }

    /// Net bytes releasable from `held()` across non-`Records` pools by:
    /// 1. `releasable_spare`: backed `CacheKind::Spare` alone (honoring
    ///    `(pinned_physical + prefix_held)` rounded up to pool blocks),
    /// 2. `releasable_prefix`: `CacheKind::Prefix` (honoring `pinned_physical`
    ///    rounded up to pool blocks, strictly `<= total_prefix`), and
    /// 3. `prefix_unlocked_spare`: additional backed `CacheKind::Spare` in the
    ///    same state pool blocks that becomes free once backed `Prefix` evicts
    ///    (disjoint from both `releasable_spare` and `releasable_prefix` so
    ///    `spare + prefix + prefix_unlocked_spare` never double-counts).
    pub(super) fn releasable_pooled_caches(&self) -> (u64, u64, u64) {
        self.releasable_pooled_caches_filtered(false)
    }

    /// Maximum net bytes evicting yielding `CacheKind::Prefix` entries (plus
    /// any backed `CacheKind::Spare` in the same pool blocks unlocked by those
    /// yielding entries) can release from `held()` across all state pools,
    /// keeping non-yielding `Prefix` entries pinned.
    pub(super) fn yielding_prefix(&self) -> u64 {
        let (_, prefix_rel, unlocked_spare) = self.releasable_pooled_caches_filtered(true);
        prefix_rel.saturating_add(unlocked_spare)
    }

    fn releasable_pooled_caches_filtered(&self, only_yielding: bool) -> (u64, u64, u64) {
        let total_prefix = self.cache_of[CacheKind::Prefix.index()];
        let total_spare = self.cache_of[CacheKind::Spare.index()];
        if total_prefix == 0 && total_spare == 0 {
            return (0, 0, 0);
        }
        struct PoolReleasable {
            key: PoolKey,
            prefix_held: u64,
            has_backed_prefix: bool,
            spare_held: u64,
            has_backed_spare: bool,
            pinned_physical: u64,
        }
        let mut by_pool: Vec<PoolReleasable> = Vec::with_capacity(2);
        let mut unpooled_prefix = 0u64;
        for (&id, entry) in &self.held {
            if entry.bytes == 0 {
                continue;
            }
            let backed = matches!(self.reclaim.get(&id), Some(super::admission::Reclaim::Backed(_)));
            match entry.holding {
                Holding::Cache(CacheKind::Prefix) => {
                    if only_yielding && !self.entry_yields_to_bank(CacheKind::Prefix, entry.value) {
                        continue;
                    }
                    match self.entry_pool_key(id, entry.holding) {
                    Some(key) => {
                        if let Some(p) = by_pool.iter_mut().find(|p| p.key == key) {
                            p.prefix_held = p.prefix_held.saturating_add(entry.bytes);
                            p.has_backed_prefix |= backed;
                        } else {
                            by_pool.push(PoolReleasable {
                                key,
                                prefix_held: entry.bytes,
                                has_backed_prefix: backed,
                                spare_held: 0,
                                has_backed_spare: false,
                                pinned_physical: 0,
                            });
                        }
                    }
                    None => unpooled_prefix = unpooled_prefix.saturating_add(entry.bytes),
                    }
                }
                Holding::Cache(CacheKind::Spare) => {
                    if let Some(key) = self.entry_pool_key(id, entry.holding) {
                        if !matches!(key, PoolKey::Records(_)) {
                            if let Some(p) = by_pool.iter_mut().find(|p| p.key == key) {
                                p.spare_held = p.spare_held.saturating_add(entry.bytes);
                                p.has_backed_spare |= backed;
                            } else {
                                by_pool.push(PoolReleasable {
                                    key,
                                    prefix_held: 0,
                                    has_backed_prefix: false,
                                    spare_held: entry.bytes,
                                    has_backed_spare: backed,
                                    pinned_physical: 0,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !by_pool.is_empty() {
            for (&id, entry) in &self.held {
                if entry.bytes == 0 {
                    continue;
                }
                let is_pinned_physical = matches!(
                    entry.holding,
                    Holding::Committed(CommittedKind::Request(_) | CommittedKind::Backing(_))
                ) || (only_yielding
                    && entry.holding == Holding::Cache(CacheKind::Prefix)
                    && !self.entry_yields_to_bank(CacheKind::Prefix, entry.value));
                if !is_pinned_physical {
                    continue;
                }
                let recurrent = self.entry_recurrent_share(id);
                let key = self.entry_pool_key(id, entry.holding);
                if recurrent > 0 {
                    let rank = key.map_or(0, PoolKey::rank);
                    let history = entry.bytes.saturating_sub(recurrent);
                    if history > 0 {
                        if let Some(p) = by_pool.iter_mut().find(|p| p.key == PoolKey::HistoryState(rank)) {
                            p.pinned_physical = p.pinned_physical.saturating_add(history);
                        }
                    }
                    if let Some(p) = by_pool.iter_mut().find(|p| p.key == PoolKey::RecurrentState(rank)) {
                        p.pinned_physical = p.pinned_physical.saturating_add(recurrent);
                    }
                } else if let Some(key) = key {
                    if let Some(p) = by_pool.iter_mut().find(|p| p.key == key) {
                        p.pinned_physical = p.pinned_physical.saturating_add(entry.bytes);
                    }
                }
            }
        }
        let mut releasable_spare = 0u64;
        let mut releasable_prefix = unpooled_prefix;
        let mut prefix_unlocked_spare = 0u64;
        for p in by_pool {
            let Some(pool) = self.pool(p.key) else {
                releasable_prefix = releasable_prefix.saturating_add(p.prefix_held);
                continue;
            };
            let pool_allocated = self.held[&pool.entry].allocated;
            let pool_held = self.pooled_held(p.key);
            let block = pool.block.get();
            let total_before = pool_held.max(pool_allocated);
            // 1. Backed non-Records `Spare` releasable without evicting `Prefix`.
            let spare_rel = if p.has_backed_spare && p.spare_held > 0 {
                let pinned_for_spare = p.pinned_physical.saturating_add(p.prefix_held);
                let min_alloc_spare = pool_allocated.min(pinned_for_spare.div_ceil(block).saturating_mul(block));
                let other_non_spare = pool_held.saturating_sub(p.spare_held);
                let after_spare = other_non_spare.max(min_alloc_spare);
                total_before.saturating_sub(after_spare).min(p.spare_held)
            } else {
                0
            };
            // 2. `Prefix` bytes releasable (capped at `p.prefix_held`).
            let prefix_rel = if p.prefix_held > 0 {
                let other_non_prefix = pool_held.saturating_sub(p.prefix_held);
                let min_alloc_prefix = if p.has_backed_prefix {
                    pool_allocated.min(p.pinned_physical.div_ceil(block).saturating_mul(block))
                } else {
                    pool_allocated
                };
                let after_prefix = other_non_prefix.max(min_alloc_prefix);
                total_before.saturating_sub(after_prefix).min(p.prefix_held)
            } else {
                0
            };
            // 3. Additional backed `Spare` in the same pool block(s) unlocked
            //    when backed `Prefix` is evicted (e.g. a 128 MiB state block
            //    holding 40 MiB Prefix + 88 MiB Spare with 0 active requests).
            let unlocked_spare = if p.has_backed_prefix && p.has_backed_spare && p.prefix_held > 0 && p.spare_held > spare_rel {
                let combined_cache = p.prefix_held.saturating_add(p.spare_held);
                let other_neither = pool_held.saturating_sub(combined_cache);
                let min_alloc_both = pool_allocated.min(p.pinned_physical.div_ceil(block).saturating_mul(block));
                let after_both = other_neither.max(min_alloc_both);
                let combined_rel = total_before.saturating_sub(after_both).min(combined_cache);
                combined_rel
                    .saturating_sub(spare_rel)
                    .saturating_sub(prefix_rel)
                    .min(p.spare_held.saturating_sub(spare_rel))
            } else {
                0
            };
            releasable_spare = releasable_spare.saturating_add(spare_rel);
            releasable_prefix = releasable_prefix.saturating_add(prefix_rel);
            prefix_unlocked_spare = prefix_unlocked_spare.saturating_add(unlocked_spare);
        }
        (
            releasable_spare.min(total_spare),
            releasable_prefix.min(total_prefix),
            prefix_unlocked_spare.min(total_spare.saturating_sub(releasable_spare)),
        )
    }

    pub(super) fn bank_value_for(&self, other: CacheKind) -> Option<Value> {
        // Prefer the victim-specific marginal value of the bank's growth into
        // `other`'s actual releasable bytes over the average value of its
        // already-held hot slots.
        let marginal = match other {
            CacheKind::GraphSlots => self.bank_marginal_graph_slots,
            CacheKind::Prefix => self.bank_marginal_prefix,
            _ => None,
        };
        marginal.or_else(|| {
            self.held
                .values()
                .filter(|entry| entry.bytes > 0 && entry.holding == Holding::Cache(CacheKind::Bank))
                .map(|entry| entry.value)
                .max()
        })
    }

    /// Effective per-byte eviction-defense [`Value`] for `CacheKind::Bank`
    /// when ordering cache eviction candidates against other caches
    /// (`plan_relief_excluding`, `reclaim_candidates`, `give_unbacked`).
    pub(super) fn bank_eviction_value(&self, entry_value: Value) -> Value {
        match self.bank_marginal_prefix {
            Some(floor) => entry_value.max(floor),
            None => entry_value,
        }
    }

    /// Total bytes of cache of `kind` currently held inside state pool `key`.
    pub(super) fn cached_in_pool(&self, kind: CacheKind, key: PoolKey) -> u64 {
        self.held
            .iter()
            .filter(|(&id, entry)| {
                entry.bytes > 0
                    && entry.holding == Holding::Cache(kind)
                    && self.entry_pool_key(id, entry.holding) == Some(key)
            })
            .map(|(_, entry)| entry.bytes)
            .sum()
    }

    /// Whether a single cache entry of `kind` with per-byte [`Value`] `value`
    /// yields to `CacheKind::Bank` under the ledger's per-byte comparison.
    pub(super) fn entry_yields_to_bank(&self, kind: CacheKind, value: Value) -> bool {
        match self.bank_value_for(kind) {
            Some(bank) => value <= bank,
            None => value == Value::NONE,
        }
    }

    /// Whether state pool `key` currently holds at least one `CacheKind::Prefix`
    /// entry whose per-byte [`Value`] yields to `CacheKind::Bank`.
    pub(super) fn pool_prefix_yields_to_bank(&self, key: PoolKey) -> bool {
        self.held.iter().any(|(&id, entry)| {
            entry.bytes > 0
                && entry.holding == Holding::Cache(CacheKind::Prefix)
                && self.entry_pool_key(id, entry.holding) == Some(key)
                && self.entry_yields_to_bank(CacheKind::Prefix, entry.value)
        })
    }

    fn cache_kind_yields_to_bank(&self, other: CacheKind) -> bool {
        let mut any_target = false;
        let mut any_yields = false;
        for entry in self.held.values() {
            if entry.bytes == 0 || entry.holding != Holding::Cache(other) {
                continue;
            }
            any_target = true;
            if self.entry_yields_to_bank(other, entry.value) {
                any_yields = true;
            }
        }
        !any_target || any_yields
    }

    /// What `sequence`'s state is worth per byte: its reservation's
    /// ([`Reservation::value`]), none where its holder never valued it.
    pub(super) fn value_of(&self, sequence: RequestId) -> Value {
        self.held
            .values()
            .filter(|entry| entry.holding == Holding::Committed(CommittedKind::Request(sequence)))
            .map(|entry| entry.value)
            .min()
            .unwrap_or(Value::NONE)
    }

    /// Add `bytes` to the totals of `holding` (with `recurrent` of them in
    /// `PoolClass::RecurrentState` when spanning both state pools), or take
    /// them away.
    fn count(&mut self, holding: Holding, bytes: u64, add: bool) {
        self.count_with_pool(holding, bytes, holding.pool_class().map(|c| PoolKey::of(c, 0)), 0, add);
    }

    fn count_entry(&mut self, id: EntryId, holding: Holding, bytes: u64, recurrent: u64, add: bool) {
        let key = self.entry_pool_key(id, holding);
        self.count_with_pool(holding, bytes, key, recurrent, add);
    }

    fn count_with_pool(&mut self, holding: Holding, bytes: u64, key: Option<PoolKey>, recurrent: u64, add: bool) {
        self.holdings += 1;
        self.byte_holdings += 1;
        let apply = |total: &mut u64, amount: u64| {
            *total = if add {
                total.checked_add(amount).expect("a store's bytes fit u64")
            } else {
                total.checked_sub(amount).expect("a total holds its entries")
            }
        };
        match holding {
            Holding::Committed(kind) => {
                apply(&mut self.committed, bytes);
                if let CommittedKind::Request(sequence) = kind {
                    let held = self.state_of.entry(sequence).or_default();
                    apply(held, bytes);
                    if *held == 0 {
                        self.state_of.remove(&sequence);
                    }
                }
            }
            Holding::Cache(kind) => {
                apply(&mut self.cache, bytes);
                apply(&mut self.cache_of[kind.index()], bytes);
            }
            Holding::Pool(_) => {
                apply(&mut self.cache, bytes);
                apply(&mut self.cache_of[CacheKind::Spare.index()], bytes);
            }
        }
        if holding.pooled() {
            if recurrent > 0 {
                let rank = key.map_or(0, PoolKey::rank);
                let history = bytes
                    .checked_sub(recurrent)
                    .expect("invariant violated: recurrent share exceeds entry bytes");
                if history > 0 {
                    let hkey = PoolKey::HistoryState(rank);
                    apply(&mut self.pools.entry(hkey).or_default().held, history);
                    self.repool(hkey);
                }
                let rkey = PoolKey::RecurrentState(rank);
                apply(&mut self.pools.entry(rkey).or_default().held, recurrent);
                self.repool(rkey);
            } else if let Some(key) = key {
                apply(&mut self.pools.entry(key).or_default().held, bytes);
                self.repool(key);
            }
        }
    }

    /// A new entry of `bytes` owned by rank `0`, none of them allocated yet.
    pub(super) fn insert(&mut self, holding: Holding, bytes: u64) -> EntryId {
        self.insert_for_rank(holding, bytes, 0)
    }

    /// A new entry of `bytes` owned by mesh `rank`, none of them allocated yet.
    pub(super) fn insert_for_rank(&mut self, holding: Holding, bytes: u64, rank: u32) -> EntryId {
        let key = holding.pool_class_for_rank(rank).map(|class| PoolKey::of(class, rank));
        self.insert_with(holding, bytes, key, 0)
    }

    /// A new pooled entry of `bytes` explicitly assigned to `pool_key`.
    pub(super) fn insert_in_pool(&mut self, holding: Holding, bytes: u64, pool_key: PoolKey) -> EntryId {
        self.insert_with(holding, bytes, Some(pool_key), 0)
    }

    /// A new state entry of `bytes` for `rank`, of which `recurrent` belong to
    /// [`PoolClass::RecurrentState`] and `bytes - recurrent` belong to
    /// [`PoolClass::HistoryState`].
    pub(super) fn insert_split(&mut self, holding: Holding, bytes: u64, recurrent: u64, rank: u32) -> EntryId {
        assert!(recurrent <= bytes, "invariant violated: recurrent share {recurrent} exceeds {bytes}");
        let key = if recurrent == bytes && recurrent > 0 {
            Some(PoolKey::RecurrentState(rank))
        } else {
            holding.pool_class_for_rank(rank).map(|class| PoolKey::of(class, rank))
        };
        self.insert_with(holding, bytes, key, recurrent)
    }

    fn insert_with(&mut self, holding: Holding, bytes: u64, pool_key: Option<PoolKey>, recurrent: u64) -> EntryId {
        let id = self.next;
        self.next += 1;
        self.held.insert(
            id,
            Entry {
                holding,
                bytes,
                allocated: 0,
                wired: 0,
                releasing: 0,
                releasing_taken: 0,
                reserved_floor: 0,
                value: Value::NONE,
            },
        );
        if let Some(key) = pool_key {
            self.entry_pool.insert(id, key);
        }
        if recurrent > 0 {
            self.recurrent_share.insert(id, recurrent);
        }
        self.count_entry(id, holding, bytes, recurrent, true);
        id
    }

    /// Entry `id`'s holder has `allocated` of its bytes allocated now, the
    /// store's total with it.
    pub(super) fn allocate(&mut self, id: EntryId, allocated: u64) {
        self.holdings += 1;
        self.byte_holdings += 1;
        let entry = *self.entry(id);
        match entry.holding {
            Holding::Pool(_) => {}
            holding => {
                assert!(
                    !holding.pooled() || allocated == 0,
                    "invariant violated: {holding:?} allocates its own bytes; the pool's entry allocates its granules"
                );
                assert!(allocated <= entry.bytes, "invariant violated: an entry's holder allocates {allocated} of its {} bytes", entry.bytes);
            }
        }
        assert!(
            entry.wired <= allocated + entry.releasing,
            "invariant violated: an entry allocates {allocated} bytes beside {} releasing, short of its {} wired",
            entry.releasing,
            entry.wired
        );
        self.allocated = (self.allocated - entry.allocated).checked_add(allocated).expect("a store's bytes fit u64");
        self.high_water = self.high_water.max(self.allocated);
        self.entry(id).allocated = allocated;
        if matches!(entry.holding, Holding::Pool(_)) {
            if let Some(key) = self.entry_pool_key(id, entry.holding) {
                self.repool(key);
            }
        }
    }

    pub(super) fn entry(&mut self, id: EntryId) -> &mut Entry {
        self.held.get_mut(&id).expect("a holder's entry is in its ledger")
    }

    /// Cache entry `id` yields `bytes` to a claim in process, or to a
    /// shortage. Pooled cache yielding to a pooled claim (`within`) moves
    /// only what is held: the granules stay the pool's allocation, and the
    /// claim holds them next. Otherwise the bytes are held no more and
    /// stay allocated, releasing, until Seismic frees them through the
    /// entry that allocated them (`entry_freed`): the pool's, for pooled
    /// cache. So the reading counts them the process's, and nothing
    /// allocates them twice: a claim allocates its bytes only as these are
    /// freed ([`Estimate::allocatable`]).
    pub(super) fn yields(&mut self, id: EntryId, bytes: u64, within: bool, taken: bool) {
        let holding = self.entry(id).holding;
        let key = self.entry_pool_key(id, holding);
        match holding {
            // Spare granules are what no holding holds: the claim's own
            // bytes take them as it is held.
            Holding::Pool(_) if within => return,
            Holding::Pool(_) => {
                if let Some(key) = key {
                    self.release_pooled(key, bytes, taken);
                }
                return;
            }
            Holding::Cache(_) if holding.pooled() => {
                let has = self.entry(id).bytes;
                self.resize(id, has - bytes);
                if let (false, Some(key)) = (within, key) {
                    self.release_pooled(key, bytes, taken);
                }
                return;
            }
            Holding::Cache(_) => {}
            Holding::Committed(_) => unreachable!("only cache yields to a claim"),
        }
        let entry = self.entry(id);
        entry.bytes -= bytes;
        entry.allocated -= bytes;
        entry.releasing += bytes;
        let holding = entry.holding;
        self.count(holding, bytes, false);
        self.releasing += bytes;
        if taken {
            self.entry(id).releasing_taken += bytes;
            self.taken += bytes;
        }
    }

    /// Resize entry `id` to `bytes`, its totals with it, what its holder
    /// allocated past them freed.
    pub(super) fn resize(&mut self, id: EntryId, bytes: u64) {
        let recurrent = self.entry_recurrent_share(id).min(bytes);
        self.resize_split(id, bytes, recurrent);
    }

    /// Resize state entry `id` to `bytes` with `recurrent` bytes attributed to
    /// [`PoolClass::RecurrentState`] (`recurrent <= bytes`).
    pub(super) fn resize_split(&mut self, id: EntryId, bytes: u64, recurrent: u64) {
        assert!(recurrent <= bytes, "invariant violated: recurrent share {recurrent} exceeds {bytes}");
        let entry = *self.entry(id);
        let old_recurrent = self.entry_recurrent_share(id);
        if entry.allocated > bytes {
            self.allocate(id, bytes);
        }
        self.count_entry(id, entry.holding, entry.bytes, old_recurrent, false);
        if recurrent > 0 {
            self.recurrent_share.insert(id, recurrent);
        } else {
            self.recurrent_share.remove(&id);
        }
        self.count_entry(id, entry.holding, bytes, recurrent, true);
        let entry = self.entry(id);
        entry.bytes = bytes;
        entry.reserved_floor = entry.reserved_floor.min(bytes);
    }

    /// Entry `from`'s bytes, and what of them is allocated, join committed
    /// entry `into` of the same kind.
    pub(super) fn merge(&mut self, from: EntryId, into: EntryId) {
        let from_rec = self.recurrent_share.remove(&from).unwrap_or(0);
        self.entry_pool.remove(&from);
        let from = self.held.remove(&from).expect("a taken entry is in its ledger");
        if from_rec > 0 {
            *self.recurrent_share.entry(into).or_default() += from_rec;
        }
        let into = self.entry(into);
        into.bytes += from.bytes;
        into.allocated += from.allocated;
        into.wired += from.wired;
    }

    /// Entry `id` turns `holding`, its bytes kept.
    pub(super) fn turn(&mut self, id: EntryId, holding: Holding) {
        let entry = *self.entry(id);
        let before_key = self.entry_pool_key(id, entry.holding);
        let rank = before_key.map_or(0, PoolKey::rank);
        let after_key = match (before_key, holding) {
            (Some(PoolKey::RecurrentState(r)), Holding::Cache(CacheKind::Spare | CacheKind::Prefix)) => {
                Some(PoolKey::RecurrentState(r))
            }
            (Some(PoolKey::Records(r)), Holding::Cache(CacheKind::Bank | CacheKind::Table)) => {
                Some(PoolKey::Records(r))
            }
            (Some(PoolKey::Records(r)), Holding::Committed(CommittedKind::BankFloor | CommittedKind::Landing)) => {
                Some(PoolKey::Records(r))
            }
            _ => holding.pool_class_for_rank(rank).map(|class| PoolKey::of(class, rank)),
        };
        assert_eq!(
            (entry.holding.pooled(), before_key),
            (holding.pooled(), after_key),
            "invariant violated: {:?} ({before_key:?}) turns {holding:?} ({after_key:?}), in or out of its pool",
            entry.holding
        );
        let recurrent = self.entry_recurrent_share(id);
        self.count_entry(id, entry.holding, entry.bytes, recurrent, false);
        match after_key {
            Some(key) => {
                self.entry_pool.insert(id, key);
            }
            None => {
                self.entry_pool.remove(&id);
            }
        }
        self.count_entry(id, holding, entry.bytes, recurrent, true);
        let entry = self.entry(id);
        entry.holding = holding;
        if !matches!(holding, Holding::Committed(_)) {
            entry.reserved_floor = 0;
        }
    }

    /// Entry `id` was let go: its bytes are free.
    pub(super) fn release(&mut self, id: EntryId) {
        for slot in self.pools.values_mut() {
            if slot.pool.as_ref().is_some_and(|pool| pool.entry == id) {
                slot.pool = None;
            }
        }
        self.reclaim.remove(&id);
        let recurrent = self.recurrent_share.remove(&id).unwrap_or(0);
        let entry = self.held.remove(&id).expect("a holder's entry is in its ledger");
        self.allocated -= entry.allocated + entry.releasing;
        self.wired -= entry.wired;
        self.released(entry.releasing, entry.releasing_taken);
        self.grants.remove(&id);
        self.count_entry(id, entry.holding, entry.bytes, recurrent, false);
        self.entry_pool.remove(&id);
        self.pools.retain(|_, slot| slot.pool.is_some() || slot.held > 0);
        // A reservation gives what it drew of a request slot back to it;
        // the granules stay the pool's, so nothing allocated moves.
        if let Some((slot, drawn, recurrent_drawn)) = self.lent.remove(&id).filter(|(slot, _, _)| self.held.contains_key(slot)) {
            let has = self.held[&slot].bytes;
            let has_rec = self.entry_recurrent_share(slot);
            self.resize_split(slot, has + drawn, has_rec + recurrent_drawn);
        }
    }

    /// What `holding` may hold anew beside what is held: free room, and for
    /// a pooled holding the spare granules of its class's pool too, which it
    /// holds in place.
    pub(super) fn room_for(&self, store: &seismic::StoreIdentity, holding: Holding, bytes: u64, rank: u32) -> u64 {
        let key = holding.pool_class_for_rank(rank).map(|class| PoolKey::of(class, rank));
        self.room_for_in_pool(store, holding, key, bytes, rank)
    }

    /// Like [`Self::room_for`], naming the pool slot explicitly for pooled
    /// cache entries (e.g. `CacheKind::Spare` / `CacheKind::Prefix` in
    /// [`PoolClass::RecurrentState`]).
    pub(super) fn room_for_in_pool(
        &self,
        store: &seismic::StoreIdentity,
        holding: Holding,
        pool_key: Option<PoolKey>,
        bytes: u64,
        rank: u32,
    ) -> u64 {
        let pool = pool_key.filter(|_| holding.pooled()).and_then(|key| self.pool(key));
        let spare = pool.map_or(0, |pool| self.held[&pool.entry].bytes);
        self.free_for(self.reading(store, None), holding, bytes, rank).saturating_add(spare)
    }
}

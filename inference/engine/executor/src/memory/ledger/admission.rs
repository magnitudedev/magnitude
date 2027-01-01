//! Admission: how a store's state takes and yields. Nothing is preempted
//! here: a claim short of memory, a request's growth included, is relieved
//! only by a plan ([`super::relief`]).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crate::operation::RequestId;

use super::estimate::Read;
use super::relief::ReliefBoundary;
use super::state::{EntryId, PoolKey, State};
use super::view::Ledger;
use super::vocabulary::{CacheKind, CommittedKind, Holding, PoolClass, Value};

/// Outcome of synchronously attempting to reclaim physical memory from a cache
/// entry or granule pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimOutcome {
    /// Physically returned `bytes` (> 0) to the OS/driver (freed through
    /// `Entry::freed` / `Pool::return_freed_sync`).
    Reclaimed(u64),
    /// Retired GPU memory whose release is fenced on an in-flight GPU
    /// completion (Compiler Invariant #1); caller must wait on completion wake
    /// rather than spinning or unmapping live GPU memory.
    Pending,
    /// Holding reached its floor, is busy/in-flight, or has no further
    /// reclaimable blocks right now.
    AtFloor,
}

/// Failure while synchronously reclaiming physical memory from a cache entry
/// or granule pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimError {
    /// An internal or device invariant broke while freeing memory: admission
    /// panics rather than warning and continuing.
    Invariant(String),
}

/// Reclaims physical memory backing a cache entry or granule pool in a store,
/// synchronously freeing at least `need` bytes back to the OS (down to floor)
/// at `boundary`, waiting on any bounded in-flight fence or growth-stop if
/// needed. At [`ReliefBoundary::InFlight`], idle-only reclaimers must return
/// [`ReclaimOutcome::AtFloor`] immediately without waiting on active flights
/// (Compiler Invariant #1).
///
/// Attached at cache creation via [`Reclaim::Backed`] and invoked OUTSIDE the
/// ledger mutex on host admission and relief paths.
pub trait CacheReclaimer: Send + Sync {
    fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError>;
}

type LocalReclaimFn = Rc<dyn Fn(u64, ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError>>;

static NEXT_LOCAL_RECLAIMER: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LOCAL_RECLAIMERS: RefCell<HashMap<u64, LocalReclaimFn>> = RefCell::new(HashMap::new());
}

/// A `Send + Sync` handle to an owner-thread-affine synchronous
/// [`CacheReclaimer`] (zero `unsafe`).
///
/// When invoked on the owner thread that constructed it, dispatches
/// synchronously to the registered closure (cloning the `Rc` out of TLS before
/// invoking so nested `Device -> Host` reclaims never double-borrow TLS).
/// When invoked on any foreign thread or at [`ReliefBoundary::InFlight`],
/// returns [`ReclaimOutcome::AtFloor`] without touching owner-thread state.
pub struct LocalReclaimer {
    token: u64,
    owner_thread: std::thread::ThreadId,
}

impl LocalReclaimer {
    /// Register `reclaim` on the calling thread and return a `Send + Sync`
    /// [`CacheReclaimer`] handle valid while this `Arc` lives and is not
    /// revoked.
    pub fn new(
        reclaim: impl Fn(u64, ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> + 'static,
    ) -> Arc<Self> {
        let token = NEXT_LOCAL_RECLAIMER.fetch_add(1, Ordering::Relaxed);
        let owner_thread = std::thread::current().id();
        let func: LocalReclaimFn = Rc::new(reclaim);
        LOCAL_RECLAIMERS.with(|map| {
            map.borrow_mut().insert(token, func);
        });
        Arc::new(Self { token, owner_thread })
    }

    /// Explicitly remove this reclaimer's closure from the owner thread's
    /// table (called on owner teardown before its resources drop).
    pub fn revoke(&self) {
        if std::thread::current().id() == self.owner_thread {
            let _ = LOCAL_RECLAIMERS.try_with(|map| {
                map.borrow_mut().remove(&self.token);
            });
        }
    }
}

impl Drop for LocalReclaimer {
    fn drop(&mut self) {
        self.revoke();
    }
}

impl CacheReclaimer for LocalReclaimer {
    fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
        if boundary == ReliefBoundary::InFlight || std::thread::current().id() != self.owner_thread {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let func = LOCAL_RECLAIMERS.with(|map| map.borrow().get(&self.token).cloned());
        let Some(func) = func else {
            return Ok(ReclaimOutcome::AtFloor);
        };
        func(need, boundary)
    }
}

/// How a cache entry frees its physical memory when admission or relief needs
/// its room.
///
/// Every physical cache entry carries a synchronous [`Reclaim::Backed`]
/// reclaimer at creation — there is no deferred or unregistered physical cache
/// state.
#[derive(Clone)]
pub enum Reclaim {
    /// Physical memory freed synchronously by [`CacheReclaimer`] outside the
    /// ledger mutex before any claim is handed out.
    Backed(Weak<dyn CacheReclaimer>),
    /// Holds no physical memory of its own (`allocated == 0`, enforced at
    /// creation and in `entry_take`): logical cache accounting whose granules
    /// are freed by their own pool's reclaimer.
    Unbacked,
}

/// Whether a refused request-state claim exceeded the store's structural
/// ceiling (`min(capacity, user_cap)`) even alone with all reclaimable cache
/// freed, or was only blocked by transient live OS supply / competing
/// processes (#620).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalScope {
    /// Fits structurally under `min(capacity, user_cap)` once reclaimable
    /// cache is freed, but live OS supply currently leaves only `available`
    /// bytes.
    Live { available: u64 },
    /// Exceeds structural `min(capacity, user_cap)` even alone with all
    /// reclaimable cache freed; the loaded model can structurally give this
    /// claim at most `available` bytes.
    Structural { available: u64 },
}

/// A claim refused outright, of any kind: a load's allocation
/// ([`DeviceLedgers::claim`]) or a need ([`Ledger::claim`]): `store` is
/// `over` bytes short of the `required` the allocation adds there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Short {
    pub store: seismic::StoreIdentity,
    pub required: u64,
    pub over: u64,
    /// Optional single-owner structural vs live refusal classification
    /// populated by request-state admission ([`Ledger::reclaim_and_draw`]).
    pub scope: Option<RefusalScope>,
}

impl Short {
    /// Construct a plain refusal without a structural/live classification.
    pub fn new(store: seismic::StoreIdentity, required: u64, over: u64) -> Self {
        Self { store, required, over, scope: None }
    }

    /// Bytes of `required` available in `store`: zero when the store is
    /// already at or past its budget or boundary cap (`over >= required`).
    pub fn available(&self) -> u64 {
        self.required.saturating_sub(self.over)
    }
}

/// A need refused: committed memory it may not preempt, with the need,
/// exceeds the budget by `bytes`. Cache never refuses a claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Over {
    pub bytes: u64,
}

impl Over {
    /// The refusal of `required` bytes in `store` this many short.
    pub(super) fn of(self, store: &seismic::StoreIdentity, required: u64) -> Short {
        Short::new(store.clone(), required, self.bytes)
    }
}

/// What a relief frees room for, which decides what a preempted request
/// frees for it ([`State::preemptible_by_value`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Frees {
    /// A request's state, which draws on the load's request slot first.
    RequestState,
    /// Anything else: room beside the slot.
    Room,
}

/// Admission by the budget's figures alone: the check inside every take,
/// and the arena's ([`Ledger::admit_arena`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    /// The need fits beside every committed claim (cache yields to it).
    Admit,
    Refuse(Over),
}

impl State {
    /// The requests a relief may preempt, never the earliest admitted (it
    /// always progresses), each with the bytes its preemption frees for
    /// `frees`: all it holds for a request's state, which draws on the slot
    /// first; for anything else, what it holds beyond what it drew of a
    /// request slot, which returns to the slot. None that frees nothing.
    /// Lowest value first ([`Reservation::value`]), of equal value the
    /// latest admitted first.
    pub(super) fn preemptible_by_value(&self, frees: Frees) -> Vec<(RequestId, u64)> {
        let drawn = |sequence: RequestId| {
            self.lent
                .iter()
                .filter(|(id, _)| self.held[*id].holding == Holding::Committed(CommittedKind::Request(sequence)))
                .map(|(_, (_, drawn, _))| *drawn)
                .sum::<u64>()
        };
        let mut sequences: Vec<(Value, RequestId, u64)> = self
            .state_of
            .iter()
            .skip(1)
            .map(|(sequence, bytes)| {
                let frees = match frees {
                    Frees::RequestState => *bytes,
                    Frees::Room => bytes - drawn(*sequence),
                };
                (self.value_of(*sequence), *sequence, frees)
            })
            .filter(|(_, _, frees)| *frees > 0)
            .collect();
        sequences.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        sequences.into_iter().map(|(_, sequence, bytes)| (sequence, bytes)).collect()
    }

    /// Whether free room at `at` and the cache cover `bytes` more committed
    /// memory.
    pub(super) fn covers(&self, at: Read, bytes: u64, rank: u32) -> Admit {
        if bytes == 0 {
            return Admit::Admit;
        }
        let covered = self.estimate_at(at, rank).free() + self.cache;
        match bytes.checked_sub(covered) {
            Some(over) if over > 0 => Admit::Refuse(Over { bytes: over }),
            _ => Admit::Admit,
        }
    }

    /// Free room at `at`; none asked of none.
    pub(super) fn free(&self, at: Read, bytes: u64, rank: u32) -> u64 {
        match bytes {
            0 => 0,
            _ => self.estimate_at(at, rank).free(),
        }
    }

    /// Free room at `at` `holding` takes `bytes` of before cache yields to
    /// it: what lies beside the guarantee (others' rise), whose own room a
    /// claim takes only once cache is gone ([`Self::take`]); all of it for
    /// a pool's block slack, its own spare granules. So no change of the
    /// process's own spends the room the bank's target leaves for others'
    /// rise: the bank owes what such a change took of it, and sheds it
    /// whatever the room's threshold says (`experts::derived::held_target`).
    pub(super) fn free_for(&self, at: Read, holding: Holding, bytes: u64, rank: u32) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let estimate = self.estimate_at(at, rank);
        let free = match holding {
            Holding::Cache(CacheKind::Prefix | CacheKind::Bank | CacheKind::Table)
                if estimate.is_elastic_immediate_store() =>
            {
                estimate.elastic_immediate_free()
            }
            _ => estimate.free(),
        };
        match holding {
            Holding::Pool(_) => free,
            _ => free.saturating_sub(estimate.guarantee()),
        }
    }

    /// Where `took`, bytes a driver took for `holding` (never refused),
    /// left them in the guarantee's room, the cache of the kinds `of`
    /// admits yields what they took of it to the holding, worth least
    /// first, as it yields to a claim ([`Self::give`]): the bank owes it.
    /// What others' movement took of the room is no part of it.
    pub(super) fn keep_guarantee(&mut self, holding: Holding, took: u64, of: impl Fn(CacheKind) -> bool) {
        let Some(folded) = self.folded else {
            return;
        };
        // A pool's entry grows by block slack, its own spare granules: no
        // cache of another holding gives way to it.
        if matches!(holding, Holding::Pool(_)) {
            return;
        }
        let lacks = self.estimate_at(folded.read, 0).over_guarantee().min(took).min(self.cache);
        if lacks > 0 {
            self.give(lacks, of, Some(holding), 0);
        }
    }

    /// Hold `bytes` more committed memory of `kind` in a new committed
    /// entry, in the one order the holding kinds give: free room beside the
    /// guarantee, then cache in rank order, then (only once cache is gone)
    /// the guarantee's own room. Refused past the budget. Admitted at `at`
    /// ([`Self::reading`]).
    pub(super) fn take(&mut self, at: Read, kind: CommittedKind, bytes: u64, rank: u32) -> Result<EntryId, Over> {
        if let Admit::Refuse(over) = self.covers(at, bytes, rank) {
            return Err(over);
        }
        let free = self.free(at, bytes, rank);
        let beside = self.free_for(at, Holding::Committed(kind), bytes, rank);
        let holding = Holding::Committed(kind);
        let target_key = holding.pooled().then(|| holding.pool_class_for_rank(rank).map(|c| PoolKey::of(c, rank))).flatten();
        let yieldable: u64 = self
            .held
            .iter()
            .filter_map(|(id, entry)| match entry.holding {
                Holding::Cache(_) if entry.bytes > 0 => Some(entry.bytes),
                Holding::Pool(_) if entry.bytes > 0 && target_key.is_some() && self.entry_pool_key(*id, entry.holding) == target_key => {
                    Some(entry.bytes)
                }
                _ => None,
            })
            .sum();
        if free.saturating_add(yieldable) < bytes {
            return Err(Over { bytes: bytes - free.saturating_add(yieldable) });
        }
        let owed = self.give(bytes.saturating_sub(beside), |_| true, Some(holding), rank).saturating_sub(free - beside);
        debug_assert_eq!(owed, 0, "yieldable cache check guarantees give covers the shortfall");
        Ok(self.insert_for_rank(holding, bytes, rank))
    }

    /// Yield up to `bytes` of the cache of the kinds `of` admits, in the one
    /// order cache yields in: worth least per byte first ([`Value`]); of
    /// equal worth, in [`CacheKind`]'s order, then the oldest first. What is
    /// left of `bytes` once that cache is gone.
    /// `to` is the holding taking them, none for a shortage: a pooled one
    /// takes pooled cache's granules in place. Unreturned [`Holding::Pool`]
    /// bytes never yield to a non-pooled or different-pool consumer here:
    /// they can only be reclaimed synchronously via their [`CacheReclaimer`]
    /// (`Pool::return_freed_sync`) so blocks physically drop to the driver
    /// before any claim is minted.
    pub(super) fn give(&mut self, mut bytes: u64, of: impl Fn(CacheKind) -> bool, to: Option<Holding>, rank: u32) -> u64 {
        let to_key = to.and_then(|to| to.pooled().then(|| to.pool_class_for_rank(rank).map(|c| PoolKey::of(c, rank))).flatten());
        let mut order: Vec<(Value, CacheKind, EntryId)> = self
            .held
            .iter()
            .filter_map(|(id, entry)| match entry.holding {
                Holding::Cache(kind) if of(kind) && entry.bytes > 0 => Some((entry.value, kind, *id)),
                Holding::Pool(_)
                    if of(CacheKind::Spare)
                        && entry.bytes > 0
                        && to_key.is_some()
                        && self.entry_pool_key(*id, entry.holding) == to_key =>
                {
                    Some((entry.value, CacheKind::Spare, *id))
                }
                _ => None,
            })
            .collect();
        order.sort();
        for (_, _, id) in order {
            if bytes == 0 {
                break;
            }
            let yields = self.held[&id].bytes.min(bytes);
            // A pooled holding takes the granules of its own class's pool
            // in place.
            let target_key = self.entry_pool_key(id, self.held[&id].holding);
            let within = to_key.is_some() && to_key == target_key;
            self.yields(id, yields, within, to.is_some());
            bytes -= yields;
        }
        bytes
    }
}

/// How an admission-reclaimable candidate can give up its bytes.
enum CandidateReclaim {
    /// Physical memory freed synchronously by a live [`CacheReclaimer`].
    Backed(Arc<dyn CacheReclaimer>),
    /// Logical cache holding zero physical bytes (`Reclaim::Unbacked`).
    Unbacked,
}

/// One eligible cache or pool entry considered during admission reclamation,
/// ordered by `(value, kind, id)` (worth least per byte first, then `CacheKind`
/// order, then oldest first).
struct Candidate {
    value: Value,
    kind: CacheKind,
    id: EntryId,
    bytes: u64,
    releasing: u64,
    reclaim: CandidateReclaim,
}

/// Whether walking `candidates` in rank order to cover `need` bytes reaches
/// `CacheKind::GraphSlots` (`IdleClass`) or `CacheKind::Prefix` before
/// physically reclaimable cheaper caches satisfy `need`. Credits at most
/// `releasable_spare` (`Estimate::releasable_spare()`) across `CacheKind::Spare`
/// pool entries so un-reclaimable `bank_spare` and pinned state-pool tails never
/// mask an imminent `GraphSlots` / `Prefix` eviction.
fn would_touch_graph_slots_or_prefix(
    candidates: &[Candidate],
    need: u64,
    releasable_spare: u64,
) -> bool {
    if need == 0 {
        return false;
    }
    let mut covered = 0u64;
    let mut spare_budget = releasable_spare;
    for candidate in candidates {
        if matches!(candidate.kind, CacheKind::GraphSlots | CacheKind::Prefix) {
            return true;
        }
        let contribution = if candidate.kind == CacheKind::Spare {
            let take = candidate.bytes.min(spare_budget);
            spare_budget -= take;
            take.saturating_add(candidate.releasing)
        } else {
            candidate.bytes.saturating_add(candidate.releasing)
        };
        covered = covered.saturating_add(contribution);
        if covered >= need {
            return false;
        }
    }
    false
}

/// One step of [`Ledger::reclaim_until`].
enum ReclaimStep<T> {
    Done(T),
    Reclaim {
        id: EntryId,
        reclaimer: Arc<dyn CacheReclaimer>,
        need: u64,
        boundary: ReliefBoundary,
    },
}

/// Which budget ceiling [`State::try_admit`] enforces for a claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmitBudget {
    /// Full store budget (`Estimate::budget()`): committed allocations and
    /// `PoolClass::HistoryState` / `PoolClass::RecurrentState` backing.
    Store,
    /// Hard admission reserve ceiling (`Estimate::admission_reserve_ceiling()`):
    /// `bank_hold_ceiling()` on discrete GPUs and `budget()` on unified/host
    /// stores, so shrinkable prefill arenas on a 100%-resident whole bank never
    /// cross into the discrete reserve band and trigger `CacheKind::Bank`
    /// eviction.
    Reserve,
    /// Elastic bank ceiling (`Estimate::bank_budget()`): device/unified
    /// `PoolClass::Records` backing.
    Bank,
    /// Pinned host bank ceiling (`Estimate::pinned_budget()`): discrete
    /// host-tier `PoolClass::Records` backing.
    Pinned,
}

/// How [`Ledger::admit_or_reclaim`] judges and reclaims cache for a claim.
pub(super) struct AdmitPolicy<F> {
    pub(super) at: Option<Read>,
    pub(super) kind: CommittedKind,
    pub(super) bytes: u64,
    /// Bytes of `bytes` belonging to [`PoolClass::RecurrentState`] for a
    /// hybrid `Request` / `RequestSlot` claim spanning both state pools (`0`
    /// for all other claims).
    pub(super) recurrent_bytes: u64,
    /// Exact physical allocation (`allocatable >= exact`) required when
    /// known precisely (e.g. a hybrid pool growing by a specific pool's
    /// block granule rather than `self.pool(class).block`). When `None`,
    /// `Backing` defaults to rounding `external` up to `self.pool(class).block`.
    pub(super) exact_alloc: Option<u64>,
    /// Already-resident `(history, recurrent)` `CacheKind::Prefix` bytes in
    /// the request's state pool(s) that transfer in place to this reservation
    /// inside the same open change (`open_state_at` resuming from a cached
    /// prefix). Clamped to live pooled `CacheKind::Prefix` holdings per pool
    /// and subtracted from `external` alongside `own_spare` so admission never
    /// double-counts resident prefix KV slabs as brand-new free room.
    pub(super) prefix_transfer: (u64, u64),
    /// Which cache kinds may yield to this claim.
    pub(super) of: F,
    /// Which store budget ceiling bounds this admission.
    pub(super) budget: AdmitBudget,
    /// Whether admission is bounded by the store's boundary cap B.
    pub(super) within_boundary: bool,
    /// Whether this claim may spend the guarantee's room once cache is gone.
    pub(super) allow_guarantee: bool,
}

impl State {
    /// Collect eligible cache and pool candidates in rank order `(value, kind, id)`.
    /// At [`ReliefBoundary::InFlight`], [`Reclaim::Backed`] entries are
    /// excluded by construction so synchronous idle-only reclaimers are never
    /// invoked on the owner thread while a flight is active.
    fn reclaim_candidates(
        &self,
        own_pool: Option<PoolKey>,
        of: &impl Fn(CacheKind) -> bool,
        need_own_pool_flush: bool,
        exhausted: &BTreeSet<EntryId>,
        boundary: ReliefBoundary,
        prefix_bank_gated: bool,
    ) -> Vec<Candidate> {
        let mut candidates: Vec<Candidate> = self
            .held
            .iter()
            .filter_map(|(id, entry)| {
                let (kind, bytes, releasing) = match entry.holding {
                    Holding::Cache(ck) if of(ck) && entry.bytes > 0 => {
                        if (boundary == ReliefBoundary::BankIdle
                            && matches!(ck, CacheKind::Prefix | CacheKind::GraphSlots)
                            && !self.entry_yields_to_bank(ck, entry.value))
                            || (prefix_bank_gated
                                && ck == CacheKind::Prefix
                                && !self.entry_yields_to_bank(CacheKind::Prefix, entry.value))
                        {
                            return None;
                        }
                        (ck, entry.bytes, 0)
                    }
                    Holding::Pool(_) => {
                        let key = self.entry_pool_key(*id, entry.holding);
                        if key != own_pool && of(CacheKind::Spare) && (entry.bytes > 0 || entry.releasing > 0) {
                            (CacheKind::Spare, entry.bytes, entry.releasing)
                        } else if key == own_pool && entry.releasing > 0 && need_own_pool_flush {
                            (CacheKind::Spare, 0, entry.releasing)
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };
                let reclaim = match self.reclaim.get(id) {
                    Some(Reclaim::Backed(weak)) => {
                        if boundary == ReliefBoundary::InFlight {
                            return None;
                        }
                        let live = (!exhausted.contains(id)).then(|| weak.upgrade()).flatten()?;
                        CandidateReclaim::Backed(live)
                    }
                    Some(Reclaim::Unbacked) => {
                        assert!(
                            !matches!(entry.holding, Holding::Pool(_)),
                            "invariant violated: Holding::Pool entry {id} cannot use Reclaim::Unbacked"
                        );
                        CandidateReclaim::Unbacked
                    }
                    None => return None,
                };
                // Single eviction-ranking owner for `CacheKind::Bank` across
                // relief and admission.
                let value = match kind {
                    CacheKind::Bank => self.bank_eviction_value(entry.value),
                    _ => entry.value,
                };
                Some(Candidate { value, kind, id: *id, bytes, releasing, reclaim })
            })
            .collect();
        candidates.sort_by_key(|c| (c.value, c.kind, c.id));
        candidates
    }

    /// Yield up to `bytes` of [`Reclaim::Unbacked`] cache entries matching `of`
    /// (entries that hold no physical memory of their own). Returns any
    /// remaining bytes not covered by unbacked cache.
    fn give_unbacked(
        &mut self,
        mut bytes: u64,
        of: &impl Fn(CacheKind) -> bool,
        to: Holding,
        rank: u32,
        boundary: ReliefBoundary,
        prefix_bank_gated: bool,
    ) -> u64 {
        let to_key = to.pooled().then(|| to.pool_class_for_rank(rank).map(|c| PoolKey::of(c, rank))).flatten();
        let mut order: Vec<(Value, CacheKind, EntryId)> = self
            .held
            .iter()
            .filter_map(|(id, entry)| match (entry.holding, self.reclaim.get(id)) {
                (Holding::Cache(kind), Some(Reclaim::Unbacked)) if of(kind) && entry.bytes > 0 => {
                    if (boundary == ReliefBoundary::BankIdle
                        && matches!(kind, CacheKind::Prefix | CacheKind::GraphSlots)
                        && !self.entry_yields_to_bank(kind, entry.value))
                        || (prefix_bank_gated
                            && kind == CacheKind::Prefix
                            && !self.entry_yields_to_bank(CacheKind::Prefix, entry.value))
                    {
                        return None;
                    }
                    let value = match kind {
                        CacheKind::Bank => self.bank_eviction_value(entry.value),
                        _ => entry.value,
                    };
                    Some((value, kind, *id))
                }
                _ => None,
            })
            .collect();
        order.sort();
        for (_, _, id) in order {
            if bytes == 0 {
                break;
            }
            let yields = self.held[&id].bytes.min(bytes);
            let target_key = self.entry_pool_key(id, self.held[&id].holding);
            let within = to_key.is_some() && to_key == target_key;
            self.yields(id, yields, within, true);
            bytes -= yields;
        }
        bytes
    }

    /// Exact logical shortfall `State::entry_take` will check on `key`'s
    /// pool entry for an allocation of `alloc_bytes` (already a sum of whole
    /// physical block charges).
    pub(super) fn pool_shortfall_for_alloc(&self, key: PoolKey, alloc_bytes: u64) -> u64 {
        if alloc_bytes == 0 {
            return 0;
        }
        match self.pool(key) {
            Some(pool) => {
                let entry = self.held[&pool.entry];
                let allocated = entry.allocated.checked_add(alloc_bytes).expect("a store's bytes fit u64");
                self.spare_at(key, allocated) - entry.bytes
            }
            None => self.spare_at(key, alloc_bytes),
        }
    }

    /// One lock-held admission attempt for `policy`: either admits `policy.bytes`
    /// (when physical `allocatable >= alloc_needed` and free/unbacked room cover
    /// it), requests a synchronous reclaim outside the lock, or refuses with
    /// [`Short`].
    fn try_admit<F: Fn(CacheKind) -> bool>(
        &mut self,
        store: &seismic::StoreIdentity,
        rank: u32,
        policy: &AdmitPolicy<F>,
        exhausted: &BTreeSet<EntryId>,
        reclaimed: u64,
        boundary: ReliefBoundary,
    ) -> ReclaimStep<Result<EntryId, Short>> {
        let read = self.reading(store, policy.at);
        let estimate = self.estimate_at(read, rank);
        let holding = Holding::Committed(policy.kind);
        let own_pool = if policy.recurrent_bytes == policy.bytes && policy.recurrent_bytes > 0 {
            Some(PoolKey::RecurrentState(rank))
        } else {
            holding
                .pooled()
                .then(|| holding.pool_class_for_rank(rank).map(|class| PoolKey::of(class, rank)))
                .flatten()
        };
        // With `HistoryState` and `RecurrentState` tracked in separate pool
        // slots, `spare_of(key)` holds only genuine free granules of `key`.
        // - For `PoolClass::Records(_)` with `Some(exact_alloc)` (exact new
        //   physical block bytes across heterogeneous expert pools), only the
        //   portion of `policy.bytes` NOT requiring new blocks can draw from
        //   `own_spare` (`usable_spare = (bytes - exact_alloc).min(own_spare)`),
        //   so non-fungible spare in pool A never masquerades as headroom for
        //   pool B.
        // - For state pools (`reserve_pool_alloc`) with `Some(exact_alloc)`,
        //   `policy.bytes` is already the net shortfall beyond existing pooled
        //   holdings, so existing spare does not reduce `external`.
        let records_exact = match (holding, policy.exact_alloc) {
            (Holding::Committed(CommittedKind::Backing(PoolClass::Records(_))), Some(exact)) => {
                Some(exact)
            }
            _ => None,
        };
        let is_request = matches!(policy.kind, CommittedKind::Request(_));
        let state_spare = |key: PoolKey| {
            let settled_in_place = if is_request { self.cached_in_pool(CacheKind::Spare, key) } else { 0 };
            self.spare_of(key).saturating_add(settled_in_place)
        };
        let history_part = policy.bytes.saturating_sub(policy.recurrent_bytes);
        let (own_spare, prefix_credit) = if let Some(exact) = records_exact {
            let raw_spare = own_pool.map_or(0, |key| self.spare_of(key));
            (policy.bytes.saturating_sub(exact).min(raw_spare), 0)
        } else if policy.exact_alloc.is_some() {
            (0, 0)
        } else if is_request || policy.recurrent_bytes > 0 || policy.prefix_transfer != (0, 0) {
            let h_spare = state_spare(PoolKey::HistoryState(rank)).min(history_part);
            let h_prefix = policy
                .prefix_transfer
                .0
                .min(self.cached_in_pool(CacheKind::Prefix, PoolKey::HistoryState(rank)))
                .min(history_part.saturating_sub(h_spare));
            let r_spare = state_spare(PoolKey::RecurrentState(rank)).min(policy.recurrent_bytes);
            let r_prefix = policy
                .prefix_transfer
                .1
                .min(self.cached_in_pool(CacheKind::Prefix, PoolKey::RecurrentState(rank)))
                .min(policy.recurrent_bytes.saturating_sub(r_spare));
            (h_spare + r_spare, h_prefix + r_prefix)
        } else {
            (own_pool.map_or(0, |key| self.spare_of(key)), 0)
        };
        let external = policy.bytes.saturating_sub(own_spare.saturating_add(prefix_credit));
        if external == 0 && records_exact.is_none_or(|exact| exact == 0) {
            let within_bank_ceiling = match policy.budget {
                AdmitBudget::Store => true,
                AdmitBudget::Reserve | AdmitBudget::Bank | AdmitBudget::Pinned => {
                    let budget = match policy.budget {
                        AdmitBudget::Reserve => estimate.admission_reserve_ceiling(),
                        AdmitBudget::Bank => estimate.bank_budget(),
                        AdmitBudget::Pinned => estimate.pinned_budget(),
                        AdmitBudget::Store => unreachable!(),
                    };
                    let limit = if policy.within_boundary {
                        estimate.cap().map_or(budget, |cap| budget.min(cap))
                    } else {
                        budget
                    };
                    estimate.held_now() <= limit && estimate.physical_resident() <= limit
                }
            };
            if within_bank_ceiling {
                return ReclaimStep::Done(Ok(self.insert_split(holding, policy.bytes, policy.recurrent_bytes, rank)));
            }
        }
        let alloc_needed = match policy.exact_alloc {
            Some(exact) => exact,
            None => match holding {
                // State pools (`HistoryState` / `RecurrentState`) grow in their
                // own `pool.block` increments when `exact_alloc` is omitted.
                // `PoolClass::Records(_)` sums whole physical blocks across
                // heterogeneous expert quant pools (`ExpertBankPlan::resident_charge`),
                // so its `external` demand is already exact — rounding it up to
                // one representative `pool.block` fabricates phantom headroom
                // inflation and strands bank growth below `bank_budget()`.
                Holding::Committed(CommittedKind::Backing(class)) if class.is_state() => {
                    match self.pool(PoolKey::of(class, rank)) {
                        Some(pool) => external.div_ceil(pool.block.get()).saturating_mul(pool.block.get()),
                        None => external,
                    }
                }
                _ => external,
            },
        };
        let budget = match policy.budget {
            AdmitBudget::Store => estimate.budget(),
            AdmitBudget::Reserve => estimate.admission_reserve_ceiling(),
            AdmitBudget::Bank => estimate.bank_budget(),
            AdmitBudget::Pinned => estimate.pinned_budget(),
        };
        let held_now = estimate.held_now();
        let free = budget.saturating_sub(held_now);
        let beside = {
            let raw = match holding {
                Holding::Pool(_) => free,
                _ => free.saturating_sub(estimate.guarantee()),
            }
            .saturating_add(reclaimed)
            .min(free);
            if policy.within_boundary {
                let within = estimate.cap().map_or(u64::MAX, |cap| cap.saturating_sub(held_now));
                raw.min(within)
            } else {
                raw
            }
        };
        let limit = if policy.within_boundary {
            estimate.cap().map_or(budget, |cap| budget.min(cap))
        } else {
            budget
        };
        // Compute deficits without saturating away any over-budget overhang
        // (`held_now > budget` or `allocated + credited > budget`) so an
        // over-budget admission requests the full deficit in one reclaim call
        // (or fails fast with `Short`) instead of looping one slot at a time.
        let need_phys_limit = if records_exact.is_some() {
            estimate
                .physical_resident()
                .saturating_add(alloc_needed)
                .saturating_sub(limit)
        } else {
            0
        };
        let need_alloc = estimate
            .allocated()
            .saturating_add(estimate.credited())
            .saturating_add(alloc_needed)
            .saturating_sub(budget)
            .max(need_phys_limit);
        let need_budget_ext = held_now.saturating_add(external).saturating_sub(budget);
        // When `exact_alloc` is `Some` for state pools (`reserve_pool_alloc`),
        // `external` is already the exact shortfall (`pool_shortfall_for_alloc`);
        // the rest of `alloc_needed` is already held in `held_now` (e.g.
        // `RequestSlot`), so adding `alloc_needed` to `held_now` would
        // double-count it. For `PoolClass::Records(_)` (`records_exact.is_some()`),
        // `alloc_needed` is new physical block bytes not yet in `held_now`, so
        // `held_now + alloc_needed` must fit within `limit = min(budget, cap)`
        // matching `State::entry_take`.
        let need_budget_alloc = if policy.exact_alloc.is_some() && records_exact.is_none() {
            need_budget_ext
        } else {
            held_now.saturating_add(alloc_needed).saturating_sub(budget)
        };
        let need_cap = if policy.within_boundary {
            let cap_bytes = if records_exact.is_some() {
                external.max(alloc_needed)
            } else {
                external
            };
            estimate
                .cap()
                .map_or(0, |cap| held_now.saturating_add(cap_bytes).saturating_sub(cap))
        } else {
            0
        };
        let reserve_alloc_need = if matches!(policy.budget, AdmitBudget::Store) && policy.at.is_none() {
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            if reserve_ceiling < budget {
                estimate
                    .physical_resident()
                    .saturating_add(alloc_needed)
                    .saturating_sub(reserve_ceiling)
            } else {
                0
            }
        } else {
            0
        };
        let need_reserve = if matches!(policy.budget, AdmitBudget::Store) && policy.at.is_none() {
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            if reserve_ceiling < budget {
                let reserve_held = if policy.exact_alloc.is_some() {
                    held_now.saturating_add(external).saturating_sub(reserve_ceiling)
                } else {
                    held_now.saturating_add(alloc_needed).saturating_sub(reserve_ceiling)
                };
                reserve_alloc_need.max(reserve_held)
            } else {
                0
            }
        } else {
            0
        };
        let mut candidates = self.reclaim_candidates(
            own_pool,
            &policy.of,
            need_alloc > 0 || reserve_alloc_need > 0,
            exhausted,
            boundary,
            false,
        );
        if is_request {
            let drawn_whole = |key: PoolKey| match key {
                PoolKey::HistoryState(_) => state_spare(key) <= history_part,
                PoolKey::RecurrentState(_) => state_spare(key) <= policy.recurrent_bytes,
                _ => false,
            };
            candidates.retain(|candidate| {
                let holding = self.held[&candidate.id].holding;
                holding != Holding::Cache(CacheKind::Spare)
                    || !self.entry_pool_key(candidate.id, holding).is_some_and(drawn_whole)
            });
        }
        let reclaimable_room: u64 = candidates.iter().map(|c| c.bytes).sum();
        let reclaimable_shed: u64 = candidates.iter().map(|c| c.releasing).sum::<u64>().min(estimate.shed());
        let max_reclaimable_held = reclaimable_room.saturating_add(reclaimable_shed);
        let min_need_held = if policy.allow_guarantee {
            need_budget_ext
        } else {
            external.saturating_sub(beside).max(need_budget_ext)
        }
        .max(need_cap);
        if min_need_held > max_reclaimable_held {
            self.waiting = true;
            return ReclaimStep::Done(Err(Over { bytes: min_need_held - max_reclaimable_held }.of(store, policy.bytes)));
        }

        let need_room = external.saturating_sub(beside).max(need_budget_alloc).max(need_cap);
        let need_reclaim = need_room.max(need_alloc);
        let need_backed = need_reclaim.max(need_reserve);

        if need_backed == 0 {
            return ReclaimStep::Done(Ok(self.insert_split(holding, policy.bytes, policy.recurrent_bytes, rank)));
        }

        if let Some((id, reclaimer)) = candidates.into_iter().find_map(|c| match c.reclaim {
            CandidateReclaim::Backed(reclaimer) => Some((c.id, reclaimer)),
            CandidateReclaim::Unbacked => None,
        }) {
            return ReclaimStep::Reclaim { id, reclaimer, need: need_backed, boundary };
        }

        if need_reclaim == 0 {
            return ReclaimStep::Done(Ok(self.insert_split(holding, policy.bytes, policy.recurrent_bytes, rank)));
        }

        // No live reclaimer remains: only `Reclaim::Unbacked` cache (which
        // holds 0 physical bytes) and guarantee room (when allowed) may be
        // taken, and ONLY when physical `allocatable >= alloc_needed` already
        // holds.
        if need_alloc > 0 {
            self.waiting = true;
            return ReclaimStep::Done(Err(Over { bytes: need_alloc }.of(store, policy.bytes)));
        }
        let owed = self.give_unbacked(need_room, &policy.of, holding, rank, boundary, false);
        let short = if policy.allow_guarantee { owed.saturating_sub(free - beside) } else { owed };
        if short > 0 {
            self.waiting = true;
            return ReclaimStep::Done(Err(Over { bytes: short }.of(store, policy.bytes)));
        }
        ReclaimStep::Done(Ok(self.insert_split(holding, policy.bytes, policy.recurrent_bytes, rank)))
    }
}

impl Ledger {
    /// Register `reclaimer` for the store's granule pool of `class`, owned for
    /// the pool's lifetime and stored as [`Reclaim::Backed`].
    pub(super) fn register_pool_reclaimer(&self, class: PoolClass, reclaimer: Arc<dyn CacheReclaimer>) {
        let key = PoolKey::of(class, self.rank);
        let mut state = self.state();
        if let Some(pool) = state.pool_mut(key) {
            let entry = pool.entry;
            let weak = Arc::downgrade(&reclaimer);
            pool.reclaimer = Some(reclaimer);
            state.reclaim.insert(entry, Reclaim::Backed(weak));
        }
    }

    /// The single reclaim loop shared by [`Self::admit_or_reclaim`],
    /// [`Self::reclaim_backed`], [`Self::admit_units`], and
    /// [`Self::reclaim_and_draw`].
    ///
    /// Enforces two termination invariants by construction:
    /// 1. `boundary` gates [`Reclaim::Backed`] candidate selection so
    ///    [`ReliefBoundary::InFlight`] never invokes blocking idle-only
    ///    reclaimers.
    /// 2. Strict monotonic progress per `EntryId`: if invoking `reclaimer` on
    ///    `id` fails to strictly decrease `need` on the next step for `id`,
    ///    `id` is marked exhausted immediately so no misbehaving or stalled
    ///    reclaimer can spin the loop unboundedly.
    fn reclaim_until<T>(
        &self,
        boundary: ReliefBoundary,
        mut step: impl FnMut(&mut State, &BTreeSet<EntryId>, u64, ReliefBoundary) -> ReclaimStep<T>,
    ) -> T {
        let mut exhausted: BTreeSet<EntryId> = BTreeSet::new();
        let mut last_need: BTreeMap<EntryId, u64> = BTreeMap::new();
        let mut reclaimed: u64 = 0;
        loop {
            let next = {
                let mut state = self.state();
                step(&mut state, &exhausted, reclaimed, boundary)
            };
            match next {
                ReclaimStep::Done(done) => return done,
                ReclaimStep::Reclaim { id, reclaimer, need, boundary: reclaim_boundary } => {
                    if reclaim_boundary == ReliefBoundary::InFlight
                        || last_need.get(&id).is_some_and(|&prev| need >= prev)
                    {
                        exhausted.insert(id);
                        continue;
                    }
                    last_need.insert(id, need);
                    match reclaimer.reclaim(need, reclaim_boundary) {
                        Ok(ReclaimOutcome::Reclaimed(0) | ReclaimOutcome::AtFloor | ReclaimOutcome::Pending) => {
                            exhausted.insert(id);
                        }
                        Ok(ReclaimOutcome::Reclaimed(freed)) => {
                            reclaimed = reclaimed.saturating_add(freed);
                        }
                        Err(ReclaimError::Invariant(reason)) => {
                            panic!("invariant violated: cache reclaim failed for entry {id} (need {need} bytes): {reason}");
                        }
                    }
                }
            }
        }
    }

    /// The one allocation-admission owner: synchronously reclaims cache
    /// entries with [`Reclaim::Backed`] reclaimers OUTSIDE the ledger mutex
    /// until physical `allocatable` and free room cover `policy.bytes` (or
    /// returns [`Short`] for a real shortfall below floor), then inserts the
    /// committed entry under the lock.
    pub(super) fn admit_or_reclaim<F: Fn(CacheKind) -> bool>(&self, policy: AdmitPolicy<F>) -> Result<EntryId, Short> {
        self.admit_or_reclaim_at(ReliefBoundary::Idle, policy)
    }

    /// Like [`Self::admit_or_reclaim`], running synchronous cache reclaim at
    /// `boundary` (e.g. [`ReliefBoundary::BankIdle`] for speculative
    /// `CacheKind::Bank` backing claims).
    pub(super) fn admit_or_reclaim_at<F: Fn(CacheKind) -> bool>(
        &self,
        boundary: ReliefBoundary,
        policy: AdmitPolicy<F>,
    ) -> Result<EntryId, Short> {
        self.reclaim_until(boundary, |state, exhausted, reclaimed, boundary| {
            state.try_admit(&self.store.identity, self.rank, &policy, exhausted, reclaimed, boundary)
        })
    }

    /// Ensure `class`'s pool has both logical pooled coverage (`lacks == 0`,
    /// holding any shortfall as `CommittedKind::Backing(class)`) and physical
    /// `allocatable >= alloc_bytes`, synchronously reclaiming backed cache
    /// outside the ledger mutex even when existing pooled holdings already
    /// cover part or all of `alloc_bytes`.
    pub(super) fn reserve_pool_alloc(&self, class: PoolClass, alloc_bytes: u64) -> Result<Option<EntryId>, Short> {
        let kind = CommittedKind::Backing(class);
        let key = PoolKey::of(class, self.rank);
        self.reclaim_until(ReliefBoundary::Idle, |state, exhausted, reclaimed, boundary| {
            let shortfall = state.pool_shortfall_for_alloc(key, alloc_bytes);
            if shortfall > 0 {
                let policy = AdmitPolicy {
                    at: None,
                    kind,
                    bytes: shortfall,
                    recurrent_bytes: 0,
                    exact_alloc: Some(alloc_bytes),
                    prefix_transfer: (0, 0),
                    of: |_| true,
                    budget: AdmitBudget::Store,
                    within_boundary: false,
                    allow_guarantee: true,
                };
                return match state.try_admit(&self.store.identity, self.rank, &policy, exhausted, reclaimed, boundary) {
                    ReclaimStep::Done(Ok(id)) => ReclaimStep::Done(Ok(Some(id))),
                    ReclaimStep::Done(Err(short)) => ReclaimStep::Done(Err(short)),
                    ReclaimStep::Reclaim { id, reclaimer, need, boundary } => ReclaimStep::Reclaim { id, reclaimer, need, boundary },
                };
            }
            let read = state.reading(&self.store.identity, None);
            let estimate = state.estimate_at(read, self.rank);
            let need_alloc = estimate
                .allocated()
                .saturating_add(estimate.credited())
                .saturating_add(alloc_bytes)
                .saturating_sub(estimate.budget());
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            let need_reserve = if reserve_ceiling < estimate.budget() {
                estimate
                    .physical_resident()
                    .saturating_add(alloc_bytes)
                    .saturating_sub(reserve_ceiling)
            } else {
                0
            };
            let need_backed = need_alloc.max(need_reserve);
            if need_backed == 0 {
                return ReclaimStep::Done(Ok(None));
            }
            let candidates = state.reclaim_candidates(Some(key), &|_| true, true, exhausted, boundary, false);
            if let Some((id, reclaimer)) = candidates.into_iter().find_map(|c| match c.reclaim {
                CandidateReclaim::Backed(reclaimer) => Some((c.id, reclaimer)),
                CandidateReclaim::Unbacked => None,
            }) {
                return ReclaimStep::Reclaim { id, reclaimer, need: need_backed, boundary };
            }
            if need_alloc == 0 {
                return ReclaimStep::Done(Ok(None));
            }
            state.waiting = true;
            ReclaimStep::Done(Err(Over { bytes: need_alloc }.of(&self.store.identity, alloc_bytes)))
        })
    }

    /// Synchronously reclaim up to `need` bytes across all backed caches in
    /// `Value` order outside the ledger mutex (e.g. when a physical device
    /// allocation hits a capacity refusal despite the ledger's last reading).
    /// Returns the total bytes physically returned by reclaimers. At
    /// [`ReliefBoundary::InFlight`], returns `0` immediately without invoking
    /// blocking backed reclaimers.
    pub fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> u64 {
        self.reclaim_kinds(need, boundary, |_| true)
    }

    /// Synchronously reclaim up to `need` bytes across backed caches matching
    /// `of` in `Value` order outside the ledger mutex. Returns the total bytes
    /// physically returned by reclaimers. At [`ReliefBoundary::InFlight`],
    /// returns `0` immediately without invoking blocking backed reclaimers.
    pub fn reclaim_kinds(&self, need: u64, boundary: ReliefBoundary, of: impl Fn(CacheKind) -> bool) -> u64 {
        if need == 0 || boundary == ReliefBoundary::InFlight {
            return 0;
        }
        self.reclaim_until(boundary, |state, exhausted, reclaimed, boundary| {
            if reclaimed >= need {
                return ReclaimStep::Done(reclaimed);
            }
            let candidates = state.reclaim_candidates(None, &of, false, exhausted, boundary, false);
            if let Some((id, reclaimer)) = candidates.into_iter().find_map(|c| match c.reclaim {
                CandidateReclaim::Backed(reclaimer) => Some((c.id, reclaimer)),
                CandidateReclaim::Unbacked => None,
            }) {
                return ReclaimStep::Reclaim { id, reclaimer, need: need - reclaimed, boundary };
            }
            ReclaimStep::Done(reclaimed)
        })
    }

    /// Whether reclaiming `need` bytes across caches matching `of` at
    /// `boundary` in exact `(value, kind, id)` order would touch
    /// `CacheKind::GraphSlots` (`IdleClass`) or `CacheKind::Prefix`.
    /// Pure read-only query; mutates no ledger state.
    pub fn reclaim_would_evict_graph_slots_or_prefix(
        &self,
        need: u64,
        boundary: ReliefBoundary,
        of: impl Fn(CacheKind) -> bool,
        prefix_bank_gated: bool,
    ) -> bool {
        if need == 0 || boundary == ReliefBoundary::InFlight {
            return false;
        }
        let state = self.state();
        let empty = BTreeSet::new();
        let read = state.reading(&self.store.identity, None);
        let releasable_spare = state.estimate_at(read, self.rank).releasable_spare();
        let candidates = state.reclaim_candidates(None, &of, false, &empty, boundary, prefix_bank_gated);
        would_touch_graph_slots_or_prefix(&candidates, need, releasable_spare)
    }

    /// Whether admitting `bytes` of `kind` via `claim_at` /
    /// `claim_within_reserve_excluding_bank` (`is_units == false`) or
    /// `claim_units` / `claim_units_excluding_bank` (`is_units == true`) would
    /// synchronously reclaim `CacheKind::GraphSlots` or `CacheKind::Prefix`.
    /// Pure read-only query; mutates no ledger state.
    pub fn claim_would_evict_graph_slots_or_prefix(
        &self,
        kind: CommittedKind,
        bytes: u64,
        allow_bank: bool,
        is_units: bool,
    ) -> bool {
        if bytes == 0 {
            return false;
        }
        let state = self.state();
        let empty = BTreeSet::new();
        let read = state.reading(&self.store.identity, None);
        let estimate = state.estimate_at(read, self.rank);
        let holding = Holding::Committed(kind);
        if is_units {
            let is_group_class = kind == CommittedKind::GroupClass;
            let yielding = move |ck: CacheKind| {
                matches!(ck, CacheKind::Spare | CacheKind::GraphSlots | CacheKind::Table)
                    || (allow_bank && ck == CacheKind::Bank)
                    || (is_group_class && matches!(ck, CacheKind::Prefix | CacheKind::Vision))
            };
            let hard_budget = if allow_bank {
                estimate.budget()
            } else {
                estimate.admission_reserve_ceiling()
            };
            let held_base = if allow_bank {
                estimate.held_now()
            } else {
                estimate.held_now().max(estimate.physical_resident())
            };
            let free = if allow_bank {
                state
                    .free_for(read, holding, 1, self.rank)
                    .min(state.free(read, 1, self.rank))
            } else {
                let raw_free = hard_budget
                    .saturating_sub(held_base)
                    .min(estimate.allocatable());
                raw_free.saturating_sub(estimate.guarantee()).min(raw_free)
            };
            let budget = estimate.budget();
            let need_held = held_base.saturating_add(bytes).saturating_sub(hard_budget);
            let need_alloc = estimate
                .allocated()
                .saturating_add(estimate.credited())
                .saturating_add(bytes)
                .saturating_sub(budget);
            let need_hard = bytes.saturating_sub(free).max(need_held).max(need_alloc);
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            let need_reserve = if reserve_ceiling < hard_budget {
                estimate
                    .held_now()
                    .saturating_add(bytes)
                    .saturating_sub(reserve_ceiling)
                    .max(
                        estimate
                            .physical_resident()
                            .saturating_add(bytes)
                            .saturating_sub(reserve_ceiling),
                    )
            } else {
                0
            };
            let need_backed = need_hard.max(need_reserve);
            let candidates = state.reclaim_candidates(
                None,
                &yielding,
                false,
                &empty,
                ReliefBoundary::Idle,
                is_group_class,
            );
            return would_touch_graph_slots_or_prefix(
                &candidates,
                need_backed,
                estimate.releasable_spare(),
            );
        }
        let budget = if allow_bank {
            estimate.budget()
        } else {
            estimate.admission_reserve_ceiling()
        };
        let held_now = estimate.held_now();
        let free = budget.saturating_sub(held_now);
        let beside = free.saturating_sub(estimate.guarantee()).min(free);
        let need_alloc = estimate
            .allocated()
            .saturating_add(estimate.credited())
            .saturating_add(bytes)
            .saturating_sub(budget);
        let need_budget_alloc = held_now.saturating_add(bytes).saturating_sub(budget);
        let need_room = bytes.saturating_sub(beside).max(need_budget_alloc);
        let need_reclaim = need_room.max(need_alloc);
        let need_reserve = if allow_bank {
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            if reserve_ceiling < budget {
                estimate
                    .physical_resident()
                    .saturating_add(bytes)
                    .saturating_sub(reserve_ceiling)
                    .max(held_now.saturating_add(bytes).saturating_sub(reserve_ceiling))
            } else {
                0
            }
        } else {
            0
        };
        let need_backed = need_reclaim.max(need_reserve);
        let of = move |ck: CacheKind| allow_bank || ck != CacheKind::Bank;
        let candidates = state.reclaim_candidates(
            None,
            &of,
            need_alloc > 0 || need_reserve > 0,
            &empty,
            ReliefBoundary::Idle,
            false,
        );
        would_touch_graph_slots_or_prefix(&candidates, need_backed, estimate.releasable_spare())
    }

    /// Whether [`Self::reserve_pool_alloc`] for `alloc_bytes` in `class`'s
    /// granule pool would synchronously reclaim `CacheKind::GraphSlots` or
    /// `CacheKind::Prefix`. Pure read-only query; mutates no ledger state.
    pub fn pool_alloc_would_evict_graph_slots_or_prefix(&self, class: PoolClass, alloc_bytes: u64) -> bool {
        if alloc_bytes == 0 {
            return false;
        }
        let state = self.state();
        let empty = BTreeSet::new();
        let key = PoolKey::of(class, self.rank);
        let shortfall = state.pool_shortfall_for_alloc(key, alloc_bytes);
        let read = state.reading(&self.store.identity, None);
        let estimate = state.estimate_at(read, self.rank);
        let budget = estimate.budget();
        let reserve_ceiling = estimate.admission_reserve_ceiling();
        let need_alloc = estimate
            .allocated()
            .saturating_add(estimate.credited())
            .saturating_add(alloc_bytes)
            .saturating_sub(budget);
        let reserve_alloc_need = if reserve_ceiling < budget {
            estimate
                .physical_resident()
                .saturating_add(alloc_bytes)
                .saturating_sub(reserve_ceiling)
        } else {
            0
        };
        let need_backed = if shortfall > 0 {
            let held_now = estimate.held_now();
            let free = budget.saturating_sub(held_now);
            let beside = free.saturating_sub(estimate.guarantee()).min(free);
            let need_budget_ext = held_now.saturating_add(shortfall).saturating_sub(budget);
            let need_room = shortfall.saturating_sub(beside).max(need_budget_ext);
            let need_reclaim = need_room.max(need_alloc);
            let need_reserve = if reserve_ceiling < budget {
                reserve_alloc_need.max(held_now.saturating_add(shortfall).saturating_sub(reserve_ceiling))
            } else {
                0
            };
            need_reclaim.max(need_reserve)
        } else {
            need_alloc.max(reserve_alloc_need)
        };
        if need_backed == 0 {
            return false;
        }
        let candidates = state.reclaim_candidates(
            Some(key),
            &|_| true,
            need_alloc > 0 || reserve_alloc_need > 0,
            &empty,
            ReliefBoundary::Idle,
            false,
        );
        would_touch_graph_slots_or_prefix(&candidates, need_backed, estimate.releasable_spare())
    }

    /// Hold up to `most` whole `unit`s of committed memory of `kind`,
    /// synchronously reclaiming eligible [`Reclaim::Backed`] cache OUTSIDE the
    /// ledger mutex via [`Self::reclaim_until`] before inserting the claim.
    ///
    /// When `allow_bank` is `false` (used by optional multi-place `GroupClass`
    /// while an elastic expert bank is 100% resident), `CacheKind::Bank` is
    /// excluded from yielding candidates and admission is bounded by
    /// [`Estimate::admission_reserve_ceiling`] so optional multi-place width
    /// never crosses into bank eviction.
    pub(super) fn admit_units(
        &self,
        kind: CommittedKind,
        unit: NonZeroU64,
        most: u64,
        allow_bank: bool,
    ) -> (EntryId, u64) {
        assert!(!matches!(kind, CommittedKind::Request(_)), "a request's state is reserved by its own path, never in units");
        let is_group_class = kind == CommittedKind::GroupClass;
        let yielding = move |ck: CacheKind| {
            matches!(ck, CacheKind::Spare | CacheKind::GraphSlots | CacheKind::Table)
                || (allow_bank && ck == CacheKind::Bank)
                || (is_group_class && matches!(ck, CacheKind::Prefix | CacheKind::Vision))
        };
        self.reclaim_until(ReliefBoundary::Idle, |state, exhausted, reclaimed, boundary| {
            let read = state.reading(&self.store.identity, None);
            let estimate = state.estimate_at(read, self.rank);
            let holding = Holding::Committed(kind);
            let hard_budget = if allow_bank {
                estimate.budget()
            } else {
                estimate.admission_reserve_ceiling()
            };
            let held_base = if allow_bank {
                estimate.held_now()
            } else {
                estimate.held_now().max(estimate.physical_resident())
            };
            let free = if allow_bank {
                state
                    .free_for(read, holding, most, self.rank)
                    .saturating_add(reclaimed)
                    .min(state.free(read, most, self.rank))
            } else {
                let raw_free = hard_budget
                    .saturating_sub(held_base)
                    .min(estimate.allocatable());
                raw_free
                    .saturating_sub(estimate.guarantee())
                    .saturating_add(reclaimed)
                    .min(raw_free)
            };
            let candidates = state.reclaim_candidates(None, &yielding, false, exhausted, boundary, is_group_class);
            let reclaimable_room: u64 = candidates.iter().map(|c| c.bytes).sum();
            let reclaimable_shed: u64 = candidates.iter().map(|c| c.releasing).sum::<u64>().min(estimate.shed());
            let held_overhang = held_base.saturating_sub(hard_budget);
            let cover = free
                .saturating_add(reclaimable_room)
                .saturating_add(reclaimable_shed)
                .saturating_sub(held_overhang);
            let unbacked_room: u64 = candidates
                .iter()
                .filter(|c| matches!(c.reclaim, CandidateReclaim::Unbacked))
                .map(|c| c.bytes)
                .sum();
            let units = most.min(cover / unit.get());
            let bytes = units * unit.get();
            if bytes == 0 {
                return ReclaimStep::Done((state.insert_for_rank(holding, 0, self.rank), 0));
            }
            let budget = estimate.budget();
            let need_held = held_base.saturating_add(bytes).saturating_sub(hard_budget);
            let need_alloc = estimate.allocated().saturating_add(estimate.credited()).saturating_add(bytes).saturating_sub(budget);
            let need_hard = bytes.saturating_sub(free).max(need_held).max(need_alloc);
            let reserve_ceiling = estimate.admission_reserve_ceiling();
            let need_reserve = if reserve_ceiling < hard_budget {
                estimate
                    .held_now()
                    .saturating_add(bytes)
                    .saturating_sub(reserve_ceiling)
                    .max(
                        estimate
                            .physical_resident()
                            .saturating_add(bytes)
                            .saturating_sub(reserve_ceiling),
                    )
            } else {
                0
            };
            let need_backed = need_hard.max(need_reserve);
            if need_backed == 0 {
                return ReclaimStep::Done((state.insert_for_rank(holding, bytes, self.rank), units));
            }
            if let Some((id, reclaimer, reclaim_boundary)) = candidates.into_iter().find_map(|c| match c.reclaim {
                CandidateReclaim::Backed(reclaimer) => {
                    // For `GroupClass`, invoke `Prefix` reclaimers with
                    // `ReliefBoundary::BankIdle` so `make_prefix_reclaimer`
                    // re-values after each eviction and stops once remaining
                    // retained prefixes outvalue `CacheKind::Bank`.
                    let b = if is_group_class && c.kind == CacheKind::Prefix {
                        ReliefBoundary::BankIdle
                    } else {
                        boundary
                    };
                    Some((c.id, reclaimer, b))
                }
                CandidateReclaim::Unbacked => None,
            }) {
                return ReclaimStep::Reclaim { id, reclaimer, need: need_backed, boundary: reclaim_boundary };
            }
            if need_hard == 0 {
                return ReclaimStep::Done((state.insert_for_rank(holding, bytes, self.rank), units));
            }
            // No live reclaimer remains: admit only as many units as free +
            // unbacked room (less any ceiling overhang) and physical `allocatable`
            // actually cover.
            let physical_room = free
                .saturating_add(unbacked_room)
                .saturating_sub(held_overhang)
                .min(estimate.allocatable());
            let physical_units = most.min(physical_room / unit.get());
            let physical_bytes = physical_units * unit.get();
            if physical_bytes == 0 {
                return ReclaimStep::Done((state.insert_for_rank(holding, 0, self.rank), 0));
            }
            let need_unbacked = physical_bytes.saturating_add(held_overhang).saturating_sub(free);
            let owed = state.give_unbacked(need_unbacked, &yielding, holding, self.rank, boundary, is_group_class);
            assert_eq!(owed, 0, "free and unbacked cache cover the units counted from them");
            ReclaimStep::Done((state.insert_for_rank(holding, physical_bytes, self.rank), physical_units))
        })
    }

    /// Draw `bytes` (of which `recurrent_bytes` belong to
    /// [`PoolClass::RecurrentState`]) for a request's state (`reserve` /
    /// `extend`): recomputes `drawn` from `slot` and `rem` atomically under
    /// the ledger lock on every [`Self::reclaim_until`] iteration, so `slot`
    /// is never read across a lock drop.
    pub(super) fn reclaim_and_draw(
        &self,
        slot: EntryId,
        into: Option<EntryId>,
        kind: CommittedKind,
        bytes: u64,
        recurrent_bytes: u64,
        prefix_transfer: (u64, u64),
    ) -> Result<EntryId, Short> {
        let history_bytes = bytes
            .checked_sub(recurrent_bytes)
            .expect("invariant violated: recurrent_bytes exceeds total state bytes");
        self.reclaim_until(ReliefBoundary::Idle, |state, exhausted, reclaimed, boundary| {
            let slot_total = state.entry(slot).bytes;
            let slot_rec = state.entry_recurrent_share(slot);
            let slot_hist = slot_total
                .checked_sub(slot_rec)
                .expect("invariant violated: request slot recurrent share exceeds slot bytes");
            let drawn_hist = slot_hist.min(history_bytes);
            let drawn_rec = slot_rec.min(recurrent_bytes);
            let drawn = drawn_hist + drawn_rec;
            let rem_hist = history_bytes - drawn_hist;
            let rem_rec = recurrent_bytes - drawn_rec;
            let rem = rem_hist + rem_rec;
            let beside = if rem == 0 {
                None
            } else {
                // Mandatory request state may draw through transient `others`
                // jitter (`allow_guarantee: true`) and is decoupled from the
                // elastic-cache `Boundary::cap` (`within_boundary: false`,
                // matching `claim_at`, `HistoryState`/`RecurrentState` `backing`,
                // and `reserve_pool_alloc`) so a stale elastic cap pinned under
                // standing OS pressure cannot refuse mandatory request KV state
                // while live `estimate.budget()` still has headroom (#698).
                // Optional elastic caches (`Bank`, `Table`, `Prefix`, `Grant`)
                // remain strictly bounded by `Boundary::cap` (>= `committed`).
                // Refusals caused by live supply remain `RefusalScope::Live`
                // (retryable 503) rather than permanent 400 (#620).
                let policy = AdmitPolicy {
                    at: None,
                    kind,
                    bytes: rem,
                    recurrent_bytes: rem_rec,
                    exact_alloc: None,
                    prefix_transfer: (prefix_transfer.0.min(rem_hist), prefix_transfer.1.min(rem_rec)),
                    of: |ck: CacheKind| !ck.valued(),
                    budget: AdmitBudget::Store,
                    within_boundary: false,
                    allow_guarantee: true,
                };
                match state.try_admit(&self.store.identity, self.rank, &policy, exhausted, reclaimed, boundary) {
                    ReclaimStep::Reclaim { id, reclaimer, need, boundary } => {
                        return ReclaimStep::Reclaim { id, reclaimer, need, boundary };
                    }
                    ReclaimStep::Done(Err(short)) => {
                        let estimate = state
                            .estimate(self.rank)
                            .expect("invariant violated: try_admit refused without a reading");
                        let structural_budget = estimate.structural_budget();
                        let live_budget = estimate.budget();
                        let scope = if state.committed.saturating_add(rem) > structural_budget {
                            let avail = drawn
                                .saturating_add(structural_budget.saturating_sub(state.committed));
                            RefusalScope::Structural { available: avail }
                        } else if state.committed.saturating_add(rem) > live_budget {
                            let avail = drawn
                                .saturating_add(live_budget.saturating_sub(state.committed));
                            RefusalScope::Live { available: avail }
                        } else {
                            RefusalScope::Live {
                                available: bytes.saturating_sub(short.over),
                            }
                        };
                        return ReclaimStep::Done(Err(Short {
                            required: bytes,
                            scope: Some(scope),
                            ..short
                        }));
                    }
                    ReclaimStep::Done(Ok(id)) => Some(id),
                }
            };
            state.resize_split(slot, slot_total - drawn, slot_rec - drawn_rec);
            let id = match into {
                Some(into) => {
                    let has = state.entry(into).bytes;
                    let has_rec = state.entry_recurrent_share(into);
                    state.resize_split(into, has + drawn, has_rec + drawn_rec);
                    into
                }
                None => state.insert_split(Holding::Committed(kind), drawn, drawn_rec, self.rank),
            };
            if let Some(beside) = beside {
                state.merge(beside, id);
            }
            if drawn > 0 {
                let lent = state.lent.entry(id).or_insert((slot, 0, 0));
                lent.1 += drawn;
                lent.2 += drawn_rec;
            }
            ReclaimStep::Done(Ok(id))
        })
    }
}

//! A store's authoritative record: its entries, pools, guarantees, totals,
//! and journaled lock guard.
//!
//! Completely workload-agnostic: contains zero ML domain concepts. Consumers
//! identify themselves via [`OwnerId`] / [`OwnerTag`], open granule pools by
//! [`PoolId`], and attach lending guarantees via [`GuaranteeId`].
//!
//! Every mutation of store totals runs through `pub(crate)` methods on
//! [`State`] under [`Store::lock`] (which journals net `Own { allocated,
//! wired }` changes on drop and verifies the change invariant after releasing
//! the mutex).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use seismic_topology::{ConstraintId, StoreIdentity};

use crate::observation::{Lag, PressureLevel};

use super::changes::{Changes, Sampled};
use super::grant::{Footprints, Granted};
use super::headroom::StoreReservePolicy;
use super::journal::{Journal, Own};
use super::pressure::Pressure;
use super::supply::{Boundary, Ceiling};

/// Which entry of a store.
pub type EntryId = u64;

/// An independent consumer/owner sharing a store (e.g. a model load, a mesh
/// rank, or a non-ML Seismic consumer).
///
/// Opaque by construction: minted uniquely by [`super::registry::Ledgers::mint_owner`]
/// so two unrelated clients never collide on `OwnerId` or `PoolId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnerId(u64);

impl OwnerId {
    /// Default / device-level owner for driver-owned allocations.
    pub const DEVICE: Self = Self(0);

    pub(crate) const fn mint(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// An owner-scoped opaque tag classifying an entry within its owner's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OwnerTag {
    pub owner: OwnerId,
    pub tag: u64,
}

impl OwnerTag {
    /// Device-owned allocations (contexts, staging, driver objects).
    pub const DEVICE: Self = Self {
        owner: OwnerId::DEVICE,
        tag: 0,
    };

    pub const fn new(owner: OwnerId, tag: u64) -> Self {
        Self { owner, tag }
    }
}

/// An owner-scoped granule pool handle within a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolId {
    pub owner: OwnerId,
    pub id: u64,
}

impl PoolId {
    pub const fn new(owner: OwnerId, id: u64) -> Self {
        Self { owner, id }
    }
}

/// Handle to a committed guarantee entry scoped to its physical store and
/// entry lifecycle that can lend covered pool capacity to child entries;
/// unused coverage returns to the guarantee when the child drops.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuaranteeId {
    pub(crate) store: StoreIdentity,
    pub(crate) entry: EntryId,
}

impl GuaranteeId {
    pub(crate) fn new(store: StoreIdentity, entry: EntryId) -> Self {
        Self { store, entry }
    }

    pub fn store(&self) -> &StoreIdentity {
        &self.store
    }

    pub fn entry(&self) -> EntryId {
        self.entry
    }
}

/// Generic reclaim tie-break / category class for cache entries.
///
/// Lower values are evicted first when per-byte [`Value`] is equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReclaimClass(pub u32);

impl ReclaimClass {
    /// Spare granules held by an open granule pool.
    pub const SPARE: Self = Self(0);
}

/// Generic classification of an entry in a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntryClass {
    /// Committed memory held by an owner.
    Committed(OwnerTag),
    /// Reclaimable cache memory held by an owner under a reclaim class.
    Cache(OwnerTag, ReclaimClass),
    /// A granule pool's own physical block entry. Its `bytes` are its spare
    /// granules (allocated minus pooled holdings drawing on it).
    Pool(PoolId),
}

impl EntryClass {
    pub const fn is_committed(self) -> bool {
        matches!(self, Self::Committed(_))
    }

    pub const fn is_cache(self) -> bool {
        matches!(self, Self::Cache(_, _))
    }

    pub const fn is_pool(self) -> bool {
        matches!(self, Self::Pool(_))
    }

    pub const fn owner(self) -> OwnerId {
        match self {
            Self::Committed(tag) | Self::Cache(tag, _) => tag.owner,
            Self::Pool(pool) => pool.owner,
        }
    }
}

/// What a cache or preemptible entry is worth per byte: finite and never
/// negative by construction, so it orders totally.
#[derive(Clone, Copy, Debug, Default)]
pub struct Value(f64);

impl Value {
    /// Nothing is lost when it goes.
    pub const NONE: Self = Self(0.0);

    /// `benefit` saved by holding `bytes`.
    ///
    /// # Panics
    /// Where `benefit` is negative or not finite.
    pub fn per_byte(benefit: f64, bytes: NonZeroU64) -> Self {
        assert!(
            benefit.is_finite() && benefit >= 0.0,
            "invariant violated: an entry's value benefit is {benefit}"
        );
        Self(benefit / bytes.get() as f64)
    }

    /// An entry of `bytes` whose rebuild costs `cost`, used `uses` times since
    /// it was retained.
    pub fn recompute(cost: f64, uses: u64, bytes: NonZeroU64) -> Self {
        Self::per_byte(cost * uses as f64, bytes)
    }

    /// Raw per-byte value.
    pub fn raw(self) -> f64 {
        self.0
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Value {}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Execution boundary at which a [`CacheReclaimer`] is invoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReliefBoundary {
    /// Mid-flight: only immediately freeable / unpinned cache may be released.
    InFlight,
    /// Idle / safe point: full synchronous shrink is permitted.
    Idle,
}

/// Outcome of a synchronous [`CacheReclaimer::reclaim`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimOutcome {
    /// Physically freed `bytes` back to the store/pool.
    Reclaimed(u64),
    /// Retired memory whose release is fenced on an in-flight completion;
    /// caller should wait on retirement wakeup rather than spinning.
    Pending,
    /// Reclaimer is already at its minimum floor and cannot free more now.
    AtFloor,
}

/// Error returned when a [`CacheReclaimer`] fails to free memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReclaimError(pub String);

impl std::fmt::Display for ReclaimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ReclaimError {}

/// Synchronous reclaimer callback invoked **outside** ledger locks to release
/// physical memory from a cache or pool entry.
pub trait CacheReclaimer: Send + Sync {
    fn reclaim(&self, need: u64, boundary: ReliefBoundary)
        -> Result<ReclaimOutcome, ReclaimError>;
}

/// Reclamation strategy registered for a cache or pool entry.
#[derive(Clone)]
pub enum Reclaim {
    /// Entry holds no physical allocations of its own and cannot shrink a
    /// backing pool.
    Unbacked,
    /// Entry is backed by a synchronous reclaimer that can physically release
    /// bytes when invoked outside the ledger lock.
    Backed(Weak<dyn CacheReclaimer>),
}

/// Behavioral properties of an entry that govern charging and pool floors
/// without leaking any domain-specific kinds into `seismic-memory`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryBehavior {
    /// If true, `Entry::remaining_claim_bytes` returns `None` (growing entry
    /// such as device-own or measurement work).
    pub unbounded_claim: bool,
    /// If true, freeing bytes does not shrink `entry.bytes` (reusable peak
    /// reservations such as upload windows or measurement headroom).
    pub reusable_peak: bool,
    /// If true, `Entry::take` before the store's first reading is recorded via
    /// `entry_took` rather than panicking (device bootstrap entries).
    pub allow_before_first_reading: bool,
    /// If true, pool draws on this entry physically pin pool blocks when
    /// computing releasable cache floors (false for logical guarantee slots).
    pub pins_pool_blocks: bool,
    /// Hardware residency priority hint in `[0.0, 1.0]`.
    pub residency_priority: f32,
}

impl EntryBehavior {
    pub const fn for_class(class: EntryClass) -> Self {
        match class {
            EntryClass::Committed(_) => Self {
                unbounded_claim: false,
                reusable_peak: false,
                allow_before_first_reading: false,
                pins_pool_blocks: true,
                residency_priority: 0.75,
            },
            EntryClass::Cache(_, _) => Self {
                unbounded_claim: false,
                reusable_peak: false,
                allow_before_first_reading: false,
                pins_pool_blocks: false,
                residency_priority: 0.1,
            },
            EntryClass::Pool(_) => Self {
                unbounded_claim: false,
                reusable_peak: true,
                allow_before_first_reading: false,
                pins_pool_blocks: false,
                residency_priority: 0.5,
            },
        }
    }

    /// Device-owned bootstrap/driver entry behavior.
    pub const fn device_own() -> Self {
        Self {
            unbounded_claim: true,
            reusable_peak: false,
            allow_before_first_reading: true,
            pins_pool_blocks: false,
            residency_priority: 0.75,
        }
    }
}

/// One holding of the process in one store: `bytes` held, `allocated` of them
/// allocated through its [`crate::entry::Entry`].
#[derive(Clone, Copy, Debug)]
pub struct EntryState {
    pub class: EntryClass,
    pub bytes: u64,
    pub allocated: u64,
    pub wired: u64,
    pub releasing: u64,
    pub releasing_taken: u64,
    pub reserved_floor: u64,
    pub value: Value,
    pub behavior: EntryBehavior,
}

/// One store's authoritative record, and the changes/pressure/footprints of
/// its scope.
///
/// Strong `Arc<Store>` references are held by every live [`Record`],
/// [`Holder`], [`Grant`], [`PressureWatch`], and [`Ledger`] so the store
/// outlives owner/device teardown until the last claim, charge, watch, or
/// deferred free finishes.
pub struct Store {
    pub(crate) identity: StoreIdentity,
    pub(crate) state: Mutex<State>,
    pub(crate) changes: Arc<Changes>,
    /// The OS's pressure events in the store (one watch per physical source).
    pub(crate) pressure: Arc<Pressure>,
    /// Where the footprints of grants' processes are read.
    pub(crate) footprints: Arc<dyn Footprints>,
    /// Owning [`LedgersInner`] authority, when this store belongs to a registry.
    /// No reference cycle: [`LedgersInner`] holds only `Weak<Store>`.
    pub(crate) registry: Option<Arc<super::registry::LedgersInner>>,
    /// Monotonic retirement epoch + condvar woken whenever bytes are freed,
    /// released, or reconciled back from releasing (outside the state lock).
    pub(crate) retire_epoch: Mutex<u64>,
    pub(crate) retire_wake: Condvar,
}

impl Store {
    /// Construct a new standalone store record in `changes`' scope.
    #[cfg(test)]
    pub(crate) fn new(
        identity: StoreIdentity,
        changes: Arc<Changes>,
        pressure: Arc<Pressure>,
        footprints: Arc<dyn Footprints>,
    ) -> Arc<Self> {
        Self::construct(identity, changes, pressure, footprints, None)
    }

    /// Construct a new store record owned by `registry`.
    pub(crate) fn new_in_registry(
        identity: StoreIdentity,
        changes: Arc<Changes>,
        pressure: Arc<Pressure>,
        footprints: Arc<dyn Footprints>,
        registry: Arc<super::registry::LedgersInner>,
    ) -> Arc<Self> {
        Self::construct(identity, changes, pressure, footprints, Some(registry))
    }

    fn construct(
        identity: StoreIdentity,
        changes: Arc<Changes>,
        pressure: Arc<Pressure>,
        footprints: Arc<dyn Footprints>,
        registry: Option<Arc<super::registry::LedgersInner>>,
    ) -> Arc<Self> {
        let is_host_ram = identity == StoreIdentity::HostRam;
        Arc::new(Self {
            identity,
            state: Mutex::new(State {
                is_host_ram,
                ..State::default()
            }),
            changes,
            pressure,
            footprints,
            registry,
            retire_epoch: Mutex::new(0),
            retire_wake: Condvar::new(),
        })
    }

    pub(crate) fn retire_epoch(&self) -> u64 {
        *self
            .retire_epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn notify_retired(&self) {
        let mut epoch = self
            .retire_epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *epoch = epoch.wrapping_add(1);
        drop(epoch);
        self.retire_wake.notify_all();
        if let Some(registry) = &self.registry {
            registry.notify_retired();
        }
    }

    pub(crate) fn wait_retired_since(&self, since: u64, timeout: Duration) -> bool {
        let guard = self
            .retire_epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (guard, _) = self
            .retire_wake
            .wait_timeout_while(guard, timeout, |epoch| *epoch == since)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard != since
    }

    pub fn identity(&self) -> &StoreIdentity {
        &self.identity
    }

    pub(crate) fn changes(&self) -> &Arc<Changes> {
        &self.changes
    }

    pub(crate) fn pressure(&self) -> &Arc<Pressure> {
        &self.pressure
    }

    /// Lock this store's state with automatic change journaling and post-unlock
    /// invariant verification.
    pub(crate) fn lock(&self) -> Locked<'_> {
        self.hold(self.state.lock().expect("ledger lock poisoned"))
    }

    /// Lock this store's state only if unpoisoned (used on `Drop` paths so a
    /// prior panic under the lock remains the primary report).
    pub(crate) fn unpoisoned(&self) -> Option<Locked<'_>> {
        self.state.lock().ok().map(|state| self.hold(state))
    }

    fn hold<'a>(&'a self, state: MutexGuard<'a, State>) -> Locked<'a> {
        let own = state.own();
        let held = state.held_now();
        let releasing = state.releasing;
        Locked {
            state,
            post_unlock: PostUnlock {
                store: self,
                verify_alone: false,
                notify_retired: false,
            },
            own,
            held,
            releasing,
        }
    }
}

/// A reading as the ledger estimated it: every figure of one sample's instant,
/// the process's own as the sample shows it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Read {
    pub(crate) at: Sampled,
    pub(crate) capacity: u64,
    pub(crate) total: u64,
    pub(crate) dedicated: u64,
    pub(crate) dedicated_free: u64,
    pub(crate) supply: i64,
    pub(crate) immediate_supply: i64,
    pub(crate) pinned_reserve: u64,
    pub(crate) cache_reserve: u64,
    pub(crate) policy: StoreReservePolicy,
    pub(crate) unit: u64,
    pub(crate) visible: u64,
    pub(crate) nonresident: u64,
    pub(crate) unobserved: u64,
    pub(crate) credited: u64,
    pub(crate) others: u64,
    pub(crate) rise: u64,
    pub(crate) peak_rise: u64,
    pub(crate) peak_rise_at: Instant,
    pub(crate) wired_rise: u64,
    pub(crate) peak_wired_rise: u64,
    pub(crate) peak_wired_rise_at: Instant,
    pub(crate) grant: Option<u64>,
    pub(crate) ceiling: Option<Ceiling>,
    pub(crate) unwired: u64,
    pub(crate) lag: Lag,
    pub(crate) shown: bool,
    pub(crate) pressure: Option<PressureLevel>,
    pub(crate) evicted_anon: u64,
    pub(crate) cap: Option<u64>,
    pub(crate) user_cap: Option<u64>,
    pub(crate) grows: bool,
}

impl Read {
    /// What the store's use held of the process's bytes at the reading:
    /// those the sample shows, less those out of RAM, reported or not, plus
    /// what its grants' processes hold of their grants.
    pub(crate) fn in_use(&self) -> u64 {
        self.visible
            .saturating_sub(self.nonresident)
            .saturating_sub(self.unobserved)
            .saturating_add(self.credited)
    }

    /// Process budget at this reading: `min(user_cap, grant, (in_use + supply).max(0))`.
    pub(crate) fn budget(&self) -> u64 {
        let from_supply = u64::try_from((i128::from(self.in_use()) + i128::from(self.supply)).max(0))
            .expect("a store's bytes fit u64");
        let base = match self.grant {
            Some(grant) => from_supply.min(grant),
            None => from_supply,
        };
        self.user_cap.map_or(base, |cap| base.min(cap))
    }

    /// Physical bytes the budget leaves beside what is currently allocated and
    /// credited to external grants.
    pub(crate) fn allocatable(&self, allocated: u64) -> u64 {
        self.budget()
            .saturating_sub(allocated.saturating_add(self.credited))
    }
}

/// The store's latest folded reading and the per-reading state that only
/// exists once at least one reading has been folded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FoldedReading {
    /// The latest reading, as the ledger estimated it.
    pub(crate) read: Read,
    /// Others' wired bytes at the latest reading that showed them, where the
    /// store has a wired ceiling.
    pub(crate) wired_others: Option<u64>,
    /// The latest reading a shortage was answered at: each reading is answered
    /// once.
    pub(crate) answered: Option<Sampled>,
}

/// A store's shortage persistence across readings: the instant of its first
/// reading short, none while it is not.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShortagePersistence {
    pub(crate) since: Option<Sampled>,
}

/// One granule pool's state in a store: its open pool (once opened) and the
/// sum of bytes held by pooled holdings drawing on it.
#[derive(Default)]
pub(crate) struct PoolSlot {
    pub(crate) pool: Option<Pool>,
    /// Sum of bytes held by pooled entries drawing on this pool.
    pub(crate) held: u64,
}

/// One of a store's granule pools: its physical block entry, its block
/// granularity, and its optional reclaimer owned for the pool's lifetime.
pub(crate) struct Pool {
    pub(crate) entry: EntryId,
    pub(crate) block: NonZeroU64,
    pub(crate) reclaimer: Option<Arc<dyn CacheReclaimer>>,
}

/// A store's entries and its latest reading. Totals are maintained atomically
/// with entries; no field is publicly writable.
#[derive(Default)]
pub(crate) struct State {
    pub(crate) is_host_ram: bool,
    pub(crate) held: BTreeMap<EntryId, EntryState>,
    next: EntryId,
    pub(crate) committed: u64,
    pub(crate) cache: u64,
    /// What entries' holders allocated of them, and what cache that yielded
    /// still releases: the process's memory a reading shows.
    pub(crate) allocated: u64,
    /// Of `allocated`, what the OS wires while the process holds it
    /// (`Wiring::Wired`).
    pub(crate) wired: u64,
    /// The most `allocated` has been since the last restart.
    pub(crate) high_water: u64,
    /// What cache yielded to claims in process and its holders have not freed
    /// yet.
    pub(crate) releasing: u64,
    /// Cache bytes grouped by generic [`ReclaimClass`].
    pub(crate) cache_by_class: BTreeMap<ReclaimClass, u64>,
    /// Per-entry pool draws: `entry_id -> [(PoolId, bytes)]`. Absent when the
    /// entry does not draw from any granule pool.
    pub(crate) pool_draws: HashMap<EntryId, Vec<(PoolId, u64)>>,
    /// Applicable [`ConstraintId`]s for each entry (derived from access path
    /// and wiring/commit kind, NOT the union of all paths on the store).
    pub(crate) entry_constraints: HashMap<EntryId, BTreeSet<ConstraintId>>,
    /// Sum of `entry.bytes` for live entries in this store carrying each
    /// [`ConstraintId`], maintained atomically with entries.
    pub(crate) constraint_held: BTreeMap<ConstraintId, u64>,
    /// Capacity lent from guarantee entries to child entries:
    /// `child_entry_id -> [(GuaranteeId, PoolId, bytes)]`. Returned to the
    /// guarantee entry when `child_entry_id` drops.
    pub(crate) lent: HashMap<EntryId, Vec<(GuaranteeId, PoolId, u64)>>,
    /// The grants, and the process each one's growth is credited from.
    pub(crate) grants: BTreeMap<EntryId, Granted>,
    /// The process's own changes no sample shows yet.
    pub(crate) journal: Journal,
    /// The latest folded reading and its per-reading state; none before the
    /// first reading.
    pub(crate) folded: Option<FoldedReading>,
    /// Where others' working set lies, from the store's paging signals.
    pub(crate) boundary: Boundary,
    /// The store's shortage persistence across readings.
    pub(crate) persistence: ShortagePersistence,
    /// The store's granule pool slots, keyed by owner-scoped [`PoolId`].
    pub(crate) pools: BTreeMap<PoolId, PoolSlot>,
    /// Moves on every change of the entries or a value.
    pub(crate) holdings: u64,
    /// Moves only when held or allocated bytes or attached child grants change.
    pub(crate) byte_holdings: u64,
    /// The readings folded in.
    pub(crate) readings: u64,
    /// A claim was refused since the latest reading: it waits for the next.
    pub(crate) waiting: bool,
    /// Of what is releasing, what claims took in process: held by them
    /// already. The rest was shed to a shortage, held by no entry and
    /// allocated still, so it is not free.
    pub(crate) taken: u64,
    /// The shortest interval between two readings across which others' memory
    /// moved.
    pub(crate) others_interval: Option<Duration>,
    /// Readings at which some of the process's bytes were neither in what the
    /// store used nor reported outside RAM by the OS.
    pub(crate) unobserved_readings: u64,
    /// Readings at which the process's bytes the store's use does not hold
    /// exceeded what an exact OS count of its bytes out of RAM allows.
    pub(crate) accounting_violations: u64,
    /// Readings at which the wire count showed less than the process wires.
    pub(crate) unwired_readings: u64,
    /// Reclamation strategy for every cache and pool entry.
    pub(crate) reclaim: HashMap<EntryId, Reclaim>,
}

/// Drop guard declared after [`Locked::state`] so its check runs only after
/// the [`MutexGuard`] has been released, keeping the ledger unpoisoned if the
/// out-of-change invariant assertion panics.
struct PostUnlock<'a> {
    store: &'a Store,
    verify_alone: bool,
    notify_retired: bool,
}

impl Drop for PostUnlock<'_> {
    fn drop(&mut self) {
        if self.notify_retired {
            self.store.notify_retired();
        }
        if !self.verify_alone || self.store.state.is_poisoned() {
            return;
        }
        assert!(
            self.store.changes.alone(),
            "invariant violated: an allocation change recorded outside a change of its memory"
        );
    }
}

/// A hold of a store's state: every change of what the process allocated that
/// one hold makes is journaled, net, as it ends, so no path that allocates or
/// frees escapes the journal.
pub(crate) struct Locked<'a> {
    /// Dropped first after [`Self::drop`] finishes, releasing the mutex before
    /// `post_unlock` runs its invariant check.
    state: MutexGuard<'a, State>,
    /// Dropped second, once the mutex is unlocked.
    post_unlock: PostUnlock<'a>,
    /// The process's own figures as the hold began.
    own: Own,
    /// Total held bytes as the hold began.
    held: u64,
    /// Releasing bytes as the hold began.
    releasing: u64,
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
    fn drop(&mut self) {
        let (before, now) = (self.own, self.state.own());
        if now.allocated < before.allocated
            || self.state.held_now() < self.held
            || self.state.releasing < self.releasing
        {
            self.post_unlock.notify_retired = true;
        }
        if before == now {
            return;
        }
        let changes = &self.post_unlock.store.changes;
        let open = changes.open_here();
        let number = open.unwrap_or_else(|| changes.begin(false).number);
        self.state.journal.record(number, changes.now(), before, now);
        self.post_unlock.verify_alone = open.is_none();
    }
}

fn apply_delta(total: &mut u64, amount: u64, add: bool) {
    *total = if add {
        total
            .checked_add(amount)
            .expect("a store's bytes fit u64")
    } else {
        total
            .checked_sub(amount)
            .expect("a total holds its entries")
    };
}

/// Normalize a slice of `(PoolId, bytes)` draws by combining duplicates and
/// stripping zero-byte entries.
fn normalize_draws(draws: &[(PoolId, u64)]) -> Vec<(PoolId, u64)> {
    let mut out: Vec<(PoolId, u64)> = Vec::with_capacity(draws.len());
    for &(pool_id, bytes) in draws {
        if bytes == 0 {
            continue;
        }
        if let Some((_, existing)) = out.iter_mut().find(|(id, _)| *id == pool_id) {
            *existing = existing
                .checked_add(bytes)
                .expect("pool draw bytes fit u64");
        } else {
            out.push((pool_id, bytes));
        }
    }
    out
}

impl State {
    /// The process's own figures in the store now.
    pub(crate) fn own(&self) -> Own {
        Own {
            allocated: self.allocated,
            wired: self.wired,
        }
    }

    /// Bytes currently held across committed + cache + un-taken shed releasing.
    pub(crate) fn held_now(&self) -> u64 {
        let shed = self.releasing.saturating_sub(self.taken);
        self.committed
            .saturating_add(self.cache)
            .saturating_add(shed)
    }

    /// Current room left by the latest folded reading beyond committed +
    /// guarantee (0 before first reading).
    pub(crate) fn room_now(&self) -> u64 {
        let Some(folded) = self.folded else {
            return 0;
        };
        let r = folded.read;
        let bound = match r.cap {
            Some(cap) => r.budget().min(cap),
            None => r.budget(),
        };
        bound.saturating_sub(self.committed.saturating_add(r.rise).saturating_add(r.credited))
    }

    /// Current free room (excluding cache, committed, shed, guarantee, and
    /// credited grants) at the latest folded reading.
    pub(crate) fn free_room_now(&self) -> u64 {
        let Some(folded) = self.folded else {
            return 0;
        };
        let r = folded.read;
        let bound = match r.cap {
            Some(cap) => r.budget().min(cap),
            None => r.budget(),
        };
        bound.saturating_sub(self.held_now().saturating_add(r.rise).saturating_add(r.credited))
    }

    /// The open granule pool of `pool_id`, if opened.
    pub(crate) fn pool(&self, pool_id: PoolId) -> Option<&Pool> {
        self.pools.get(&pool_id).and_then(|slot| slot.pool.as_ref())
    }

    /// Mutable access to the open granule pool of `pool_id`, if opened.
    pub(crate) fn pool_mut(&mut self, pool_id: PoolId) -> Option<&mut Pool> {
        self.pools
            .get_mut(&pool_id)
            .and_then(|slot| slot.pool.as_mut())
    }

    /// Whether entry `id` draws from one or more granule pools.
    pub(crate) fn is_pooled(&self, id: EntryId) -> bool {
        self.pool_draws
            .get(&id)
            .is_some_and(|draws| !draws.is_empty())
    }

    /// The pool draws of entry `id` (empty slice if not pooled).
    pub(crate) fn entry_pool_draws(&self, id: EntryId) -> &[(PoolId, u64)] {
        self.pool_draws.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The store's block granularity: the largest open pool's block size, or
    /// the largest non-pooled cache entry where no pool is open (`0` when
    /// neither exists).
    ///
    /// # Panics
    /// Where a pooled entry holds bytes in a pool that never opened.
    pub(crate) fn block_unit(&self) -> u64 {
        for (&id, entry) in &self.held {
            if entry.bytes > 0 {
                for &(pool_id, draw) in self.entry_pool_draws(id) {
                    if draw > 0 {
                        assert!(
                            self.pool(pool_id).is_some(),
                            "invariant violated: {:?} ({draw} bytes) held in a store whose {pool_id:?} pool never opened",
                            entry.class,
                        );
                    }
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
                    .iter()
                    .filter(|(&id, entry)| entry.class.is_cache() && !self.is_pooled(id))
                    .map(|(_, entry)| entry.bytes)
                    .max()
            })
            .unwrap_or(0)
    }

    /// What one pressure event lowers B by: one block of the store's pool (or
    /// largest non-pooled cache entry), bounded by the cache currently held.
    pub(crate) fn unit(&self) -> u64 {
        self.block_unit().min(self.cache)
    }

    /// What pooled holdings of `pool_id` hold: the granules the pool's
    /// allocation serves.
    pub(crate) fn pooled_held(&self, pool_id: PoolId) -> u64 {
        self.pools.get(&pool_id).map_or(0, |slot| slot.held)
    }

    /// The spare granules `pool_id`'s pool allocating `allocated` holds: what
    /// no pooled holding of its slot holds of it.
    pub(crate) fn spare_at(&self, pool_id: PoolId, allocated: u64) -> u64 {
        allocated.saturating_sub(self.pooled_held(pool_id))
    }

    /// The free granules of `pool_id`: its entry's bytes, none before it
    /// opens.
    pub(crate) fn spare_of(&self, pool_id: PoolId) -> u64 {
        self.pool(pool_id)
            .map_or(0, |pool| self.held[&pool.entry].bytes)
    }

    /// Keep `pool_id`'s pool entry holding its spare granules: what it
    /// allocated that no pooled holding of its slot holds.
    pub(crate) fn repool(&mut self, pool_id: PoolId) {
        let Some(entry_id) = self.pool(pool_id).map(|pool| pool.entry) else {
            return;
        };
        let entry = self.held[&entry_id];
        let spare = self.spare_at(pool_id, entry.allocated);
        if spare != entry.bytes {
            if let Some(constraints) = self.entry_constraints.get(&entry_id).cloned() {
                self.count_constraint_totals(&constraints, entry.bytes, false);
                self.count_constraint_totals(&constraints, spare, true);
            }
            self.count_totals(entry.class, entry.bytes, &[], false);
            self.count_totals(entry.class, spare, &[], true);
            self.entry(entry_id).bytes = spare;
        }
    }

    /// `bytes` of `pool_id`'s granules a yield let go of: allocated still,
    /// held no more, until the pool frees them (`entry_freed`).
    pub(crate) fn release_pooled(&mut self, pool_id: PoolId, bytes: u64, taken: bool) {
        let Some(entry_id) = self.pool(pool_id).map(|pool| pool.entry) else {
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
        self.repool(pool_id);
    }

    /// Bytes currently releasing on `pool_id`'s pool entry (0 before it opens).
    pub(crate) fn pool_releasing(&self, pool_id: PoolId) -> u64 {
        self.pool(pool_id)
            .map_or(0, |pool| self.held[&pool.entry].releasing)
    }

    /// Reconcile any unreleasable residual `releasing` bytes on `pool_id`'s
    /// pool entry back into `allocated` (and spare pool granules via
    /// [`Self::repool`]).
    pub(crate) fn reconcile_pool_releasing(&mut self, pool_id: PoolId) -> u64 {
        let Some(entry_id) = self.pool(pool_id).map(|pool| pool.entry) else {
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
        self.repool(pool_id);
        releasing
    }

    /// Account for `bytes` of entry `id`'s `releasing` bytes being freed or
    /// restored: what claims took from this entry goes first.
    pub(crate) fn release_from_entry(&mut self, id: EntryId, bytes: u64) {
        let entry = self.entry(id);
        let taken = bytes.min(entry.releasing_taken);
        entry.releasing -= bytes;
        entry.releasing_taken -= taken;
        self.released(bytes, taken);
    }

    /// `releasing` bytes (of which `taken` were taken by claims in process)
    /// left `self.releasing`.
    pub(crate) fn released(&mut self, releasing: u64, taken: u64) {
        self.releasing -= releasing;
        self.taken -= taken;
    }

    /// Maximum net bytes evicting entries matching `is_target` can actually
    /// release from `held()` across all pools they draw from, honoring each
    /// pool's physical block floor (`pinned_physical.div_ceil(block) * block`)
    /// and whether any matching entry on that pool is [`Reclaim::Backed`].
    pub(crate) fn releasable_bytes(&self, is_target: impl Fn(EntryId, &EntryState) -> bool) -> u64 {
        compute_releasable_bytes(
            self.held.iter().map(|(&id, entry)| ReleasableEntry {
                class: entry.class,
                bytes: entry.bytes,
                draws: self.entry_pool_draws(id),
                has_backed: matches!(self.reclaim.get(&id), Some(Reclaim::Backed(_))),
                pins_pool_blocks: entry.behavior.pins_pool_blocks,
                is_target: is_target(id, entry),
            }),
            |pool_id| {
                self.pool(pool_id).map(|pool| ReleasablePoolInfo {
                    allocated: self.held[&pool.entry].allocated,
                    held: self.pooled_held(pool_id),
                    block: pool.block.get(),
                })
            },
        )
    }

    fn count_totals(
        &mut self,
        class: EntryClass,
        bytes: u64,
        draws: &[(PoolId, u64)],
        add: bool,
    ) {
        self.holdings += 1;
        self.byte_holdings += 1;
        match class {
            EntryClass::Committed(_) => {
                apply_delta(&mut self.committed, bytes, add);
            }
            EntryClass::Cache(_, reclaim_class) => {
                apply_delta(&mut self.cache, bytes, add);
                let bucket = self.cache_by_class.entry(reclaim_class).or_default();
                apply_delta(bucket, bytes, add);
                if *bucket == 0 {
                    self.cache_by_class.remove(&reclaim_class);
                }
            }
            EntryClass::Pool(_) => {
                apply_delta(&mut self.cache, bytes, add);
                let bucket = self.cache_by_class.entry(ReclaimClass::SPARE).or_default();
                apply_delta(bucket, bytes, add);
                if *bucket == 0 {
                    self.cache_by_class.remove(&ReclaimClass::SPARE);
                }
            }
        }
        if !class.is_pool() {
            for &(pool_id, draw) in draws {
                if draw == 0 {
                    continue;
                }
                let held = &mut self.pools.entry(pool_id).or_default().held;
                apply_delta(held, draw, add);
                self.repool(pool_id);
            }
        }
    }

    fn count_constraint_totals(
        &mut self,
        constraints: &BTreeSet<ConstraintId>,
        bytes: u64,
        add: bool,
    ) {
        if bytes == 0 || constraints.is_empty() {
            return;
        }
        for cid in constraints {
            let bucket = self.constraint_held.entry(cid.clone()).or_default();
            apply_delta(bucket, bytes, add);
            if *bucket == 0 {
                self.constraint_held.remove(cid);
            }
        }
    }

    pub(crate) fn entry_constraints(&self, id: EntryId) -> Option<&BTreeSet<ConstraintId>> {
        self.entry_constraints.get(&id)
    }

    pub(crate) fn constraint_held(&self, cid: &ConstraintId) -> u64 {
        self.constraint_held.get(cid).copied().unwrap_or(0)
    }

    /// Insert a new entry with `class`, `bytes`, `pool_draws`, and `behavior`
    /// (with no extra path constraints).
    pub(crate) fn insert(
        &mut self,
        class: EntryClass,
        bytes: u64,
        pool_draws: &[(PoolId, u64)],
        behavior: EntryBehavior,
    ) -> EntryId {
        self.insert_with_constraints(class, bytes, pool_draws, BTreeSet::new(), behavior)
    }

    /// Insert a new entry with `class`, `bytes`, `pool_draws`, applicable
    /// `constraints`, and `behavior`.
    ///
    /// # Panics
    /// If `pool_draws` is non-empty and its byte sum does not equal `bytes`,
    /// or if `EntryClass::Pool(_)` is given non-empty `pool_draws`.
    pub(crate) fn insert_with_constraints(
        &mut self,
        class: EntryClass,
        bytes: u64,
        pool_draws: &[(PoolId, u64)],
        mut constraints: BTreeSet<ConstraintId>,
        behavior: EntryBehavior,
    ) -> EntryId {
        if self.is_host_ram {
            constraints.insert(ConstraintId::HostRam);
        }
        let draws = normalize_draws(pool_draws);
        if !draws.is_empty() {
            assert!(
                !class.is_pool(),
                "invariant violated: a pool's own entry cannot carry pool_draws"
            );
            let sum: u64 = draws
                .iter()
                .try_fold(0u64, |acc, &(_, b)| acc.checked_add(b))
                .expect("pool draws overflow");
            assert_eq!(
                sum, bytes,
                "invariant violated: pool_draws sum {sum} != entry bytes {bytes}"
            );
        }
        let id = self.next;
        self.next += 1;
        self.held.insert(
            id,
            EntryState {
                class,
                bytes,
                allocated: 0,
                wired: 0,
                releasing: 0,
                releasing_taken: 0,
                reserved_floor: 0,
                value: Value::NONE,
                behavior,
            },
        );
        if !draws.is_empty() {
            self.pool_draws.insert(id, draws.clone());
        }
        if !constraints.is_empty() {
            self.count_constraint_totals(&constraints, bytes, true);
            self.entry_constraints.insert(id, constraints);
        }
        self.count_totals(class, bytes, &draws, true);
        id
    }

    /// Open a granule pool `pool_id` with block granularity `block`.
    ///
    /// # Panics
    /// If `pool_id` is already open in this store.
    pub(crate) fn open_pool(&mut self, pool_id: PoolId, block: NonZeroU64) -> EntryId {
        assert!(
            self.pool(pool_id).is_none(),
            "invariant violated: store opens a second {pool_id:?} pool"
        );
        let entry = self.insert(
            EntryClass::Pool(pool_id),
            0,
            &[],
            EntryBehavior::for_class(EntryClass::Pool(pool_id)),
        );
        self.pools.entry(pool_id).or_default().pool = Some(Pool {
            entry,
            block,
            reclaimer: None,
        });
        entry
    }

    /// Entry `id`'s holder has `allocated` of its bytes allocated now, the
    /// store's total with it.
    pub(crate) fn allocate(&mut self, id: EntryId, allocated: u64) {
        self.holdings += 1;
        self.byte_holdings += 1;
        let entry = *self.entry(id);
        let pooled = self.is_pooled(id);
        match entry.class {
            EntryClass::Pool(_) => {}
            class => {
                assert!(
                    !pooled || allocated == 0,
                    "invariant violated: {class:?} allocates its own bytes; its pool entry allocates its granules"
                );
                assert!(
                    allocated <= entry.bytes,
                    "invariant violated: an entry's holder allocates {allocated} of its {} bytes",
                    entry.bytes
                );
            }
        }
        assert!(
            entry.wired <= allocated + entry.releasing,
            "invariant violated: an entry allocates {allocated} bytes beside {} releasing, short of its {} wired",
            entry.releasing,
            entry.wired
        );
        self.allocated = (self.allocated - entry.allocated)
            .checked_add(allocated)
            .expect("a store's bytes fit u64");
        self.high_water = self.high_water.max(self.allocated);
        self.entry(id).allocated = allocated;
        if let EntryClass::Pool(pool_id) = entry.class {
            self.repool(pool_id);
        }
    }

    pub(crate) fn entry(&mut self, id: EntryId) -> &mut EntryState {
        self.held
            .get_mut(&id)
            .expect("a holder's entry is in its ledger")
    }

    /// Cache or pool entry `id` yields `bytes` to a claim in process, or to a
    /// shortage.
    ///
    /// For pooled cache entries, `within` means yielding to another pooled
    /// claim on the same pool(s) (granules stay allocated in the pool);
    /// otherwise the pool's allocated bytes transition to `releasing`.
    pub(crate) fn yields(&mut self, id: EntryId, bytes: u64, within: bool, taken: bool) {
        let entry = *self.entry(id);
        match entry.class {
            EntryClass::Pool(_) if within => return,
            EntryClass::Pool(pool_id) => {
                self.release_pooled(pool_id, bytes, taken);
                return;
            }
            EntryClass::Cache(_, _) if self.is_pooled(id) => {
                let old_draws = self.pool_draws.get(&id).cloned().unwrap_or_default();
                let mut remaining = bytes;
                let mut new_draws = Vec::with_capacity(old_draws.len());
                let mut yielded_by_pool = Vec::new();
                for (pool_id, draw) in old_draws {
                    let take = draw.min(remaining);
                    remaining -= take;
                    if take > 0 {
                        yielded_by_pool.push((pool_id, take));
                    }
                    if draw > take {
                        new_draws.push((pool_id, draw - take));
                    }
                }
                assert_eq!(
                    remaining, 0,
                    "invariant violated: yielding {bytes} bytes exceeds pooled entry draws"
                );
                let has = entry.bytes;
                self.resize_with_draws(id, has - bytes, &new_draws);
                if !within {
                    for (pool_id, take) in yielded_by_pool {
                        self.release_pooled(pool_id, take, taken);
                    }
                }
                return;
            }
            EntryClass::Cache(_, _) => {}
            EntryClass::Committed(_) => unreachable!("only cache or pool yields"),
        }
        let entry = self.entry(id);
        entry.bytes -= bytes;
        let released = entry.allocated.saturating_sub(entry.bytes);
        entry.allocated -= released;
        entry.releasing += released;
        let class = entry.class;
        self.count_totals(class, bytes, &[], false);
        if let Some(constraints) = self.entry_constraints.get(&id).cloned() {
            self.count_constraint_totals(&constraints, bytes, false);
        }
        self.releasing += released;
        if taken && released > 0 {
            self.entry(id).releasing_taken += released;
            self.taken += released;
        }
    }

    /// Resize non-pooled (or single-pool) entry `id` to `bytes`.
    pub(crate) fn resize(&mut self, id: EntryId, bytes: u64) {
        let draws = self.pool_draws.get(&id).cloned().unwrap_or_default();
        if draws.is_empty() {
            self.resize_with_draws(id, bytes, &[]);
        } else {
            assert_eq!(
                draws.len(),
                1,
                "invariant violated: resize() called on multi-pool entry {id}; use resize_with_draws"
            );
            let pool_id = draws[0].0;
            let next = if bytes == 0 {
                Vec::new()
            } else {
                vec![(pool_id, bytes)]
            };
            self.resize_with_draws(id, bytes, &next);
        }
    }

    /// Resize entry `id` to `bytes` with explicit `new_draws` (must sum to
    /// `bytes` when non-empty).
    pub(crate) fn resize_with_draws(
        &mut self,
        id: EntryId,
        bytes: u64,
        new_draws: &[(PoolId, u64)],
    ) {
        let next_draws = normalize_draws(new_draws);
        if !next_draws.is_empty() {
            let sum: u64 = next_draws
                .iter()
                .try_fold(0u64, |acc, &(_, b)| acc.checked_add(b))
                .expect("pool draws overflow");
            assert_eq!(
                sum, bytes,
                "invariant violated: pool_draws sum {sum} != resized bytes {bytes}"
            );
        }
        let entry = *self.entry(id);
        let old_draws = self.pool_draws.get(&id).cloned().unwrap_or_default();
        let constraints = self.entry_constraints.get(&id).cloned();
        if entry.allocated > bytes {
            self.allocate(id, bytes);
        }
        self.count_totals(entry.class, entry.bytes, &old_draws, false);
        if let Some(ref c) = constraints {
            self.count_constraint_totals(c, entry.bytes, false);
        }
        if next_draws.is_empty() {
            self.pool_draws.remove(&id);
        } else {
            self.pool_draws.insert(id, next_draws.clone());
        }
        self.count_totals(entry.class, bytes, &next_draws, true);
        if let Some(ref c) = constraints {
            self.count_constraint_totals(c, bytes, true);
        }
        let entry = self.entry(id);
        entry.bytes = bytes;
        entry.reserved_floor = entry.reserved_floor.min(bytes);
    }

    /// Lend `bytes` of `pool_id` from guarantee `guarantee` to child entry
    /// `child`. On `child`'s release, the lent bytes return automatically to
    /// `guarantee` (if `guarantee` is still live).
    pub(crate) fn lend_from(
        &mut self,
        child: EntryId,
        guarantee: GuaranteeId,
        pool_id: PoolId,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let slot_id = guarantee.entry;
        let slot_entry = *self.entry(slot_id);
        let mut slot_draws = self.pool_draws.get(&slot_id).cloned().unwrap_or_default();
        let draw = slot_draws
            .iter_mut()
            .find(|(id, _)| *id == pool_id)
            .expect("invariant violated: guarantee does not hold pool being lent");
        assert!(
            draw.1 >= bytes,
            "invariant violated: lending {bytes} bytes from guarantee holding {} in {pool_id:?}",
            draw.1
        );
        draw.1 -= bytes;
        self.resize_with_draws(slot_id, slot_entry.bytes - bytes, &slot_draws);

        let child_entry = *self.entry(child);
        let mut child_draws = self.pool_draws.get(&child).cloned().unwrap_or_default();
        child_draws.push((pool_id, bytes));
        self.resize_with_draws(child, child_entry.bytes + bytes, &child_draws);

        let loans = self.lent.entry(child).or_default();
        if let Some((_, _, existing)) = loans
            .iter_mut()
            .find(|(g, p, _)| *g == guarantee && *p == pool_id)
        {
            *existing += bytes;
        } else {
            loans.push((guarantee, pool_id, bytes));
        }
    }

    /// Entry `from`'s unallocated bytes, pool draws, loans, and constraints
    /// join committed entry `into`.
    pub(crate) fn merge(&mut self, from: EntryId, into: EntryId) {
        let from_pooled = self.is_pooled(from);
        let into_pooled = self.is_pooled(into);
        assert_eq!(
            from_pooled, into_pooled,
            "invariant violated: cannot merge pooled ({from_pooled}) and non-pooled ({into_pooled}) claims"
        );
        let from_peek = self
            .held
            .get(&from)
            .copied()
            .expect("a taken entry is in its ledger");
        assert_eq!(
            from_peek.allocated, 0,
            "invariant violated: State::merge requires unallocated source entry (had {} allocated)",
            from_peek.allocated
        );
        assert_eq!(
            from_peek.releasing, 0,
            "invariant violated: State::merge requires non-releasing source entry (had {} releasing)",
            from_peek.releasing
        );
        assert_eq!(
            from_peek.wired, 0,
            "invariant violated: State::merge requires unwired source entry (had {} wired)",
            from_peek.wired
        );
        let from_draws = self.pool_draws.remove(&from).unwrap_or_default();
        let from_loans = self.lent.remove(&from).unwrap_or_default();
        let from_constraints = self.entry_constraints.remove(&from).unwrap_or_default();
        let from_entry = self
            .held
            .remove(&from)
            .expect("a taken entry is in its ledger");
        let into_bytes = self.held[&into].bytes;
        let into_constraints = self.entry_constraints.remove(&into).unwrap_or_default();
        if !from_constraints.is_empty() {
            self.count_constraint_totals(&from_constraints, from_entry.bytes, false);
        }
        if !into_constraints.is_empty() {
            self.count_constraint_totals(&into_constraints, into_bytes, false);
        }
        let mut merged_constraints = into_constraints;
        merged_constraints.extend(from_constraints);
        let merged_bytes = into_bytes
            .checked_add(from_entry.bytes)
            .expect("invariant violated: merged entry bytes overflow u64");
        if !merged_constraints.is_empty() {
            self.count_constraint_totals(&merged_constraints, merged_bytes, true);
            self.entry_constraints.insert(into, merged_constraints);
        }
        if !from_draws.is_empty() {
            let mut into_draws = self.pool_draws.remove(&into).unwrap_or_default();
            into_draws.extend(from_draws);
            self.pool_draws.insert(into, normalize_draws(&into_draws));
        }
        if !from_loans.is_empty() {
            let loans = self.lent.entry(into).or_default();
            for (g, p, b) in from_loans {
                if let Some((_, _, existing)) =
                    loans.iter_mut().find(|(eg, ep, _)| *eg == g && *ep == p)
                {
                    *existing += b;
                } else {
                    loans.push((g, p, b));
                }
            }
        }
        let into = self.entry(into);
        into.bytes = merged_bytes;
        into.allocated += from_entry.allocated;
        into.wired += from_entry.wired;
        self.holdings += 1;
        self.byte_holdings += 1;
    }

    /// Entry `id` changes classification to `class` (keeping its bytes and
    /// pool draws intact).
    pub(crate) fn turn(&mut self, id: EntryId, class: EntryClass, behavior: EntryBehavior) {
        assert!(
            !class.is_pool(),
            "invariant violated: an entry cannot turn into EntryClass::Pool"
        );
        let entry = *self.entry(id);
        assert!(
            !entry.class.is_pool(),
            "invariant violated: a pool entry cannot turn into {class:?}"
        );
        let draws = self.pool_draws.get(&id).cloned().unwrap_or_default();
        self.count_totals(entry.class, entry.bytes, &draws, false);
        self.count_totals(class, entry.bytes, &draws, true);
        let entry = self.entry(id);
        entry.class = class;
        entry.behavior = behavior;
        if !class.is_committed() {
            entry.reserved_floor = 0;
        }
    }

    /// Entry `id` was let go: its bytes are free, and any capacity lent from
    /// live guarantees returns to them.
    pub(crate) fn release(&mut self, id: EntryId) {
        for slot in self.pools.values_mut() {
            if slot.pool.as_ref().is_some_and(|pool| pool.entry == id) {
                slot.pool = None;
            }
        }
        self.reclaim.remove(&id);
        let draws = self.pool_draws.remove(&id).unwrap_or_default();
        let constraints = self.entry_constraints.remove(&id).unwrap_or_default();
        let entry = self
            .held
            .remove(&id)
            .expect("a holder's entry is in its ledger");
        self.allocated -= entry.allocated + entry.releasing;
        self.wired -= entry.wired;
        self.released(entry.releasing, entry.releasing_taken);
        self.grants.remove(&id);
        self.count_totals(entry.class, entry.bytes, &draws, false);
        self.count_constraint_totals(&constraints, entry.bytes, false);
        self.pools
            .retain(|_, slot| slot.pool.is_some() || slot.held > 0);

        // Return any lent pool capacity back to live guarantees.
        if let Some(loans) = self.lent.remove(&id) {
            for (guarantee, pool_id, drawn) in loans {
                let slot_id = guarantee.entry;
                if !self.held.contains_key(&slot_id) || drawn == 0 {
                    continue;
                }
                let has = self.held[&slot_id].bytes;
                let mut slot_draws = self.pool_draws.get(&slot_id).cloned().unwrap_or_default();
                slot_draws.push((pool_id, drawn));
                self.resize_with_draws(slot_id, has + drawn, &slot_draws);
            }
        }
    }
}

pub(crate) struct ReleasableEntry<'a> {
    pub(crate) class: EntryClass,
    pub(crate) bytes: u64,
    pub(crate) draws: &'a [(PoolId, u64)],
    pub(crate) has_backed: bool,
    pub(crate) pins_pool_blocks: bool,
    pub(crate) is_target: bool,
}

pub(crate) struct ReleasablePoolInfo {
    pub(crate) allocated: u64,
    pub(crate) held: u64,
    pub(crate) block: u64,
}

/// Shared pool-aware releasable-bytes calculation used by both
/// [`State::releasable_bytes`] and [`super::view::StoreSnapshot::releasable_bytes`].
///
/// Routes both pooled holdings (`pool_draws`) and pool spare entries
/// (`EntryClass::Pool(pool_id)`) through each pool's physical block floor
/// (`pinned_physical.div_ceil(block) * block`), keeping pooled target bytes
/// distinct from spare target bytes so `other_held` never double-subtracts.
pub(crate) fn compute_releasable_bytes<'a>(
    entries: impl IntoIterator<Item = ReleasableEntry<'a>>,
    pool_info: impl Fn(PoolId) -> Option<ReleasablePoolInfo>,
) -> u64 {
    struct PoolAccum {
        pool_id: PoolId,
        target_pooled: u64,
        target_spare: u64,
        has_backed: bool,
        pinned_physical: u64,
    }
    let entries: Vec<ReleasableEntry<'a>> = entries.into_iter().collect();
    let mut by_pool: Vec<PoolAccum> = Vec::new();
    let mut unpooled = 0u64;
    let mut total_target = 0u64;

    for entry in &entries {
        if entry.bytes == 0 || !entry.is_target {
            continue;
        }
        total_target = total_target.saturating_add(entry.bytes);
        if let EntryClass::Pool(pool_id) = entry.class {
            if let Some(acc) = by_pool.iter_mut().find(|a| a.pool_id == pool_id) {
                acc.target_spare = acc.target_spare.saturating_add(entry.bytes);
                acc.has_backed |= entry.has_backed;
            } else {
                by_pool.push(PoolAccum {
                    pool_id,
                    target_pooled: 0,
                    target_spare: entry.bytes,
                    has_backed: entry.has_backed,
                    pinned_physical: 0,
                });
            }
        } else if entry.draws.is_empty() {
            unpooled = unpooled.saturating_add(entry.bytes);
        } else {
            for &(pool_id, bytes) in entry.draws {
                if let Some(acc) = by_pool.iter_mut().find(|a| a.pool_id == pool_id) {
                    acc.target_pooled = acc.target_pooled.saturating_add(bytes);
                    acc.has_backed |= entry.has_backed;
                } else {
                    by_pool.push(PoolAccum {
                        pool_id,
                        target_pooled: bytes,
                        target_spare: 0,
                        has_backed: entry.has_backed,
                        pinned_physical: 0,
                    });
                }
            }
        }
    }
    if total_target == 0 {
        return 0;
    }
    if !by_pool.is_empty() {
        for entry in &entries {
            if entry.bytes == 0 || !entry.pins_pool_blocks {
                continue;
            }
            for &(pool_id, bytes) in entry.draws {
                if let Some(acc) = by_pool.iter_mut().find(|a| a.pool_id == pool_id) {
                    acc.pinned_physical = acc.pinned_physical.saturating_add(bytes);
                }
            }
        }
    }
    let mut releasable = unpooled;
    for acc in by_pool {
        let target_total = acc.target_pooled.saturating_add(acc.target_spare);
        let Some(pool) = pool_info(acc.pool_id) else {
            releasable = releasable.saturating_add(target_total);
            continue;
        };
        let other_held = pool.held.saturating_sub(acc.target_pooled);
        let min_allocated = if acc.has_backed {
            pool.allocated
                .min(acc.pinned_physical.div_ceil(pool.block).saturating_mul(pool.block))
        } else {
            pool.allocated
        };
        let total_before = pool.held.max(pool.allocated);
        let total_after = other_held.max(min_allocated);
        releasable =
            releasable.saturating_add(total_before.saturating_sub(total_after).min(target_total));
    }
    releasable.min(total_target)
}

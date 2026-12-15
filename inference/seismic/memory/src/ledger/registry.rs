//! Process-wide and isolated [`Ledgers`] registries, [`UnreadLedgers`],
//! [`StoreGroupLedgers`], and [`PoolReclaimer`].
//!
//! - ONE non-generic process registry ([`Ledgers::process`]) plus isolated
//!   scopes ([`Ledgers::new`] / [`Ledgers::with_sources`]).
//! - Real process `Footprints` and `PressureSource` are wired atomically once
//!   via ONE `OnceLock<ProcessSources>` ([`Ledgers::register_process_sources`]).
//!   An early `watch()` before registration returns `None` without caching
//!   `Unwatchable`.
//! - Host OS memory pressure is subscribed **once at `HostRam`**, never once
//!   per GPU store.
//! - Shared [`ConstraintId`] limits, epochs, and cross-store membership live
//!   exclusively in the owning [`Ledgers`] authority; [`StoreGroupLedgers`] is
//!   strictly a view constructed by its owning [`Ledgers`].
//! - [`OwnerId`] is an opaque handle minted uniquely by [`Ledgers::mint_owner`].

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use seismic_topology::{ConstraintId, StoreIdentity};

use crate::entry::Store as MemoryStore;
use crate::observation::{ProcessFootprint, ProcessId};

use super::changes::{Changes, Sampled};
use super::charges::Ledger;
use super::grant::{Footprints, UnobservedFootprints};
use super::pressure::{NoPressureSource, Pressure, PressureEventsHandle, PressureSource};
use super::state::{CacheReclaimer, OwnerId, ReclaimError, ReclaimOutcome, ReliefBoundary, Store};
use super::supply::Reading;
use super::view::StoreSnapshot;

/// Error returned when [`Ledgers::register_sources`] /
/// [`Ledgers::register_process_sources`] is called after real sources were
/// already registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourcesAlreadyRegistered;

impl std::fmt::Display for SourcesAlreadyRegistered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ledger process sources were already registered")
    }
}

impl std::error::Error for SourcesAlreadyRegistered {}

/// Atomic pair of process-wide OS observation sources installed once into a
/// [`Ledgers`] registry.
#[derive(Clone)]
pub struct ProcessSources {
    pub footprints: Arc<dyn Footprints>,
    pub pressure_source: Arc<dyn PressureSource>,
}

struct DeferredFootprints(Arc<OnceLock<ProcessSources>>);

impl Footprints for DeferredFootprints {
    fn footprint(&self, process: ProcessId, store: &StoreIdentity) -> ProcessFootprint {
        match self.0.get() {
            Some(real) => real.footprints.footprint(process, store),
            None => ProcessFootprint::Unobserved,
        }
    }
}

struct DeferredPressureSource(Arc<OnceLock<ProcessSources>>);

impl PressureSource for DeferredPressureSource {
    fn is_initialized(&self) -> bool {
        self.0.get().is_some()
    }

    fn open(&self) -> Option<Box<dyn PressureEventsHandle>> {
        self.0
            .get()
            .and_then(|real| real.pressure_source.open())
    }
}

/// Authoritative per-constraint state held inside the owning [`Ledgers`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConstraintState {
    pub(crate) limit: Option<u64>,
    pub(crate) epoch: u64,
}

/// Immutable snapshot of one process-level [`ConstraintId`] at a point in time,
/// summing held bytes across all live stores in the owning [`Ledgers`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstraintSnapshot {
    pub id: ConstraintId,
    pub limit: Option<u64>,
    pub epoch: u64,
    pub held: u64,
}

/// Shared inner authority of one [`Ledgers`] scope.
pub(crate) struct LedgersInner {
    stores: Mutex<HashMap<StoreIdentity, Weak<Store>>>,
    pub(crate) changes: Arc<Changes>,
    sources_slot: Arc<OnceLock<ProcessSources>>,
    footprints: Arc<dyn Footprints>,
    host_pressure_source: Arc<dyn PressureSource>,
    pub(crate) constraints: Mutex<BTreeMap<ConstraintId, ConstraintState>>,
    next_owner: AtomicU64,
    retire_epoch: Mutex<u64>,
    retire_wake: Condvar,
}

impl LedgersInner {
    fn construct(changes: Arc<Changes>, sources: Option<ProcessSources>) -> Arc<Self> {
        let sources_slot = Arc::new(OnceLock::new());
        if let Some(s) = sources {
            let _ = sources_slot.set(s);
        }
        let footprints: Arc<dyn Footprints> = Arc::new(DeferredFootprints(sources_slot.clone()));
        let host_pressure_source: Arc<dyn PressureSource> =
            Arc::new(DeferredPressureSource(sources_slot.clone()));
        Arc::new(Self {
            stores: Mutex::default(),
            changes,
            sources_slot,
            footprints,
            host_pressure_source,
            constraints: Mutex::default(),
            next_owner: AtomicU64::new(1),
            retire_epoch: Mutex::new(0),
            retire_wake: Condvar::new(),
        })
    }

    pub(crate) fn notify_retired(&self) {
        let mut epoch = self
            .retire_epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *epoch = epoch.wrapping_add(1);
        drop(epoch);
        self.retire_wake.notify_all();
    }

    pub(crate) fn wait_retired_until(
        &self,
        timeout: Duration,
        is_ready: impl Fn() -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .retire_epoch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if is_ready() {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next_guard, result) = self
                .retire_wake
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next_guard;
            if is_ready() {
                return true;
            }
            if result.timed_out() {
                return false;
            }
        }
    }

    pub(crate) fn ledger(self: &Arc<Self>, store: StoreIdentity) -> Ledger {
        let mut stores = self.stores.lock().expect("ledger registry lock poisoned");
        let arc = stores
            .get(&store)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                // Subscribe host OS pressure ONCE at `HostRam`; non-HostRam
                // stores never open duplicate host pressure subscriptions.
                let pressure = if store == StoreIdentity::HostRam {
                    Arc::new(Pressure::new(self.host_pressure_source.clone()))
                } else {
                    Arc::new(Pressure::new(Arc::new(NoPressureSource)))
                };
                let made = Store::new_in_registry(
                    store.clone(),
                    self.changes.clone(),
                    pressure,
                    self.footprints.clone(),
                    self.clone(),
                );
                stores.insert(store, Arc::downgrade(&made));
                made
            });
        Ledger::from_store(arc, self.clone())
    }

    /// Snapshot of all currently live `Arc<Store>`s in this registry in
    /// canonical [`StoreIdentity`] order.
    pub(crate) fn live_stores(&self) -> BTreeMap<StoreIdentity, Arc<Store>> {
        let mut stores = self.stores.lock().expect("ledger registry lock poisoned");
        let mut live = BTreeMap::new();
        stores.retain(|id, weak| match weak.upgrade() {
            Some(arc) => {
                live.insert(id.clone(), arc);
                true
            }
            None => false,
        });
        live
    }

    pub(crate) fn set_constraint_limit(&self, id: ConstraintId, limit: Option<u64>) {
        let mut map = self
            .constraints
            .lock()
            .expect("ledger constraints lock poisoned");
        let entry = map.entry(id).or_default();
        if entry.limit != limit {
            entry.limit = limit;
            entry.epoch = entry.epoch.wrapping_add(1);
        }
    }

    pub(crate) fn constraint_limit(&self, id: &ConstraintId) -> Option<u64> {
        self.constraints
            .lock()
            .expect("ledger constraints lock poisoned")
            .get(id)
            .and_then(|c| c.limit)
    }

    pub(crate) fn constraint_states(&self) -> BTreeMap<ConstraintId, ConstraintState> {
        self.constraints
            .lock()
            .expect("ledger constraints lock poisoned")
            .clone()
    }

    pub(crate) fn constraint_snapshots(&self) -> BTreeMap<ConstraintId, ConstraintSnapshot> {
        let states = self.constraint_states();
        let live = self.live_stores();
        let mut held_by_cid: BTreeMap<ConstraintId, u64> = BTreeMap::new();
        for store in live.values() {
            let st = store.lock();
            for (cid, &bytes) in &st.constraint_held {
                *held_by_cid.entry(cid.clone()).or_default() += bytes;
            }
        }
        let mut out = BTreeMap::new();
        for (cid, cstate) in states {
            let held = held_by_cid.remove(&cid).unwrap_or(0);
            out.insert(
                cid.clone(),
                ConstraintSnapshot {
                    id: cid,
                    limit: cstate.limit,
                    epoch: cstate.epoch,
                    held,
                },
            );
        }
        for (cid, held) in held_by_cid {
            out.insert(
                cid.clone(),
                ConstraintSnapshot {
                    id: cid,
                    limit: None,
                    epoch: 0,
                    held,
                },
            );
        }
        out
    }
}

/// Where store ledgers and shared process constraints live: one physical
/// [`Store`] per [`StoreIdentity`] and one authoritative limit table per
/// [`ConstraintId`], shared by every owner and consumer in the scope.
///
/// The product uses the single process registry ([`Self::process`]); tests and
/// isolated scopes construct their own via [`Self::new`] or
/// [`Self::with_sources`].
#[derive(Clone)]
pub struct Ledgers {
    pub(crate) inner: Arc<LedgersInner>,
}

impl Ledgers {
    /// The single non-generic process-wide ledger registry.
    ///
    /// Real OS `Footprints` and `PressureSource` are wired atomically once via
    /// [`Self::register_process_sources`].
    pub fn process() -> &'static Self {
        static PROCESS: OnceLock<Ledgers> = OnceLock::new();
        PROCESS.get_or_init(|| Self {
            inner: LedgersInner::construct(Arc::new(Changes::default()), None),
        })
    }

    /// Atomically register the process-wide real `Footprints` and
    /// `PressureSource` once.
    ///
    /// Calling this a second time returns `Err(SourcesAlreadyRegistered)` and
    /// leaves the originally registered sources intact.
    pub fn register_process_sources(
        footprints: Arc<dyn Footprints>,
        pressure_source: Arc<dyn PressureSource>,
    ) -> Result<(), SourcesAlreadyRegistered> {
        Self::process().register_sources(footprints, pressure_source)
    }

    /// Atomically register `Footprints` and `PressureSource` on this registry
    /// once.
    pub fn register_sources(
        &self,
        footprints: Arc<dyn Footprints>,
        pressure_source: Arc<dyn PressureSource>,
    ) -> Result<(), SourcesAlreadyRegistered> {
        self.inner
            .sources_slot
            .set(ProcessSources {
                footprints,
                pressure_source,
            })
            .map_err(|_| SourcesAlreadyRegistered)
    }

    /// An isolated ledger registry with strict change rules and unobserved
    /// footprints / no pressure source (for tests or standalone scopes).
    pub fn new() -> Self {
        Self::with_sources(
            Arc::new(Changes::default()),
            Arc::new(UnobservedFootprints),
            Arc::new(NoPressureSource),
        )
    }

    /// An isolated ledger registry with explicit `changes`, `footprints`, and
    /// `pressure_source`.
    pub fn with_sources(
        changes: Arc<Changes>,
        footprints: Arc<dyn Footprints>,
        pressure_source: Arc<dyn PressureSource>,
    ) -> Self {
        Self {
            inner: LedgersInner::construct(
                changes,
                Some(ProcessSources {
                    footprints,
                    pressure_source,
                }),
            ),
        }
    }

    /// A scripted test scope with a custom clock where records outside a
    /// change auto-open a change unless [`Changes::strict`] is called.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn scripted(clock: impl Fn() -> std::time::Instant + Send + Sync + 'static) -> Self {
        Self::with_sources(
            Arc::new(Changes::scripted(clock)),
            Arc::new(UnobservedFootprints),
            Arc::new(NoPressureSource),
        )
    }

    /// A scripted test scope with custom `footprints`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn footprinted(footprints: Arc<dyn Footprints>) -> Self {
        Self::with_sources(
            Arc::new(Changes::scripted(std::time::Instant::now)),
            footprints,
            Arc::new(NoPressureSource),
        )
    }

    /// Mint a new unique, opaque [`OwnerId`] in this scope (`OwnerId::DEVICE`
    /// is reserved). Two unrelated clients never collide on `OwnerId` or
    /// `PoolId`.
    pub fn mint_owner(&self) -> OwnerId {
        let raw = self.inner.next_owner.fetch_add(1, Ordering::Relaxed);
        assert!(raw != 0, "OwnerId counter overflow");
        OwnerId::mint(raw)
    }

    /// Set or clear the authoritative byte limit for shared constraint `id` in
    /// this registry. Every [`Ledger`] and [`StoreGroupLedgers`] view in this
    /// scope observes the updated limit coherently.
    pub fn set_constraint_limit(&self, id: ConstraintId, limit: Option<u64>) {
        self.inner.set_constraint_limit(id, limit);
    }

    /// Read the authoritative byte limit for `id`, if any.
    pub fn constraint_limit(&self, id: &ConstraintId) -> Option<u64> {
        self.inner.constraint_limit(id)
    }

    /// Snapshot all shared constraints and their combined held bytes across
    /// all live stores in this registry.
    pub fn constraint_snapshots(&self) -> BTreeMap<ConstraintId, ConstraintSnapshot> {
        self.inner.constraint_snapshots()
    }

    /// The scope's allocation-change coordinator ([`Changes`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.inner.changes
    }

    /// Obtain a strong [`Ledger`] handle to `store` in this scope, creating
    /// the physical [`Store`] only if no live handle, claim, charge, watch, or
    /// deferred free currently holds it.
    pub fn ledger(&self, store: StoreIdentity) -> Ledger {
        self.inner.ledger(store)
    }

    /// Construct a [`StoreGroupLedgers`] view over `stores` owned by this
    /// registry (coalesced in canonical [`StoreIdentity`] order).
    pub fn group(&self, stores: impl IntoIterator<Item = StoreIdentity>) -> StoreGroupLedgers {
        let mut coalesced = BTreeMap::new();
        for id in stores {
            coalesced
                .entry(id.clone())
                .or_insert_with(|| self.inner.ledger(id));
        }
        StoreGroupLedgers {
            registry: self.inner.clone(),
            stores: coalesced,
        }
    }

    /// Obtain [`crate::entry::Store`] handles for Seismic device opening in
    /// this scope.
    pub fn stores(&self, stores: Vec<StoreIdentity>) -> Vec<Arc<dyn MemoryStore>> {
        stores
            .into_iter()
            .map(|id| Arc::new(self.ledger(id)) as Arc<dyn MemoryStore>)
            .collect()
    }
}

impl Default for Ledgers {
    fn default() -> Self {
        Self::new()
    }
}

/// A group of stores opened in a [`Ledgers`] scope before their first reading.
///
/// Holds no claims and judges nothing until [`Self::read`] folds the initial
/// reading(s) into every unread store and yields [`StoreGroupLedgers`].
#[must_use = "unread ledgers admit claims only once read"]
pub struct UnreadLedgers {
    group: StoreGroupLedgers,
}

impl UnreadLedgers {
    /// Open `stores` in `scope`, coalescing duplicate [`StoreIdentity`] entries
    /// into canonical lock order.
    pub fn open(scope: &Ledgers, stores: impl IntoIterator<Item = StoreIdentity>) -> Self {
        Self {
            group: scope.group(stores),
        }
    }

    /// The scope's allocation-change coordinator ([`Changes`]).
    pub fn changes(&self) -> &Arc<Changes> {
        &self.group.registry.changes
    }

    /// Fold the initial `readings` into the group's stores and transition to
    /// [`StoreGroupLedgers`].
    ///
    /// # Panics
    /// If any store in the group still has no folded reading after applying
    /// `readings`.
    pub fn read(
        self,
        readings: impl IntoIterator<Item = (StoreIdentity, Sampled, Reading)>,
    ) -> StoreGroupLedgers {
        for (id, at, reading) in readings {
            if let Some(ledger) = self.group.stores.get(&id) {
                ledger.read(at, reading);
            }
        }
        for (id, ledger) in &self.group.stores {
            assert!(
                ledger.try_estimate().is_some(),
                "invariant violated: store {id:?} in UnreadLedgers was not read before transitioning to StoreGroupLedgers"
            );
        }
        self.group
    }
}

/// Coalesced read-only view over a set of stores in one owning [`Ledgers`]
/// registry, held in canonical [`StoreIdentity`] order for multi-store
/// snapshots, pure out-of-lock preview, and all-or-none grouped admission.
///
/// Never holds local copies of shared constraint limits: every admission and
/// preview reads shared [`ConstraintId`] limits and cross-store commitments
/// coherently from the owning [`Ledgers`] authority.
#[derive(Clone)]
pub struct StoreGroupLedgers {
    pub(crate) registry: Arc<LedgersInner>,
    pub(crate) stores: BTreeMap<StoreIdentity, Ledger>,
}

impl StoreGroupLedgers {
    pub fn changes(&self) -> &Arc<Changes> {
        &self.registry.changes
    }

    pub fn ledger(&self, store: &StoreIdentity) -> Option<&Ledger> {
        self.stores.get(store)
    }

    pub fn ledgers(&self) -> &BTreeMap<StoreIdentity, Ledger> {
        &self.stores
    }

    /// Capture immutable [`StoreSnapshot`]s for all stores in this group
    /// (in canonical [`StoreIdentity`] order) so embedder policy runs outside
    /// ledger locks.
    pub fn snapshots(&self) -> BTreeMap<StoreIdentity, StoreSnapshot> {
        self.stores
            .iter()
            .map(|(id, ledger)| (id.clone(), ledger.snapshot()))
            .collect()
    }

    /// Capture immutable [`ConstraintSnapshot`]s from the owning [`Ledgers`]
    /// authority (summing held bytes across all live stores in the scope).
    pub fn constraint_snapshots(&self) -> BTreeMap<ConstraintId, ConstraintSnapshot> {
        self.registry.constraint_snapshots()
    }
}

/// Minimal trait implemented by granule pools that can synchronously return
/// freed blocks to the OS/driver when reclaimed outside ledger locks.
pub trait ReclaimablePool: Send + Sync {
    /// Synchronously return up to `need` bytes of freed/empty pool blocks back
    /// to the OS/driver, returning the bytes freed.
    fn return_freed_sync(&self, need: u64) -> Result<u64, String>;
    /// Whether the pool currently has blocks awaiting asynchronous fence
    /// retirement.
    fn releasing(&self) -> bool;
}

/// Synchronous [`CacheReclaimer`] for one or more granule pools' spare and
/// releasing blocks, held weakly so it never extends any pool's lifetime.
pub struct PoolReclaimer(pub Vec<Weak<dyn ReclaimablePool>>);

impl PoolReclaimer {
    pub fn new(pools: Vec<Weak<dyn ReclaimablePool>>) -> Self {
        Self(pools)
    }
}

impl CacheReclaimer for PoolReclaimer {
    fn reclaim(
        &self,
        need: u64,
        boundary: ReliefBoundary,
    ) -> Result<ReclaimOutcome, ReclaimError> {
        if boundary == ReliefBoundary::InFlight {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let mut freed_total = 0u64;
        let mut any_releasing = false;
        for weak in &self.0 {
            let remaining = need.saturating_sub(freed_total);
            if remaining == 0 {
                break;
            }
            let Some(pool) = weak.upgrade() else {
                continue;
            };
            let freed = pool.return_freed_sync(remaining).map_err(ReclaimError)?;
            freed_total = freed_total.saturating_add(freed);
            any_releasing |= pool.releasing();
        }
        if freed_total > 0 {
            Ok(ReclaimOutcome::Reclaimed(freed_total))
        } else if any_releasing {
            Ok(ReclaimOutcome::Pending)
        } else {
            Ok(ReclaimOutcome::AtFloor)
        }
    }
}

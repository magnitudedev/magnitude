//! Seismic's allocations: every byte it takes is an entry's, charged through
//! the entry's [`Record`].
//!
//! [`Record`], [`Holder`], and [`Ledger`] all hold strong `Arc<Store>`
//! references so the physical store's accounting state outlives owner/device
//! teardown through the last outstanding claim, charge, or deferred free.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use seismic_topology::{ConstraintId, StoreIdentity};

use crate::entry::{Change, Entry, Refused, Store as MemoryStore, Wiring};

use super::registry::LedgersInner;
use super::state::{
    EntryBehavior, EntryClass, EntryId, Locked, OwnerTag, PoolId, Reclaim, State, Store,
};

/// A handle to one store's authoritative ledger within its owning [`Ledgers`]
/// registry.
///
/// Cloneable and cheap (`Arc<Store>` + `Arc<LedgersInner>`): holds a strong
/// reference to the physical store so outstanding charges, claims, and watches
/// never observe a torn-down or reset store, and always enforces shared
/// process-level constraints through its owning registry.
#[derive(Clone)]
pub struct Ledger {
    pub(crate) store: Arc<Store>,
    pub(crate) registry: Arc<LedgersInner>,
}

impl Ledger {
    pub(crate) fn from_store(store: Arc<Store>, registry: Arc<LedgersInner>) -> Self {
        Self { store, registry }
    }

    pub fn store_identity(&self) -> &StoreIdentity {
        self.store.identity()
    }

    /// Open a committed growing entry (e.g. device-own or transient allocations)
    /// at 0 bytes that grows as allocations charge it and releases on drop.
    pub(crate) fn growing(
        &self,
        tag: OwnerTag,
        constraints: BTreeSet<ConstraintId>,
        behavior: EntryBehavior,
    ) -> Record {
        let id = self.store.lock().insert_with_constraints(
            EntryClass::Committed(tag),
            0,
            &[],
            constraints,
            behavior,
        );
        Record::unheld_in(self.store.clone(), Some(self.registry.clone()), id)
    }

    /// Open a committed growing entry returning its [`Entry`] handle for
    /// transient allocations that grow dynamically against live store headroom
    /// and shared process constraints (e.g. qualification, upload buffers,
    /// measurement scratch).
    ///
    /// `ConstraintId::HostRam` is always included centrally when this ledger is
    /// `StoreIdentity::HostRam`.
    pub fn growing_entry(
        &self,
        tag: OwnerTag,
        constraints: BTreeSet<ConstraintId>,
        mut behavior: EntryBehavior,
    ) -> Arc<dyn Entry> {
        behavior.unbounded_claim = true;
        behavior.reusable_peak = false;
        Arc::new(self.growing(tag, constraints, behavior))
    }

    /// Whether `self` and `other` point to the exact same physical [`Store`].
    pub fn same_store(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.store, &other.store)
    }

    /// Open a granule pool `pool_id` with block granularity `block` and return
    /// its physical blocks entry and its committed absent-granule entry.
    pub fn open_pool_entries(
        &self,
        pool_id: PoolId,
        absent_tag: OwnerTag,
        block: NonZeroU64,
    ) -> (Arc<dyn Entry>, Arc<dyn Entry>) {
        let mut state = self.store.lock();
        let blocks_id = state.open_pool(pool_id, block);
        let absent_id = state.insert(
            EntryClass::Committed(absent_tag),
            0,
            &[],
            EntryBehavior::for_class(EntryClass::Committed(absent_tag)),
        );
        drop(state);
        (
            Arc::new(Record::unheld(self.store.clone(), blocks_id)),
            Arc::new(Record::unheld(self.store.clone(), absent_id)),
        )
    }

    /// Open a granule pool `pool_id` with block granularity `block`, pairing
    /// its physical blocks entry with an already-admitted `absent` [`super::claims::Claim`].
    pub fn open_pool_with_absent(
        &self,
        pool_id: PoolId,
        block: NonZeroU64,
        absent: super::claims::Claim,
    ) -> (Arc<dyn Entry>, Arc<dyn Entry>) {
        assert_eq!(
            absent.store(),
            self.store.identity(),
            "invariant violated: absent claim belongs to {:?}, not {:?}",
            absent.store(),
            self.store.identity()
        );
        let blocks_id = self.store.lock().open_pool(pool_id, block);
        (
            Arc::new(Record::unheld(self.store.clone(), blocks_id)),
            absent.entry(),
        )
    }

    /// Insert a committed [`super::claims::Claim`] directly (used for 0-byte
    /// placeholders or already-carved bytes whose unallocated coverage was
    /// shrunk from another claim in the same store).
    pub fn insert_committed(
        &self,
        tag: OwnerTag,
        bytes: u64,
        pool_draws: &[super::claims::PoolDraw],
        behavior: EntryBehavior,
    ) -> super::claims::Claim {
        let draws: Vec<(PoolId, u64)> = pool_draws.iter().map(|d| (d.pool, d.bytes)).collect();
        let id = self
            .store
            .lock()
            .insert(EntryClass::Committed(tag), bytes, &draws, behavior);
        super::claims::Claim::new(Holder::new(self.store.clone(), id), tag)
    }
}

/// One entry of a ledger, as Seismic charges it ([`Entry`]): shared by `Arc`
/// between its holder ([`Holder`]) and the allocations Seismic charges to it.
/// The entry lives until the last of them drops, so no allocation outlives the
/// entry it is charged to, and its bytes are free then.
pub struct Record {
    pub(crate) store: Arc<Store>,
    pub(crate) registry: Option<Arc<LedgersInner>>,
    pub(crate) id: EntryId,
    /// What runs as the holder is gone ([`Holder`]).
    closing: Mutex<Closing>,
}

enum Closing {
    Open(Vec<Box<dyn FnOnce() + Send>>),
    Closed,
    Merged,
}

/// The holder's handle on its entry: dropped, the entry is closed, and
/// whatever allocations keep idle for reuse is returned there and then
/// ([`Entry::on_close`]), inside a change of its own. Allocations charged to
/// the entry hold the [`Record`] itself, so they outlive the holder, and the
/// holder's drop is the one place that knows it is gone. Not `Clone`: one
/// holder.
pub struct Holder(Arc<Record>);

impl Holder {
    pub(crate) fn new(store: Arc<Store>, id: EntryId) -> Self {
        Self(Arc::new(Record::held(store, id)))
    }

    /// Mark this holder's entry as already merged into another entry so
    /// dropping it skips `on_close` and `State::release` without leaking `Arc`.
    pub(crate) fn mark_merged(&self) {
        *self
            .0
            .closing
            .lock()
            .expect("an entry's closing lock is never poisoned") = Closing::Merged;
    }

    /// The entry, as Seismic charges it.
    pub fn entry(&self) -> Arc<dyn Entry> {
        self.0.clone()
    }

    /// The entry's identifier in its store.
    pub fn id(&self) -> EntryId {
        self.0.id
    }
}

impl std::ops::Deref for Holder {
    type Target = Record;

    fn deref(&self) -> &Record {
        &self.0
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        let closed = {
            let mut guard = self
                .0
                .closing
                .lock()
                .expect("an entry's closing lock is never poisoned");
            match *guard {
                Closing::Merged => return,
                Closing::Closed => unreachable!("an entry's holder drops once"),
                Closing::Open(_) => match std::mem::replace(&mut *guard, Closing::Closed) {
                    Closing::Open(closed) => closed,
                    _ => unreachable!(),
                },
            }
        };
        if closed.is_empty() {
            return;
        }
        let _change = Entry::change(&*self.0);
        closed.into_iter().for_each(|closed| closed());
    }
}

impl Drop for Record {
    /// The entry's bytes are free.
    fn drop(&mut self) {
        let merged = matches!(
            *self
                .closing
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Closing::Merged
        );
        if merged {
            return;
        }
        if let Some(mut state) = self.store.unpoisoned() {
            state.release(self.id);
        }
    }
}

impl Record {
    /// A held record starts `Closing::Open` and is closed exactly once when
    /// its sole [`Holder`] drops.
    fn held(store: Arc<Store>, id: EntryId) -> Self {
        let registry = store.registry.clone();
        Self {
            store,
            registry,
            id,
            closing: Mutex::new(Closing::Open(Vec::new())),
        }
    }

    /// A holderless record (`growing_entry`, `Store::own`, `open_pool_entries`)
    /// has no [`Holder`] to close it later, so it starts `Closing::Closed`
    /// (matching [`crate::entry::Count`]): idle carved blocks return as their
    /// last buffer drops rather than leaking for the process's lifetime.
    pub(crate) fn unheld(store: Arc<Store>, id: EntryId) -> Self {
        let registry = store.registry.clone();
        Self::unheld_in(store, registry, id)
    }

    pub(crate) fn unheld_in(
        store: Arc<Store>,
        registry: Option<Arc<LedgersInner>>,
        id: EntryId,
    ) -> Self {
        Self {
            store,
            registry,
            id,
            closing: Mutex::new(Closing::Closed),
        }
    }

    pub fn id(&self) -> EntryId {
        self.id
    }

    fn charge<R>(&self, charge: impl FnOnce(&mut State) -> R) -> R {
        let mut state = self.store.lock();
        charge(&mut state)
    }

    /// Charge `bytes` to this entry, enforcing local store headroom and (when
    /// growing `lacks > 0` on an entry with applicable shared constraints)
    /// all live shared [`ConstraintId`] limits atomically in canonical
    /// [`StoreIdentity`] lock order — with zero relief callbacks, waits, or
    /// OS sampling.
    fn take_with_mode(
        &self,
        bytes: u64,
        wiring: Wiring,
        unclaimed_only: bool,
    ) -> Result<(), Refused> {
        let needs_shared_check = {
            let mut state = self.store.lock();
            let has_shared = self.registry.is_some()
                && state
                    .entry_constraints(self.id)
                    .is_some_and(|c| !c.is_empty());
            if !has_shared {
                return state.entry_take_with_constraint_room(
                    &self.store.identity,
                    self.id,
                    bytes,
                    wiring,
                    unclaimed_only,
                    None,
                );
            }
            let entry = *state.entry(self.id);
            let lacks = state.entry_lacks(self.id, entry, bytes);
            // Fast path: unread bootstrap, already-covered bytes, or fixed-claim
            // overrun never grow shared constraint totals.
            if state.folded.is_none()
                || lacks == 0
                || (!unclaimed_only && !entry.behavior.unbounded_claim)
            {
                return state.entry_take_with_constraint_room(
                    &self.store.identity,
                    self.id,
                    bytes,
                    wiring,
                    unclaimed_only,
                    None,
                );
            }
            true
        };
        debug_assert!(needs_shared_check);

        // Slow path: acquire ALL live stores in canonical StoreIdentity order
        // (after dropping self.store's lock above) so shared ConstraintId caps
        // are checked and updated atomically without deadlock.
        let registry = self
            .registry
            .as_ref()
            .expect("shared check requires owning registry");
        let mut lock_targets: BTreeMap<StoreIdentity, Arc<Store>> = BTreeMap::new();
        lock_targets.insert(self.store.identity.clone(), self.store.clone());
        for (sid, arc) in registry.live_stores() {
            lock_targets.entry(sid).or_insert(arc);
        }
        let mut guards: BTreeMap<StoreIdentity, Locked<'_>> = BTreeMap::new();
        for (sid, arc) in &lock_targets {
            guards.insert(sid.clone(), arc.lock());
        }

        let cstates = registry.constraint_states();
        let target_constraints = guards[&self.store.identity]
            .entry_constraints(self.id)
            .cloned()
            .unwrap_or_default();
        let mut constraint_room = u64::MAX;
        for cid in &target_constraints {
            if let Some(limit) = cstates.get(cid).and_then(|c| c.limit) {
                let mut held = 0u64;
                for st in guards.values() {
                    held = held.saturating_add(st.constraint_held(cid));
                }
                constraint_room = constraint_room.min(limit.saturating_sub(held));
            }
        }

        let target_state = guards
            .get_mut(&self.store.identity)
            .expect("target store locked");
        target_state.entry_take_with_constraint_room(
            &self.store.identity,
            self.id,
            bytes,
            wiring,
            unclaimed_only,
            Some(constraint_room),
        )
    }
}

impl Entry for Record {
    fn store(&self) -> &StoreIdentity {
        &self.store.identity
    }

    /// The change its thread has under way, or one begun now, which never
    /// waits on a sample: Seismic may charge holding a lock the sample's
    /// reading takes.
    fn change(&self) -> Change {
        Change::held(self.store.changes.begin(false))
    }

    fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
        let mut closing = self
            .closing
            .lock()
            .expect("an entry's closing lock is never poisoned");
        match &mut *closing {
            Closing::Open(waiting) => waiting.push(closed),
            Closing::Closed | Closing::Merged => {
                drop(closing);
                closed();
            }
        }
    }

    fn closed(&self) -> bool {
        matches!(
            *self
                .closing
                .lock()
                .expect("an entry's closing lock is never poisoned"),
            Closing::Closed | Closing::Merged
        )
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn transfer_to(&self, change: &Change, dst: &dyn Entry, bytes: u64, wiring: Wiring) {
        if let Some(dst_rec) = dst.as_any().and_then(|any| any.downcast_ref::<Record>()) {
            if Arc::ptr_eq(&self.store, &dst_rec.store) {
                let extra_check = {
                    let Some(mut state) = self.store.unpoisoned() else {
                        return;
                    };
                    let dst_entry = *state.entry(dst_rec.id);
                    let grow_bytes = if dst_entry.class.is_pool() {
                        0
                    } else {
                        dst_entry
                            .allocated
                            .checked_add(bytes)
                            .expect("a store's bytes fit u64")
                            .saturating_sub(dst_entry.bytes)
                    };
                    let extra_constraints: BTreeSet<ConstraintId> = if grow_bytes > 0 {
                        let src_c = state.entry_constraints(self.id);
                        state
                            .entry_constraints(dst_rec.id)
                            .map(|dst_c| {
                                dst_c
                                    .iter()
                                    .filter(|cid| !src_c.is_some_and(|s| s.contains(*cid)))
                                    .cloned()
                                    .collect()
                            })
                            .unwrap_or_default()
                    } else {
                        BTreeSet::new()
                    };
                    if extra_constraints.is_empty() {
                        state.entry_freed(self.id, bytes, wiring);
                        state.entry_took(dst_rec.id, bytes, wiring);
                        return;
                    }
                    extra_constraints
                };

                // Destination grows under stricter constraints not present on
                // source: verify constraint conservation in canonical lock
                // order before committing `entry_freed` + `entry_took`
                // atomically under the same held lock.
                if let Some(registry) = &self.registry {
                    let mut lock_targets: BTreeMap<StoreIdentity, Arc<Store>> = BTreeMap::new();
                    lock_targets.insert(self.store.identity.clone(), self.store.clone());
                    for (sid, arc) in registry.live_stores() {
                        lock_targets.entry(sid).or_insert(arc);
                    }
                    let mut guards: BTreeMap<StoreIdentity, Locked<'_>> = BTreeMap::new();
                    for (sid, arc) in &lock_targets {
                        let Some(guard) = arc.unpoisoned() else {
                            return;
                        };
                        guards.insert(sid.clone(), guard);
                    }
                    let target_state = &guards[&self.store.identity];
                    let dst_entry = *target_state.held.get(&dst_rec.id).expect("entry in ledger");
                    let grow_bytes = if dst_entry.class.is_pool() {
                        0
                    } else {
                        dst_entry
                            .allocated
                            .checked_add(bytes)
                            .expect("a store's bytes fit u64")
                            .saturating_sub(dst_entry.bytes)
                    };
                    if grow_bytes > 0 {
                        let limits = registry
                            .constraints
                            .lock()
                            .expect("constraint registry lock poisoned");
                        for cid in &extra_check {
                            if let Some(limit) = limits.get(cid).and_then(|c| c.limit) {
                                let held_total: u64 = guards
                                    .values()
                                    .fold(0u64, |acc, st| acc.saturating_add(st.constraint_held(cid)));
                                assert!(
                                    held_total.saturating_add(grow_bytes) <= limit,
                                    "invariant violated: Entry::transfer_to grows {grow_bytes} bytes under extra constraint {cid:?} (held {held_total}, limit {limit})"
                                );
                            }
                        }
                    }
                    let target_state = guards
                        .get_mut(&self.store.identity)
                        .expect("target store locked");
                    target_state.entry_freed(self.id, bytes, wiring);
                    target_state.entry_took(dst_rec.id, bytes, wiring);
                    return;
                }
                if let Some(mut state) = self.store.unpoisoned() {
                    state.entry_freed(self.id, bytes, wiring);
                    state.entry_took(dst_rec.id, bytes, wiring);
                }
                return;
            }
        }
        self.freed(change, bytes, wiring);
        dst.took(change, bytes, wiring);
    }

    fn take(&self, _change: &Change, bytes: u64, wiring: Wiring) -> Result<(), Refused> {
        self.take_with_mode(bytes, wiring, false)
    }

    fn take_unclaimed(
        &self,
        _change: &Change,
        bytes: u64,
        wiring: Wiring,
    ) -> Result<(), Refused> {
        self.take_with_mode(bytes, wiring, true)
    }

    fn took(&self, _change: &Change, bytes: u64, wiring: Wiring) {
        self.charge(|state| state.entry_took(self.id, bytes, wiring));
    }

    fn freed(&self, _change: &Change, bytes: u64, wiring: Wiring) {
        if let Some(mut state) = self.store.unpoisoned() {
            state.entry_freed(self.id, bytes, wiring);
        }
    }

    fn remaining_claim_bytes(&self) -> Option<u64> {
        let mut state = self.store.lock();
        let entry = *state.entry(self.id);
        if entry.behavior.unbounded_claim {
            return None;
        }
        Some(entry.bytes.saturating_sub(entry.allocated))
    }

    fn residency_priority(&self) -> f32 {
        let mut state = self.store.lock();
        state.entry(self.id).behavior.residency_priority
    }
}

impl State {
    fn entry_lacks(&self, _id: EntryId, entry: super::state::EntryState, bytes: u64) -> u64 {
        match entry.class {
            EntryClass::Pool(pool_id) => {
                self.spare_at(
                    pool_id,
                    entry
                        .allocated
                        .checked_add(bytes)
                        .expect("a store's bytes fit u64"),
                ) - entry.bytes
            }
            _ => bytes.saturating_sub(entry.bytes - entry.allocated),
        }
    }

    /// Entry `id`'s holder asks to allocate `bytes` more: what the entry holds
    /// unallocated serves first, and what it lacks is admitted against free
    /// room (or genuinely unclaimed room when `unclaimed_only` is true),
    /// further bounded by `constraint_room` across applicable shared
    /// constraints when supplied.
    ///
    /// Before the store's first reading, only entries with
    /// `behavior.allow_before_first_reading` (device bootstrap allocations)
    /// may charge, recorded via [`Self::entry_took`].
    ///
    /// # Panics
    /// For a pooled holding (its pool entry allocates its granules), an
    /// unbacked cache entry, or a non-bootstrap entry in an unread store.
    pub(crate) fn entry_take_with_constraint_room(
        &mut self,
        store: &StoreIdentity,
        id: EntryId,
        bytes: u64,
        wiring: Wiring,
        unclaimed_only: bool,
        constraint_room: Option<u64>,
    ) -> Result<(), Refused> {
        let entry = *self.entry(id);
        assert!(
            !self.is_pooled(id),
            "invariant violated: {:?} is charged; its pool entry allocates its granules",
            entry.class
        );
        assert!(
            !matches!(self.reclaim.get(&id), Some(Reclaim::Unbacked)),
            "invariant violated: Reclaim::Unbacked cache entry {id} allocates physical memory"
        );
        let Some(folded) = self.folded else {
            assert!(
                entry.behavior.allow_before_first_reading,
                "invariant violated: {:?} of {store:?} is charged before the store's first reading; only device bootstrap entries are",
                entry.class
            );
            self.entry_took(id, bytes, wiring);
            return Ok(());
        };
        let read = folded.read;
        let lacks = self.entry_lacks(id, entry, bytes);
        let allocatable = read.allocatable(self.allocated);
        if bytes > allocatable {
            return Err(Refused {
                required: bytes,
                available: allocatable,
            });
        }
        if lacks > 0 {
            if !unclaimed_only && !entry.behavior.unbounded_claim {
                return Err(Refused {
                    required: bytes,
                    available: bytes.saturating_sub(lacks),
                });
            }
            let free = self.free_room_now();
            let local_room = if unclaimed_only {
                free.min(
                    read.budget()
                        .saturating_sub(self.held_now().saturating_add(read.credited)),
                )
            } else {
                free
            };
            let room = match constraint_room {
                Some(c_room) => local_room.min(c_room),
                None => local_room,
            };
            if lacks > room {
                return Err(Refused {
                    required: bytes,
                    available: bytes.saturating_sub(lacks).saturating_add(room),
                });
            }
            if !entry.class.is_pool() {
                self.resize(id, entry.bytes + lacks);
            }
        }
        self.allocate(id, entry.allocated + bytes);
        self.wire(id, bytes, wiring);
        Ok(())
    }

    /// `bytes` entry `id`'s holder allocated more are wired, where `wiring`
    /// says so: counted in the entry and the store.
    pub(crate) fn wire(&mut self, id: EntryId, bytes: u64, wiring: Wiring) {
        if wiring == Wiring::Wired {
            self.entry(id).wired += bytes;
            self.wired += bytes;
        }
    }

    /// Entry `id`'s holder allocated `bytes` a driver already took (driver
    /// objects, graphs, block slack): never refused, the entry grows by what
    /// it did not hold.
    pub(crate) fn entry_took(&mut self, id: EntryId, bytes: u64, wiring: Wiring) {
        let entry = *self.entry(id);
        assert!(
            !self.is_pooled(id),
            "invariant violated: {:?} is charged; its pool entry allocates its granules",
            entry.class
        );
        let allocated = entry
            .allocated
            .checked_add(bytes)
            .expect("a store's bytes fit u64");
        if !entry.class.is_pool() && allocated > entry.bytes {
            self.resize(id, allocated);
        }
        self.allocate(id, allocated);
        self.wire(id, bytes, wiring);
    }

    /// Entry `id`'s holder freed `bytes`: they are neither allocated nor held
    /// any more. What it yielded and still released goes first.
    pub(crate) fn entry_freed(&mut self, id: EntryId, bytes: u64, wiring: Wiring) {
        let entry = *self.entry(id);
        assert!(
            !self.is_pooled(id),
            "invariant violated: {:?} is freed; its pool entry frees its granules",
            entry.class
        );
        if wiring == Wiring::Wired {
            let wired = entry.wired.checked_sub(bytes).unwrap_or_else(|| {
                panic!(
                    "invariant violated: an entry frees {bytes} wired bytes of its {} wired",
                    entry.wired
                )
            });
            self.entry(id).wired = wired;
            self.wired -= bytes;
        }
        let released = bytes.min(entry.releasing);
        let held = bytes - released;
        let allocated = entry.allocated.checked_sub(held).unwrap_or_else(|| {
            panic!(
                "invariant violated: an entry frees {bytes} of its {} allocated and {} releasing bytes",
                entry.allocated, entry.releasing
            )
        });
        self.release_from_entry(id, released);
        self.allocated -= released;
        self.allocate(id, allocated);
        if !entry.class.is_pool() && !entry.behavior.reusable_peak {
            let next = entry
                .bytes
                .saturating_sub(held)
                .max(entry.reserved_floor)
                .max(allocated);
            self.resize(id, next);
        }
    }
}

impl MemoryStore for Ledger {
    fn identity(&self) -> &StoreIdentity {
        &self.store.identity
    }

    /// A device's own memory in the store (staging, contexts, streams): a
    /// committed entry that grows as Seismic allocates through it and lives
    /// while the device holds it.
    fn own(&self) -> Arc<dyn Entry> {
        Arc::new(self.growing(
            OwnerTag::DEVICE,
            BTreeSet::new(),
            EntryBehavior::device_own(),
        ))
    }

    fn allocated(&self) -> u64 {
        self.store.lock().allocated
    }

    fn room(&self) -> u64 {
        self.store.lock().room_now()
    }

    fn high_water(&self) -> u64 {
        self.store.lock().high_water
    }

    fn restart_high_water(&self) {
        let mut state = self.store.lock();
        state.high_water = state.allocated;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::Backed;
    use crate::ledger::{Ledgers, Reading};
    use crate::observation::Lag;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn unheld_records_start_closed_and_retain_charges_until_last_allocation_drops() {
        let registry = Ledgers::scripted(Instant::now);
        let host = registry.ledger(StoreIdentity::HostRam);
        let now = Instant::now();
        host.read(
            host.sampled(now),
            Reading::device(64 << 20, 64 << 20, Lag { release: Duration::ZERO, growth: Duration::ZERO }),
        );

        let owner = registry.mint_owner();
        let tag = OwnerTag::new(owner, 1);
        let pool_id = PoolId::new(owner, 1);
        let (pool_blocks, pool_absent) =
            host.open_pool_entries(pool_id, tag, NonZeroU64::new(1 << 20).unwrap());
        let _pool_draw_claim = host.insert_committed(
            tag,
            1 << 20,
            &[crate::ledger::PoolDraw {
                pool: pool_id,
                bytes: 1 << 20,
            }],
            EntryBehavior::for_class(EntryClass::Committed(tag)),
        );
        let unheld_entries: [(&str, Arc<dyn Entry>, bool); 4] = [
            (
                "growing_entry",
                host.growing_entry(
                    tag,
                    BTreeSet::new(),
                    EntryBehavior::for_class(EntryClass::Committed(tag)),
                ),
                true,
            ),
            ("Store::own", host.own(), true),
            ("open_pool_entries::blocks", pool_blocks, true),
            ("open_pool_entries::absent", pool_absent, false),
        ];

        for (label, entry, takes_growing) in unheld_entries {
            assert!(entry.closed(), "{label} must start closed without a Holder");
            let fired = Arc::new(AtomicUsize::new(0));
            let fired_cb = Arc::clone(&fired);
            entry.on_close(Box::new(move || {
                fired_cb.fetch_add(1, Ordering::AcqRel);
            }));
            assert_eq!(
                fired.load(Ordering::Acquire),
                1,
                "{label} on_close must fire immediately"
            );

            // Live allocations charged to an unheld entry keep their charge
            // pinned even after the caller drops its own Arc<dyn Entry> handle,
            // and drop cleanly to 0 the instant the last allocation drops.
            let (first, second) = if takes_growing {
                (
                    Backed::take(&entry, 4096, Wiring::Pageable, |_| Ok::<_, Refused>(()))
                        .expect("take first"),
                    Backed::take(&entry, 4096, Wiring::Pageable, |_| Ok::<_, Refused>(()))
                        .expect("take second"),
                )
            } else {
                (
                    Backed::took(&entry, Wiring::Pageable, || Ok::<_, ()>(((), 4096)))
                        .expect("took first"),
                    Backed::took(&entry, Wiring::Pageable, || Ok::<_, ()>(((), 4096)))
                        .expect("took second"),
                )
            };
            assert_eq!(host.allocated(), 8192, "{label} both allocations charged");
            drop(entry);
            assert_eq!(
                host.allocated(),
                8192,
                "{label} dropping caller entry handle must not prematurely release live bytes"
            );
            drop(first);
            assert_eq!(
                host.allocated(),
                4096,
                "{label} dropping first allocation must retain second allocation's bytes"
            );
            drop(second);
            assert_eq!(
                host.allocated(),
                0,
                "{label} dropping last surviving allocation must return all bytes"
            );
        }

        // Positive contrast: a Holder-owned Record stays open until the Holder
        // drops, fires on_close once on Holder::drop, and still retains any
        // surviving Backed allocation until it drops.
        let claim = host.insert_committed(
            tag,
            8192,
            &[],
            EntryBehavior::for_class(EntryClass::Committed(tag)),
        );
        let held_entry = claim.entry();
        assert!(!held_entry.closed(), "Holder-owned Record must start open");
        let fired = Arc::new(AtomicUsize::new(0));
        let fired_cb = Arc::clone(&fired);
        held_entry.on_close(Box::new(move || {
            fired_cb.fetch_add(1, Ordering::AcqRel);
        }));
        assert_eq!(fired.load(Ordering::Acquire), 0);
        let live = Backed::take(&held_entry, 4096, Wiring::Pageable, |_| Ok::<_, Refused>(()))
            .expect("take held");
        drop(claim);
        assert!(held_entry.closed(), "Holder::drop must close Record");
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(host.allocated(), 4096);
        drop(held_entry);
        assert_eq!(host.allocated(), 4096);
        drop(live);
        assert_eq!(host.allocated(), 0);
    }
}

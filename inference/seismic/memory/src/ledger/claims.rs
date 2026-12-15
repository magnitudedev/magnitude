//! Generic owner-scoped entry holders ([`Claim`], [`Cached`], [`GroupedClaim`]),
//! [`PoolDraw`], and the confined [`Charges`] allocation capability.
//!
//! Every holder carries a strong `Arc<Store>` through [`Holder`] / [`Record`],
//! so physical store state outlives owner/device teardown until the last claim,
//! charge, or deferred free completes.

use std::collections::BTreeSet;
use std::sync::Arc;

use seismic_topology::{ConstraintId, StoreIdentity};

use crate::entry::Entry;

use super::admission::{
    admit_cache_in_registry, AdmitBudget, AdmitIntent, AdmitOutcome, Short, StoreRequirement,
};
use super::changes::{Claiming, Keeping};
use super::charges::{Holder, Ledger};
use super::grant::{Grant, GrantMode, Granted};
use super::state::{
    EntryBehavior, EntryClass, EntryId, GuaranteeId, OwnerId, OwnerTag, PoolId, Reclaim,
    ReclaimClass, Value,
};

/// Bytes drawn from one owner-scoped granule pool (`PoolId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PoolDraw {
    pub pool: PoolId,
    pub bytes: u64,
}

impl PoolDraw {
    pub const fn new(pool: PoolId, bytes: u64) -> Self {
        Self { pool, bytes }
    }
}

/// Confined allocation capability minted from an admitted [`GroupedClaim`] (or
/// [`Claim`]): preserves the exact 1:1 mapping from requirement slot to its
/// authoritative `Arc<dyn Entry>`, even when multiple independent claims land
/// on the same [`StoreIdentity`] (e.g. ordinary CPU RAM + GPU aperture on
/// `HostRam`).
///
/// Holding [`Charges`] keeps the underlying `Arc<Store>` alive through the
/// last allocation charged to it.
#[derive(Clone, Default)]
pub struct Charges {
    slots: Vec<Option<(StoreIdentity, Arc<dyn Entry>)>>,
}

impl Charges {
    pub(crate) fn from_slots(slots: Vec<Option<(StoreIdentity, Arc<dyn Entry>)>>) -> Self {
        Self { slots }
    }

    /// The entry for requirement slot `index`, if that requirement was
    /// non-pooled and still live when this capability was minted.
    pub fn for_requirement(&self, index: usize) -> Option<&Arc<dyn Entry>> {
        self.slots
            .get(index)
            .and_then(|slot| slot.as_ref().map(|(_, e)| e))
    }

    /// The entry for requirement slot `index`, panicking if missing.
    pub fn require_requirement(&self, index: usize) -> &Arc<dyn Entry> {
        self.for_requirement(index).unwrap_or_else(|| {
            panic!("invariant violated: Charges has no entry for requirement slot {index}")
        })
    }

    /// All entries belonging to `store`, in requirement order.
    pub fn entries_for(&self, store: &StoreIdentity) -> Vec<&Arc<dyn Entry>> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref())
            .filter(|(sid, _)| sid == store)
            .map(|(_, entry)| entry)
            .collect()
    }

    /// The unique entry for `store`, if covered by this capability.
    ///
    /// # Panics
    /// If more than one independent entry in this `Charges` targets `store`
    /// (use [`Self::for_requirement`] or [`Self::entries_for`] instead).
    pub fn entry(&self, store: &StoreIdentity) -> Option<&Arc<dyn Entry>> {
        let mut matches = self
            .slots
            .iter()
            .filter_map(|slot| slot.as_ref())
            .filter(|(sid, _)| sid == store)
            .map(|(_, entry)| entry);
        let first = matches.next()?;
        assert!(
            matches.next().is_none(),
            "invariant violated: Charges has multiple independent entries on {store:?}; index by requirement slot via for_requirement()"
        );
        Some(first)
    }

    /// The unique entry for `store`, panicking if missing or ambiguous.
    pub fn require(&self, store: &StoreIdentity) -> &Arc<dyn Entry> {
        self.entry(store)
            .unwrap_or_else(|| panic!("invariant violated: Charges does not cover store {store:?}"))
    }

    pub fn entries(&self) -> impl Iterator<Item = (usize, &StoreIdentity, &Arc<dyn Entry>)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|(sid, e)| (i, sid, e)))
    }

    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A committed claim in one store: the right to allocate its bytes, held until
/// dropped. Not `Clone`: one holder.
#[must_use]
pub struct Claim {
    record: Holder,
    tag: OwnerTag,
}

impl Claim {
    pub(crate) fn new(record: Holder, tag: OwnerTag) -> Self {
        Self { record, tag }
    }

    pub fn id(&self) -> EntryId {
        self.record.id()
    }

    pub fn tag(&self) -> OwnerTag {
        self.tag
    }

    pub fn owner(&self) -> OwnerId {
        self.tag.owner
    }

    pub fn store(&self) -> &StoreIdentity {
        self.record.store.identity()
    }

    /// Handle to this claim as a lending guarantee ([`GuaranteeId`]), scoped
    /// to this physical store and entry lifecycle.
    pub fn guarantee_id(&self) -> GuaranteeId {
        GuaranteeId::new(self.store().clone(), self.record.id())
    }

    pub fn bytes(&self) -> u64 {
        self.record.store.lock().entry(self.id()).bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.record.store.lock().entry(self.id()).allocated
    }

    pub fn wired_bytes(&self) -> u64 {
        self.record.store.lock().entry(self.id()).wired
    }

    pub fn pool_draws(&self) -> Vec<PoolDraw> {
        self.record
            .store
            .lock()
            .entry_pool_draws(self.id())
            .iter()
            .map(|&(pool, bytes)| PoolDraw { pool, bytes })
            .collect()
    }

    /// Bytes drawn by this claim from `pool`.
    pub fn pool_draw_bytes(&self, pool: PoolId) -> u64 {
        self.record
            .store
            .lock()
            .entry_pool_draws(self.id())
            .iter()
            .find(|&&(p, _)| p == pool)
            .map_or(0, |&(_, b)| b)
    }

    /// This committed claim's current per-byte [`Value`].
    pub fn value(&self) -> Value {
        self.record.store.lock().entry(self.id()).value
    }

    /// Update this committed claim's per-byte [`Value`] (moves
    /// `holdings_generation` only, never `byte_holdings_generation`).
    pub fn set_value(&self, value: Value) {
        let mut state = self.record.store.lock();
        let entry = state.entry(self.id());
        if entry.value != value {
            entry.value = value;
            state.holdings += 1;
        }
    }

    /// Update this claim's non-shrinking reservation floor to at least `floor`
    /// (clamped to current `entry.bytes`).
    pub fn set_reserved_floor(&mut self, floor: u64) {
        let mut state = self.record.store.lock();
        let entry = state.entry(self.id());
        entry.reserved_floor = entry.reserved_floor.max(floor.min(entry.bytes));
    }

    /// Shrink up to `bytes` of unallocated coverage from this claim in place,
    /// returning the bytes actually shrunk.
    pub fn shrink_unallocated(&mut self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let mut state = self.record.store.lock();
        let entry = *state.entry(self.id());
        let taken = bytes.min(entry.bytes.saturating_sub(entry.allocated));
        if taken > 0 {
            state.resize(self.id(), entry.bytes - taken);
        }
        taken
    }

    /// Split off `bytes` of unallocated coverage from this claim into a new
    /// committed [`Claim`] in the same store atomically under one lock.
    ///
    /// # Panics
    /// If `bytes` exceeds this claim's unallocated bytes.
    pub fn split_to(
        &mut self,
        bytes: u64,
        new_tag: OwnerTag,
        pool_draws: &[PoolDraw],
        behavior: EntryBehavior,
    ) -> Claim {
        let mut state = self.record.store.lock();
        let entry = *state.entry(self.id());
        let unallocated = entry.bytes.saturating_sub(entry.allocated);
        assert!(
            bytes <= unallocated,
            "invariant violated: claim splits off {bytes} bytes of its {unallocated} unallocated"
        );
        if bytes > 0 {
            state.resize(self.id(), entry.bytes - bytes);
        }
        let constraints = state
            .entry_constraints(self.id())
            .cloned()
            .unwrap_or_default();
        let draws: Vec<(PoolId, u64)> = pool_draws.iter().map(|d| (d.pool, d.bytes)).collect();
        let id = state.insert_with_constraints(
            EntryClass::Committed(new_tag),
            bytes,
            &draws,
            constraints,
            behavior,
        );
        drop(state);
        Claim::new(Holder::new(self.record.store.clone(), id), new_tag)
    }

    /// Merge another committed [`Claim`] from the same store into `self`
    /// atomically under one lock (folding bytes, allocated, wired, pool draws,
    /// and guarantee loans), then retire `other` cleanly without releasing its
    /// merged bytes.
    pub fn merge_from(&mut self, other: Claim) {
        assert!(
            Arc::ptr_eq(&self.record.store, &other.record.store),
            "invariant violated: merging Claim entries from different stores"
        );
        assert_ne!(self.id(), other.id(), "invariant violated: merging a Claim into itself");
        {
            let mut state = self.record.store.lock();
            state.merge(other.id(), self.id());
        }
        other.record.mark_merged();
        drop(other);
    }

    /// The scope's allocation-change coordinator ([`super::changes::Changes`]).
    pub fn changes(&self) -> &Arc<super::changes::Changes> {
        &self.record.store.changes
    }

    /// The entry Seismic charges what it allocates for this claim.
    ///
    /// # Panics
    /// For a pooled claim, whose granules its pool's entry allocates.
    pub fn entry(&self) -> Arc<dyn Entry> {
        assert!(
            !self.record.store.lock().is_pooled(self.id()),
            "invariant violated: pooled claim {:?} allocates through its pool's entry",
            self.tag
        );
        self.record.entry()
    }

    /// Confined single-store [`Charges`] capability for this claim.
    pub fn charges(&self) -> Charges {
        Charges::from_slots(vec![Some((self.store().clone(), self.entry()))])
    }

    /// Release what its allocations did not take, once they are made.
    ///
    /// # Panics
    /// For a pooled claim.
    pub fn fit_allocated(&mut self) {
        self.fit_allocated_with_reserve(0);
    }

    /// Like [`Self::fit_allocated`], while preserving up to `reserve`
    /// unallocated bytes inside the claim (returning the bytes preserved).
    pub fn fit_allocated_with_reserve(&mut self, reserve: u64) -> u64 {
        let mut state = self.record.store.lock();
        assert!(
            !state.is_pooled(self.id()),
            "invariant violated: pooled claim {:?} cannot be fitted",
            self.tag
        );
        let entry = *state.entry(self.id());
        let unallocated = entry.bytes.saturating_sub(entry.allocated);
        let kept = unallocated.min(reserve);
        let target = entry.allocated.saturating_add(kept);
        if entry.bytes > target {
            state.resize(self.id(), target);
        }
        state.entry(self.id()).reserved_floor = if kept > 0 { target } else { 0 };
        kept
    }

    pub fn reserved_floor(&self) -> u64 {
        self.record.store.lock().entry(self.id()).reserved_floor
    }

    /// Turn this committed claim into a [`Cached`] holding in place, preserving
    /// its bytes, allocated bytes, and pool draws.
    pub fn into_cache(
        self,
        reclaim_class: ReclaimClass,
        value: Value,
        reclaim: Reclaim,
    ) -> Cached {
        {
            let mut state = self.record.store.lock();
            let class = EntryClass::Cache(self.tag, reclaim_class);
            let mut behavior = EntryBehavior::for_class(class);
            behavior.residency_priority = state.entry(self.id()).behavior.residency_priority;
            state.turn(self.id(), class, behavior);
            state.entry(self.id()).value = value;
            state.reclaim.insert(self.id(), reclaim);
        }
        Cached {
            record: self.record,
            tag: self.tag,
            reclaim_class,
        }
    }

    /// Lend `bytes` of `pool` coverage from this guarantee claim to a new child
    /// [`Claim`]. Dropping the child returns all unused lent coverage back to
    /// this guarantee while preserving any physical pool backing in use.
    pub fn lend_from(
        &self,
        claiming: &Claiming,
        child_tag: OwnerTag,
        pool: PoolId,
        bytes: u64,
        behavior: EntryBehavior,
    ) -> Result<Claim, Short> {
        claiming.of_scope(&self.record.store.changes);
        let mut state = self.record.store.lock();
        let avail = state
            .entry_pool_draws(self.id())
            .iter()
            .find(|&&(p, _)| p == pool)
            .map_or(0, |&(_, b)| b);
        if avail < bytes {
            return Err(Short {
                store: self.record.store.identity.clone(),
                constraint: None,
                required: bytes,
                over: bytes - avail,
            });
        }
        let constraints = state
            .entry_constraints(self.id())
            .cloned()
            .unwrap_or_default();
        let child_id = state.insert_with_constraints(
            EntryClass::Committed(child_tag),
            0,
            &[],
            constraints,
            behavior,
        );
        state.lend_from(child_id, self.guarantee_id(), pool, bytes);
        drop(state);
        Ok(Claim::new(
            Holder::new(self.record.store.clone(), child_id),
            child_tag,
        ))
    }

    /// Explicitly return up to `bytes` of lent coverage in `pool` back to the
    /// lending guarantee(s) before this child claim drops, preserving the
    /// remaining backing in use. Returns the bytes actually returned.
    pub fn return_lent(&mut self, pool: PoolId, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let mut state = self.record.store.lock();
        let id = self.id();
        let Some(loans) = state.lent.get_mut(&id) else {
            return 0;
        };
        let mut remaining = bytes;
        let mut returned_to: Vec<(GuaranteeId, u64)> = Vec::new();
        for (g, p, lent_bytes) in loans.iter_mut() {
            if *p != pool || remaining == 0 || *lent_bytes == 0 {
                continue;
            }
            let give = (*lent_bytes).min(remaining);
            *lent_bytes -= give;
            remaining -= give;
            returned_to.push((g.clone(), give));
        }
        loans.retain(|(_, _, b)| *b > 0);
        if loans.is_empty() {
            state.lent.remove(&id);
        }
        let total_returned = bytes - remaining;
        if total_returned == 0 {
            return 0;
        }
        // Shrink child draws for `pool`.
        let child_bytes = state.entry(id).bytes;
        let mut child_draws = state.entry_pool_draws(id).to_vec();
        for (p, b) in &mut child_draws {
            if *p == pool {
                *b = b.saturating_sub(total_returned);
            }
        }
        state.resize_with_draws(id, child_bytes - total_returned, &child_draws);
        // Credit back each still-live guarantee.
        for (guarantee, amt) in returned_to {
            let slot_id = guarantee.entry;
            if !state.held.contains_key(&slot_id) {
                continue;
            }
            let has = state.held[&slot_id].bytes;
            let mut slot_draws = state.entry_pool_draws(slot_id).to_vec();
            slot_draws.push((pool, amt));
            state.resize_with_draws(slot_id, has + amt, &slot_draws);
        }
        total_returned
    }
}

/// A reclaimable cache holding in one store. Not `Clone`: one holder.
#[must_use]
pub struct Cached {
    record: Holder,
    tag: OwnerTag,
    reclaim_class: ReclaimClass,
}

impl Cached {
    pub(crate) fn new(record: Holder, tag: OwnerTag, reclaim_class: ReclaimClass) -> Self {
        Self {
            record,
            tag,
            reclaim_class,
        }
    }

    pub fn id(&self) -> EntryId {
        self.record.id()
    }

    pub fn tag(&self) -> OwnerTag {
        self.tag
    }

    pub fn owner(&self) -> OwnerId {
        self.tag.owner
    }

    pub fn reclaim_class(&self) -> ReclaimClass {
        self.reclaim_class
    }

    pub fn store(&self) -> &StoreIdentity {
        self.record.store.identity()
    }

    pub fn bytes(&self) -> u64 {
        self.record.store.lock().entry(self.id()).bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.record.store.lock().entry(self.id()).allocated
    }

    pub fn released(&self) -> u64 {
        self.record.store.lock().entry(self.id()).releasing
    }

    /// Total live and deferred-releasing bytes tracked for this cache entry
    /// under one lock acquisition.
    pub fn total_bytes(&self) -> u64 {
        let mut state = self.record.store.lock();
        let entry = state.entry(self.id());
        entry.bytes.saturating_add(entry.releasing)
    }

    /// Bytes drawn by this cache entry from `pool`.
    pub fn pool_draw_bytes(&self, pool: PoolId) -> u64 {
        self.record
            .store
            .lock()
            .entry_pool_draws(self.id())
            .iter()
            .find(|&&(p, _)| p == pool)
            .map_or(0, |&(_, b)| b)
    }

    /// Shrink a pooled cache entry in place to at most `bytes`, leaving
    /// physical pool allocations untouched and updating pool spare atomically.
    pub fn shrink_to(&mut self, bytes: u64) {
        let mut state = self.record.store.lock();
        assert!(
            state.is_pooled(self.id()),
            "invariant violated: shrink_to called on non-pooled cache entry {:?}",
            self.tag
        );
        let current = state.entry(self.id()).bytes;
        if bytes < current {
            state.resize(self.id(), bytes);
        }
    }

    /// Atomically fold another pooled [`Cached`] entry of the same store and
    /// pool into `self` under one lock (preventing transient double-count
    /// spikes) and drop `other`.
    pub fn merge_from(&mut self, other: Cached) {
        assert!(
            Arc::ptr_eq(&self.record.store, &other.record.store),
            "invariant violated: merging Cached entries from different stores"
        );
        assert_ne!(
            self.id(),
            other.id(),
            "invariant violated: merging a Cached entry into itself"
        );
        {
            let mut state = self.record.store.lock();
            assert!(
                state.is_pooled(self.id()) && state.is_pooled(other.id()),
                "invariant violated: merge_from requires pooled cache entries"
            );
            let dst_draws = state.entry_pool_draws(self.id()).to_vec();
            let src_draws = state.entry_pool_draws(other.id()).to_vec();
            let dst = *state.entry(self.id());
            let src = *state.entry(other.id());
            assert_eq!(src.allocated, 0, "invariant violated: pooled cache holds no direct allocation");
            assert_eq!(src.releasing, 0, "invariant violated: pooled cache holds no direct releasing bytes");
            let combined = dst
                .bytes
                .checked_add(src.bytes)
                .expect("invariant violated: merged pooled cache bytes overflow u64");
            let mut combined_draws = dst_draws;
            combined_draws.extend(src_draws);
            state.resize_with_draws(other.id(), 0, &[]);
            state.resize_with_draws(self.id(), combined, &combined_draws);
        }
        drop(other);
    }

    /// Split off `bytes` of pooled cache into a new pooled [`Cached`] entry in
    /// `target_pool` atomically under one lock.
    pub fn split_pooled(
        &mut self,
        bytes: u64,
        new_tag: OwnerTag,
        reclaim_class: ReclaimClass,
        target_pool: PoolId,
    ) -> Cached {
        let mut state = self.record.store.lock();
        assert!(
            state.is_pooled(self.id()),
            "invariant violated: split_pooled called on non-pooled cache entry {:?}",
            self.tag
        );
        let current = state.entry(self.id()).bytes;
        let rest = current
            .checked_sub(bytes)
            .expect("invariant violated: split takes more than the holding has");
        let constraints = state
            .entry_constraints(self.id())
            .cloned()
            .unwrap_or_default();
        state.resize(self.id(), rest);
        let class = EntryClass::Cache(new_tag, reclaim_class);
        let id = state.insert_with_constraints(
            class,
            bytes,
            &[(target_pool, bytes)],
            constraints,
            EntryBehavior::for_class(class),
        );
        if let Some(reclaim) = state.reclaim.get(&self.id()).cloned() {
            state.reclaim.insert(id, reclaim);
        }
        drop(state);
        Cached::new(Holder::new(self.record.store.clone(), id), new_tag, reclaim_class)
    }

    /// Attempt to re-commit this cache entry in place during a change's
    /// [`Keeping`] phase; returns `Err(self)` if claims took any part of it
    /// (still releasing or partially unallocated).
    pub fn try_keep(
        self,
        keeping: &Keeping,
        new_tag: OwnerTag,
        behavior: EntryBehavior,
    ) -> Result<Claim, Cached> {
        keeping.may_keep(&self.record.store.changes);
        let mut state = self.record.store.lock();
        let entry = *state.entry(self.id());
        let pooled = state.is_pooled(self.id());
        if entry.releasing > 0 || (!pooled && entry.allocated != entry.bytes) {
            drop(state);
            return Err(self);
        }
        state.reclaim.remove(&self.id());
        state.turn(self.id(), EntryClass::Committed(new_tag), behavior);
        drop(state);
        Ok(Claim {
            record: self.record,
            tag: new_tag,
        })
    }

    /// The scope's allocation-change coordinator ([`super::changes::Changes`]).
    pub fn changes(&self) -> &Arc<super::changes::Changes> {
        &self.record.store.changes
    }

    pub fn value(&self) -> Value {
        self.record.store.lock().entry(self.id()).value
    }

    /// Update this cache entry's per-byte [`Value`] (moves `holdings_generation`
    /// only, never `byte_holdings_generation`).
    pub fn set_value(&self, value: Value) {
        let mut state = self.record.store.lock();
        let entry = state.entry(self.id());
        if entry.value != value {
            entry.value = value;
            state.holdings += 1;
        }
    }

    pub fn set_reclaim(&self, reclaim: Reclaim) {
        let mut state = self.record.store.lock();
        state.reclaim.insert(self.id(), reclaim);
    }

    /// The entry Seismic charges for non-pooled cache allocations.
    pub fn entry(&self) -> Arc<dyn Entry> {
        assert!(
            !self.record.store.lock().is_pooled(self.id()),
            "invariant violated: pooled cache {:?} allocates through its pool's entry",
            self.tag
        );
        self.record.entry()
    }

    /// Re-commit this cache entry in place during a change's [`Keeping`] phase
    /// (before any claims are made in that change).
    pub fn keep(self, keeping: &Keeping, behavior: EntryBehavior) -> Claim {
        keeping.may_keep(&self.record.store.changes);
        {
            let mut state = self.record.store.lock();
            let releasing = state.entry(self.id()).releasing;
            assert_eq!(
                releasing, 0,
                "invariant violated: Cached::keep called on entry {:?} with {} releasing bytes",
                self.tag, releasing
            );
            state.reclaim.remove(&self.id());
            state.turn(self.id(), EntryClass::Committed(self.tag), behavior);
        }
        Claim {
            record: self.record,
            tag: self.tag,
        }
    }
}

/// All-or-none multi-store + multi-constraint claim group.
///
/// Preserves the exact 1:1 requirement-slot indexing so multiple independent
/// claims on the same [`StoreIdentity`] remain distinct, can be bound through
/// their exact bounded [`Entry`], and can be released independently.
///
/// Holds strong `Arc<Store>` references via its constituent [`Claim`]s and
/// releases all remaining coverage cleanly on drop (including on unwind).
#[must_use]
pub struct GroupedClaim {
    claims: Vec<Option<Claim>>,
}

impl GroupedClaim {
    pub(crate) fn new(claims: Vec<Claim>) -> Self {
        Self {
            claims: claims.into_iter().map(Some).collect(),
        }
    }

    /// Live claim at requirement slot `index`, or `None` if out of bounds or
    /// already independently released/taken.
    pub fn claim(&self, index: usize) -> Option<&Claim> {
        self.claims.get(index).and_then(Option::as_ref)
    }

    /// Mutable reference to the live claim at requirement slot `index`.
    pub fn claim_mut(&mut self, index: usize) -> Option<&mut Claim> {
        self.claims.get_mut(index).and_then(Option::as_mut)
    }

    /// Extract the claim at requirement slot `index` so it can be managed or
    /// dropped independently of the rest of the group.
    pub fn take_claim(&mut self, index: usize) -> Option<Claim> {
        self.claims.get_mut(index).and_then(Option::take)
    }

    /// Drop and release the claim at requirement slot `index` independently
    /// without affecting other claims in the group. Returns `true` if a live
    /// claim was released.
    pub fn release_claim(&mut self, index: usize) -> bool {
        self.take_claim(index).is_some()
    }

    /// All currently live claims in requirement order.
    pub fn claims(&self) -> Vec<&Claim> {
        self.claims.iter().filter_map(Option::as_ref).collect()
    }

    /// Consume this group into all currently live claims in requirement order.
    pub fn into_claims(self) -> Vec<Claim> {
        self.claims.into_iter().flatten().collect()
    }

    /// All currently live claims belonging to `store`, in requirement order.
    pub fn claims_for(&self, store: &StoreIdentity) -> Vec<&Claim> {
        self.claims
            .iter()
            .filter_map(Option::as_ref)
            .filter(|c| c.store() == store)
            .collect()
    }

    /// The unique live claim for `store`.
    ///
    /// # Panics
    /// If more than one live claim in this group targets `store` (use
    /// [`Self::claim`] or [`Self::claims_for`] instead).
    pub fn claim_for(&self, store: &StoreIdentity) -> Option<&Claim> {
        let mut matches = self
            .claims
            .iter()
            .filter_map(Option::as_ref)
            .filter(|c| c.store() == store);
        let first = matches.next()?;
        assert!(
            matches.next().is_none(),
            "invariant violated: GroupedClaim has multiple live claims on {store:?}; index by requirement slot via claim()"
        );
        Some(first)
    }

    pub fn total_bytes(&self) -> u64 {
        self.claims
            .iter()
            .filter_map(Option::as_ref)
            .map(Claim::bytes)
            .sum()
    }

    /// Build the confined [`Charges`] capability preserving every non-pooled
    /// claim at its exact requirement slot index (never overwriting when
    /// multiple claims share a [`StoreIdentity`]).
    pub fn charges(&self) -> Charges {
        let slots = self
            .claims
            .iter()
            .map(|slot| {
                let claim = slot.as_ref()?;
                if claim.record.store.lock().is_pooled(claim.id()) {
                    None
                } else {
                    Some((claim.store().clone(), claim.entry()))
                }
            })
            .collect();
        Charges::from_slots(slots)
    }

    /// Build a single-requirement [`Charges`] projection for requirement slot
    /// `index`.
    pub fn charges_for(&self, index: usize) -> Option<Charges> {
        let claim = self.claim(index)?;
        if claim.record.store.lock().is_pooled(claim.id()) {
            return None;
        }
        Some(claim.charges())
    }
}

impl Ledger {
    /// Hold `bytes` of free room as a reclaimable [`Cached`] entry of
    /// `(tag, reclaim_class)` (optionally drawing from `pool_draws`). Routed
    /// through the shared [`evaluate_intent`] evaluator so pool-spare
    /// deduction is monotonic and all applicable process-level constraints are
    /// enforced.
    pub fn cache(
        &self,
        tag: OwnerTag,
        reclaim_class: ReclaimClass,
        bytes: u64,
        pool_draws: &[PoolDraw],
        value: Value,
        reclaim: Reclaim,
    ) -> Result<Cached, Short> {
        self.cache_with_constraints(
            tag,
            reclaim_class,
            bytes,
            pool_draws,
            BTreeSet::new(),
            AdmitBudget::Immediate,
            value,
            reclaim,
        )
    }

    /// Like [`Self::cache`], attaching explicit path/allocation-kind
    /// `constraints` and `budget` policy, evaluated through the ONE shared
    /// admission evaluator.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_with_constraints(
        &self,
        tag: OwnerTag,
        reclaim_class: ReclaimClass,
        bytes: u64,
        pool_draws: &[PoolDraw],
        constraints: BTreeSet<ConstraintId>,
        budget: AdmitBudget,
        value: Value,
        reclaim: Reclaim,
    ) -> Result<Cached, Short> {
        admit_cache_in_registry(
            self,
            tag,
            reclaim_class,
            bytes,
            pool_draws,
            constraints,
            budget,
            value,
            reclaim,
        )
    }

    /// Admit a committed [`Grant`] of `bytes` in this store, crediting an
    /// attached process's footprint according to `mode` and enforcing all
    /// applicable process-level constraints through the owning registry.
    pub fn grant(
        &self,
        claiming: &Claiming,
        tag: OwnerTag,
        bytes: u64,
        mode: GrantMode,
    ) -> Result<Grant, Short> {
        let intent = AdmitIntent::new(
            tag.owner,
            vec![StoreRequirement::committed(
                self.store.identity.clone(),
                tag,
                bytes,
            )],
        );
        match self.admit(claiming, intent) {
            AdmitOutcome::Admitted(group) => {
                let claims = group.into_claims();
                let claim = claims
                    .into_iter()
                    .next()
                    .expect("single-store grant admits one claim");
                let id = claim.id();
                let mut state = self.store.lock();
                state.grants.insert(id, Granted::new(mode));
                drop(state);
                Ok(Grant::new(claim.record))
            }
            AdmitOutcome::Short(short) => Err(short),
            AdmitOutcome::Pending(_) => Err(Short {
                store: self.store.identity.clone(),
                constraint: None,
                required: bytes,
                over: bytes,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::Wiring;
    use crate::ledger::headroom::DiscreteCacheReservePolicy;
    use crate::ledger::registry::Ledgers;
    use crate::ledger::state::{CacheReclaimer, ReclaimError, ReclaimOutcome, ReliefBoundary};
    use crate::ledger::supply::Reading;
    use crate::observation::{ColdPages, Counted, Harm, HostSample, Lag, PressureLevel, Supply};
    use std::num::NonZeroU64;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    const MIB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;
    const NO_LAG: Lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    struct ShrinkingCacheReclaimer {
        cached: Mutex<Option<Cached>>,
    }

    impl CacheReclaimer for ShrinkingCacheReclaimer {
        fn reclaim(
            &self,
            need: u64,
            _boundary: ReliefBoundary,
        ) -> Result<ReclaimOutcome, ReclaimError> {
            let mut slot = self.cached.lock().expect("reclaimer lock");
            let Some(cached) = slot.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let have = cached.bytes();
            if have == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            let cut = need.min(have);
            if cut == have {
                *slot = None;
            } else {
                cached.shrink_to(have - cut);
            }
            Ok(ReclaimOutcome::Reclaimed(cut))
        }
    }

    /// Issue #421 regression: on a discrete GPU's `HostRam` ledger, a backed
    /// `Table` cache (`HostOverflow`) yields synchronously when pinned
    /// `HostTier` expands via `AdmitBudget::Pinned` instead of returning
    /// `Short`.
    #[test]
    fn backing_pinned_reclaims_host_overflow_table_cache_synchronously() {
        let t0 = Instant::now();
        let scope = Ledgers::scripted(move || t0);
        let host = scope.ledger(StoreIdentity::HostRam);
        let owner = scope.mint_owner();
        let pool = PoolId::new(owner, 1);
        let absent_tag = OwnerTag::new(owner, 10);
        let backing_tag = OwnerTag::new(owner, 11);
        let bank_tag = OwnerTag::new(owner, 12);
        let table_tag = OwnerTag::new(owner, 13);
        let bank_class = ReclaimClass(3);
        let table_class = ReclaimClass(2);

        let _pool_entries = host.open_pool_entries(pool, absent_tag, NonZeroU64::new(GB).unwrap());
        let sample = HostSample {
            at: t0,
            page_bytes: 4096,
            total: 16 * GB,
            supply: Supply {
                free_beyond_target: (8 * GB) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: Counted { at: t0, lag: Duration::ZERO },
            cold: ColdPages { machine: 0, own: None },
            evicted_anon: 0,
            own_reclaimed: None,
            wired: None,
            harm: Some(Harm { machine: 0, own: 0 }),
            pressure: Some(PressureLevel::Normal),
            lag: NO_LAG,
            user_reserve: 0,
            user_cap: None,
        };
        host.read(host.sampled(t0), Reading::host(&sample));
        assert_eq!(host.estimate().pinned_budget(), 7 * GB);

        let _guard = host.changes().own();
        let pinned_bank = host.changes().change(|keeping| {
            let mut req = StoreRequirement::committed(StoreIdentity::HostRam, backing_tag, 4 * GB);
            req.budget = AdmitBudget::Pinned;
            req.pool_draws = vec![PoolDraw::new(pool, 4 * GB)];
            let AdmitOutcome::Admitted(group) =
                host.admit(&keeping.claims(), AdmitIntent::new(owner, vec![req]))
            else {
                panic!("4 GiB pinned HostTier must fit");
            };
            group
                .into_claims()
                .into_iter()
                .next()
                .unwrap()
                .into_cache(bank_class, Value::NONE, Reclaim::Unbacked)
        });

        let reclaimer = Arc::new(ShrinkingCacheReclaimer {
            cached: Mutex::new(None),
        });
        let dyn_reclaimer: Arc<dyn CacheReclaimer> = reclaimer.clone();
        let overflow_cached = host
            .cache_with_constraints(
                table_tag,
                table_class,
                3 * GB,
                &[PoolDraw::new(pool, 3 * GB)],
                BTreeSet::new(),
                AdmitBudget::Immediate,
                Value::NONE,
                Reclaim::Backed(Arc::downgrade(&dyn_reclaimer)),
            )
            .expect("3 GiB pageable HostOverflow fits");
        *reclaimer.cached.lock().expect("reclaimer lock") = Some(overflow_cached);
        assert_eq!(host.estimate().pinned_budget().saturating_sub(host.estimate().held_now()), 0);

        // Pinned HostTier expands by 2 GiB: `AdmitBudget::Pinned` must
        // synchronously reclaim 2 GiB from backed `Table` cache.
        let grow_claim = host.changes().change(|keeping| {
            let mut req = StoreRequirement::committed(StoreIdentity::HostRam, bank_tag, 2 * GB);
            req.budget = AdmitBudget::Pinned;
            req.pool_draws = vec![PoolDraw::new(pool, 2 * GB)];
            match host.admit(&keeping.claims(), AdmitIntent::new(owner, vec![req])) {
                AdmitOutcome::Admitted(group) => group.into_claims().into_iter().next().unwrap(),
                AdmitOutcome::Short(short) => {
                    panic!("backing_pinned must reclaim pageable HostOverflow Table cache: {short:?}")
                }
                AdmitOutcome::Pending(_) => panic!("synchronous Table reclaim must not be pending"),
            }
        });
        assert_eq!(
            reclaimer
                .cached
                .lock()
                .expect("reclaimer lock")
                .as_ref()
                .map_or(0, Cached::bytes),
            GB,
            "HostOverflow Table cache must yield 2 GiB synchronously"
        );

        *reclaimer.cached.lock().expect("reclaimer lock") = None;
        host.changes().change(|_| {
            drop(grow_claim);
            drop(pinned_bank);
        });
    }
}

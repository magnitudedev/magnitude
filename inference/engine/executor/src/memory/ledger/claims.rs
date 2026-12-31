//! The holders of entries ([`Claim`], [`Cached`], [`ArenaClaim`]) and the
//! way a view takes them.

use std::num::NonZeroU64;
use std::sync::Arc;

use super::admission::{AdmitBudget, AdmitPolicy, Over, Reclaim, Short};
use super::changes::{Claiming, Keeping};
use super::charges::Holder;
use super::estimate::Estimate;
use super::state::{EntryId, PoolKey};
use super::view::Ledger;
use super::vocabulary::{CacheKind, CommittedKind, Holding, Need, PoolClass, Value, size};

/// A committed claim: the right to allocate its bytes, held until dropped.
/// Dropping it frees its bytes once no allocation Seismic charged to it
/// remains ([`Self::entry`]); its holder drops it once no GPU fence reads
/// them. Not `Clone`: one holder.
#[must_use]
pub struct Claim {
    record: Holder,
    kind: CommittedKind,
}

/// The arena's claim, carved once at load from what the load recorded
/// allocating and living for the load: its graph scratch, the held pass's
/// buffers and the floor's group of one place, the bytes of the load's own
/// graph placement. A group's class beyond one place is never the arena's:
/// it is claimed as the group opens and freed as it closes
/// ([`CommittedKind::GroupClass`]).
#[must_use]
pub struct ArenaClaim {
    claims: Vec<Claim>,
}

impl ArenaClaim {
    /// The arena's claims, each charged the allocation it was made for.
    pub(super) fn of(claims: Vec<Claim>) -> Self {
        Self { claims }
    }

    pub fn bytes(&self) -> u64 {
        self.claims.iter().map(Claim::bytes).sum()
    }

    /// What the arena's allocations charged its claims.
    #[cfg(test)]
    pub(crate) fn allocated(&self) -> u64 {
        self.claims.iter().map(Claim::allocated_bytes).sum()
    }
}

/// A cache holding: the right to allocate its bytes, held until dropped.
/// Dropping it frees its bytes, as a claim's, and what it yielded. A claim
/// may take its bytes in process ([`Ledger::claim`]): its holder reads what
/// it still holds from [`Self::bytes`] and evicts the rest; Seismic frees
/// that memory through the entry, and the claim allocates it only then.
/// Its holder takes it up again only in a change's keep phase
/// ([`Keeping::keep`]), before that change claims anything.
#[must_use]
pub struct Cached {
    record: Holder,
    kind: CacheKind,
    #[cfg(test)]
    pub(super) _reclaimer: Option<Arc<dyn super::admission::CacheReclaimer>>,
}

impl Ledger {
    /// Hold `bytes` of committed memory of `kind`, an allocation about to
    /// be made, admitted at `held`, a reading of the store a load holds,
    /// or else at the latest (a domain's claim as it serves): the one way
    /// an allocation's claim is taken in a store
    /// ([`DeviceLedgers::claim`], [`DeviceLedgers::claim_at`]), in
    /// `claiming`, a change's claim phase. Cache yields to it in rank
    /// order; nothing is preempted. Refused, nothing is held.
    ///
    /// # Panics
    /// For a request's state, which is reserved by its own path
    /// ([`Self::reserve`]), or a grant ([`Self::grant`]).
    pub fn claim_at(&self, claiming: &Claiming, held: Option<&Estimate>, kind: CommittedKind, bytes: u64) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        assert!(!matches!(kind, CommittedKind::Request(_) | CommittedKind::Grant(_)), "a {kind:?} claim is taken by its own path");
        let recurrent_bytes = if kind == CommittedKind::RequestSlot {
            self.shape.startup_recurrent_slot_bytes().min(bytes)
        } else {
            0
        };
        let id = self.admit_or_reclaim(AdmitPolicy {
            at: held.map(|held| held.read),
            kind,
            bytes,
            recurrent_bytes,
            exact_alloc: None,
            prefix_transfer: (0, 0),
            of: |_| true,
            budget: AdmitBudget::Store,
            within_boundary: false,
            allow_guarantee: true,
        })?;
        Ok(Claim::held(self.clone(), id, kind))
    }

    /// Hold `bytes` of committed memory of `kind` strictly within
    /// [`Estimate::admission_reserve_ceiling`] (`bank_hold_ceiling()` on
    /// discrete stores, `budget()` on unified/host stores) while reclaiming
    /// every cache kind *except* [`CacheKind::Bank`].
    ///
    /// Used by shrinkable/splittable 1-place `GroupClass` prefill arenas when
    /// an elastic expert bank is 100% resident (`all_whole_published()`), so a
    /// prefill overshoot below the discrete reserve ceiling refuses cleanly
    /// (`Err(Short)` -> `ShrinkPrefill` / `Split`) instead of evicting the
    /// whole bank out of `RunStage::Resident` into SSD streaming.
    pub fn claim_within_reserve_excluding_bank(
        &self,
        claiming: &Claiming,
        kind: CommittedKind,
        bytes: u64,
    ) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        assert!(
            !matches!(kind, CommittedKind::Request(_) | CommittedKind::Grant(_)),
            "a {kind:?} claim is taken by its own path"
        );
        let id = self.admit_or_reclaim(AdmitPolicy {
            at: None,
            kind,
            bytes,
            recurrent_bytes: 0,
            exact_alloc: None,
            prefix_transfer: (0, 0),
            of: |ck| ck != CacheKind::Bank,
            budget: AdmitBudget::Reserve,
            within_boundary: false,
            allow_guarantee: true,
        })?;
        Ok(Claim::held(self.clone(), id, kind))
    }

    /// Committed memory for `need`, sized by the formulas, synchronously,
    /// in the one order the holding kinds give: free room, then cache in
    /// rank order (worth least per byte first, [`Value`]). Each cache
    /// holder reads what it still holds from its handle's `bytes`. Refused
    /// where committed memory with the need exceeds the budget.
    ///
    /// # Panics
    /// For a request's state or a grant, as [`Self::claim_at`].
    pub fn claim(&self, claiming: &Claiming, need: Need) -> Result<Claim, Short> {
        let bytes = size(&self.shape, &need);
        self.claim_at(claiming, None, need.kind(), bytes)
    }

    /// Committed memory of `kind` in whole `unit`s, at most `most` of them:
    /// as many as free room, then spare granules, then idle graph slots,
    /// then bank slots above the
    /// floor cover now, yielding that cache as [`Self::claim`] does. It
    /// never preempts a sequence and is never refused: it may hold none
    /// (0 bytes). Its holder reads the units it got from the second value.
    ///
    /// # Panics
    /// For a request's state, which is reserved by its own path.
    pub fn claim_units(&self, claiming: &Claiming, kind: CommittedKind, unit: NonZeroU64, most: u64) -> (Claim, u64) {
        claiming.of_scope(&self.store.changes);
        let (id, units) = self.admit_units(kind, unit, most, true);
        (Claim::held(self.clone(), id, kind), units)
    }

    /// Like [`Self::claim_units`], bounded by
    /// [`Estimate::admission_reserve_ceiling`] and excluding
    /// [`CacheKind::Bank`] from yielding candidates so optional multi-place
    /// `GroupClass` never evicts a 100%-resident expert bank.
    pub fn claim_units_excluding_bank(
        &self,
        claiming: &Claiming,
        kind: CommittedKind,
        unit: NonZeroU64,
        most: u64,
    ) -> (Claim, u64) {
        claiming.of_scope(&self.store.changes);
        let (id, units) = self.admit_units(kind, unit, most, false);
        (Claim::held(self.clone(), id, kind), units)
    }

    /// Hold `bytes` of free room as cache of `kind`, none of it allocated:
    /// the allocation Seismic makes charging it allocates it, so it is
    /// counted once: the pool's entry, for pooled cache (bank slots,
    /// prefixes, spare granules), which holds spare granules in place
    /// first; its own entry ([`Cached::entry`]) otherwise. Refused where
    /// free room is short of them. Free room is the budget less everything
    /// held (`State::free_for`, using `elastic_immediate_free` on elastic
    /// immediate stores); the bank's target subtracts the guarantee before it
    /// asks.
    ///
    /// Note: live state-pool settling (`StateSlabs::settle`) admits pooled
    /// `CacheKind::Prefix` and `CacheKind::Spare` through
    /// [`Self::cache_in_pool`], which further bounds new excess beyond physical
    /// pool `spare` to `bank_free()` so state-pool cache never raids the
    /// `budget() - bank_budget()` elastic reserve band; this generic method
    /// admits up to `State::free_for` (and is also used by unit tests that
    /// intentionally place cache inside `budget() - bank_budget()`).
    pub fn cache(&self, kind: CacheKind, bytes: u64, reclaim: Reclaim) -> Result<Cached, Short> {
        let mut state = self.state();
        let room = state.room_for(&self.store.identity, Holding::Cache(kind), bytes, self.rank);
        if room < bytes {
            return Err(Over { bytes: bytes - room }.of(&self.store.identity, bytes));
        }
        let id = state.insert_for_rank(Holding::Cache(kind), bytes, self.rank);
        state.reclaim.insert(id, reclaim);
        drop(state);
        Ok(Cached {
            record: Holder::new(self.clone(), id),
            kind,
            #[cfg(test)]
            _reclaimer: None,
        })
    }

    /// Hold `bytes` of free room as pooled cache of `kind` explicitly bound to
    /// `class` (e.g. `CacheKind::Spare` or `CacheKind::Prefix` in
    /// [`PoolClass::RecurrentState`]).
    ///
    /// # Panics
    /// Where `kind` is not pooled or incompatible with `class`.
    pub fn cache_in_pool(&self, kind: CacheKind, class: PoolClass, bytes: u64, reclaim: Reclaim) -> Result<Cached, Short> {
        self.cache_in_pool_inner(kind, class, bytes, reclaim, false)
            .map(|cached| cached.expect("exact cache_in_pool always returns a Cached handle"))
    }

    /// Hold up to `bytes` of available room (`spare_of(class)` plus bounded
    /// free room) as pooled cache of `kind` explicitly bound to `class`,
    /// returning `None` only when zero room is available.
    ///
    /// Used by `StateSlabs::settle` so already-allocated pool spare granules
    /// always transfer from `Holding::Pool` into `CacheKind::Prefix` /
    /// `CacheKind::Spare` (attaching their synchronous `StateStore` /
    /// `PrefixCache` reclaimers) instead of failing all-or-nothing when
    /// `bytes > spare_of(class) + bank_free()` and stranding slabs in
    /// `Holding::Pool`.
    ///
    /// # Panics
    /// Where `kind` is not pooled or incompatible with `class`.
    pub fn cache_up_to_in_pool(&self, kind: CacheKind, class: PoolClass, bytes: u64, reclaim: Reclaim) -> Option<Cached> {
        if bytes == 0 {
            return None;
        }
        self.cache_in_pool_inner(kind, class, bytes, reclaim, true)
            .expect("clamped cache_up_to_in_pool never returns Short")
    }

    fn cache_in_pool_inner(
        &self,
        kind: CacheKind,
        class: PoolClass,
        bytes: u64,
        reclaim: Reclaim,
        clamp: bool,
    ) -> Result<Option<Cached>, Short> {
        let holding = Holding::Cache(kind);
        assert!(holding.pooled(), "invariant violated: cache_in_pool called on non-pooled {kind:?}");
        assert!(
            match kind {
                CacheKind::Spare | CacheKind::Prefix => class.is_state(),
                CacheKind::Bank | CacheKind::Table => class.is_records(),
                _ => false,
            },
            "invariant violated: {kind:?} cache cannot live in {class:?} pool"
        );
        let key = PoolKey::of(class, self.rank);
        let mut state = self.state();
        // Production state-pool cache (`Prefix` / `Spare` via
        // `StateSlabs::settle`) may freely occupy already-allocated `spare`
        // granules of its own state pool, but any excess beyond physical pool
        // allocation is bounded to `bank_free().min(elastic_immediate_free())`
        // (never raiding the `budget() - bank_budget()` elastic reserve band,
        // which would create phantom `external_over` and sawtooth
        // `CacheKind::Bank` slots). Deliberately stricter than generic
        // `Ledger::cache()`, which admits against `State::free_for`.
        let room = if matches!(kind, CacheKind::Prefix | CacheKind::Spare) {
            let at = state.reading(&self.store.identity, None);
            let estimate = state.estimate_at(at, self.rank);
            let spare = state.spare_of(key);
            let free = estimate
                .bank_free()
                .min(estimate.elastic_immediate_free())
                .saturating_sub(estimate.guarantee());
            free.saturating_add(spare)
        } else {
            state.room_for_in_pool(&self.store.identity, holding, Some(key), bytes, self.rank)
        };
        let admitted = if clamp {
            let capped = bytes.min(room);
            if capped == 0 {
                return Ok(None);
            }
            capped
        } else {
            if room < bytes {
                return Err(Over { bytes: bytes - room }.of(&self.store.identity, bytes));
            }
            bytes
        };
        let id = state.insert_in_pool(holding, admitted, key);
        state.reclaim.insert(id, reclaim);
        drop(state);
        Ok(Some(Cached {
            record: Holder::new(self.clone(), id),
            kind,
            #[cfg(test)]
            _reclaimer: None,
        }))
    }

    /// Hold `bytes` as a [`CommittedKind::Backing`] claim in `class`'s pool:
    /// a bank's growth or a state store's, whose slots the pool backs as it
    /// goes, charging its blocks to the pool's entry, and cache once it ends
    /// ([`Claim::into_backed_cache`]). State slab backing
    /// (`PoolClass::HistoryState` / `PoolClass::RecurrentState`) reclaims cache
    /// (including bank slots above floor) synchronously so physical memory is
    /// freed before the pool allocates; bank growth (`PoolClass::Records(_)`)
    /// draws only on free room, its own spare granules, and worthless cache
    /// without cannibalizing bank cache or the guarantee.
    pub fn backing(&self, claiming: &Claiming, class: PoolClass, bytes: u64) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        let kind = CommittedKind::Backing(class);
        let id = match class {
            PoolClass::HistoryState | PoolClass::RecurrentState => self.admit_or_reclaim(AdmitPolicy {
                at: None,
                kind,
                bytes,
                recurrent_bytes: 0,
                exact_alloc: None,
                prefix_transfer: (0, 0),
                of: |_| true,
                budget: AdmitBudget::Store,
                within_boundary: false,
                allow_guarantee: true,
            })?,
            PoolClass::Records(_) => self.admit_records_backing(class, bytes, None, AdmitBudget::Bank)?,
        };
        Ok(Claim::held(self.clone(), id, kind))
    }

    /// Like [`Self::backing`] for `PoolClass::Records(_)`, supplying the exact
    /// physical bytes of brand-new pool blocks (`exact_alloc`, from
    /// `Stores::new_block_bytes`) so non-fungible spare granules in another
    /// heterogeneous expert pool cannot bypass physical admission checks.
    pub fn backing_exact(
        &self,
        claiming: &Claiming,
        class: PoolClass,
        bytes: u64,
        exact_alloc: u64,
    ) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        assert!(
            matches!(class, PoolClass::Records(_)),
            "invariant violated: backing_exact is only valid for PoolClass::Records(_)"
        );
        let kind = CommittedKind::Backing(class);
        let id = self.admit_records_backing(class, bytes, Some(exact_alloc), AdmitBudget::Bank)?;
        Ok(Claim::held(self.clone(), id, kind))
    }

    /// Hold `bytes` as a pinned host-tier [`CommittedKind::Backing`] claim in
    /// this view's records pool (`PoolClass::Records(self.rank)`), enforcing
    /// [`Estimate::pinned_budget`] and any standing boundary `cap` so pinned
    /// host bank growth never raids the OS/container reserve band.
    pub fn backing_pinned(&self, claiming: &Claiming, bytes: u64) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        let class = self.records_class();
        let kind = CommittedKind::Backing(class);
        let id = self.admit_records_backing(class, bytes, None, AdmitBudget::Pinned)?;
        Ok(Claim::held(self.clone(), id, kind))
    }

    /// Like [`Self::backing_pinned`], supplying exact new physical block bytes
    /// (`exact_alloc`, from `Stores::new_block_bytes`) across heterogeneous
    /// host-tier pools.
    pub fn backing_pinned_exact(
        &self,
        claiming: &Claiming,
        bytes: u64,
        exact_alloc: u64,
    ) -> Result<Claim, Short> {
        claiming.of_scope(&self.store.changes);
        let class = self.records_class();
        let kind = CommittedKind::Backing(class);
        let id = self.admit_records_backing(class, bytes, Some(exact_alloc), AdmitBudget::Pinned)?;
        Ok(Claim::held(self.clone(), id, kind))
    }

    fn admit_records_backing(
        &self,
        class: PoolClass,
        bytes: u64,
        exact_alloc: Option<u64>,
        budget: AdmitBudget,
    ) -> Result<EntryId, Short> {
        let (reclaim_graph, reclaim_prefix) = {
            let state = self.state();
            (state.graph_slots_yield_to_bank(), state.prefix_yields_to_bank())
        };
        // On a discrete GPU's `HostRam` ledger (`AdmitBudget::Pinned`),
        // `CacheKind::Table` exclusively holds pageable `HostOverflow`
        // (`HostOverflowReclaimer`), which yields synchronously whenever
        // pinned `HostTier` expands into newly freed driver aperture.
        let reclaim_overflow = matches!(budget, AdmitBudget::Pinned);
        self.admit_or_reclaim_at(
            super::relief::ReliefBoundary::BankIdle,
            AdmitPolicy {
                at: None,
                kind: CommittedKind::Backing(class),
                bytes,
                recurrent_bytes: 0,
                exact_alloc,
                prefix_transfer: (0, 0),
                of: |ck: CacheKind| {
                    ck == CacheKind::Spare
                        || (reclaim_overflow && ck == CacheKind::Table)
                        || (reclaim_graph && ck == CacheKind::GraphSlots)
                        || (reclaim_prefix && ck == CacheKind::Prefix)
                },
                budget,
                within_boundary: true,
                allow_guarantee: false,
            },
        )
    }

    /// Bytes `class`'s pool lacks in pooled holdings before allocating `bytes`
    /// more: the exact `lacks` `State::entry_take` checks on the pool's entry,
    /// accounting for whole-block pool growth (`pool.block`).
    pub fn pool_shortfall(&self, class: PoolClass, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let key = PoolKey::of(class, self.rank);
        let state = self.state();
        match state.pool(key) {
            Some(pool) => {
                let block = pool.block.get();
                let alloc = bytes
                    .div_ceil(block)
                    .checked_mul(block)
                    .expect("a store's bytes fit u64");
                state.pool_shortfall_for_alloc(key, alloc)
            }
            None => state.spare_at(key, bytes),
        }
    }

    /// Prepare `class`'s pool (`PoolClass::HistoryState` or
    /// `PoolClass::RecurrentState`) for an exact
    /// physical block allocation of `alloc_bytes` (the sum of `block.held`
    /// charges `Pool::allocate` will submit to `entry_take`): ensures BOTH
    /// logical pooled coverage (`lacks == 0`, returning a `Backing` claim for
    /// any shortfall) AND physical `allocatable >= alloc_bytes` by
    /// synchronously reclaiming eligible backed cache (including bank slots
    /// above floor) even when existing pooled holdings (such as `RequestSlot`)
    /// already cover part or all of `alloc_bytes`.
    pub fn reserve_pool_backing(&self, claiming: &Claiming, class: PoolClass, alloc_bytes: u64) -> Result<Option<Claim>, Short> {
        claiming.of_scope(&self.store.changes);
        if alloc_bytes == 0 {
            return Ok(None);
        }
        let kind = CommittedKind::Backing(class);
        let id = self.reserve_pool_alloc(class, alloc_bytes)?;
        Ok(id.map(|id| Claim::held(self.clone(), id, kind)))
    }
}

impl Claim {
    /// The claim on entry `id` of `ledger`, which it holds from now.
    pub(super) fn held(ledger: Ledger, id: EntryId, kind: CommittedKind) -> Self {
        Self { record: Holder::new(ledger, id), kind }
    }

    pub(super) fn ledger(&self) -> &Ledger {
        &self.record.ledger
    }

    pub(super) fn id(&self) -> EntryId {
        self.record.id
    }

    pub fn kind(&self) -> CommittedKind {
        self.kind
    }

    /// The store this claim belongs to.
    pub fn store(&self) -> seismic::StoreIdentity {
        self.ledger().store()
    }

    pub fn bytes(&self) -> u64 {
        self.ledger().state().entry(self.id()).bytes
    }

    /// Bytes of this claim accounted to [`PoolClass::RecurrentState`] (`0` for
    /// non-hybrid or non-state claims).
    pub fn recurrent_bytes(&self) -> u64 {
        self.ledger().state().entry_recurrent_share(self.id())
    }

    /// Bytes of this claim accounted to [`PoolClass::HistoryState`] (for state
    /// claims: `bytes - recurrent_bytes`).
    pub fn history_bytes(&self) -> u64 {
        let state = self.ledger().state();
        let total = state.held[&self.id()].bytes;
        total.saturating_sub(state.entry_recurrent_share(self.id()))
    }

    /// What Seismic allocated of it through its entry ([`Self::entry`]);
    /// none for a pooled claim, whose granules the pool's entry allocates.
    pub fn allocated_bytes(&self) -> u64 {
        self.ledger().state().entry(self.id()).allocated
    }

    /// Release what its allocations did not take, once they are made: a
    /// claim taken at a priced figure (the plan's arena, a group's class)
    /// then holds exactly what Seismic charged its entry. The figure differs
    /// from the charges by the backend's own accounting (CPU buffers carved
    /// from whole host page blocks; CUDA's graphs charged to the device's
    /// own entry, `GraphPool`), and what they took beyond it was admitted
    /// as they took it ([`seismic::memory::Entry::take`]).
    ///
    /// # Panics
    /// For a pooled claim: the pool's entry allocates its granules.
    pub fn fit_allocated(&mut self) {
        self.fit_allocated_with_reserve(0);
    }

    /// Like [`Self::fit_allocated`], while preserving up to `reserve`
    /// unallocated bytes inside the claim (returning the bytes actually
    /// preserved). Used for `BlockAttnRes` lazy runtime scratch that is
    /// budgeted in `binding_constant_bytes` and allocated on first launch.
    pub fn fit_allocated_with_reserve(&mut self, reserve: u64) -> u64 {
        let mut state = self.ledger().state();
        let entry = *state.entry(self.id());
        assert!(!entry.holding.pooled(), "invariant violated: a {:?} claim is fitted; the pool's entry allocates its granules", entry.holding);
        let unallocated = entry.bytes.saturating_sub(entry.allocated);
        let kept = unallocated.min(reserve);
        let target = entry.allocated.saturating_add(kept);
        if entry.bytes > target {
            state.resize(self.id(), target);
        }
        state.entry(self.id()).reserved_floor = if kept > 0 { target } else { 0 };
        kept
    }

    /// The non-shrinking reservation floor set by
    /// [`Self::fit_allocated_with_reserve`], or `0` when none is held.
    pub fn reserved_floor(&self) -> u64 {
        self.ledger().state().entry(self.id()).reserved_floor
    }

    /// Re-establish a non-shrinking reservation floor of at least `floor`
    /// bytes on this claim (e.g. when an idle optional component becomes
    /// active again after releasing its unallocated runtime-scratch reserve
    /// on idle). Any shortfall above `entry.bytes` is admitted through the
    /// ledger as a committed claim of this claim's kind (reclaiming cache
    /// if needed) and merged into this entry in place.
    pub fn restore_reserve(&mut self, claiming: &Claiming, floor: u64) -> Result<(), Short> {
        let ledger = self.ledger().clone();
        claiming.of_scope(&ledger.store.changes);
        assert!(
            !Holding::Committed(self.kind).pooled(),
            "invariant violated: a {:?} claim restores a reserve; the pool's entry allocates its granules",
            self.kind
        );
        let current = ledger.state().entry(self.id()).bytes;
        let lack = floor.saturating_sub(current);
        if lack > 0 {
            let taken = ledger.admit_or_reclaim(AdmitPolicy {
                at: None,
                kind: self.kind,
                bytes: lack,
                recurrent_bytes: 0,
                exact_alloc: None,
                prefix_transfer: (0, 0),
                of: |_| true,
                budget: AdmitBudget::Store,
                within_boundary: false,
                allow_guarantee: true,
            })?;
            let mut state = ledger.state();
            state.merge(taken, self.id());
        }
        let mut state = ledger.state();
        let entry = state.entry(self.id());
        entry.reserved_floor = entry.reserved_floor.max(floor.min(entry.bytes));
        Ok(())
    }

    /// Its entry, which Seismic charges what it allocates for the claim
    /// (arena, weights, driver objects): shared with Seismic, the claim
    /// itself staying the one holder.
    ///
    /// # Panics
    /// For a pooled claim: the pool's entry allocates its granules
    /// ([`Ledger::pool_block`]).
    pub fn entry(&self) -> Arc<dyn seismic::memory::Entry> {
        assert!(
            !Holding::Committed(self.kind).pooled(),
            "invariant violated: {:?} is charged; the pool's entry allocates its granules",
            self.kind
        );
        self.record.entry()
    }

    /// The backing ended: the claim's bytes, the granules the pool backed
    /// for it, are cache of `kind` with reclamation policy `reclaim`
    /// ([`Self::into_cache`]).
    pub fn into_backed_cache(self, kind: CacheKind, reclaim: Reclaim) -> Cached {
        assert!(matches!(self.kind, CommittedKind::Backing(_)), "invariant violated: a {:?} claim ends as a backing", self.kind);
        self.into_cache(kind, reclaim)
    }

    /// Split off `bytes` of it, none allocated, as a records
    /// [`CommittedKind::Backing`] claim of their own: memory it covers that
    /// backs after the rest is made (a load's host tier, after its import).
    ///
    /// # Panics
    /// Past what its holder has not allocated.
    pub(super) fn split_backing(&mut self, bytes: u64) -> Claim {
        let mut state = self.ledger().state();
        let entry = *state.entry(self.id());
        let unallocated = entry.bytes - entry.allocated;
        assert!(bytes <= unallocated, "invariant violated: a claim splits off {bytes} bytes of its {unallocated} unallocated");
        state.resize(self.id(), entry.bytes - bytes);
        let kind = CommittedKind::Backing(self.ledger().records_class());
        let id = state.insert_for_rank(Holding::Committed(kind), bytes, self.ledger().rank);
        drop(state);
        Claim::held(self.ledger().clone(), id, kind)
    }

    /// Turn the claim into cache of `kind` in place, in its own entry, its
    /// bytes, their allocation and its last value kept throughout (a closed
    /// group's class, an active drafter going idle): claims in process take
    /// it as any cache. Its entry stays the one Seismic charges.
    ///
    /// # Panics
    /// Where it is not allocated whole: cache is memory the process holds.
    /// A pooled claim's granules are allocated by the pool.
    pub fn into_cache(self, kind: CacheKind, reclaim: Reclaim) -> Cached {
        let Claim { record, .. } = self;
        let mut state = record.ledger.state();
        let entry = *state.entry(record.id);
        assert!(
            entry.holding.pooled() || entry.allocated == entry.bytes,
            "invariant violated: a {:?} claim turns cache only once allocated whole: {} of its {} bytes allocated",
            entry.holding,
            entry.allocated,
            entry.bytes
        );
        if matches!(reclaim, Reclaim::Unbacked) {
            assert_eq!(entry.allocated, 0, "invariant violated: Reclaim::Unbacked cache holds {} allocated bytes", entry.allocated);
        }
        state.turn(record.id, Holding::Cache(kind));
        state.reclaim.insert(record.id, reclaim);
        drop(state);
        Cached {
            record,
            kind,
            #[cfg(test)]
            _reclaimer: None,
        }
    }
}

impl Keeping<'_> {
    /// Take `holding`, cache this change takes up again (an idle component
    /// made active again, a closed group's idle slots for a class that
    /// opens again), committed of `kind` in place, whole: each entry turned
    /// as [`Claim::into_cache`] turned it, its bytes, their allocation and
    /// its value kept. The one way cache is committed again: in the keep
    /// phase, so no claim of this change can have taken any of it. Returned
    /// as cache, every entry as it was, where a claim of an earlier change
    /// took some of it in process: it is no longer whole.
    ///
    /// # Panics
    /// Where the change claims already ([`Keeping::may_keep`]).
    pub fn keep(&self, holding: Vec<Cached>, kind: CommittedKind) -> Result<Vec<Claim>, Vec<Cached>> {
        let mut kept: Vec<(Claim, CacheKind, Reclaim)> = Vec::with_capacity(holding.len());
        let mut holding = holding.into_iter();
        while let Some(cached) = holding.next() {
            self.may_keep(&cached.ledger().store.changes);
            let was = cached.kind;
            match cached.commit(kind) {
                Ok((claim, reclaim)) => kept.push((claim, was, reclaim)),
                Err(taken) => {
                    let cached = kept.into_iter().map(|(claim, was, reclaim)| claim.into_cache(was, reclaim)).chain([taken]).chain(holding).collect();
                    return Err(cached);
                }
            }
        }
        Ok(kept.into_iter().map(|(claim, _, _)| claim).collect())
    }
}

impl Cached {
    fn ledger(&self) -> &Ledger {
        &self.record.ledger
    }

    pub(super) fn id(&self) -> EntryId {
        self.record.id
    }

    pub fn kind(&self) -> CacheKind {
        self.kind
    }

    /// Its entry, which Seismic charges what it allocates for the holding,
    /// as [`Claim::entry`].
    ///
    /// # Panics
    /// For pooled cache, as [`Claim::entry`].
    pub fn entry(&self) -> Arc<dyn seismic::memory::Entry> {
        assert!(
            !Holding::Cache(self.kind).pooled(),
            "invariant violated: {:?} cache is charged; the pool's entry allocates its granules",
            self.kind
        );
        self.record.entry()
    }

    /// The holding committed of `kind` in place ([`Keeping::keep`]), or
    /// returned as it is where claims took some of it in process.
    fn commit(self, kind: CommittedKind) -> Result<(Claim, Reclaim), Cached> {
        let mut state = self.ledger().state();
        let entry = *state.entry(self.id());
        if entry.releasing > 0 || (!entry.holding.pooled() && entry.allocated != entry.bytes) {
            drop(state);
            return Err(self);
        }
        state.turn(self.id(), Holding::Committed(kind));
        let reclaim = state.reclaim.remove(&self.id()).unwrap_or(Reclaim::Unbacked);
        drop(state);
        Ok((Claim { record: self.record, kind }, reclaim))
    }

    /// What it is worth per byte now, as its holder measures it: it yields
    /// by it ([`Value`]).
    ///
    /// # Panics
    /// For spare granules, which are worth nothing.
    pub fn value(&self, value: Value) {
        assert!(self.kind.valued(), "invariant violated: {:?} cache is valued", self.kind);
        let mut state = self.ledger().state();
        let entry = state.entry(self.id());
        if entry.value != value {
            entry.value = value;
            state.holdings += 1;
        }
    }

    /// What it still holds: claims may have taken some in process.
    pub fn bytes(&self) -> u64 {
        self.ledger().state().entry(self.id()).bytes
    }

    /// Bytes of this claim accounted to [`PoolClass::RecurrentState`] (`0` for
    /// non-hybrid or non-state claims).
    pub fn recurrent_bytes(&self) -> u64 {
        self.ledger().state().entry_recurrent_share(self.id())
    }

    /// Bytes of this claim accounted to [`PoolClass::HistoryState`] (for state
    /// claims: `bytes - recurrent_bytes`).
    pub fn history_bytes(&self) -> u64 {
        let state = self.ledger().state();
        let total = state.held[&self.id()].bytes;
        total.saturating_sub(state.entry_recurrent_share(self.id()))
    }

    /// What claims took of it in process that Seismic has not freed yet;
    /// none for pooled cache, whose granules the pool frees.
    pub fn releasing(&self) -> u64 {
        self.ledger().state().entry(self.id()).releasing
    }

    /// Total live and deferred-releasing backing tracked for this entry under
    /// one atomic ledger snapshot.
    pub fn total_bytes(&self) -> u64 {
        let mut state = self.ledger().state();
        let entry = state.entry(self.id());
        entry.bytes.saturating_add(entry.releasing)
    }

    /// Shrink a pooled cache entry in place to at most `bytes`, leaving
    /// physical pool allocations untouched (`Holding::Pool`) and updating
    /// pool spare atomically.
    ///
    /// # Panics
    /// Where the entry is not pooled cache.
    pub fn shrink_to(&mut self, bytes: u64) {
        let mut state = self.ledger().state();
        let entry = *state.entry(self.id());
        assert!(
            matches!(entry.holding, Holding::Cache(_)) && entry.holding.pooled(),
            "invariant violated: shrink_to called on non-pooled holding {:?}",
            entry.holding
        );
        if bytes < entry.bytes {
            state.resize(self.id(), bytes);
        }
    }

    /// Atomically fold another pooled [`Cached`] entry of the same holding and
    /// pool into `self` under one ledger lock (preventing any transient
    /// double-count spike) and drop `other`, keeping one unified entry per
    /// holding.
    ///
    /// # Panics
    /// Where `self` and `other` differ in store, holding, or pool key, or are
    /// not pooled cache entries.
    pub fn merge_from(&mut self, other: Cached) {
        assert!(
            Arc::ptr_eq(&self.ledger().store, &other.ledger().store),
            "invariant violated: merging Cached entries from different stores"
        );
        assert_ne!(self.id(), other.id(), "invariant violated: merging a Cached entry into itself");
        {
            let mut state = self.ledger().state();
            let dst = *state.entry(self.id());
            let src = *state.entry(other.id());
            let dst_key = state.entry_pool_key(self.id(), dst.holding);
            let src_key = state.entry_pool_key(other.id(), src.holding);
            assert!(
                dst.holding == src.holding
                    && matches!(dst.holding, Holding::Cache(_))
                    && dst.holding.pooled()
                    && dst_key == src_key,
                "invariant violated: cannot merge {:?} ({dst_key:?}) into {:?} ({src_key:?})",
                src.holding,
                dst.holding,
            );
            assert_eq!(src.allocated, 0, "invariant violated: pooled cache holds no direct allocation");
            assert_eq!(src.releasing, 0, "invariant violated: pooled cache holds no direct releasing bytes");
            let combined = dst
                .bytes
                .checked_add(src.bytes)
                .expect("invariant violated: merged pooled cache bytes overflow u64");
            state.resize(other.id(), 0);
            state.resize(self.id(), combined);
        }
        drop(other);
    }

    /// The store it is held in.
    pub fn store(&self) -> seismic::StoreIdentity {
        self.ledger().store()
    }

    /// Re-bind this entry's [`Reclaim`] policy (used by test helpers that
    /// detach and reattach domain reclaimers around `Rc::get_mut`).
    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn set_reclaim(&self, reclaim: Reclaim) {
        self.ledger().state().reclaim.insert(self.id(), reclaim);
    }

    /// Split off `bytes` of pooled cache as a pooled holding of its own, of
    /// `kind`, in place (a bank's cut slots, a prefix's slabs cut back):
    /// what is held moves, and nothing allocated or wired, which is the
    /// pool's entry's ([`Holding::Pool`]). Only pooled cache splits: a
    /// holding Seismic charges allocates its bytes in allocations the
    /// ledger does not divide, wired or not, so it is let go whole.
    ///
    /// # Panics
    /// Where the holding or `kind` is not pooled.
    pub fn split(&mut self, bytes: u64, kind: CacheKind) -> Cached {
        let mut state = self.ledger().state();
        let entry = *state.entry(self.id());
        let source_key = state.entry_pool_key(self.id(), entry.holding);
        let rank = source_key.map_or(self.ledger().rank, PoolKey::rank);
        let target_key = match (source_key, kind) {
            (Some(PoolKey::RecurrentState(r)), CacheKind::Spare | CacheKind::Prefix) => Some(PoolKey::RecurrentState(r)),
            (Some(PoolKey::Records(r)), CacheKind::Bank | CacheKind::Table) => Some(PoolKey::Records(r)),
            _ => Holding::Cache(kind)
                .pool_class_for_rank(rank)
                .map(|class| PoolKey::of(class, rank)),
        };
        assert!(
            entry.holding.pooled() && Holding::Cache(kind).pooled() && source_key == target_key,
            "invariant violated: {:?} ({source_key:?}) splits off {kind:?} ({target_key:?}); only pooled cache splits, within its pool",
            entry.holding
        );
        let rest = entry.bytes.checked_sub(bytes).expect("a split takes no more than the holding has");
        state.resize(self.id(), rest);
        let id = state.insert_in_pool(Holding::Cache(kind), bytes, target_key.expect("pooled cache has pool key"));
        if let Some(reclaim) = state.reclaim.get(&self.id()).cloned() {
            state.reclaim.insert(id, reclaim);
        }
        drop(state);
        Cached {
            record: Holder::new(self.ledger().clone(), id),
            kind,
            #[cfg(test)]
            _reclaimer: None,
        }
    }
}

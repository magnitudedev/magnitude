//! The bank's resizes over its stores' granule pools. Each store's records
//! (the bank's own, and a linked host tier's) are one slab store per group
//! in that store's pool, a record a slab: one granule holds an expert's
//! record of every routed tensor. A growth claims granules (a free one in
//! process first, else the pool grows by a block its ledger entry admits),
//! slot by slot on the store's resize thread, each slot joining the watcher
//! as soon as every group holds it. A shrink evicts the records the watcher
//! chooses, beside running steps or not, and moves nothing: their slabs
//! return to the pool once every pass that may read them is submitted, each
//! granule free again once the last flight that read it completes; then the
//! pool returns its empty blocks.

use super::ExpertBank;
use crate::domain::{BankHolding, BankResized, BankStep, DomainError, GrowthMode, ResizeTimes, RunningBegun, RunningPressure, Trip};
use crate::experts::source::Records;
use crate::experts::watcher::{Candidates, Evicted, Evicting, Join, ScratchGroup};
use crate::memory::ledger::{CacheReclaimer, Changes, Ledger, ReclaimError, ReclaimOutcome, ReliefBoundary};
use crate::planning::{BankTier, Placer};
use crate::storage_thread::{Done, StorageThread};
use crate::CompletionWake;
use seismic::{Pool, SlabTensor, Tensor, TensorError};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// Outcome of one live between-flight rank bank poll
/// ([`ExpertBank::follow_live_target`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiveBankStep {
    /// Bank is steady at its derived target with no resize in motion.
    Idle,
    /// A shrink or growth completed at this step.
    Changed,
    /// A resize or async pool release is still in flight.
    Running,
    /// Growth was refused by the device/OS; caller should back off retries.
    GrowthRefused,
}

/// Waiter-priority gate paired with the bank's `rises: Mutex<()>` so
/// domain-thread observations ([`ExpertBank::hold_rises`]) are never starved
/// behind consecutive background growth slots ([`grow_by_slots`]) under an
/// unfair OS mutex.
///
/// Lock ordering: `priority_waiters` is never held while acquiring `rises`,
/// and `WaiterGuard` always decrements `priority_waiters` and wakes waiters on
/// drop (including unwind), so deadlock is impossible.
pub(super) struct RiseGate {
    priority_waiters: Mutex<usize>,
    cleared: Condvar,
}

impl RiseGate {
    pub(super) fn new() -> Self {
        Self { priority_waiters: Mutex::new(0), cleared: Condvar::new() }
    }

    /// Acquire `rises` with priority over background callers: while this
    /// caller waits for `rises`, background callers yield instead of
    /// re-acquiring `rises` for another slot.
    pub(super) fn hold_priority<'a>(&self, rises: &'a Mutex<()>) -> MutexGuard<'a, ()> {
        struct WaiterGuard<'g>(&'g RiseGate);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                let mut waiters = self.0.priority_waiters.lock().expect("rise gate priority waiters");
                *waiters -= 1;
                if *waiters == 0 {
                    self.0.cleared.notify_all();
                }
            }
        }
        {
            let mut waiters = self.priority_waiters.lock().expect("rise gate priority waiters");
            *waiters += 1;
        }
        let _waiter = WaiterGuard(self);
        rises.lock().expect("the bank's charge rises")
    }

    /// Acquire `rises` as a background caller, yielding whenever any priority
    /// caller is waiting so the priority caller acquires `rises` on the very
    /// next release.
    pub(super) fn hold_background<'a>(&self, rises: &'a Mutex<()>) -> MutexGuard<'a, ()> {
        {
            let mut waiters = self.priority_waiters.lock().expect("rise gate priority waiters");
            while *waiters > 0 {
                waiters = self.cleared.wait(waiters).expect("rise gate priority waiters");
            }
        }
        rises.lock().expect("the bank's charge rises")
    }

    #[cfg(test)]
    fn priority_waiters(&self) -> usize {
        *self.priority_waiters.lock().expect("rise gate priority waiters")
    }
}

/// One store's records: each group's slab store in the pool matching its
/// record-slab granule, a record a slab, its leading `lent` records over the
/// lender's lent allocation for the load's life, each region one routed
/// tensor's record of `record_bytes`. `SlabTensor` provides interior
/// mutability so no outer per-group mutex is ever held across `add_slab` /
/// `allocate_block`.
pub(in crate::experts) struct Stores {
    /// One pool per distinct group granule (1 for uniform models), paired with
    /// its `BlockSize`.
    pools: Vec<(Pool, seismic::BlockSize)>,
    /// Index into `pools` for each bank group.
    group_pool: Vec<usize>,
    groups: Vec<SlabTensor>,
    lent: Vec<u64>,
    /// Dedicated tail VRAM scratch slots (`stage_base .. stage_base + 4`) backed
    /// at open for unified zero-switch 3-tier decode (`routed_stage_host`).
    /// Charged to the load ledger in `charged_per_pool()`, excluded from
    /// directory-usable `present()` and `claim_to()`.
    reserved_tail: Vec<AtomicU64>,
    record_bytes: Vec<Vec<u64>>,
    rise_gate: Arc<RiseGate>,
}

impl Stores {
    /// `groups`, each a store with its leading `lent` records and its
    /// regions' record bytes, each group `g` backed by `pools[group_pool[g]]`.
    pub(in crate::experts) fn new(
        pools: Vec<(Pool, seismic::BlockSize)>,
        group_pool: Vec<usize>,
        groups: Vec<(SlabTensor, u64, Vec<u64>)>,
    ) -> Self {
        assert!(!pools.is_empty(), "invariant violated: Stores opened with no pools");
        assert_eq!(group_pool.len(), groups.len(), "invariant violated: group_pool length mismatch");
        assert!(group_pool.iter().all(|&p| p < pools.len()), "invariant violated: group_pool index out of bounds");
        let (mut stores, mut lent, mut record_bytes) = (Vec::new(), Vec::new(), Vec::new());
        for (store, leading, bytes) in groups {
            stores.push(store);
            lent.push(leading);
            record_bytes.push(bytes);
        }
        let reserved_tail = (0..stores.len()).map(|_| AtomicU64::new(0)).collect();
        Self { pools, group_pool, groups: stores, lent, reserved_tail, record_bytes, rise_gate: Arc::new(RiseGate::new()) }
    }

    /// The pool at index `pool`.
    pub(super) fn pool(&self, pool: usize) -> &Pool {
        &self.pools[pool].0
    }

    /// Waiter-priority gate paired with the bank's `rises` mutex.
    pub(super) fn rise_gate(&self) -> &Arc<RiseGate> {
        &self.rise_gate
    }

    fn group(&self, group: usize) -> &SlabTensor {
        &self.groups[group]
    }

    /// The directory-usable records group `group` holds: its slabs, lent ones
    /// included, excluding dedicated tail decode stage scratch slots.
    pub(super) fn present(&self, group: usize) -> u64 {
        (self.group(group).backed_count() as u64)
            .saturating_sub(self.reserved_tail[group].load(Ordering::Acquire))
    }

    /// Count of device-ordered table repoints (`moves::submit`) submitted for
    /// group `group`'s slab store so far.
    pub(super) fn device_repoints(&self, group: usize) -> u64 {
        self.group(group).device_repoints()
    }

    /// Per-pool whole-block charge (`BlockSize::charge`) holding a granule for
    /// each backed record beyond the lent ones in every group mapped to that
    /// pool (including dedicated tail decode stage scratch slots).
    pub(super) fn charged_per_pool(&self) -> Vec<u64> {
        let mut per_pool = vec![0u64; self.pools.len()];
        for group in 0..self.groups.len() {
            per_pool[self.group_pool[group]] +=
                self.present(group) - self.lent[group];
        }
        self.pools
            .iter()
            .zip(per_pool)
            .map(|((pool, block), granules)| {
                block
                    .charge(pool.granule(), granules)
                    .expect("invariant violated: bank record charge overflows")
            })
            .collect()
    }

    /// What the pools charge the records: the sum of each distinct-granule
    /// pool's whole-block charge (`BlockSize::charge`) for each record beyond
    /// the lent ones (the same formula as `ExpertBankPlan::resident_charge`
    /// and `host_charge`).
    pub(super) fn charged(&self) -> u64 {
        self.charged_per_pool()
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .expect("invariant violated: bank record charge overflows")
    }

    /// Exact physical bytes of brand-new pool blocks required to grow each
    /// group `g` from `self.present(g)` to `records(g)`, using each distinct
    /// pool's own `free_granules()` so non-fungible spare granules in pool A
    /// are never credited toward new physical blocks required by pool B.
    pub(super) fn new_block_bytes(&self, records: impl Fn(usize) -> u64) -> u64 {
        let mut need_per_pool = vec![0u64; self.pools.len()];
        for group in 0..self.groups.len() {
            let have = self.present(group);
            let want = records(group);
            if want > have {
                need_per_pool[self.group_pool[group]] =
                    need_per_pool[self.group_pool[group]].saturating_add(want - have);
            }
        }
        self.pools
            .iter()
            .zip(need_per_pool)
            .map(|((pool, block), need)| {
                let extra = need.saturating_sub(pool.free_granules() as u64);
                if extra == 0 {
                    0
                } else {
                    block
                        .charge(pool.granule(), extra)
                        .expect("invariant violated: bank new-block charge overflows")
                }
            })
            .try_fold(0u64, u64::checked_add)
            .expect("invariant violated: bank new-block charge overflows")
    }

    /// The tensor kernels bind as group `group`'s region `region`: its
    /// store's view, its record table, which every record held now or
    /// later is reached through.
    pub(super) fn region(&self, group: usize, region: usize) -> Result<Tensor, TensorError> {
        self.group(group).logical_region(region)
    }

    /// Claim records of group `group` until it holds `records`, each a
    /// granule of the pool (`SlabTensor::add_slabs`: free ones in process,
    /// else the pool grows by blocks its ledger entry admits), unwritten:
    /// claimed records join the watcher free (`Directory::grow` /
    /// `Directory::grow_host`) and are never published to the device until a
    /// promotion copy or file read writes every byte and completes. The
    /// records claimed, the lowest free first; on a refusal, none (those
    /// claimed before it are returned cleanly, never having been published).
    pub(in crate::experts) fn claim_to(&self, group: usize, records: u64) -> Result<Vec<usize>, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::claim_to");
        let store = self.group(group);
        let have = self.present(group);
        let need = usize::try_from(records.saturating_sub(have))
            .map_err(|_| TensorError::SlabLayout("requested records exceed host domain".into()))?;
        store.add_slabs(need, seismic::SlabFill::Unwritten)
    }

    /// Number of routed regions stored per slot in `group`.
    pub(in crate::experts) fn region_count(&self, group: usize) -> usize {
        self.record_bytes[group].len()
    }

    /// Permute backed slots of `group` at a quiet step boundary (`steps_idle()`),
    /// polling `stop` between bounded copy waves and returning the exact
    /// `(from_slot, to_slot)` moves physically completed on the device.
    pub(in crate::experts) fn permute_slots_until(
        &self,
        group: usize,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &seismic::Charges,
        stop: &AtomicBool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        self.group(group)
            .permute_slots_until(moves, scratch_slot, charges, stop)
    }

    /// Alias `count` tail decode-stage scratch slots starting at `start_slot`
    /// (`plan.records(group)`) onto the shared global backing tensor `backing`
    /// (stride `slot_stride_bytes >= group_granule`), outside the group's pool
    /// granule tracker and excluded from `present()` / `claim_to()`.
    pub(in crate::experts) fn alias_tail_stage(
        &self,
        group: usize,
        start_slot: u64,
        count: u64,
        backing: &Tensor,
        slot_stride_bytes: u64,
    ) -> Result<Vec<usize>, TensorError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        seismic::memory::assert_blocking_allocation_allowed("Stores::alias_tail_stage");
        let store = self.group(group);
        let start = usize::try_from(start_slot)
            .map_err(|_| TensorError::SlabLayout("stage_base exceeds host domain".into()))?;
        let count_usize = usize::try_from(count)
            .map_err(|_| TensorError::SlabLayout("stage count exceeds host domain".into()))?;
        let aliased = store.alias_buffer_from(start, count_usize, backing, slot_stride_bytes)?;
        self.reserved_tail[group].fetch_add(aliased.len() as u64, Ordering::AcqRel);
        Ok(aliased)
    }

    /// Free `claimed` of group `group`, which nothing read: a lent-slot
    /// layout refusal breaks the pool's invariant. Device execution/capacity
    /// refusals during absent-table repoint are deferred inside `SlabStore`
    /// while granules release immediately, so rollback never panics under
    /// memory pressure or device loss.
    fn unclaim(&self, group: usize, claimed: &[usize]) {
        Self::unclaim_in(self.group(group), group, claimed);
    }

    fn unclaim_in(store: &SlabTensor, group: usize, claimed: &[usize]) {
        if let Err(error) = store.free_slabs(claimed) {
            panic!("invariant violated: the bank's pool refused to free records {claimed:?} of group {group}, claimed and never read: {error}");
        }
    }

    /// Return `records` of group `group` to the pool in one batched repoint:
    /// each granule free once the last flight that read it completes. Never
    /// waits.
    pub(super) fn free(&self, group: usize, records: &[u32]) -> Result<(), TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::free");
        let store = self.group(group);
        let slots: Vec<usize> = records.iter().map(|&record| record as usize).collect();
        store.free_slabs(&slots).map(drop)
    }

    /// Return any completely empty pool blocks to the OS/driver without
    /// submitting GPU compaction work (infallible). Called after rolling back
    /// partial multi-group growth claims so newly allocated empty blocks do
    /// not remain pinned under memory pressure.
    fn return_empty_blocks(&self) -> u64 {
        seismic::memory::assert_blocking_allocation_allowed("Stores::return_empty_blocks");
        let mut returned = 0u64;
        for (pool, _) in &self.pools {
            returned = returned.saturating_add(pool.return_empty_blocks());
        }
        returned
    }

    /// Drain settled blocks owed to the OS/driver synchronously across all
    /// pools so vacated `Slots::adopt` moves and `cuMemFree_v2` / device frees
    /// finish before the next flight launches.
    fn drain_owed(&self) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::drain_owed");
        let mut returned = 0u64;
        for (pool, _) in &self.pools {
            if pool.owed() > 0 {
                returned = returned.saturating_add(pool.return_freed_sync(0)?);
            }
        }
        Ok(returned)
    }

    /// Whether any pool has unsettled owed bytes waiting to return.
    fn has_owed(&self) -> bool {
        self.pools.iter().any(|(pool, _)| pool.owed() > 0)
    }

    /// Whether any pool has an asynchronous block release currently in flight.
    fn any_releasing(&self) -> bool {
        self.pools.iter().any(|(pool, _)| pool.releasing())
    }

    /// Synchronously return at least `need` bytes across the pools
    /// (`seismic::Pool::return_freed_sync`).
    fn return_freed_sync(&self, need: u64) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::return_freed_sync");
        let mut returned = 0u64;
        for (pool, _) in &self.pools {
            let remaining = need.saturating_sub(returned);
            if remaining == 0 {
                break;
            }
            returned = returned.saturating_add(pool.return_freed_sync(remaining)?);
        }
        Ok(returned)
    }

    /// Synchronously return each pool's `per_pool` released bytes (and any
    /// previously owed bytes), settling all `Slots::adopt` moves and physical
    /// block frees (`cuMemFree_v2` / device release) before returning so
    /// background pool drops never race against the next flight's transfer
    /// queue or graph replays. When `need` is `Some`, also drains any remaining
    /// shortfall up to `need` across pools.
    fn return_freed_sync_per_pool(&self, per_pool: &[u64], need: Option<u64>) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::return_freed_sync_per_pool");
        let mut returned = 0u64;
        for ((pool, _), &freed) in self.pools.iter().zip(per_pool) {
            if freed > 0 || pool.owed() > 0 {
                returned = returned.saturating_add(pool.return_freed_sync(freed)?);
            }
        }
        if let Some(need) = need {
            if returned < need {
                returned = returned.saturating_add(self.return_freed_sync(need - returned)?);
            }
        }
        Ok(returned)
    }

    /// Largest block size across the pools.
    fn max_block_bytes(&self) -> u64 {
        self.pools.iter().map(|(pool, _)| pool.block_bytes()).max().expect("non-empty pools")
    }

    /// Whether any pool has at least one full block's worth of free granules.
    fn has_free_block(&self) -> bool {
        self.pools.iter().any(|(pool, _)| pool.free_granules() as u64 * pool.granule() >= pool.block_bytes())
    }

    /// Total free granule bytes across all pools.
    fn free_bytes(&self) -> u64 {
        self.pools.iter().map(|(pool, _)| pool.free_granules() as u64 * pool.granule()).sum()
    }

    /// Record `record` of group `group`'s region `region`, while it is
    /// held. Safe inside a no-blocking-allocation scope: `Stores::groups`
    /// holds no outer mutex and `SlabTensor::slab_region` acquires only the
    /// `Slots::slabs` leaf lock (never held across allocation or submission).
    pub(in crate::experts) fn view(&self, group: usize, region: usize, record: usize) -> Option<Tensor> {
        self.group(group).slab_region(record, region).expect("a record and region lie in their group's store")
    }

    /// Non-blocking variant of [`Self::view`] returning `Some` only when any
    /// pending slab-adoption copy (`Slots::adopt`) has already settled
    /// (`Tensor::is_adopted`). Callers on gate-answering paths (such as
    /// `DecodeReactor`) MUST use this so unordered transfer-queue copies never
    /// block on `wait_adopted()` behind a parked compute-queue host gate.
    pub(in crate::experts) fn adopted_view(&self, group: usize, region: usize, record: usize) -> Option<Tensor> {
        self.view(group, region, record).filter(Tensor::is_adopted)
    }

    /// Whether `record` in `group` is backed and has no pending slab-adoption
    /// copy (`Slots::adopt`) queued on the compute queue. Lock-free after the
    /// `Slots::slabs` leaf lookup; all regions of a slab share one `SlabHold`.
    pub(in crate::experts) fn is_adopted(&self, group: usize, record: usize) -> bool {
        self.view(group, 0, record).is_some_and(|tensor| tensor.is_adopted())
    }

    /// Single-record slab view of `record` in group `group`'s region `region`,
    /// bound through the region's existing slab address table (zero allocation).
    pub(in crate::experts) fn slab_record_view(&self, group: usize, region: usize, record: usize) -> Result<Tensor, String> {
        let logical = self
            .group(group)
            .logical_region(region)
            .map_err(|e| e.to_string())?;
        logical
            .slice_leading(record as u64, record as u64 + 1)
            .map_err(|e| e.to_string())
    }

    /// Record byte sizes of every routed-tensor region in `group`.
    pub(in crate::experts) fn region_bytes(&self, group: usize) -> &[u64] {
        &self.record_bytes[group]
    }

    /// Each group's routed tensors' records the host addresses, resolved on
    /// demand from the live slab store so idle slabs hold no view and the
    /// pool can vacate their blocks on a shrink.
    pub(super) fn records(self: &Arc<Self>) -> Result<Vec<Vec<Records>>, String> {
        Ok((0..self.groups.len())
            .map(|group| {
                let regions = self.group(group).region_count();
                (0..regions)
                    .map(|region| {
                        Records::pooled(
                            Arc::new(StoreRegion { stores: self.clone(), group, region }),
                            self.record_bytes[group][region],
                        )
                    })
                    .collect()
            })
            .collect())
    }
}

/// On-demand record resolver for one `(group, region)` of [`Stores`].
struct StoreRegion {
    stores: Arc<Stores>,
    group: usize,
    region: usize,
}

impl crate::experts::source::RecordStore for StoreRegion {
    fn view(&self, record: u64) -> Option<Tensor> {
        let record = usize::try_from(record).ok()?;
        self.stores.view(self.group, self.region, record)
    }

    fn holds(&self, record: u64) -> bool {
        usize::try_from(record).ok().is_some_and(|record| self.stores.group(self.group).is_backed(record))
    }

    fn count(&self) -> u64 {
        self.stores.group(self.group).backed().last().map_or(0, |record| record + 1) as u64
    }
}

/// What a store commits: the slots its records serve, its unified resize
/// lifecycle ([`TierResize`]), and any running shrink beginning owed to the domain.
pub(super) struct Commitment {
    /// Written by whoever resizes: a shrink on the submitting thread, a
    /// growth's slots on the resize thread as each joins.
    pub(super) slots: Arc<AtomicU64>,
    pub(super) resize: TierResize,
    /// A shrink begun beside a running chain the domain has not yet taken
    /// ([`ExpertBank::take_running_begun`]).
    pub(super) running: Option<RunningBegun>,
    /// `(bank_slots, host_slots)` at which serving rehome deferred solely
    /// because `allow_disk_fill` was `false` (active request decode) and
    /// missing experts remained on disk; suppresses redundant spawns on every
    /// flight boundary until idle (`allow_disk_fill == true`) or slots change.
    pub(super) rehome_deferred_disk: Option<(u64, u64)>,
    /// Structured headroom/capacity pause recorded when the most recent rehome
    /// paused for live UMA slab-fault supply pressure or a transient capacity
    /// refusal; cleared once all blocking conditions recover or bank slots
    /// change.
    pub(super) rehome_headroom_block: Option<super::RehomeHeadroomBlock>,
    /// Serializes concurrent [`ShrinkRequest::SyncReclaim`] calls on this tier
    /// outside the commitment lock. Never acquired by domain resize methods.
    reclaim_lock: Arc<Mutex<()>>,
}

impl Commitment {
    pub(super) fn new(slots: Arc<AtomicU64>) -> Self {
        Self {
            slots,
            resize: TierResize::Idle,
            running: None,
            rehome_deferred_disk: None,
            rehome_headroom_block: None,
            reclaim_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Whether a resize or synchronous reclaim is active on this tier until an
    /// advance finishes it (`TierResize::Idle` and `TierResize::Broken` are not
    /// resizing).
    fn resizing(&self) -> bool {
        !matches!(self.resize, TierResize::Idle | TierResize::Broken(_))
    }

    /// Whether initial background backing is still running on the resize
    /// thread (has not yet posted its outcome to [`Growing::done`]).
    pub(super) fn backing_running(&self) -> bool {
        matches!(
            &self.resize,
            TierResize::Growing { growing, backing: true } if !growing.is_done()
        )
    }

    /// Apply the completed outcome of [`TierResize::Rehoming`], transitioning
    /// back to [`TierResize::Idle`] on `Ok` (recording any structured
    /// [`super::RehomeHeadroomBlock`] or active-decode disk deferral) or to
    /// [`TierResize::Broken`] on a genuine non-capacity `Err`.
    pub(super) fn finish_rehome(
        &mut self,
        host_slots: u64,
        outcome: Result<super::RehomeOutcome, String>,
    ) -> Result<bool, String> {
        match outcome {
            Ok(outcome) => {
                let slots = self.slots.load(Ordering::Acquire);
                if outcome.deferred_for_disk && !outcome.changed {
                    self.rehome_deferred_disk = Some((slots, host_slots));
                } else {
                    self.rehome_deferred_disk = None;
                }
                self.rehome_headroom_block = outcome.headroom_block;
                self.resize = TierResize::Idle;
                Ok(outcome.changed || outcome.headroom_block.is_some())
            }
            Err(reason) => {
                self.resize = TierResize::Broken(reason.clone());
                Err(reason)
            }
        }
    }

    /// Check whether any standing [`Self::rehome_headroom_block`] has cleared
    /// (requiring fresh ledger readings and sufficient unclaimed transient room
    /// for contract capacity refusals, plus live UMA slab-fault headroom when
    /// `uma_slab_fault` is set), clearing the block only once every condition
    /// passes so rehome never hot-spins.
    pub(super) fn check_rehome_headroom_gate(
        &mut self,
        device: &seismic::Device,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        tiered: bool,
        allow_disk: bool,
    ) -> bool {
        let Some(block) = self.rehome_headroom_block else {
            return true;
        };
        if block.uma_slab_fault {
            if !allow_disk {
                return false;
            }
            if !tiered {
                const REHOME_DISK_BATCH_BYTES: u64 = 16 * 1024 * 1024;
                let sample = device.host_sample();
                if !ledgers
                    .of(BankTier::Bank)
                    .estimate()
                    .allows_uma_slab_fault(&sample, block.required_bytes.max(REHOME_DISK_BATCH_BYTES))
                {
                    return false;
                }
            }
        }
        if let Some(contract) = block.contract {
            let ledger = ledgers.of_contract(device, contract);
            if ledger.readings() <= block.blocked_readings
                || ledger.estimate().unclaimed_transient_room() < block.required_bytes
            {
                return false;
            }
        }
        self.rehome_headroom_block = None;
        true
    }
}

/// A linked host tier: its records' stores, its host slots committed as
/// [`Commitment`] commits the bank's, the most it holds (every expert,
/// `ExpertBankPlan::host_ceiling`), and the thread its growth runs on: host
/// RAM is a store of its own, so its growth never queues a resize of the
/// device's records behind it, nor waits on one.
pub(super) struct HostTier {
    pub(super) stores: Arc<Stores>,
    pub(super) commitment: Commitment,
    pub(super) ceiling: u64,
    pub(super) thread: StorageThread,
    /// Its host slots' last finished resize
    /// ([`crate::domain::ElasticBank::record_resize`]).
    pub(super) last_resize: Option<crate::domain::BankResize>,
}

/// In-flight background home rehoming / missing-expert fill executing on
/// [`ExpertBank::resize_thread`].
pub(super) struct Rehoming {
    /// Set to preempt background rehoming at the next `from_host` or
    /// `<= 16 MiB` `from_disk` batch before committing partial progress.
    pub(super) stop: Arc<AtomicBool>,
    pub(super) done: Done<Result<super::RehomeOutcome, String>>,
}

impl Rehoming {
    pub(super) fn ended(&self) -> Option<Result<super::RehomeOutcome, String>> {
        let (outcome, _at) = self.done.lock().expect("bank rehome outcome").take()?;
        Some(outcome)
    }
}

/// Unified resize state machine for one bank tier (`BankTier::Bank` or
/// `BankTier::Host`), replacing the separate `Resize` enum and `reclaiming`
/// flag so illegal combinations (e.g. concurrent `Growing` + `Reclaiming`)
/// have no representation by construction.
pub(super) enum TierResize {
    Idle,
    /// Synchronous admission/relief reclaim executing outside the commitment
    /// lock; carries any completed `BankResized` produced by stopping an
    /// in-flight growth or retiring shrink so `advance()` still pairs cleanly
    /// when reclaim finishes.
    Reclaiming { pending_report: Option<BankResized> },
    /// Growing on the tier's `StorageThread` under an active ledger backing
    /// grant (`backing == true` for initial post-load host-tier backing).
    Growing { growing: Growing, backing: bool },
    /// Background idle-boundary home rehoming and missing-expert fill running
    /// on the bank's `StorageThread` with per-batch preemption.
    Rehoming(Rehoming),
    /// In-flight chain eviction awaiting submission of `after` block
    /// (Compiler Invariant #2 / `StepGraph` page protocol).
    RetiringInFlight(Retiring),
    /// Completed resize awaiting telemetry harvest by `advance()`.
    Completed(BankResized),
    /// Unrecoverable invariant break: no further resize runs on this tier.
    Broken(String),
}

/// In-flight state preempted when entering [`TierResize::Reclaiming`].
struct ReclaimPreempt {
    growing: Option<(Growing, bool)>,
    rehoming: Option<Rehoming>,
    retiring: Option<Retiring>,
}

impl TierResize {
    fn take_retiring(&mut self) -> Option<Retiring> {
        match std::mem::replace(self, Self::Idle) {
            Self::RetiringInFlight(retiring) => Some(retiring),
            other => {
                *self = other;
                None
            }
        }
    }

    fn retires_past(&self, frontier: crate::experts::watcher::Step) -> bool {
        matches!(self, Self::RetiringInFlight(retiring) if frontier < retiring.release_at)
    }

    fn take_retiring_if(&mut self, ready: impl FnOnce(&Retiring) -> bool) -> Option<Retiring> {
        if matches!(self, Self::RetiringInFlight(retiring) if ready(retiring)) {
            self.take_retiring()
        } else {
            None
        }
    }

    fn take_completed(&mut self) -> Option<BankResized> {
        match std::mem::replace(self, Self::Idle) {
            Self::Completed(resized) => Some(resized),
            other => {
                *self = other;
                None
            }
        }
    }

    /// Enter [`Self::Reclaiming`], returning any stopped in-flight growth,
    /// in-flight background rehome, and any pending in-flight retiring shrink
    /// to flush outside the lock.
    fn enter_reclaiming(&mut self) -> Result<ReclaimPreempt, String> {
        match std::mem::replace(self, Self::Reclaiming { pending_report: None }) {
            Self::Broken(reason) => {
                *self = Self::Broken(reason.clone());
                Err(reason)
            }
            Self::Reclaiming { .. } => {
                panic!("invariant violated: concurrent tier reclaim despite reclaim_lock");
            }
            Self::Idle => Ok(ReclaimPreempt { growing: None, rehoming: None, retiring: None }),
            Self::Completed(report) => {
                *self = Self::Reclaiming { pending_report: Some(report) };
                Ok(ReclaimPreempt { growing: None, rehoming: None, retiring: None })
            }
            Self::Growing { growing, backing } => {
                Ok(ReclaimPreempt { growing: Some((growing, backing)), rehoming: None, retiring: None })
            }
            Self::Rehoming(rehoming) => {
                Ok(ReclaimPreempt { growing: None, rehoming: Some(rehoming), retiring: None })
            }
            Self::RetiringInFlight(retiring) => {
                Ok(ReclaimPreempt { growing: None, rehoming: None, retiring: Some(retiring) })
            }
        }
    }

    /// Record a completed report produced during [`Self::Reclaiming`].
    fn set_reclaim_report(&mut self, report: BankResized) {
        if let Self::Reclaiming { pending_report } = self {
            *pending_report = Some(report);
        }
    }

    /// Exit [`Self::Reclaiming`] back to [`Self::Completed`] (if a report is
    /// pending) or [`Self::Idle`]; leaves [`Self::Broken`] or any other state
    /// intact.
    fn finish_reclaiming(&mut self) {
        match std::mem::replace(self, Self::Idle) {
            Self::Reclaiming { pending_report: Some(report) } => *self = Self::Completed(report),
            Self::Reclaiming { pending_report: None } => {}
            other => *self = other,
        }
    }
}

enum HostAhead {
    Settled,
    AwaitsSteps,
}

struct ReclaimGuard<'a> {
    bank: &'a ExpertBank,
    tier: BankTier,
}

impl Drop for ReclaimGuard<'_> {
    fn drop(&mut self) {
        self.bank.with_commitment(self.tier, |commitment| commitment.resize.finish_reclaiming());
    }
}

/// Single shrink request dispatched through [`ExpertBank::execute_shrink`].
enum ShrinkRequest<'a> {
    /// Synchronous admission or idle relief reclaim (`ReliefBoundary::Idle`).
    SyncReclaim { need: u64 },
    /// Derived-target shrink between flights (`ReliefBoundary::Idle`).
    Target { cuts: (u64, u64), decided: Instant, queued: Duration },
    /// Mid-chain shrink beside an active scratch-served prompt group
    /// (`ReliefBoundary::InFlight`, Compiler Invariant #2).
    InFlightChain {
        chain: ScratchGroup,
        submitted: Option<usize>,
        pressure: &'a dyn Fn() -> Option<RunningPressure>,
    },
}

/// A shrink's evicted records, each group's, whose storage returns once
/// every pass that may read them is submitted: beside the running chain
/// whose last step is `last`, every pass of block `after` (at once where
/// none: its steps had decided no hit of them), and at any boundary between
/// flights. From `from` slots to `to`, the records charged `charged` before.
pub(super) struct Retiring {
    from: u64,
    to: u64,
    charged: u64,
    evicted: Vec<Vec<u32>>,
    last: u64,
    after: Option<usize>,
    /// Minimum `Steps::frontier()` required before calling `store.free_slabs`
    /// on `evicted`: `0` for `InFlightChain` (governed by `after`), else
    /// `Evicted::release_at` so no running step's CPU-site request
    /// (`SiteLayer::prepare` -> `Records::hold`) or boundary-parked GPU batch
    /// ever sees an evicted slot turned into a hole.
    release_at: crate::experts::watcher::Step,
    begun: Begun,
}

/// A growth of a store's records from `from` slots, the records charged
/// `charged` before it, decided at `decided`: on the resize thread, slot by
/// slot toward its target, each joined to the watcher at once
/// ([`grow_by_slots`]), so its first slots serve while later ones are still
/// claimed, and nothing waits for a gap between flights. `stop` ends it at
/// its next slot.
pub(super) struct Growing {
    pub(super) from: u64,
    pub(super) charged: u64,
    pub(super) decided: Instant,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) done: Done<Grown>,
}

/// How a growth ended on the resize thread: the slots reached, when its
/// first and its last slot joined (none where none did), what cut it short
/// of its target, if anything did, and where its time went.
pub(super) struct Grown {
    pub(super) at: u64,
    pub(super) joined: Option<(Instant, Instant)>,
    pub(super) cut: Cut,
    pub(super) spent: Spent,
}

/// A growth's time on the resize thread by phase, over its slots: each
/// slot's claims (a pool block's allocation among them, with the wait for
/// the bank's charge lock) and its join posted.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Spent {
    slots: u64,
    claim: Duration,
    join: Duration,
}

impl std::fmt::Display for Spent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mean = |phase: Duration| phase.as_secs_f64() * 1e3 / self.slots.max(1) as f64;
        write!(formatter, "a slot's mean over {}: claim {:.3} ms, join {:.3} ms", self.slots, mean(self.claim), mean(self.join))
    }
}

/// What ended a growth short of its target.
pub(super) enum Cut {
    /// Nothing: it reached its target.
    None,
    /// Stopped explicitly by caller preemption (`Growing::stop`).
    Preempted,
    /// Stopped by live headroom check (`can_allocate` returned `false`).
    Headroom,
    /// The pool refused its next slot's storage (its ledger entry admitted
    /// no block), which joined nothing: what its groups claimed of it was
    /// freed at once.
    Refused(TensorError),
    /// Its next slot's join could not be formed: a broken invariant.
    Unjoined(String),
}

/// What a growth's slots join as each is claimed (`watcher::Join`): the
/// bank's records, which the device places into, or records the host lands
/// into, addressed by their views.
#[derive(Clone, Copy)]
pub(super) enum Joining {
    Bank,
    Landed { tier_views: bool },
}

/// A store's records of group `group` at `slots` slots: the bank's
/// (`BankCounts::records_at`) or a host tier's (`BankCounts::host_records`).
pub(super) type RecordsAt = Arc<dyn Fn(usize, u64) -> u64 + Send + Sync>;

/// Grow `stores` from `from` to `to` slots, one slot at a time unless
/// `stop` is set: each group claims the records it lacks at the slot
/// (`records(group, slot)`), holding `rises` while it does (the records'
/// charge rises, [`ExpertBank::hold_rises`]), its granules one change of
/// `changes`' scope (the pool's blocks charged to its ledger entry,
/// [`Changes::back`]); then the slot joins the
/// watcher (`post`), as `joining` says, and `slots` holds it. A refusal
/// ends it at the slots joined before. Each slot begins by `begin`, held
/// until it is joined, none where it gives none (the load's traffic is
/// held, `watcher::Shared::backing_slot`).
#[allow(clippy::too_many_arguments)]
pub(super) fn grow_by_slots<S>(
    stores: &Arc<Stores>,
    (from, to): (u64, u64),
    records: &RecordsAt,
    joining: Joining,
    changes: &Arc<Changes>,
    post: impl Fn(Join),
    (slots, rises): (&AtomicU64, &Mutex<()>),
    stop: &AtomicBool,
    begin: impl Fn() -> Option<S>,
) -> Grown {
    grow_by_slots_gated(stores, (from, to), records, joining, changes, post, (slots, rises, None), stop, begin, None, false, || 0)
}

/// Whether host-side `Slots::point_many` repoints of newly claimed
/// `SlabFill::Unwritten` bank/host-tier records must be fenced at
/// `ready_at = next_unbegun()` so already-submitted device batches (`< ready_at`)
/// never read or write them:
/// - Boundary-parked backends (`!parks_in_kernels`, Vulkan): already-submitted
///   batches' leading `HOST_WRITE -> COMPUTE_SHADER` barrier has already run.
/// - Backends where plain device loads do not observe concurrent host writes
///   (`!plain_loads_read_host_writes`, Metal): newly allocated `SlabPool`
///   `MTLBuffer` blocks are only resident for command buffers committed after
///   `MTLResidencySet::commit()`, and cached lines of the slab address table
///   inside an already-executing command buffer can still hold `pool.absent`.
pub(super) const fn fence_host_repoints(backend: seismic::BackendName) -> bool {
    !backend.parks_in_kernels() || !backend.plain_loads_read_host_writes()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grow_by_slots_gated<S>(
    stores: &Arc<Stores>,
    (from, to): (u64, u64),
    records: &RecordsAt,
    joining: Joining,
    changes: &Arc<Changes>,
    post: impl Fn(Join),
    (slots, rises, rise_gate): (&AtomicU64, &Mutex<()>, Option<&RiseGate>),
    stop: &AtomicBool,
    begin: impl Fn() -> Option<S>,
    can_allocate: Option<&dyn Fn(u64) -> bool>,
    fence_host_repoints: bool,
    next_unbegun: impl Fn() -> crate::experts::watcher::Step,
) -> Grown {
    let groups = stores.groups.len();
    let mut reached = from;
    let mut joined: Option<(Instant, Instant)> = None;
    let mut spent = Spent::default();
    // Pooled records resolve newly claimed slabs on demand, holding no
    // persistent views.
    let views = match joining {
        Joining::Bank => None,
        Joining::Landed { tier_views: true } => match stores.records() {
            Ok(views) => Some(views),
            Err(reason) => return Grown { at: reached, joined, cut: Cut::Unjoined(reason), spent },
        },
        Joining::Landed { tier_views: false } => Some(Vec::new()),
    };
    for at in from + 1..=to {
        let Some(_slot) = begin().filter(|_| !stop.load(Ordering::Acquire)) else {
            return Grown { at: reached, joined, cut: Cut::Preempted, spent };
        };
        if let Some(check) = can_allocate {
            if !check(at) {
                let cut = if stop.load(Ordering::Acquire) {
                    Cut::Preempted
                } else {
                    Cut::Headroom
                };
                return Grown { at: reached, joined, cut, spent };
            }
        }
        spent.slots += 1;
        let claiming = Instant::now();
        // Acquire `rises` before `changes.back` (matching `domain::observe`
        // order), yielding through `rise_gate` whenever a priority caller
        // (`ExpertBank::hold_rises`) is waiting so background growth never
        // starves domain observations. `SlabTensor::add_slab` grows the pool
        // outside slab/pool locks via single-flight `GrowGate` when no granule
        // is free.
        let claimed = {
            let _rises = match rise_gate {
                Some(gate) => gate.hold_background(rises),
                None => rises.lock().expect("the bank's charge rises"),
            };
            changes.back(|_| {
                let mut claimed: Vec<Vec<usize>> = Vec::with_capacity(groups);
                let mut deferred = false;
                for group in 0..groups {
                    let before = stores.device_repoints(group);
                    match stores.claim_to(group, records(group, at)) {
                        Ok(records) => {
                            deferred |= stores.device_repoints(group) != before;
                            claimed.push(records);
                        }
                        Err(refusal) => {
                            // The slot joins nothing: what its groups claimed
                            // before returns at once, never read, and any
                            // freshly emptied pool block returns immediately
                            // without submitting GPU work.
                            for (group, records) in claimed.iter().enumerate() {
                                stores.unclaim(group, records);
                            }
                            if !claimed.is_empty() {
                                let _ = stores.return_empty_blocks();
                            }
                            return Err(refusal);
                        }
                    }
                }
                Ok((claimed, deferred))
            })
        };
        let (claimed, deferred) = match claimed {
            Ok(claimed) => claimed,
            Err(refusal) => return Grown { at: reached, joined, cut: Cut::Refused(refusal), spent },
        };
        // If any group repointed its slab table via `moves::submit` on the
        // device compute queue, or on backends where host-written
        // `Slots::point_many` repoints are unsafe for already-submitted
        // batches (`fence_host_repoints`: Vulkan `!parks_in_kernels`, and Metal
        // `!plain_loads_read_host_writes` whose `MTLResidencySet::commit()`
        // only covers command buffers committed after it), hold the new
        // `SlabFill::Unwritten` records `Pending { ready_at }` until
        // `Steps::frontier() >= ready_at`.
        let ready_at = if deferred || fence_host_repoints { next_unbegun() } else { 0 };
        let joining_at = Instant::now();
        spent.claim += joining_at - claiming;
        let join = match &views {
            None => Join::Bank { records: claimed, ready_at },
            Some(views) => {
                let records = claimed
                    .iter()
                    .map(|records| {
                        records.iter().map(|&record| u32::try_from(record).map_err(|_| "landed records exceed u32".to_owned())).collect::<Result<Vec<_>, _>>()
                    })
                    .collect::<Result<Vec<_>, _>>();
                match records {
                    Ok(records) => Join::Landed { records, views: views.clone(), ready_at },
                    Err(reason) => return Grown { at: reached, joined, cut: Cut::Unjoined(reason), spent },
                }
            }
        };
        post(join);
        spent.join += joining_at.elapsed();
        slots.store(at, Ordering::Release);
        reached = at;
        let now = Instant::now();
        joined = Some((joined.map_or(now, |(first, _)| first), now));
    }
    Grown { at: reached, joined, cut: Cut::None, spent }
}

impl Growing {
    /// Whether the resize thread has finished this growth and posted its
    /// outcome for [`Self::ended`].
    pub(super) fn is_done(&self) -> bool {
        self.done.lock().expect("bank growth outcome").is_some()
    }

    /// Its end, once the resize thread finished it: what it came to for
    /// `holding`, its records' charge read by `charged` after the outcome is
    /// acquired, and where its time went; or why the store is broken (a
    /// slot claimed could not join).
    pub(super) fn ended(&self, holding: BankHolding, charged: impl FnOnce() -> u64) -> Option<Result<(BankResized, Spent), String>> {
        let done = self.done.lock().expect("bank growth outcome").take()?;
        Some(self.finish(holding, done, charged))
    }

    pub(super) fn finish(&self, holding: BankHolding, (Grown { at, joined, cut, spent }, released): (Grown, Instant), charged: impl FnOnce() -> u64) -> Result<(BankResized, Spent), String> {
        let (refused, preempted) = match cut {
            Cut::None | Cut::Headroom => (None, false),
            Cut::Preempted => (None, true),
            Cut::Refused(refusal) => (Some(refusal), false),
            Cut::Unjoined(reason) => return Err(reason),
        };
        // No slot joined: refused at its first, or stopped before it.
        let Some((first, last)) = joined else {
            return Ok(match refused {
                Some(refusal) => (BankResized::GrowthRefused { holding, at, refusal }, spent),
                None => (BankResized::Stopped { holding, at, preempted }, spent),
            });
        };
        let Some(grown) = charged().checked_sub(self.charged) else {
            return Err("a growth lowered its records' charge".to_owned());
        };
        let zero = Duration::ZERO;
        let begun = Begun { decided: self.decided, queued: zero, planned: zero, trip: Trip::default() };
        let times = begun.times(first, last, released);
        Ok((BankResized::Grown { holding, from: self.from, to: at, grown, refused, times }, spent))
    }
}

/// How a resize began on the submitting thread (`ResizeTimes`).
#[derive(Clone, Copy)]
struct Begun {
    decided: Instant,
    queued: Duration,
    planned: Duration,
    trip: Trip,
}

impl Begun {
    fn times(self, prepared: Instant, installed: Instant, released: Instant) -> ResizeTimes {
        let Self { decided, queued, planned, trip } = self;
        ResizeTimes { decided, queued, planned, trips: [trip, Trip::default()], prepared, installed, released }
    }
}

impl ExpertBank {
    pub(super) fn commitment(&self) -> MutexGuard<'_, Commitment> {
        self.commitment.lock().expect("bank commitment")
    }

    fn host(&self) -> Option<MutexGuard<'_, HostTier>> {
        self.host.as_ref().map(|host| host.lock().expect("host tier"))
    }

    /// The records' charge: the pool's granules the bank's stores hold.
    pub(super) fn charged(&self) -> u64 {
        self.stores.charged()
    }

    /// The host tier's records' charge: its pool's granules they hold.
    pub(super) fn host_charged(&self) -> u64 {
        self.host().map_or(0, |tier| tier.stores.charged())
    }

    /// Exact physical bytes of brand-new pool blocks required to grow `tier`
    /// to `to` slots (counting each pool's own `free_granules()` separately).
    pub(super) fn new_block_bytes(&self, tier: BankTier, to: u64) -> u64 {
        let counts = &self.counts;
        match tier {
            BankTier::Bank => self.stores.new_block_bytes(|g| counts.records_at(g, to)),
            BankTier::Host => self.host().map_or(0, |host| {
                host.stores.new_block_bytes(|g| counts.host_records(g, to))
            }),
        }
    }

    /// What `tier`'s records commit by slots.
    fn tier_counts(&self, tier: BankTier) -> RecordsAt {
        let counts = self.counts.clone();
        match tier {
            BankTier::Bank => Arc::new(move |group, slots| counts.records_at(group, slots)),
            BankTier::Host => Arc::new(move |group, slots| counts.host_records(group, slots)),
        }
    }

    /// What `tier`'s records are charged at their slots.
    fn tier_charge(&self, tier: BankTier) -> fn(&crate::planning::BankCounts, u64) -> u64 {
        match tier {
            BankTier::Bank => crate::planning::BankCounts::resident_charge,
            BankTier::Host => crate::planning::BankCounts::host_charge,
        }
    }

    /// What `tier`'s records are charged above their floor at `slots`: what
    /// the bank's cache holds of them at most (`BankCache::fit`). The
    /// bank's floor is its least slots, a host tier's none.
    fn above_floor(&self, tier: BankTier, slots: u64) -> u64 {
        let charge = self.tier_charge(tier);
        charge(&self.counts, slots).saturating_sub(charge(&self.counts, self.floor(tier)))
    }

    /// The least slots `tier`'s records shrink to: the bank's floor, a host
    /// tier's none.
    pub(super) fn floor(&self, tier: BankTier) -> u64 {
        match tier {
            BankTier::Bank => self.counts.floor(),
            BankTier::Host => 0,
        }
    }

    /// The candidate shrinks of `tier`'s records from `shallowest` slots
    /// down to `deepest` ([`Candidates`]): each group's records at a
    /// candidate's slots.
    fn candidates(&self, tier: BankTier, (shallowest, deepest): (u64, u64)) -> Result<Candidates, DomainError> {
        assert!(deepest <= shallowest, "a shrink's deepest cut {deepest} lies below its shallowest {shallowest}");
        let slots = |slots: u64| usize::try_from(slots).map_err(|_| DomainError::invariant("bank slots exceed the host"));
        let (records, groups) = (self.tier_counts(tier), self.plan.groups().len());
        Ok(Candidates {
            shallowest: slots(shallowest)?,
            deepest: slots(deepest)?,
            records: Box::new(move |slots| (0..groups).map(|group| records(group, slots as u64) as usize).collect()),
        })
    }

    /// Which records the watcher evicts of `tier`'s: the bank's where the
    /// device places, else those the host lands into.
    fn evicting(&self, tier: BankTier) -> Evicting {
        match (tier, self.plan.placer()) {
            (BankTier::Bank, Placer::Tier) => Evicting::Bank,
            (BankTier::Bank, Placer::Bank) | (BankTier::Host, _) => Evicting::Landed,
        }
    }

    /// Begin growing the host tier to `to` host slots on its thread, each
    /// host slot joining the tier as soon as every group holds it; while a
    /// resize of it runs, none begins. Refused (`BankStep::Deferred`) during
    /// `BankPhase::Loading`.
    pub(super) fn grow_host(&self, to: u64, host_ledger: Ledger, wake: CompletionWake) -> Result<BankStep, DomainError> {
        if !self.is_serving() {
            return Ok(BankStep::Deferred);
        }
        Ok(match self.host_growth(to, host_ledger, wake, false)? {
            true => BankStep::Begun(BankTier::Host),
            false => BankStep::Running,
        })
    }

    /// Synchronously grow a sealed streamed device bank into live post-load
    /// VRAM headroom (up to `self.plan.ceiling`), used by `ShardedMeshExecutor`
    /// right after `seal_load(LoadComplete)` so multi-GPU ranks share the same
    /// hard load-phase barrier as `ExecutorDomain::settle_bank_after_startup`.
    pub(crate) fn settle_device_bank_sync(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        device_growth_reserve: u64,
    ) -> Result<u64, DomainError> {
        self.cache.attach_ledgers(ledgers);
        if !self.is_serving() {
            return Err(DomainError::invariant(
                "elastic device bank growth is forbidden during BankPhase::Loading; call seal_load(LoadComplete) first",
            ));
        }
        if self.plan.resident {
            return Ok(self.slots());
        }
        let ledger = ledgers.of(BankTier::Bank);
        let from = self.slots();
        let floor = self.counts.floor();
        let shape = crate::experts::derived::BankShape::new(
            self.plan.tier_block_bytes(BankTier::Bank),
            floor,
            self.plan.ceiling,
            self.plan.ceiling,
        );
        let charge = |slots: u64| self.counts.resident_charge(slots);
        let est = ledger.estimate();
        let grow_room = est.startup_bank_room(self.plan.prefill_idle_class_bytes, device_growth_reserve);
        let target = crate::experts::derived::target_slots(grow_room, &shape, &charge);
        if target <= from {
            return Ok(from);
        }
        let bytes = charge(target).saturating_sub(charge(from));
        let mut exact_alloc = self.new_block_bytes(BankTier::Bank, target);
        if exact_alloc > 0
            && self.pool_releasing(BankTier::Bank).is_none()
            && ledger.estimate().bank_spare() > 0
            && self.return_free_blocks(BankTier::Bank, exact_alloc)? > 0
        {
            exact_alloc = self.new_block_bytes(BankTier::Bank, target);
        }
        let Ok(claim) = ledger.change(|keeping| {
            ledger.backing_exact(&keeping.claims(), ledger.records_class(), bytes, exact_alloc)
        }) else {
            return Ok(from);
        };
        self.cache.grow(BankHolding::Experts, claim);
        let (tx, rx) = std::sync::mpsc::channel();
        let wake = CompletionWake::new(move || {
            let _ = tx.send(());
        });
        let step = self.grow(target, ledger.clone(), GrowthMode::Startup, wake)?;
        if !matches!(step, BankStep::Begun(_)) {
            self.cache.fit(BankHolding::Experts, self.above_floor(BankTier::Bank, self.slots()));
            return Ok(self.slots());
        }
        loop {
            let _ = rx.recv_timeout(Duration::from_millis(10));
            if let Some(resized) = self.advance()? {
                if matches!(resized, BankResized::GrowthRefused { .. } | BankResized::Grown { refused: Some(_), .. }) {
                    self.watcher.shared().record_growth_refusal();
                }
                break;
            }
        }
        let landed = self.slots();
        self.cache.fit(BankHolding::Experts, self.above_floor(BankTier::Bank, landed));
        if self.needs_rehome() {
            self.rehome_and_fill_homes(ledgers, true).map_err(DomainError::invariant)?;
        }
        Ok(landed)
    }

    /// Outcome of one live between-flight bank target step on an independently
    /// polled rank ([`Self::follow_live_target`]).
    pub(crate) fn follow_live_target(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        allow_grow: bool,
        device_growth_reserve: u64,
        make_wake: &dyn Fn() -> CompletionWake,
    ) -> Result<LiveBankStep, DomainError> {
        if !self.is_serving() {
            return Ok(LiveBankStep::Idle);
        }
        let mut changed = false;
        let mut refused = false;
        if self.advance_rehome()? {
            changed = true;
        }
        if let Some(resized) = self.advance()? {
            if matches!(
                resized,
                BankResized::GrowthRefused { .. } | BankResized::Grown { refused: Some(_), .. }
            ) {
                self.watcher.shared().record_growth_refusal();
                refused = true;
            }
            let landed = self.slots();
            self.cache.fit(BankHolding::Experts, self.above_floor(BankTier::Bank, landed));
            changed = true;
        }
        if let Some((resized, _)) = self.advance_host()? {
            if matches!(
                resized,
                BankResized::GrowthRefused { .. } | BankResized::Grown { refused: Some(_), .. }
            ) {
                self.watcher.shared().record_growth_refusal();
                refused = true;
            }
            let landed = self.host_slots();
            self.cache.fit(BankHolding::Host, self.above_floor(BankTier::Host, landed));
            changed = true;
        }
        // Reconcile any residual `PoolClass::Records(rank)` releasing bytes
        // once a tier's bank is idle with no async pool release in flight.
        for tier in [BankTier::Bank, BankTier::Host] {
            let busy = match tier {
                BankTier::Bank => self.resizing(),
                BankTier::Host => self.host_growing() || self.host_backing(),
            };
            if !busy && self.pool_releasing(tier).is_none() {
                let ledger = ledgers.of(tier);
                ledger.reconcile_pool_releasing(ledger.records_class());
            }
        }
        if refused {
            return Ok(LiveBankStep::GrowthRefused);
        }
        let counts = &self.counts;
        let at = self.slots();
        if self.needs_rehome()
            && self.watcher.shared().in_gap()
            && self.begin_rehome(ledgers, allow_grow, make_wake())?
        {
            return Ok(LiveBankStep::Running);
        }
        let mut targets = Vec::with_capacity(2);
        if !self.plan.resident {
            let mut bank_est = ledgers.of(BankTier::Bank).estimate();
            if !self.stores.any_releasing() && bank_est.bank_spare() > 0 {
                let excess = bank_est.bank_reserve_excess();
                if excess > 0 && self.return_free_blocks(BankTier::Bank, excess)? > 0 {
                    changed = true;
                    bank_est = ledgers.of(BankTier::Bank).estimate();
                }
            }
            let bank_headroom = crate::experts::derived::bank_physical_headroom(
                &bank_est,
                self.stores.any_releasing(),
                self.device.device_local_headroom(),
            );
            let bank_block = self.plan.tier_block_bytes(BankTier::Bank);
            let floor = counts.floor();
            let bank_bound = if self.all_whole_published() { at } else { self.plan.ceiling };
            targets.push(crate::experts::derived::HoldingTarget {
                holding: BankHolding::Experts,
                tier: BankTier::Bank,
                at,
                owed: self
                    .cache
                    .deficit(BankHolding::Experts, self.above_floor(BankTier::Bank, at)),
                prefill_reserve: self.plan.prefill_idle_class_bytes,
                device_headroom: bank_headroom,
                shape: crate::experts::derived::BankShape::new(
                    bank_block,
                    floor,
                    self.plan.ceiling,
                    bank_bound,
                ),
                charge: Box::new(move |slots| counts.resident_charge(slots)),
            });
        }
        if let Some((host, ceiling)) = self.host_tier() {
            let shared_ranks = self.shared_host_ranks.load(Ordering::Acquire).max(1);
            targets.push(crate::experts::derived::HoldingTarget {
                holding: BankHolding::Host,
                tier: BankTier::Host,
                at: host,
                owed: self
                    .cache
                    .deficit(BankHolding::Host, self.above_floor(BankTier::Host, host)),
                prefill_reserve: self.plan.prefill_idle_host_bytes,
                device_headroom: self.device.host_tier_headroom().map(|room| {
                    seismic::HostTierHeadroom {
                        available: seismic::shared_discrete_host_aperture_share(
                            self.device.is_wddm(),
                            room.available,
                            shared_ranks,
                        ),
                        excess: room.excess,
                    }
                }),
                shape: self.host_shape(at, host, ceiling),
                charge: Box::new(move |slots| counts.host_charge(slots)),
            });
        }
        if targets.is_empty() {
            return Ok(if changed { LiveBankStep::Changed } else { LiveBankStep::Idle });
        }
        let derived = crate::experts::derived::derive_with_device_reserve(
            ledgers,
            &targets,
            device_growth_reserve,
        );
        // Shrinks always take priority over growths (matching P = 1 `select_bank_move`).
        for &(target, want) in &derived {
            if want < target.at {
                let tier = target.tier;
                self.stop_growth(tier);
                let running = match tier {
                    BankTier::Bank => self.resizing(),
                    BankTier::Host => self.host_growing() || self.host_backing(),
                };
                if running {
                    return Ok(LiveBankStep::Running);
                }
                let floor = self.floor(tier);
                let Some(shallowest) = crate::planning::releasing(
                    target.at,
                    floor,
                    0,
                    |s| Ok::<_, DomainError>((target.charge)(s)),
                )?
                .filter(|_| want < target.at) else {
                    continue;
                };
                let deepest = want.min(shallowest);
                let step = self.shrink(tier, (shallowest, deepest), Instant::now(), Duration::ZERO)?;
                if matches!(step, BankStep::Begun(_)) {
                    let completed = match tier {
                        BankTier::Bank => {
                            let done = self.advance()?.is_some();
                            if done {
                                let landed = self.slots();
                                self.cache
                                    .fit(BankHolding::Experts, self.above_floor(BankTier::Bank, landed));
                            }
                            done
                        }
                        BankTier::Host => {
                            let done = self.advance_host()?.is_some();
                            if done {
                                let landed = self.host_slots();
                                self.cache
                                    .fit(BankHolding::Host, self.above_floor(BankTier::Host, landed));
                            }
                            done
                        }
                    };
                    if completed {
                        make_wake().complete();
                        return Ok(LiveBankStep::Changed);
                    }
                    return Ok(LiveBankStep::Running);
                }
                if matches!(step, BankStep::Running) {
                    return Ok(LiveBankStep::Running);
                }
            }
        }
        if allow_grow {
            for &(target, want) in &derived {
                if want > target.at {
                    let tier = target.tier;
                    let busy = match tier {
                        BankTier::Bank => self.resizing(),
                        BankTier::Host => self.host_growing() || self.host_backing(),
                    };
                    if busy {
                        return Ok(LiveBankStep::Running);
                    }
                    if let Some(pool) = self.pool_releasing(tier) {
                        let w = make_wake();
                        pool.wake_on_release(move || w.complete());
                        return Ok(LiveBankStep::Running);
                    }
                    let from_bytes = (target.charge)(target.at);
                    let bytes = (target.charge)(want).saturating_sub(from_bytes);
                    if bytes == 0 {
                        continue;
                    }
                    let ledger = ledgers.of(tier);
                    let mut exact_alloc = self.new_block_bytes(tier, want);
                    if exact_alloc > 0
                        && self.pool_releasing(tier).is_none()
                        && ledger.estimate().bank_spare() > 0
                        && self.return_free_blocks(tier, exact_alloc)? > 0
                    {
                        exact_alloc = self.new_block_bytes(tier, want);
                    }
                    let Ok(claim) = ledger.change(|keeping| match tier {
                        BankTier::Host => {
                            ledger.backing_pinned_exact(&keeping.claims(), bytes, exact_alloc)
                        }
                        BankTier::Bank => ledger.backing_exact(
                            &keeping.claims(),
                            ledger.records_class(),
                            bytes,
                            exact_alloc,
                        ),
                    }) else {
                        continue;
                    };
                    self.cache.grow(target.holding, claim);
                    let step = match target.holding {
                        BankHolding::Experts => self.grow(want, ledger.clone(), GrowthMode::Serving, make_wake()),
                        BankHolding::Host => self.grow_host(want, ledger.clone(), make_wake()),
                        BankHolding::Table { .. } => Ok(BankStep::AtLimit),
                    };
                    if !matches!(step, Ok(BankStep::Begun(_))) {
                        let landed = match tier {
                            BankTier::Bank => self.slots(),
                            BankTier::Host => self.host_slots(),
                        };
                        self.cache.fit(target.holding, self.above_floor(tier, landed));
                    }
                    if matches!(step?, BankStep::Begun(_) | BankStep::Running) {
                        return Ok(LiveBankStep::Running);
                    }
                }
            }
        }
        let any_running = self.resizing() || self.host_growing() || self.host_backing();
        if any_running {
            Ok(LiveBankStep::Running)
        } else if changed {
            Ok(LiveBankStep::Changed)
        } else {
            Ok(LiveBankStep::Idle)
        }
    }

    /// Whether this rank's bank should keep periodic idle polling active
    /// (short of saturation or holding elastic slots above floor on a discrete
    /// GPU that has no OS push notification for external VRAM contention).
    pub(crate) fn needs_idle_poll(&self, ledgers: &crate::memory::ledger::DeviceLedgers) -> bool {
        if !self.is_serving() {
            return false;
        }
        if self.resizing() || self.host_growing() || self.host_backing() || (self.needs_rehome() && !self.rehome_headroom_blocked()) {
            return true;
        }
        if !self.plan.resident {
            let at = self.slots();
            let floor = self.counts.floor();
            if (!self.all_whole_published() && at < self.plan.ceiling)
                || (at > floor && ledgers.of(BankTier::Bank).store() != seismic::StoreIdentity::HostRam)
            {
                return true;
            }
        }
        if let Some((host, ceiling)) = self.host_tier() {
            if host < self.host_shape(self.slots(), host, ceiling).saturation_slots() {
                return true;
            }
        }
        false
    }

    pub(super) fn host_shape(&self, at: u64, host: u64, ceiling: u64) -> crate::experts::derived::BankShape {
        let block = self.plan.tier_block_bytes(BankTier::Host);
        if self.host_backing() {
            return crate::experts::derived::BankShape::new(block, 0, ceiling, host);
        }
        let lacked = self.counts.host_saturation_at(at.min(self.least_slots.load(Ordering::Acquire)));
        crate::experts::derived::BankShape::host(block, ceiling, lacked, self.plan.host_slots)
    }

    fn grow_host_ahead(&self, to: u64) -> Result<HostAhead, String> {
        let (Some((_, ceiling)), Some(ledger)) = (self.host_tier(), self.cache.ledger(BankTier::Host)) else {
            return Ok(HostAhead::Settled);
        };
        if !self.is_serving() {
            return Ok(HostAhead::Settled);
        }
        self.least_slots.fetch_min(to, Ordering::AcqRel);
        let wanted = self.counts.host_saturation_at(to).min(ceiling);
        if self.host_slots() >= wanted {
            return Ok(HostAhead::Settled);
        }
        let reclaim_lock = self.host().expect("a host tier").commitment.reclaim_lock.clone();
        let _reclaim_lock = reclaim_lock.lock().expect("bank reclaim");
        let frontier = self.watcher.shared().frontier();
        if self.with_commitment(BankTier::Host, |commitment| commitment.resize.retires_past(frontier)) {
            return Ok(HostAhead::AwaitsSteps);
        }
        let _reclaiming = self.begin_reclaiming(BankTier::Host)?;
        let reserved = (self.host_slots() + 1..=wanted).rev().find(|&slots| {
            let short = self.cache.deficit(BankHolding::Host, self.above_floor(BankTier::Host, slots));
            let blocks = self.new_block_bytes(BankTier::Host, slots);
            short == 0
                || self
                    .cache
                    .changes()
                    .back(|claiming| ledger.backing_pinned_exact(&claiming, short, blocks))
                    .map(|claim| self.cache.grow(BankHolding::Host, claim))
                    .is_ok()
        });
        if let Some(reserved) = reserved {
            let growing = {
                let host = self.host().expect("a host tier");
                self.growing(
                    &host.stores,
                    (&host.commitment.slots, reserved),
                    BankTier::Host,
                    Joining::Landed { tier_views: true },
                    Some(ledger),
                    GrowthMode::AheadOfShrink,
                    &host.thread,
                    CompletionWake::new(|| {}),
                )
            };
            self.finish_growth(BankTier::Host, &growing)?;
        }
        let held = self.host_slots();
        if held < wanted {
            tracing::warn!("the host tier holds {held} of the {wanted} slots a bank of {to} evicts into: the rest is read from disk");
        } else {
            tracing::info!("the host tier grew to {held} slots ahead of a bank shrink to {to}");
        }
        Ok(HostAhead::Settled)
    }

    fn begin_reclaiming(&self, tier: BankTier) -> Result<ReclaimGuard<'_>, String> {
        let ReclaimPreempt { growing, rehoming, retiring } = match tier {
            BankTier::Bank => {
                let mut commitment = self.commitment();
                commitment.rehome_headroom_block = None;
                commitment.rehome_deferred_disk = None;
                commitment.resize.enter_reclaiming()?
            }
            BankTier::Host => self.host().expect("a host tier").commitment.resize.enter_reclaiming()?,
        };
        let reclaiming = ReclaimGuard { bank: self, tier };

        if let Some(rehoming) = rehoming {
            rehoming.stop.store(true, Ordering::Release);
            self.watcher.shared().events().notify();
            let (outcome, _) = rehoming.done.wait();
            if let Err(reason) = outcome {
                self.commitment().resize = TierResize::Broken(reason.clone());
                return Err(reason);
            }
        }

        if let Some((growing, was_backing)) = growing {
            growing.stop.store(true, Ordering::Release);
            self.watcher.shared().events().notify();
            let resized = self.finish_growth(tier, &growing)?;
            if !was_backing {
                self.with_commitment(tier, |commitment| commitment.resize.set_reclaim_report(resized));
            }
        }

        if let Some(retiring) = retiring {
            match self.retired_tier(tier, &self.tier_stores(tier), retiring) {
                Ok(shrunk) => self.with_commitment(tier, |commitment| commitment.resize.set_reclaim_report(shrunk)),
                Err(error) => {
                    let reason = error.to_string();
                    self.with_commitment(tier, |commitment| commitment.resize = TierResize::Broken(reason.clone()));
                    return Err(reason);
                }
            }
        }
        Ok(reclaiming)
    }

    fn tier_stores(&self, tier: BankTier) -> Arc<Stores> {
        match tier {
            BankTier::Bank => self.stores.clone(),
            BankTier::Host => self.host().expect("a host tier").stores.clone(),
        }
    }

    fn finish_growth(&self, tier: BankTier, growing: &Growing) -> Result<BankResized, String> {
        let holding = match tier {
            BankTier::Bank => BankHolding::Experts,
            BankTier::Host => BankHolding::Host,
        };
        let stores = self.tier_stores(tier);
        let outcome = growing.done.wait();
        match growing.finish(holding, outcome, || stores.charged()) {
            Ok((resized, _)) => {
                let slots = self.with_commitment(tier, |commitment| commitment.slots.load(Ordering::Acquire));
                self.cache.fit(holding, self.above_floor(tier, slots));
                Ok(resized)
            }
            Err(reason) => {
                self.with_commitment(tier, |commitment| commitment.resize = TierResize::Broken(reason.clone()));
                Err(reason)
            }
        }
    }

    fn with_commitment<R>(&self, tier: BankTier, on: impl FnOnce(&mut Commitment) -> R) -> R {
        match tier {
            BankTier::Bank => on(&mut self.commitment()),
            BankTier::Host => on(&mut self.host().expect("a host tier").commitment),
        }
    }

    /// Whether this bank has a linked host tier eligible for post-startup
    /// backing or pageable `HostOverflow` activation
    /// ([`Self::begin_host_backing`]): either planned pinned `host_slots > 0`,
    /// or a driver-capped host aperture (`device.host_tier_headroom().is_some()`)
    /// with a non-zero `host_ceiling()` where pageable `HostOverflow` can hold
    /// experts in remaining `HostRam` even when pinned `host_slots == 0`.
    pub(crate) fn has_planned_host_tier(&self) -> bool {
        self.host_tier().is_some()
            && (self.plan.host_slots > 0
                || (self.device.host_tier_headroom().is_some()
                    && self.plan.host_ceiling().is_some_and(|ceiling| ceiling > 0)))
    }

    /// Most host slots in `[0, limit]` that fit within the host tier's current
    /// charged bytes adjusted by this rank's share of the device host-tier
    /// heap's `device_room` (`available` less unallocated `prefill_reserve`,
    /// partitioned via [`seismic::shared_discrete_host_aperture_share`] across
    /// `shared_host_ranks`, minus any `excess`).
    pub(super) fn device_host_slots(
        &self,
        limit: u64,
        device_room: seismic::HostTierHeadroom,
        prefill_reserve: u64,
        shared_host_ranks: usize,
    ) -> u64 {
        let usable_available = seismic::shared_discrete_host_aperture_share(
            self.device.is_wddm(),
            device_room.available.saturating_sub(prefill_reserve),
            shared_host_ranks.max(1),
        );
        let above_floor = self
            .host_charged()
            .saturating_add(usable_available)
            .saturating_sub(device_room.excess)
            .saturating_sub(self.counts.host_charge(0));
        let shape = crate::experts::derived::BankShape::new(
            self.plan.tier_block_bytes(BankTier::Host),
            0,
            limit,
            limit,
        );
        crate::experts::derived::target_slots(above_floor, &shape, &|s| self.counts.host_charge(s))
    }

    /// Start background backing of the linked host tier after startup/domain
    /// allocation, clamped to what the fresh `HostRam` reading and any
    /// device-side host-tier heap budget (such as Vulkan's GTT heap) admit
    /// while preserving unallocated `prefill_idle_host_bytes`. Shared single
    /// owner for both `P = 1` (`ServedBank`) and `P >= 2`
    /// (`ShardedMeshExecutor`). Idempotent and a no-op when no host tier is
    /// planned.
    pub(crate) fn begin_host_backing(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
    ) -> Result<(), DomainError> {
        self.begin_host_backing_shared(ledgers, 1, 0)
    }

    /// Start background backing of the linked host tier, partitioning live
    /// pinned `HostRam` across `shared_host_ranks` concurrent mesh ranks in
    /// the same process and reserving `extra_host_reserve` for unbound lazy
    /// components.
    pub(crate) fn begin_host_backing_shared(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        shared_host_ranks: usize,
        extra_host_reserve: u64,
    ) -> Result<(), DomainError> {
        if !self.is_serving() {
            return Err(DomainError::invariant(
                "elastic host-tier backing is forbidden during BankPhase::Loading; call seal_load(LoadComplete) after load and warmup complete",
            ));
        }
        if !self.has_planned_host_tier()
            || (self.plan.host_slots == 0 && self.all_whole_published())
            || self.host_backing_started.swap(true, Ordering::AcqRel)
        {
            return Ok(());
        }
        let trimmed = seismic::return_freed_pages();
        if trimmed > 0 {
            tracing::info!("returned {trimmed} freed host bytes before host tier backing");
        }
        let shared_ranks = shared_host_ranks.max(1);
        self.shared_host_ranks.store(shared_ranks, Ordering::Release);
        let host_estimate = ledgers.host().estimate();
        let planned = self.plan.host_slots;
        let prefill_host = host_estimate.unallocated_prefill_reserve(self.plan.prefill_idle_host_bytes);
        let device_room = self.device.host_tier_headroom();
        let mut clamped = crate::experts::derived::clamped_host_slots_for_share(
            &host_estimate,
            &self.plan,
            shared_ranks,
            extra_host_reserve,
        );
        if let Some(device_room) = device_room {
            clamped = clamped.min(self.device_host_slots(
                planned,
                device_room,
                prefill_host,
                shared_ranks,
            ));
        }
        if self.cache.host_opened() {
            self.cache.fit(BankHolding::Host, self.above_floor(BankTier::Host, clamped));
        } else if clamped > 0 {
            let _owner = ledgers.changes().own();
            let ledger = ledgers.host();
            while clamped > 0 {
                let bytes = self.above_floor(BankTier::Host, clamped);
                match ledger.change(|keeping| ledger.backing_pinned(&keeping.claims(), bytes)) {
                    Ok(claim) => {
                        self.cache.open_host(clamped, Some(claim));
                        break;
                    }
                    Err(_) => clamped -= 1,
                }
            }
        }
        if clamped < planned {
            tracing::info!(
                "host tier backing clamped from {planned} to {clamped} host slots after domain allocation \
                 (live pinned host import room {} bytes, device host-tier headroom {:?}, \
                  prefill host reserve {prefill_host} bytes)",
                host_estimate.pinned_import_room(),
                device_room,
            );
        }
        // On discrete GPUs with a driver-capped pinned host aperture (Linux
        // Vulkan 50% GTT, Windows WDDM 50% SharedSystemMemory), `plan.host_slots`
        // was already bounded by `discrete_host_aperture` during planning. Size
        // pageable `HostOverflow` against `overflow_host_slots_for_share` (up to
        // `plan.host_ceiling()`, NOT `plan.host_slots`) so remaining free
        // `HostRam` holds cold experts in pageable RAM instead of streaming from
        // SSD (#421, #460, #377).
        if device_room.is_some() {
            let overflow_upper = crate::experts::derived::overflow_host_slots_for_share(
                &host_estimate,
                &self.plan,
                shared_host_ranks.max(1),
                extra_host_reserve,
            );
            if overflow_upper > clamped {
                self.configure_host_overflow(ledgers, clamped, overflow_upper);
            }
        }
        if clamped > 0 {
            if let Err(error) = self.back_host_to(clamped, ledgers.host().clone()) {
                self.cache.fit(BankHolding::Host, 0);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Activate the pageable RAM `HostOverflow` cache for the remaining
    /// `HostRam` headroom `(clamped..unclamped]` that the driver's pinned
    /// host-tier aperture (Windows WDDM 50% `SharedSystemMemory`, Vulkan 50%
    /// GTT) refused to pin (#460, #377), registered on `ledgers.host()` as
    /// `CacheKind::Table` so it yields synchronously before pinned `HostTier`
    /// under memory pressure.
    fn configure_host_overflow(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        clamped: u64,
        unclamped: u64,
    ) {
        use crate::memory::ledger::{CacheKind, Reclaim};

        let overflow = self.watcher.shared().overflow().clone();
        let groups = self.plan.groups().len();
        let caps_for = |target: u64| -> Vec<usize> {
            (0..groups)
                .map(|g| {
                    self.counts
                        .host_records(g, target)
                        .saturating_sub(self.counts.host_records(g, clamped)) as usize
                })
                .collect()
        };
        let reclaimer = Arc::new(crate::experts::overflow::HostOverflowReclaimer::new(
            overflow.clone(),
        ));
        let ledger = ledgers.host();
        let mut target = unclamped;
        while target > clamped {
            let caps = caps_for(target);
            let bytes = overflow.bytes_for_capacities(&caps);
            if bytes == 0 {
                break;
            }
            let dyn_reclaimer: Arc<dyn CacheReclaimer> = reclaimer.clone();
            match ledger.cache(
                CacheKind::Table,
                bytes,
                Reclaim::Backed(Arc::downgrade(&dyn_reclaimer)),
            ) {
                Ok(cached) => {
                    reclaimer.attach_claim(cached);
                    overflow.set_capacities(&caps);
                    *self.overflow_reclaimer.lock().expect("overflow reclaimer") = Some(reclaimer);
                    self.watcher.shared().wake_residency();
                    tracing::info!(
                        "host overflow pageable RAM cache enabled: {} overflow slots ({bytes} bytes) \
                         beyond {clamped} pinned host slots (total host coverage {target}/{})",
                        target - clamped,
                        self.plan.host_ceiling().unwrap_or(self.plan.host_slots),
                    );
                    return;
                }
                Err(_) => target -= 1,
            }
        }
    }

    /// Back the host tier from the floor it opens at up to `to` host slots
    /// (at most `self.plan.host_slots`, clamped to live post-domain `HostRam`
    /// pinned room by `ExpertBank::begin_host_backing`), on its thread: each
    /// host slot joins the tier as soon as every group holds it, so the load
    /// waits for none of it (backing tens of gigabytes of pinned host storage
    /// before the bank opened held a 6.89 GB load of the 3090 18-26 s, its
    /// import 25-33 s against 5-10 s at the floor, 2026-11-01). It is the
    /// open's, no resize: its end reports none.
    pub(super) fn back_host_to(&self, to: u64, host_ledger: Ledger) -> Result<(), DomainError> {
        let clamped = to.min(self.plan.host_slots);
        if clamped == 0 {
            return Ok(());
        }
        self.host_growth(clamped, host_ledger, CompletionWake::new(|| {}), true).map(|_| ())
    }

    /// Begin growing the host tier to `to` host slots, the open's backing
    /// where `backing`; false while a resize of it runs, which begins none.
    fn host_growth(&self, to: u64, host_ledger: Ledger, wake: CompletionWake, backing: bool) -> Result<bool, DomainError> {
        let mut tier = self.host().ok_or_else(|| DomainError::invariant("a host tier growth without one"))?;
        let tier = &mut *tier;
        if let TierResize::Broken(reason) = &tier.commitment.resize {
            return Err(DomainError::invariant(reason.clone()));
        }
        if tier.commitment.resizing() {
            return Ok(false);
        }
        let growing = self.growing(
            &tier.stores,
            (&tier.commitment.slots, to),
            BankTier::Host,
            Joining::Landed { tier_views: true },
            Some(host_ledger),
            if backing { GrowthMode::Startup } else { GrowthMode::Serving },
            &tier.thread,
            wake,
        );
        tier.commitment.resize = TierResize::Growing { growing, backing };
        Ok(true)
    }

    /// Begin growing `stores`, `tier`'s, from their `slots` now to `to` on
    /// the store's resize `thread` ([`grow_by_slots`]), each slot joining
    /// the watcher as `joining` says as soon as every group holds it, its
    /// granules held by the growth's claim (`BankCache::grow`); `wake`
    /// completed once it ends. Every `BankTier::Host` growth (both initial
    /// backing and runtime regrowth) yields to active steps so pinned host
    /// registrations (`Context::changing_memory`) never stall decode.
    #[allow(clippy::too_many_arguments)]
    fn growing(
        &self,
        stores: &Arc<Stores>,
        (slots, to): (&Arc<AtomicU64>, u64),
        tier: BankTier,
        joining: Joining,
        tier_ledger: Option<Ledger>,
        mode: GrowthMode,
        thread: &StorageThread,
        wake: CompletionWake,
    ) -> Growing {
        let yield_active_steps = false;
        let (decided, from, charged) = (Instant::now(), slots.load(Ordering::Acquire), stores.charged());
        let (shared, slots, stop) = (self.watcher.shared().clone(), slots.clone(), Arc::new(AtomicBool::new(false)));
        let (stopping, rises, rise_gate, stores, records) =
            (stop.clone(), self.rises.clone(), self.stores.rise_gate().clone(), stores.clone(), self.tier_counts(tier));
        let counts = self.counts.clone();
        let changes = self.cache.changes().clone();
        let device = self.device.clone();
        let prefill_idle_class_bytes = self.plan.prefill_idle_class_bytes;
        let prefill_idle_host_bytes = self.plan.prefill_idle_host_bytes;
        let shared_ranks = self.shared_host_ranks.load(Ordering::Acquire).max(1);
        let host_slot_bytes = self.plan.host_charge(1).unwrap_or(0);
        let done = thread.run(wake, move || {
            let slot = || match mode {
                GrowthMode::AheadOfShrink => Some(shared.backing_slot_held()),
                GrowthMode::Startup | GrowthMode::Serving => shared.backing_slot(&stopping, yield_active_steps),
            };
            let wait_quiet = |duration: Duration| -> bool {
                let deadline = Instant::now() + duration;
                loop {
                    let seen = shared.events().seen();
                    if stopping.load(Ordering::Acquire) {
                        return false;
                    }
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        return true;
                    };
                    if remaining.is_zero() {
                        return true;
                    }
                    shared.events().wait_at_most(seen, remaining);
                }
            };
            // For `BankTier::Host`, check live pinned HostRam headroom through
            // the single `Estimate::live_pinned_headroom_with_reserved` owner
            // (preserving pinned OS working-set reserve, `reclaim_band + unit`,
            // `guarantee`, competing unbacked ledger commitments, live swap
            // growth `newly_evicted`, standing `cap`, unallocated
            // `prefill_idle_host_bytes`, concurrent peer rank margin, and any
            // device-side host-tier aperture such as Vulkan GTT or Windows WDDM
            // aggregate non-local shared memory) and guard against sustained
            // host PSI stalls via the shared `check_host_stall_guard` before
            // each slot that requires a new OS block (#714, #822).
            let host_guard = |at: u64| {
                let delta = counts.host_charge(at).saturating_sub(stores.charged());
                if delta == 0 {
                    return true;
                }
                let self_reserved_unbacked = counts
                    .host_charge(to)
                    .saturating_sub(stores.charged().max(counts.host_charge(from)));
                let peer_margin = if shared_ranks > 1 {
                    host_slot_bytes.saturating_mul((shared_ranks - 1) as u64)
                } else {
                    0
                };
                let wddm_mult =
                    seismic::wddm_shared_aperture_multiplier(device.is_wddm(), shared_ranks);
                let sample_host = || {
                    let estimate = tier_ledger
                        .as_ref()
                        .expect("invariant violated: host tier growth without HostRam ledger")
                        .estimate();
                    let sample = device.host_sample();
                    let prefill_host = estimate.unallocated_prefill_reserve(prefill_idle_host_bytes);
                    let host_headroom = estimate
                        .live_pinned_headroom_with_reserved(&sample, self_reserved_unbacked)
                        .saturating_sub(prefill_host)
                        .saturating_sub(peer_margin);
                    let device_headroom = device.host_tier_headroom().map(|room| {
                        (room.available.saturating_sub(prefill_host) / wddm_mult)
                            .saturating_sub(peer_margin)
                    });
                    let headroom = device_headroom
                        .map_or(host_headroom, |room| host_headroom.min(room));
                    let obs = HostGuardSample {
                        headroom,
                        free_beyond_target: sample.supply.free_beyond_target,
                        pressure: sample.pressure,
                        psi_stall_us: sample.psi_stall_us,
                        at: sample.at,
                    };
                    (obs, (estimate, sample, host_headroom, device_headroom, prefill_host))
                };
                let (decision, (estimate, sample, host_headroom, device_headroom, prefill_host)) =
                    check_host_stall_guard(delta, mode, sample_host, &wait_quiet);
                match decision {
                    HostGuardDecision::Admit => true,
                    HostGuardDecision::CapacityRefused { headroom } => {
                        tracing::warn!(
                            "host tier growth stopped before slot {at} of {to}: live pinned headroom \
                             ({headroom} bytes; host_headroom={host_headroom} bytes, \
                             device_host_headroom={device_headroom:?} bytes, \
                             shared_ranks={shared_ranks}, wddm_mult={wddm_mult}, \
                             prefill_host_reserve={prefill_host} bytes, \
                             free_beyond_target={} bytes, clean_cache={} bytes, \
                             evicted_anon={} bytes, pressure={:?}, \
                             pinned_reserve={} bytes, guarantee={} bytes) cannot back {delta} more bytes",
                            sample.supply.free_beyond_target,
                            sample.supply.clean_cache,
                            sample.evicted_anon,
                            sample.pressure,
                            estimate.pinned_reserve(),
                            estimate.guarantee(),
                        );
                        false
                    }
                    HostGuardDecision::SustainedStall {
                        quiet_elapsed,
                        headroom,
                        delta_full_us,
                        quiet_full_pct,
                    } => {
                        tracing::warn!(
                            "host tier growth retreated before slot {at} of {to} ({mode:?}): \
                             sustained Critical host stall persisted across quiet_elapsed_ms={} with zero \
                             allocation in flight (quiet_full_pct={:?}, delta_full_us={:?}, \
                             headroom={headroom} bytes, host_headroom={host_headroom} bytes, \
                             device_host_headroom={device_headroom:?} bytes, \
                             shared_ranks={shared_ranks}, wddm_mult={wddm_mult}, \
                             free_beyond_target={} bytes, clean_cache={} bytes, \
                             evicted_anon={} bytes)",
                            quiet_elapsed.as_millis(),
                            quiet_full_pct,
                            delta_full_us,
                            sample.supply.free_beyond_target,
                            sample.supply.clean_cache,
                            sample.evicted_anon,
                        );
                        false
                    }
                    HostGuardDecision::Preempted => false,
                }
            };
            // For `BankTier::Bank`:
            // - On unified GPU host stores — unwired Linux/Windows UMA
            //   (`is_unwired_unified_host`) and wired Apple Silicon Metal
            //   (`wired_limit().is_some()`) — bank slabs draw unswappable
            //   physical pages from shared host RAM, so check live host
            //   headroom and OS pressure before each new OS block.
            // - On Windows WDDM discrete devices (`is_wddm_local`), VidMm can
            //   momentarily bump `DXGI.Budget` and snap it back mid-grow; query
            //   live device local headroom before each new OS block and stop
            //   immediately with 0 overshoot slots when
            //   `live_left - wddm_local_cache_reserve(live_budget) - guarantee < delta`.
            let device_bank_guard = |at: u64| {
                let Some(ledger) = tier_ledger.as_ref() else {
                    return true;
                };
                let estimate = ledger.estimate();
                let unwired_uma = estimate.is_unwired_unified_host();
                let wired_uma = !unwired_uma && estimate.wired_limit().is_some();
                let wddm_local = !unwired_uma && !wired_uma && estimate.is_wddm_local();
                if !unwired_uma && !wired_uma && !wddm_local {
                    return true;
                }
                let delta = counts.resident_charge(at).saturating_sub(stores.charged());
                if delta == 0 {
                    return true;
                }
                let self_reserved_unbacked = counts
                    .resident_charge(to)
                    .saturating_sub(stores.charged().max(counts.resident_charge(from)));
                if wddm_local {
                    let Some(live) = device.device_local_headroom() else {
                        return true;
                    };
                    let vram_headroom = estimate.live_wddm_bank_headroom(
                        live.budget,
                        live.left,
                        self_reserved_unbacked,
                    );
                    let commit_headroom = seismic::host_commit_headroom();
                    let prefill_commit_reserve = prefill_idle_host_bytes
                        .saturating_add(prefill_idle_class_bytes);
                    let headroom = wddm_local_commit_bounded_headroom(
                        vram_headroom,
                        commit_headroom,
                        prefill_commit_reserve,
                    );
                    let fits = headroom >= delta;
                    if !fits {
                        tracing::warn!(
                            "WDDM local bank growth stopped before slot {at} of {to}: live WDDM headroom \
                             ({headroom} bytes; vram_headroom={vram_headroom} bytes, \
                             host_commit_headroom={commit_headroom:?} bytes, \
                             prefill_commit_reserve={prefill_commit_reserve} bytes, \
                             live_budget={} bytes, live_left={} bytes, \
                             wddm_reserve={} bytes, guarantee={} bytes) cannot back {delta} more bytes",
                            live.budget,
                            live.left,
                            crate::memory::supply::wddm_local_cache_reserve(live.budget),
                            estimate.guarantee(),
                        );
                    }
                    return fits;
                }
                if unwired_uma {
                    let is_wddm = device.is_wddm();
                    let prefill_commit_reserve = prefill_idle_host_bytes
                        .saturating_add(prefill_idle_class_bytes);
                    let sample_uma = || {
                        let estimate = ledger.estimate();
                        let sample = device.host_sample();
                        let live_grant = device.unified_heap_headroom();
                        let raw_headroom = estimate.live_uma_bank_headroom_with_grant(
                            &sample,
                            live_grant,
                            prefill_idle_class_bytes,
                            0,
                            self_reserved_unbacked,
                        );
                        // Under Windows WDDM, every `cuMemAlloc` / GPU allocation in an
                        // OS-unmanaged carve-out still consumes Windows virtual commit charge
                        // 1:1 while `with_dedicated_free` adds the carve-out atop host supply
                        // (masking tight `commit_balance`). Bound growth by live Windows commit
                        // headroom so bank growth never exhausts commit charge needed for
                        // prefill, streamed table uploads, or WDDM submissions (#630).
                        let headroom = if is_wddm {
                            wddm_local_commit_bounded_headroom(
                                raw_headroom,
                                sample.commit_headroom.or_else(seismic::host_commit_headroom),
                                prefill_commit_reserve,
                            )
                        } else {
                            raw_headroom
                        };
                        let obs = HostGuardSample {
                            headroom,
                            free_beyond_target: sample.supply.free_beyond_target,
                            pressure: sample.pressure,
                            psi_stall_us: sample.psi_stall_us,
                            at: sample.at,
                        };
                        (obs, (estimate, sample, live_grant))
                    };
                    let (decision, (estimate, sample, live_grant)) =
                        check_host_stall_guard(delta, mode, sample_uma, &wait_quiet);
                    return match decision {
                        HostGuardDecision::Admit => true,
                        HostGuardDecision::CapacityRefused { headroom } => {
                            tracing::warn!(
                                "unwired UMA bank growth stopped before slot {at} of {to}: live UMA headroom \
                                 ({headroom} bytes; free_beyond_target={} bytes, clean_cache={} bytes, \
                                 evicted_anon={} bytes, pressure={:?}, cache_reserve={} bytes, \
                                 planned_prefill={prefill_idle_class_bytes} bytes, guarantee={} bytes, \
                                 live_grant={live_grant:?}) cannot back {delta} more bytes",
                                sample.supply.free_beyond_target,
                                sample.supply.clean_cache,
                                sample.evicted_anon,
                                sample.pressure,
                                estimate.cache_reserve(),
                                estimate.guarantee(),
                            );
                            false
                        }
                        HostGuardDecision::SustainedStall {
                            quiet_elapsed,
                            headroom,
                            delta_full_us,
                            quiet_full_pct,
                        } => {
                            tracing::warn!(
                                "unwired UMA bank growth retreated before slot {at} of {to} ({mode:?}): \
                                 sustained Critical host stall persisted across quiet_elapsed_ms={} with zero \
                                 allocation in flight (quiet_full_pct={:?}, delta_full_us={:?}, \
                                 headroom={headroom} bytes, free_beyond_target={} bytes, clean_cache={} bytes, \
                                 evicted_anon={} bytes, live_grant={live_grant:?})",
                                quiet_elapsed.as_millis(),
                                quiet_full_pct,
                                delta_full_us,
                                sample.supply.free_beyond_target,
                                sample.supply.clean_cache,
                                sample.evicted_anon,
                            );
                            false
                        }
                        HostGuardDecision::Preempted => false,
                    };
                }
                let sample = device.host_sample();
                let headroom = estimate.live_wired_bank_headroom(&sample, self_reserved_unbacked);
                let fits = headroom >= delta;
                if !fits {
                    tracing::warn!(
                        "wired UMA bank growth stopped before slot {at} of {to}: live UMA headroom \
                         ({headroom} bytes; free_beyond_target={} bytes, clean_cache={} bytes, \
                         evicted_anon={} bytes, pressure={:?}, cache_reserve={} bytes, \
                         planned_prefill={prefill_idle_class_bytes} bytes, guarantee={} bytes) \
                         cannot back {delta} more bytes",
                        sample.supply.free_beyond_target,
                        sample.supply.clean_cache,
                        sample.evicted_anon,
                        sample.pressure,
                        estimate.cache_reserve(),
                        estimate.guarantee(),
                    );
                }
                fits
            };
            let guard: Option<&dyn Fn(u64) -> bool> = match tier {
                BankTier::Host => Some(&host_guard),
                BankTier::Bank => Some(&device_bank_guard),
            };
            let fence_host_repoints = fence_host_repoints(device.backend());
            grow_by_slots_gated(
                &stores,
                (from, to),
                &records,
                joining,
                &changes,
                |join| shared.join(join),
                (&slots, &rises, Some(&rise_gate)),
                &stopping,
                slot,
                guard,
                fence_host_repoints,
                || shared.next_unbegun(),
            )
        });
        Growing { from, charged, decided, stop, done }
    }

    /// End a running growth or background rehome of the holdings in `tier`
    /// storage at its next slot/batch: a shrink of that store waits for it no
    /// longer than that slot/batch. The host tier's backing is its growth.
    pub(super) fn stop_growth(&self, tier: BankTier) {
        let stop = |resize: &TierResize| match resize {
            TierResize::Growing { growing, .. } => {
                growing.stop.store(true, Ordering::Release);
            }
            TierResize::Rehoming(rehoming) => {
                rehoming.stop.store(true, Ordering::Release);
            }
            _ => {}
        };
        match tier {
            BankTier::Bank => stop(&self.commitment().resize),
            BankTier::Host => {
                if let Some(tier) = self.host() {
                    stop(&tier.commitment.resize);
                }
            }
        }
        // A growth waiting between its slots on a hold looks again.
        self.watcher.shared().events().notify();
    }

    /// Non-blocking preemption signal for any background idle rehome running
    /// on [`Self::resize_thread`] (called on new request admission or memory
    /// pressure so the worker stops at the current `<= 16 MiB` batch boundary).
    pub(crate) fn stop_rehome(&self) {
        if let TierResize::Rehoming(rehoming) = &self.commitment().resize {
            rehoming.stop.store(true, Ordering::Release);
            self.watcher.shared().events().notify();
        }
    }

    /// Stop any background idle rehome running on [`Self::resize_thread`] and
    /// wait for it to commit partial progress and release `watcher.rehoming`
    /// before starting a new GPU flight or changing chain places.
    pub(crate) fn stop_rehome_and_wait(&self) -> Result<(), String> {
        let done = {
            let commitment = self.commitment();
            if let TierResize::Rehoming(rehoming) = &commitment.resize {
                rehoming.stop.store(true, Ordering::Release);
                Some(rehoming.done.clone())
            } else {
                None
            }
        };
        let Some(done) = done else {
            return Ok(());
        };
        self.watcher.shared().events().notify();
        done.wait_ready();
        let mut commitment = self.commitment();
        match &commitment.resize {
            TierResize::Rehoming(rehoming) => match rehoming.ended() {
                Some(outcome) => commitment.finish_rehome(self.host_slots(), outcome).map(|_| ()),
                None => Ok(()),
            },
            TierResize::Broken(reason) => Err(reason.clone()),
            _ => Ok(()),
        }
    }

    pub(super) fn rehome_headroom_blocked(&self) -> bool {
        self.commitment().rehome_headroom_block.is_some()
    }

    /// Whether a serving-time background rehome wants a flight gap right now
    /// (suppresses unnecessary pipeline breaks when active-decode disk fill is
    /// already known to be deferred at the current slot counts or headroom /
    /// capacity is currently blocked).
    pub(super) fn rehome_wants_gap(&self) -> bool {
        if !self.needs_rehome() || (self.plan.tiered() && self.host_growing()) {
            return false;
        }
        let commitment = self.commitment();
        if commitment.resizing() || commitment.rehome_headroom_block.is_some() {
            return false;
        }
        let slots = commitment.slots.load(Ordering::Acquire);
        let host_slots = self.host_slots();
        commitment.rehome_deferred_disk != Some((slots, host_slots))
    }

    /// Whether [`Self::begin_rehome`] would launch background rehome work now
    /// (checked before consuming a one-shot [`CompletionWake`]).
    pub(super) fn can_begin_rehome(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        allow_disk_fill: bool,
    ) -> bool {
        if !self.needs_rehome() || !self.watcher.shared().in_gap() {
            return false;
        }
        let allow_disk = allow_disk_fill && !(self.plan.tiered() && self.host_growing());
        let mut commitment = self.commitment();
        if commitment.resizing() {
            return false;
        }
        if matches!(commitment.resize, TierResize::Broken(_)) {
            return true;
        }
        let slots = commitment.slots.load(Ordering::Acquire);
        let host_slots = self.host_slots();
        if !allow_disk && commitment.rehome_deferred_disk == Some((slots, host_slots)) {
            return false;
        }
        commitment.check_rehome_headroom_gate(&self.device, ledgers, self.plan.tiered(), allow_disk)
    }

    /// Start background idle-boundary home rehoming and missing-expert fill on
    /// [`Self::resize_thread`] (`TierResize::Rehoming`), returning immediately
    /// (`0 ms` on the scheduler owner thread) and completing `wake` once the
    /// pass finishes or is preempted.
    pub(crate) fn begin_rehome(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        allow_disk_fill: bool,
        wake: CompletionWake,
    ) -> Result<bool, DomainError> {
        if !self.can_begin_rehome(ledgers, allow_disk_fill) {
            return Ok(false);
        }
        let allow_disk = allow_disk_fill && !(self.plan.tiered() && self.host_growing());
        let work = self.rehome_work();
        let mut commitment = self.commitment();
        if let TierResize::Broken(reason) = &commitment.resize {
            return Err(DomainError::invariant(reason.clone()));
        }
        if commitment.resizing() {
            return Ok(false);
        }
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let ledgers = ledgers.clone();
        let done = self.resize_thread.run(wake, move || {
            super::execute_rehome(&work, &ledgers, allow_disk, &stopping)
        });
        commitment.resize = TierResize::Rehoming(Rehoming { stop, done });
        Ok(true)
    }

    /// Harvest a completed background [`TierResize::Rehoming`] pass, returning
    /// `Ok(true)` when experts moved/loaded or UMA headroom paused the fill
    /// (signalling the owner to take a fresh memory reading and re-value
    /// caches).
    pub(crate) fn advance_rehome(&self) -> Result<bool, DomainError> {
        let mut commitment = self.commitment();
        let TierResize::Rehoming(rehoming) = &commitment.resize else {
            return Ok(false);
        };
        let Some(outcome) = rehoming.ended() else {
            return Ok(false);
        };
        commitment
            .finish_rehome(self.host_slots(), outcome)
            .map_err(DomainError::invariant)
    }

    /// Drain settled blocks owed to the OS/driver from `stores`'s pool at a
    /// flight boundary: fenced granules released by an earlier async shrink
    /// settle once their flight completes, and vacating here returns them on
    /// the very next boundary instead of leaving them trapped in fragmented
    /// blocks.
    fn drain_owed(&self, stores: &Stores, label: &str) -> Result<u64, DomainError> {
        if !stores.has_owed() {
            return Ok(0);
        }
        self.cache
            .changes()
            .clone()
            .change(|_| stores.drain_owed())
            .map_err(|error| DomainError::invariant(format!("the {label}'s pool could not return settled blocks: {error}")))
    }

    /// Finish a host tier's resize: its growth once its thread ended it, or
    /// its shrink. Its outcome, and whether a domain resize began it (the
    /// open's backing to its planned slots did not, so its end is reported
    /// to none).
    pub(super) fn advance_host(&self) -> Result<Option<(BankResized, bool)>, DomainError> {
        let Some(mut tier) = self.host() else {
            return Ok(None);
        };
        let tier = &mut *tier;
        if let Some(retiring) = tier
            .commitment
            .resize
            .take_retiring_if(|r| self.watcher.shared().frontier() >= r.release_at)
        {
            match self.retired_tier(BankTier::Host, &tier.stores, retiring) {
                Ok(shrunk) => tier.commitment.resize = TierResize::Completed(shrunk),
                Err(error) => {
                    tier.commitment.resize = TierResize::Broken(error.to_string());
                    return Err(error);
                }
            }
        }
        if let Some(mut resized) = tier.commitment.resize.take_completed() {
            let drained = self.drain_owed(&tier.stores, "host tier")?;
            if let BankResized::Shrunk { returned, .. } = &mut resized {
                *returned += drained;
            }
            return Ok(Some((resized, true)));
        }
        self.drain_owed(&tier.stores, "host tier")?;
        let TierResize::Growing { growing, backing } = &tier.commitment.resize else {
            return Ok(None);
        };
        let backing = *backing;
        let Some(ended) = growing.ended(BankHolding::Host, || tier.stores.charged()) else {
            return Ok(None);
        };
        match ended {
            Ok((resized, spent)) => {
                let slots = tier.commitment.slots.load(Ordering::Acquire);
                let kind = if backing { "backing" } else { "growth" };
                let (planned, ceiling) = (self.plan.host_slots, tier.ceiling);
                tracing::info!("the host tier's {kind} ended at {slots} of {planned} planned host slots ({ceiling} every expert), {spent}: {resized:?}");
                tier.commitment.resize = TierResize::Idle;
                Ok(Some((resized, !backing)))
            }
            Err(reason) => {
                tier.commitment.resize = TierResize::Broken(reason.clone());
                Err(DomainError::invariant(reason))
            }
        }
    }

    /// Whether a host tier's growth runs, or its shrink is not yet
    /// reported, until its advance finishes it.
    pub(super) fn host_growing(&self) -> bool {
        self.host()
            .is_some_and(|tier| tier.commitment.resizing() && !matches!(tier.commitment.resize, TierResize::Growing { backing: true, .. }))
    }

    /// Whether the host tier's backing to its planned slots runs
    /// ([`Self::back_host_to`]), until its advance finishes it.
    pub(super) fn host_backing(&self) -> bool {
        self.host().is_some_and(|tier| matches!(tier.commitment.resize, TierResize::Growing { backing: true, .. }))
    }

    /// [`ElasticBank::shrink`] of `tier`'s records, funnelled through the
    /// single [`Self::execute_shrink`] state machine.
    pub(super) fn shrink(&self, tier: BankTier, cuts: (u64, u64), decided: Instant, queued: Duration) -> Result<BankStep, DomainError> {
        match self.execute_shrink(tier, ShrinkRequest::Target { cuts, decided, queued }) {
            Ok(ShrinkOutcome::Target(step)) => Ok(step),
            Ok(_) => unreachable!("Target request always returns ShrinkOutcome::Target"),
            Err(ShrinkError::Domain(err)) => Err(err),
            Err(ShrinkError::Reclaim(ReclaimError::Invariant(reason))) => Err(DomainError::invariant(reason)),
        }
    }

    /// Return a shrink's `evicted` records of `stores` to their pool, cut
    /// `BankCache` to `above_floor(tier, to)`, and return freed blocks to the
    /// OS (`return_freed_sync` when `sync_need` is `Some` for synchronous
    /// admission reclaim, `return_freed` otherwise for `between_flights`
    /// external-pressure shrinks). The one shrink-release path both reach.
    fn release_evicted(
        &self,
        stores: &Stores,
        tier: BankTier,
        to: u64,
        charged: u64,
        evicted: &[Vec<u32>],
        sync_need: Option<u64>,
    ) -> Result<(u64, u64), DomainError> {
        let holding = match tier {
            BankTier::Bank => BankHolding::Experts,
            BankTier::Host => BankHolding::Host,
        };
        self.cache.changes().clone().back(|_| {
            let before_per_pool = stores.charged_per_pool();
            for (group, records) in evicted.iter().enumerate() {
                stores.free(group, records).map_err(|refusal| DomainError::invariant(format!("the expert bank's pool refused a shrink's release: {refusal}")))?;
            }
            let after_per_pool = stores.charged_per_pool();
            let released_per_pool: Vec<u64> = before_per_pool.iter().zip(&after_per_pool).map(|(&before, &after)| before.saturating_sub(after)).collect();
            let after: u64 = after_per_pool.into_iter().sum();
            let released = charged.checked_sub(after).ok_or_else(|| DomainError::invariant("a shrink raised its records' charge"))?;
            self.cache.fit(holding, self.above_floor(tier, to));
            let returned = stores
                .return_freed_sync_per_pool(&released_per_pool, sync_need.map(|need| released.max(need)))
                .map_err(|error| DomainError::invariant(format!("the expert bank's pool could not return a shrink's blocks: {error}")))?;
            if !stores.any_releasing() {
                self.cache.reconcile_records_releasing(tier);
            }
            tracing::debug!(?holding, released, returned, sync = sync_need.is_some(), "a shrink's granules return to the pool, its empty blocks to the OS");
            Ok((released, returned))
        })
    }

    fn release(&self, stores: &Stores, tier: BankTier, (from, to): (u64, u64), charged: u64, evicted: &[Vec<u32>], begun: Begun) -> Result<BankResized, DomainError> {
        let holding = match tier {
            BankTier::Bank => BankHolding::Experts,
            BankTier::Host => BankHolding::Host,
        };
        let releasing = Instant::now();
        let (released, returned) = self.release_evicted(stores, tier, to, charged, evicted, None)?;
        let times = begun.times(releasing, releasing, Instant::now());
        Ok(BankResized::Shrunk { holding, from, to, released, returned, times })
    }

    /// [`ElasticBank::grow`] to `to` slots, its growth target, on the resize
    /// thread, each slot joining the bank as soon as every group holds it
    /// ([`Self::growing`]). Refused (`BankStep::Deferred`) during
    /// `BankPhase::Loading`.
    pub(super) fn grow(&self, to: u64, bank_ledger: Ledger, mode: GrowthMode, wake: CompletionWake) -> Result<BankStep, DomainError> {
        if !self.is_serving() {
            return Ok(BankStep::Deferred);
        }
        let mut commitment = self.commitment();
        if let TierResize::Broken(reason) = &commitment.resize {
            return Err(DomainError::invariant(reason.clone()));
        }
        if commitment.resizing() {
            return Ok(BankStep::Running);
        }
        let joining = match self.plan.placer() {
            Placer::Tier => Joining::Bank,
            Placer::Bank => Joining::Landed { tier_views: self.plan.mapped_bank },
        };
        let growing = self.growing(&self.stores, (&commitment.slots, to), BankTier::Bank, joining, Some(bank_ledger), mode, &self.resize_thread, wake);
        commitment.resize = TierResize::Growing { growing, backing: false };
        Ok(BankStep::Begun(BankTier::Bank))
    }

    /// [`ElasticBank::advance`]: at a boundary between flights every pass
    /// is submitted, so a retiring in-flight shrink's evicted records return
    /// to the pool here; a completed resize is reported, and a growth finishes
    /// once its resize thread ended it.
    pub(super) fn advance(&self) -> Result<Option<BankResized>, DomainError> {
        let mut commitment = self.commitment();
        if let Some(retiring) = commitment
            .resize
            .take_retiring_if(|r| self.watcher.shared().frontier() >= r.release_at)
        {
            match self.retired(retiring) {
                Ok(shrunk) => commitment.resize = TierResize::Completed(shrunk),
                Err(error) => {
                    commitment.resize = TierResize::Broken(error.to_string());
                    return Err(error);
                }
            }
        }
        if let Some(mut resized) = commitment.resize.take_completed() {
            let drained = self.drain_owed(&self.stores, "expert bank")?;
            if let BankResized::Shrunk { returned, .. } = &mut resized {
                *returned += drained;
            }
            return Ok(Some(resized));
        }
        self.drain_owed(&self.stores, "expert bank")?;
        let TierResize::Growing { growing, .. } = &commitment.resize else {
            return Ok(None);
        };
        match growing.ended(BankHolding::Experts, || self.charged()) {
            None => Ok(None),
            Some(Ok((grown, spent))) => {
                let slots = commitment.slots.load(Ordering::Acquire);
                tracing::info!("the expert bank's growth ended at {slots} slots, {spent}: {grown:?}");
                commitment.rehome_headroom_block = None;
                commitment.rehome_deferred_disk = None;
                commitment.resize = TierResize::Idle;
                Ok(Some(grown))
            }
            Some(Err(reason)) => {
                commitment.resize = TierResize::Broken(reason.clone());
                Err(DomainError::invariant(reason))
            }
        }
    }

    /// `retiring`'s records returned to the pool: its shrink, done.
    fn retired(&self, retiring: Retiring) -> Result<BankResized, DomainError> {
        self.retired_tier(BankTier::Bank, &self.stores, retiring)
    }

    fn retired_tier(&self, tier: BankTier, stores: &Stores, retiring: Retiring) -> Result<BankResized, DomainError> {
        let Retiring { from, to, charged, evicted, begun, .. } = retiring;
        self.release(stores, tier, (from, to), charged, &evicted, begun)
    }

    /// Whether a resize of the bank's records runs, until its advance
    /// finishes it (broken records run none: a resize asked of them fails
    /// with why).
    pub(super) fn resizing(&self) -> bool {
        self.commitment().resizing()
    }

    /// The granule pool of `tier` if it still has shrunk blocks awaiting GPU
    /// fence completion before dropping to the OS/driver (`Pool::releasing`).
    /// Growing while `releasing()` is true would allocate brand-new Metal/VRAM
    /// blocks on top of blocks still wired in `currentAllocatedSize`.
    pub(super) fn pool_releasing(&self, tier: BankTier) -> Option<seismic::Pool> {
        match tier {
            BankTier::Bank => self
                .stores
                .pools
                .iter()
                .find(|(pool, _)| pool.releasing())
                .map(|(pool, _)| pool.clone()),
            BankTier::Host => self.host().and_then(|host| {
                host.stores
                    .pools
                    .iter()
                    .find(|(pool, _)| pool.releasing())
                    .map(|(pool, _)| pool.clone())
            }),
        }
    }

    /// At a submission boundary of the scratch-served chain, funnelled through
    /// the single [`Self::execute_shrink`] state machine (`ShrinkRequest::InFlightChain`).
    pub(crate) fn release_running(&self, chain: ScratchGroup, submitted: Option<usize>, pressure: &dyn Fn() -> Option<RunningPressure>) -> Option<usize> {
        match self.execute_shrink(BankTier::Bank, ShrinkRequest::InFlightChain { chain, submitted, pressure }) {
            Ok(ShrinkOutcome::InFlight(awaits)) => awaits,
            Ok(_) => unreachable!("InFlightChain request always returns ShrinkOutcome::InFlight"),
            Err(_) => None,
        }
    }

    /// Return `freed` bytes of `tier`'s table pool to the OS, what a shrink of
    /// a banked stored table freed (`seismic::Pool::return_freed`): the bytes
    /// returned now.
    pub(super) fn return_freed(&self, tier: BankTier, freed: u64) -> Result<u64, DomainError> {
        let table_pool = self.plan.table_pool();
        let pool = match tier {
            BankTier::Bank => self.stores.pool(table_pool).clone(),
            BankTier::Host => self.host().ok_or_else(|| DomainError::invariant("a host tier's pool without one"))?.stores.pool(table_pool).clone(),
        };
        pool.return_freed(freed).map_err(|error| DomainError::invariant(format!("the {tier:?} pool could not return a shrink's blocks: {error}")))
    }

    /// Synchronously return at least `freed` bytes of `tier`'s table pool to
    /// the OS (`seismic::Pool::return_freed_sync`), for synchronous admission
    /// reclaim of a banked stored table.
    pub(super) fn return_freed_sync(&self, tier: BankTier, freed: u64) -> Result<u64, DomainError> {
        let table_pool = self.plan.table_pool();
        let pool = match tier {
            BankTier::Bank => self.stores.pool(table_pool).clone(),
            BankTier::Host => self.host().ok_or_else(|| DomainError::invariant("a host tier's pool without one"))?.stores.pool(table_pool).clone(),
        };
        pool.return_freed_sync(freed).map_err(|error| DomainError::invariant(format!("the {tier:?} pool could not return a shrink's blocks: {error}")))
    }

    /// [`ElasticBank::running_begun`](crate::domain::ElasticBank::running_begun).
    pub(super) fn take_running_begun(&self) -> Option<RunningBegun> {
        self.commitment().running.take()
    }

    /// Synchronously return up to `need` bytes of already-free whole/vacatable
    /// blocks from `tier`'s records pools to the OS without evicting any
    /// resident bank slots. Requires `steps_idle()` and no active resize or
    /// async block release on `tier`.
    pub(super) fn return_free_blocks(&self, tier: BankTier, need: u64) -> Result<u64, DomainError> {
        if need == 0 || !self.watcher.shared().steps_idle() {
            return Ok(0);
        }
        let (stores, reclaim_lock): (Arc<Stores>, Arc<Mutex<()>>) = match tier {
            BankTier::Bank => {
                if self.resizing() {
                    return Ok(0);
                }
                (self.stores.clone(), self.commitment().reclaim_lock.clone())
            }
            BankTier::Host => {
                if self.host_growing() || self.host_backing() {
                    return Ok(0);
                }
                match self.host() {
                    Some(host) => (host.stores.clone(), host.commitment.reclaim_lock.clone()),
                    None => return Ok(0),
                }
            }
        };
        let _reclaim_lock = reclaim_lock.lock().expect("bank reclaim");
        if stores.any_releasing() {
            return Ok(0);
        }
        let mut returned = self.cache.changes().clone().back(|_| stores.return_empty_blocks());
        if returned < need && (stores.has_free_block() || stores.has_owed()) {
            let _traffic = self.watcher.shared().hold_traffic();
            self.watcher
                .shared()
                .wait_traffic_quiet()
                .map_err(DomainError::invariant)?;
            let more = self
                .cache
                .changes()
                .clone()
                .back(|_| stores.return_freed_sync(need - returned))
                .map_err(|error| {
                    DomainError::invariant(format!(
                        "the {tier:?} pool could not return free blocks: {error}"
                    ))
                })?;
            returned = returned.saturating_add(more);
        }
        if returned > 0 && !stores.any_releasing() {
            self.cache.reconcile_records_releasing(tier);
        }
        Ok(returned)
    }

    /// Synchronously reclaim at least `need` bytes of `tier`'s bank cache back
    /// to the OS, funnelled through the single [`Self::execute_shrink`] state
    /// machine (`ShrinkRequest::SyncReclaim`).
    pub(super) fn reclaim(&self, tier: BankTier, need: u64) -> Result<ReclaimOutcome, ReclaimError> {
        match self.execute_shrink(tier, ShrinkRequest::SyncReclaim { need }) {
            Ok(ShrinkOutcome::Reclaimed(outcome)) => Ok(outcome),
            Ok(_) => unreachable!("SyncReclaim request always returns ShrinkOutcome::Reclaimed"),
            Err(ShrinkError::Reclaim(err)) => Err(err),
            Err(ShrinkError::Domain(err)) => Err(ReclaimError::Invariant(err.to_string())),
        }
    }

    /// The single shrink authority on [`ExpertBank`], handling all three shrink
    /// modes through one [`TierResize`] state machine:
    /// - [`ShrinkRequest::Target`]: idle-boundary target shrink (`follow_cache_targets`).
    /// - [`ShrinkRequest::InFlightChain`]: mid-chain eviction beside a running
    ///   scratch-served prompt group (`StepGraph` / Compiler Invariant #2).
    /// - [`ShrinkRequest::SyncReclaim`]: synchronous admission/relief reclaim
    ///   stopping any in-flight growth, flushing any `RetiringInFlight`,
    ///   holding traffic, evicting down to floor, and returning blocks via
    ///   `return_freed_sync` (preserving Compiler Invariant #1 `steps_idle()`).
    fn execute_shrink(&self, tier: BankTier, request: ShrinkRequest<'_>) -> Result<ShrinkOutcome, ShrinkError> {
        match request {
            ShrinkRequest::Target { cuts, decided, queued } => {
                let candidates = self.candidates(tier, cuts).map_err(ShrinkError::Domain)?;
                let evicting = self.evicting(tier);
                let run = |commitment: &mut Commitment, stores: &Stores, holding: BankHolding| -> Result<BankStep, DomainError> {
                    if let TierResize::Broken(reason) = &commitment.resize {
                        return Err(DomainError::invariant(reason.clone()));
                    }
                    if let TierResize::Rehoming(rehoming) = &commitment.resize {
                        rehoming.stop.store(true, Ordering::Release);
                        self.watcher.shared().events().notify();
                        return Ok(BankStep::Running);
                    }
                    if commitment.resizing() {
                        return Ok(BankStep::Running);
                    }
                    commitment.rehome_headroom_block = None;
                    commitment.rehome_deferred_disk = None;
                    if tier == BankTier::Bank
                        && matches!(self.grow_host_ahead(cuts.1).map_err(DomainError::invariant)?, HostAhead::AwaitsSteps)
                    {
                        return Ok(BankStep::Deferred);
                    }
                    let (from, charged) = (commitment.slots.load(Ordering::Acquire), stores.charged());
                    let Some(Evicted { slots, records, release_at, trip, .. }) =
                        self.watcher.shared().shrink(evicting, candidates, None).map_err(DomainError::invariant)?
                    else {
                        tracing::debug!(?holding, from, "a shrink waits a boundary: the watcher evicts nothing now");
                        return Ok(BankStep::Deferred);
                    };
                    let to = slots as u64;
                    commitment.slots.store(to, Ordering::Release);
                    let begun = Begun { decided, queued, planned: decided.elapsed().saturating_sub(queued), trip };
                    if self.watcher.shared().frontier() >= release_at {
                        commitment.resize = TierResize::Completed(self.release(stores, tier, (from, to), charged, &records, begun)?);
                    } else {
                        // Steps `< release_at` may still hold or resolve these
                        // evicted records (including CPU-site `Records::hold`
                        // reads on `BankTier::Host` and later boundary-parked
                        // GPU batches). Keep their backing slabs alive until
                        // `frontier() >= release_at` in `advance` / `advance_host`.
                        commitment.resize = TierResize::RetiringInFlight(Retiring {
                            from,
                            to,
                            charged,
                            evicted: records,
                            last: 0,
                            after: None,
                            release_at,
                            begun,
                        });
                    }
                    Ok(BankStep::Begun(tier))
                };
                let step = match tier {
                    BankTier::Bank => run(&mut self.commitment(), &self.stores, BankHolding::Experts),
                    BankTier::Host => {
                        let mut host = self.host().ok_or_else(|| ShrinkError::Domain(DomainError::invariant("a host tier shrink without one")))?;
                        let host = &mut *host;
                        run(&mut host.commitment, &host.stores, BankHolding::Host)
                    }
                }
                .map_err(ShrinkError::Domain)?;
                Ok(ShrinkOutcome::Target(step))
            }
            ShrinkRequest::InFlightChain { chain, submitted, pressure } => {
                debug_assert_eq!(tier, BankTier::Bank, "in-flight chain shrink runs on device BankTier::Bank");
                let started = Instant::now();
                // Memory is read outside the commitment's lock.
                let short = {
                    let commitment = self.commitment();
                    matches!(commitment.resize, TierResize::Idle)
                        && commitment.slots.load(Ordering::Acquire) > self.counts.floor()
                };
                let short = short.then(pressure).flatten().filter(|pressure| pressure.bytes > 0);
                let mut commitment = self.commitment();
                if !matches!(commitment.resize, TierResize::RetiringInFlight(_)) {
                    let Some(RunningPressure { bytes }) = short.filter(|_| matches!(commitment.resize, TierResize::Idle)) else {
                        return Ok(ShrinkOutcome::InFlight(None));
                    };
                    let (from, floor) = (commitment.slots.load(Ordering::Acquire), self.counts.floor());
                    let decided = Instant::now();
                    let charge = |at| Ok::<_, std::convert::Infallible>(self.counts.resident_charge(at));
                    let releasing = |b| crate::planning::releasing(from, floor, b, charge).unwrap_or_else(|never| match never {});
                    if let (Some(shallowest), Some(deepest)) = (releasing(0), releasing(bytes)) {
                        let candidates = match self.candidates(BankTier::Bank, (shallowest, deepest)) {
                            Ok(candidates) => candidates,
                            Err(error) => {
                                commitment.resize = TierResize::Broken(format!("a shrink beside a running chain: {error}"));
                                return Ok(ShrinkOutcome::InFlight(None));
                            }
                        };
                        match self.grow_host_ahead(deepest) {
                            Ok(HostAhead::Settled) => {}
                            Ok(HostAhead::AwaitsSteps) => return Ok(ShrinkOutcome::InFlight(None)),
                            Err(reason) => {
                                commitment.resize = TierResize::Broken(reason);
                                return Ok(ShrinkOutcome::InFlight(None));
                            }
                        }
                        let charged = self.charged();
                        match self.watcher.shared().shrink(self.evicting(BankTier::Bank), candidates, Some(chain)) {
                            Ok(Some(Evicted { slots, records, decided: layer, trip, .. })) => {
                                tracing::info!(from, shallowest, deepest, short = bytes, "the expert bank is shrunk beside a running chain");
                                let to = slots as u64;
                                commitment.slots.store(to, Ordering::Release);
                                assert!(
                                    commitment.running.replace(RunningBegun { decided, held: started.elapsed() }).is_none(),
                                    "a running shrink's beginning is taken before the next begins"
                                );
                                // Compiler Invariant #2: wait until every pass of `after` is
                                // submitted before freeing evicted slabs.
                                let after = layer.map(|layer| self.plan.layers()[layer].sublayer().block as usize);
                                let begun = Begun { decided, queued: Duration::ZERO, planned: trip.picked + trip.served, trip };
                                commitment.resize = TierResize::RetiringInFlight(Retiring {
                                    from,
                                    to,
                                    charged,
                                    evicted: records,
                                    last: chain.last(),
                                    after,
                                    release_at: 0,
                                    begun,
                                });
                            }
                            Ok(None) => {}
                            Err(reason) => {
                                commitment.resize = TierResize::Broken(reason);
                                return Ok(ShrinkOutcome::InFlight(None));
                            }
                        }
                    }
                }
                let TierResize::RetiringInFlight(retiring) = &commitment.resize else {
                    return Ok(ShrinkOutcome::InFlight(None));
                };
                if self.watcher.shared().frontier() < retiring.release_at {
                    return Ok(ShrinkOutcome::InFlight(None));
                }
                // Due once every pass of the decided block is submitted, or at once
                // beside a later chain, whose steps resolve none of them.
                let awaits = (retiring.last == chain.last())
                    .then_some(retiring.after)
                    .flatten()
                    .filter(|&block| submitted.is_none_or(|through| through < block));
                if awaits.is_some() {
                    return Ok(ShrinkOutcome::InFlight(awaits));
                }
                let retiring = commitment.resize.take_retiring().expect("a release is due");
                match self.retired(retiring) {
                    Ok(shrunk) => commitment.resize = TierResize::Completed(shrunk),
                    Err(error) => commitment.resize = TierResize::Broken(error.to_string()),
                }
                Ok(ShrinkOutcome::InFlight(None))
            }
            ShrinkRequest::SyncReclaim { need } => {
                if need == 0 {
                    return Ok(ShrinkOutcome::Reclaimed(ReclaimOutcome::AtFloor));
                }
                let holding = match tier {
                    BankTier::Bank => BankHolding::Experts,
                    BankTier::Host => BankHolding::Host,
                };
                let (stores, reclaim_lock): (Arc<Stores>, Arc<Mutex<()>>) = match tier {
                    BankTier::Bank => (self.stores.clone(), self.commitment().reclaim_lock.clone()),
                    BankTier::Host => match self.host() {
                        Some(host) => (host.stores.clone(), host.commitment.reclaim_lock.clone()),
                        None => return Ok(ShrinkOutcome::Reclaimed(ReclaimOutcome::AtFloor)),
                    },
                };

                // Compiler Invariant #1 & #2: synchronous bank reclaim calls
                // `hold_traffic()` + `wait_traffic_quiet()`, which requires
                // `steps_idle()`. If a flight is active on the owner thread,
                // report `Pending` when slots above floor exist so callers wait
                // for the flight boundary instead of falsely treating busy
                // reclaimable cache as `AtFloor` (#620).
                if !self.watcher.shared().steps_idle() {
                    let has_reclaimable = match tier {
                        BankTier::Bank => {
                            self.commitment().slots.load(Ordering::Acquire) > self.counts.floor()
                        }
                        BankTier::Host => self
                            .host()
                            .is_some_and(|h| h.commitment.slots.load(Ordering::Acquire) > 0),
                    };
                    return Ok(ShrinkOutcome::Reclaimed(if has_reclaimable {
                        ReclaimOutcome::Pending
                    } else {
                        ReclaimOutcome::AtFloor
                    }));
                }

                let _reclaim_lock = reclaim_lock.lock().expect("bank reclaim");

                // 1. Transition the tier into `TierResize::Reclaiming`,
                //    stopping any in-flight `Growing` or `Rehoming` and
                //    flushing any `RetiringInFlight` outside the commitment
                //    lock (safe here because `steps_idle()` holds above, so
                //    `frontier() >= retiring.release_at`).
                let _reclaiming = self
                    .begin_reclaiming(tier)
                    .map_err(|reason| ShrinkError::Reclaim(ReclaimError::Invariant(reason)))?;

                // 2. Loop across eviction passes until `total_returned >= need`,
                //    the tier reaches its floor, or nothing further can evict.
                let reclaim_started = Instant::now();
                let mut wait_quiet_ms = 0.0f64;
                let mut shrink_ms = 0.0f64;
                let mut release_ms = 0.0f64;
                let mut wb_retries = 0u32;
                let mut passes = 0u32;
                let mut total_returned = 0u64;
                let mut total_released = 0u64;
                let mut evicted_any = false;
                let mut transiently_unavailable = false;
                let mut _traffic = None;
                let initial_from = match tier {
                    BankTier::Bank => self.commitment().slots.load(Ordering::Acquire),
                    BankTier::Host => self.host().map_or(0, |h| h.commitment.slots.load(Ordering::Acquire)),
                };
                let mut current_from = initial_from;
                let block_bytes = stores.max_block_bytes();
                let charge_fn = self.tier_charge(tier);
                let charge = |at| Ok::<_, std::convert::Infallible>(charge_fn(&self.counts, at));

                while total_returned < need {
                    passes += 1;
                    let deficit = need - total_returned;
                    if _traffic.is_none() {
                        let t_q = Instant::now();
                        _traffic = Some(self.watcher.shared().hold_traffic());
                        self.watcher.shared().wait_traffic_quiet().map_err(|e| ShrinkError::Reclaim(ReclaimError::Invariant(e)))?;
                        wait_quiet_ms += t_q.elapsed().as_secs_f64() * 1000.0;
                    }
                    let flushed = self
                        .cache
                        .changes()
                        .clone()
                        .back(|_| stores.return_freed_sync(deficit))
                        .map_err(|error| ShrinkError::Reclaim(ReclaimError::Invariant(error.to_string())))?;
                    total_returned = total_returned.saturating_add(flushed);
                    if total_returned >= need {
                        break;
                    }
                    let deficit = need - total_returned;

                    let (from, floor) = match tier {
                        BankTier::Bank => (self.commitment().slots.load(Ordering::Acquire), self.floor(tier)),
                        BankTier::Host => (self.host().map_or(0, |h| h.commitment.slots.load(Ordering::Acquire)), self.floor(tier)),
                    };
                    current_from = from;
                    if from <= floor {
                        break;
                    }

                    let evict_bytes = if !evicted_any {
                        let already_free = stores.free_bytes();
                        let target_blocks = deficit.div_ceil(block_bytes).saturating_mul(block_bytes);
                        match target_blocks.saturating_sub(already_free) {
                            0 => deficit,
                            bytes => bytes,
                        }
                    } else {
                        block_bytes.max(deficit)
                    };

                    let shallowest = crate::planning::releasing(from, floor, 0, charge).unwrap_or_else(|never| match never {});
                    let deepest = crate::planning::releasing(from, floor, evict_bytes, charge).unwrap_or_else(|never| match never {});
                    let (Some(shallowest), Some(deepest)) = (shallowest, deepest) else {
                        break;
                    };

                    if tier == BankTier::Bank
                        && matches!(
                            self.grow_host_ahead(deepest)
                                .map_err(|reason| ShrinkError::Reclaim(ReclaimError::Invariant(reason)))?,
                            HostAhead::AwaitsSteps
                        )
                    {
                        transiently_unavailable = true;
                        break;
                    }
                    let evicting = self.evicting(tier);
                    let charged = stores.charged();
                    let Evicted { slots, records, .. } = match sync_reclaim_evict_step(
                        self.watcher.shared(),
                        evicting,
                        || {
                            self.candidates(tier, (shallowest, deepest))
                                .map_err(|error| error.to_string())
                        },
                        SYNC_RECLAIM_UNAVAILABLE_RETRIES,
                        SYNC_RECLAIM_UNAVAILABLE_WAIT_STEP,
                        &mut wb_retries,
                        &mut wait_quiet_ms,
                        &mut shrink_ms,
                    )
                    .map_err(|e| ShrinkError::Reclaim(ReclaimError::Invariant(e)))?
                    {
                        SyncEvictStep::Evicted(evicted) => evicted,
                        SyncEvictStep::Pending => {
                            transiently_unavailable = true;
                            break;
                        }
                        SyncEvictStep::AtFloor => break,
                    };

                    let to = slots as u64;
                    if to >= from {
                        break;
                    }
                    match tier {
                        BankTier::Bank => self.commitment().slots.store(to, Ordering::Release),
                        BankTier::Host => {
                            if let Some(host) = self.host() {
                                host.commitment.slots.store(to, Ordering::Release);
                            }
                        }
                    }
                    let t_r = Instant::now();
                    let (released, returned) = self
                        .release_evicted(&stores, tier, to, charged, &records, Some(deficit))
                        .map_err(|error| ShrinkError::Reclaim(ReclaimError::Invariant(error.to_string())))?;
                    release_ms += t_r.elapsed().as_secs_f64() * 1000.0;
                    evicted_any = true;
                    current_from = to;
                    total_released = total_released.saturating_add(released);
                    total_returned = total_returned.saturating_add(returned);
                }

                if evicted_any {
                    let total_ms = reclaim_started.elapsed().as_secs_f64() * 1000.0;
                    tracing::info!(
                        ?holding,
                        from = initial_from,
                        to = current_from,
                        need,
                        released = total_released,
                        returned = total_returned,
                        passes,
                        wb_retries,
                        wait_quiet_ms = format_args!("{wait_quiet_ms:.1}"),
                        shrink_ms = format_args!("{shrink_ms:.1}"),
                        release_ms = format_args!("{release_ms:.1}"),
                        total_ms = format_args!("{total_ms:.1}"),
                        "expert bank reclaimed synchronously for admission"
                    );
                }
                let outcome = if total_returned > 0 {
                    ReclaimOutcome::Reclaimed(total_returned)
                } else if transiently_unavailable || stores.any_releasing() {
                    ReclaimOutcome::Pending
                } else {
                    ReclaimOutcome::AtFloor
                };
                Ok(ShrinkOutcome::Reclaimed(outcome))
            }
        }
    }
}

/// Bounded retry budget for transient [`crate::experts::watcher::ShrinkOutcome::Unavailable`]
/// (e.g. off-thread warming/DMA completion or retiring transport hit-pin/lease)
/// during synchronous bank reclaim (`ShrinkRequest::SyncReclaim`). Event-driven
/// via `Events::wait_at_most` so cleared pins wake immediately while held pins
/// never busy-spin or block unboundedly.
pub(in crate::experts) const SYNC_RECLAIM_UNAVAILABLE_RETRIES: u32 = 16;
pub(in crate::experts) const SYNC_RECLAIM_UNAVAILABLE_WAIT_STEP: Duration = Duration::from_millis(5);

/// Outcome of one synchronous eviction step inside [`ShrinkRequest::SyncReclaim`].
pub(in crate::experts) enum SyncEvictStep {
    Evicted(Evicted),
    /// Transiently blocked past the bounded retry window (or a step began
    /// concurrently): caller must report `ReclaimOutcome::Pending` when zero
    /// bytes were returned, never `AtFloor` (#620).
    Pending,
    /// Permanently at floor (e.g. only quarantined slots remain above floor).
    AtFloor,
}

impl std::fmt::Debug for SyncEvictStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Evicted(evicted) => f.debug_struct("Evicted").field("slots", &evicted.slots).finish(),
            Self::Pending => f.write_str("Pending"),
            Self::AtFloor => f.write_str("AtFloor"),
        }
    }
}

/// Drive `shared.shrink_outcome(evicting, ...)` through queued write-backs
/// (`WritingBack`) and bounded event-driven retries over transient pins
/// (`Unavailable`), returning [`SyncEvictStep::AtFloor`] immediately when
/// permanently blocked so callers never busy-spin or misclassify transient
/// unavailability as `AtFloor` (#620).
#[allow(clippy::too_many_arguments)]
pub(in crate::experts) fn sync_reclaim_evict_step(
    shared: &crate::experts::watcher::Shared,
    evicting: Evicting,
    mut make_candidates: impl FnMut() -> Result<Candidates, String>,
    max_unavailable_retries: u32,
    unavailable_wait_step: Duration,
    wb_retries: &mut u32,
    wait_quiet_ms: &mut f64,
    shrink_ms: &mut f64,
) -> Result<SyncEvictStep, String> {
    let mut unavailable_retries = 0u32;
    loop {
        let candidates = make_candidates()?;
        let t_s = Instant::now();
        let outcome = shared.shrink_outcome(evicting, candidates, None)?;
        *shrink_ms += t_s.elapsed().as_secs_f64() * 1000.0;
        match outcome {
            crate::experts::watcher::ShrinkOutcome::Evicted(evicted) => return Ok(SyncEvictStep::Evicted(evicted)),
            crate::experts::watcher::ShrinkOutcome::WritingBack => {
                *wb_retries += 1;
                let t_q = Instant::now();
                shared.wait_traffic_quiet()?;
                *wait_quiet_ms += t_q.elapsed().as_secs_f64() * 1000.0;
            }
            crate::experts::watcher::ShrinkOutcome::Unavailable => {
                if unavailable_retries >= max_unavailable_retries || !shared.steps_idle() {
                    return Ok(SyncEvictStep::Pending);
                }
                unavailable_retries += 1;
                let t_q = Instant::now();
                let seen = shared.events().seen();
                if !shared.traffic_quiet() {
                    if !shared.steps_idle() {
                        return Ok(SyncEvictStep::Pending);
                    }
                    shared.wait_traffic_quiet()?;
                } else {
                    shared.events().wait_at_most(seen, unavailable_wait_step);
                }
                *wait_quiet_ms += t_q.elapsed().as_secs_f64() * 1000.0;
            }
            crate::experts::watcher::ShrinkOutcome::AtFloor => return Ok(SyncEvictStep::AtFloor),
        }
    }
}

enum ShrinkOutcome {
    Target(BankStep),
    InFlight(Option<usize>),
    Reclaimed(ReclaimOutcome),
}

enum ShrinkError {
    Domain(DomainError),
    Reclaim(ReclaimError),
}

/// Synchronous [`CacheReclaimer`] for one tier of an [`ExpertBank`], holding
/// only a weak reference so it never extends the bank's lifetime.
pub(super) struct BankReclaimer {
    bank: Weak<ExpertBank>,
    tier: BankTier,
}

impl BankReclaimer {
    pub(super) fn new(bank: &Arc<ExpertBank>, tier: BankTier) -> Arc<Self> {
        Arc::new(Self { bank: Arc::downgrade(bank), tier })
    }
}

impl CacheReclaimer for BankReclaimer {
    fn reclaim(&self, need: u64, boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
        if boundary == ReliefBoundary::InFlight {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let Some(bank) = self.bank.upgrade() else {
            return Ok(ReclaimOutcome::AtFloor);
        };
        bank.reclaim(self.tier, need)
    }
}

/// Quiet pause duration between an allocation-adjacent `PressureLevel::Critical`
/// tick and a zero-allocation-in-flight confirmation sample on unwired UMA
/// during background `GrowthMode::Serving`. Strictly exceeds Linux
/// `PsiTracker`'s `PSI_MIN_DELTA` (10 ms) and gives a clean self-scoped
/// `[s_before, s_after]` wall window for measuring cumulative `PsiStallUs`
/// deltas with zero allocation in flight.
const HOST_STALL_QUIET_PROBE: Duration = Duration::from_millis(25);

/// One live observation consumed by [`check_host_stall_guard`].
#[derive(Clone, Copy, Debug)]
struct HostGuardSample {
    headroom: u64,
    free_beyond_target: i64,
    pressure: Option<seismic::PressureLevel>,
    psi_stall_us: Option<seismic::PsiStallUs>,
    at: Instant,
}

/// Outcome of the host-backed per-OS-block growth guard (shared by both
/// unwired-UMA `device_bank_guard` and pinned `host_guard`), separating
/// capacity safety (`headroom < delta`) from sustained host stall confirmation
/// while zero allocation is in flight (#822).
#[derive(Clone, Copy, Debug, PartialEq)]
enum HostGuardDecision {
    /// Admissible capacity fits and the host is not in a sustained stall.
    Admit,
    /// Capacity (`headroom < delta`) refused allocation: stop immediately with 0 overshoot.
    CapacityRefused { headroom: u64 },
    /// Sustained `full >= 0.5%` (or fallback `Critical`) persisted with zero allocation in flight.
    SustainedStall {
        quiet_elapsed: Duration,
        headroom: u64,
        delta_full_us: Option<u64>,
        quiet_full_pct: Option<f64>,
    },
    /// Growth was preempted (`stopping` set) while probing a stall.
    Preempted,
}

/// Evaluate one host-backed per-block growth guard step (shared by unwired-UMA
/// `device_bank_guard` and pinned `host_guard`):
/// - Capacity refusal (`headroom < delta`, enforcing OS working-set / compaction
///   reserves, `unit`, `planned_prefill`, `newly_evicted` swap growth,
///   `competing_unbacked`, `live_grant` / `device_headroom`, `cap`, and
///   `user_cap`) always stops immediately with 0 overshoot.
/// - When capacity fits (`headroom >= delta`) and `pressure != Critical`, admits immediately.
/// - When `pressure == Critical` and raw `psi_stall_us` counters are absent (e.g.
///   Windows or macOS where `Critical` signals a real low-memory notification or
///   commit exhaustion rather than a Linux PSI compaction tick), retreats immediately
///   with zero quiet-probe delay in both `Startup` and `Serving`.
/// - When `pressure == Critical` on Linux PSI (`psi_stall_us.is_some()`):
///   - In `GrowthMode::Startup` (one-time load settlement with zero user requests
///     active), when `free_beyond_target >= delta` (genuinely free non-cache RAM
///     covers the next block), transient Linux high-order compaction bursts on
///     fragmented hosts must not abort startup with tens of GiB free, so admit
///     immediately. When `free_beyond_target < delta` (the next block relies on
///     file-cache or ZFS ARC eviction), run the quiet probe below so slow
///     reclaimers (`kswapd` / `arc_reap_zthr`) can drain and sustained stalls
///     retreat cleanly instead of driving straight into OOM.
///   - In `GrowthMode::Serving`, pause with ZERO allocation in flight for
///     `HOST_STALL_QUIET_PROBE` (25 ms) and re-sample both capacity and raw
///     `PsiStallUs`: any capacity drop stops immediately (`CapacityRefused`), a
///     confirmed `quiet_full_pct >= 0.5%` (or lost/reset counter) retreats
///     immediately (`SustainedStall`) to protect active request latency and host
///     responsiveness, and a cleared self-induced tick admits immediately.
fn check_host_stall_guard<T>(
    delta: u64,
    mode: GrowthMode,
    mut sample_fn: impl FnMut() -> (HostGuardSample, T),
    mut wait_quiet: impl FnMut(Duration) -> bool,
) -> (HostGuardDecision, T) {
    let (prev_obs, last_ctx) = sample_fn();
    if prev_obs.headroom < delta {
        return (
            HostGuardDecision::CapacityRefused {
                headroom: prev_obs.headroom,
            },
            last_ctx,
        );
    }
    if prev_obs.pressure != Some(seismic::PressureLevel::Critical) {
        return (HostGuardDecision::Admit, last_ctx);
    }
    if prev_obs.psi_stall_us.is_none() {
        return (
            HostGuardDecision::SustainedStall {
                quiet_elapsed: Duration::ZERO,
                headroom: prev_obs.headroom,
                delta_full_us: None,
                quiet_full_pct: None,
            },
            last_ctx,
        );
    }
    let admitted_under_stall = match mode {
        GrowthMode::AheadOfShrink => true,
        GrowthMode::Startup => prev_obs.free_beyond_target >= i64::try_from(delta).unwrap_or(i64::MAX),
        GrowthMode::Serving => false,
    };
    if admitted_under_stall {
        return (HostGuardDecision::Admit, last_ctx);
    }
    if !wait_quiet(HOST_STALL_QUIET_PROBE) {
        return (HostGuardDecision::Preempted, last_ctx);
    }
    let (obs, last_ctx) = sample_fn();
    if obs.headroom < delta {
        return (
            HostGuardDecision::CapacityRefused {
                headroom: obs.headroom,
            },
            last_ctx,
        );
    }
    let dt = obs
        .at
        .saturating_duration_since(prev_obs.at)
        .max(HOST_STALL_QUIET_PROBE);
    let quiet_stall = obs
        .psi_stall_us
        .zip(prev_obs.psi_stall_us)
        .and_then(|(after, before)| after.delta_full_us_since(before))
        .map(|delta_full_us| {
            let quiet_full_pct = 100.0 * (delta_full_us as f64) / (dt.as_secs_f64() * 1e6);
            (delta_full_us, quiet_full_pct)
        });
    let still_critical = match quiet_stall {
        Some((_, quiet_full_pct)) => quiet_full_pct >= seismic::PSI_FULL_CRITICAL_PCT,
        None => true,
    };
    if !still_critical {
        return (HostGuardDecision::Admit, last_ctx);
    }
    (
        HostGuardDecision::SustainedStall {
            quiet_elapsed: HOST_STALL_QUIET_PROBE,
            headroom: obs.headroom,
            delta_full_us: quiet_stall.map(|(d, _)| d),
            quiet_full_pct: quiet_stall.map(|(_, p)| p),
        },
        last_ctx,
    )
}

/// Effective WDDM discrete VRAM growth headroom, bounded by both live DXGI
/// local headroom and live Windows host virtual-commit headroom (preserving
/// `prefill_commit_reserve`, i.e. both host and VRAM prefill reserves since
/// WDDM backs every `cuMemAlloc` 1:1 in Windows virtual commit charge).
fn wddm_local_commit_bounded_headroom(
    vram_headroom: u64,
    host_commit_headroom: Option<u64>,
    prefill_commit_reserve: u64,
) -> u64 {
    match host_commit_headroom {
        Some(commit) => vram_headroom.min(commit.saturating_sub(prefill_commit_reserve)),
        None => vram_headroom,
    }
}

#[cfg(test)]
mod rise_gate_tests {
    use super::RiseGate;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// Under a tight background `hold_background` loop (modelling consecutive
    /// `grow_by_slots` iterations), a `hold_priority` caller (`hold_rises`)
    /// acquires `rises` on the very next release and is never starved.
    #[test]
    fn priority_caller_acquires_on_very_next_release() {
        const ROUNDS: usize = 16;
        let gate = Arc::new(RiseGate::new());
        let rises = Arc::new(Mutex::new(()));
        let stop = Arc::new(AtomicBool::new(false));
        let entered_round = Arc::new(AtomicUsize::new(0));
        let completed_slots = Arc::new(AtomicUsize::new(0));
        let hold_until_waiter = Arc::new(AtomicBool::new(true));

        let bg = {
            let (gate, rises, stop, entered_round, completed_slots, hold_until_waiter) = (
                gate.clone(),
                rises.clone(),
                stop.clone(),
                entered_round.clone(),
                completed_slots.clone(),
                hold_until_waiter.clone(),
            );
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let _guard = gate.hold_background(&rises);
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let slot = completed_slots.fetch_add(1, Ordering::AcqRel) + 1;
                    if hold_until_waiter.swap(false, Ordering::AcqRel) {
                        entered_round.store(slot, Ordering::Release);
                        // Hold `rises` until the priority caller has registered
                        // itself as a waiter, then drop and immediately loop to
                        // try to re-acquire `rises` without yielding.
                        while gate.priority_waiters() == 0 && !stop.load(Ordering::Acquire) {
                            std::thread::yield_now();
                        }
                    }
                }
            })
        };

        for expected_slot in 1..=ROUNDS {
            while entered_round.load(Ordering::Acquire) < expected_slot {
                std::thread::yield_now();
            }
            let _priority = gate.hold_priority(&rises);
            let seen = completed_slots.load(Ordering::Acquire);
            assert_eq!(
                seen, expected_slot,
                "priority caller was starved: expected acquisition right after slot {expected_slot}, saw {seen}"
            );
            if expected_slot < ROUNDS {
                hold_until_waiter.store(true, Ordering::Release);
            } else {
                stop.store(true, Ordering::Release);
            }
        }

        bg.join().expect("background thread finished cleanly");
        assert_eq!(gate.priority_waiters(), 0);
    }

    /// Reproduces `79bbf8` on a 64 GiB Linux container with `cuMemHostAlloc`
    /// growth approaching the `clean_cache` / `guarantee` floor:
    /// `Estimate::live_pinned_headroom` (the single owner replacing ad-hoc
    /// `host_supply_covers`) never counts swap-backed `cold_reclaimable`,
    /// retains clean file cache even in a shared cgroup without PSI (#418),
    /// always preserves the machine's OS/container clean-page-cache reserve
    /// (`pinned_reserve` = `reclaim_band + unit`) plus `guarantee` (others'
    /// rise), and stops per-slot growth cleanly before clean page cache can be
    /// driven to 0 bytes.
    #[test]
    fn live_pinned_headroom_stops_growth_before_draining_clean_cache_or_guarantee() {
        use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
        use crate::memory::supply::Reading;
        use std::num::NonZeroU64;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 64 * GIB;
        const CGROUP_FLOOR: u64 = 2 * GIB; // swap-enabled 64 GiB Linux cgroup oom_floor
        const RECLAIM_BAND: u64 = 64 * MIB; // Linux 64 GiB zone (high - low)
        const SLOT: u64 = 384 * MIB;
        const PINNED_OS_REMAINING: u64 = 8 * GIB - CGROUP_FLOOR; // 6 GiB remaining -> 8 GiB total
        const RESERVE: u64 = PINNED_OS_REMAINING + RECLAIM_BAND + SLOT;

        let t0 = Instant::now();
        let sample_with = |at: Instant, free_beyond_target: i64, clean_cache: u64, cold_reclaimable: u64, monitored: bool| {
            seismic::HostSample {
                at,
                page_bytes: 4096,
                total: TOTAL,
                supply: seismic::Supply { free_beyond_target, clean_cache, cold_reclaimable },
                reclaim_band: RECLAIM_BAND,
                counted: seismic::Counted { at, lag: Duration::ZERO },
                cold: seismic::ColdPages { machine: cold_reclaimable, own: None },
                evicted_anon: 0,
                swap_used: 0,
                own_reclaimed: None,
                wired: None,
                harm: monitored.then_some(seismic::Harm { machine: 0, own: 0 }),
                pressure: monitored.then_some(seismic::PressureLevel::Normal),
                psi_stall_us: None,
                lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
                applied_floor: CGROUP_FLOOR,
                user_reserve: 0,
                user_cap: None,
                commit_headroom: None,
            }
        };

        let scope = Ledgers::new();
        let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let _pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT).unwrap());

        // Initial 64 GiB Linux container reading: 10 GiB free, 4 GiB clean cache,
        // 16 GiB swap-backed cold_reclaimable (must never be counted for pinned).
        let s0 = sample_with(t0, (10 * GIB) as i64, 4 * GIB, 16 * GIB, true);
        ledger.read(ledger.sampled(t0), Reading::host(&s0));
        let est = ledger.estimate();
        assert_eq!(est.pinned_reserve(), RESERVE);
        assert_eq!(est.guarantee(), 0);
        // Immediate supply = 10 + 4 = 14 GiB; minus RESERVE (448 MiB).
        assert_eq!(est.pinned_room(), 14 * GIB - RESERVE);
        assert_eq!(est.pinned_import_room(), 14 * GIB - RESERVE);
        assert_eq!(est.live_pinned_headroom(&s0), 14 * GIB - RESERVE, "live_pinned_headroom agrees with pinned_import_room");

        // Simulate cuMemHostAlloc growing slot-by-slot until only RESERVE clean
        // page cache remains (free_beyond_target = 0, clean_cache = RESERVE,
        // cold_reclaimable = 16 GiB). Growth MUST stop with the reserve intact.
        let at_floor = sample_with(t0 + Duration::from_secs(1), 0, RESERVE, 16 * GIB, true);
        assert_eq!(
            est.live_pinned_headroom(&at_floor),
            0,
            "growth must stop at the derived clean-cache reserve even with 16 GiB swap"
        );

        // One slot above the reserve fits; one byte below does not.
        let one_slot_above = sample_with(t0 + Duration::from_secs(1), 0, RESERVE + SLOT, 0, true);
        assert_eq!(est.live_pinned_headroom(&one_slot_above), SLOT);
        let one_byte_short = sample_with(t0 + Duration::from_secs(1), 0, RESERVE + SLOT - 1, 16 * GIB, true);
        assert!(est.live_pinned_headroom(&one_byte_short) < SLOT);

        // Shared cgroup without PSI (`harm: None, pressure: None`, #418):
        // retains clean_cache supply while still preserving `RESERVE` and
        // excluding swap-backed `cold_reclaimable`.
        let shared_no_psi = sample_with(t0 + Duration::from_secs(1), (RESERVE + SLOT) as i64, 8 * GIB, 16 * GIB, false);
        assert_eq!(est.live_pinned_headroom(&shared_no_psi), SLOT + 8 * GIB);
        let shared_cache_only = sample_with(t0 + Duration::from_secs(1), 0, 8 * GIB, 16 * GIB, false);
        assert_eq!(est.live_pinned_headroom(&shared_cache_only), 8 * GIB - RESERVE);

        // Negative free_beyond_target (cgroup/OS dipped below watermark) offsets clean_cache.
        let dipped = sample_with(t0 + Duration::from_secs(1), -(512 * MIB as i64), RESERVE + 512 * MIB, 0, true);
        assert_eq!(est.live_pinned_headroom(&dipped), 0);

        // Others' rise sets `guarantee` > 0 on the HostRam ledger: live_pinned_headroom
        // must preserve BOTH the derived OS reserve AND `guarantee`.
        let t1 = t0 + Duration::from_secs(2);
        let s1 = sample_with(t1, (9 * GIB) as i64, 4 * GIB, 16 * GIB, true); // others rose by 1 GiB
        ledger.read(ledger.sampled(t1), Reading::host(&s1));
        let est1 = ledger.estimate();
        assert_eq!(est1.guarantee(), GIB);
        // Immediate supply = 9 + 4 = 13 GiB; minus RESERVE minus 1 GiB guarantee.
        assert_eq!(est1.pinned_import_room(), 12 * GIB - RESERVE);
        assert_eq!(est1.live_pinned_headroom(&s1), 12 * GIB - RESERVE);
        let with_guarantee_tight = sample_with(t1, 0, RESERVE + GIB + SLOT - 1, 0, true);
        assert!(
            est1.live_pinned_headroom(&with_guarantee_tight) < SLOT,
            "guarantee ({} B) + reserve ({RESERVE} B) must both be preserved",
            est1.guarantee()
        );
    }

    /// Issue #383 per-block live guard for wired Apple Silicon Metal bank
    /// growth: stops growth immediately under `Warn`/`Critical` pressure,
    /// subtracts mid-growth OS compression/swap-out savings (`evicted_anon`),
    /// and respects both immediate host headroom and the live wired ceiling,
    /// while admitting full growth on a clean unpressured Mac.
    #[test]
    fn live_wired_bank_headroom_stops_growth_on_pressure_compression_or_wired_ceiling() {
        use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
        use crate::memory::supply::Reading;
        use std::num::NonZeroU64;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 64 * GIB;
        const WORKING_SET: u64 = 48 * GIB;
        const RECLAIM_BAND: u64 = 512 * MIB;
        const SLOT: u64 = 256 * MIB;
        const RESERVE: u64 = RECLAIM_BAND + SLOT;

        let t0 = Instant::now();
        let sample_at = |at: Instant,
                         free: i64,
                         cold: u64,
                         evicted_anon: u64,
                         wire_count: u64,
                         pressure: seismic::PressureLevel| seismic::HostSample {
            at,
            page_bytes: 16_384,
            total: TOTAL,
            supply: seismic::Supply {
                free_beyond_target: free,
                clean_cache: 0,
                cold_reclaimable: cold,
            },
            reclaim_band: RECLAIM_BAND,
            counted: seismic::Counted { at, lag: Duration::from_secs(1) },
            cold: seismic::ColdPages { machine: cold, own: None },
            evicted_anon,
            swap_used: evicted_anon,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: Some(seismic::WiredFigures {
                limit: seismic::WiredLimit::OsDefault,
                wire_count,
                at,
            }),
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(pressure),
            psi_stall_us: Some(seismic::PsiStallUs {
                machine_full_us: Some(10_000),
                cgroup_full_us: None,
            }),
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        let ledgers = Ledgers::scripted(move || t0);
        let ledger = ledgers.ledger(
            seismic::StoreIdentity::HostRam,
            Arc::new(LoadShape { stores: Vec::new() }),
        );
        let pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT).unwrap());
        let s0 = sample_at(t0, (20 * GIB) as i64, 0, 0, 20 * GIB, seismic::PressureLevel::Normal);
        ledger.read(ledger.sampled(t0), Reading::unified(&s0, WORKING_SET));
        let t1 = t0 + Duration::from_secs(1);
        let s1 = sample_at(t1, (20 * GIB) as i64, 0, 0, 20 * GIB, seismic::PressureLevel::Normal);
        ledger.read(ledger.sampled(t1), Reading::unified(&s1, WORKING_SET));
        let est = ledger.estimate();

        // 1. Clean unpressured Mac: full immediate headroom (20 GiB - RESERVE) admitted,
        //    and reconciled in-RAM `cold_reclaimable` is also admitted up to the live wired ceiling (#614).
        assert_eq!(est.live_wired_bank_headroom(&s1, 0), 20 * GIB - RESERVE);
        let with_cold = sample_at(t1, (10 * GIB) as i64, 12 * GIB, 0, 20 * GIB, seismic::PressureLevel::Normal);
        assert_eq!(est.live_wired_bank_headroom(&with_cold, 0), 22 * GIB - RESERVE);

        // 2. macOS Warn or Critical pressure immediately vetoes optional wired growth (even with cold pages).
        let warn = sample_at(t1, (10 * GIB) as i64, 12 * GIB, 0, 20 * GIB, seismic::PressureLevel::Warn);
        assert_eq!(est.live_wired_bank_headroom(&warn, 0), 0);
        let crit = sample_at(t1, (10 * GIB) as i64, 12 * GIB, 0, 20 * GIB, seismic::PressureLevel::Critical);
        assert_eq!(est.live_wired_bank_headroom(&crit, 0), 0);

        // 3. Mid-growth unbacked XNU compression/swap refill (`free` sits at 2 GiB, `cold == 0`,
        //    `evicted_anon` grew +2 GiB since reading): newly_evicted cancels the phantom refill -> 0.
        let compressed = sample_at(t1, (2 * GIB) as i64, 0, 2 * GIB, 22 * GIB, seismic::PressureLevel::Normal);
        assert_eq!(est.live_wired_bank_headroom(&compressed, 0), 0);

        // 4. Approaching live wired ceiling (`wire_count` within RESERVE + SLOT of WORKING_SET):
        //    wired ceiling bounds headroom cleanly to `SLOT`.
        let near_wired = sample_at(
            t1,
            (20 * GIB) as i64,
            0,
            0,
            WORKING_SET - RECLAIM_BAND - 2 * SLOT,
            seismic::PressureLevel::Normal,
        );
        assert_eq!(est.live_wired_bank_headroom(&near_wired, 0), SLOT);

        // 5. Mid-growth `live_allocated` delta inside macOS's 1 s `host_statistics64`
        //    cache window opens `Boundary::step` (`admits_growth() == false`), which
        //    gates starting a *new* growth (`grow_room`), but MUST NOT self-abort
        //    this already-running multi-slot growth with `0 bytes` headroom.
        ledger
            .change(|_| pool.blocks.take(&pool.blocks.change(), SLOT, seismic::memory::Wiring::Wired))
            .expect("slot backing fits");
        let t_mid = t1 + Duration::from_millis(100);
        let mut s_mid = sample_at(
            t_mid,
            (20 * GIB - SLOT) as i64,
            0,
            0,
            20 * GIB + SLOT,
            seismic::PressureLevel::Normal,
        );
        // Stale 1 s `host_statistics64` window: `counted.at` stays at `t1`.
        s_mid.counted.at = t1;
        ledger.read(ledger.sampled(t_mid), Reading::unified(&s_mid, WORKING_SET));
        let est_mid = ledger.estimate();
        // Between-growth gate is closed while the step is open...
        assert_eq!(est_mid.grow_room(), SLOT, "open step must still gate starting a new growth at current holdings");
        // ...but the in-progress per-slot guard still admits safe headroom.
        assert_eq!(
            est_mid.live_wired_bank_headroom(&s_mid, 0),
            20 * GIB - SLOT - RESERVE,
            "in-progress multi-slot growth must not self-abort on its own open Boundary::step"
        );
        // Genuine pressure and compression guards remain enforced during the open step.
        let mut warn_mid = s_mid.clone();
        warn_mid.pressure = Some(seismic::PressureLevel::Warn);
        assert_eq!(est_mid.live_wired_bank_headroom(&warn_mid, 0), 0);
        ledger.change(|_| pool.blocks.freed(&pool.blocks.change(), SLOT, seismic::memory::Wiring::Wired));
        drop(pool);
    }

    #[test]
    fn tier_resize_state_machine_transitions() {
        use super::{BankHolding, BankResized, TierResize};
        let mut state = TierResize::Idle;
        assert!(state.take_completed().is_none());
        assert!(state.take_retiring().is_none());

        // Idle -> Reclaiming -> Idle
        let preempt = state.enter_reclaiming().expect("idle enters reclaiming");
        assert!(preempt.growing.is_none() && preempt.retiring.is_none());
        assert!(matches!(state, TierResize::Reclaiming { pending_report: None }));
        state.finish_reclaiming();
        assert!(matches!(state, TierResize::Idle));

        // Completed(report) -> Reclaiming(Some(report)) -> Completed(report) -> Idle
        let report = BankResized::Stopped {
            holding: BankHolding::Experts,
            at: 2,
            preempted: true,
        };
        state = TierResize::Completed(report);
        let preempt = state.enter_reclaiming().expect("completed enters reclaiming");
        assert!(preempt.growing.is_none() && preempt.retiring.is_none());
        assert!(matches!(state, TierResize::Reclaiming { pending_report: Some(_) }));
        state.finish_reclaiming();
        assert!(matches!(
            state.take_completed(),
            Some(BankResized::Stopped { holding: BankHolding::Experts, at: 2, preempted: true })
        ));
        assert!(matches!(state, TierResize::Idle));

        // Reclaiming overwrites pending_report via set_reclaim_report -> Completed -> Idle
        let _ = state.enter_reclaiming().expect("idle enters reclaiming");
        state.set_reclaim_report(BankResized::Stopped {
            holding: BankHolding::Host,
            at: 4,
            preempted: true,
        });
        state.finish_reclaiming();
        assert!(matches!(
            state.take_completed(),
            Some(BankResized::Stopped { holding: BankHolding::Host, at: 4, preempted: true })
        ));

        // Broken is absorbing: enter_reclaiming fails and finish_reclaiming preserves Broken.
        state = TierResize::Broken("test fault".to_owned());
        assert_eq!(state.enter_reclaiming().err().as_deref(), Some("test fault"));
        state.finish_reclaiming();
        assert!(matches!(state, TierResize::Broken(ref msg) if msg == "test fault"));
    }

    #[test]
    fn wddm_local_commit_guard_caps_only_when_hard_commit_tight() {
        use super::wddm_local_commit_bounded_headroom;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Non-Windows (`None`) leaves VRAM headroom untouched.
        assert_eq!(wddm_local_commit_bounded_headroom(20 * GIB, None, 337 * MIB), 20 * GIB);

        // Expandable Windows pagefile (`commit_headroom = 80 GiB >> 20 GiB VRAM`):
        // VRAM headroom binds cleanly with zero loss.
        assert_eq!(
            wddm_local_commit_bounded_headroom(20 * GIB, Some(80 * GIB), 337 * MIB),
            20 * GIB
        );

        // Hard/fixed/disabled Windows pagefile (`commit_headroom = 4 GiB`):
        // stops elastic WDDM `cuMemAlloc` before consuming `prefill_host_reserve`
        // or pushing `HostRam` into `FloorShort`.
        assert_eq!(
            wddm_local_commit_bounded_headroom(20 * GIB, Some(4 * GIB), 337 * MIB),
            4 * GIB - 337 * MIB
        );

        // Commit headroom at or below `prefill_host_reserve` stops immediately at 0.
        assert_eq!(
            wddm_local_commit_bounded_headroom(20 * GIB, Some(200 * MIB), 337 * MIB),
            0
        );
    }

    #[test]
    fn unwired_uma_guard_separates_transient_self_stall_from_sustained_stall_and_capacity() {
        use super::{
            check_host_stall_guard, GrowthMode, HostGuardSample, HostGuardDecision,
            HOST_STALL_QUIET_PROBE,
        };
        use seismic::{PressureLevel, PsiStallUs};
        use std::collections::VecDeque;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const DELTA: u64 = 256 * MIB;
        const AMPLE: u64 = 48 * 1024 * MIB;
        let t0 = Instant::now();
        let obs = |headroom: u64, pressure: Option<PressureLevel>| HostGuardSample {
            headroom,
            free_beyond_target: AMPLE as i64,
            pressure,
            psi_stall_us: None,
            at: t0,
        };

        // 1. Transient self-induced `Critical` tick during allocation that clears
        //    on the quiet re-sample -> growth CONTINUES (`Admit`) in `Serving`
        //    (after 1 quiet probe) and immediately in `Startup` (0 waits while
        //    capacity holds).
        for (mode, expected_waits) in [
            (GrowthMode::Serving, vec![HOST_STALL_QUIET_PROBE]),
            (GrowthMode::Startup, vec![]),
            (GrowthMode::AheadOfShrink, vec![]),
        ] {
            let stall = Some(PsiStallUs {
                machine_full_us: Some(10_000),
                cgroup_full_us: None,
            });
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: stall,
                        at: t0,
                    },
                    "after_alloc",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Normal),
                        psi_stall_us: stall,
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "quiet_clear",
                ),
            ]);
            let mut waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                mode,
                || samples.pop_front().expect("scripted sample"),
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(decision, HostGuardDecision::Admit, "{mode:?} must not self-veto transient stall");
            assert_eq!(tag, if mode == GrowthMode::Serving { "quiet_clear" } else { "after_alloc" });
            assert_eq!(waits, expected_waits);
        }

        // 2. Sparky `bench-58a820` regression: even when `sample.pressure` remains
        //    `Critical` during the quiet probe (e.g. stale 10-second `avg10 = 1.12%`),
        //    if raw `psi_stall_us` did NOT advance (`Δfull_us == 0`) across the quiet
        //    window, `Serving` MUST ADMIT immediately (zero false retreat!).
        {
            let stall = Some(PsiStallUs {
                machine_full_us: Some(11_684_804_491),
                cgroup_full_us: Some(0),
            });
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: stall,
                        at: t0,
                    },
                    "before_quiet",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: stall,
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "quiet_zero_delta",
                ),
            ]);
            let mut waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Serving,
                || samples.pop_front().expect("scripted sample"),
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(
                decision,
                HostGuardDecision::Admit,
                "Serving must admit immediately when raw psi_stall_us Δfull_us == 0"
            );
            assert_eq!(tag, "quiet_zero_delta");
            assert_eq!(waits, vec![HOST_STALL_QUIET_PROBE]);
        }

        // 3. Genuine sustained `psi_stall_us` advance (`>= 0.5%` = 250 us / 25_000 us = 1.0%)
        //    during the quiet window with zero allocation in flight:
        //    - `Serving` retreats immediately after 1 quiet probe (25 ms).
        //    - `Startup` retreats after `STARTUP_STALL_RECOVERY_DWELL` (2 s).
        {
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: Some(0),
                        }),
                        at: t0,
                    },
                    "t0",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Normal), // raw delta overrides stale pressure!
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_250), // +250 us over 25_000 us = 1.0% >= 0.5%
                            cgroup_full_us: Some(0),
                        }),
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "t25ms",
                ),
            ]);
            let mut waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Serving,
                || samples.pop_front().expect("scripted sample"),
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(
                decision,
                HostGuardDecision::SustainedStall {
                    quiet_elapsed: HOST_STALL_QUIET_PROBE,
                    headroom: AMPLE,
                    delta_full_us: Some(250),
                    quiet_full_pct: Some(1.0),
                }
            );
            assert_eq!(tag, "t25ms");
            assert_eq!(waits, vec![HOST_STALL_QUIET_PROBE]);
        }
        {
            // Startup on Linux PSI (`bench-5c8525` fragmented-GB10 regression):
            // high-order compaction PSI bursts with ample non-scarce free RAM
            // (`free_beyond_target >= delta` and `headroom >= delta`) MUST NOT
            // abort startup growth (avoiding leaving 130 slots empty and pushing
            // compaction onto live requests).
            let mut waits = Vec::new();
            let (decision, _) = check_host_stall_guard(
                DELTA,
                GrowthMode::Startup,
                || {
                    (
                        HostGuardSample {
                            headroom: AMPLE,
                            free_beyond_target: AMPLE as i64,
                            pressure: Some(PressureLevel::Critical),
                            psi_stall_us: Some(PsiStallUs {
                                machine_full_us: Some(10_000),
                                cgroup_full_us: None,
                            }),
                            at: t0,
                        },
                        "startup_compaction",
                    )
                },
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(decision, HostGuardDecision::Admit);
            assert!(waits.is_empty());
        }
        {
            // Startup on Linux PSI when relying on cache/ARC reclaim
            // (`free_beyond_target < delta`): must run the quiet probe rather than
            // blindly fast-admitting into a slow/wedged shrinker (e.g. OpenZFS 2.1).
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: (DELTA / 2) as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: None,
                        }),
                        at: t0,
                    },
                    "startup_reclaim_before",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: (DELTA / 2) as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_300), // 1.2% >= 0.5%
                            cgroup_full_us: None,
                        }),
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "startup_reclaim_sustained",
                ),
            ]);
            let mut waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Startup,
                || samples.pop_front().expect("scripted sample"),
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(
                decision,
                HostGuardDecision::SustainedStall {
                    quiet_elapsed: HOST_STALL_QUIET_PROBE,
                    headroom: AMPLE,
                    delta_full_us: Some(300),
                    quiet_full_pct: Some(1.2),
                },
                "Startup must retreat when cache/ARC reclaim stall persists with free_beyond_target < delta"
            );
            assert_eq!(tag, "startup_reclaim_sustained");
            assert_eq!(waits, vec![HOST_STALL_QUIET_PROBE]);

            // And if the shrinker drains cleanly during the quiet probe, Startup admits.
            let mut drained = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: 0,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: None,
                        }),
                        at: t0,
                    },
                    "before",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: DELTA as i64,
                        pressure: Some(PressureLevel::Normal),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: None,
                        }),
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "drained",
                ),
            ]);
            let mut drained_waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Startup,
                || drained.pop_front().expect("scripted sample"),
                |d| {
                    drained_waits.push(d);
                    true
                },
            );
            assert_eq!(decision, HostGuardDecision::Admit);
            assert_eq!(tag, "drained");
            assert_eq!(drained_waits, vec![HOST_STALL_QUIET_PROBE]);
        }

        // 4. Non-PSI platforms (e.g. Windows unwired UMA where `psi_stall_us` is
        //    `None` and `Critical` signals low-memory notification / commit scarcity)
        //    retreat immediately with 0 quiet-probe waits in BOTH `Serving` and `Startup`.
        for mode in [GrowthMode::Serving, GrowthMode::Startup] {
            let mut waits = Vec::new();
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                mode,
                || (obs(AMPLE, Some(PressureLevel::Critical)), "win_crit"),
                |d| {
                    waits.push(d);
                    true
                },
            );
            assert_eq!(
                decision,
                HostGuardDecision::SustainedStall {
                    quiet_elapsed: Duration::ZERO,
                    headroom: AMPLE,
                    delta_full_us: None,
                    quiet_full_pct: None,
                },
                "{mode:?} must retreat immediately on non-PSI Critical pressure"
            );
            assert_eq!(tag, "win_crit");
            assert!(waits.is_empty());
        }
        {
            // Linux PSI: if a cgroup counter present before the quiet probe disappears
            // mid-probe, recovery is unproven -> fail closed (never admit on quiet machine alone).
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: Some(500),
                        }),
                        at: t0,
                    },
                    "before",
                ),
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Normal),
                        psi_stall_us: Some(PsiStallUs {
                            machine_full_us: Some(10_000),
                            cgroup_full_us: None,
                        }),
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "cgroup_gone",
                ),
            ]);
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Serving,
                || samples.pop_front().expect("scripted sample"),
                |_| true,
            );
            assert_eq!(
                decision,
                HostGuardDecision::SustainedStall {
                    quiet_elapsed: HOST_STALL_QUIET_PROBE,
                    headroom: AMPLE,
                    delta_full_us: None,
                    quiet_full_pct: None,
                }
            );
            assert_eq!(tag, "cgroup_gone");
        }
        // 5. Capacity drop during `Serving` quiet re-sample stops immediately with
        //    0 overshoot EVEN IF `quiet.pressure` drops back to `Normal`.
        {
            let mut samples = VecDeque::from([
                (
                    HostGuardSample {
                        headroom: AMPLE,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Critical),
                        psi_stall_us: Some(PsiStallUs { machine_full_us: Some(10_000), cgroup_full_us: None }),
                        at: t0,
                    },
                    "before_drop",
                ),
                (
                    HostGuardSample {
                        headroom: DELTA - 1,
                        free_beyond_target: AMPLE as i64,
                        pressure: Some(PressureLevel::Normal),
                        psi_stall_us: Some(PsiStallUs { machine_full_us: Some(10_000), cgroup_full_us: None }),
                        at: t0 + HOST_STALL_QUIET_PROBE,
                    },
                    "after_drop",
                ),
            ]);
            let (decision, tag) = check_host_stall_guard(
                DELTA,
                GrowthMode::Serving,
                || samples.pop_front().expect("scripted sample"),
                |_| true,
            );
            assert_eq!(
                decision,
                HostGuardDecision::CapacityRefused {
                    headroom: DELTA - 1
                },
                "Serving must refuse immediately when quiet sample drops below delta"
            );
            assert_eq!(tag, "after_drop");
        }

        // 6. Preemption (`wait_quiet` returns false when `stopping` is set) exits immediately.
        let mut samples = VecDeque::from([(
            HostGuardSample {
                headroom: AMPLE,
                free_beyond_target: AMPLE as i64,
                pressure: Some(PressureLevel::Critical),
                psi_stall_us: Some(PsiStallUs { machine_full_us: Some(10_000), cgroup_full_us: None }),
                at: t0,
            },
            "preempted",
        )]);
        let (decision, _) = check_host_stall_guard(
            DELTA,
            GrowthMode::Serving,
            || samples.pop_front().expect("scripted sample"),
            |_| false,
        );
        assert_eq!(decision, HostGuardDecision::Preempted);

        // 7. Liveness: once the host stall subsides on the next scheduling cycle
        //    with capacity still available, growth resumes immediately with 0 waits.
        let mut waits = 0usize;
        let (decision, _) = check_host_stall_guard(
            DELTA,
            GrowthMode::Serving,
            || (obs(AMPLE, Some(PressureLevel::Normal)), "resumed"),
            |_| {
                waits += 1;
                true
            },
        );
        assert_eq!(decision, HostGuardDecision::Admit);
        assert_eq!(waits, 0);
    }

    #[test]
    fn unwired_uma_guard_enforces_swap_eviction_and_live_grant_on_quiet_resample() {
        use super::{check_host_stall_guard, GrowthMode, HostGuardSample, HostGuardDecision};
        use crate::memory::ledger::{
            CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, PoolClass, Sample,
        };
        use std::collections::VecDeque;
        use std::num::NonZeroU64;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 128 * GIB;
        const SLOT: u64 = 256 * MIB;
        const RECLAIM_BAND: u64 = 256 * MIB;
        const PREFILL: u64 = 2 * GIB;

        let t0 = Instant::now();
        let mk_sample = |at: Instant,
                         free_beyond_target: i64,
                         evicted_anon: u64,
                         pressure: seismic::PressureLevel,
                         user_cap: Option<u64>| seismic::HostSample {
            at,
            page_bytes: 4096,
            total: TOTAL,
            supply: seismic::Supply {
                free_beyond_target,
                clean_cache: 0,
                cold_reclaimable: 8 * GIB,
            },
            reclaim_band: RECLAIM_BAND,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages { machine: 8 * GIB, own: Some(0) },
            evicted_anon,
            swap_used: evicted_anon,
            own_reclaimed: None,
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(pressure),
            psi_stall_us: Some(seismic::PsiStallUs {
                machine_full_us: Some(10_000),
                cgroup_full_us: None,
            }),
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap,
            commit_headroom: None,
        };

        let scope = Ledgers::scripted(move || t0);
        let s0 = mk_sample(t0, (40 * GIB) as i64, 1 * GIB, seismic::PressureLevel::Normal, Some(100 * GIB));
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &Sample::scripted(scope.changes(), s0),
                DeviceGrant::HostLimit { limit: 120 * GIB, dedicated: 4 * GIB },
            );
        let ledger = ledgers.device().clone();
        let pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT).unwrap());
        let _load = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 20 * GIB))
            .expect("committed load fits");
        ledger
            .change(|_| _load.entry().take(&_load.entry().change(), 20 * GIB, seismic::memory::Wiring::Pageable))
            .expect("backed");
        // Re-read after opening the records pool so `est.read.unit == SLOT`.
        let s1 = mk_sample(
            t0 + Duration::from_secs(1),
            (40 * GIB) as i64,
            1 * GIB,
            seismic::PressureLevel::Normal,
            Some(100 * GIB),
        );
        ledgers.read_granted(
            &Sample::scripted(scope.changes(), s1),
            DeviceGrant::HostLimit { limit: 120 * GIB, dedicated: 4 * GIB },
        );
        // Unbacked competing claim (512 MiB) must be deducted.
        let _competing = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 512 * MIB))
            .expect("competing claim fits");

        let est = ledger.estimate();
        assert_eq!(est.block_unit(), SLOT);
        let cache_reserve = est.cache_reserve();

        // Initial sample has Critical PSI but ample capacity; quiet re-sample sees
        // pressure drop to Normal while `evicted_anon` grew enough to exhaust
        // headroom below `SLOT` -> guard MUST refuse immediately (`CapacityRefused`).
        let free_just_above_slot = cache_reserve + SLOT + PREFILL + 512 * MIB + SLOT;
        // Deducting `dedicated` (4 GiB) because `live_grant` reports `device_local_left = 0`.
        let s_initial = mk_sample(
            t0 + Duration::from_secs(1) + Duration::from_millis(10),
            free_just_above_slot as i64,
            1 * GIB,
            seismic::PressureLevel::Critical,
            Some(100 * GIB),
        );
        let s_quiet_swapped = mk_sample(
            t0 + Duration::from_secs(1) + Duration::from_millis(35),
            free_just_above_slot as i64,
            1 * GIB + 128 * MIB,
            seismic::PressureLevel::Normal,
            Some(100 * GIB),
        );
        let grant_ok = seismic::memory::Grant {
            left: 80 * GIB,
            device_local_left: Some(0),
            max_block_left: Some(4 * GIB),
        };
        let mut seq = VecDeque::from([(s_initial.clone(), grant_ok), (s_quiet_swapped, grant_ok)]);
        let (decision, _) = check_host_stall_guard(
            SLOT,
            GrowthMode::Serving,
            || {
                let (sample, grant) = seq.pop_front().expect("scripted sample");
                let headroom = est.live_uma_bank_headroom_with_grant(&sample, Some(grant), PREFILL, 0, 0);
                (
                    HostGuardSample {
                        headroom,
                        free_beyond_target: sample.supply.free_beyond_target,
                        pressure: sample.pressure,
                        psi_stall_us: sample.psi_stall_us,
                        at: sample.at,
                    },
                    (),
                )
            },
            |_| true,
        );
        assert_eq!(
            decision,
            HostGuardDecision::CapacityRefused {
                headroom: SLOT - 128 * MIB
            },
            "evicted_anon rise during quiet re-sample must refuse even when pressure drops to Normal"
        );

        // `live_grant.max_block_left < SLOT` refuses immediately even with abundant host supply.
        let grant_frag = seismic::memory::Grant {
            left: 80 * GIB,
            device_local_left: Some(0),
            max_block_left: Some(SLOT - 1),
        };
        let (frag_decision, _) = check_host_stall_guard(
            SLOT,
            GrowthMode::Startup,
            || {
                let headroom = est.live_uma_bank_headroom_with_grant(&s_initial, Some(grant_frag), PREFILL, 0, 0);
                (
                    HostGuardSample {
                        headroom,
                        free_beyond_target: s_initial.supply.free_beyond_target,
                        pressure: s_initial.pressure,
                        psi_stall_us: s_initial.psi_stall_us,
                        at: s_initial.at,
                    },
                    (),
                )
            },
            |_| true,
        );
        assert_eq!(
            frag_decision,
            HostGuardDecision::CapacityRefused { headroom: SLOT - 1 }
        );

        drop(pool);
    }

    /// Regression for issue #822: `host_guard` shares `check_host_stall_guard`
    /// with `device_bank_guard` and samples `Estimate::live_pinned_headroom_with_reserved`:
    /// - retreats with `SustainedStall` in `Serving` when PSI `Critical` persists across
    ///   the quiet probe (`quiet_full_pct >= 0.5%`), even when capacity still fits;
    /// - admits in `Serving` when a transient PSI `Critical` tick clears during the quiet probe;
    /// - retreats immediately (`Duration::ZERO`) in both `Startup` and `Serving` when
    ///   `pressure == Critical` and `psi_stall_us == None`;
    /// - refuses immediately with `CapacityRefused` when `evicted_anon` swap rises into the
    ///   slot margin in either `Startup` or `Serving`.
    #[test]
    fn host_guard_retreats_on_sustained_psi_critical_and_swap_growth() {
        use super::{
            check_host_stall_guard, GrowthMode, HostGuardDecision, HostGuardSample,
            HOST_STALL_QUIET_PROBE,
        };
        use crate::memory::ledger::{Ledgers, LoadShape, PoolClass};
        use crate::memory::supply::Reading;
        use seismic::{PressureLevel, PsiStallUs};
        use std::collections::VecDeque;
        use std::num::NonZeroU64;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 125 * GIB;
        const FLOOR: u64 = 2 * GIB;
        const BAND: u64 = 128 * MIB;
        const SLOT: u64 = 256 * MIB;
        let t0 = Instant::now();

        let mk_sample = |at: Instant,
                         free: u64,
                         evicted_anon: u64,
                         pressure: PressureLevel,
                         psi_stall_us: Option<PsiStallUs>| seismic::HostSample {
            at,
            page_bytes: 4096,
            total: TOTAL,
            supply: seismic::Supply {
                free_beyond_target: (free - FLOOR) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: BAND,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon,
            swap_used: evicted_anon,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(pressure),
            psi_stall_us,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: FLOOR,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        let scope = Ledgers::new();
        let host = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let _pool = host.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT).unwrap());
        let s0 = mk_sample(t0, 40 * GIB, 0, PressureLevel::Normal, Some(PsiStallUs {
            machine_full_us: Some(1_000),
            cgroup_full_us: None,
        }));
        let est = host.read(host.sampled(t0), Reading::host(&s0));

        // 1. Sustained PSI Critical in Serving retreats after one quiet probe.
        let mut seq = VecDeque::from([
            mk_sample(
                t0 + Duration::from_millis(10),
                40 * GIB,
                0,
                PressureLevel::Critical,
                Some(PsiStallUs { machine_full_us: Some(5_000), cgroup_full_us: None }),
            ),
            mk_sample(
                t0 + Duration::from_millis(10) + HOST_STALL_QUIET_PROBE,
                40 * GIB,
                0,
                PressureLevel::Critical,
                Some(PsiStallUs { machine_full_us: Some(5_300), cgroup_full_us: None }), // 1.2% >= 0.5%
            ),
        ]);
        let mut waits = Vec::new();
        let (decision, _) = check_host_stall_guard(
            SLOT,
            GrowthMode::Serving,
            || {
                let s = seq.pop_front().expect("scripted host sample");
                let headroom = est.live_pinned_headroom_with_reserved(&s, 0);
                (
                    HostGuardSample {
                        headroom,
                        free_beyond_target: s.supply.free_beyond_target,
                        pressure: s.pressure,
                        psi_stall_us: s.psi_stall_us,
                        at: s.at,
                    },
                    (),
                )
            },
            |d| {
                waits.push(d);
                true
            },
        );
        assert_eq!(
            decision,
            HostGuardDecision::SustainedStall {
                quiet_elapsed: HOST_STALL_QUIET_PROBE,
                headroom: (40 * GIB - FLOOR) - (6 * GIB + BAND + SLOT),
                delta_full_us: Some(300),
                quiet_full_pct: Some(1.2),
            }
        );
        assert_eq!(waits, vec![HOST_STALL_QUIET_PROBE]);

        // 2. Without raw PSI counters (`psi_stall_us == None`), Critical retreats immediately
        //    in both Startup and Serving.
        for mode in [GrowthMode::Startup, GrowthMode::Serving] {
            let s = mk_sample(t0 + Duration::from_secs(1), 40 * GIB, 0, PressureLevel::Critical, None);
            let mut waits = 0usize;
            let (decision, _) = check_host_stall_guard(
                SLOT,
                mode,
                || {
                    let headroom = est.live_pinned_headroom_with_reserved(&s, 0);
                    (
                        HostGuardSample {
                            headroom,
                            free_beyond_target: s.supply.free_beyond_target,
                            pressure: s.pressure,
                            psi_stall_us: s.psi_stall_us,
                            at: s.at,
                        },
                        (),
                    )
                },
                |_| {
                    waits += 1;
                    true
                },
            );
            assert!(matches!(
                decision,
                HostGuardDecision::SustainedStall {
                    quiet_elapsed,
                    delta_full_us: None,
                    quiet_full_pct: None,
                    ..
                } if quiet_elapsed.is_zero()
            ));
            assert_eq!(waits, 0);
        }

        // 3. Swap growth (`evicted_anon` jump) eating into the slot margin stops growth
        //    with `CapacityRefused` even during `Startup` and under `Normal` pressure.
        let free_exact_slot = FLOOR + 6 * GIB + BAND + SLOT + SLOT; // leaves exact `SLOT` headroom
        let s_swap = mk_sample(
            t0 + Duration::from_secs(2),
            free_exact_slot,
            64 * MIB, // newly_evicted = 64 MiB -> headroom drops to SLOT - 64 MiB
            PressureLevel::Normal,
            Some(PsiStallUs { machine_full_us: Some(5_300), cgroup_full_us: None }),
        );
        let (swap_decision, _) = check_host_stall_guard(
            SLOT,
            GrowthMode::Startup,
            || {
                let headroom = est.live_pinned_headroom_with_reserved(&s_swap, 0);
                (
                    HostGuardSample {
                        headroom,
                        free_beyond_target: s_swap.supply.free_beyond_target,
                        pressure: s_swap.pressure,
                        psi_stall_us: s_swap.psi_stall_us,
                        at: s_swap.at,
                    },
                    (),
                )
            },
            |_| true,
        );
        assert_eq!(
            swap_decision,
            HostGuardDecision::CapacityRefused {
                headroom: SLOT - 64 * MIB
            }
        );
    }

    #[test]
    fn tier_resize_rehoming_preempts_cleanly_for_reclaim_and_wait_ready() {
        use super::{Rehoming, TierResize};
        use crate::CompletionWake;
        use crate::experts::bank::RehomeOutcome;
        use crate::storage_thread::StorageThread;
        use std::time::Duration;

        let thread = StorageThread::start("test-rehome-preempt").expect("storage thread");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = stop.clone();
        let entered = Arc::new(AtomicBool::new(false));
        let entered_worker = entered.clone();
        let woke = Arc::new(AtomicBool::new(false));
        let woke_worker = woke.clone();

        let done = thread.run(
            CompletionWake::new(move || woke_worker.store(true, Ordering::Release)),
            move || {
                entered_worker.store(true, Ordering::Release);
                while !stop_worker.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(RehomeOutcome {
                    changed: true,
                    headroom_block: None,
                    deferred_for_disk: false,
                })
            },
        );
        let mut resize = TierResize::Rehoming(Rehoming { stop: stop.clone(), done: done.clone() });
        while !entered.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }

        // Entering reclaiming preempts `TierResize::Rehoming` cleanly and yields
        // its handle so synchronous reclaim can stop and drain it outside lock.
        let preempt = resize.enter_reclaiming().expect("rehoming enters reclaiming");
        assert!(matches!(resize, TierResize::Reclaiming { pending_report: None }));
        let rehoming = preempt.rehoming.expect("rehoming captured for preemption");
        rehoming.stop.store(true, Ordering::Release);
        let (outcome, _) = rehoming.done.wait();
        assert!(outcome.expect("rehome ok").changed);
        // `wait_ready()` must return immediately even after `done.wait()` already consumed the value.
        done.wait_ready();
        resize.finish_reclaiming();
        assert!(matches!(resize, TierResize::Idle));
    }

    #[test]
    fn rehome_upload_capacity_refusal_pauses_without_breaking_bank_or_spinning() {
        use super::{Commitment, Rehoming, TierResize};
        use crate::CompletionWake;
        use crate::experts::bank::{RehomeHeadroomBlock, RehomeOutcome};
        use crate::memory::ledger::{CacheKind, CommittedKind, DeviceLedgers, Ledgers, LoadShape, PoolClass};
        use crate::memory::supply::Reading;
        use crate::storage_thread::StorageThread;
        use std::num::NonZeroU64;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        const TOTAL: u64 = 32 * MIB;
        const REQUIRED: u64 = 4 * MIB;

        let catalog = seismic::Devices::discover(&[]).expect("device catalog");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
            .expect("CPU backend opens");
        let scope = Ledgers::new();
        let t0 = Instant::now();
        let initial = Reading::device(TOTAL, TOTAL, crate::domain::fixtures::NO_LAG);
        let (ledgers, _) = DeviceLedgers::open_in(
            &scope,
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
        )
        .read_scripted(initial);
        let upload_ledger = ledgers.of_contract(&device, seismic::Contract::Upload).clone();
        let _pool = upload_ledger.pool_block(
            PoolClass::PRIMARY_RECORDS,
            NonZeroU64::new(MIB).expect("non-zero block"),
        );

        // Fill the entire 32 MiB budget (16 MiB committed + 16 MiB Bank cache) so
        // `unclaimed_transient_room() == 0`.
        let committed = upload_ledger
            .change(|keeping| {
                upload_ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 16 * MIB)
            })
            .expect("committed fits");
        upload_ledger
            .change(|_| {
                committed
                    .entry()
                    .take(&committed.entry().change(), 16 * MIB, seismic::memory::Wiring::Pageable)
            })
            .expect("committed backed");
        let bank_cache = upload_ledger
            .cached(CacheKind::Bank, 16 * MIB)
            .expect("bank cache fits");
        assert_eq!(upload_ledger.estimate().unclaimed_transient_room(), 0);
        let blocked_readings = upload_ledger.readings();

        // 1. A background rehome pass that pauses on an Upload capacity refusal
        //    returns `Ok(RehomeOutcome { headroom_block: Some(...) })`: harvesting
        //    via `finish_rehome` transitions `TierResize::Rehoming` back to
        //    `TierResize::Idle` (NEVER `TierResize::Broken`), signals `Ok(true)`
        //    so the owner takes a fresh reading, and records the block.
        let thread = StorageThread::start("test-rehome-upload-pause").expect("storage thread");
        let stop = Arc::new(AtomicBool::new(false));
        let done = thread.run(CompletionWake::new(|| {}), move || {
            Ok(RehomeOutcome {
                changed: false,
                headroom_block: Some(RehomeHeadroomBlock {
                    required_bytes: REQUIRED,
                    contract: Some(seismic::Contract::Upload),
                    uma_slab_fault: false,
                    blocked_readings,
                }),
                deferred_for_disk: false,
            })
        });
        let mut commitment = Commitment::new(Arc::new(std::sync::atomic::AtomicU64::new(16)));
        commitment.resize = TierResize::Rehoming(Rehoming { stop, done: done.clone() });
        done.wait_ready();
        let outcome = match &commitment.resize {
            TierResize::Rehoming(rehoming) => rehoming.ended().expect("rehome finished"),
            _ => unreachable!("just set Rehoming"),
        };
        let needs_reading = commitment
            .finish_rehome(0, outcome)
            .expect("upload capacity pause must never break the bank");
        assert!(needs_reading, "headroom pause must signal owner to refresh readings");
        assert!(matches!(commitment.resize, TierResize::Idle));
        assert_eq!(
            commitment.rehome_headroom_block,
            Some(RehomeHeadroomBlock {
                required_bytes: REQUIRED,
                contract: Some(seismic::Contract::Upload),
                uma_slab_fault: false,
                blocked_readings,
            })
        );

        // 2. Spin-free retry gating: same reading (`readings == blocked_readings`)
        //    stays gated even across repeated polls (`false`), never hot-spinning.
        assert!(
            !commitment.check_rehome_headroom_gate(&device, &ledgers, false, true),
            "must not retry before a newer reading arrives"
        );
        assert!(commitment.rehome_headroom_block.is_some());

        // 3. New reading arrives (`readings > blocked_readings`), but unclaimed
        //    room is still only 2 MiB (< 4 MiB required): stays gated (`false`).
        upload_ledger.read(
            upload_ledger.sampled(t0 + Duration::from_secs(1)),
            Reading::device(TOTAL + 2 * MIB, 2 * MIB, crate::domain::fixtures::NO_LAG),
        );
        assert!(upload_ledger.readings() > blocked_readings);
        assert_eq!(upload_ledger.estimate().unclaimed_transient_room(), 2 * MIB);
        assert!(
            !commitment.check_rehome_headroom_gate(&device, &ledgers, false, true),
            "must stay gated while unclaimed upload room (2 MiB) < required (4 MiB)"
        );
        assert!(commitment.rehome_headroom_block.is_some());

        // 4. New reading arrives with 4 MiB unclaimed room (>= required):
        //    gate opens (`true`) and clears `rehome_headroom_block`.
        upload_ledger.read(
            upload_ledger.sampled(t0 + Duration::from_secs(2)),
            Reading::device(TOTAL + REQUIRED, REQUIRED, crate::domain::fixtures::NO_LAG),
        );
        assert_eq!(upload_ledger.estimate().unclaimed_transient_room(), REQUIRED);
        assert!(
            commitment.check_rehome_headroom_gate(&device, &ledgers, false, true),
            "gate must open once fresh reading provides >= required unclaimed upload room"
        );
        assert!(commitment.rehome_headroom_block.is_none());

        // 5. Genuine non-capacity errors still break the tier cleanly.
        let fatal = commitment.finish_rehome(0, Err("fatal artifact corruption".into()));
        assert!(fatal.is_err());
        assert!(matches!(commitment.resize, TierResize::Broken(_)));

        upload_ledger.change(|_| {
            committed
                .entry()
                .freed(&committed.entry().change(), 16 * MIB, seismic::memory::Wiring::Pageable)
        });
        drop((bank_cache, committed));
    }

    /// Regression for the `BankTier::Host` shrink race: `TierResize::take_retiring_if`
    /// keeps a `RetiringInFlight` shrink parked while `frontier < release_at`,
    /// releases it once `frontier >= release_at`, and `enter_reclaiming()` still
    /// preempts it cleanly at idle.
    #[test]
    fn tier_resize_retiring_in_flight_waits_for_release_frontier() {
        use super::{Begun, Retiring, TierResize};
        use crate::domain::Trip;
        use std::time::{Duration, Instant};

        let make_retiring = |release_at: u64| Retiring {
            from: 75,
            to: 68,
            charged: 75 * 1024,
            evicted: vec![vec![1818]],
            last: 0,
            after: None,
            release_at,
            begun: Begun {
                decided: Instant::now(),
                queued: Duration::ZERO,
                planned: Duration::ZERO,
                trip: Trip { picked: Duration::ZERO, served: Duration::ZERO },
            },
        };

        let mut state = TierResize::RetiringInFlight(make_retiring(43));
        assert!(
            state.take_retiring_if(|r| 42 >= r.release_at).is_none(),
            "must not free evicted slabs while frontier (42) < release_at (43)"
        );
        assert!(
            matches!(state, TierResize::RetiringInFlight(_)),
            "state stays RetiringInFlight until frontier reaches release_at"
        );
        let taken = state
            .take_retiring_if(|r| 43 >= r.release_at)
            .expect("takes retiring shrink once frontier (43) >= release_at (43)");
        assert_eq!(taken.evicted, vec![vec![1818]]);
        assert!(matches!(state, TierResize::Idle));

        // Synchronous reclaim at idle preempts `RetiringInFlight` cleanly.
        let mut host_state = TierResize::RetiringInFlight(make_retiring(43));
        let preempt = host_state.enter_reclaiming().expect("retiring enters reclaiming");
        assert!(preempt.retiring.is_some());
        assert!(matches!(host_state, TierResize::Reclaiming { pending_report: None }));
        host_state.finish_reclaiming();
        assert!(matches!(host_state, TierResize::Idle));
    }
}

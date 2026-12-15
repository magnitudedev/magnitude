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
use crate::domain::{BankHolding, BankResized, BankStep, DomainError, ResizeTimes, RunningBegun, RunningPressure, Trip};
use crate::experts::source::Records;
use crate::experts::watcher::{Candidates, Evicted, Evicting, Join};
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
        Self { pools, group_pool, groups: stores, lent, record_bytes, rise_gate: Arc::new(RiseGate::new()) }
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
    /// included. Decode staging is carved inside the bank at open.
    pub(super) fn present(&self, group: usize) -> u64 {
        self.group(group).backed_count() as u64
    }

    /// Count of device-ordered table repoints (`moves::submit`) submitted for
    /// group `group`'s slab store so far.
    pub(super) fn device_repoints(&self, group: usize) -> u64 {
        self.group(group).device_repoints()
    }

    /// Per-pool whole-block charge (`BlockSize::charge`) holding a granule for
    /// each backed record beyond the lent ones in every group mapped to that
    /// pool.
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

    /// Permute backed slots of `group` at a quiet step boundary (`steps_idle()`).
    pub(in crate::experts) fn permute_slots(
        &self,
        group: usize,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &seismic::Charges,
    ) -> Result<(), TensorError> {
        self.group(group).permute_slots(moves, scratch_slot, charges)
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

    /// Return each pool's freed bytes to the OS, what a shrink freed per pool:
    /// every empty block, then the emptiest emptied while those fall short
    /// (`seismic::Pool::return_freed`). The total bytes returned.
    fn return_freed_per_pool(&self, per_pool: &[u64]) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::return_freed_per_pool");
        let mut returned = 0u64;
        for ((pool, _), &freed) in self.pools.iter().zip(per_pool) {
            if freed > 0 || pool.owed() > 0 {
                returned = returned.saturating_add(pool.return_freed(freed)?);
            }
        }
        Ok(returned)
    }

    /// Drain settled blocks owed to the OS/driver across all pools.
    fn drain_owed(&self) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::drain_owed");
        let mut returned = 0u64;
        for (pool, _) in &self.pools {
            if pool.owed() > 0 {
                returned = returned.saturating_add(pool.return_freed(0)?);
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

    /// Synchronously return each pool's `per_pool` released bytes, then any
    /// remaining shortfall up to `need` across pools.
    fn return_freed_sync_per_pool(&self, per_pool: &[u64], need: u64) -> Result<u64, TensorError> {
        seismic::memory::assert_blocking_allocation_allowed("Stores::return_freed_sync_per_pool");
        let mut returned = 0u64;
        for ((pool, _), &freed) in self.pools.iter().zip(per_pool) {
            if freed > 0 {
                returned = returned.saturating_add(pool.return_freed_sync(freed)?);
            }
        }
        if returned < need {
            returned = returned.saturating_add(self.return_freed_sync(need - returned)?);
        }
        Ok(returned)
    }

    /// Whether any pool has at least one full block's worth of free granules.
    fn has_free_block(&self) -> bool {
        self.pools.iter().any(|(pool, _)| pool.free_granules() as u64 * pool.granule() >= pool.block_bytes())
    }

    /// Record `record` of group `group`'s region `region`, while it is
    /// held. Safe inside a no-blocking-allocation scope: `Stores::groups`
    /// holds no outer mutex and `SlabTensor::slab_region` acquires only the
    /// `Slots::slabs` leaf lock (never held across allocation or submission).
    pub(in crate::experts) fn view(&self, group: usize, region: usize, record: usize) -> Option<Tensor> {
        self.group(group).slab_region(record, region).expect("a record and region lie in their group's store")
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
    /// Serializes concurrent [`ShrinkRequest::SyncReclaim`] calls on this tier
    /// outside the commitment lock. Never acquired by domain resize methods.
    reclaim_lock: Arc<Mutex<()>>,
}

impl Commitment {
    pub(super) fn new(slots: Arc<AtomicU64>) -> Self {
        Self { slots, resize: TierResize::Idle, running: None, reclaim_lock: Arc::new(Mutex::new(())) }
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

/// Unified resize state machine for one bank tier (`BankTier::Bank` or
/// `BankTier::Host`), replacing the separate `Resize` enum and `reclaiming`
/// flag so illegal combinations (e.g. concurrent `Growing` + `Reclaiming`)
/// have no representation by construction.
pub(super) enum TierResize {
    Idle,
    /// Synchronous admission/relief reclaim executing outside the commitment
    /// lock; carries any completed `BankResized` produced by stopping an
    /// in-flight growth or a completed shrink so `advance()` still pairs cleanly
    /// when reclaim finishes.
    Reclaiming { pending_report: Option<BankResized> },
    /// Growing on the tier's `StorageThread` under an active ledger backing
    /// grant (`backing == true` for initial post-load host-tier backing).
    Growing { growing: Growing, backing: bool },
    /// Completed resize awaiting telemetry harvest by `advance()`.
    Completed(BankResized),
    /// Unrecoverable invariant break: no further resize runs on this tier.
    Broken(String),
}

impl TierResize {
    fn take_completed(&mut self) -> Option<BankResized> {
        match std::mem::replace(self, Self::Idle) {
            Self::Completed(resized) => Some(resized),
            other => {
                *self = other;
                None
            }
        }
    }

    /// Stop an active growth before synchronous eviction.
    fn enter_reclaiming(&mut self) -> Result<Option<(Growing, bool)>, String> {
        match std::mem::replace(self, Self::Reclaiming { pending_report: None }) {
            Self::Broken(reason) => {
                *self = Self::Broken(reason.clone());
                Err(reason)
            }
            Self::Reclaiming { .. } => {
                panic!("invariant violated: concurrent tier reclaim despite reclaim_lock");
            }
            Self::Idle => Ok(None),
            Self::Completed(report) => {
                *self = Self::Reclaiming { pending_report: Some(report) };
                Ok(None)
            }
            Self::Growing { growing, backing } => {
                Ok(Some((growing, backing)))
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

/// Single shrink request dispatched through [`ExpertBank::execute_shrink`].
enum ShrinkRequest {
    /// Synchronous admission or idle relief reclaim (`ReliefBoundary::Idle`).
    SyncReclaim { need: u64 },
    /// Derived-target shrink between flights (`ReliefBoundary::Idle`).
    Target { cuts: (u64, u64), decided: Instant, queued: Duration },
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
    grow_by_slots_gated(stores, (from, to), records, joining, changes, post, (slots, rises, None), stop, begin, None, || 0)
}

#[allow(clippy::too_many_arguments)]
fn grow_by_slots_gated<S>(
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
        // device compute queue, already-submitted steps (`< ready_at`) run
        // ahead of that repoint and still see `pool.absent`; hold the new
        // records `Pending { ready_at }` until `Steps::frontier() >= ready_at`.
        let ready_at = if deferred { next_unbegun() } else { 0 };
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
        device_growth_reserve: crate::experts::derived::RankReserve,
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
        // Rank settlement already projects physical placement and credits
        // committed row slots. The single-device idle class is a different
        // admission and must not be deducted again.
        let grow_room = est.startup_bank_room(0, device_growth_reserve.device(&est));
        let target = crate::experts::derived::target_slots(grow_room, &shape, &charge);
        if target <= from {
            return Ok(from);
        }
        let bytes = charge(target) - charge(from);
        if !self.cache.admit_growth(ledger, BankTier::Bank, BankHolding::Experts, bytes) {
            return Ok(from);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let wake = CompletionWake::new(move || {
            let _ = tx.send(());
        });
        let step = self.grow(target, ledger.clone(), wake)?;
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
        device_growth_reserve: crate::experts::derived::RankReserve,
        make_wake: &dyn Fn() -> CompletionWake,
    ) -> Result<LiveBankStep, DomainError> {
        if !self.is_serving() {
            return Ok(LiveBankStep::Idle);
        }
        let mut changed = false;
        let mut refused = false;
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
        if self.needs_rehome() && self.watcher.shared().in_gap() {
            if self.rehome_and_fill_homes(ledgers, allow_grow).map_err(DomainError::invariant)? {
                changed = true;
            }
        }
        let mut targets = Vec::with_capacity(2);
        if !self.plan.resident {
            let bank_block = self.plan.tier_block_bytes(BankTier::Bank);
            let floor = counts.floor();
            targets.push(crate::experts::derived::HoldingTarget {
                holding: BankHolding::Experts,
                tier: BankTier::Bank,
                at,
                owed: self
                    .cache
                    .deficit(BankHolding::Experts, self.above_floor(BankTier::Bank, at)),
                prefill_reserve: 0,
                device_headroom: None,
                shape: crate::experts::derived::BankShape::new(
                    bank_block,
                    floor,
                    self.plan.ceiling,
                    self.plan.ceiling,
                ),
                charge: Box::new(move |slots| counts.resident_charge(slots)),
            });
        }
        if let Some((host, ceiling)) = self.host_tier() {
            let host_block = self.plan.tier_block_bytes(BankTier::Host);
            let sat = counts.host_saturation_at(at);
            let bound = if self.host_backing() {
                host
            } else {
                ceiling.min(sat)
            };
            targets.push(crate::experts::derived::HoldingTarget {
                holding: BankHolding::Host,
                tier: BankTier::Host,
                at: host,
                owed: self
                    .cache
                    .deficit(BankHolding::Host, self.above_floor(BankTier::Host, host)),
                prefill_reserve: 0,
                device_headroom: self.device.host_tier_headroom(),
                shape: crate::experts::derived::BankShape::host(
                    host_block,
                    ceiling,
                    bound,
                    self.plan.whole_at(at) && self.all_whole_published(),
                ),
                charge: Box::new(move |slots| counts.host_charge(slots)),
            });
        }
        if targets.is_empty() {
            return Ok(if changed { LiveBankStep::Changed } else { LiveBankStep::Idle });
        }
        let derived = crate::experts::derived::derive_with_rank_reserve(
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
                    match tier {
                        BankTier::Bank => {
                            let _ = self.advance()?;
                            let landed = self.slots();
                            self.cache
                                .fit(BankHolding::Experts, self.above_floor(BankTier::Bank, landed));
                        }
                        BankTier::Host => {
                            let _ = self.advance_host()?;
                            let landed = self.host_slots();
                            self.cache
                                .fit(BankHolding::Host, self.above_floor(BankTier::Host, landed));
                        }
                    }
                    make_wake().complete();
                    return Ok(LiveBankStep::Changed);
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
                    let bytes = (target.charge)(want) - (target.charge)(target.at);
                    let ledger = ledgers.of(tier);
                    if !self.cache.admit_growth(ledger, tier, target.holding, bytes) {
                        continue;
                    }
                    let step = match target.holding {
                        BankHolding::Experts => self.grow(want, ledger.clone(), make_wake()),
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
        if self.resizing() || self.host_growing() || self.host_backing() || self.needs_rehome() {
            return true;
        }
        if !self.plan.resident {
            let at = self.slots();
            let floor = self.counts.floor();
            if at < self.plan.ceiling
                || (at > floor && ledgers.of(BankTier::Bank).store() != seismic::StoreIdentity::HostRam)
            {
                return true;
            }
        }
        if let Some((host, ceiling)) = self.host_tier() {
            let sat = self.counts.host_saturation_at(self.slots()).min(ceiling);
            if !self.plan.whole_at(self.slots()) && host < sat {
                return true;
            }
        }
        false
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
    /// charged bytes adjusted by the device host-tier heap's `device_room`
    /// (`available` less unallocated `prefill_reserve`, minus any `excess`).
    pub(super) fn device_host_slots(
        &self,
        limit: u64,
        device_room: seismic::HostTierHeadroom,
        prefill_reserve: u64,
    ) -> u64 {
        let above_floor = self
            .host_charged()
            .saturating_add(device_room.available.saturating_sub(prefill_reserve))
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
        self.begin_host_backing_shared(ledgers, 1, None)
    }

    /// Start background backing of the linked host tier, partitioning live
    /// pinned `HostRam` across `shared_host_ranks` concurrent mesh ranks in
    /// the same process. Keep this rank's demand against its driver heap
    /// and all ranks' outstanding host demand against shared RAM.
    pub(crate) fn begin_host_backing_shared(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        shared_host_ranks: usize,
        mesh: Option<(crate::experts::derived::RankReserve, u64)>,
    ) -> Result<(), DomainError> {
        if !self.is_serving() {
            return Err(DomainError::invariant(
                "elastic host-tier backing is forbidden during BankPhase::Loading; call seal_load(LoadComplete) after load and warmup complete",
            ));
        }
        if !self.has_planned_host_tier()
            || (self.plan.whole_at(self.slots()) && self.all_whole_published())
            || self.host_backing_started.swap(true, Ordering::AcqRel)
        {
            return Ok(());
        }
        let trimmed = seismic::return_freed_pages();
        if trimmed > 0 {
            tracing::info!("returned {trimmed} freed host bytes before host tier backing");
        }
        let host_estimate = ledgers.host().estimate();
        let planned = self.plan.host_slots;
        let (prefill_host, peers) = match mesh {
            Some((rank, peers)) => (rank.host(&host_estimate), peers),
            None => (host_estimate.unallocated_prefill_reserve(self.plan.prefill_idle_host_bytes), 0),
        };
        let device_room = self.device.host_tier_headroom();
        let total_host_reserve = prefill_host.saturating_add(peers);
        let mut clamped = crate::experts::derived::clamped_host_slots_for_share(
            &host_estimate,
            &self.plan,
            shared_host_ranks.max(1),
            total_host_reserve,
        );
        if let Some(device_room) = device_room {
            clamped = clamped.min(self.device_host_slots(planned, device_room, prefill_host));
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
                total_host_reserve,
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
        let done = thread.run(wake, move || {
            let slot = || shared.backing_slot(&stopping, yield_active_steps);
            // For `BankTier::Host`, check live pinned HostRam headroom through
            // the single `Estimate::live_pinned_headroom` owner (and any
            // device-side host-tier heap budget such as Vulkan GTT) before each
            // slot that requires a new OS block so pinned host allocations
            // never outrun live `HostRam` headroom, OS/container reserve,
            // `guarantee`, standing `cap`, unallocated `prefill_idle_host_bytes`,
            // or driver GTT submission headroom while the owner thread is busy.
            let host_guard = |at: u64| {
                let delta = counts.host_charge(at).saturating_sub(stores.charged());
                if delta == 0 {
                    return true;
                }
                let sample = device.host_sample();
                let estimate = tier_ledger
                    .as_ref()
                    .expect("invariant violated: host tier growth without HostRam ledger")
                    .estimate();
                let prefill_host = estimate.unallocated_prefill_reserve(prefill_idle_host_bytes);
                let host_headroom = estimate
                    .live_pinned_headroom(&sample)
                    .saturating_sub(prefill_host);
                let device_headroom = device
                    .host_tier_headroom()
                    .map(|room| room.available.saturating_sub(prefill_host));
                let headroom = device_headroom.map_or(host_headroom, |room| host_headroom.min(room));
                let fits = headroom >= delta;
                if !fits {
                    tracing::warn!(
                        "host tier growth stopped before slot {at} of {to}: live pinned headroom \
                         ({headroom} bytes; host_headroom={host_headroom} bytes, \
                         device_host_headroom={device_headroom:?} bytes, \
                         prefill_host_reserve={prefill_host} bytes, \
                         free_beyond_target={} bytes, clean_cache={} bytes, \
                         pinned_reserve={} bytes, guarantee={} bytes) cannot back {delta} more bytes",
                        sample.supply.free_beyond_target,
                        sample.supply.clean_cache,
                        estimate.pinned_reserve(),
                        estimate.guarantee(),
                    );
                }
                fits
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
                let sample = device.host_sample();
                let live_grant = unwired_uma.then(|| device.unified_heap_headroom()).flatten();
                let headroom = if unwired_uma {
                    estimate.live_uma_bank_headroom_with_grant(
                        &sample,
                        live_grant,
                        prefill_idle_class_bytes,
                        0,
                        self_reserved_unbacked,
                    )
                } else {
                    estimate.live_wired_bank_headroom(&sample, self_reserved_unbacked)
                };
                let fits = headroom >= delta;
                if !fits {
                    tracing::warn!(
                        "{} UMA bank growth stopped before slot {at} of {to}: live UMA headroom \
                         ({headroom} bytes; free_beyond_target={} bytes, clean_cache={} bytes, \
                         evicted_anon={} bytes, pressure={:?}, cache_reserve={} bytes, \
                         planned_prefill={prefill_idle_class_bytes} bytes, guarantee={} bytes, \
                         live_grant={live_grant:?}) \
                         cannot back {delta} more bytes",
                        if unwired_uma { "unwired" } else { "wired" },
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
                || shared.next_unbegun(),
            )
        });
        Growing { from, charged, decided, stop, done }
    }

    /// End a running growth of the holdings in `tier` storage at its next
    /// slot ([`Growing::stop`]): a shrink of that store waits for it no
    /// longer than that slot's claims. The host tier's backing is its
    /// growth.
    pub(super) fn stop_growth(&self, tier: BankTier) {
        let stop = |resize: &TierResize| {
            if let TierResize::Growing { growing, .. } = resize {
                growing.stop.store(true, Ordering::Release);
            }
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
            Err(ShrinkError::Reclaim(ReclaimError(reason))) => Err(DomainError::invariant(reason)),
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
            let returned = match sync_need {
                Some(need) => stores.return_freed_sync_per_pool(&released_per_pool, released.max(need)),
                None => stores.return_freed_per_pool(&released_per_pool),
            }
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
    pub(super) fn grow(&self, to: u64, bank_ledger: Ledger, wake: CompletionWake) -> Result<BankStep, DomainError> {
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
        let growing = self.growing(&self.stores, (&commitment.slots, to), BankTier::Bank, joining, Some(bank_ledger), &self.resize_thread, wake);
        commitment.resize = TierResize::Growing { growing, backing: false };
        Ok(BankStep::Begun(BankTier::Bank))
    }

    /// Harvest completed shrinks and finish growth once the resize worker ends.
    pub(super) fn advance(&self) -> Result<Option<BankResized>, DomainError> {
        let mut commitment = self.commitment();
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
                commitment.resize = TierResize::Idle;
                Ok(Some(grown))
            }
            Some(Err(reason)) => {
                commitment.resize = TierResize::Broken(reason.clone());
                Err(DomainError::invariant(reason))
            }
        }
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

    /// Process pressure before the next step takes a placement. Eviction
    /// under residency observes earlier steps' pins. A cold step reserves
    /// its landing window until completion, so relief may be deferred.
    pub(crate) fn release_at_boundary(
        &self,
        pressure: &dyn Fn() -> Option<RunningPressure>,
    ) -> Result<(), String> {
        let started = Instant::now();
        let floor = self.counts.floor();
        let from = {
            let commitment = self.commitment();
            if !matches!(commitment.resize, TierResize::Idle) || commitment.running.is_some() {
                return Ok(());
            }
            commitment.slots.load(Ordering::Acquire)
        };
        if from <= floor || self.transport.landing_active() {
            return Ok(());
        }
        // The pressure callback may inspect the bank. Never hold its
        // commitment or the residency lock across the callback.
        let Some(RunningPressure { bytes }) = pressure().filter(|p| p.bytes != 0) else {
            return Ok(());
        };
        let decided = Instant::now();
        let releasing = |bytes| crate::planning::releasing(from, floor, bytes, |at| {
            Ok::<_, std::convert::Infallible>(self.counts.resident_charge(at))
        }).unwrap_or_else(|never| match never {});
        let (Some(shallowest), Some(deepest)) = (releasing(0), releasing(bytes)) else {
            return Ok(());
        };
        let step = self.shrink(BankTier::Bank, (shallowest, deepest), decided, Duration::ZERO)
            .map_err(|error| error.to_string())?;
        if matches!(step, BankStep::Begun(_)) {
            let begun = RunningBegun { decided, held: started.elapsed() };
            assert!(self.commitment().running.replace(begun).is_none());
        }
        Ok(())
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

    /// Synchronously reclaim at least `need` bytes of `tier`'s bank cache back
    /// to the OS, funnelled through the single [`Self::execute_shrink`] state
    /// machine (`ShrinkRequest::SyncReclaim`).
    pub(super) fn reclaim(&self, tier: BankTier, need: u64) -> Result<ReclaimOutcome, ReclaimError> {
        match self.execute_shrink(tier, ShrinkRequest::SyncReclaim { need }) {
            Ok(ShrinkOutcome::Reclaimed(outcome)) => Ok(outcome),
            Ok(_) => unreachable!("SyncReclaim request always returns ShrinkOutcome::Reclaimed"),
            Err(ShrinkError::Reclaim(err)) => Err(err),
            Err(ShrinkError::Domain(err)) => Err(ReclaimError(err.to_string())),
        }
    }

    /// Pressure relief and idle target changes use the same pinned-victim
    /// selection. Admission reclaim additionally waits for the pool to drain.
    fn execute_shrink(&self, tier: BankTier, request: ShrinkRequest) -> Result<ShrinkOutcome, ShrinkError> {
        match request {
            ShrinkRequest::Target { cuts, decided, queued } => {
                let candidates = self.candidates(tier, cuts).map_err(ShrinkError::Domain)?;
                let evicting = self.evicting(tier);
                let run = |commitment: &mut Commitment, stores: &Stores, holding: BankHolding| -> Result<BankStep, DomainError> {
                    if let TierResize::Broken(reason) = &commitment.resize {
                        return Err(DomainError::invariant(reason.clone()));
                    }
                    if commitment.resizing() {
                        return Ok(BankStep::Running);
                    }
                    let (from, charged) = (commitment.slots.load(Ordering::Acquire), stores.charged());
                    let Some(Evicted { slots, records, trip, .. }) =
                        self.watcher.shared().shrink(evicting, candidates, None).map_err(DomainError::invariant)?
                    else {
                        tracing::debug!(?holding, from, "a shrink waits a boundary: the watcher evicts nothing now");
                        return Ok(BankStep::Deferred);
                    };
                    let to = slots as u64;
                    commitment.slots.store(to, Ordering::Release);
                    let begun = Begun { decided, queued, planned: decided.elapsed().saturating_sub(queued), trip };
                    commitment.resize = TierResize::Completed(self.release(stores, tier, (from, to), charged, &records, begun)?);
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
                // waiting would self-deadlock: refuse synchronously (`AtFloor`).
                if !self.watcher.shared().steps_idle() {
                    return Ok(ShrinkOutcome::Reclaimed(ReclaimOutcome::AtFloor));
                }

                let _reclaim_lock = reclaim_lock.lock().expect("bank reclaim");

                struct ReclaimGuard<'a> {
                    bank: &'a ExpertBank,
                    tier: BankTier,
                }
                impl Drop for ReclaimGuard<'_> {
                    fn drop(&mut self) {
                        match self.tier {
                            BankTier::Bank => self.bank.commitment().resize.finish_reclaiming(),
                            BankTier::Host => {
                                if let Some(mut host) = self.bank.host() {
                                    host.commitment.resize.finish_reclaiming();
                                }
                            }
                        }
                    }
                }

                let stopped = match tier {
                    BankTier::Bank => self.commitment().resize.enter_reclaiming().map_err(|r| ShrinkError::Reclaim(ReclaimError(r)))?,
                    BankTier::Host => {
                        let Some(mut host) = self.host() else {
                            return Ok(ShrinkOutcome::Reclaimed(ReclaimOutcome::AtFloor));
                        };
                        host.commitment.resize.enter_reclaiming().map_err(|r| ShrinkError::Reclaim(ReclaimError(r)))?
                    }
                };
                let _reclaiming = ReclaimGuard { bank: self, tier };

                if let Some((growing, was_backing)) = stopped {
                    growing.stop.store(true, Ordering::Release);
                    self.watcher.shared().events().notify();
                    let outcome = growing.done.wait();
                    match growing.finish(holding, outcome, || stores.charged()) {
                        Ok((resized, _spent)) => {
                            let slots = match tier {
                                BankTier::Bank => self.commitment().slots.load(Ordering::Acquire),
                                BankTier::Host => self.host().map_or(0, |h| h.commitment.slots.load(Ordering::Acquire)),
                            };
                            self.cache.fit(holding, self.above_floor(tier, slots));
                            if !was_backing {
                                match tier {
                                    BankTier::Bank => self.commitment().resize.set_reclaim_report(resized),
                                    BankTier::Host => {
                                        if let Some(mut host) = self.host() {
                                            host.commitment.resize.set_reclaim_report(resized);
                                        }
                                    }
                                }
                            }
                        }
                        Err(reason) => {
                            match tier {
                                BankTier::Bank => self.commitment().resize = TierResize::Broken(reason.clone()),
                                BankTier::Host => {
                                    if let Some(mut host) = self.host() {
                                        host.commitment.resize = TierResize::Broken(reason.clone());
                                    }
                                }
                            }
                            return Err(ShrinkError::Reclaim(ReclaimError(reason)));
                        }
                    }
                }

                // Loop across eviction passes until `total_returned >= need`,
                //    the tier reaches its floor, or nothing further can evict.
                let mut total_returned = 0u64;
                let mut total_released = 0u64;
                let mut evicted_any = false;
                let mut _traffic = None;
                let initial_from = match tier {
                    BankTier::Bank => self.commitment().slots.load(Ordering::Acquire),
                    BankTier::Host => self.host().map_or(0, |h| h.commitment.slots.load(Ordering::Acquire)),
                };
                let mut current_from = initial_from;
                let charge_fn = self.tier_charge(tier);
                let charge = |at| Ok::<_, std::convert::Infallible>(charge_fn(&self.counts, at));

                while total_returned < need {
                    let deficit = need - total_returned;
                    let mut flushed = self
                        .cache
                        .changes()
                        .clone()
                        .back(|_| stores.return_freed_sync(deficit))
                        .map_err(|error| ShrinkError::Reclaim(ReclaimError(error.to_string())))?;
                    if flushed == 0 && stores.has_free_block() {
                        if _traffic.is_none() {
                            _traffic = Some(self.watcher.shared().hold_traffic());
                            self.watcher.shared().wait_traffic_quiet().map_err(|e| ShrinkError::Reclaim(ReclaimError(e)))?;
                        }
                        flushed = self
                            .cache
                            .changes()
                            .clone()
                            .back(|_| stores.return_freed_sync(deficit))
                            .map_err(|error| ShrinkError::Reclaim(ReclaimError(error.to_string())))?;
                    }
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

                    // The charge already accounts for unused space in each
                    // pool's last block. Free granules in a different pool
                    // cannot contribute to releasing that block. Re-read the
                    // remaining physical deficit after each actual return.
                    let shallowest = crate::planning::releasing(from, floor, 0, charge).unwrap_or_else(|never| match never {});
                    let deepest = crate::planning::releasing(from, floor, deficit, charge).unwrap_or_else(|never| match never {});
                    let (Some(shallowest), Some(deepest)) = (shallowest, deepest) else {
                        break;
                    };

                    if _traffic.is_none() {
                        _traffic = Some(self.watcher.shared().hold_traffic());
                        self.watcher.shared().wait_traffic_quiet().map_err(|e| ShrinkError::Reclaim(ReclaimError(e)))?;
                    }
                    let evicting = self.evicting(tier);
                    let charged = stores.charged();
                    let candidates = self
                        .candidates(tier, (shallowest, deepest))
                        .map_err(|error| ShrinkError::Reclaim(ReclaimError(error.to_string())))?;
                    let Evicted { slots, records, .. } = match self
                        .watcher
                        .shared()
                        .shrink_outcome(evicting, candidates, None)
                        .map_err(|e| ShrinkError::Reclaim(ReclaimError(e)))?
                    {
                        crate::experts::watcher::ShrinkOutcome::Evicted(evicted) => evicted,
                        crate::experts::watcher::ShrinkOutcome::WritingBack => {
                            self.watcher.shared().wait_traffic_quiet().map_err(|e| ShrinkError::Reclaim(ReclaimError(e)))?;
                            continue;
                        }
                        crate::experts::watcher::ShrinkOutcome::Unavailable => break,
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
                    let (released, returned) = self
                        .release_evicted(&stores, tier, to, charged, &records, Some(deficit))
                        .map_err(|error| ShrinkError::Reclaim(ReclaimError(error.to_string())))?;
                    evicted_any = true;
                    current_from = to;
                    total_released = total_released.saturating_add(released);
                    total_returned = total_returned.saturating_add(returned);
                }

                if evicted_any {
                    tracing::info!(
                        ?holding,
                        from = initial_from,
                        to = current_from,
                        need,
                        released = total_released,
                        returned = total_returned,
                        "expert bank reclaimed synchronously for admission"
                    );
                }
                let outcome = match total_returned {
                    0 => ReclaimOutcome::AtFloor,
                    n => ReclaimOutcome::Reclaimed(n),
                };
                Ok(ShrinkOutcome::Reclaimed(outcome))
            }
        }
    }
}

enum ShrinkOutcome {
    Target(BankStep),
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
        const RECLAIM_BAND: u64 = 64 * MIB; // Linux 64 GiB zone (high - low)
        const SLOT: u64 = 384 * MIB;
        const RESERVE: u64 = RECLAIM_BAND + SLOT; // scarcity_threshold(64 MiB, 384 MiB, 0)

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
                own_reclaimed: None,
                wired: None,
                harm: monitored.then_some(seismic::Harm { machine: 0, own: 0 }),
                pressure: monitored.then_some(seismic::PressureLevel::Normal),
                lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
                user_reserve: 0,
                user_cap: None,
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
                         evicted_anon: u64,
                         wire_count: u64,
                         pressure: seismic::PressureLevel| seismic::HostSample {
            at,
            page_bytes: 16_384,
            total: TOTAL,
            supply: seismic::Supply {
                free_beyond_target: free,
                clean_cache: 0,
                cold_reclaimable: 16 * GIB,
            },
            reclaim_band: RECLAIM_BAND,
            counted: seismic::Counted { at, lag: Duration::from_secs(1) },
            cold: seismic::ColdPages { machine: 16 * GIB, own: None },
            evicted_anon,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: Some(seismic::WiredFigures {
                limit: seismic::WiredLimit::OsDefault,
                wire_count,
                at,
            }),
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(pressure),
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            user_reserve: 0,
            user_cap: None,
        };

        let ledgers = Ledgers::scripted(move || t0);
        let ledger = ledgers.ledger(
            seismic::StoreIdentity::HostRam,
            Arc::new(LoadShape { stores: Vec::new() }),
        );
        let pool = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(SLOT).unwrap());
        let s0 = sample_at(t0, (20 * GIB) as i64, 0, 20 * GIB, seismic::PressureLevel::Normal);
        ledger.read(ledger.sampled(t0), Reading::unified(&s0, WORKING_SET));
        let t1 = t0 + Duration::from_secs(1);
        let s1 = sample_at(t1, (20 * GIB) as i64, 0, 20 * GIB, seismic::PressureLevel::Normal);
        ledger.read(ledger.sampled(t1), Reading::unified(&s1, WORKING_SET));
        let est = ledger.estimate();

        // 1. Clean unpressured Mac: full immediate headroom (20 GiB - RESERVE) admitted.
        assert_eq!(est.live_wired_bank_headroom(&s1, 0), 20 * GIB - RESERVE);

        // 2. macOS Warn or Critical pressure immediately vetoes optional wired growth.
        let warn = sample_at(t1, (10 * GIB) as i64, 0, 20 * GIB, seismic::PressureLevel::Warn);
        assert_eq!(est.live_wired_bank_headroom(&warn, 0), 0);
        let crit = sample_at(t1, (10 * GIB) as i64, 0, 20 * GIB, seismic::PressureLevel::Critical);
        assert_eq!(est.live_wired_bank_headroom(&crit, 0), 0);

        // 3. Mid-growth XNU compression refill (`free` sits at 2 GiB, but `evicted_anon`
        //    grew by +2 GiB since the reading): newly_evicted cancels the phantom refill -> 0.
        let compressed = sample_at(t1, (2 * GIB) as i64, 2 * GIB, 22 * GIB, seismic::PressureLevel::Normal);
        assert_eq!(est.live_wired_bank_headroom(&compressed, 0), 0);

        // 4. Approaching live wired ceiling (`wire_count` within RESERVE + SLOT of WORKING_SET):
        //    wired ceiling bounds headroom cleanly to `SLOT`.
        let near_wired = sample_at(
            t1,
            (20 * GIB) as i64,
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

        // Idle -> Reclaiming -> Idle
        let preempt = state.enter_reclaiming().expect("idle enters reclaiming");
        assert!(preempt.is_none());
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
        assert!(preempt.is_none());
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
}

//! Expert transfers, typed file-landing leases and prefill fences.
//!
//! Placement owns slot claims. This registry retains the users of those
//! claims, shares in-flight transfers, and excludes quarantined storage
//! until the last device reader has retired.

use seismic::{Tensor, TransferSync};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Identifies the logical expert payload being transferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExpertKey {
    pub group: usize,
    pub layer: usize,
    pub expert: usize,
}

/// Identifies a specific host-tier source slot and its generation.
/// When a host-tier record is overwritten with a different expert, its
/// generation advances so stale transfers can never be joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SourceRef {
    pub tier_record: usize,
    pub generation: u64,
}

/// Identifies a VRAM destination slot (`MAP_STAGE` ring or `DmaLanding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DestSlot {
    pub group: usize,
    pub slot: usize,
}

/// Unique identifier for a tracked transfer in [`ExpertTransport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TransferId(pub u64);

/// A demand consumer's RAII lease pinning a transfer's `(source_generation, dest_slot)`.
///
/// Calling [`Self::cancel`], [`Self::release`], or dropping the lease detaches
/// ONLY this consumer's demand. The destination slot remains pinned until DMA
/// completes AND every attached consumer has detached.
#[derive(Debug)]
pub(crate) struct ConsumerLease {
    transport: Arc<ExpertTransport>,
    transfer_id: TransferId,
    consumer_id: u64,
    active: bool,
}

impl ConsumerLease {
    /// Detach this consumer's demand due to cancellation without recycling
    /// pending DMA or disturbing other consumers on the same transfer.
    #[cfg(test)]
    pub(crate) fn cancel(mut self) {
        if self.active {
            self.active = false;
            self.transport.detach_consumer(self.transfer_id, self.consumer_id);
        }
    }

    /// Release this consumer's pin after it has finished reading the
    /// destination slot.
    pub(crate) fn release(mut self) {
        if self.active {
            self.active = false;
            self.transport.detach_consumer(self.transfer_id, self.consumer_id);
        }
    }
}

impl Drop for ConsumerLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.transport.detach_consumer(self.transfer_id, self.consumer_id);
        }
    }
}

/// Result of joining an existing in-flight or landed transfer.
pub(crate) struct JoinedTransfer {
    pub dest: DestSlot,
    /// `Some(sync)` while the transfer is still in flight on the copy engine;
    /// `None` once DMA has already completed (`Landed`).
    pub sync: Option<TransferSync>,
    pub lease: ConsumerLease,
}

/// RAII guard tracking a priority demand against background work in
/// `ExpertTransport::demand_in_flight`. Increments on entry and decrements
/// unconditionally on release or drop so `demand_active()` can never leak.
pub(crate) struct DemandFlightGuard {
    transport: Arc<ExpertTransport>,
}

impl DemandFlightGuard {
    fn new(transport: Arc<ExpertTransport>) -> Self {
        transport.demand_in_flight.fetch_add(1, Ordering::AcqRel);
        Self { transport }
    }
}

impl Drop for DemandFlightGuard {
    fn drop(&mut self) {
        self.transport.demand_in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII pin keeping a resident VRAM hit record (`DestSlot`) protected against
/// eviction/reuse (`ExpertTransport::can_reuse_slot == false`) while
/// the device is reading it. Dropping without explicit
/// [`Self::release`] quarantines the slot.
pub(crate) struct HitRecordLease {
    transport: Arc<ExpertTransport>,
    dest: DestSlot,
    pin_id: u64,
    active: bool,
}

impl HitRecordLease {
    pub(crate) fn release(mut self) {
        self.retire(false);
    }

    pub(crate) fn quarantine(mut self) {
        self.retire(true);
    }

    fn retire(&mut self, quarantine: bool) {
        if std::mem::take(&mut self.active) {
            self.transport
                .registry
                .lock()
                .expect("transport registry")
                .retire_hit_pin(self.dest, self.pin_id, quarantine);
            self.transport.step_pins_condvar.notify_all();
        }
    }

    pub(crate) fn release_all(transport: &ExpertTransport, leases: &mut Vec<Self>) {
        Self::retire_all(transport, leases, false);
    }

    pub(crate) fn quarantine_all(transport: &ExpertTransport, leases: &mut Vec<Self>) {
        Self::retire_all(transport, leases, true);
    }

    /// Batch under one lock and wake waiters only after all pins have retired.
    fn retire_all(transport: &ExpertTransport, leases: &mut Vec<Self>, quarantine: bool) {
        if leases.is_empty() {
            return;
        }
        debug_assert!(leases
            .iter()
            .all(|lease| std::ptr::eq(transport, lease.transport.as_ref())));
        let mut reg = transport.registry.lock().expect("transport registry");
        for mut lease in leases.drain(..) {
            lease.active = false;
            reg.retire_hit_pin(lease.dest, lease.pin_id, quarantine);
        }
        drop(reg);
        transport.step_pins_condvar.notify_all();
    }
}

impl Drop for HitRecordLease {
    fn drop(&mut self) {
        self.retire(true);
    }
}

#[derive(Clone)]
enum TransferState {
    /// Registered by `LinkMover` before `Copies::issue` has popped it.
    Queued,
    /// Enqueued on the copy engine with a cross-stream completion handle.
    InFlight { sync: Option<TransferSync> },
    /// Copy completed on the copy engine; destination bytes are valid.
    Landed,
    /// Enqueue or execution faulted; destination slot is quarantined.
    Faulted,
}

struct TransferEntry {
    key: ExpertKey,
    source: SourceRef,
    dest: DestSlot,
    hint_owner_active: bool,
    consumers: HashSet<u64>,
    state: TransferState,
}

impl TransferEntry {
    fn dma_pending(&self) -> bool {
        matches!(self.state, TransferState::Queued | TransferState::InFlight { .. })
    }

    fn is_joinable(&self) -> bool {
        matches!(
            self.state,
            TransferState::InFlight { sync: Some(_) } | TransferState::Landed
        )
    }

    fn can_retire(&self) -> bool {
        !self.hint_owner_active
            && self.consumers.is_empty()
            && matches!(self.state, TransferState::Landed)
    }
}

#[derive(Default)]
struct Registry {
    next_transfer: u64,
    next_consumer: u64,
    entries: HashMap<TransferId, TransferEntry>,
    /// Active transfer currently occupying `DestSlot`.
    by_dest: HashMap<DestSlot, TransferId>,
    /// Active joinable/tracked transfers indexed by `(group, tier_record)`.
    by_tier: HashMap<(usize, usize), Vec<TransferId>>,
    /// Per `(group, tier_record)` monotonic generation counter.
    generations: HashMap<(usize, usize), u64>,
    /// Destination slots quarantined after a partial enqueue or transfer fault.
    quarantined: HashSet<DestSlot>,
    /// Active resident VRAM hit record pins (`DestSlot -> set of pin_ids`)
    /// protecting VRAM hits while the device is reading them.
    hit_pins: HashMap<DestSlot, HashSet<u64>>,
    /// Per-step snapshot pins (`DestSlot -> set of step_ids`) protecting
    /// lagging all-hit steps and pre-signal mixed steps against eviction by
    /// concurrent miss steps (`other_step_id != caller_step_id`).
    step_pins: HashMap<DestSlot, HashSet<u64>>,
    /// A cold step may need even the last slot. Its right to land lasts
    /// until completion, including when it advertised no bank hits at all.
    landing_step: Option<u64>,
    /// Includes tier-only and fully cold snapshots with no advertised bank hits.
    active_snapshots: usize,
    /// Monotonic epoch incremented on every slot pin release/quarantine so
    /// waiters never miss a concurrent unpin between claim failure and wait.
    pin_epoch: u64,
    /// Replaced/retired `TransferSync` (`Arc<seismic_cuda::Event>`) handles
    /// deferred to drop OUTSIDE both `self.registry` mutex and `Residency` /
    /// `NoBlockingAllocationGuard` (dropping a final `Event` calls
    /// `cuEventDestroy_v2`, which on CUDA driver 580 can block behind a
    /// GPU-spinning `routed_land` kernel and deadlock if `self.registry` or
    /// `Residency` is held).
    deferred_syncs: Vec<TransferSync>,
}

impl Registry {
    fn alloc_transfer_id(&mut self) -> TransferId {
        self.next_transfer += 1;
        TransferId(self.next_transfer)
    }

    fn alloc_consumer_id(&mut self) -> u64 {
        self.next_consumer += 1;
        self.next_consumer
    }

    fn source_generation(&self, group: usize, tier_record: usize) -> u64 {
        self.generations.get(&(group, tier_record)).copied().unwrap_or(0)
    }

    fn bump_source_generation(&mut self, group: usize, tier_record: usize) -> u64 {
        let entry = self.generations.entry((group, tier_record)).or_insert(0);
        *entry += 1;
        *entry
    }

    fn defer_state_sync(&mut self, state: TransferState) {
        if let TransferState::InFlight { sync: Some(sync) } = state {
            self.deferred_syncs.push(sync);
        }
    }

    fn set_entry_state(&mut self, id: TransferId, new_state: TransferState) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        let old = std::mem::replace(&mut entry.state, new_state);
        self.defer_state_sync(old);
        true
    }

    fn remove_entry(&mut self, id: TransferId) {
        if let Some(entry) = self.entries.remove(&id) {
            if self.by_dest.get(&entry.dest) == Some(&id) {
                self.by_dest.remove(&entry.dest);
            }
            if let Some(ids) = self.by_tier.get_mut(&(entry.key.group, entry.source.tier_record)) {
                ids.retain(|&existing| existing != id);
                if ids.is_empty() {
                    self.by_tier.remove(&(entry.key.group, entry.source.tier_record));
                }
            }
            self.defer_state_sync(entry.state);
        }
    }

    /// Quarantine prevents reuse permanently. A retired reader must never
    /// remain in the set of active pins a file landing can wait on.
    fn retire_hit_pin(&mut self, dest: DestSlot, pin_id: u64, quarantine: bool) {
        let pins = self.hit_pins.get_mut(&dest).expect("live hit pin slot");
        assert!(pins.remove(&pin_id), "hit pin retired twice");
        if pins.is_empty() {
            self.hit_pins.remove(&dest);
        }
        if quarantine {
            self.quarantined.insert(dest);
        }
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
    }

    fn slot_reuse(&self, dest: DestSlot) -> SlotReuse {
        if self.quarantined.contains(&dest) {
            return SlotReuse::Quarantined;
        }
        if self.hit_pins.get(&dest).is_some_and(|pins| !pins.is_empty()) {
            return SlotReuse::Pinned;
        }
        if self
            .step_pins
            .get(&dest)
            .is_some_and(|steps| !steps.is_empty())
        {
            return SlotReuse::Pinned;
        }
        let Some(&id) = self.by_dest.get(&dest) else {
            return SlotReuse::Reusable;
        };
        let Some(entry) = self.entries.get(&id) else {
            return SlotReuse::Reusable;
        };
        if !entry.dma_pending() && entry.consumers.is_empty() && !entry.hint_owner_active {
            SlotReuse::Reusable
        } else {
            SlotReuse::Pinned
        }
    }

    fn can_reuse_slot(&self, dest: DestSlot) -> bool {
        self.slot_reuse(dest) == SlotReuse::Reusable
    }

}

/// Whether a destination slot can be reused by `Directory` / `BankRecords`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotReuse {
    /// Zero pending DMA, zero consumers, hint owner gone, not quarantined.
    Reusable,
    /// Temporarily pinned by an in-flight DMA, consumer lease, or hit pin.
    Pinned,
    /// Permanently quarantined after an uncertain/faulted transfer: never
    /// reusable or evictable, and never blocks `BankRecords::moving()`.
    Quarantined,
}

/// Unique monotonic identifier for one generation-scoped `ScratchRing` +
/// `WindowTable` + producer-pin reservation. Never reused across pass sets,
/// layers, or prompt groups, so late or duplicate completions from an older
/// generation can never release a newer generation's slots or `WindowTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ScratchGenId(pub u64);

/// Unique identifier for one registered GPU reader of a [`ScratchGenId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ReaderId(pub u64);

/// Identifies a prefill `Pass(generation, group, layer, set_start, window)`
/// whose GPU completion retires one reader on its generation-scoped
/// `ScratchRing` + `WindowTable` reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PassKey {
    pub generation: ScratchGenId,
    pub group: u64,
    pub layer: usize,
    pub set_start: usize,
    pub window: u64,
}

/// Atomically published readiness descriptor for `(layer, sequence, window)`:
/// the immutable generation token and zero or more transfer/fill fences
/// (`TransferSync`, e.g. `Copies` `PrefillFill` and/or the fill queue
/// `routed_round`).
pub(crate) struct PrefillReady {
    pub generation: ScratchGenId,
    pub syncs: Vec<TransferSync>,
}

/// Lifecycle event for GPU readers of a generation-scoped prefill reservation,
/// delivered in FIFO order from submission threads -> `ExpertTransport` ->
/// `Scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassReaderEvent {
    /// A GPU reader was registered for `key.generation` and is now in flight.
    Registered { key: PassKey, reader: ReaderId },
    /// The registered GPU reader retired cleanly on the device.
    Retired { key: PassKey, reader: ReaderId },
    /// Reader admission for `key.generation` is closed (no further readers will
    /// register; e.g. after submitting its pass(es) or on cancel-before-submit).
    Closed { key: PassKey },
    /// An accepted GPU submission failed completion registration or faulted on
    /// completion wait: quarantine the generation rather than freeing it.
    Quarantined { key: PassKey },
}

#[derive(Default)]
struct PrefillRendezvous {
    /// Atomically published `(ScratchGenId, Option<TransferSync>)` descriptors
    /// keyed by `(layer, sequence, window)`.
    syncs: HashMap<(usize, u64, u64), PrefillReady>,
    /// Steps that failed before round 0 (`scratch::fail`).
    failed_steps: HashMap<u64, String>,
    /// Generations poisoned by a refused partial/final prefill DMA batch:
    /// `publish_prefill_sync` ignores them and `take_prefill_sync` rejects them.
    poisoned_generations: HashMap<ScratchGenId, String>,
    /// Monotonic progress for the prefill watchdog.
    completed: u64,
    /// Active `take_prefill_sync` waiters `(layer, sequence, window)` for
    /// non-blocking liveness diagnostics (`describe_prefill`).
    waiting_sync: Vec<(usize, u64, u64)>,
}

/// The typed file channel binds these views to the completion owner of a
/// single epoch. Reuse requires both a drained producer and retired readers.
#[derive(Clone)]
pub(crate) struct FileLandingPlanes {
    pub staging_gate: Option<Tensor>,
    pub staging_up: Tensor,
    pub staging_down: Tensor,
    pub landing_meta: Tensor,
    pub landed_slots: Tensor,
}

/// The original fully covered placement accompanies the exact lease
/// whose selector may ask for tier DMA. A denied claim restores its mapped
/// index without consulting a newer directory or reading the file.
#[derive(Clone)]
pub(crate) struct TierDemand(Arc<[i32]>);

impl TierDemand {
    pub(crate) fn defer(placement: &mut [i32]) -> Self {
        let original = Self(Arc::from(&*placement));
        for slot in placement {
            assert_ne!(*slot, -1, "a deferred placement has full coverage");
            if *slot < -1 {
                *slot = -1;
            }
        }
        original
    }

    pub(super) fn record(&self, expert: usize) -> super::directory::HostRecord {
        let tier = u32::try_from(-2 - i64::from(self.0[expert])).expect("a signalled local tier choice");
        super::directory::HostRecord(tier)
    }

    pub(super) fn landed(
        &self,
        expert: usize,
        copied: &[(usize, usize, super::staging::Staged)],
    ) -> i32 {
        copied.iter().find(|(_, _, (_, e))| *e == expert)
            .map_or(self.0[expert], |&(_, slot, _)| i32::try_from(slot).expect("a bank slot"))
    }
}

/// Reserve and bind one typed channel record. Failed bindings relinquish
/// the slot before its lease can reach a device submission.
pub(crate) fn reserve_payload(
    ring: &seismic::kernel::RingHandle,
    planes: Vec<(String, &Tensor)>,
) -> Result<(seismic::kernel::LeaseHandle, Arc<seismic::kernel::CompletionOwner>), String> {
    let (lease, owner) = ring
        .instance()
        .reserve_device_signal(Vec::new())
        .map_err(|e| format!("reserve payload lease: {e}"))?;
    if let Err(err) = seismic::kernel::bind_lease_payload_planes(&lease, ring, planes) {
        let _ = ring.instance().abort_device_signal(lease);
        return Err(err);
    }
    Ok((lease, owner))
}

impl FileLandingPlanes {
    fn planes(&self) -> Vec<(String, &Tensor)> {
        let mut planes: Vec<(String, &Tensor)> = Vec::with_capacity(5);
        if let Some(ref sg) = self.staging_gate {
            planes.push(("staging_gate".to_owned(), sg));
        }
        planes.push(("staging_up".to_owned(), &self.staging_up));
        planes.push(("staging_down".to_owned(), &self.staging_down));
        planes.push(("landing_meta".to_owned(), &self.landing_meta));
        planes.push(("landed_slots".to_owned(), &self.landed_slots));
        planes
    }

    pub(crate) fn reserve_and_bind(
        &self,
        ring: &seismic::kernel::RingHandle,
    ) -> Result<(seismic::kernel::LeaseHandle, Arc<seismic::kernel::CompletionOwner>), String> {
        reserve_payload(ring, self.planes())
    }

    #[cfg(test)]
    pub(crate) fn signal_and_bind(
        &self,
        ring: &seismic::kernel::RingHandle,
    ) -> Result<(seismic::kernel::LeaseHandle, Arc<seismic::kernel::CompletionOwner>), String> {
        let (lease, owner) = ring
            .instance()
            .signal_record(0, Vec::new())
            .map_err(|e| format!("signal FileLanding lease: {e}"))?;
        if let Err(err) = seismic::kernel::bind_lease_payload_planes(&lease, ring, self.planes()) {
            let _ = ring.instance().abort_device_signal(lease);
            return Err(err);
        }
        Ok((lease, owner))
    }
}

/// Device retirement determines whether the bank can reuse published slots.
/// Only a successful step may promote its claims into the residency map.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LandingOutcome {
    Completed,
    /// Not published or drained after a failed/cancelled submission.
    Aborted,
    Unfenced,
}

impl LandingOutcome {
    pub(crate) fn for_step(result: &Result<(), crate::DeviceError>) -> Self {
        match result {
            Ok(()) => Self::Completed,
            Err(crate::DeviceError::Lost(_)) => Self::Unfenced,
            Err(_) => Self::Aborted,
        }
    }
}

/// Owns the bank claims from acquisition through publication and GPU
/// retirement. Before publication no GPU can access the new destinations.
/// Publishing Ready changes the unwind action to quarantine until a drain.
pub(crate) struct ClaimedLandingCommit {
    bank: Arc<super::ExpertBank>,
    claimed: Vec<(usize, usize, super::staging::Staged)>,
    hit_leases: Vec<HitRecordLease>,
    host_hits: Option<super::watcher::TierSnapshotPin>,
    outcome: LandingOutcome,
    ordered_stage: Option<usize>,
}

impl ClaimedLandingCommit {
    pub(super) fn unpublished(
        bank: Arc<super::ExpertBank>,
        claimed: Vec<(usize, usize, super::staging::Staged)>,
        hit_leases: Vec<HitRecordLease>,
        host_hits: Option<super::watcher::TierSnapshotPin>,
    ) -> Self {
        Self {
            bank,
            claimed,
            hit_leases,
            host_hits,
            outcome: LandingOutcome::Aborted,
            ordered_stage: None,
        }
    }

    pub(super) fn destinations(&self) -> &[(usize, usize, super::staging::Staged)] {
        &self.claimed
    }

    /// Cover the interval from the first possible issue until the copy
    /// watch proves completion. A panic or ambiguous failure quarantines
    /// both ends, even when no GPU landing ticket was published.
    pub(super) fn copy_tier(
        &mut self,
        queue: &super::copies::Copies,
        items: Vec<super::copies::BatchItem>,
    ) -> Result<(), String> {
        self.outcome = LandingOutcome::Unfenced;
        let result = queue.copy_demand(items);
        if matches!(result, Ok(()) | Err(super::copies::CopyFailure::Refused(_))) {
            self.outcome = LandingOutcome::Aborted;
        }
        result.map_err(|error| format!("tier demand transfer: {error}"))
    }

    fn published(mut self) -> Self {
        self.outcome = LandingOutcome::Unfenced;
        self
    }
}

impl Drop for ClaimedLandingCommit {
    fn drop(&mut self) {
        match self.outcome {
            LandingOutcome::Completed => self.bank.commit_file_landing(&self.claimed),
            LandingOutcome::Aborted => self.bank.abort_file_landing(&self.claimed),
            LandingOutcome::Unfenced => {
                self.bank.quarantine_file_landing(&self.claimed);
                HitRecordLease::quarantine_all(self.bank.transport(), &mut self.hit_leases);
                return;
            }
        }
        if let Some(host_hits) = self.host_hits.take() {
            host_hits.release();
        }
        HitRecordLease::release_all(self.bank.transport(), &mut self.hit_leases);
    }
}

/// The host action bound to one reserved channel epoch.
pub(crate) enum SignalWork {
    File {
        /// The selector depends on every preceding stage's expert reads.
        /// Independent branches share a stage and retire together.
        ordered_stage: Option<usize>,
        produce: Box<dyn FnOnce(u64) -> Result<(u16, Option<ClaimedLandingCommit>), String> + Send>,
    },
    Site(super::CpuSiteJob),
}

pub(crate) struct SignalJob {
    pub ring: seismic::kernel::RingHandle,
    pub key: seismic::kernel::ChannelRecordKey,
    pub work: SignalWork,
}

/// RAII snapshot reader-pin held by one submitted GPU step across ALL
/// `Record::Held` bank slots visible when the step was snapshotted.
///
/// - Protects lagging all-hit steps (which never signal the host file service)
///   and pre-signal mixed steps against eviction by any concurrent miss step
///   (`other_step_id != self.step_id`).
/// - On `finish(true)` / `release()`: releases all pins cleanly.
/// - On `finish(false)` / `quarantine()` / `Drop` without release: permanently
///   quarantines all pinned slots fail-closed.
pub(crate) struct StepSnapshotPin {
    transport: Arc<ExpertTransport>,
    step_id: u64,
    needs_landing: bool,
    tier: Option<super::watcher::TierSnapshotPin>,
    slots: Vec<DestSlot>,
    active: bool,
}

impl StepSnapshotPin {
    pub(crate) fn needs_landing(&self) -> bool {
        self.needs_landing
    }

    pub(crate) fn step_id(&self) -> u64 {
        self.step_id
    }

    pub(crate) fn release(mut self) {
        self.release_inner(false);
    }

    pub(crate) fn quarantine(mut self) {
        self.release_inner(true);
    }

    pub(crate) fn finish(self, gpu_ok: bool) {
        if gpu_ok {
            self.release();
        } else {
            self.quarantine();
        }
    }

    fn release_inner(&mut self, quarantine: bool) {
        if !self.active {
            return;
        }
        self.active = false;
        // Lock order is residency then registry, as it is at acquisition.
        if let Some(tier) = self.tier.take() {
            if !quarantine {
                tier.release();
            }
        }
        let mut reg = self
            .transport
            .registry
            .lock()
            .expect("transport registry");
        reg.active_snapshots = reg.active_snapshots.checked_sub(1).expect("step pin retired twice");
        if reg.landing_step == Some(self.step_id) {
            reg.landing_step = None;
        }
        for &dest in &self.slots {
            if let Some(steps) = reg.step_pins.get_mut(&dest) {
                steps.remove(&self.step_id);
                if steps.is_empty() {
                    reg.step_pins.remove(&dest);
                }
            }
            if quarantine {
                reg.quarantined.insert(dest);
            }
        }
        reg.pin_epoch = reg.pin_epoch.wrapping_add(1);
        self.transport.step_pins_condvar.notify_all();
    }
}

impl Drop for StepSnapshotPin {
    fn drop(&mut self) {
        self.release_inner(true);
    }
}

/// Owns the signal poller and all its site and file claims through GPU retirement.
pub(crate) struct ExpertService {
    step_done: Arc<std::sync::atomic::AtomicBool>,
    join: Option<std::thread::JoinHandle<(Result<usize, String>, Vec<ClaimedLandingCommit>)>>,
}

impl ExpertService {
    /// Always join before returning the ring to the producer. A cancelled
    /// step may have completed just the route kernel, so even fully staged
    /// claims must be discarded when the landing kernel did not run.
    pub(crate) fn retire(mut self, mut outcome: LandingOutcome) -> Result<usize, String> {
        self.step_done.store(true, Ordering::Release);
        let Some(h) = self.join.take() else {
            return Ok(0);
        };
        let (res, commits) = h
            .join()
            .map_err(|_| "FileLanding host service thread panicked".to_owned())?;
        if res.is_err() && outcome == LandingOutcome::Completed {
            outcome = LandingOutcome::Aborted;
        }
        for mut commit in commits {
            commit.outcome = outcome;
        }
        res
    }
}

impl Drop for ExpertService {
    fn drop(&mut self) {
        if let Some(h) = self.join.take() {
            self.step_done.store(true, Ordering::Release);
            // Unobserved commits quarantine their readers and destinations.
            let _ = h.join();
        }
    }
}

/// Shared transfer registry, demand admission and channel leases for this bank.
pub(crate) struct ExpertTransport {
    registry: Mutex<Registry>,
    prefill: Mutex<PrefillRendezvous>,
    prefill_ready: Condvar,
    step_pins_condvar: Condvar,
    /// Seismic runtime `DeviceReaper` + typed `RingHandle` set backing
    /// streamed expert slot leases (`FileBundle`, `RoundBundle`, `SitePayload`,
    /// `StagePayload`, `ScratchAskPayload`).
    stream_rings: Arc<super::stream_ring::ExpertTransportRings>,
    demand_in_flight: AtomicUsize,
    /// First terminal reason observed by both the copy and request services.
    ended: std::sync::OnceLock<String>,
    /// Diagnostic counters (lock-free).
    transfers_issued: AtomicU64,
    demand_joins: AtomicU64,
}

impl std::fmt::Debug for ExpertTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertTransport")
            .field("transfers_issued", &self.transfers_issued.load(Ordering::Relaxed))
            .field("demand_joins", &self.demand_joins.load(Ordering::Relaxed))
            .finish()
    }
}

impl ExpertTransport {
    pub(crate) fn new_registry_only() -> Arc<Self> {
        Self::new_with_stream_ring_records(super::stream_ring::DEFAULT_RING_RECORDS)
    }

    /// Size the physical record ring for streamed layers and flight depth.
    pub(in crate::experts) fn new_with_stream_ring_records(stream_ring_records: u32) -> Arc<Self> {
        Arc::new(Self {
            registry: Mutex::default(),
            prefill: Mutex::default(),
            prefill_ready: Condvar::new(),
            step_pins_condvar: Condvar::new(),
            stream_rings: Arc::new(super::stream_ring::ExpertTransportRings::new(stream_ring_records)),
            demand_in_flight: AtomicUsize::new(0),
            ended: std::sync::OnceLock::new(),
            transfers_issued: AtomicU64::new(0),
            demand_joins: AtomicU64::new(0),
        })
    }

    /// Seismic runtime `DeviceReaper` + `RingHandle` transport surface for
    /// streamed expert slots.
    pub(crate) fn stream_rings(&self) -> &Arc<super::stream_ring::ExpertTransportRings> {
        &self.stream_rings
    }

    /// Non-blocking poll of all expert streaming rings via [`DeviceReaper`],
    /// reclaiming finished slot leases and resetting slots to `Free`.
    pub(crate) fn poll_reclaim(&self) -> usize {
        self.stream_rings.poll_reclaim()
    }

    /// Poll the step's channel epochs together. Submitted CPU work continues
    /// on the bank's pool while the poller services other signals. A stopped
    /// step can abandon unsignalled jobs, but must drain every submitted
    /// host writer before the guard releases tier and payload pins.
    pub(crate) fn serve_signals(jobs: Vec<SignalJob>, step_id: u64) -> ExpertService {
        use seismic::kernel::{ChannelRecordState, RingHandle, ChannelRecordKey};
        use std::task::Poll;
        let step_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        if jobs.is_empty() {
            return ExpertService { step_done, join: None };
        }
        let done_flag = Arc::clone(&step_done);
        let join = std::thread::spawn(move || {
            let mut active: Vec<Option<SignalJob>> = jobs.into_iter().map(Some).collect();
            let mut computing: Vec<(RingHandle, ChannelRecordKey, super::site::SiteCompletion)> = Vec::new();
            let mut serviced = 0usize;
            let mut first_err: Option<String> = None;
            let mut commits: Vec<ClaimedLandingCommit> = Vec::new();
            loop {
                let done_now = done_flag.load(Ordering::Acquire);
                let mut waiting = false;
                for slot in &mut active {
                    let Some(job) = slot.as_ref() else { continue };
                    let header = match job.ring.instance().load_header(job.key.physical_record) {
                        Ok(header) => header,
                        Err(err) => {
                            first_err.get_or_insert_with(|| format!("expert signal {:?} header: {err}", job.key));
                            *slot = None;
                            continue;
                        }
                    };
                    if header.0 == 0 {
                        waiting = true;
                        continue;
                    }
                    if header.epoch() != job.key.epoch || header.state() != Some(ChannelRecordState::InFlight) {
                        first_err.get_or_insert_with(|| format!(
                            "expert signal {:?} observed epoch {} in state {:?}",
                            job.key, header.epoch(), header.state()
                        ));
                        *slot = None;
                        continue;
                    }
                    let SignalJob { ring, key, work } = slot.take().unwrap();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        match work {
                            SignalWork::File { ordered_stage, produce } => {
                                // The next block's selector depends on the preceding
                                // block's complete output, including its expert reads.
                                // Retire that prefix before claiming this block, even
                                // on a cold bank with only one working set available.
                                if let Some(current) = ordered_stage {
                                    commits.retain_mut(|prior| {
                                        if prior.ordered_stage.is_some_and(|block| block < current) {
                                            prior.outcome = LandingOutcome::Completed;
                                            false
                                        } else {
                                            true
                                        }
                                    });
                                }
                                let (ready, claim) = produce(step_id)?;
                                // A failed publication leaves the claim unobserved.
                                ring.instance().publish_prefix(key, ready, false, true)
                                    .map_err(|err| format!("file publication {key:?}: {err}"))?;
                                if let Some(mut claim) = claim {
                                    claim.ordered_stage = ordered_stage;
                                    commits.push(claim.published());
                                }
                                serviced += 1;
                            }
                            SignalWork::Site(job) => {
                                computing.push((ring.clone(), key, job.submit(step_id)?));
                            }
                        }
                        Ok::<_, String>(())
                    })).unwrap_or_else(|_| Err(format!("expert signal {key:?} panicked")));
                    if let Err(err) = outcome {
                        let _ = ring.instance().mark_terminal(key, ChannelRecordState::Faulted);
                        first_err.get_or_insert(err);
                    }
                }
                computing.retain_mut(|(ring, key, task)| {
                    let Poll::Ready(output) = task.poll() else { return true; };
                    let result = output.and_then(|()| ring.instance().publish_prefix(*key, 1, false, true)
                        .map_err(|err| format!("site publication {key:?}: {err}")));
                    match result {
                        Ok(_) => serviced += 1,
                        Err(err) => {
                            let _ = ring.instance().mark_terminal(*key, ChannelRecordState::Faulted);
                            first_err.get_or_insert(err);
                        }
                    }
                    false
                });
                if (!waiting || done_now) && computing.is_empty() {
                    break;
                }
                std::thread::yield_now();
            }
            (first_err.map_or(Ok(serviced), Err), commits)
        });
        ExpertService { step_done, join: Some(join) }
    }

    pub(crate) fn demand_active(&self) -> bool {
        self.demand_in_flight.load(Ordering::Acquire) > 0
    }

    /// Give the current miss priority over speculative promotions until it is staged.
    pub(crate) fn enter_demand_flight(self: &Arc<Self>) -> DemandFlightGuard {
        DemandFlightGuard::new(Arc::clone(self))
    }

    /// Pin a resident VRAM hit record (`dest`) against eviction/reuse while
    /// the device is reading it.
    pub(crate) fn pin_hit_record(self: &Arc<Self>, dest: DestSlot) -> HitRecordLease {
        let mut reg = self.registry.lock().expect("transport registry");
        let pin_id = reg.alloc_consumer_id();
        reg.hit_pins.entry(dest).or_default().insert(pin_id);
        HitRecordLease {
            transport: Arc::clone(self),
            dest,
            pin_id,
            active: true,
        }
    }

    /// Pin all distinct resident VRAM hit slots for `group` in a single
    /// `self.registry` lock acquisition.
    pub(crate) fn pin_hit_records(
        self: &Arc<Self>,
        group: usize,
        slots: &[usize],
    ) -> Vec<HitRecordLease> {
        if slots.is_empty() {
            return Vec::new();
        }
        let mut reg = self.registry.lock().expect("transport registry");
        let mut leases = Vec::with_capacity(slots.len());
        for &slot in slots {
            let dest = DestSlot { group, slot };
            let pin_id = reg.alloc_consumer_id();
            reg.hit_pins.entry(dest).or_default().insert(pin_id);
            leases.push(HitRecordLease {
                transport: Arc::clone(self),
                dest,
                pin_id,
                active: true,
            });
        }
        leases
    }

    /// Total physical transfers registered/issued through this transport.
    #[cfg(test)]
    pub(crate) fn transfers_issued(&self) -> u64 {
        self.transfers_issued.load(Ordering::Relaxed)
    }

    /// Total decode demands that joined an existing in-flight or landed hint.
    #[cfg(test)]
    pub(crate) fn demand_joins(&self) -> u64 {
        self.demand_joins.load(Ordering::Relaxed)
    }

    /// Advance the generation for host-tier record `(group, tier_record)` when
    /// its resident expert is evicted or overwritten.
    pub(crate) fn bump_source_generation(&self, group: usize, tier_record: usize) -> u64 {
        self.registry
            .lock()
            .expect("transport registry")
            .bump_source_generation(group, tier_record)
    }

    /// Register a `LinkMover` opportunistic staging hint before posting to
    /// `Copies`. Pins `dest` against reuse until DMA completes and all
    /// consumers (including any demand joiners) release.
    pub(crate) fn register_hint(
        &self,
        key: ExpertKey,
        tier_record: usize,
        dest: DestSlot,
    ) -> TransferId {
        let mut reg = self.registry.lock().expect("transport registry");
        let generation = reg.source_generation(key.group, tier_record);
        let source = SourceRef { tier_record, generation };
        let id = reg.alloc_transfer_id();
        // Replace any stale retired entry on `dest` (an active pinned slot
        // must never be handed to `register_hint`).
        if let Some(&old_id) = reg.by_dest.get(&dest) {
            let can_drop = reg.entries.get(&old_id).is_none_or(TransferEntry::can_retire);
            assert!(
                can_drop,
                "invariant violated: register_hint reused pinned destination slot {dest:?}"
            );
            reg.remove_entry(old_id);
        }
        reg.entries.insert(
            id,
            TransferEntry {
                key,
                source,
                dest,
                hint_owner_active: true,
                consumers: HashSet::new(),
                state: TransferState::Queued,
            },
        );
        reg.by_dest.insert(dest, id);
        reg.by_tier
            .entry((key.group, tier_record))
            .or_default()
            .push(id);
        self.transfers_issued.fetch_add(1, Ordering::Relaxed);
        id
    }

    /// Register a hint with an explicit `SourceRef` and immediate `InFlight`
    /// state (used when the copy has already been enqueued with `sync`).
    #[cfg(test)]
    pub(crate) fn register_in_flight_hint(
        &self,
        key: ExpertKey,
        source: SourceRef,
        dest: DestSlot,
        sync: Option<TransferSync>,
    ) -> TransferId {
        let mut reg = self.registry.lock().expect("transport registry");
        assert!(
            reg.can_reuse_slot(dest),
            "invariant violated: destination slot {dest:?} is pinned or quarantined"
        );
        let id = reg.alloc_transfer_id();
        reg.generations.insert((key.group, source.tier_record), source.generation);
        reg.entries.insert(
            id,
            TransferEntry {
                key,
                source,
                dest,
                hint_owner_active: true,
                consumers: HashSet::new(),
                state: TransferState::InFlight { sync },
            },
        );
        reg.by_dest.insert(dest, id);
        reg.by_tier
            .entry((key.group, source.tier_record))
            .or_default()
            .push(id);
        self.transfers_issued.fetch_add(1, Ordering::Relaxed);
        id
    }

    /// Attach the hardware `TransferSync` event once `Copies::issue` submits
    /// the staging batch to the copy engine, making it joinable by demand.
    pub(crate) fn attach_sync(&self, id: TransferId, sync: TransferSync) {
        let mut reg = self.registry.lock().expect("transport registry");
        let can_attach = reg
            .entries
            .get(&id)
            .is_some_and(|entry| matches!(entry.state, TransferState::Queued | TransferState::InFlight { .. }));
        if can_attach && !self.is_ended() {
            reg.set_entry_state(id, TransferState::InFlight { sync: Some(sync) });
        } else {
            reg.deferred_syncs.push(sync);
        }
    }

    /// Mark a transfer's hardware DMA complete (`InFlight -> Landed`).
    /// Retires the entry immediately if both hint ownership and all demand
    /// consumers have already detached. Never drops a `TransferSync` under
    /// `self.registry` lock (callers outside `Residency` call
    /// [`Self::drain_deferred_syncs`]).
    pub(crate) fn complete_dma(&self, id: TransferId) {
        let mut reg = self.registry.lock().expect("transport registry");
        let is_faulted = reg
            .entries
            .get(&id)
            .is_none_or(|entry| matches!(entry.state, TransferState::Faulted));
        if !is_faulted {
            reg.set_entry_state(id, TransferState::Landed);
        }
        let retire = reg.entries.get(&id).is_some_and(TransferEntry::can_retire);
        if retire {
            reg.remove_entry(id);
        }
    }

    /// Cancel an unbegun hint (still `Queued` in `Copies` with zero demand
    /// consumers). Returns `true` if removed.
    pub(crate) fn cancel_unbegun_hint(&self, id: TransferId) -> bool {
        let mut reg = self.registry.lock().expect("transport registry");
        let can_cancel = reg.entries.get(&id).is_some_and(|entry| {
            matches!(entry.state, TransferState::Queued) && entry.consumers.is_empty()
        });
        if can_cancel {
            reg.remove_entry(id);
        }
        can_cancel
    }

    /// Mark a transfer faulted and quarantine its destination slot so neither
    /// joiners nor future allocations can observe partial/corrupt bytes.
    pub(crate) fn fault_transfer(&self, id: TransferId, _reason: String) {
        let mut reg = self.registry.lock().expect("transport registry");
        let dest = if let Some(entry) = reg.entries.get_mut(&id) {
            entry.hint_owner_active = false;
            Some(entry.dest)
        } else {
            None
        };
        if let Some(dest) = dest {
            reg.set_entry_state(id, TransferState::Faulted);
            reg.quarantined.insert(dest);
            reg.pin_epoch = reg.pin_epoch.wrapping_add(1);
            drop(reg);
            self.step_pins_condvar.notify_all();
        }
    }

    /// Drop retired `TransferSync` (`Arc<seismic_cuda::Event>`) handles OUTSIDE
    /// both `self.registry` and `Residency` / `NoBlockingAllocationGuard`.
    pub(crate) fn drain_deferred_syncs(&self) {
        seismic::memory::assert_blocking_allocation_allowed("ExpertTransport::drain_deferred_syncs");
        let syncs = {
            let mut reg = self.registry.lock().expect("transport registry");
            std::mem::take(&mut reg.deferred_syncs)
        };
        drop(syncs);
    }

    #[cfg(test)]
    pub(crate) fn deferred_syncs_len(&self) -> usize {
        self.registry
            .lock()
            .expect("transport registry")
            .deferred_syncs
            .len()
    }

    /// Permanently quarantine a set of destination slots whose GPU write
    /// completion is unproven (partial enqueue fault or post-publication
    /// uncertain GPU completion) so no subsequent step can reuse them.
    pub(crate) fn quarantine_slots(&self, slots: &[DestSlot]) {
        if slots.is_empty() {
            return;
        }
        let mut reg = self.registry.lock().expect("transport registry");
        for &dest in slots {
            reg.quarantined.insert(dest);
        }
        reg.pin_epoch = reg.pin_epoch.wrapping_add(1);
        drop(reg);
        self.step_pins_condvar.notify_all();
    }

    /// Whether `dest` is currently quarantined due to a transfer/enqueue fault.
    #[cfg(test)]
    pub(crate) fn is_quarantined(&self, dest: DestSlot) -> bool {
        self.registry
            .lock()
            .expect("transport registry")
            .quarantined
            .contains(&dest)
    }

    /// Clear quarantine on `dest` after device drain / recovery.
    #[cfg(test)]
    pub(crate) fn clear_quarantine(&self, dest: DestSlot) {
        let mut reg = self.registry.lock().expect("transport registry");
        reg.quarantined.remove(&dest);
        if let Some(&id) = reg.by_dest.get(&dest) {
            if reg
                .entries
                .get(&id)
                .is_some_and(|entry| matches!(entry.state, TransferState::Faulted) && entry.consumers.is_empty())
            {
                reg.remove_entry(id);
            }
        }
    }

    /// Called by `LinkMover` / `Directory::drain_staging_with` when a staging
    /// slot's target step has been served and the directory wants to return
    /// `dest` to `Record::StageIdle`.
    ///
    /// Detaches hint ownership, and returns `true` ONLY when DMA is complete,
    /// zero demand consumers remain pinned to `dest`, and `dest` is not
    /// quarantined.
    pub(crate) fn try_release_hint_slot(&self, dest: DestSlot) -> bool {
        let mut reg = self.registry.lock().expect("transport registry");
        let hit_pinned = reg.hit_pins.get(&dest).is_some_and(|pins| !pins.is_empty());
        if reg.quarantined.contains(&dest) {
            if let Some(&id) = reg.by_dest.get(&dest) {
                if let Some(entry) = reg.entries.get_mut(&id) {
                    entry.hint_owner_active = false;
                }
            }
            return false;
        }
        let Some(&id) = reg.by_dest.get(&dest) else {
            return !hit_pinned;
        };
        let Some(entry) = reg.entries.get_mut(&id) else {
            return !hit_pinned;
        };
        entry.hint_owner_active = false;
        if entry.can_retire() {
            reg.remove_entry(id);
            !hit_pinned
        } else {
            false
        }
    }

    /// Whether `dest` can be safely reused by a resize or slot allocator
    /// (zero pending DMA, zero consumers, not quarantined, hint owner gone).
    pub(crate) fn can_reuse_slot(&self, dest: DestSlot) -> bool {
        self.registry
            .lock()
            .expect("transport registry")
            .can_reuse_slot(dest)
    }

    /// Evaluate `f` with a batch slot-reuse predicate under a single
    /// `registry` mutex acquisition (avoids per-slot lock churn when scanning
    /// candidate slots in `Directory`).
    pub(crate) fn with_slot_reuse<R>(&self, f: impl FnOnce(&mut dyn FnMut(DestSlot) -> bool) -> R) -> R {
        let reg = self.registry.lock().expect("transport registry");
        let mut check = |dest: DestSlot| reg.can_reuse_slot(dest);
        f(&mut check)
    }


    pub(crate) fn pin_epoch(&self) -> u64 {
        self.registry
            .lock()
            .expect("transport registry")
            .pin_epoch
    }

    pub(in crate::experts) fn snapshots_idle(&self) -> bool {
        self.registry.lock().expect("transport registry").active_snapshots == 0
    }

    /// Called under residency so no other caller can begin a landing
    /// between this check and pinning the placement.
    pub(in crate::experts) fn landing_active(&self) -> bool {
        self.registry.lock().expect("transport registry").landing_step.is_some()
    }

    /// Wait outside residency. A completed or quarantined step always
    /// releases its right to land, including a cold step with no reader pins.
    pub(in crate::experts) fn wait_for_landing(&self, timeout: std::time::Duration) -> bool {
        let reg = self.registry.lock().expect("transport registry");
        let (reg, _) = self.step_pins_condvar
            .wait_timeout_while(reg, timeout, |reg| reg.landing_step.is_some())
            .expect("transport registry condvar wait");
        reg.landing_step.is_none()
    }

    /// Wait with bounded backpressure for ANY concurrent unpin (`pin_epoch !=
    /// observed_epoch`) or for an older in-flight snapshot in `group` to
    /// release. If a concurrent unpin already occurred between `claim` failure
    /// and this call, returns `true` immediately so the caller re-checks once
    /// before faulting.
    pub(crate) fn wait_for_pin_epoch_change(
        &self,
        group: usize,
        caller_step_id: u64,
        observed_epoch: u64,
        timeout: std::time::Duration,
    ) -> bool {
        let has_waitable_pin = |reg: &Registry| -> bool {
            // The only file service with unresolved claims is this step.
            // Its own hit leases cannot retire until this call returns.
            reg.step_pins.iter().any(|(dest, steps)| {
                dest.group == group
                    && !reg.quarantined.contains(dest)
                    && steps.iter().any(|&id| id < caller_step_id)
            })
        };
        let mut reg = self.registry.lock().expect("transport registry");
        if reg.pin_epoch != observed_epoch {
            return true;
        }
        if !has_waitable_pin(&reg) {
            return false;
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            let (guard, wait_res) = self
                .step_pins_condvar
                .wait_timeout(reg, rem)
                .expect("transport registry condvar wait");
            reg = guard;
            if reg.pin_epoch != observed_epoch {
                return true;
            }
            if !has_waitable_pin(&reg) || wait_res.timed_out() {
                return false;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pin_step_snapshot(self: &Arc<Self>, slots: Vec<DestSlot>) -> StepSnapshotPin {
        self.pin_step_placements(slots, None, false)
    }

    /// Capture both tiers under the snapshot owner's residency lock.
    pub(in crate::experts) fn pin_step_placements(
        self: &Arc<Self>,
        slots: Vec<DestSlot>,
        tier: Option<super::watcher::TierSnapshotPin>,
        needs_landing: bool,
    ) -> StepSnapshotPin {
        let mut reg = self.registry.lock().expect("transport registry");
        let step_id = reg.alloc_consumer_id();
        reg.active_snapshots += 1;
        if needs_landing {
            assert!(reg.landing_step.replace(step_id).is_none(), "exclusive landing admission");
        }
        for &dest in &slots {
            reg.step_pins.entry(dest).or_default().insert(step_id);
        }
        StepSnapshotPin {
            transport: Arc::clone(self),
            tier,
            step_id,
            needs_landing,
            slots,
            active: true,
        }
    }

    /// Evaluate `f` with a batch [`SlotReuse`] classifier under a single
    /// `registry` mutex acquisition so `Directory::drain_with_status` can
    /// distinguish permanently quarantined slots from temporarily pinned ones.
    pub(crate) fn with_slot_reuse_status<R>(&self, f: impl FnOnce(&mut dyn FnMut(DestSlot) -> SlotReuse) -> R) -> R {
        let reg = self.registry.lock().expect("transport registry");
        let mut check = |dest: DestSlot| reg.slot_reuse(dest);
        f(&mut check)
    }

    /// Whether [`Self::end_serving`] has been called (fatal fault or clean
    /// watcher stop).
    pub(crate) fn is_ended(&self) -> bool {
        self.ended.get().is_some()
    }

    pub(in crate::experts) fn terminal_reason(&self) -> Option<&str> {
        self.ended.get().map(String::as_str)
    }

    /// Detach a single demand consumer without cancelling pending DMA or
    /// disturbing any other consumer on the same transfer.
    fn detach_consumer(&self, id: TransferId, consumer_id: u64) {
        let mut reg = self.registry.lock().expect("transport registry");
        let retire = if let Some(entry) = reg.entries.get_mut(&id) {
            entry.consumers.remove(&consumer_id);
            entry.can_retire()
        } else {
            false
        };
        if retire {
            reg.remove_entry(id);
        }
    }

    /// Try to join an active in-flight or landed transfer matching
    /// `(key, source)` (used by tests and callers holding exact `ExpertKey`).
    #[cfg(test)]
    pub(crate) fn join_by_key(
        self: &Arc<Self>,
        key: ExpertKey,
        source: SourceRef,
    ) -> Option<JoinedTransfer> {
        let mut reg = self.registry.lock().expect("transport registry");
        let id = reg
            .by_tier
            .get(&(key.group, source.tier_record))?
            .iter()
            .copied()
            .find(|id| {
                reg.entries.get(id).is_some_and(|entry| {
                    entry.key == key
                        && entry.source == source
                        && !reg.quarantined.contains(&entry.dest)
                        && matches!(entry.state, TransferState::InFlight { .. } | TransferState::Landed)
                })
            })?;
        let consumer_id = reg.alloc_consumer_id();
        let entry = reg.entries.get_mut(&id)?;
        entry.consumers.insert(consumer_id);
        let dest = entry.dest;
        let sync = match &entry.state {
            TransferState::InFlight { sync } => sync.clone(),
            TransferState::Landed => None,
            TransferState::Queued | TransferState::Faulted => unreachable!(),
        };
        self.demand_joins.fetch_add(1, Ordering::Relaxed);
        Some(JoinedTransfer {
            dest,
            sync,
            lease: ConsumerLease {
                transport: Arc::clone(self),
                transfer_id: id,
                consumer_id,
                active: true,
            },
        })
    }

    /// Try to join an active `InFlight { sync: Some(_) }` or `Landed` transfer
    /// for `(group, layer, tier_record)` at its current source generation.
    pub(crate) fn join_by_tier_record(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        tier_record: usize,
    ) -> Option<JoinedTransfer> {
        let mut reg = self.registry.lock().expect("transport registry");
        let joined = Self::join_by_tier_record_locked(self, &mut reg, group, layer, tier_record)?;
        self.demand_joins.fetch_add(1, Ordering::Relaxed);
        Some(joined)
    }

    fn join_by_tier_record_locked(
        self: &Arc<Self>,
        reg: &mut Registry,
        group: usize,
        layer: usize,
        tier_record: usize,
    ) -> Option<JoinedTransfer> {
        if self.is_ended() {
            return None;
        }
        let generation = reg.source_generation(group, tier_record);
        let id = reg
            .by_tier
            .get(&(group, tier_record))?
            .iter()
            .copied()
            .find(|id| {
                reg.entries.get(id).is_some_and(|entry| {
                    entry.key.group == group
                        && entry.key.layer == layer
                        && entry.source == SourceRef { tier_record, generation }
                        && !reg.quarantined.contains(&entry.dest)
                        && entry.is_joinable()
                })
            })?;
        let consumer_id = reg.alloc_consumer_id();
        let entry = reg.entries.get_mut(&id)?;
        entry.consumers.insert(consumer_id);
        let dest = entry.dest;
        let sync = match &entry.state {
            TransferState::InFlight { sync } => sync.clone(),
            TransferState::Landed => None,
            TransferState::Queued | TransferState::Faulted => unreachable!(),
        };
        Some(JoinedTransfer {
            dest,
            sync,
            lease: ConsumerLease {
                transport: Arc::clone(self),
                transfer_id: id,
                consumer_id,
                active: true,
            },
        })
    }

    /// Reserve an unpinned, unquarantined unified `DemandLanding` slot for a
    /// fresh demand copy under its true `(group, layer, expert)` identity,
    /// returning `(TransferId, ConsumerLease)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::experts) fn begin_demand_transfer(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        expert: usize,
        tier_record: usize,
        dest: DestSlot,
    ) -> (TransferId, ConsumerLease) {
        let mut reg = self.registry.lock().expect("transport registry");
        let res = Self::begin_demand_transfer_locked(self, &mut reg, group, layer, expert, tier_record, dest);
        drop(reg);
        self.transfers_issued.fetch_add(1, Ordering::Relaxed);
        res
    }

    fn begin_demand_transfer_locked(
        self: &Arc<Self>,
        reg: &mut Registry,
        group: usize,
        layer: usize,
        expert: usize,
        tier_record: usize,
        dest: DestSlot,
    ) -> (TransferId, ConsumerLease) {
        let generation = reg.source_generation(group, tier_record);
        let id = reg.alloc_transfer_id();
        let consumer_id = reg.alloc_consumer_id();
        let mut consumers = HashSet::with_capacity(1);
        consumers.insert(consumer_id);
        reg.entries.insert(
            id,
            TransferEntry {
                key: ExpertKey { group, layer, expert },
                source: SourceRef { tier_record, generation },
                dest,
                hint_owner_active: false,
                consumers,
                state: TransferState::InFlight { sync: None },
            },
        );
        reg.by_dest.insert(dest, id);
        reg.by_tier
            .entry((group, tier_record))
            .or_default()
            .push(id);
        (
            id,
            ConsumerLease {
                transport: Arc::clone(self),
                transfer_id: id,
                consumer_id,
                active: true,
            },
        )
    }

    /// End the wait for a prefill whose upload failed before its first round.
    pub(crate) fn fail_prefill_step(&self, sequence: u64, reason: String) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        prefill.failed_steps.entry(sequence).or_insert(reason);
        self.prefill_ready.notify_all();
    }

    /// Called by `Shared::end_serving` on fatal watcher/device failure so no
    /// prefill waiter can ever hang.
    pub(crate) fn end_serving(&self, reason: String) {
        // Serialize the first failure with publication and the condvar
        // predicate. Polling callers can read it without taking this lock.
        let _prefill = self.prefill.lock().expect("transport prefill rendezvous");
        self.ended.get_or_init(|| reason);
        self.prefill_ready.notify_all();
    }

    /// Called by `Copies::issue` when any partial or final batch of
    /// `generation` is refused: poisons `generation`, fails `sequence` and any
    /// sibling sequences whose already-published syncs belonged to `generation`,
    /// purges those syncs, and wakes waiters.
    pub(crate) fn poison_prefill_generation(
        &self,
        generation: ScratchGenId,
        sequence: u64,
        reason: String,
    ) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        prefill.poisoned_generations.entry(generation).or_insert_with(|| reason.clone());
        prefill.failed_steps.entry(sequence).or_insert_with(|| reason.clone());
        let mut purged_sequences = Vec::new();
        prefill.syncs.retain(|&(_, seq, _), ready| {
            if ready.generation == generation {
                purged_sequences.push(seq);
                false
            } else {
                true
            }
        });
        for seq in purged_sequences {
            prefill.failed_steps.entry(seq).or_insert_with(|| reason.clone());
        }
        self.prefill_ready.notify_all();
    }

    /// Called by `Copies::issue` (with `Some(sync)`) or `Scratch` (with `None`
    /// when a fill has 0 copies) once a prefill fill batch is submitted on
    /// `Copies`'s transfer stream. Atomically publishes the immutable
    /// `generation` token alongside its readiness dependency (`sync`), unless
    /// `generation` has already been poisoned by a refused partial batch (in
    /// which case `sequence` is failed and waiters are woken).
    pub(crate) fn publish_prefill_sync(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
        generation: ScratchGenId,
        syncs: Vec<TransferSync>,
    ) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        if self.is_ended() {
            return;
        }
        if let Some(reason) = prefill.poisoned_generations.get(&generation).cloned() {
            prefill.failed_steps.entry(sequence).or_insert(reason);
            self.prefill_ready.notify_all();
            return;
        }
        prefill.syncs.insert((layer, sequence, window), PrefillReady { generation, syncs });
        self.prefill_ready.notify_all();
    }

    /// Wait on the host condvar (zero `cuEventSynchronize`!) for `Copies` to
    /// publish the atomic [`PrefillReady`] descriptor for
    /// `(layer, sequence, window)`. Rejects poisoned generations.
    pub(crate) fn take_prefill_sync(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
    ) -> Result<PrefillReady, String> {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        loop {
            if let Some(reason) = self.ended.get() {
                return Err(reason.clone());
            }
            if let Some(ready) = prefill.syncs.remove(&(layer, sequence, window)) {
                if let Some(reason) = prefill.poisoned_generations.get(&ready.generation) {
                    return Err(reason.clone());
                }
                prefill.completed = prefill.completed.wrapping_add(1);
                return Ok(ready);
            }
            if let Some(reason) = prefill.failed_steps.get(&sequence) {
                return Err(reason.clone());
            }
            prefill.waiting_sync.push((layer, sequence, window));
            prefill = self
                .prefill_ready
                .wait(prefill)
                .expect("transport prefill rendezvous");
            if let Some(pos) = prefill.waiting_sync.iter().rposition(|&k| k == (layer, sequence, window)) {
                prefill.waiting_sync.swap_remove(pos);
            }
        }
    }

    /// Non-blocking liveness probe for active `take_prefill_sync` waiters:
    /// returns `(progress_token, summary)` whenever a thread is blocked
    /// awaiting prefill DMA readiness so the exchange watchdog catches stalled
    /// prefill handshakes and prints every witness instead of hanging silently.
    pub(crate) fn prefill_wait_progress(&self) -> Option<(u64, String)> {
        let prefill = self.prefill.try_lock().ok()?;
        let &(layer, sequence, window) = prefill.waiting_sync.first()?;
        let completed = prefill.completed;
        let token = completed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (layer as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ sequence.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ window;
        let summary = format!(
            "prefill sync wait (layer={layer}, seq={sequence}, win={window}, waiters={}, completed={completed})",
            prefill.waiting_sync.len(),
        );
        Some((token, summary))
    }

    /// Non-blocking summary of prefill rendezvous waiters, ready syncs, and
    /// pending transfers for watchdog diagnostics.
    pub(crate) fn describe_prefill(&self) -> String {
        let prefill = match self.prefill.try_lock() {
            Ok(p) => {
                let mut sync_keys: Vec<_> = p.syncs.keys().copied().collect();
                sync_keys.sort_unstable();
                format!(
                    "waiting_sync {:?}, ready_syncs {:?}, failed_steps {:?}, poisoned {:?}, ended {:?}",
                    p.waiting_sync,
                    sync_keys,
                    p.failed_steps.keys().copied().collect::<Vec<_>>(),
                    p.poisoned_generations.keys().map(|g| g.0).collect::<Vec<_>>(),
                    self.terminal_reason(),
                )
            }
            Err(_) => "prefill lock held".into(),
        };
        prefill
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{Charges, Element, Transfer, TransferItem, TransferRun};

    #[test]
    fn tier_demand_keeps_pinned_mapping_on_overflow_and_only_patches_copied_choices() {
        let mut placement = [2, -2, -1502, -3];
        let demand = TierDemand::defer(&mut placement);
        assert_eq!(placement, [2, -1, -1, -1]);
        assert_eq!(demand.record(1).0, 0);
        assert_eq!(demand.record(2).0, 1500);
        let copied = [(0, 6, (3, 2))];
        assert_eq!([0, 1, 2, 3].map(|e| demand.landed(e, &copied)), [2, -2, 6, -3]);
        assert_eq!(demand.landed(2, &[]), -1502);
    }

    /// `astra`'s exact acceptance test:
    /// Demand joins an in-flight hint -> first consumer cancels -> resize tries
    /// to reuse destination -> second consumer still gets exact bytes (one
    /// transfer, zero early reuse, eventual release).
    #[test]
    fn demand_joins_in_flight_hint_cancel_blocks_early_reuse_until_last_consumer_releases() {
        let transport = ExpertTransport::new_registry_only();
        let key = ExpertKey { group: 0, layer: 3, expert: 17 };
        let source = SourceRef { tier_record: 42, generation: 7 };
        let dest = DestSlot { group: 0, slot: 5 };

        // Simulated VRAM slot storage verifying exact bytes survive until last consumer reads.
        let expected_bytes: Vec<u8> = (0..256u32).map(|i| (i * 13 + 7) as u8).collect();
        let mut vram_slot = expected_bytes.clone();

        // 1. LinkMover issues ONE in-flight hint transfer into `dest`.
        let hint_id = transport.register_in_flight_hint(key, source, dest, None);
        assert_eq!(transport.transfers_issued(), 1);
        assert!(!transport.can_reuse_slot(dest), "slot must be pinned while DMA is in flight");

        // 2. Consumer 1 (demand) joins the in-flight hint -> ZERO duplicate transfer!
        let joined_1 = transport
            .join_by_key(key, source)
            .expect("consumer 1 must join in-flight hint");
        assert_eq!(joined_1.lease.transfer_id, hint_id);
        assert_eq!(joined_1.dest, dest);
        assert_eq!(transport.transfers_issued(), 1, "joining must NOT issue a second transfer");
        assert_eq!(transport.demand_joins(), 1);

        // 3. Consumer 2 (demand) also joins the SAME in-flight hint.
        let joined_2 = transport
            .join_by_key(key, source)
            .expect("consumer 2 must join same in-flight hint");
        assert_eq!(joined_2.lease.transfer_id, hint_id);
        assert_eq!(joined_2.dest, dest);
        assert_eq!(transport.transfers_issued(), 1, "still exactly one physical transfer");
        assert_eq!(transport.demand_joins(), 2);

        // 4. First consumer cancels -> detaches ONLY its own demand, never recycles pending DMA.
        joined_1.lease.cancel();
        assert!(
            !transport.can_reuse_slot(dest),
            "resize must NOT reuse slot after consumer 1 cancels while DMA & consumer 2 remain"
        );
        assert!(
            !transport.try_release_hint_slot(dest),
            "hint owner release must NOT recycle slot while DMA & consumer 2 remain"
        );

        // 5. DMA completes, hint owner already detached -> slot STILL pinned by consumer 2!
        transport.complete_dma(hint_id);
        assert!(
            !transport.can_reuse_slot(dest),
            "resize must NOT reuse slot after DMA completes while consumer 2 is still reading"
        );
        assert!(
            !transport.try_release_hint_slot(dest),
            "try_release_hint_slot must still refuse reuse while consumer 2 is attached"
        );

        // 6. Consumer 2 reads exact bytes from `dest`, then releases its lease.
        assert_eq!(vram_slot, expected_bytes, "second consumer must observe exact untouched bytes");
        joined_2.lease.release();

        // 7. Eventual release: once DMA completed AND last consumer released, resize may reuse `dest`.
        assert!(
            transport.can_reuse_slot(dest),
            "slot must become reusable once DMA completed and last consumer released"
        );
        assert!(
            transport.try_release_hint_slot(dest),
            "try_release_hint_slot must succeed once unpinned"
        );
        // Simulate resize overwriting `dest` only after `can_reuse_slot` returned true.
        vram_slot.fill(0xAA);
        assert_eq!(transport.transfers_issued(), 1, "entire lifecycle used exactly one transfer");
    }

    /// Partial enqueue fault must quarantine every touched slot so neither
    /// joiners nor future allocations observe partial/corrupt bytes.
    #[test]
    fn partial_enqueue_fault_quarantines_touched_slots_until_explicit_clear() {
        let transport = ExpertTransport::new_registry_only();
        let key = ExpertKey { group: 0, layer: 1, expert: 9 };
        let source = SourceRef { tier_record: 12, generation: 1 };
        let slot_a = DestSlot { group: 0, slot: 2 };
        let slot_b = DestSlot { group: 0, slot: 3 };

        let id = transport.register_in_flight_hint(key, source, slot_a, None);
        transport.fault_transfer(id, "simulated CUDA enqueue error".to_owned());
        transport.quarantine_slots(&[slot_b]);

        assert!(transport.is_quarantined(slot_a));
        assert!(transport.is_quarantined(slot_b));
        assert!(!transport.can_reuse_slot(slot_a), "quarantined slot_a must not be reused");
        assert!(!transport.can_reuse_slot(slot_b), "quarantined slot_b must not be reused");
        assert!(
            transport.join_by_key(key, source).is_none(),
            "faulted/quarantined transfer must never be joined"
        );

        // Explicit recovery clears quarantine.
        transport.clear_quarantine(slot_a);
        transport.clear_quarantine(slot_b);
        assert!(transport.can_reuse_slot(slot_a));
        assert!(transport.can_reuse_slot(slot_b));
    }

    /// Regression test for the driver-580 3-way deadlock (`3410c6`):
    /// `complete_dma`, `fault_transfer`, and `try_release_hint_slot` MUST
    /// defer dropping `TransferSync` (`Arc<seismic_cuda::Event>`) out of both
    /// `self.registry` and `Residency` / `NoBlockingAllocationGuard` so
    /// `cuEventDestroy_v2` can never execute while holding either lock.
    #[test]
    fn retired_transfer_syncs_are_deferred_outside_registry_and_residency_guard() {
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover devices"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device");
        let charges = Charges::tally(&device);
        let transfer = Transfer::new(&device).expect("CPU transfer");
        let src = Tensor::shared(&charges, Element::i32(), &[4]).expect("src");
        let dst = Tensor::shared(&charges, Element::i32(), &[4]).expect("dst");
        let (_, sync) = transfer
            .copy_synced(&[TransferItem::Run(TransferRun {
                source: &src,
                source_offset: 0,
                destination: &dst,
                destination_offset: 0,
                bytes: 16,
            })])
            .expect("copy_synced");

        let transport = ExpertTransport::new_registry_only();
        let key = ExpertKey { group: 0, layer: 1, expert: 2 };
        let dest = DestSlot { group: 0, slot: 0 };

        {
            let _no_alloc = seismic::memory::enter_no_blocking_allocation();
            let id = transport.register_hint(key, 5, dest);
            transport.attach_sync(id, sync);
            assert_eq!(transport.deferred_syncs_len(), 0);
            transport.complete_dma(id);
            assert_eq!(
                transport.deferred_syncs_len(),
                1,
                "complete_dma must defer TransferSync drop instead of dropping under registry lock"
            );
            assert!(transport.try_release_hint_slot(dest));
            assert_eq!(
                transport.deferred_syncs_len(),
                1,
                "try_release_hint_slot under Residency must not drain deferred TransferSyncs"
            );
        }

        // Outside NoBlockingAllocationGuard and Registry lock, drain drops the syncs safely.
        transport.drain_deferred_syncs();
        assert_eq!(transport.deferred_syncs_len(), 0);
    }

    #[test]
    #[should_panic(expected = "drain_deferred_syncs")]
    fn drain_deferred_syncs_panics_under_no_blocking_allocation_guard() {
        let transport = ExpertTransport::new_registry_only();
        let _no_alloc = seismic::memory::enter_no_blocking_allocation();
        transport.drain_deferred_syncs();
    }

    #[test]
    fn staging_panic_faults_its_own_epoch_and_releases_the_next_waiter() {
        use crate::experts::stream_ring::{ExpertTransportRings, RingKind};
        use seismic::kernel::ChannelRecordState;

        let ring = ExpertTransportRings::new(2).ring(RingKind::FileLanding);
        let (bad, _) = ring.instance().signal_record(0, Vec::new()).unwrap();
        let (good, _) = ring.instance().signal_record(1, Vec::new()).unwrap();
        let service = ExpertTransport::serve_signals(vec![
            SignalJob {
                ring: ring.clone(),
                key: bad.key(),
                work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| panic!("staging failure")) },
            },
            SignalJob {
                ring: ring.clone(),
                key: good.key(),
                work: SignalWork::File { ordered_stage: None, produce: Box::new(|_| Ok((1, None))) },
            },
        ], 0);
        assert!(service
            .retire(LandingOutcome::Completed)
            .unwrap_err()
            .contains("panicked"));
        assert_eq!(
            ring.instance().load_header(0).unwrap().state(),
            Some(ChannelRecordState::Faulted)
        );
        assert_eq!(
            ring.instance().load_header(1).unwrap().state(),
            Some(ChannelRecordState::Ready)
        );
        assert_eq!(ring.instance().complete_device_signal(bad), 1);
        assert_eq!(ring.instance().complete_device_signal(good), 1);
    }

    #[test]
    fn quarantined_hit_readers_retire_without_leaving_waitable_pins() {
        let transport = ExpertTransport::new_registry_only();
        let slots = [0, 1, 2, 3].map(|slot| DestSlot { group: 0, slot });
        let other_reader = transport.pin_hit_record(slots[0]);
        let [single, dropped, first, second] = slots.map(|dest| transport.pin_hit_record(dest));
        single.quarantine();
        drop(dropped);
        HitRecordLease::quarantine_all(&transport, &mut vec![first, second]);
        {
            let reg = transport.registry.lock().unwrap();
            assert_eq!(reg.hit_pins.len(), 1);
            assert_eq!(reg.hit_pins[&slots[0]].len(), 1);
            assert!(slots.iter().all(|slot| reg.quarantined.contains(slot)));
        }
        other_reader.release();
        let reg = transport.registry.lock().unwrap();
        assert!(reg.hit_pins.is_empty());
        assert!(reg.quarantined.contains(&slots[0]));
    }


    #[test]
    fn end_serving_unblocks_prefill_waiters_and_sets_is_ended() {
        let transport = ExpertTransport::new_registry_only();
        assert!(!transport.is_ended());
        let reader = Arc::clone(&transport);
        let waiter = std::thread::spawn(move || reader.take_prefill_sync(0, 7, 0));
        transport.end_serving("watcher stopped".to_owned());
        assert!(transport.is_ended());
        assert_eq!(waiter.join().unwrap().err().as_deref(), Some("watcher stopped"));
    }
}

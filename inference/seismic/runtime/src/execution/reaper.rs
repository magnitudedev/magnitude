//! Runtime-owned `CompletionOwner` & `DeviceReaper` (Gate 0B Contract 3.4).
//!
//! # Safety invariants
//! 1. **Outlives `RingHandle` and device teardown:** Every `CompletionOwner` is
//!    owned by `Arc<DeviceReaper>`, never solely by `RingHandle`. Even if the
//!    last `RingHandle` is dropped, pinned allocations remain alive until all
//!    producer and consumer fanout fences complete.
//! 2. **Strict reclamation predicate:** `can_reclaim()` holds STRICTLY iff
//!    `sealed_for_new_consumers && producer_drained && fanout_empty && active_projections == 0`.
//! 3. **Race-free projection acquisition:** `try_acquire_projection()` atomically
//!    guards against `seal_for_new_consumers()` (speculative `SeqCst` increment +
//!    recheck), ruling out the reclaim-before-first-projection race.
//! 4. **Zero blocking destructors & `std::mem::forget` safety:** Dropping
//!    `LeaseHandle` non-blockingly seals `CompletionOwner`. Forgetting
//!    `LeaseHandle` leaves `sealed_for_new_consumers == false`, which safely pins
//!    capacity (leak-safe, never UAFs a live projection or in-flight DMA) until
//!    device teardown.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use seismic_lang::program::channel::ChannelRecordKey;
use super::channel::LeasePayload;

/// Opaque runtime-allocated identifier for one in-flight ring lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(pub u64);

/// Non-blocking completion signal for a device/DMA fence.
pub trait FenceSignal: Send + Sync {
    /// Returns `true` once the fence has completed (or faulted and ended).
    /// Must NEVER block.
    fn is_complete(&self) -> bool;
}

/// A completion flag with passive waiters and exactly-once notifications.
/// Poll-only backend signals implement FenceSignal without claiming callbacks.
#[derive(Clone)]
pub struct AtomicFence(Arc<AtomicFenceState>);

#[derive(Default)]
struct AtomicFenceState {
    complete: AtomicBool,
    callbacks: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
    finished: Condvar,
}

impl fmt::Debug for AtomicFence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtomicFence").field("complete", &self.is_complete()).finish()
    }
}

impl AtomicFence {
    pub fn pending() -> Self {
        Self(Arc::default())
    }

    pub fn completed() -> Self {
        Self(Arc::new(AtomicFenceState { complete: AtomicBool::new(true), ..Default::default() }))
    }

    pub fn signal_complete(&self) {
        let callbacks = {
            let mut pending = self.0.callbacks.lock().expect("completion callbacks lock");
            if self.0.complete.swap(true, Ordering::AcqRel) {
                return;
            }
            std::mem::take(&mut *pending)
        };
        self.0.finished.notify_all();
        for notify in callbacks {
            notify();
        }
    }
}

impl FenceSignal for AtomicFence {
    fn is_complete(&self) -> bool {
        self.0.complete.load(Ordering::Acquire)
    }
}

impl super::generation::DeviceCompletionObserver for AtomicFence {
    fn wait_complete(&self) {
        let pending = self.0.callbacks.lock().expect("completion callbacks lock");
        drop(self.0.finished.wait_while(pending, |_| !self.is_complete()).expect("completion callbacks lock"));
    }

    fn on_complete(&self, notify: Box<dyn FnOnce() + Send>) {
        let mut pending = self.0.callbacks.lock().expect("completion callbacks lock");
        if self.is_complete() {
            drop(pending);
            notify();
        } else {
            pending.push(notify);
        }
    }
}

/// One consumer fanout completion fence on an independent device/DMA queue.
pub struct FanoutFence {
    pub queue_id: u64,
    signal: Arc<dyn FenceSignal>,
}

impl FanoutFence {
    pub fn new(queue_id: u64, signal: Arc<dyn FenceSignal>) -> Self {
        Self { queue_id, signal }
    }

    pub fn is_complete(&self) -> bool {
        self.signal.is_complete()
    }
}

impl fmt::Debug for FanoutFence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FanoutFence")
            .field("queue_id", &self.queue_id)
            .field("complete", &self.is_complete())
            .finish()
    }
}

/// Error returned when attaching new consumers to an already-sealed lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReaperError {
    AlreadySealed { lease_id: LeaseId },
}

impl fmt::Display for ReaperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadySealed { lease_id } => {
                write!(
                    f,
                    "lease {} is already sealed for new consumers",
                    lease_id.0
                )
            }
        }
    }
}

impl std::error::Error for ReaperError {}

/// Runtime-owned completion set for one `(ring_instance_id, physical_record, epoch)` lease.
pub struct CompletionOwner {
    pub lease_id: LeaseId,
    pub key: ChannelRecordKey,
    producer_drained: AtomicBool,
    producer_fence: Mutex<Option<Arc<dyn FenceSignal>>>,
    sealed_for_new_consumers: AtomicBool,
    active_projections: AtomicUsize,
    fanout_completions: Mutex<Vec<FanoutFence>>,
    pinned_allocations: Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
    payload: Mutex<Option<Arc<LeasePayload>>>,
}

impl CompletionOwner {
    pub(crate) fn new(
        lease_id: LeaseId,
        key: ChannelRecordKey,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> Self {
        Self {
            lease_id,
            key,
            producer_drained: AtomicBool::new(false),
            producer_fence: Mutex::new(None),
            sealed_for_new_consumers: AtomicBool::new(false),
            active_projections: AtomicUsize::new(0),
            fanout_completions: Mutex::new(Vec::new()),
            pinned_allocations: Mutex::new(pinned_allocations),
            payload: Mutex::new(None),
        }
    }

    /// Observe whether the producer DMA/kernel drain fence has completed.
    pub fn is_producer_drained(&self) -> bool {
        if self.producer_drained.load(Ordering::Acquire) {
            return true;
        }
        let mut fence_guard = self.producer_fence.lock().expect("producer fence lock");
        if let Some(ref fence) = *fence_guard {
            if fence.is_complete() {
                self.producer_drained.store(true, Ordering::Release);
                *fence_guard = None;
                return true;
            }
        }
        false
    }

    /// Bind producer drain to an actual submission completion fence.
    ///
    /// Until `fence.is_complete()` returns `true`, `is_producer_drained()` and
    /// `can_reclaim()` remain `false`.
    fn bind_producer_fence(&self, fence: Arc<dyn FenceSignal>) {
        let mut guard = self.producer_fence.lock().expect("producer fence lock");
        assert!(guard.is_none() && !self.producer_drained.load(Ordering::Acquire),
                "producer already bound");
        if fence.is_complete() {
            self.producer_drained.store(true, Ordering::Release);
            return;
        }
        *guard = Some(fence);
    }

    /// Observe whether this lease has been sealed against new consumers/projections.
    pub fn is_sealed_for_new_consumers(&self) -> bool {
        self.sealed_for_new_consumers.load(Ordering::Acquire)
    }

    /// Observe the number of currently active projected view borrows.
    pub fn active_projections(&self) -> usize {
        self.active_projections.load(Ordering::SeqCst)
    }

    /// Mark the producer DMA/kernel drain fence as completed (runtime-internal mutator).
    pub(crate) fn mark_producer_drained(&self) {
        let fence = self.producer_fence.lock().expect("producer fence lock");
        assert!(fence.is_none(), "a bound producer retires on its own fence");
        self.producer_drained.store(true, Ordering::Release);
    }

    /// Atomically consume/revoke the right to acquire new projections or register
    /// new fanout consumers. Non-blocking (runtime-internal mutator).
    pub(crate) fn seal_for_new_consumers(&self) {
        // Lock `fanout_completions` briefly so `add_fanout` and `seal_for_new_consumers`
        // are totally ordered, and store `SeqCst` to synchronize with `try_acquire_projection`.
        let _guard = self
            .fanout_completions
            .lock()
            .expect("fanout completions lock");
        self.sealed_for_new_consumers.store(true, Ordering::SeqCst);
    }

    /// Atomically check `!sealed_for_new_consumers` and acquire a live projection
    /// borrow without racing against `seal_for_new_consumers()` / `can_reclaim()`.
    pub fn try_acquire_projection(self: &Arc<Self>) -> Option<ProjectionGuard> {
        if self.sealed_for_new_consumers.load(Ordering::Acquire) {
            return None;
        }
        // Speculatively increment with SeqCst, then recheck `sealed_for_new_consumers`
        // with SeqCst. Because `seal_for_new_consumers` stores `true` with SeqCst
        // before `can_reclaim` loads `active_projections` with SeqCst, it is
        // impossible for `can_reclaim` to observe 0 while a guard is granted.
        self.active_projections.fetch_add(1, Ordering::SeqCst);
        if self.sealed_for_new_consumers.load(Ordering::SeqCst) {
            self.active_projections.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(ProjectionGuard {
            owner: Arc::clone(self),
        })
    }

    /// Attach a new consumer fanout completion on an independent queue.
    /// Rejected if already sealed for new consumers (runtime-internal mutator).
    pub(crate) fn add_fanout(&self, fence: FanoutFence) -> Result<(), ReaperError> {
        let mut fanout = self
            .fanout_completions
            .lock()
            .expect("fanout completions lock");
        if self.sealed_for_new_consumers.load(Ordering::SeqCst) {
            return Err(ReaperError::AlreadySealed {
                lease_id: self.lease_id,
            });
        }
        fanout.push(fence);
        Ok(())
    }

    /// Non-blocking reclamation predicate.
    ///
    /// Returns `true` STRICTLY iff:
    /// `sealed_for_new_consumers && producer_drained && fanout_empty && active_projections == 0`.
    pub fn can_reclaim(&self) -> bool {
        if !self.sealed_for_new_consumers.load(Ordering::SeqCst) {
            return false;
        }
        if !self.is_producer_drained() {
            return false;
        }
        {
            let mut fanout = self
                .fanout_completions
                .lock()
                .expect("fanout completions lock");
            fanout.retain(|fence| !fence.is_complete());
            if !fanout.is_empty() {
                return false;
            }
        }
        self.active_projections.load(Ordering::SeqCst) == 0
    }

    pub(super) fn bind_payload(&self, payload: LeasePayload) -> Result<(), String> {
        let mut binding = self.payload.lock().expect("lease payload lock");
        if binding.is_some() {
            return Err(format!("payload already bound for lease {:?}", self.key));
        }
        *binding = Some(Arc::new(payload));
        Ok(())
    }

    pub fn has_payload(&self) -> bool {
        self.payload.lock().expect("lease payload lock").is_some()
    }

    pub(super) fn payload(&self) -> Option<Arc<LeasePayload>> {
        self.payload.lock().expect("lease payload lock").clone()
    }

    /// A completion observer does not prolong the epoch's backing leases.
    fn release_bindings(&self) {
        let payload = self.payload.lock().expect("lease payload lock").take();
        let pins = std::mem::take(&mut *self.pinned_allocations.lock().expect("pinned allocations lock"));
        drop((payload, pins));
    }

    /// Number of currently pinned allocation handles.
    pub fn pinned_allocation_count(&self) -> usize {
        self.pinned_allocations
            .lock()
            .expect("pinned allocations lock")
            .len()
    }
}

/// Non-blocking RAII guard for an active projected view borrow on a lease.
pub struct ProjectionGuard {
    owner: Arc<CompletionOwner>,
}

impl Drop for ProjectionGuard {
    fn drop(&mut self) {
        self.owner.active_projections.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Lightweight, non-blocking host token for a cross-kernel `Lease<R, State>`.
///
/// - Normal `Drop` non-blockingly calls `seal_for_new_consumers()` on the
///   runtime-owned `CompletionOwner`.
/// - `std::mem::forget(lease_handle)` skips `Drop`, leaving
///   `sealed_for_new_consumers == false`, which safely pins capacity until device
///   teardown (leak-safe, never UAFs a live projection or in-flight DMA).
pub struct LeaseHandle {
    id: LeaseId,
    key: ChannelRecordKey,
    owner: Weak<CompletionOwner>,
}

impl LeaseHandle {
    pub(crate) fn new(owner: &Arc<CompletionOwner>) -> Self {
        Self {
            id: owner.lease_id,
            key: owner.key,
            owner: Arc::downgrade(owner),
        }
    }

    pub fn id(&self) -> LeaseId {
        self.id
    }

    pub fn key(&self) -> ChannelRecordKey {
        self.key
    }

    pub(super) fn payload(&self) -> Option<Arc<LeasePayload>> {
        self.owner.upgrade()?.payload()
    }

    /// Only this lease can name its producer. The reaper owns it until
    /// this token has sealed, so any live lease can upgrade its owner.
    pub(super) fn producer(&self, ring_instance_id: u64) -> Arc<CompletionOwner> {
        assert_eq!(self.key.ring_instance_id, ring_instance_id, "lease belongs to another ring");
        self.owner.upgrade().expect("an unsealed lease is registered")
    }

    /// A generated call may consume the lease before its producer finishes.
    /// Bind the producer to this epoch before passing ownership to the call.
    pub fn bind_producer_fence(&self, fence: Arc<dyn FenceSignal>) {
        self.producer(self.key.ring_instance_id).bind_producer_fence(fence);
    }

    /// Non-blocking explicit retirement: seals for new consumers immediately.
    pub fn retire(self) {
        drop(self);
    }
}

impl Drop for LeaseHandle {
    fn drop(&mut self) {
        // Zero blocking: only sets the atomic seal flag on `CompletionOwner`.
        if let Some(owner) = self.owner.upgrade() {
            owner.seal_for_new_consumers();
        }
    }
}

/// Device-scoped reaper owning all live `CompletionOwner`s independently of
/// `RingHandle` lifetimes.
pub struct DeviceReaper {
    next_lease_id: AtomicU64,
    owners: Mutex<HashMap<(u64, u32), Arc<CompletionOwner>>>,
}

impl Default for DeviceReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceReaper {
    pub fn new() -> Self {
        Self {
            next_lease_id: AtomicU64::new(1),
            owners: Mutex::new(HashMap::new()),
        }
    }

    /// Register a new in-flight lease and return its `(LeaseHandle, Arc<CompletionOwner>)`.
    pub(super) fn register_lease(
        &self,
        key: ChannelRecordKey,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> (LeaseHandle, Arc<CompletionOwner>) {
        let lease_id = LeaseId(self.next_lease_id.fetch_add(1, Ordering::Relaxed));
        let owner = Arc::new(CompletionOwner::new(lease_id, key, pinned_allocations));
        let handle = LeaseHandle::new(&owner);
        let mut owners = self.owners.lock().expect("device reaper lock");
        let slot = (key.ring_instance_id, key.physical_record);
        let std::collections::hash_map::Entry::Vacant(entry) = owners.entry(slot) else {
            panic!("invariant violation: duplicate live lease registered for ring {} record {} (new epoch {})",
                   key.ring_instance_id, key.physical_record, key.epoch);
        };
        entry.insert(Arc::clone(&owner));
        (handle, owner)
    }

    /// A signal projects planes from the epoch that reserved this slot.
    /// A delayed signal cannot borrow the next epoch's backing.
    pub(super) fn payload(&self, key: ChannelRecordKey) -> Option<Arc<LeasePayload>> {
        let owner = self.owners.lock().expect("device reaper lock")
            .get(&(key.ring_instance_id, key.physical_record)).cloned()?;
        if owner.key != key || owner.is_sealed_for_new_consumers() {
            return None;
        }
        owner.payload()
    }

    /// Only the ring may dequeue its reclaimed keys, since it also owns
    /// the matching header reset. Drop payloads outside the reaper mutex.
    pub(super) fn poll_reclaim_for_ring(&self, ring_instance_id: u64) -> Vec<ChannelRecordKey> {
        let removed: Vec<_> = {
            let mut owners = self.owners.lock().expect("device reaper lock");
            owners.extract_if(|&(ring, _), owner| ring == ring_instance_id && owner.can_reclaim())
                .map(|(_, owner)| owner)
                .collect()
        };
        removed.into_iter().map(|owner| {
            owner.release_bindings();
            owner.key
        }).collect()
    }

    /// Number of unreclaimed leases still tracked by this reaper.
    pub fn pending_count(&self) -> usize {
        self.owners.lock().expect("device reaper lock").len()
    }

    /// Number of unreclaimed leases belonging to `ring_instance_id`.
    pub fn pending_for_ring(&self, ring_instance_id: u64) -> usize {
        self.owners
            .lock()
            .expect("device reaper lock")
            .values()
            .filter(|o| o.key.ring_instance_id == ring_instance_id)
            .count()
    }


}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn key(ring_id: u64, record: u32, epoch: u64) -> ChannelRecordKey {
        ChannelRecordKey {
            ring_instance_id: ring_id,
            physical_record: record,
            epoch,
        }
    }

    #[test]
    fn completion_owner_reclaim_predicate_enforces_all_four_conditions() {
        let reaper = Arc::new(DeviceReaper::new());
        let drops = Arc::new(AtomicUsize::new(0));
        let pinned: Vec<Arc<dyn Any + Send + Sync>> = vec![Arc::new(DropCounter(Arc::clone(&drops)))];

        let (lease, owner) = reaper.register_lease(key(1, 0, 1), pinned);

        // 1. Before seal_for_new_consumers(): can_reclaim MUST be false even if producer drained.
        owner.mark_producer_drained();
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim_for_ring(1).is_empty());

        // 2. Acquire a projection AND attach a pending fanout fence.
        let proj = owner
            .try_acquire_projection()
            .expect("projection allowed before seal");
        let fence = AtomicFence::pending();
        owner
            .add_fanout(FanoutFence::new(7, Arc::new(fence.clone())))
            .expect("fanout allowed before seal");

        // 3. Drop lease -> non-blocking seal_for_new_consumers().
        drop(lease);
        assert!(owner.sealed_for_new_consumers.load(Ordering::Acquire));

        // New projections and fanout MUST be rejected after seal.
        assert!(owner.try_acquire_projection().is_none());
        assert!(matches!(
            owner.add_fanout(FanoutFence::new(8, Arc::new(AtomicFence::pending()))),
            Err(ReaperError::AlreadySealed { .. })
        ));

        // 4. Still blocked while active_projections > 0 AND fanout pending.
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim_for_ring(1).is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 5. Drop projection -> still blocked while fanout fence is pending.
        drop(proj);
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim_for_ring(1).is_empty());

        // 6. Complete fanout fence -> now ALL four conditions hold -> reclaimed!
        fence.signal_complete();
        assert!(owner.can_reclaim());
        let reclaimed = reaper.poll_reclaim_for_ring(1);
        assert_eq!(reclaimed, vec![key(1, 0, 1)]);
        assert_eq!(reaper.pending_count(), 0);

        // The observer can still inspect completion without pinning memory.
        assert_eq!(owner.pinned_allocation_count(), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn mem_forget_lease_handle_pins_capacity_safely_until_teardown() {
        let reaper = Arc::new(DeviceReaper::new());
        let drops = Arc::new(AtomicUsize::new(0));
        let pinned: Vec<Arc<dyn Any + Send + Sync>> = vec![Arc::new(DropCounter(Arc::clone(&drops)))];

        let (lease, owner) = reaper.register_lease(key(2, 1, 1), pinned);
        owner.mark_producer_drained();

        // Leak the LeaseHandle via std::mem::forget: Drop never runs.
        std::mem::forget(lease);

        // Capacity stays pinned: NEVER reclaimed prematurely (leak-safe, zero UAF!).
        assert!(!owner.sealed_for_new_consumers.load(Ordering::Acquire));
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim_for_ring(2).is_empty());
        assert_eq!(reaper.pending_count(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // Live projection can still safely read pinned storage.
        let proj = owner
            .try_acquire_projection()
            .expect("unsealed lease remains safely readable");
        drop(proj);

        // On device teardown (reaper dropped), pinned allocations are released cleanly.
        drop(owner);
        drop(reaper);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn poll_reclaim_drops_pinned_allocations_outside_owners_lock() {
        struct ReentrantDrop {
            reaper: Arc<DeviceReaper>,
            observed_pending: Arc<AtomicUsize>,
        }
        impl Drop for ReentrantDrop {
            fn drop(&mut self) {
                // Would deadlock if `DeviceReaper::owners` mutex were still held during Drop!
                let pending = self.reaper.pending_count();
                self.observed_pending.store(pending, Ordering::SeqCst);
            }
        }

        let reaper = Arc::new(DeviceReaper::new());
        let observed = Arc::new(AtomicUsize::new(usize::MAX));
        let pinned: Vec<Arc<dyn Any + Send + Sync>> = vec![Arc::new(ReentrantDrop {
            reaper: Arc::clone(&reaper),
            observed_pending: Arc::clone(&observed),
        })];

        let (lease, owner) = reaper.register_lease(key(9, 0, 1), pinned);
        owner.mark_producer_drained();
        drop(lease);
        drop(owner); // Reaper now holds the sole Arc<CompletionOwner>.

        let reclaimed = reaper.poll_reclaim_for_ring(9);
        assert_eq!(reclaimed, vec![key(9, 0, 1)]);
        assert_eq!(observed.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn producer_fence_gates_reclaim_until_submission_completes() {
        let reaper = Arc::new(DeviceReaper::new());
        let fence = AtomicFence::pending();
        let (lease, owner) = reaper.register_lease(key(11, 0, 1), Vec::new());

        lease.bind_producer_fence(Arc::new(fence.clone()));
        lease.retire();

        assert!(!owner.is_producer_drained());
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim_for_ring(11).is_empty());

        fence.signal_complete();
        assert!(owner.is_producer_drained());
        assert!(owner.can_reclaim());
        assert_eq!(reaper.poll_reclaim_for_ring(11), vec![key(11, 0, 1)]);
        assert_eq!(reaper.pending_for_ring(11), 0);
    }

    #[test]
    #[should_panic(expected = "duplicate live lease")]
    fn register_lease_panics_on_duplicate_live_slot() {
        let reaper = Arc::new(DeviceReaper::new());
        let (_lease1, _owner1) = reaper.register_lease(key(12, 0, 1), Vec::new());
        let (_lease2, _owner2) = reaper.register_lease(key(12, 0, 2), Vec::new());
    }
}

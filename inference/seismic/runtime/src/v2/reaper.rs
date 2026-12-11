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
use std::sync::{Arc, Mutex, Weak};

use seismic_lang::v2::channel::ChannelRecordKey;

/// Opaque runtime-allocated identifier for one in-flight ring lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(pub u64);

/// Non-blocking completion signal for a device/DMA fence.
pub trait FenceSignal: Send + Sync {
    /// Returns `true` once the fence has completed (or faulted and ended).
    /// Must NEVER block.
    fn is_complete(&self) -> bool;
}

/// Lightweight atomic fence signal for CPU execution and unit testing.
#[derive(Clone, Debug)]
pub struct AtomicFence {
    complete: Arc<AtomicBool>,
}

impl AtomicFence {
    pub fn pending() -> Self {
        Self {
            complete: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn completed() -> Self {
        Self {
            complete: Arc::new(AtomicBool::new(true)),
        }
    }

    pub fn signal_complete(&self) {
        self.complete.store(true, Ordering::Release);
    }
}

impl FenceSignal for AtomicFence {
    fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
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
    sealed_for_new_consumers: AtomicBool,
    active_projections: AtomicUsize,
    fanout_completions: Mutex<Vec<FanoutFence>>,
    pinned_allocations: Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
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
            sealed_for_new_consumers: AtomicBool::new(false),
            active_projections: AtomicUsize::new(0),
            fanout_completions: Mutex::new(Vec::new()),
            pinned_allocations: Mutex::new(pinned_allocations),
        }
    }

    /// Observe whether the producer DMA/kernel drain fence has completed.
    pub fn is_producer_drained(&self) -> bool {
        self.producer_drained.load(Ordering::Acquire)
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
        if !self.producer_drained.load(Ordering::Acquire) {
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
    owners: Mutex<HashMap<LeaseId, Arc<CompletionOwner>>>,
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
    pub fn register_lease(
        &self,
        key: ChannelRecordKey,
        pinned_allocations: Vec<Arc<dyn Any + Send + Sync>>,
    ) -> (LeaseHandle, Arc<CompletionOwner>) {
        let lease_id = LeaseId(self.next_lease_id.fetch_add(1, Ordering::Relaxed));
        let owner = Arc::new(CompletionOwner::new(lease_id, key, pinned_allocations));
        let handle = LeaseHandle::new(&owner);
        self.owners
            .lock()
            .expect("device reaper lock")
            .insert(lease_id, Arc::clone(&owner));
        (handle, owner)
    }

    /// Non-blocking poll: reclaims every `CompletionOwner` whose `can_reclaim()`
    /// predicate holds, dropping its pinned allocations OUTSIDE the `owners`
    /// mutex (eliminating re-entrant deadlock) and returning the reclaimed
    /// [`ChannelRecordKey`]s.
    pub fn poll_reclaim(&self) -> Vec<ChannelRecordKey> {
        let removed: Vec<Arc<CompletionOwner>> = {
            let mut owners = self.owners.lock().expect("device reaper lock");
            let ready_ids: Vec<LeaseId> = owners
                .iter()
                .filter_map(|(&id, owner)| owner.can_reclaim().then_some(id))
                .collect();
            ready_ids
                .into_iter()
                .filter_map(|id| owners.remove(&id))
                .collect()
        };
        let reclaimed = removed.iter().map(|owner| owner.key).collect();
        // Drop `CompletionOwner`s and their `pinned_allocations` after releasing `self.owners`.
        drop(removed);
        reclaimed
    }

    /// Non-blocking ring-scoped poll: reclaims ONLY `CompletionOwner`s belonging
    /// to `ring_instance_id` whose `can_reclaim()` predicate holds, leaving all
    /// other rings' leases untouched and dropping pinned allocations OUTSIDE the
    /// `owners` mutex.
    pub fn poll_reclaim_for_ring(&self, ring_instance_id: u64) -> Vec<ChannelRecordKey> {
        let removed: Vec<Arc<CompletionOwner>> = {
            let mut owners = self.owners.lock().expect("device reaper lock");
            let ready_ids: Vec<LeaseId> = owners
                .iter()
                .filter_map(|(&id, owner)| {
                    (owner.key.ring_instance_id == ring_instance_id && owner.can_reclaim())
                        .then_some(id)
                })
                .collect();
            ready_ids
                .into_iter()
                .filter_map(|id| owners.remove(&id))
                .collect()
        };
        let reclaimed = removed.iter().map(|owner| owner.key).collect();
        // Drop `CompletionOwner`s and their `pinned_allocations` after releasing `self.owners`.
        drop(removed);
        reclaimed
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

    /// Look up a live `CompletionOwner` by `LeaseId`.
    pub fn get(&self, lease_id: LeaseId) -> Option<Arc<CompletionOwner>> {
        self.owners
            .lock()
            .expect("device reaper lock")
            .get(&lease_id)
            .cloned()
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
        assert!(reaper.poll_reclaim().is_empty());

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
        assert!(reaper.poll_reclaim().is_empty());
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        // 5. Drop projection -> still blocked while fanout fence is pending.
        drop(proj);
        assert!(!owner.can_reclaim());
        assert!(reaper.poll_reclaim().is_empty());

        // 6. Complete fanout fence -> now ALL four conditions hold -> reclaimed!
        fence.signal_complete();
        assert!(owner.can_reclaim());
        let reclaimed = reaper.poll_reclaim();
        assert_eq!(reclaimed, vec![key(1, 0, 1)]);
        assert_eq!(reaper.pending_count(), 0);

        // Dropping our test's local Arc<CompletionOwner> drops the pinned allocation.
        drop(owner);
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
        assert!(reaper.poll_reclaim().is_empty());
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
}

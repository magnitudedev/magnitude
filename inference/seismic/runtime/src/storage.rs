//! Backend-neutral physical allocation, access synchronization, and storage layer.

use crate::completion::DeviceCompletion;
use crate::memory::DeviceStores;
use crate::native::NativeQueue;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::invocation::DeviceIdentity;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

static NEXT_DEVICE: AtomicU64 = AtomicU64::new(1);
static NEXT_ALLOCATION: AtomicU64 = AtomicU64::new(1);

pub(crate) fn fresh_allocation_identity() -> u64 {
    NEXT_ALLOCATION.fetch_add(1, Ordering::Relaxed)
}

/// The identity of a newly opened device, unique in the process.
pub(crate) fn fresh_device_identity() -> DeviceIdentity {
    DeviceIdentity(NEXT_DEVICE.fetch_add(1, Ordering::Relaxed))
}

/// What one device admits for a single allocation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AllocationLimits {
    pub(crate) max_allocation_bytes: u64,
    pub(crate) max_allocation_alignment: u64,
}

impl AllocationLimits {
    /// Refuse an allocation spanning `bytes` at `alignment` beyond these
    /// limits.
    pub(crate) fn admit(&self, bytes: u64, alignment: u64) -> Result<(), ExecutionError> {
        self.admit_bytes(bytes)?;
        if !alignment.is_power_of_two() || alignment > self.max_allocation_alignment {
            return Err(ExecutionError::ConstructionContradiction(format!(
                "allocation alignment {alignment} exceeds target contract {}",
                self.max_allocation_alignment
            )));
        }
        Ok(())
    }

    /// Refuse an allocation of `bytes` beyond the single-allocation limit.
    pub(crate) fn admit_bytes(&self, bytes: u64) -> Result<(), ExecutionError> {
        if bytes > self.max_allocation_bytes {
            return Err(ExecutionError::AllocationCapacity {
                required: bytes.into(),
                available: self.max_allocation_bytes,
            });
        }
        Ok(())
    }
}

/// The backend-neutral allocation core: check `bytes` and `alignment`
/// against `limits` and form the storage with `make`, which charges its
/// entry exactly and names the kind it landed in; it lies along that
/// kind's access path in `memory`, ordered by `access`'s hazard domain
/// where given.
pub(crate) fn allocate_in(
    limits: AllocationLimits,
    memory: &DeviceStores,
    bytes: u64,
    alignment: u64,
    access: Option<Arc<AccessGroup>>,
    make: impl FnOnce() -> Result<(u32, Box<dyn Storage>), ExecutionError>,
) -> Result<Arc<Allocation>, ExecutionError> {
    limits.admit(bytes, alignment)?;
    let (kind, storage) = make()?;
    Ok(Allocation::new_in(fresh_allocation_identity(), bytes, memory.path_of(kind), storage, access))
}

pub(crate) trait Storage: Send + Sync {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError>;
    fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError>;
    fn as_any(&self) -> &dyn Any;
    fn read_only(&self) -> bool {
        false
    }
    /// The host address of the storage's first byte where the host reads
    /// and writes it in place (`DeviceService::host_address`, and never for
    /// read-only storage), valid while the storage lives.
    fn host_address(&self) -> Option<std::ptr::NonNull<u8>>;
}

/// One physical allocation. Views share it, so access exclusion is allocation-wide.
pub(crate) struct Allocation {
    identity: u64,
    bytes: u64,
    /// The access path its storage lies along: that of the kind it landed
    /// in, whose store's ledger entry its backend charged its exact bytes
    /// to.
    path: seismic_topology::AccessPathId,
    // Taken only on drop if the backend cannot establish physical retirement.
    storage: Option<Box<dyn Storage>>,
    access: Arc<AccessGroup>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightRequirement {
    DecodedWeightFitsF16,
    NvFp4ScaleBit7Clear,
}

struct WeightProofCacheEntry {
    requirement: WeightRequirement,
    allocation_id: u64,
    generation: u64,
    representation: seismic_lang::ids::RepresentationId,
    extents: Vec<u64>,
    byte_offset: u64,
    byte_len: u64,
    result: Result<(), String>,
}

/// Proof token returned by [`Allocation::verify_weight`].
///
/// For mutable allocations, captures the allocation and its verified monotonic
/// write generation WITHOUT retaining a host read permit across submission
/// ordering (preventing both single-batch self-deadlock and cross-submission
/// AB-BA deadlock). Under canonical device-permit acquisition and
/// `native.order`, callers invoke [`Self::assert_pinned`] to fail closed if any
/// concurrent host or device writer mutated or acquired the allocation in
/// between.
#[derive(Clone)]
pub(crate) struct WeightProof {
    requirement: WeightRequirement,
    allocation: Option<Arc<Allocation>>,
    generation: Option<u64>,
}

impl std::fmt::Debug for WeightProof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightProof")
            .field("requirement", &self.requirement)
            .field("allocation_id", &self.allocation.as_ref().map(|a| a.identity()))
            .field("generation", &self.generation)
            .finish()
    }
}

impl WeightProof {
    fn trivial(requirement: WeightRequirement) -> Self {
        Self {
            requirement,
            allocation: None,
            generation: None,
        }
    }

    /// Re-verify under submission ordering (`device permits` + `native.order`)
    /// that a mutable allocation's monotonic write generation has not advanced
    /// and no conflicting writer is active or pending.
    pub(crate) fn assert_pinned(&self) -> Result<(), ExecutionError> {
        if let Some(alloc) = &self.allocation {
            alloc.assert_weight_generation_pinned(self.generation, self.requirement)?;
        }
        Ok(())
    }
}

const HOST_POINTER_UNEXPOSED: u8 = 0;
const HOST_POINTER_EXPORTING: u8 = 1;
const HOST_POINTER_EXPOSED: u8 = 2;

/// Panic-safe RAII reservation for `HOST_POINTER_UNEXPOSED -> HOST_POINTER_EXPORTING`.
/// Committing transitions to `HOST_POINTER_EXPOSED` and bumps `write_generation`;
/// dropping without committing reverts `HOST_POINTER_EXPORTING -> HOST_POINTER_UNEXPOSED`
/// and wakes waiting exporters (`mz5tq3 #4`).
pub(crate) struct HostPointerExposureGuard<'a> {
    group: &'a AccessGroup,
    reserved: bool,
}

impl HostPointerExposureGuard<'_> {
    pub(crate) fn commit(mut self) {
        if self.reserved {
            let _state = self
                .group
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
            self.group
                .host_pointer_export
                .store(HOST_POINTER_EXPOSED, Ordering::Release);
            self.group
                .write_generation
                .fetch_add(1, Ordering::Release);
            self.group.changed.notify_all();
            self.reserved = false;
        }
    }
}

impl Drop for HostPointerExposureGuard<'_> {
    fn drop(&mut self) {
        if self.reserved {
            let _state = self.group.state.lock();
            self.group
                .host_pointer_export
                .store(HOST_POINTER_UNEXPOSED, Ordering::Release);
            self.group.changed.notify_all();
            self.reserved = false;
        }
    }
}

#[derive(Default)]
pub(crate) struct AccessGroup {
    state: Mutex<AllocationAccess>,
    changed: Condvar,
    /// An unfenced issue permanently closes every alias. Keep its first
    /// error visible even to the lock-free host pointer export path.
    quarantine: std::sync::OnceLock<Box<ExecutionError>>,
    /// Monotonic counter bumped on every host/device/shared write to any
    /// allocation sharing this access group.
    write_generation: AtomicU64,
    /// Export reservation state machine (`HOST_POINTER_UNEXPOSED` ->
    /// `HOST_POINTER_EXPORTING` -> `HOST_POINTER_EXPOSED`). While `EXPORTING`,
    /// new weight verifications fail closed immediately and
    /// concurrent exporters wait on `changed` until in-flight certified reads
    /// have cleanly drained (`mwwpbu #1`).
    host_pointer_export: std::sync::atomic::AtomicU8,
    /// Set whenever a mutable allocation enters weight
    /// verification. Paired via `SeqCst` with `host_pointer_export` so the
    /// first writable export / protocol publication waits behind any
    /// already-certified GPU read before handing out untracked write authority.
    has_certified_weight_read: std::sync::atomic::AtomicBool,
    /// Per-generation cache of weight proofs keyed by
    /// `(predicate, allocation, generation, representation, extents, byte_offset, byte_len)`.
    weight_proof_cache: Mutex<Vec<WeightProofCacheEntry>>,
}

impl AccessGroup {
    pub(crate) fn check_usable(&self) -> Result<(), ExecutionError> {
        match self.quarantine.get() {
            Some(error) => Err((**error).clone()),
            None => Ok(()),
        }
    }

    /// Publish under the permit lock so waiters cannot miss the notification.
    fn quarantine_locked(&self, error: ExecutionError) {
        self.quarantine.get_or_init(|| Box::new(error));
        self.changed.notify_all();
    }

    fn quarantine(&self, error: ExecutionError) {
        let _state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.quarantine_locked(error);
    }

    /// A wait runs off the permit lock. Lost proof of retirement closes the
    /// whole group even when this particular access came through a pool lease.
    pub(crate) fn observe<T>(&self, result: Result<T, ExecutionError>) -> Result<T, ExecutionError> {
        if let Err(error) = &result {
            if error.is_unfenced() {
                self.quarantine(error.clone());
            }
        }
        result
    }
}

/// A queue of one device on which work can use an allocation. Each runs
/// its work in submission order; they run beside each other.
///
/// The native queues order against each other by what their submissions
/// touch ([`Allocation::queue_order`]); the transfer queue is ordered by its
/// caller (`native::transfer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceQueue {
    Native(NativeQueue),
    /// Host-to-device copies (`native::transfer`), keyed by the producer
    /// `TransferInner`'s unique queue ID so multiple independent transfer
    /// streams (e.g. `Copies` and M7 decode demand DMA) never overwrite each
    /// other's fences on a shared allocation.
    Transfer(u64),
}

/// The newest submitted work of one queue that uses an allocation, until
/// it ends, and the newest that writes it, until it completes. A queue runs
/// its work in submission order, so the newest fence of a kind ends after
/// every earlier one of that queue: it is the only one of that queue access
/// must wait for. A write that faulted stays, so what reads the allocation
/// after it receives its fault, until a later write of the queue replaces it.
#[derive(Default)]
struct QueueFences {
    last_use: Option<Arc<dyn DeviceCompletion>>,
    last_write: Option<Arc<dyn DeviceCompletion>>,
}

/// Queue fences can own executable graphs and device memory. Their last
/// release may wait for a flight that needs this allocation or queue.
/// Move them past exclusion, with one inline slot for the common case of
/// the same submission spanning all bindings.
#[derive(Default)]
pub(crate) struct DisplacedFences {
    first: Option<Arc<dyn DeviceCompletion>>,
    more: Vec<Arc<dyn DeviceCompletion>>,
}

impl DisplacedFences {
    fn keep(&mut self, old: Option<Arc<dyn DeviceCompletion>>) {
        let Some(old) = old else { return };
        match &self.first {
            None => self.first = Some(old),
            Some(first) if Arc::ptr_eq(first, &old) => {}
            Some(_) => self.more.push(old),
        }
    }
}

impl QueueFences {
    /// A drained fault ends a use but stays visible as a failed write.
    /// An unfenced fault ends neither and permanently closes access.
    fn outstanding(&self) -> Result<(bool, bool), ExecutionError> {
        let used = match &self.last_use {
            Some(fence) => !fence.retired()?,
            None => false,
        };
        let written = match &self.last_write {
            None => false,
            Some(fence) => match fence.completed() {
                Ok(done) => !done,
                Err(error) if error.is_unfenced() => return Err(error),
                Err(_) => true,
            },
        };
        Ok((used, written))
    }

    fn prune(&mut self, displaced: &mut DisplacedFences) -> Result<(), ExecutionError> {
        let (used, written) = self.outstanding()?;
        if !used {
            displaced.keep(self.last_use.take());
        }
        if !written {
            displaced.keep(self.last_write.take());
        }
        Ok(())
    }
}

/// Newest uses of a hazard domain at the point a backing is released.
/// Pools retain this snapshot after the allocation's owner goes away.
pub(crate) struct DeviceUses {
    group: Arc<AccessGroup>,
    fences: Vec<Arc<dyn DeviceCompletion>>,
}

impl DeviceUses {
    pub(crate) fn retire(&self) -> Result<(), ExecutionError> {
        self.group.check_usable()?;
        for fence in &self.fences {
            self.group.observe(fence.retire())?;
        }
        self.group.check_usable()
    }

    fn is_empty(&self) -> bool {
        self.fences.is_empty() && !self.quarantined()
    }

    pub(crate) fn quarantined(&self) -> bool {
        self.group.quarantine.get().is_some()
    }

    /// A lost fence must never let a granule return to the free list.
    pub(crate) fn ended(&self) -> bool {
        !self.quarantined() && self.fences.iter().all(|fence| {
            matches!(self.group.observe(fence.retired()), Ok(true))
        })
    }
}

/// Who holds an allocation's permits, by kind: host access, and device
/// work being encoded.
#[derive(Default)]
struct Holders {
    readers: u64,
    writers: u64,
}

impl Holders {
    fn any(&self) -> bool {
        self.readers != 0 || self.writers != 0
    }

    /// Whether access `write` conflicts with these holders: a write with
    /// any, a read with a writer.
    fn conflict(&self, write: bool) -> bool {
        self.writers != 0 || (write && self.readers != 0)
    }
}

/// An allocation's access: its permits' holders and each queue's fences.
/// Host access excludes conflicting host access and the encoding of device
/// work; device encodings exclude conflicting host access but not each
/// other, each queue ordering its own work, native queues ordering against
/// each other by their fences and the caller ordering transfers
/// ([`Allocation::acquire_for_device`]).
#[derive(Default)]
struct AllocationAccess {
    host: Holders,
    device: Holders,
    /// Per [`NativeQueue`], by its discriminant.
    native: [QueueFences; NativeQueue::ALL.len()],
    /// Per independent transfer producer queue ID (`DeviceQueue::Transfer(id)`),
    /// pruned once both `last_use` and `last_write` complete.
    transfers: Vec<(u64, QueueFences)>,
    /// Whether the protocol of the work that uses it orders its accesses
    /// across device queues ([`Allocation::order_by_protocol`]).
    protocol: bool,
}

impl AllocationAccess {
    fn holders(&mut self, holder: Holder) -> &mut Holders {
        match holder {
            Holder::Host => &mut self.host,
            Holder::Device => &mut self.device,
        }
    }

    fn queue(&mut self, queue: DeviceQueue) -> &mut QueueFences {
        match queue {
            DeviceQueue::Native(native) => &mut self.native[native as usize],
            DeviceQueue::Transfer(id) => {
                if let Some(pos) = self.transfers.iter().position(|(qid, _)| *qid == id) {
                    &mut self.transfers[pos].1
                } else {
                    self.transfers.push((id, QueueFences::default()));
                    &mut self.transfers.last_mut().expect("just pushed").1
                }
            }
        }
    }

    fn prune(&mut self, group: &AccessGroup, displaced: &mut DisplacedFences) {
        if group.quarantine.get().is_some() {
            return;
        }
        for fences in self.native.iter_mut().chain(self.transfers.iter_mut().map(|(_, f)| f)) {
            if let Err(error) = fences.prune(displaced) {
                group.quarantine_locked(error);
                return;
            }
        }
        self.transfers.retain(|(_, fences)| {
            fences.last_use.is_some() || fences.last_write.is_some()
        });
    }

    /// A device fence host access of the given kind must wait for: a host
    /// write waits for every device use to end, a host read for device
    /// writes to complete, of every queue (native and transfer).
    fn conflicting_device(
        &mut self,
        group: &AccessGroup,
        write: bool,
        displaced: &mut DisplacedFences,
    ) -> Result<Option<Arc<dyn DeviceCompletion>>, ExecutionError> {
        self.prune(group, displaced);
        group.check_usable()?;
        Ok(self.native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .find_map(|fences| match write {
                true => fences.last_use.clone(),
                false => fences.last_write.clone(),
            }))
    }

    /// The newest use of each active queue (native and transfer).
    fn uses(&mut self, group: &Arc<AccessGroup>, displaced: &mut DisplacedFences) -> DeviceUses {
        self.prune(group, displaced);
        let uses = self
            .native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .filter_map(|fences| fences.last_use.clone())
            .collect();
        DeviceUses { group: Arc::clone(group), fences: uses }
    }
}

impl Allocation {
    pub(crate) fn path(&self) -> seismic_topology::AccessPathId {
        self.path
    }

    #[cfg(test)]
    fn new(identity: u64, bytes: u64, storage: Box<dyn Storage>) -> Arc<Self> {
        let path = seismic_topology::fixtures::recorded::rtx3090().access_paths()[0].id();
        Self::new_in(identity, bytes, path, storage, None)
    }

    /// A fresh allocation in `access`'s hazard domain, or one of its own:
    /// the domain is fixed at construction, before anything can use it.
    pub(crate) fn new_in(
        identity: u64,
        bytes: u64,
        path: seismic_topology::AccessPathId,
        storage: Box<dyn Storage>,
        access: Option<Arc<AccessGroup>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            identity,
            bytes,
            path,
            storage: Some(storage),
            access: access.unwrap_or_default(),
        })
    }

    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    pub(crate) fn storage(&self) -> &dyn Storage {
        self.storage.as_deref().expect("live allocation owns its storage")
    }
    pub(crate) fn access_group(&self) -> &Arc<AccessGroup> {
        &self.access
    }

    pub(crate) fn access_identity(&self) -> usize {
        Arc::as_ptr(self.access_group()) as usize
    }

    pub(crate) fn shares_access_with(&self, other: &Arc<Allocation>) -> bool {
        Arc::ptr_eq(self.access_group(), other.access_group())
    }

    pub(crate) fn is_quarantined(&self) -> bool {
        self.access_group().quarantine.get().is_some()
    }

    /// Permanently close the entire access group on unfenced issue. The
    /// submitter still holds its device permits and retains all bindings
    /// until completion can be proved. Never wait for those permits here.
    pub(crate) fn quarantine_unfenced(&self, error: ExecutionError) {
        self.access_group().quarantine(error.unfenced());
    }

    /// Host access: waits for conflicting host permits and for submitted
    /// device work that conflicts with the access (a host read waits for
    /// device writes; a host write waits for every device use). A read
    /// after a device write that faulted reports its fault.
    pub(crate) fn acquire(self: &Arc<Self>, write: bool) -> Result<AllocationPermit, ExecutionError> {
        let mut displaced = DisplacedFences::default();
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        loop {
            group.check_usable()?;
            if state.host.conflict(write) || state.device.conflict(write) {
                state = group
                    .changed
                    .wait(state)
                    .expect("tensor allocation access lock poisoned while waiting");
                continue;
            }
            let conflict = state.conflicting_device(group, write, &mut displaced)?;
            if conflict.is_none() && displaced.first.is_none() {
                break;
            }
            // A newly granted host permit could itself exclude the Fill
            // answering the final owner's gate. Release, then recheck.
            drop(state);
            drop(std::mem::take(&mut displaced));
            if let Some(fence) = conflict {
                group.observe(if write { fence.retire() } else { fence.ended() })?;
            }
            state = group
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
        }
        Ok(self.grant(state, Holder::Host, write))
    }

    /// Access by device work being encoded for one queue. It excludes host
    /// access for the duration of encoding but never waits for other device
    /// work, nor for another encoding (of its queue or another): the queue
    /// orders its own work, the device orders native work of different
    /// queues by their fences ([`Self::queue_order`]), and the caller orders
    /// transfers.
    /// An encoding can block in the driver behind device work it follows (a
    /// parked kernel), so no other queue's encoding may wait on it: a
    /// transfer that answers the park would never be queued. The submitter
    /// records its completion with [`Allocation::record_device_use`] before
    /// releasing the permit.
    pub(crate) fn acquire_for_device(
        self: &Arc<Self>,
        write: bool,
    ) -> Result<AllocationPermit, ExecutionError> {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        loop {
            group.check_usable()?;
            if !state.host.conflict(write) {
                break;
            }
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned while waiting");
        }
        Ok(self.grant(state, Holder::Device, write))
    }

    /// Record work submitted to `queue` so later host access, and the
    /// storage's release, order after it. Called in the queue's submission
    /// order: `completion` completes after every fence of that queue
    /// recorded before it.
    pub(crate) fn record_device_use(&self, queue: DeviceQueue, completion: Arc<dyn DeviceCompletion>, write: bool) {
        self.record_device_use_into(queue, completion, write, &mut DisplacedFences::default());
    }

    pub(crate) fn record_device_use_into(
        &self,
        queue: DeviceQueue,
        completion: Arc<dyn DeviceCompletion>,
        write: bool,
        displaced: &mut DisplacedFences,
    ) {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        if write {
            group.write_generation.fetch_add(1, Ordering::Release);
        }
        let fences = state.queue(queue);
        if write {
            displaced.keep(fences.last_write.replace(completion.clone()));
        }
        displaced.keep(fences.last_use.replace(completion));
    }

    /// The submitted work of the other native queue that native work on
    /// `queue` using this allocation must follow: its newest use where the
    /// work writes it, its newest write where the work reads it. None of
    /// the transfer queue, which its caller orders (`native::transfer`),
    /// nor of an allocation whose users' protocol orders it
    /// ([`Self::order_by_protocol`]). A queue runs its work in order, so its
    /// newest fence of a kind follows every earlier one. Read under the
    /// device's submission order, in which native fences are recorded.
    /// Work that reads after another queue's write that faulted receives
    /// its fault.
    #[cfg(test)]
    pub(crate) fn queue_order(
        &self,
        queue: NativeQueue,
        write: bool,
    ) -> Result<Vec<Arc<dyn DeviceCompletion>>, ExecutionError> {
        let mut out = Vec::new();
        self.queue_order_into(queue, write, &mut out, &mut DisplacedFences::default())?;
        Ok(out)
    }

    /// Append cross-queue fences that `queue` must follow into `out` without
    /// duplicating fences already present or allocating when no other queue
    /// has active uses.
    pub(crate) fn queue_order_into(
        &self,
        queue: NativeQueue,
        write: bool,
        out: &mut Vec<Arc<dyn DeviceCompletion>>,
        displaced: &mut DisplacedFences,
    ) -> Result<(), ExecutionError> {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        // A permit may have been acquired before an earlier submission
        // failed. Recheck under submission order, even for protocol queues.
        group.check_usable()?;
        if state.protocol {
            return Ok(());
        }
        state.prune(group, displaced);
        group.check_usable()?;
        for other in NativeQueue::ALL {
            if other == queue {
                continue;
            }
            let fences = &state.native[other as usize];
            let fence = match write {
                true => fences.last_use.as_ref(),
                false => fences.last_write.as_ref(),
            };
            if let Some(fence) = fence {
                if let Err(error) = fence.completed() {
                    if error.is_unfenced() {
                        group.quarantine_locked(error.clone());
                    }
                    return Err(error);
                }
                if !out.iter().any(|known| Arc::ptr_eq(known, fence)) {
                    out.push(Arc::clone(fence));
                }
            }
        }
        Ok(())
    }

    /// Order this fresh allocation's device accesses across queues by the
    /// protocol of the work that uses it, not by its fences: no native
    /// queue waits for another's use of it (host access and its release
    /// still wait for every use). For words the host and device work
    /// exchange whose every cross-queue order the exchange gives: a slot
    /// one queue's work requests and another's waits on. Set before
    /// anything uses it.
    pub(crate) fn order_by_protocol(&self) {
        let mut displaced = DisplacedFences::default();
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        assert!(
            state.uses(group, &mut displaced).is_empty()
                && !state.host.any()
                && !state.device.any(),
            "a fresh allocation is unused"
        );
        state.protocol = true;
    }

    /// The newest submitted work of each queue that still uses this
    /// allocation: every use completes once these have.
    pub(crate) fn last_device_uses(&self) -> DeviceUses {
        let mut displaced = DisplacedFences::default();
        let group = self.access_group();
        let uses = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned")
            .uses(group, &mut displaced);
        uses
    }

    fn grant(
        self: &Arc<Self>,
        mut state: MutexGuard<'_, AllocationAccess>,
        holder: Holder,
        write: bool,
    ) -> AllocationPermit {
        let holders = state.holders(holder);
        let count = if write { &mut holders.writers } else { &mut holders.readers };
        *count = count.checked_add(1).expect("tensor allocation permit count overflowed");
        if write {
            self.access_group()
                .write_generation
                .fetch_add(1, Ordering::Release);
        }
        drop(state);
        AllocationPermit {
            allocation: self.clone(),
            holder,
            write,
        }
    }

    /// Probe the host permit without waiting for device work.
    #[cfg(test)]
    pub(crate) fn try_acquire(self: &Arc<Self>, write: bool) -> Option<AllocationPermit> {
        let mut displaced = DisplacedFences::default();
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        group.check_usable().ok()?;
        if state.host.conflict(write)
            || state.device.conflict(write)
            || state.conflicting_device(group, write, &mut displaced).ok()?.is_some()
        {
            return None;
        }
        Some(self.grant(state, Holder::Host, write))
    }

    pub(crate) fn bump_write_generation(&self) {
        self.access_group()
            .write_generation
            .fetch_add(1, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn is_host_pointer_exposed(&self) -> bool {
        self.access_group()
            .host_pointer_export
            .load(Ordering::Acquire)
            != HOST_POINTER_UNEXPOSED
    }

    /// Reserve a host-pointer exposure transition (`UNEXPOSED -> EXPORTING`),
    /// draining any in-flight certified F16 reads if needed.
    ///
    /// Call [`HostPointerExposureGuard::commit`] once the write or pointer export
    /// actually succeeds; dropping without committing reverts `EXPORTING ->
    /// UNEXPOSED` and wakes waiting exporters so failed/spurious CAS attempts
    /// followed by a no-op preserve allocation certification (`mz5tq3 #4`).
    pub(crate) fn begin_host_pointer_exposure(
        self: &Arc<Self>,
    ) -> Result<HostPointerExposureGuard<'_>, ExecutionError> {
        let group = self.access_group();
        if group.host_pointer_export.load(Ordering::Acquire) == HOST_POINTER_EXPOSED {
            group.check_usable()?;
            return Ok(HostPointerExposureGuard {
                group,
                reserved: false,
            });
        }
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        while group.host_pointer_export.load(Ordering::Acquire) == HOST_POINTER_EXPORTING {
            group.check_usable()?;
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned");
        }
        group.check_usable()?;
        if group.host_pointer_export.load(Ordering::Acquire) == HOST_POINTER_EXPOSED {
            return Ok(HostPointerExposureGuard {
                group,
                reserved: false,
            });
        }
        // Reserve export with `SeqCst` BEFORE checking `has_certified_weight_read`
        // (paired with `verify_weight`). Any new verification
        // now fails closed immediately, and any concurrent exporter waits on
        // `group.changed` until certified reads have cleanly drained (`mwwpbu #1`).
        group
            .host_pointer_export
            .store(HOST_POINTER_EXPORTING, Ordering::SeqCst);
        let guard = HostPointerExposureGuard {
            group,
            reserved: true,
        };
        let needs_drain = group.has_certified_weight_read.load(Ordering::SeqCst);
        drop(state);
        if needs_drain {
            // Drain all in-flight certified GPU reads (releasing the write permit
            // before returning) and propagate any `IssuedUnfenced` or device-fault
            // error; `guard` drops on error/unwind and reverts `EXPORTING -> UNEXPOSED`.
            let _permit = self.acquire(true)?;
        }
        Ok(guard)
    }

    pub(crate) fn mark_host_pointer_exposed(self: &Arc<Self>) -> Result<(), ExecutionError> {
        self.begin_host_pointer_exposure()?.commit();
        Ok(())
    }

    pub(crate) fn effective_write_generation(&self) -> Option<u64> {
        let group = self.access_group();
        (group.host_pointer_export.load(Ordering::Acquire) == HOST_POINTER_UNEXPOSED)
            .then(|| group.write_generation.load(Ordering::Acquire))
    }

    #[cfg(test)]
    fn verify_decoded_weight_fits_f16(
        self: &Arc<Self>,
        representation: seismic_lang::ids::RepresentationId,
        extents: &[u64],
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<WeightProof, ExecutionError> {
        self.verify_weight(WeightRequirement::DecodedWeightFitsF16, representation, extents, byte_offset, byte_len)
    }

    /// A proof belongs to one predicate and physical view at one generation.
    /// Shared access groups do not imply shared bytes.
    pub(crate) fn verify_weight(
        self: &Arc<Self>,
        requirement: WeightRequirement,
        representation: seismic_lang::ids::RepresentationId,
        extents: &[u64],
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<WeightProof, ExecutionError> {
        let info = seismic_lang::registry::representation_info(representation);
        let format = seismic_operand::OperandFormat::from_registry_name(info.name).map_err(|e| {
            ExecutionError::SubmissionFailed(format!(
                "{requirement:?} unsupported representation '{}': {e}",
                info.name
            ))
        })?;
        if requirement == WeightRequirement::DecodedWeightFitsF16 && (format.decoded_range_fits_f16() || byte_len == 0) {
            return Ok(WeightProof::trivial(requirement));
        }
        let read_only = self.storage().read_only();
        let alloc_id = self.identity();
        if !read_only {
            let group = self.access_group();
            // Publish certified-read participation with `SeqCst` BEFORE checking
            // `host_pointer_export` (paired with `mark_host_pointer_exposed`'s
            // `SeqCst` reservation) so either this verification fails closed or
            // the first writable export waits behind this read.
            group.has_certified_weight_read.store(true, Ordering::SeqCst);
            if group.host_pointer_export.load(Ordering::SeqCst) != HOST_POINTER_UNEXPOSED {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "{requirement:?} failed closed: mutable allocation {alloc_id} exposed a raw host pointer with untracked write authority"
                )));
            }
        }
        // Mutable allocations acquire a host read permit while reading/verifying
        // bytes so in-flight writers complete first, then release the permit
        // before returning so submission ordering can acquire the full device
        // access set in canonical order without deadlock (`md6q9t #1`).
        let _permit = if read_only {
            None
        } else {
            Some(self.acquire(false)?)
        };
        let gen_under_permit = if read_only {
            self.effective_write_generation()
        } else {
            let Some(gen) = self.effective_write_generation() else {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "{requirement:?} failed closed: mutable allocation {alloc_id} exposed a raw host pointer with untracked write authority"
                )));
            };
            Some(gen)
        };
        if let Some(gen) = gen_under_permit {
            let cache = self
                .access_group()
                .weight_proof_cache
                .lock()
                .expect("weight_proof_cache lock poisoned");
            if let Some(entry) = cache.iter().find(|e| {
                e.requirement == requirement && e.allocation_id == alloc_id
                    && e.generation == gen
                    && e.representation == representation
                    && e.byte_offset == byte_offset
                    && e.byte_len == byte_len
                    && e.extents.as_slice() == extents
            }) {
                entry
                    .result
                    .clone()
                    .map_err(ExecutionError::SubmissionFailed)?;
                return Ok(WeightProof {
                    requirement,
                    allocation: (!read_only).then(|| Arc::clone(self)),
                    generation: Some(gen),
                });
            }
        }
        let len_usize = usize::try_from(byte_len).map_err(|_| {
            ExecutionError::SubmissionFailed(format!(
                "{requirement:?}: view byte_len {byte_len} exceeds host addressable range"
            ))
        })?;
        let result = match requirement {
            WeightRequirement::DecodedWeightFitsF16 => {
                let mut bytes = vec![0u8; len_usize];
                self.storage().read(byte_offset, &mut bytes)?;
                format.verify_decoded_weight_fits_f16_for_extents(extents, &bytes)
            }
            WeightRequirement::NvFp4ScaleBit7Clear => {
                // Avoid a matrix-sized host copy. Each tile's swizzled
                // scale bytes are close together even for large MoE banks.
                let mut bytes = vec![0u8; len_usize.min(1 << 20)];
                let mut window = 0..0;
                let mut io_error = None;
                let verified = format.verify_nvfp4_scales(extents, byte_len, |offset| {
                    if !window.contains(&offset) {
                        let start = offset / bytes.len() as u64 * bytes.len() as u64;
                        window = start..byte_len.min(start.saturating_add(bytes.len() as u64));
                        if let Err(error) = self.storage().read(
                            byte_offset + start, &mut bytes[..(window.end - start) as usize],
                        ) {
                            // A transient storage failure says nothing about the scales.
                            io_error = Some(error);
                            return Err("scale read failed".into());
                        }
                    }
                    Ok(bytes[(offset - window.start) as usize])
                });
                if let Some(error) = io_error {
                    return Err(error);
                }
                verified
            }
        };
        let gen_after = self.effective_write_generation();
        if gen_after != gen_under_permit {
            return Err(ExecutionError::SubmissionFailed(format!(
                "{requirement:?} failed closed: allocation {alloc_id} write generation changed concurrently during verification ({gen_under_permit:?} -> {gen_after:?})"
            )));
        }
        if let Some(gen) = gen_under_permit {
            let mut cache = self
                .access_group()
                .weight_proof_cache
                .lock()
                .expect("weight_proof_cache lock poisoned");
            cache.retain(|e| e.generation == gen);
            if !cache.iter().any(|e| {
                e.requirement == requirement && e.allocation_id == alloc_id
                    && e.representation == representation
                    && e.byte_offset == byte_offset
                    && e.byte_len == byte_len
                    && e.extents.as_slice() == extents
            }) {
                cache.push(WeightProofCacheEntry {
                    requirement,
                    allocation_id: alloc_id,
                    generation: gen,
                    representation,
                    extents: extents.to_vec(),
                    byte_offset,
                    byte_len,
                    result: result.clone(),
                });
            }
        }
        result.map_err(ExecutionError::SubmissionFailed)?;
        Ok(WeightProof {
            requirement,
            allocation: (!read_only).then(|| Arc::clone(self)),
            generation: gen_under_permit,
        })
    }

    /// Re-verify under submission ordering (`device permits` + `native.order`)
    /// that a mutable allocation's monotonic write generation has not advanced
    /// and no host or device writer is active or pending since
    /// `verify_weight`.
    pub(crate) fn assert_weight_generation_pinned(
        &self,
        expected_gen: Option<u64>,
        requirement: WeightRequirement,
    ) -> Result<(), ExecutionError> {
        if self.storage().read_only() {
            return Ok(());
        }
        let alloc_id = self.identity();
        let Some(expected) = expected_gen else {
            return Err(ExecutionError::SubmissionFailed(format!(
                "{requirement:?} failed closed: mutable allocation {alloc_id} exposed a raw host pointer and cannot be pinned"
            )));
        };
        let group = self.access_group();
        let state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        group.check_usable()?;
        let current = self.effective_write_generation();
        let conflict = current != Some(expected)
            || state.host.writers != 0
            || state.device.writers != 0
            // Under submission order. Check writer completion without
            // releasing a fence that may own the last executable.
            || state.native.iter().chain(state.transfers.iter().map(|(_, f)| f))
                .try_fold(false, |pending, fences| {
                    fences.outstanding()
                        .inspect_err(|error| group.quarantine_locked(error.clone()))
                        .map(|(_, written)| pending || written)
                })?;
        drop(state);
        if conflict {
            return Err(ExecutionError::SubmissionFailed(format!(
                "{requirement:?} failed closed: allocation {alloc_id} was concurrently mutated or has an active writer under submission ordering (expected gen {expected}, observed {current:?})"
            )));
        }
        Ok(())
    }
}

impl Drop for Allocation {
    /// Storage is released only after every submitted device use finishes.
    fn drop(&mut self) {
        seismic_memory::assert_blocking_allocation_allowed("driver::Allocation::drop");
        let mut displaced = DisplacedFences::default();
        let group = self.access_group();
        let uses = group
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .uses(group, &mut displaced);
        if uses.retire().is_err() {
            // The driver may still use both the backing and the submission
            // objects. Storage owns its physical charge until it is dropped.
            std::mem::forget(self.storage.take());
            std::mem::forget(uses);
        }
    }
}

/// Whose permit: host access, or device work being encoded.
#[derive(Clone, Copy)]
enum Holder {
    Host,
    Device,
}

pub(crate) struct AllocationPermit {
    allocation: Arc<Allocation>,
    holder: Holder,
    write: bool,
}

impl AllocationPermit {
    pub(crate) fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }
    pub(crate) fn owns(&self, allocation: &Arc<Allocation>) -> bool {
        Arc::ptr_eq(&self.allocation, allocation)
    }
    pub(crate) fn read(
        &self,
        allocation: &Arc<Allocation>,
        offset: u64,
        into: &mut [u8],
    ) -> Result<(), ExecutionError> {
        assert!(
            self.owns(allocation),
            "allocation read uses a different allocation's permit"
        );
        assert!(
            offset
                .checked_add(into.len() as u64)
                .is_some_and(|end| end <= allocation.bytes()),
            "allocation read exceeds its admitted backing"
        );
        self.allocation.storage().read(offset, into)
    }
}

impl Drop for AllocationPermit {
    fn drop(&mut self) {
        let group = self.allocation.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned while releasing");
        let holders = state.holders(self.holder);
        let count = if self.write { &mut holders.writers } else { &mut holders.readers };
        *count = count.checked_sub(1).expect("a permit released that was never granted");
        group.changed.notify_all();
    }
}


pub(crate) fn write_zeros(storage: &dyn Storage, start: u64, byte_len: u64) -> Result<(), ExecutionError> {
    seismic_memory::assert_blocking_allocation_allowed("driver::write_zeros");
    const CHUNK: usize = 1 << 20;
    let zeros = vec![0u8; CHUNK.min(usize::try_from(byte_len).unwrap_or(CHUNK))];
    let mut offset = 0u64;
    while offset < byte_len {
        let length = usize::try_from((byte_len - offset).min(CHUNK as u64)).unwrap_or(CHUNK);
        storage.write(start + offset, &zeros[..length])?;
        offset += length as u64;
    }
    Ok(())
}

#[cfg(test)]
mod decoded_f16_tests {
    use super::*;
    use std::sync::Mutex;

    struct MemStorage(Mutex<Vec<u8>>);
    impl Storage for MemStorage {
        fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
            let guard = self.0.lock().unwrap();
            let start = offset as usize;
            into.copy_from_slice(&guard[start..start + into.len()]);
            Ok(())
        }
        fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
            let mut guard = self.0.lock().unwrap();
            let start = offset as usize;
            guard[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
            None
        }
    }

    fn q8_0_block(scale_f16_bits: u16, code0: i8) -> [u8; 34] {
        let mut blk = [0u8; 34];
        blk[0..2].copy_from_slice(&scale_f16_bits.to_le_bytes());
        blk[2] = code0 as u8;
        blk
    }

    #[test]
    fn nvfp4_scale_receipt_tracks_predicate_view_and_generation() {
        let repr = seismic_operand::OperandFormat::from_registry_name("gguf_nvfp4").unwrap().repr();
        let mut data = vec![0xff; 72];
        data[..4].fill(0x38);
        let alloc = Allocation::new(1, 72, Box::new(MemStorage(Mutex::new(data))));
        let check = |offset| alloc.verify_weight(
            WeightRequirement::NvFp4ScaleBit7Clear, repr, &[1, 64], offset, 36,
        );
        let receipt = check(0).unwrap();
        assert!(check(36).unwrap_err().to_string().contains("scale bit 7"));
        {
            let _permit = alloc.acquire(true).unwrap();
            alloc.storage().write(3, &[0x80]).unwrap();
        }
        assert!(receipt.assert_pinned().is_err());
        assert!(check(0).unwrap_err().to_string().contains("scale bit 7"));
    }

    #[test]
    fn decoded_weight_fits_f16_tracks_write_generation_and_rejects_overflow() {
        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        // Valid block: scale = 0.25f16 (0x3400), code = 2 -> max |decoded| = 0.25 * 127 = 31.75 <= 65504.
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(1, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        // 1. Initial verification passes and caches at generation 0.
        alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("safe Q8_0 block must pass DecodedWeightFitsF16");
        alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("cached safe Q8_0 block must pass DecodedWeightFitsF16");

        // 2. Mutate allocation via write permit to scale = 32768.0f16 (0x7800), code = 2 -> overflows FP16.
        let overflow = q8_0_block(0x7800, 2);
        {
            let _w = alloc.acquire(true).expect("acquire write permit");
            alloc.storage().write(0, &overflow).expect("write overflow block");
        }
        let err = alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect_err("mutated Q8_0 block with scale=32768 must fail DecodedWeightFitsF16");
        assert!(
            err.to_string().contains("DecodedWeightFitsF16"),
            "unexpected error: {err}"
        );

        // 3. Restore safe block -> generation bumps again -> passes.
        {
            let _w = alloc.acquire(true).expect("acquire write permit");
            alloc.storage().write(0, &safe).expect("restore safe block");
        }
        alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("restored safe Q8_0 block must pass DecodedWeightFitsF16");
    }

    #[test]
    fn decoded_weight_fits_f16_proof_pins_generation_without_holding_host_permit_deadlock() {
        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        let safe = q8_0_block(0x3400, 2);
        let overflow = q8_0_block(0x7800, 2);
        let alloc = Allocation::new(2, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        // Proof captures verified generation WITHOUT retaining a host read
        // permit across submission ordering (`md6q9t #1`), so acquiring device
        // permits in canonical order can never deadlock.
        let proof = alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("safe Q8_0 block must pass DecodedWeightFitsF16");
        assert!(proof.allocation.is_some());
        let verified_gen = proof.generation;
        // Device read permit excludes concurrent host writers during submission,
        // and `assert_pinned` succeeds while no writer mutated the allocation.
        let dev_read = alloc.acquire_for_device(false).expect("acquire device read");
        assert!(
            alloc.try_acquire(true).is_none(),
            "concurrent host writer must be blocked while device read permit is held"
        );
        proof
            .assert_pinned()
            .expect("generation remains pinned while no writer ran");
        drop(dev_read);

        // If a concurrent writer mutates the allocation between verification and
        // submission ordering, `assert_pinned` MUST fail closed.
        {
            let _w = alloc.acquire(true).expect("acquire write permit");
            alloc.storage().write(0, &overflow).expect("write overflow block");
        }
        let err = alloc
            .assert_weight_generation_pinned(verified_gen, proof.requirement)
            .expect_err("mutated allocation must fail pinned generation check");
        assert!(
            err.to_string().contains("DecodedWeightFitsF16"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn allocation_aliases_share_writer_generations() {
        let alloc = Allocation::new(3, 34, Box::new(MemStorage(Mutex::new(vec![0; 34]))));
        let alias = Allocation::new_in(
            4, 34, alloc.path, Box::new(MemStorage(Mutex::new(vec![0; 34]))),
            Some(alloc.access_group().clone()),
        );
        let initial = alloc.effective_write_generation().unwrap();
        drop(alias.acquire_for_device(true).unwrap());
        let written = alloc.effective_write_generation().unwrap();
        assert!(written > initial);
        assert_eq!(alias.effective_write_generation(), Some(written));
        drop(alias);
        assert_eq!(alloc.effective_write_generation(), Some(written));
    }

    #[test]
    fn graph_lifecycle_last_fence_outlives_queue_and_permits() {
        use crate::native::{NativeState, QueueIssue};
        struct Fence {
            native: Arc<NativeState>,
            group: std::sync::Weak<AccessGroup>,
            complete: bool,
            retired: Arc<std::sync::atomic::AtomicBool>,
        }
        impl DeviceCompletion for Fence {
            fn completed(&self) -> Result<bool, ExecutionError> { Ok(self.complete) }
            fn ended(&self) -> Result<(), ExecutionError> { Ok(()) }
        }
        impl Drop for Fence {
            fn drop(&mut self) {
                let group = self.group.upgrade().unwrap();
                let state = group.state.try_lock().expect("allocation lock released before destruction");
                assert!(!state.device.any());
                assert!(self.native.order_available(), "Fill must be able to answer a parked flight");
                self.retired.store(true, Ordering::Release);
            }
        }
        for complete in [true, false] {
            let native = Arc::new(NativeState::default());
            let alloc = Allocation::new(41, 1, Box::new(MemStorage(Mutex::new(vec![0]))));
            let retired = Arc::new(std::sync::atomic::AtomicBool::new(false));
            alloc.record_device_use(DeviceQueue::Native(NativeQueue::Compute), Arc::new(Fence {
                native: native.clone(),
                group: Arc::downgrade(alloc.access_group()),
                complete,
                retired: retired.clone(),
            }), true);
            let issue = QueueIssue::with_permits(
                &native, NativeQueue::Compute, [(alloc.acquire_for_device(true).unwrap(), true)],
            ).unwrap();
            assert!(!retired.load(Ordering::Acquire));
            let next: Arc<dyn DeviceCompletion> = Arc::new(Fault {
                error: ExecutionError::SubmissionFailed("retired".into()),
                pending_until_wait: false,
            });
            issue.publish(&next);
            assert!(retired.load(Ordering::Acquire));
        }
    }

    struct Fault {
        error: ExecutionError,
        pending_until_wait: bool,
    }

    impl DeviceCompletion for Fault {
        fn completed(&self) -> Result<bool, ExecutionError> {
            if self.pending_until_wait { Ok(false) } else { Err(self.error.clone()) }
        }

        fn ended(&self) -> Result<(), ExecutionError> {
            Err(self.error.clone())
        }
    }

    #[test]
    fn unfenced_poll_and_wait_close_aliases_for_reads_and_writes() {
        let lost = ExecutionError::SynchronizationFailed("lost fence".into()).unfenced();
        for pending_until_wait in [false, true] {
            for write in [false, true] {
                let alloc = Allocation::new(41, 1, Box::new(MemStorage(Mutex::new(vec![0]))));
                let alias = Allocation::new_in(
                    42, 1, alloc.path, Box::new(MemStorage(Mutex::new(vec![0]))),
                    Some(alloc.access_group().clone()),
                );
                alloc.record_device_use(
                    DeviceQueue::Transfer(7),
                    Arc::new(Fault { error: lost.clone(), pending_until_wait }),
                    write,
                );
                let uses = alias.last_device_uses();
                assert!(!uses.ended());
                assert_eq!(alias.acquire(!write).err(), Some(lost.clone()));
                assert_eq!(uses.retire(), Err(lost.clone()));
                assert!(!uses.ended());
                assert_eq!(alloc.acquire_for_device(false).err(), Some(lost.clone()));
                assert_eq!(alloc.queue_order(NativeQueue::Compute, true).err(), Some(lost.clone()));
            }
        }
    }

    #[test]
    fn drained_fault_allows_overwrite_but_preserves_the_read_error() {
        let alloc = Allocation::new(50, 1, Box::new(MemStorage(Mutex::new(vec![0]))));
        let error = ExecutionError::SubmissionFailed("failed before retirement".into());
        alloc.record_device_use(
            DeviceQueue::Native(NativeQueue::Compute),
            Arc::new(Fault { error: error.clone(), pending_until_wait: false }),
            true,
        );
        assert!(alloc.last_device_uses().ended());
        assert_eq!(alloc.acquire(false).err(), Some(error));
        assert!(alloc.acquire(true).is_ok());
        assert!(!alloc.is_quarantined());
    }

    #[test]
    fn unfenced_access_closes_every_alias_even_on_protocol_queues() {
        let alloc = Allocation::new(7, 1, Box::new(MemStorage(Mutex::new(vec![0]))));
        alloc.order_by_protocol();
        let alias = Allocation::new_in(
            8, 1, alloc.path, Box::new(MemStorage(Mutex::new(vec![0]))),
            Some(alloc.access_group().clone()),
        );
        alias.mark_host_pointer_exposed().unwrap();
        let permit = alloc.acquire_for_device(true).unwrap();
        let error = ExecutionError::SubmissionFailed("unfenced issue".into());
        alloc.quarantine_unfenced(error.clone());
        let error = error.unfenced();
        // The failed issuer still holds a permit. Conflicts must fail
        // immediately instead of waiting for that permit to be released.
        assert_eq!(alias.mark_host_pointer_exposed(), Err(error.clone()));
        assert_eq!(alias.acquire(false).err(), Some(error.clone()));
        assert_eq!(alias.acquire_for_device(true).err(), Some(error.clone()));
        for queue in NativeQueue::ALL {
            assert_eq!(alias.queue_order(queue, false).err(), Some(error.clone()));
        }
        drop(permit);
        drop(alloc);
        assert_eq!(alias.acquire(true).err(), Some(error));
    }

    #[test]
    fn decoded_weight_fits_f16_rejects_pointer_exposed_mutable_allocation() {
        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(4, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        // A raw writable pointer bypasses the tracked write generation.
        alloc
            .mark_host_pointer_exposed()
            .expect("exporting uncontended allocation succeeds");
        let err = alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect_err("pointer-exposed mutable allocation must fail closed");
        assert!(
            err.to_string().contains("exposed a raw host pointer"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn concurrent_host_pointer_export_waits_for_certified_read_drain() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(5, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        let proof = alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("safe Q8_0 block passes DecodedWeightFitsF16");
        let dev_read = alloc.acquire_for_device(false).expect("acquire device read");
        proof.assert_pinned().expect("generation pinned");

        let done1 = Arc::new(AtomicBool::new(false));
        let done2 = Arc::new(AtomicBool::new(false));
        let a1 = Arc::clone(&alloc);
        let d1 = Arc::clone(&done1);
        let t1 = std::thread::spawn(move || {
            a1.mark_host_pointer_exposed().expect("exporter 1 succeeds");
            d1.store(true, Ordering::Release);
        });
        // Wait until exporter 1 enters `HOST_POINTER_EXPORTING`.
        while alloc
            .access_group()
            .host_pointer_export
            .load(Ordering::Acquire)
            != HOST_POINTER_EXPORTING
        {
            std::thread::yield_now();
        }
        let a2 = Arc::clone(&alloc);
        let d2 = Arc::clone(&done2);
        let t2 = std::thread::spawn(move || {
            a2.mark_host_pointer_exposed().expect("exporter 2 succeeds");
            d2.store(true, Ordering::Release);
        });

        std::thread::sleep(Duration::from_millis(25));
        assert!(
            !done1.load(Ordering::Acquire) && !done2.load(Ordering::Acquire),
            "neither exporter may return before certified device read drains"
        );

        drop(dev_read);
        t1.join().expect("exporter 1 thread");
        t2.join().expect("exporter 2 thread");
        assert!(done1.load(Ordering::Acquire) && done2.load(Ordering::Acquire));
        assert_eq!(
            alloc
                .access_group()
                .host_pointer_export
                .load(Ordering::Acquire),
            HOST_POINTER_EXPOSED
        );
    }

    #[test]
    fn host_pointer_export_propagates_quarantine_error_without_exposing() {
        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(6, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        let _proof = alloc
            .verify_decoded_weight_fits_f16(q8_repr, &[1, 32], 0, 34)
            .expect("safe Q8_0 block passes DecodedWeightFitsF16");

        alloc.quarantine_unfenced(ExecutionError::SubmissionFailed(
            "simulated IssuedUnfenced".into(),
        ));

        let err = alloc
            .mark_host_pointer_exposed()
            .expect_err("quarantined certified allocation must propagate acquire(true) error");
        assert!(err.is_unfenced());
        assert!(
            err.to_string().contains("simulated IssuedUnfenced"),
            "unexpected error: {err}"
        );
        assert_eq!(
            alloc
                .access_group()
                .host_pointer_export
                .load(Ordering::Acquire),
            HOST_POINTER_UNEXPOSED,
            "failed export must not transition allocation to EXPOSED"
        );
    }
}

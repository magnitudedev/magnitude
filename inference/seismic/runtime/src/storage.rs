//! Backend-neutral physical allocation, access synchronization, and storage layer.

use crate::api::kernel::EncodedArgs;
use crate::completion::DeviceCompletion;
use crate::memory::DeviceStores;
use crate::native::NativeQueue;
use seismic_lang::entry::{CallSchema, ParameterKind};
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::invocation::DeviceIdentity;
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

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
    /// Weak self-handle initialized via `Arc::new_cyclic` so any live
    /// `&Allocation` can yield a non-owning weak dependency or upgrade to a
    /// strong lease without extra heap allocations or ownership cycles.
    self_weak: Weak<Self>,
    /// The record tables of the views record ports bind
    /// ([`Allocation::view_table`]), one for each record size and phase,
    /// formed once and held with the storage they address.
    view_tables: Mutex<Vec<ViewTable>>,
    /// The record tables graph workspaces formed over this allocation
    /// ([`Allocation::hold_table`]),
    /// each part of its storage while it lives: charged and observed with
    /// it.
    tables: Mutex<Vec<Weak<Allocation>>>,
    /// The access path its storage lies along: that of the kind it landed
    /// in, whose store's ledger entry its backend charged its exact bytes
    /// to.
    path: seismic_topology::AccessPathId,
    storage: Box<dyn Storage>,
    access: Arc<AccessGroup>,
}

/// The record table of an allocation's `records` `record`-byte records from
/// byte `phase` ([`Allocation::view_table`]).
struct ViewTable {
    record: u64,
    phase: u64,
    records: u64,
    table: Arc<Allocation>,
}

struct DecodedF16CacheEntry {
    allocation_id: u64,
    generation: u64,
    representation: seismic_lang::ids::RepresentationId,
    extents: Vec<u64>,
    byte_offset: u64,
    byte_len: u64,
    result: Result<(), String>,
}

/// Proof token returned by [`Allocation::verify_decoded_weight_fits_f16`].
///
/// For mutable allocations, captures the allocation and its verified monotonic
/// write generation WITHOUT retaining a host read permit across submission
/// ordering (preventing both single-batch self-deadlock and cross-submission
/// AB-BA deadlock). Under canonical device-permit acquisition and
/// `native.order`, callers invoke [`Self::assert_pinned`] to fail closed if any
/// concurrent host or device writer mutated or acquired the allocation in
/// between.
pub(crate) struct DecodedWeightF16Proof {
    allocation: Option<Arc<Allocation>>,
    generation: Option<u64>,
}

impl std::fmt::Debug for DecodedWeightF16Proof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodedWeightF16Proof")
            .field("allocation_id", &self.allocation.as_ref().map(|a| a.identity()))
            .field("generation", &self.generation)
            .finish()
    }
}

impl DecodedWeightF16Proof {
    fn trivial() -> Self {
        Self {
            allocation: None,
            generation: None,
        }
    }

    pub(crate) fn allocation(&self) -> Option<&Arc<Allocation>> {
        self.allocation.as_ref()
    }

    pub(crate) fn generation(&self) -> Option<u64> {
        self.generation
    }

    pub(crate) fn needs_pin(&self) -> bool {
        self.allocation.is_some()
    }

    /// Re-verify under submission ordering (`device permits` + `native.order`)
    /// that a mutable allocation's monotonic write generation has not advanced
    /// and no conflicting writer is active or pending.
    pub(crate) fn assert_pinned(&self) -> Result<(), ExecutionError> {
        if let Some(alloc) = &self.allocation {
            alloc.assert_decoded_f16_generation_pinned(self.generation)?;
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
    /// Monotonic counter bumped on every host/device/shared write to any
    /// allocation sharing this access group.
    write_generation: AtomicU64,
    /// Export reservation state machine (`HOST_POINTER_UNEXPOSED` ->
    /// `HOST_POINTER_EXPORTING` -> `HOST_POINTER_EXPOSED`). While `EXPORTING`,
    /// new `DecodedWeightFitsF16` verifications fail closed immediately and
    /// concurrent exporters wait on `changed` until in-flight certified reads
    /// have cleanly drained (`mwwpbu #1`).
    host_pointer_export: std::sync::atomic::AtomicU8,
    /// Set whenever a mutable allocation enters `DecodedWeightFitsF16`
    /// verification. Paired via `SeqCst` with `host_pointer_export` so the
    /// first writable export / protocol publication waits behind any
    /// already-certified GPU read before handing out untracked write authority.
    has_certified_f16_read: std::sync::atomic::AtomicBool,
    /// Fast-path flag set when any `WholeStepTracker` that writes this access
    /// group is attached.
    has_written_whole_step: std::sync::atomic::AtomicBool,
    /// Per-generation cache of `DecodedWeightFitsF16` proofs keyed by
    /// `(generation, representation, byte_offset, byte_len)`.
    decoded_f16_cache: Mutex<Vec<DecodedF16CacheEntry>>,
}

/// Per-`CompiledWholeStep` hazard tracker attached to every non-read-only
/// allocation bound into that compiled step. Replaces O(N_allocs) per-step
/// mutex/fence walks in `CompiledWholeStep::launch` with O(1) acquire/record
/// while isolating `IssuedUnfenced` quarantine strictly to the affected
/// compiled step's allocations (failing fast on both host access and cross-queue
/// `Fill` ordering without hanging unrelated compiled steps).
pub(crate) struct WholeStepTracker {
    state: Mutex<WholeStepHazardState>,
    changed: Condvar,
    fill_epoch: std::sync::atomic::AtomicU64,
    /// Shared monotonic write-epoch counter retained alongside each
    /// `Weak<WholeStepTracker>` on attached `AllocationAccess` records so that
    /// when a writing tracker drops, its exact final write epoch is folded into
    /// `AccessGroup::write_generation` atomically under `state` lock without
    /// any drop/aliasing window (`md6q9t #2`).
    write_epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl Default for WholeStepTracker {
    fn default() -> Self {
        Self {
            state: Mutex::new(WholeStepHazardState::default()),
            changed: Condvar::new( ),
            fill_epoch: AtomicU64::new(0),
            write_epoch: Arc::new(AtomicU64::new(0)),
        }
    }
}

#[derive(Default)]
struct WholeStepHazardState {
    encoding: u64,
    host_readers: u64,
    host_writers: u64,
    fences: QueueFences,
    /// Terminal fault recorded on `IssuedUnfenced`: refuses subsequent launches,
    /// conflicting host access, and conflicting cross-queue `Fill` ordering
    /// without leaving `encoding` permanently nonzero.
    quarantined: Option<ExecutionError>,
}

pub(crate) struct WholeStepLaunchPermit {
    tracker: Arc<WholeStepTracker>,
    armed: bool,
}

/// Global monotonic counter bumped whenever any [`WholeStepTracker`] enters
/// terminal unfenced quarantine, allowing steady-state `CompiledWholeStep`
/// launches to skip scanning `access` for cross-tracker faults in O(1) while
/// immediately detecting shared-binding faults across graphs.
static GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH: AtomicU64 = AtomicU64::new(0);

impl WholeStepLaunchPermit {
    pub(crate) fn finish_ok(
        mut self,
        completion: Arc<dyn DeviceCompletion>,
        has_writes: bool,
    ) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        if has_writes {
            state.fences.last_write = Some(completion.clone());
            self.tracker.write_epoch.fetch_add(1, Ordering::Release);
        }
        state.fences.last_use = Some(completion);
        state.encoding = state
            .encoding
            .checked_sub(1)
            .expect("whole-step encoding count underflowed");
        if state.encoding == 0 {
            self.tracker.changed.notify_all();
        }
        self.armed = false;
    }

    /// Permanently quarantine this whole-step tracker on `IssuedUnfenced` so
    /// conflicting host access and cross-queue `Fill` ordering on affected
    /// allocations fail fast with `error` instead of hanging or racing
    /// unquiesced GPU work, while releasing `encoding` and waking waiters.
    pub(crate) fn quarantine_unfenced(mut self, error: ExecutionError) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        if state.quarantined.is_none() {
            state.quarantined = Some(error);
            GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH.fetch_add(1, Ordering::Release);
        }
        state.encoding = state
            .encoding
            .checked_sub(1)
            .expect("whole-step encoding count underflowed");
        self.tracker.changed.notify_all();
        drop(state);
        // Retain the tracker permanently so Weak<WholeStepTracker> entries on
        // affected allocations always observe the terminal fault state.
        std::mem::forget(Arc::clone(&self.tracker));
        self.armed = false;
    }
}

impl Drop for WholeStepLaunchPermit {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self
                .tracker
                .state
                .lock()
                .expect("whole-step hazard lock poisoned");
            state.encoding = state
                .encoding
                .checked_sub(1)
                .expect("whole-step encoding count underflowed");
            if state.encoding == 0 {
                self.tracker.changed.notify_all();
            }
        }
    }
}

struct WholeStepHostGuard {
    tracker: Arc<WholeStepTracker>,
    write: bool,
}

impl Drop for WholeStepHostGuard {
    fn drop(&mut self) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        let count = if self.write {
            &mut state.host_writers
        } else {
            &mut state.host_readers
        };
        *count = count
            .checked_sub(1)
            .expect("whole-step host permit count underflowed");
        self.tracker.changed.notify_all();
    }
}

impl WholeStepTracker {
    pub(crate) fn global_quarantine_epoch() -> u64 {
        GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH.load(Ordering::Acquire)
    }

    /// Re-verify under submission order (`native.order`) that this tracker has
    /// not entered terminal unfenced quarantine since the caller obtained its
    /// launch permit.
    pub(crate) fn check_not_quarantined(&self) -> Result<(), ExecutionError> {
        let state = self.state.lock().expect("whole-step hazard lock poisoned");
        if let Some(err) = &state.quarantined {
            return Err(err.clone());
        }
        Ok(())
    }

    fn check_quarantine(&self, write: bool, ws_written: bool) -> Result<(), ExecutionError> {
        if write || ws_written {
            let state = self.state.lock().expect("whole-step hazard lock poisoned");
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn bump_fill_epoch(&self) {
        self.fill_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn fill_epoch(&self) -> u64 {
        self.fill_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether this tracker has a submitted device write that has not yet ended.
    fn has_incomplete_write(&self) -> bool {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        state.fences.prune();
        state.fences.last_write.is_some()
    }

    pub(crate) fn acquire_for_launch(
        self: &Arc<Self>,
        has_writes: bool,
    ) -> Result<WholeStepLaunchPermit, ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        loop {
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
            if state.host_writers == 0 && (!has_writes || state.host_readers == 0) {
                break;
            }
            state = self
                .changed
                .wait(state)
                .expect("whole-step hazard lock poisoned while waiting");
        }
        state.encoding = state
            .encoding
            .checked_add(1)
            .expect("whole-step encoding count overflowed");
        Ok(WholeStepLaunchPermit {
            tracker: Arc::clone(self),
            armed: true,
        })
    }

    fn acquire_host(
        self: &Arc<Self>,
        write: bool,
        ws_written: bool,
    ) -> Result<WholeStepHostGuard, ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        loop {
            if write || ws_written {
                if let Some(err) = &state.quarantined {
                    return Err(err.clone());
                }
            }
            if state.encoding != 0 {
                state = self
                    .changed
                    .wait(state)
                    .expect("whole-step hazard lock poisoned while waiting");
                continue;
            }
            state.fences.prune();
            let fence = if write {
                state.fences.last_use.clone()
            } else if ws_written {
                state.fences.last_write.clone()
            } else {
                None
            };
            if let Some(fence) = fence {
                drop(state);
                match write {
                    true => fence.retire(),
                    false => fence.ended()?,
                }
                state = self.state.lock().expect("whole-step hazard lock poisoned");
                continue;
            }
            let count = if write {
                &mut state.host_writers
            } else {
                &mut state.host_readers
            };
            *count = count
                .checked_add(1)
                .expect("whole-step host permit count overflowed");
            return Ok(WholeStepHostGuard {
                tracker: Arc::clone(self),
                write,
            });
        }
    }

    fn try_acquire_host(
        self: &Arc<Self>,
        write: bool,
        ws_written: bool,
    ) -> Option<WholeStepHostGuard> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        if (write || ws_written) && state.quarantined.is_some() {
            return None;
        }
        if state.encoding != 0 {
            return None;
        }
        state.fences.prune();
        let conflict = if write {
            state.fences.last_use.is_some()
        } else if ws_written {
            state.fences.last_write.is_some()
        } else {
            false
        };
        if conflict {
            return None;
        }
        let count = if write {
            &mut state.host_writers
        } else {
            &mut state.host_readers
        };
        *count = count
            .checked_add(1)
            .expect("whole-step host permit count overflowed");
        Some(WholeStepHostGuard {
            tracker: Arc::clone(self),
            write,
        })
    }

    fn queue_order_into(
        &self,
        write: bool,
        ws_written: bool,
        out: &mut Vec<Arc<dyn DeviceCompletion>>,
    ) -> Result<(), ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        if write || ws_written {
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
        }
        state.fences.prune();
        let fence = if write {
            state.fences.last_use.as_ref()
        } else if ws_written {
            state.fences.last_write.as_ref()
        } else {
            None
        };
        if let Some(fence) = fence {
            let _ = fence.completed()?;
            if !out.iter().any(|known| Arc::ptr_eq(known, fence)) {
                out.push(Arc::clone(fence));
            }
        }
        Ok(())
    }

    fn is_quarantined(&self) -> bool {
        self.state
            .lock()
            .expect("whole-step hazard lock poisoned")
            .quarantined
            .is_some()
    }

    fn last_use(&self) -> Option<Arc<dyn DeviceCompletion>> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        state.fences.prune();
        state.fences.last_use.clone()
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

impl QueueFences {
    /// Forget ended uses and completed writes. The newest use ends last, so
    /// once it has, no work of this queue uses the allocation; a faulted
    /// use ends it as completion does.
    fn prune(&mut self) {
        if self.last_use.as_ref().is_some_and(|fence| !matches!(fence.completed(), Ok(false))) {
            self.last_use = None;
        }
        if self.last_write.as_ref().is_some_and(|fence| matches!(fence.completed(), Ok(true))) {
            self.last_write = None;
        }
    }
}

/// The newest work of each queue still using an allocation: every device
/// use ends once these have.
#[derive(Default)]
pub(crate) struct DeviceUses(Vec<Arc<dyn DeviceCompletion>>);

impl DeviceUses {
    /// Block until every use ends, to release what they use
    /// ([`DeviceCompletion::retire`]).
    pub(crate) fn retire(&self) {
        for fence in &self.0 {
            fence.retire();
        }
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether every use has ended (completed or faulted). Never waits.
    pub(crate) fn ended(&self) -> bool {
        self.0.iter().all(|fence| !matches!(fence.completed(), Ok(false)))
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
    /// Per-`CompiledWholeStep` hazard trackers attached when this allocation is
    /// bound into compiled whole-steps, paired with whether that whole-step
    /// writes this allocation and a shared handle to its `write_epoch`. Kept
    /// sorted by `Weak::as_ptr` for deadlock-free multi-tracker host acquisition
    /// and pruned automatically as compiled steps and their submissions drop
    /// (folding retired write epochs into `AccessGroup::write_generation` so
    /// effective write generation is strictly monotonic across tracker drop).
    whole_steps: Vec<(Weak<WholeStepTracker>, bool, Arc<AtomicU64>)>,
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

    fn retire_dead_whole_steps(&mut self, write_generation: &AtomicU64) {
        self.whole_steps.retain(|(w, written, epoch)| {
            if w.strong_count() > 0 {
                true
            } else {
                if *written {
                    let retired = epoch.load(Ordering::Acquire);
                    if retired > 0 {
                        write_generation.fetch_add(retired, Ordering::AcqRel);
                    }
                }
                false
            }
        });
    }

    fn prune(&mut self, write_generation: &AtomicU64) {
        self.native.iter_mut().for_each(QueueFences::prune);
        self.transfers.retain_mut(|(_, fences)| {
            fences.prune();
            fences.last_use.is_some() || fences.last_write.is_some()
        });
        self.retire_dead_whole_steps(write_generation);
    }

    fn live_whole_steps(&mut self, write_generation: &AtomicU64) -> Vec<(Arc<WholeStepTracker>, bool)> {
        let mut live = Vec::with_capacity(self.whole_steps.len());
        self.whole_steps.retain(|(w, written, epoch)| {
            if let Some(tracker) = w.upgrade() {
                live.push((tracker, *written));
                true
            } else {
                if *written {
                    let retired = epoch.load(Ordering::Acquire);
                    if retired > 0 {
                        write_generation.fetch_add(retired, Ordering::AcqRel);
                    }
                }
                false
            }
        });
        live
    }

    /// A device fence host access of the given kind must wait for: a host
    /// write waits for every device use to end, a host read for device
    /// writes to complete, of every queue (native and transfer).
    fn conflicting_device(
        &mut self,
        write: bool,
        write_generation: &AtomicU64,
    ) -> Option<Arc<dyn DeviceCompletion>> {
        self.prune(write_generation);
        self.native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .find_map(|fences| match write {
                true => fences.last_use.clone(),
                false => fences.last_write.clone(),
            })
    }

    /// The newest use of each active queue (native and transfer).
    fn uses(&mut self, write_generation: &AtomicU64) -> DeviceUses {
        self.prune(write_generation);
        let mut uses: Vec<Arc<dyn DeviceCompletion>> = self
            .native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .filter_map(|fences| fences.last_use.clone())
            .collect();
        if !self.whole_steps.is_empty() {
            for (tracker, _) in self.live_whole_steps(write_generation) {
                if let Some(ws_use) = tracker.last_use() {
                    if !uses.iter().any(|known| Arc::ptr_eq(known, &ws_use)) {
                        uses.push(ws_use);
                    }
                }
            }
        }
        DeviceUses(uses)
    }
}

impl Allocation {
    /// The bytes the allocation's own storage lies in along its access
    /// path: what a view's byte range is attributed from.
    pub(crate) fn storage_path_charges(&self) -> Vec<(seismic_topology::AccessPathId, u64)> {
        vec![(self.path, self.bytes)]
    }

    /// The bytes the allocation holds along each of its access paths: its
    /// storage's ([`Self::storage_path_charges`]) and its record tables',
    /// part of its storage, held and released with it.
    pub(crate) fn path_charges(&self) -> Vec<(seismic_topology::AccessPathId, u64)> {
        let mut charges = self.storage_path_charges();
        for (path, bytes) in self.record_tables().iter().flat_map(|table| table.path_charges()) {
            match charges.iter_mut().find(|(charged, _)| *charged == path) {
                Some((_, charged)) => {
                    *charged = charged
                        .checked_add(bytes)
                        .expect("an allocation's charges along a path sum within u64")
                }
                None => charges.push((path, bytes)),
            }
        }
        charges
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
        Arc::new_cyclic(|self_weak| Self {
            identity,
            bytes,
            self_weak: self_weak.clone(),
            view_tables: Mutex::new(Vec::new()),
            tables: Mutex::new(Vec::new()),
            path,
            storage,
            access: access.unwrap_or_default(),
        })
    }

    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Non-owning weak reference to this allocation, used by cached graph
    /// bindings to detect retirement without pinning storage.
    pub(crate) fn weak(&self) -> Weak<Self> {
        self.self_weak.clone()
    }
    /// Strong `Arc<Allocation>` handle for a live `&Allocation`, used to
    /// acquire completion-owned replay leases before matching or issuing work.
    pub(crate) fn strong_arc(&self) -> Arc<Self> {
        self.self_weak
            .upgrade()
            .expect("a live &Allocation always has a strong owner")
    }
    /// The bytes the allocation holds, its record tables included: part of
    /// its storage, held and released with it.
    pub(crate) fn charged_bytes(&self) -> u64 {
        self.record_tables()
            .iter()
            .try_fold(self.bytes, |charged, table| charged.checked_add(table.charged_bytes()))
            .expect("an allocation's charges sum within u64")
    }

    /// Hold `table`, a record table a graph workspace formed over this
    /// allocation's records, as part of its storage while the table lives.
    pub(crate) fn hold_table(&self, table: &Arc<Allocation>) {
        let mut tables = self.tables.lock().expect("allocation tables lock poisoned");
        tables.retain(|held| held.strong_count() > 0);
        tables.push(Arc::downgrade(table));
    }

    /// The table a record port binds `count` of this fixed allocation's
    /// `record`-byte records from byte `offset` through, and the byte of
    /// its first entry: a table the storage holds whose entries are those
    /// records' addresses in turn. That is the table of records of their
    /// size and phase (`offset % record`), entry `i` record `i`'s; a single
    /// record is also found in any held table with an entry at its address.
    /// Formed through `charges`, those its binder names for it, by `form`
    /// (given the phase, the records from it and those charges) where none
    /// is held, then held with the storage. So the tables a storage
    /// holds are those of the record sizes and phases its views are bound
    /// at, and a storage whose first table is of its finest records (a
    /// streamed table's slots, formed with them: `Tensor::zeros_recorded`) holds
    /// no other for single records at their boundaries. A view formed per
    /// run (a landed read's rows) allocates nothing, and no table outlives
    /// its storage's use: a table a run's view alone held would be freed
    /// after the run's submission, waiting for every device use of the
    /// storage it shares its access with, the run's own included.
    pub(crate) fn view_table<E>(
        &self,
        record: u64,
        offset: u64,
        count: u64,
        charges: &crate::memory::Charges,
        form: impl FnOnce(u64, u64, &crate::memory::Charges) -> Result<Arc<Allocation>, E>,
    ) -> Result<(Arc<Allocation>, u64), E> {
        let entry = |held: &ViewTable| {
            seismic_lang::registry::record_table_entry((offset - held.phase) / held.record)
        };
        let phase = offset % record;
        let mut tables = self.view_tables.lock().expect("allocation view tables lock poisoned");
        let spaced = tables
            .iter()
            .find(|held| held.record == record && held.phase == phase);
        let single = || {
            tables.iter().find(|held| {
                count == 1
                    && offset >= held.phase
                    && (offset - held.phase) % held.record == 0
                    && (offset - held.phase) / held.record < held.records
            })
        };
        if let Some(held) = spaced.or_else(single) {
            return Ok((held.table.clone(), entry(held)));
        }
        let records = (self.bytes() - phase) / record;
        let held = ViewTable {
            record,
            phase,
            records,
            table: form(phase, records, charges)?,
        };
        let found = (held.table.clone(), entry(&held));
        tables.push(held);
        Ok(found)
    }

    /// The record tables over this allocation's records that live: its
    /// views' and those graph workspaces formed.
    fn record_tables(&self) -> Vec<Arc<Allocation>> {
        let views = self.view_tables.lock().expect("allocation view tables lock poisoned");
        let tables = self.tables.lock().expect("allocation tables lock poisoned");
        views
            .iter()
            .map(|held| held.table.clone())
            .chain(tables.iter().filter_map(Weak::upgrade))
            .collect()
    }
    pub(crate) fn storage(&self) -> &dyn Storage {
        &*self.storage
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

    /// Attach this allocation's access group to `tracker` once at
    /// `compile_whole_step` time so steady-state `CompiledWholeStep::launch`
    /// can track hazards in O(1) while isolating `IssuedUnfenced` quarantine
    /// strictly to the affected compiled step. Waits for any active host
    /// permits so no live host permit lacks a `WholeStepHostGuard`.
    pub(crate) fn attach_whole_step(&self, tracker: &Arc<WholeStepTracker>, write: bool) {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        while state.host.any() {
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned while waiting");
        }
        if write {
            group.has_written_whole_step.store(true, Ordering::Release);
            group.write_generation.fetch_add(1, Ordering::Release);
        }
        state.retire_dead_whole_steps(&group.write_generation);
        let target_ptr = Arc::as_ptr(tracker) as usize;
        match state
            .whole_steps
            .binary_search_by_key(&target_ptr, |(w, _, _)| Weak::as_ptr(w) as usize)
        {
            Ok(idx) => {
                state.whole_steps[idx].1 |= write;
            }
            Err(idx) => {
                state.whole_steps.insert(
                    idx,
                    (
                        Arc::downgrade(tracker),
                        write,
                        Arc::clone(&tracker.write_epoch),
                    ),
                );
            }
        }
    }

    /// Host access: waits for conflicting host permits and for submitted
    /// device work that conflicts with the access (a host read waits for
    /// device writes; a host write waits for every device use). A read
    /// after a device write that faulted reports its fault.
    pub(crate) fn acquire(self: &Arc<Self>, write: bool) -> Result<AllocationPermit, ExecutionError> {
        let group = self.access_group();
        let mut ws_guards: Vec<(Arc<WholeStepTracker>, WholeStepHostGuard, bool)> = Vec::new();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        loop {
            let live_ws = if !state.whole_steps.is_empty() {
                state.live_whole_steps(&group.write_generation)
            } else {
                Vec::new()
            };
            let ws_matches = ws_guards.len() == live_ws.len()
                && ws_guards
                    .iter()
                    .zip(&live_ws)
                    .all(|((g_t, _, g_w), (t, w))| Arc::ptr_eq(g_t, t) && *g_w == *w);
            if !ws_matches {
                drop(state);
                ws_guards.clear();
                for (tracker, ws_written) in live_ws {
                    let guard = tracker.acquire_host(write, ws_written)?;
                    ws_guards.push((tracker, guard, ws_written));
                }
                state = group
                    .state
                    .lock()
                    .expect("tensor allocation access lock poisoned");
                continue;
            }
            if state.host.conflict(write) || state.device.conflict(write) {
                ws_guards.clear();
                state = group
                    .changed
                    .wait(state)
                    .expect("tensor allocation access lock poisoned while waiting");
                continue;
            }
            let Some(fence) = state.conflicting_device(write, &group.write_generation) else {
                break;
            };
            drop(state);
            ws_guards.clear();
            match write {
                true => fence.retire(),
                false => fence.ended()?,
            }
            state = group
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
        }
        let guards: Vec<WholeStepHostGuard> = ws_guards.into_iter().map(|(_, g, _)| g).collect();
        Ok(self.grant(state, Holder::Host, write, guards))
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
    pub(crate) fn acquire_for_device(self: &Arc<Self>, write: bool) -> AllocationPermit {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        while state.host.conflict(write) {
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned while waiting");
        }
        self.grant(state, Holder::Device, write, Vec::new())
    }

    /// Record work submitted to `queue` so later host access, and the
    /// storage's release, order after it. Called in the queue's submission
    /// order: `completion` completes after every fence of that queue
    /// recorded before it.
    pub(crate) fn record_device_use(&self, queue: DeviceQueue, completion: Arc<dyn DeviceCompletion>, write: bool) {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        if queue == DeviceQueue::Native(NativeQueue::Fill) && !state.whole_steps.is_empty() {
            for (tracker, _) in state.live_whole_steps(&group.write_generation) {
                tracker.bump_fill_epoch();
            }
        }
        if write {
            group.write_generation.fetch_add(1, Ordering::Release);
        }
        let fences = state.queue(queue);
        if write {
            fences.last_write = Some(completion.clone());
        }
        fences.last_use = Some(completion);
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
    pub(crate) fn queue_order(
        &self,
        queue: NativeQueue,
        write: bool,
    ) -> Result<Vec<Arc<dyn DeviceCompletion>>, ExecutionError> {
        let mut out = Vec::new();
        self.queue_order_into(queue, write, &mut out)?;
        Ok(out)
    }

    /// Check whether any attached [`WholeStepTracker`] that conflicts with
    /// `write` has entered terminal unfenced quarantine.
    pub(crate) fn check_whole_step_quarantine(&self, write: bool) -> Result<(), ExecutionError> {
        if WholeStepTracker::global_quarantine_epoch() == 0 {
            return Ok(());
        }
        let live_ws = {
            let group = self.access_group();
            let mut state = group
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
            if state.whole_steps.is_empty() {
                return Ok(());
            }
            state.live_whole_steps(&group.write_generation)
        };
        for (tracker, ws_written) in live_ws {
            tracker.check_quarantine(write, ws_written)?;
        }
        Ok(())
    }

    /// Append cross-queue fences that `queue` must follow into `out` without
    /// duplicating fences already present or allocating when no other queue
    /// has active uses.
    pub(crate) fn queue_order_into(
        &self,
        queue: NativeQueue,
        write: bool,
        out: &mut Vec<Arc<dyn DeviceCompletion>>,
    ) -> Result<(), ExecutionError> {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let is_protocol = state.protocol;
        // Ordinary `Compute` and protocol-ordered allocations (`Fill` or `Compute`)
        // only consult `live_whole_steps()` for terminal quarantine checks. When
        // `GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH == 0`, no whole-step tracker has ever
        // been quarantined, so skip collecting a `Vec` completely while preserving
        // ordinary `Fill` cross-queue dependency fences.
        let need_whole_step_fences = !is_protocol && queue != NativeQueue::Compute;
        let live_ws = if !state.whole_steps.is_empty()
            && (need_whole_step_fences || WholeStepTracker::global_quarantine_epoch() != 0)
        {
            Some(state.live_whole_steps(&group.write_generation))
        } else {
            None
        };
        if is_protocol {
            drop(state);
            // Protocol-ordered allocations skip cross-queue fences, but MUST
            // never bypass terminal whole-step quarantine on affected storage.
            if let Some(live_ws) = live_ws {
                for (tracker, ws_written) in live_ws {
                    tracker.check_quarantine(write, ws_written)?;
                }
            }
            return Ok(());
        }
        state.prune(&group.write_generation);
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
                let _ = fence.completed()?;
                if !out.iter().any(|known| Arc::ptr_eq(known, fence)) {
                    out.push(Arc::clone(fence));
                }
            }
        }
        drop(state);
        if let Some(live_ws) = live_ws {
            if queue == NativeQueue::Compute {
                // Same-queue Compute skips redundant self-queue fences, but
                // MUST reject terminal whole-step quarantine on shared bindings.
                for (tracker, ws_written) in live_ws {
                    tracker.check_quarantine(write, ws_written)?;
                }
            } else {
                for (tracker, ws_written) in live_ws {
                    tracker.queue_order_into(write, ws_written, out)?;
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
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        assert!(
            state.uses(&group.write_generation).is_empty()
                && !state.host.any()
                && !state.device.any(),
            "a fresh allocation is unused"
        );
        state.protocol = true;
    }

    /// No submitted device work still uses this allocation.
    pub(crate) fn device_idle(&self) -> bool {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let has_quarantined_ws = !state.whole_steps.is_empty()
            && state
                .live_whole_steps(&group.write_generation)
                .iter()
                .any(|(tracker, _)| tracker.is_quarantined());
        state.uses(&group.write_generation).is_empty() && !has_quarantined_ws
    }

    /// The newest submitted work of each queue that still uses this
    /// allocation: every use completes once these have.
    pub(crate) fn last_device_uses(&self) -> DeviceUses {
        let group = self.access_group();
        group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned")
            .uses(&group.write_generation)
    }

    fn grant(
        self: &Arc<Self>,
        mut state: MutexGuard<'_, AllocationAccess>,
        holder: Holder,
        write: bool,
        ws_guards: Vec<WholeStepHostGuard>,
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
            _ws_guards: ws_guards,
        }
    }

    /// Non-blocking acquisition for a freshly allocated, unpublished buffer.
    /// Admission uses this to assert that materialization never introduces a
    /// hidden wait after the graph transaction has claimed resources. None
    /// where access would wait, or a read would report a write's fault.
    pub(crate) fn try_acquire(self: &Arc<Self>, write: bool) -> Option<AllocationPermit> {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let ws_guards = if !state.whole_steps.is_empty() {
            let live_ws = state.live_whole_steps(&group.write_generation);
            let mut guards = Vec::with_capacity(live_ws.len());
            for (tracker, ws_written) in live_ws {
                guards.push(tracker.try_acquire_host(write, ws_written)?);
            }
            guards
        } else {
            Vec::new()
        };
        if state.host.conflict(write)
            || state.device.conflict(write)
            || state.conflicting_device(write, &group.write_generation).is_some()
        {
            return None;
        }
        Some(self.grant(state, Holder::Host, write, ws_guards))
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
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned");
        }
        if group.host_pointer_export.load(Ordering::Acquire) == HOST_POINTER_EXPOSED {
            return Ok(HostPointerExposureGuard {
                group,
                reserved: false,
            });
        }
        // Reserve export with `SeqCst` BEFORE checking `has_certified_f16_read`
        // (paired with `verify_decoded_weight_fits_f16`). Any new verification
        // now fails closed immediately, and any concurrent exporter waits on
        // `group.changed` until certified reads have cleanly drained (`mwwpbu #1`).
        group
            .host_pointer_export
            .store(HOST_POINTER_EXPORTING, Ordering::SeqCst);
        let guard = HostPointerExposureGuard {
            group,
            reserved: true,
        };
        let needs_drain = group.has_certified_f16_read.load(Ordering::SeqCst);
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

    fn effective_write_generation_locked(&self, state: &mut AllocationAccess) -> Option<u64> {
        let group = self.access_group();
        if group.host_pointer_export.load(Ordering::Acquire) != HOST_POINTER_UNEXPOSED {
            return None;
        }
        if !group.has_written_whole_step.load(Ordering::Acquire) {
            return Some(group.write_generation.load(Ordering::Acquire));
        }
        // Retire dead writing trackers into `group.write_generation` BEFORE
        // loading `base` so effective write generation is strictly monotonic
        // across `WholeStepTracker` destruction (`md6q9t #2`).
        let live = state.live_whole_steps(&group.write_generation);
        let base = group.write_generation.load(Ordering::Acquire);
        let ws_sum: u64 = live
            .into_iter()
            .filter(|(_, written)| *written)
            .map(|(tracker, _)| tracker.write_epoch.load(Ordering::Acquire))
            .fold(0u64, u64::wrapping_add);
        Some(base.wrapping_add(ws_sum))
    }

    fn effective_write_generation(&self) -> Option<u64> {
        let group = self.access_group();
        if group.host_pointer_export.load(Ordering::Acquire) != HOST_POINTER_UNEXPOSED {
            return None;
        }
        if !group.has_written_whole_step.load(Ordering::Acquire) {
            return Some(group.write_generation.load(Ordering::Acquire));
        }
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        self.effective_write_generation_locked(&mut state)
    }

    /// Discharge [`seismic_operand::BindRequirement::DecodedWeightFitsF16`]
    /// against this allocation's actual weight bytes at `[byte_offset, byte_offset + byte_len)`,
    /// cached per `(allocation_id, representation, extents, byte_offset, byte_len, write_generation)`
    /// so static weights verify once, distinct physical allocations sharing an
    /// `AccessGroup` never collide, and concurrent mutations or pointer-exposed
    /// mutable allocations fail closed across BOTH ordinary and whole-step paths.
    pub(crate) fn verify_decoded_weight_fits_f16(
        self: &Arc<Self>,
        representation: seismic_lang::ids::RepresentationId,
        extents: &[u64],
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<DecodedWeightF16Proof, ExecutionError> {
        let info = seismic_lang::registry::representation_info(representation);
        let format = seismic_operand::OperandFormat::from_registry_name(info.name).map_err(|e| {
            ExecutionError::SubmissionFailed(format!(
                "DecodedWeightFitsF16 unsupported representation '{}': {e}",
                info.name
            ))
        })?;
        if format.decoded_range_fits_f16() || byte_len == 0 {
            return Ok(DecodedWeightF16Proof::trivial());
        }
        let read_only = self.storage.read_only();
        let alloc_id = self.identity();
        if !read_only {
            let group = self.access_group();
            // Publish certified-read participation with `SeqCst` BEFORE checking
            // `host_pointer_export` (paired with `mark_host_pointer_exposed`'s
            // `SeqCst` reservation) so either this verification fails closed or
            // the first writable export waits behind this read.
            group.has_certified_f16_read.store(true, Ordering::SeqCst);
            if group.host_pointer_export.load(Ordering::SeqCst) != HOST_POINTER_UNEXPOSED {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "DecodedWeightFitsF16 failed closed: mutable allocation {alloc_id} exposed a raw host pointer with untracked write authority"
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
                    "DecodedWeightFitsF16 failed closed: mutable allocation {alloc_id} exposed a raw host pointer with untracked write authority"
                )));
            };
            Some(gen)
        };
        if let Some(gen) = gen_under_permit {
            let cache = self
                .access_group()
                .decoded_f16_cache
                .lock()
                .expect("decoded_f16_cache lock poisoned");
            if let Some(entry) = cache.iter().find(|e| {
                e.allocation_id == alloc_id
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
                return Ok(DecodedWeightF16Proof {
                    allocation: (!read_only).then(|| Arc::clone(self)),
                    generation: Some(gen),
                });
            }
        }
        let len_usize = usize::try_from(byte_len).map_err(|_| {
            ExecutionError::SubmissionFailed(format!(
                "DecodedWeightFitsF16: view byte_len {byte_len} exceeds host addressable range"
            ))
        })?;
        let mut bytes = vec![0u8; len_usize];
        self.storage.read(byte_offset, &mut bytes)?;
        let result = format.verify_decoded_weight_fits_f16_for_extents(extents, &bytes);
        let gen_after = self.effective_write_generation();
        if gen_after != gen_under_permit {
            return Err(ExecutionError::SubmissionFailed(format!(
                "DecodedWeightFitsF16 failed closed: allocation {alloc_id} write generation changed concurrently during verification ({gen_under_permit:?} -> {gen_after:?})"
            )));
        }
        if let Some(gen) = gen_under_permit {
            let mut cache = self
                .access_group()
                .decoded_f16_cache
                .lock()
                .expect("decoded_f16_cache lock poisoned");
            cache.retain(|e| e.generation == gen);
            if !cache.iter().any(|e| {
                e.allocation_id == alloc_id
                    && e.representation == representation
                    && e.byte_offset == byte_offset
                    && e.byte_len == byte_len
                    && e.extents.as_slice() == extents
            }) {
                cache.push(DecodedF16CacheEntry {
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
        Ok(DecodedWeightF16Proof {
            allocation: (!read_only).then(|| Arc::clone(self)),
            generation: gen_under_permit,
        })
    }

    /// Re-verify under submission ordering (`device permits` + `native.order`)
    /// that a mutable allocation's monotonic write generation has not advanced
    /// and no host or device writer is active or pending since
    /// `verify_decoded_weight_fits_f16`.
    pub(crate) fn assert_decoded_f16_generation_pinned(
        &self,
        expected_gen: Option<u64>,
    ) -> Result<(), ExecutionError> {
        if self.storage.read_only() {
            return Ok(());
        }
        let alloc_id = self.identity();
        let Some(expected) = expected_gen else {
            return Err(ExecutionError::SubmissionFailed(format!(
                "DecodedWeightFitsF16 failed closed: mutable allocation {alloc_id} exposed a raw host pointer and cannot be pinned"
            )));
        };
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let current = self.effective_write_generation_locked(&mut state);
        let live_ws = if !state.whole_steps.is_empty() {
            state.live_whole_steps(&group.write_generation)
        } else {
            Vec::new()
        };
        let conflict = current != Some(expected)
            || state.host.writers != 0
            || state.device.writers != 0
            || state.conflicting_device(false, &group.write_generation).is_some();
        drop(state);
        let ws_write_pending = live_ws
            .iter()
            .any(|(tracker, written)| *written && tracker.has_incomplete_write());
        if conflict || ws_write_pending {
            return Err(ExecutionError::SubmissionFailed(format!(
                "DecodedWeightFitsF16 failed closed: allocation {alloc_id} was concurrently mutated or has an active writer under submission ordering (expected gen {expected}, observed {current:?})"
            )));
        }
        Ok(())
    }
}

impl Drop for Allocation {
    /// Storage is released only after every submitted device use finishes.
    fn drop(&mut self) {
        seismic_memory::assert_blocking_allocation_allowed("driver::Allocation::drop");
        let group = self.access_group();
        let uses = group
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .uses(&group.write_generation);
        uses.retire();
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
    _ws_guards: Vec<WholeStepHostGuard>,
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

/// Access collection for the deliberately separate authored-native route.
pub(crate) fn collect_native_access(
    schema: &CallSchema,
    args: &EncodedArgs,
) -> Vec<(Arc<Allocation>, bool)> {
    let mut merged: BTreeMap<usize, (Arc<Allocation>, bool)> = BTreeMap::new();
    for (parameter, tensor) in schema.parameters().iter().zip(args.tensors()) {
        let (ParameterKind::Tensor { access, .. }, Some(tensor)) = (&parameter.kind, tensor) else {
            continue;
        };
        let write = access.writer().is_some();
        for allocation in tensor.bound_allocations() {
            merged
                .entry(allocation.access_identity())
                .and_modify(|(_, current)| *current |= write)
                .or_insert((allocation, write));
        }
    }
    merged.into_values().collect()
}

pub(crate) fn copy_between(source: &Allocation, destination: &Allocation, bytes: u64) -> Result<(), ExecutionError> {
    const CHUNK: usize = 1 << 20;
    let mut scratch = vec![0u8; CHUNK.min(usize::try_from(bytes).unwrap_or(CHUNK))];
    let mut offset = 0u64;
    while offset < bytes {
        let length = usize::try_from((bytes - offset).min(CHUNK as u64)).unwrap_or(CHUNK);
        source.storage.read(offset, &mut scratch[..length])?;
        destination.storage.write(offset, &scratch[..length])?;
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
        assert!(proof.needs_pin());
        let verified_gen = proof.generation();
        // Device read permit excludes concurrent host writers during submission,
        // and `assert_pinned` succeeds while no writer mutated the allocation.
        let dev_read = alloc.acquire_for_device(false);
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
            .assert_decoded_f16_generation_pinned(verified_gen)
            .expect_err("mutated allocation must fail pinned generation check");
        assert!(
            err.to_string().contains("DecodedWeightFitsF16"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn effective_write_generation_is_strictly_monotonic_across_whole_step_drop() {
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(3, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));
        let g0 = alloc.effective_write_generation().expect("initial gen");

        let tracker = Arc::new(WholeStepTracker::default());
        alloc.attach_whole_step(&tracker, true);
        let g1 = alloc.effective_write_generation().expect("after attach");
        assert!(g1 > g0, "attaching a writing whole-step must advance generation");

        // Simulate 3 whole-step executions writing this allocation.
        tracker.write_epoch.fetch_add(3, Ordering::AcqRel);
        let g2 = alloc.effective_write_generation().expect("after 3 writes");
        assert_eq!(g2, g1 + 3);

        // Drop the whole-step tracker: retired write epochs MUST fold into
        // `AccessGroup::write_generation` so effective version never decreases!
        drop(tracker);
        let g3 = alloc.effective_write_generation().expect("after tracker drop");
        assert_eq!(
            g3, g2,
            "effective write generation must not decrease across WholeStepTracker drop"
        );
    }

    #[test]
    fn decoded_weight_fits_f16_rejects_pointer_exposed_mutable_allocation() {
        let q8_repr = seismic_operand::OperandFormat::from_registry_name("gguf_q8_0")
            .expect("gguf_q8_0 registered")
            .repr();
        let safe = q8_0_block(0x3400, 2);
        let alloc = Allocation::new(4, 34, Box::new(MemStorage(Mutex::new(safe.to_vec()))));

        // Exposing a raw writable host pointer must reject DecodedWeightFitsF16
        // on the ordinary path as well as the whole-step path (`md6q9t #3`).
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
        let dev_read = alloc.acquire_for_device(false);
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

        let tracker = Arc::new(WholeStepTracker::default());
        alloc.attach_whole_step(&tracker, false);
        let launch_permit = tracker
            .acquire_for_launch(false)
            .expect("acquire launch permit");
        launch_permit.quarantine_unfenced(ExecutionError::SubmissionFailed(
            "simulated IssuedUnfenced".into(),
        ));

        let err = alloc
            .mark_host_pointer_exposed()
            .expect_err("quarantined certified allocation must propagate acquire(true) error");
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

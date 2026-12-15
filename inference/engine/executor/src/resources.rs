//! Seismic graph slots for numerical execution and owned import sources.

mod graph;
pub(crate) use graph::{IdleSlots, Outputs, VisionGrowth};
pub use graph::{
    GraphOutputTensor, OutputLease, ProgramStorage, SlotPool, VisionPool, WorkspaceLease,
};

use crate::Stored;
use crate::{
    ExecutionPlan, InvariantError, PreparedDrafterGraphs, PreparedStateCopies,
    PreparedVisionGraphs, ResourceDomainId,
    WeightPlan,
};
use magnitude_batching::LaunchClass;
use seismic::Tensor;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PoolClass {
    Target(LaunchClass),
    Head(LaunchClass),
    Vision { patch_rows: usize },
    Import { bytes: u64 },
}

/// Backing storage of an [`ImportWorkspaceLease`]. Making the staged vs.
/// read-only mapped distinction structural prevents any import path from
/// attempting a host write into an immutable whole-file mapping.
enum ImportSourceStorage {
    /// Writable upload buffer allocated from the upload window, filled from
    /// disk before device submission.
    Staged(Tensor),
    /// Read-only zero-copy view sliced from a whole-file `ReadOnlyMappedRegion`;
    /// already backed by warm OS page cache, never written by the host.
    Mapped(Tensor),
}

/// One plan-backed source tensor owned through import completion: either a
/// writable upload buffer filled by
/// [`crate::programs::native_import::fill_staged_source`] or a read-only
/// zero-copy view over a warm whole-file mapping.
pub struct ImportWorkspaceLease {
    domain: ResourceDomainId,
    class: PoolClass,
    bytes: u64,
    source: ImportSourceStorage,
}

/// An upload of `weight`'s source bytes on `device`, not yet written.
///
/// # Safety
/// The caller fills it
/// ([`crate::programs::native_import::fill_staged_source`]) before binding
/// it as a kernel source.
pub(crate) unsafe fn import_upload(weight: &WeightPlan, charges: &seismic::Charges) -> Result<Tensor, AllocationError> {
    unsafe { Tensor::uninitialized(charges, weight.upload, &source_extents(weight)?) }
        .map_err(AllocationError::Tensor)
}

/// An upload of `weight`'s source bytes on `device`, filled from `stored`
/// ([`crate::programs::native_import::fill_staged_source`]): the source a
/// weight imported outside a load's batches (an expert bank's stacks, a
/// tuning unit's weights) is imported from.
pub(crate) fn filled_import(
    weight: &WeightPlan,
    stored: &Stored,
    charges: &seismic::Charges,
) -> Result<Tensor, crate::WeightImportError> {
    // SAFETY: filled here, before any entry binds it.
    let mut upload =
        unsafe { import_upload(weight, charges) }.map_err(crate::WeightImportError::Allocation)?;
    crate::programs::native_import::fill_staged_source(stored, weight, &mut upload)
        .map_err(crate::WeightImportError::Submit)?;
    Ok(upload)
}

/// The extents of `weight`'s source and of its upload: its packets in one
/// run, or, a source under a companion grid whose planes are a matrix's,
/// its logical shape.
pub(crate) fn source_extents(weight: &WeightPlan) -> Result<Vec<u64>, AllocationError> {
    if weight.source.is_planar() {
        return Ok(weight.shape.clone());
    }
    source_count(weight).map(|count| vec![count])
}

/// The elements of `weight`'s source (and of its upload).
fn source_count(weight: &WeightPlan) -> Result<u64, AllocationError> {
    crate::planning::elements(&weight.shape).ok_or_else(|| {
        AllocationError::Plan(InvariantError {
            context: "import source",
            detail: "weight element count overflows".into(),
        })
    })
}

impl ImportWorkspaceLease {
    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }
    pub fn class(&self) -> PoolClass {
        self.class
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn source(&self) -> &Tensor {
        match &self.source {
            ImportSourceStorage::Staged(tensor) | ImportSourceStorage::Mapped(tensor) => tensor,
        }
    }
    /// Writable staging buffer for staged imports; `None` for read-only
    /// zero-copy mapped imports (which require no host fill).
    pub fn upload_mut(&mut self) -> Option<&mut Tensor> {
        match &mut self.source {
            ImportSourceStorage::Staged(tensor) => Some(tensor),
            ImportSourceStorage::Mapped(_) => None,
        }
    }
    /// Bytes charged against the transient upload window (`0` for zero-copy
    /// whole-file mapped views).
    pub fn staged_bytes(&self) -> u64 {
        match &self.source {
            ImportSourceStorage::Staged(_) => self.bytes,
            ImportSourceStorage::Mapped(_) => 0,
        }
    }
}

impl fmt::Debug for ImportWorkspaceLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ImportWorkspaceLease")
            .field("domain", &self.domain)
            .field("class", &self.class())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AllocationError {
    /// A tensor, region or arena the device could not allocate, its
    /// capacity refusals among them.
    Tensor(seismic::TensorError),
    /// A thread the load's storage work runs on that could not start.
    Thread(String),
    Plan(InvariantError),
}

impl fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(formatter, "resource allocation: {error}"),
            Self::Thread(error) => write!(formatter, "resource allocation: {error}"),
            Self::Plan(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for AllocationError {}

/// A prompt-group class whose pools' slots [`AllocatedResources::grow_class`]
/// allocated, for [`AllocatedResources::hold_class`] to hold: only an
/// allocated class is held.
#[must_use]
pub(crate) struct GrownClass {
    slots: crate::StartupSlots,
}

/// Numerical graph slots authorized by one ResourcePlan. Import sources are
/// allocated separately during component materialization.
pub struct AllocatedResources {
    domain: ResourceDomainId,
    target_graph: SlotPool,
    head_graph: Option<SlotPool>,
    vision_graph: Option<VisionPool>,
    state_graph: SlotPool,
    /// The ledgers of the stores the device reaches, which the load's
    /// committed claims are taken from: the one handle the load holds.
    ledgers: crate::memory::ledger::DeviceLedgers,
    /// The load's release thread, which the pools' idle slots release on.
    releases: crate::Releases,
    /// The idle slots on their way there, until a boundary finds them
    /// released ([`Self::released_slots`]).
    releasing: std::cell::RefCell<Option<SlotsReleasing>>,
}

/// Idle graph slots handed to the release thread at `began`: how many,
/// their release's outcome once it ends there, the bytes it released, and
/// the cache a closed group's idle slots held, which goes with them.
struct SlotsReleasing {
    slots: usize,
    began: std::time::Instant,
    done: crate::storage_thread::Done<u64>,
}

/// Idle graph slots released off the submitting thread
/// ([`AllocatedResources::released_slots`]): how many, the bytes the device
/// is no longer charged for them, and when they were handed over and
/// released.
#[derive(Clone, Copy, Debug)]
pub struct SlotsReleased {
    pub slots: usize,
    pub bytes: u64,
    pub began: std::time::Instant,
    pub released: std::time::Instant,
}

impl AllocatedResources {
    /// Storage owned by these pools, including live launches and output views.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        [
            Some(&self.target_graph),
            self.head_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        .try_fold(0u64, |bytes, pool| {
            bytes
                .checked_add(pool.committed_bytes()?)
                .ok_or("graph pool charge overflows")
        })?
        .checked_add(
            self.vision_graph
                .as_ref()
                .map_or(Ok(0), VisionPool::committed_bytes)?,
        )
        .ok_or("graph pool charge overflows")
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    pub fn target_graph(&self) -> &SlotPool {
        &self.target_graph
    }

    pub fn head_graph(&self) -> Option<&SlotPool> {
        self.head_graph.as_ref()
    }
    pub fn vision_graph(&self) -> Option<&VisionPool> {
        self.vision_graph.as_ref()
    }
    pub fn state_graph(&self) -> &SlotPool {
        &self.state_graph
    }

    /// Slots retained by a request after completion. Encoded images
    /// retain their own per-class output.
    pub(crate) fn retained_outputs(
        &self,
        lane: crate::domain::ReservationLane,
    ) -> Option<&SlotPool> {
        match lane {
            crate::domain::ReservationLane::Target => Some(&self.target_graph),
            crate::domain::ReservationLane::Head => self.head_graph.as_ref(),
            crate::domain::ReservationLane::Vision => None,
        }
    }

    /// The ledgers of the stores the device reaches
    /// ([`crate::memory::ledger::DeviceLedgers`]).
    pub fn ledgers(&self) -> &crate::memory::ledger::DeviceLedgers {
        &self.ledgers
    }

    /// Replace this load's ledgers in unit tests (e.g. to exercise split-store
    /// discrete-GPU paths on unified/CPU hosts).
    #[cfg(test)]
    pub(crate) fn set_test_ledgers(&mut self, ledgers: crate::memory::ledger::DeviceLedgers) {
        self.ledgers = ledgers;
    }

    /// Per-contract claim demand [`Self::grow_class`] of `slots` allocates.
    pub(crate) fn class_demand(&self, slots: crate::StartupSlots) -> Result<crate::memory::ClaimDemand, &'static str> {
        self.class_pools(slots).try_fold(crate::memory::ClaimDemand::default(), |demand, (pool, slots)| {
            demand
                .checked_plus(pool.hold_demand(slots)?)
                .ok_or("a graph class's bytes overflow")
        })
    }

    /// Allocate the pools' slots of a prompt-group class whose pools hold
    /// `slots` (`ResourceLimits::class_slots`), to be held
    /// by [`Self::hold_class`]. The caller holds a heap claim for
    /// [`Self::class_demand`] across this call. On a failure what was
    /// allocated idles until released.
    pub(crate) fn grow_class(
        &self,
        charges: &seismic::Charges,
        slots: crate::StartupSlots,
    ) -> Result<GrownClass, AllocationError> {
        for (pool, slots) in self.class_pools(slots) {
            pool.grow(charges, slots)?;
        }
        Ok(GrownClass { slots })
    }

    /// Hold the class [`Self::grow_class`] allocated.
    pub(crate) fn hold_class(&self, grown: GrownClass) {
        for (pool, slots) in self.class_pools(grown.slots) {
            pool.hold(slots);
        }
    }

    /// Re-hold `slots` in place without allocating if every pool already holds
    /// at least `slots` allocated (e.g. reclaiming a warm `IdleClass` across a
    /// prefill/decode transition). Returns `false` if any pool needs growth.
    pub(crate) fn rehold_class(&self, slots: crate::StartupSlots) -> bool {
        if !self.class_pools(slots).all(|(pool, slots)| pool.has_allocated(slots)) {
            return false;
        }
        for (pool, slots) in self.class_pools(slots) {
            pool.hold(slots);
        }
        true
    }

    /// Hold the floor's class of one place again: the slots beyond it idle
    /// until released ([`Self::release_idle_slots`]).
    pub(crate) fn release_class(&self) {
        for pool in [Some(&self.target_graph), self.head_graph.as_ref()].into_iter().flatten() {
            pool.hold_floor();
        }
    }

    fn class_pools(
        &self,
        slots: crate::StartupSlots,
    ) -> impl Iterator<Item = (&SlotPool, crate::GraphSlots)> {
        [
            (Some(&self.target_graph), slots.target),
            (self.head_graph.as_ref(), slots.head),
        ]
        .into_iter()
        .filter_map(|(pool, slots)| pool.map(|pool| (pool, slots)))
    }

    /// Release every pool's free slots beyond its held class, and vision's
    /// free storage, on the load's release thread (`Releases`), `wake`
    /// completed once they are released: whether a release began, which a
    /// later boundary finishes ([`Self::released_slots`]). `cache`, a
    /// closed group's idle slots' cache, what claims took of it included,
    /// is let go with the slots' memory, in one change with their free.
    /// None begins while one runs ([`Self::releasing_slots`]); with no slot
    /// idle, `cache` is let go as a change of its own.
    pub(crate) fn release_idle_slots(
        &self,
        cache: Vec<crate::memory::ledger::Cached>,
        retired: Option<Box<dyn FnOnce() + Send>>,
        wake: crate::CompletionWake,
    ) -> bool {
        assert!(self.releasing.borrow().is_none(), "a graph slot release begins only once the one before it finished");
        let mut idle = IdleSlots::default();
        for pool in [
            Some(&self.target_graph),
            self.head_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        {
            pool.release_idle(&mut idle);
        }
        if let Some(vision) = self.vision_graph.as_ref() {
            vision.release_idle(&mut idle);
        }
        let slots = idle.len();
        let has_retired = retired.is_some();
        if slots == 0 && !has_retired {
            // A claim took the cache of slots no longer idle: what it lent
            // is let go, one change on the owner's thread.
            self.ledgers.changes().clone().change(|_| drop(cache));
            return false;
        }
        let began = std::time::Instant::now();
        // The detached prompt group buffers, the idle
        // slots' free, and the release of their claims and cache are one
        // change on the existing `Releases` worker so retiring bytes stay
        // charged per store until actually reusable and decode proceeds without
        // blocking on `cuMemFreeHost`.
        let changes = self.ledgers.changes().clone();
        let done = self.releases.run(wake, move || {
            let worker_began = std::time::Instant::now();
            let queue_delay_micros = began.elapsed().as_micros() as u64;
            changes.back(|_| {
                let group_drop_began = std::time::Instant::now();
                if let Some(release_group) = retired {
                    release_group();
                }
                let group_drop_micros = group_drop_began.elapsed().as_micros() as u64;
                let slots_drop_began = std::time::Instant::now();
                let released = idle.release();
                let slots_drop_micros = slots_drop_began.elapsed().as_micros() as u64;
                drop(cache);
                tracing::info!(
                    slots,
                    has_retired,
                    released,
                    queue_delay_micros,
                    group_drop_micros,
                    slots_drop_micros,
                    worker_micros = worker_began.elapsed().as_micros() as u64,
                    "release worker dropped retired group buffers and idle graph slots"
                );
                released
            })
        });
        *self.releasing.borrow_mut() = Some(SlotsReleasing { slots, began, done });

        true
    }

    /// Whether idle slots are being released ([`Self::release_idle_slots`]).
    pub(crate) fn releasing_slots(&self) -> bool {
        self.releasing.borrow().is_some()
    }

    /// The idle slots' release, once the release thread has ended it; none
    /// while it runs or where none was begun.
    pub(crate) fn released_slots(&self) -> Option<SlotsReleased> {
        let mut releasing = self.releasing.borrow_mut();
        let (bytes, released) = releasing.as_ref()?.done.lock().expect("graph slot release outcome").take()?;
        let SlotsReleasing { slots, began, .. } = releasing.take().expect("a release in hand");
        Some(SlotsReleased { slots, bytes, began, released })
    }

    /// Synchronously drain any in-flight async slot release and immediately
    /// free every pool's idle slots and `retired` group buffers on the owner's
    /// thread so their device VRAM is physically available before the next
    /// allocation. Joins any active `Changes::change` on the owner thread.
    pub(crate) fn release_idle_slots_now(
        &self,
        cache: Vec<crate::memory::ledger::Cached>,
        retired: Option<Box<dyn FnOnce() + Send>>,
    ) {
        while self.releasing_slots() {
            if self.released_slots().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut idle = IdleSlots::default();
        for pool in [
            Some(&self.target_graph),
            self.head_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        {
            pool.release_idle(&mut idle);
        }
        if let Some(vision) = self.vision_graph.as_ref() {
            vision.release_idle(&mut idle);
        }
        if idle.len() == 0 && retired.is_none() && cache.is_empty() {
            return;
        }
        self.ledgers.changes().clone().change(|_| {
            if let Some(release_group) = retired {
                release_group();
            }
            let _ = idle.release();
            drop(cache);
        });
    }

    /// Synchronously free all idle (unlent) activation and output slots in
    /// `VisionPool`, releasing their device/upload storage and ledger
    /// claims immediately. Joins any active `Changes::change` on the owner
    /// thread.
    pub(crate) fn release_idle_vision_slots_now(&self) {
        let Some(vision) = self.vision_graph.as_ref() else {
            return;
        };
        let mut idle = IdleSlots::default();
        vision.release_idle(&mut idle);
        if idle.len() == 0 {
            return;
        }
        self.ledgers.changes().clone().change(|_| {
            let _ = idle.release();
        });
    }

    /// Synchronously free idle (unlent) activation and output slots in
    /// `VisionPool` for every patch class *other* than `keep_patch_rows`
    /// so sequential encodes of different image sizes never accumulate idle
    /// workspaces across classes.
    pub(crate) fn release_idle_vision_slots_except(&self, keep_patch_rows: u64) {
        let Some(vision) = self.vision_graph.as_ref() else {
            return;
        };
        let mut idle = IdleSlots::default();
        vision.release_idle_except(keep_patch_rows, &mut idle);
        if idle.len() == 0 {
            return;
        }
        self.ledgers.changes().clone().change(|_| {
            let _ = idle.release();
        });
    }

    /// Re-commit any cached idle slots for `patch_rows` in a change's keep
    /// phase before `provision_vision` checks availability and `reserve`
    /// acquires them, immediately releasing any slot whose cached claim was
    /// logically taken by an earlier in-flight relief pass.
    pub(crate) fn keep_vision_class_slots(&self, patch_rows: u64) {
        let Some(vision) = self.vision_graph.as_ref() else {
            return;
        };
        let mut taken = IdleSlots::default();
        self.ledgers.changes().clone().change(|keeping| {
            vision.keep_class_slots(patch_rows, &keeping, &mut taken);
            if taken.len() > 0 {
                let _ = taken.release();
            }
        });
    }

    /// The load's release thread (`Releases`), which the expert bank
    /// releases on too.
    pub fn releases(&self) -> crate::Releases {
        self.releases.clone()
    }
}

pub struct ResourceAllocator;

impl ResourceAllocator {
    /// Imports are serialized at startup or optional-component materialization.
    /// Each lease owns its source tensor until physical completion.
    pub(crate) fn import_workspace(
        execution: &ExecutionPlan,
        weight: &WeightPlan,
        charges: &seismic::Charges,
        domain: ResourceDomainId,
    ) -> Result<ImportWorkspaceLease, AllocationError> {
        let invalid = |detail: &str| {
            AllocationError::Plan(InvariantError {
                context: "import workspace",
                detail: detail.into(),
            })
        };
        if !execution.weights().any(|planned| planned == weight) {
            return Err(invalid("weight is absent from the execution plan"));
        }
        let extents = source_extents(weight).map_err(|error| invalid(&error.to_string()))?;
        // SAFETY: the importer fills it before binding it
        // (`NativeImportProgram::enqueue`, `submit`).
        let upload = unsafe { import_upload(weight, charges) }?;
        if !upload.belongs_to(&charges.device())
            || upload.element() != weight.upload
            || upload.extents() != extents
            || upload.byte_len() != weight.source_bytes
            || upload.storage_bytes() != weight.source_bytes
        {
            return Err(invalid(
                "source tensor differs from the admitted import contract",
            ));
        }
        Ok(ImportWorkspaceLease {
            domain,
            class: PoolClass::Import {
                bytes: weight.source_bytes,
            },
            bytes: weight.source_bytes,
            source: ImportSourceStorage::Staged(upload),
        })
    }

    /// Wrap an already-sliced read-only zero-copy tensor view over a warm
    /// whole-file `ReadOnlyMappedRegion`. Consumes zero bytes from the
    /// transient upload window; the view's backing allocation retains the
    /// underlying `mmap` until all GPU submissions referencing it complete.
    pub(crate) fn mapped_import_workspace(
        execution: &ExecutionPlan,
        weight: &WeightPlan,
        device: &seismic::Device,
        domain: ResourceDomainId,
        mapped: Tensor,
    ) -> Result<ImportWorkspaceLease, AllocationError> {
        let invalid = |detail: &str| {
            AllocationError::Plan(InvariantError {
                context: "mapped import workspace",
                detail: detail.into(),
            })
        };
        if !execution.weights().any(|planned| planned == weight) {
            return Err(invalid("weight is absent from the execution plan"));
        }
        let extents = source_extents(weight).map_err(|error| invalid(&error.to_string()))?;
        if !mapped.belongs_to(device)
            || mapped.element() != weight.upload
            || mapped.extents() != extents
            || mapped.byte_len() != weight.source_bytes
        {
            return Err(invalid(
                "mapped source tensor differs from the admitted import contract",
            ));
        }
        Ok(ImportWorkspaceLease {
            domain,
            class: PoolClass::Import {
                bytes: weight.source_bytes,
            },
            bytes: weight.source_bytes,
            source: ImportSourceStorage::Mapped(mapped),
        })
    }

    pub fn allocate(
        execution: &ExecutionPlan,
        charges: &seismic::Charges,
        domain: ResourceDomainId,
        head_graphs: Option<&PreparedDrafterGraphs>,
        vision_graphs: Option<&PreparedVisionGraphs>,
        state_copies: &PreparedStateCopies,
        ledgers: &crate::memory::ledger::DeviceLedgers,
    ) -> Result<AllocatedResources, AllocationError> {
        let device = &charges.device();
        if device.backend() != execution.device().backend()
            || device.info().name() != execution.device().name()
        {
            return Err(AllocationError::Plan(InvariantError {
                context: "resource allocator",
                detail: "opened device differs from the selected execution plan".into(),
            }));
        }
        let plan = execution.resources();
        let mismatch = |name: &str| AllocationError::Plan(InvariantError {
            context: "resource allocator",
            detail: format!("prepared {name} storage differs from the admitted plan"),
        });

        // A decoder generation holds the actual target and readout tensors.
        // These reservations only bound the number of admitted launches.
        let target_graph = SlotPool::new(
            domain.clone(), ProgramStorage::default(), plan.target_graph().slots(), charges, Outputs::Device,
        )?;
        let head_graph = match (head_graphs, plan.head_graph()) {
            (Some(head), Some(charge)) if charge.admits(head.storage(), Outputs::Host) => Some(SlotPool::new(
                domain.clone(), head.storage(), charge.slots(), charges, Outputs::Host,
            )?),
            (None, None) => None,
            _ => return Err(mismatch("head")),
        };
        let vision_graph = match (vision_graphs, plan.vision_graph()) {
            (Some(vision), Some(charge)) if charge.admits(vision.storage(), Outputs::Device) => {
                Some(VisionPool::new(domain.clone(), vision.class_storage()))
            }
            (None, None) => None,
            _ => return Err(mismatch("vision")),
        };
        if !plan.state_graph().admits(state_copies.storage(), Outputs::Device) {
            return Err(mismatch("state copy"));
        }
        let state_graph = SlotPool::new(
            domain.clone(), state_copies.storage(), plan.state_graph().slots(), charges, Outputs::Device,
        )?;
        let allocated = AllocatedResources {
            domain: domain.clone(),
            target_graph,
            head_graph,
            vision_graph,
            state_graph,
            ledgers: ledgers.clone(),
            releases: crate::Releases::start().map_err(AllocationError::Thread)?,
            releasing: std::cell::RefCell::new(None),
        };
        Ok(allocated)
    }
}

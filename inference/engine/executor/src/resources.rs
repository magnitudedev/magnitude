//! Seismic graph slots for numerical execution and owned import sources.

mod graph;
pub(crate) use graph::{IdleSlots, Outputs, VisionGrowth};
pub use graph::{
    GraphOutputOwner, GraphOutputTensor, NativeGraphOutputLease, NativeGraphPool,
    NativeGraphWorkspaceLease, TargetGraphOutputLease, TargetGraphPool, TargetGraphWorkspaceLease,
    VisionGraphPool,
};

use crate::Stored;
use crate::programs::graph::readout;
use crate::{
    ExecutionPlan, InvariantError, PreparedDrafterGraphs, PreparedStateCopyGraphs,
    PreparedTargetGraphs, PreparedTargetReadoutGraphs, PreparedVisionGraphs, ResourceDomainId,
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
    /// A graph slot the device could not form, its capacity refusals (a
    /// slot's tensors) among them.
    Workflow(seismic::WorkflowError),
    /// A thread the load's storage work runs on that could not start.
    Thread(String),
    Plan(InvariantError),
}

impl fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => write!(formatter, "resource allocation: {error}"),
            Self::Workflow(error) => write!(formatter, "resource allocation: {error}"),
            Self::Thread(error) => write!(formatter, "resource allocation: {error}"),
            Self::Plan(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for AllocationError {}

impl From<AllocationError> for seismic::BuildError {
    /// An allocation the device refused for capacity is a refusal;
    /// anything else a failure.
    fn from(error: AllocationError) -> Self {
        match error {
            AllocationError::Tensor(error)
            | AllocationError::Workflow(seismic::WorkflowError::TensorView(error)) => error.into(),
            other => Self::Failed(other.to_string()),
        }
    }
}

/// A target readout pool ([`AllocatedResources::readout_pool`]).
#[derive(Clone, Copy)]
enum ReadoutPool {
    /// Any launch's: the floor's slots.
    Launch,
    /// A prompt chunk's (`readout::chunk_holds`): a group's places beyond
    /// the floor.
    Chunk,
}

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
    /// The device's one graph workspace, which every pool's activations bind.
    arena: seismic::NativeExecutionArena,
    target_graph: NativeGraphPool,
    /// Readout slots any launch's readout runs in: the floor's, a step and
    /// its lookahead successor.
    target_readout_graph: NativeGraphPool,
    /// Readout slots a prompt chunk's readout runs in, sized by what it
    /// exports (`readout::chunk_holds`): a group's places beyond
    /// the floor.
    target_readout_chunk_graph: NativeGraphPool,
    head_graph: Option<NativeGraphPool>,
    vision_graph: Option<VisionGraphPool>,
    state_graph: NativeGraphPool,
    /// The ledgers of the stores the device reaches, which the load's
    /// committed claims are taken from: the one handle the load holds.
    ledgers: crate::memory::ledger::DeviceLedgers,
    /// The load's release thread, which the pools' idle slots release on.
    releases: crate::Releases,
    /// The idle slots on their way there, until a boundary finds them
    /// released ([`Self::released_slots`]).
    releasing: Option<SlotsReleasing>,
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
    /// The workspace arena once, with the record tables slots formed over
    /// it, and the arenas these pools own while their slots are lent to
    /// launches or output views.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        [
            Some(&self.target_graph),
            Some(&self.target_readout_graph),
            Some(&self.target_readout_chunk_graph),
            self.head_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        .try_fold(self.arena.charged_bytes(), |bytes, pool| {
            bytes
                .checked_add(pool.committed_bytes()?)
                .ok_or("graph pool charge overflows")
        })?
        .checked_add(
            self.vision_graph
                .as_ref()
                .map_or(Ok(0), VisionGraphPool::committed_bytes)?,
        )
        .ok_or("graph pool charge overflows")
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    /// Byte capacity of the shared startup execution workspace arena bound by
    /// every startup graph pool's slots.
    pub fn arena_bytes(&self) -> u64 {
        self.arena.bytes()
    }

    pub fn target_graph(&self) -> &NativeGraphPool {
        &self.target_graph
    }

    /// The readout pool a launch projecting `projected` rows takes its
    /// activation and output slot from ([`Self::readout_pool`]).
    pub fn target_readout_graph(&self, projected: usize) -> &NativeGraphPool {
        self.readout(self.readout_pool(projected))
    }

    /// The one choice of a launch's readout pool, among those whose output
    /// class holds its `projected` rows, smallest first: the first with an
    /// activation and an output slot free; else the first with an
    /// activation free, whose retained outputs grow by a slot
    /// (`ExecutorDomain::provision_output`); else the launch pool, which
    /// holds any launch's.
    fn readout_pool(&self, projected: usize) -> ReadoutPool {
        let pools = readout::chunk_holds(projected as u64)
            .then_some(ReadoutPool::Chunk)
            .into_iter()
            .chain([ReadoutPool::Launch]);
        let first = |holds: fn(&NativeGraphPool) -> bool| {
            pools.clone().find(|&pool| holds(self.readout(pool)))
        };
        first(|pool| pool.available_workspace() > 0 && pool.available_output() > 0)
            .or_else(|| first(|pool| pool.available_workspace() > 0))
            .unwrap_or(ReadoutPool::Launch)
    }

    fn readout(&self, pool: ReadoutPool) -> &NativeGraphPool {
        match pool {
            ReadoutPool::Launch => &self.target_readout_graph,
            ReadoutPool::Chunk => &self.target_readout_chunk_graph,
        }
    }
    pub fn head_graph(&self) -> Option<&NativeGraphPool> {
        self.head_graph.as_ref()
    }
    pub fn vision_graph(&self) -> Option<&VisionGraphPool> {
        self.vision_graph.as_ref()
    }
    pub(crate) fn vision_graph_mut(&mut self) -> Option<&mut VisionGraphPool> {
        self.vision_graph.as_mut()
    }
    pub fn state_graph(&self) -> &NativeGraphPool {
        &self.state_graph
    }

    /// The pool whose output slots `lane`'s launches retain beyond their
    /// completion, for a launch projecting `projected` rows: target readout
    /// or head outputs. A target launch's is the readout pool it takes its
    /// slots from ([`Self::readout_pool`]). Encoded images hold slots of
    /// their own class ([`VisionGraphPool`]).
    pub(crate) fn retained_outputs_mut(
        &mut self,
        lane: crate::domain::ReservationLane,
        projected: usize,
    ) -> Option<&mut NativeGraphPool> {
        match lane {
            crate::domain::ReservationLane::Target => Some(match self.readout_pool(projected) {
                ReadoutPool::Launch => &mut self.target_readout_graph,
                ReadoutPool::Chunk => &mut self.target_readout_chunk_graph,
            }),
            crate::domain::ReservationLane::Head => self.head_graph.as_mut(),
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
    pub(crate) fn class_demand(&mut self, slots: crate::StartupSlots) -> Result<crate::memory::ClaimDemand, &'static str> {
        self.class_pools(slots).try_fold(crate::memory::ClaimDemand::default(), |demand, (pool, slots)| {
            demand
                .checked_plus(pool.hold_demand(slots)?)
                .ok_or("a graph class's bytes overflow")
        })
    }

    /// What the pools' slots of a class whose pools hold `slots` add to the
    /// device's graph budget beyond those allocated
    /// ([`NativeGraphPool::hold_graphs`]).
    pub(crate) fn class_graphs(&mut self, slots: crate::StartupSlots) -> Result<seismic::GraphCensus, &'static str> {
        self.class_pools(slots).try_fold(seismic::GraphCensus::default(), |census, (pool, slots)| {
            pool.hold_graphs(slots)
                .and_then(|graphs| census.plus(graphs))
                .ok_or("a graph class's graphs overflow")
        })
    }

    /// Allocate the pools' slots of a prompt-group class whose pools hold
    /// `slots` (`ResourceLimits::class_slots`), to be held
    /// by [`Self::hold_class`]. The caller holds a heap claim for
    /// [`Self::class_demand`] across this call. On a failure what was
    /// allocated idles until released.
    pub(crate) fn grow_class(
        &mut self,
        charges: &seismic::Charges,
        slots: crate::StartupSlots,
    ) -> Result<GrownClass, AllocationError> {
        for (pool, slots) in self.class_pools(slots) {
            pool.grow(charges, slots)?;
        }
        Ok(GrownClass { slots })
    }

    /// Hold the class [`Self::grow_class`] allocated.
    pub(crate) fn hold_class(&mut self, grown: GrownClass) {
        for (pool, slots) in self.class_pools(grown.slots) {
            pool.hold(slots);
        }
    }

    /// Re-hold `slots` in place without allocating if every pool already holds
    /// at least `slots` allocated (e.g. reclaiming a warm `IdleClass` across a
    /// prefill/decode transition). Returns `false` if any pool needs growth.
    pub(crate) fn rehold_class(&mut self, slots: crate::StartupSlots) -> bool {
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
    pub(crate) fn release_class(&mut self) {
        for pool in [Some(&mut self.target_graph), Some(&mut self.target_readout_chunk_graph), self.head_graph.as_mut()].into_iter().flatten() {
            pool.hold_floor();
        }
    }

    /// The pools a prompt group's class sizes, each with its slots of
    /// `slots`. The class's readout slots beyond the launch pool's floor run
    /// prompt chunks' readouts: they are the chunk pool's.
    fn class_pools(
        &mut self,
        slots: crate::StartupSlots,
    ) -> impl Iterator<Item = (&mut NativeGraphPool, crate::GraphSlots)> {
        let floor = self.target_readout_graph.floor();
        let chunks = crate::GraphSlots {
            activations: slots.readout.activations.saturating_sub(floor.activations),
            output: slots.readout.output.saturating_sub(floor.output),
        };
        [
            (Some(&mut self.target_graph), slots.target),
            (Some(&mut self.target_readout_chunk_graph), chunks),
            (self.head_graph.as_mut(), slots.head),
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
        &mut self,
        cache: Vec<crate::memory::ledger::Cached>,
        retired: Option<Box<dyn FnOnce() + Send>>,
        wake: crate::CompletionWake,
    ) -> bool {
        assert!(self.releasing.is_none(), "a graph slot release begins only once the one before it finished");
        let mut idle = IdleSlots::default();
        for pool in [
            Some(&mut self.target_graph),
            Some(&mut self.target_readout_graph),
            Some(&mut self.target_readout_chunk_graph),
            self.head_graph.as_mut(),
            Some(&mut self.state_graph),
        ]
        .into_iter()
        .flatten()
        {
            pool.release_idle(&mut idle);
        }
        if let Some(vision) = self.vision_graph.as_mut() {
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
        // The detached prompt group buffers / elastic prefill arena, the idle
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
        self.releasing = Some(SlotsReleasing { slots, began, done });

        true
    }

    /// Whether idle slots are being released ([`Self::release_idle_slots`]).
    pub(crate) fn releasing_slots(&self) -> bool {
        self.releasing.is_some()
    }

    /// The idle slots' release, once the release thread has ended it; none
    /// while it runs or where none was begun.
    pub(crate) fn released_slots(&mut self) -> Option<SlotsReleased> {
        let (bytes, released) = self.releasing.as_ref()?.done.lock().expect("graph slot release outcome").take()?;
        let SlotsReleasing { slots, began, .. } = self.releasing.take().expect("a release in hand");
        Some(SlotsReleased { slots, bytes, began, released })
    }

    /// Enable `decode_copies = 2` on pools after all mandatory startup capacity
    /// (weights, KV floor, expert bank, drafter) is allocated and claimed on
    /// `self.ledgers`, only when remaining ledger room BEYOND
    /// `reserved_device_bytes` (full-context elastic KV growth, any 1-place
    /// elastic prefill arena beyond the shared startup arena, and lazy vision
    /// serving headroom) covers the extra permanently-pinned decode graphs
    /// without displacing serving capacity.
    pub fn enable_decode_copies_if_headroom(
        &self,
        device: &seismic::Device,
        reserved_device_bytes: u64,
    ) {
        let unified = self.ledgers.host().store() == self.ledgers.device().store();
        let mut device_free = self
            .ledgers
            .device()
            .estimate()
            .free()
            .saturating_sub(reserved_device_bytes);
        let mut upload_free = self.ledgers.host().estimate().free();
        for pool in [
            Some(&self.target_graph),
            Some(&self.target_readout_graph),
            Some(&self.target_readout_chunk_graph),
            self.head_graph.as_ref(),
            Some(&self.state_graph),
        ]
        .into_iter()
        .flatten()
        {
            let Some(extra_census) = pool.decode_extra_census() else {
                continue;
            };
            let Ok(extra) = crate::planning::graph_demand(device.graph_cost(), device.graph_budget(), extra_census)
            else {
                continue;
            };
            let fits = if unified {
                extra
                    .device
                    .checked_add(extra.upload)
                    .is_some_and(|total| total <= device_free)
            } else {
                extra.device <= device_free && extra.upload <= upload_free
            };
            if fits && pool.try_enable_decode_copies(2) {
                if unified {
                    device_free = device_free.saturating_sub(extra.device.saturating_add(extra.upload));
                    upload_free = device_free;
                } else {
                    device_free = device_free.saturating_sub(extra.device);
                    upload_free = upload_free.saturating_sub(extra.upload);
                }
            }
        }
    }

    /// Synchronously drain any in-flight async slot release and immediately
    /// free every pool's idle slots and `retired` group buffers on the owner's
    /// thread so their device VRAM is physically available before the next
    /// allocation (e.g. restoring a parked drafter at the prefill→decode
    /// handoff). Must be called outside any active `Changes::change`.
    pub(crate) fn release_idle_slots_now(
        &mut self,
        cache: Vec<crate::memory::ledger::Cached>,
        retired: Option<Box<dyn FnOnce() + Send>>,
    ) {
        while self.releasing.is_some() {
            if self.released_slots().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut idle = IdleSlots::default();
        for pool in [
            Some(&mut self.target_graph),
            Some(&mut self.target_readout_graph),
            Some(&mut self.target_readout_chunk_graph),
            self.head_graph.as_mut(),
            Some(&mut self.state_graph),
        ]
        .into_iter()
        .flatten()
        {
            pool.release_idle(&mut idle);
        }
        if let Some(vision) = self.vision_graph.as_mut() {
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
        target_graphs: &PreparedTargetGraphs,
        target_readout_graphs: &PreparedTargetReadoutGraphs,
        head_graphs: Option<&PreparedDrafterGraphs>,
        vision_graphs: Option<&PreparedVisionGraphs>,
        state_graphs: &PreparedStateCopyGraphs,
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
        // Size the shared startup execution arena directly from the sealed
        // families bound to it (single owner) so 4-layer compiled graphs that
        // require more scratch than legacy `.seismic` metadata never under-size
        // the arena.
        let arena_bytes = [
            target_graphs.workspace_bytes(),
            target_readout_graphs.family().workspace_bytes(),
            target_readout_graphs.chunk_family().workspace_bytes(),
            state_graphs.family().workspace_bytes(),
        ]
        .into_iter()
        .chain(head_graphs.map(|graphs| graphs.family().workspace_bytes()))
        .max()
        .unwrap_or(0);
        let arena = seismic::NativeExecutionArena::new(charges, arena_bytes)
            .map_err(AllocationError::Tensor)?;
        // Start all pools with `decode_copies = 1` so optional 2nd decode
        // copies never precede mandatory startup allocations (weights, KV
        // floor, expert bank); `enable_decode_copies_if_headroom` upgrades
        // pools post-load when remaining ledger room covers them.
        let target_graph = NativeGraphPool::new(
            domain.clone(),
            target_graphs.family(),
            plan.target_graph(),
            Some(target_graphs.workspace_bytes()),
            &arena,
            charges,
            Outputs::Device,
            1,
        )?;
        let readout_charge = plan.target_readout_graph();
        let chunk_charge = plan.target_readout_chunk_graph();
        if !serial_family_admitted(target_readout_graphs.family(), readout_charge)
            || !serial_family_admitted(target_readout_graphs.chunk_family(), chunk_charge)
        {
            return Err(AllocationError::Plan(InvariantError {
                context: "resource allocator",
                detail: "prepared target readout graph differs from admitted Seismic footprint"
                    .into(),
            }));
        }
        let target_readout_graph = NativeGraphPool::new(
            domain.clone(),
            target_readout_graphs.family(),
            readout_charge,
            None,
            &arena,
            charges,
            Outputs::Host,
            1,
        )?;
        let target_readout_chunk_graph = NativeGraphPool::new(
            domain.clone(),
            target_readout_graphs.chunk_family(),
            chunk_charge,
            None,
            &arena,
            charges,
            Outputs::Host,
            1,
        )?;
        let head_graph = match (head_graphs, plan.head_graph()) {
            (Some(graphs), Some(charge)) if serial_family_admitted(graphs.family(), charge) => {
                Some(NativeGraphPool::new(
                    domain.clone(),
                    graphs.family(),
                    charge,
                    None,
                    &arena,
                    charges,
                    Outputs::Host,
                    1,
                )?)
            }
            (None, None) => None,
            _ => {
                return Err(AllocationError::Plan(InvariantError {
                    context: "resource allocator",
                    detail: "prepared head graph differs from admitted Seismic footprint".into(),
                }));
            }
        };
        let vision_graph = match (vision_graphs, plan.vision_graph()) {
            (Some(graphs), Some(charge)) if serial_family_admitted(graphs.family(), charge) => {
                Some(VisionGraphPool::new(domain.clone(), graphs.class_families()))
            }
            (None, None) => None,
            _ => {
                return Err(AllocationError::Plan(InvariantError {
                    context: "resource allocator",
                    detail: "prepared vision graph differs from admitted Seismic footprint".into(),
                }));
            }
        };
        let state_charge = plan.state_graph();
        if !serial_family_admitted(state_graphs.family(), state_charge) {
            return Err(AllocationError::Plan(InvariantError {
                context: "resource allocator",
                detail: "prepared state graph differs from admitted Seismic footprint".into(),
            }));
        }
        let state_graph = NativeGraphPool::new(
            domain.clone(),
            state_graphs.family(),
            state_charge,
            None,
            &arena,
            charges,
            Outputs::Device,
            1,
        )?;
        let allocated = AllocatedResources {
            domain: domain.clone(),
            arena,
            target_graph,
            target_readout_graph,
            target_readout_chunk_graph,
            head_graph,
            vision_graph,
            state_graph,
            ledgers: ledgers.clone(),
            releases: crate::Releases::start().map_err(AllocationError::Thread)?,
            releasing: None,
        };
        Ok(allocated)
    }
}

/// Whether a sealed serial [`seismic::NativeGraphFamily`] matches its admitted
/// [`crate::NativeGraphCharge`] on port-derived output and upload layout.
///
/// Workspace and sync bytes are owned directly by the sealed family (under
/// compiled kernels may require different
/// scratch/sync than legacy `.seismic` metadata) and are read from the family
/// by [`ResourceAllocator::allocate`] and [`NativeGraphPool::new`].
pub(crate) fn serial_family_admitted(
    family: &seismic::NativeGraphFamily,
    charge: &crate::NativeGraphCharge,
) -> bool {
    family.output_bytes() == charge.output_bytes
        && family.mirrors_upload() == charge.mirrors_upload
        && crate::planning::serial_upload_regions(family.upload_bytes()) == charge.upload_regions
}

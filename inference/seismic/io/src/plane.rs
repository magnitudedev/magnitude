//! Unified data-movement & contention plane (`IoPlane`):
//!
//! - One [`CoupledSetController`] admission owner per [`CoupledSetId`] (short
//!   mutex, NEVER held across OS/driver calls).
//! - Four-state physical operation lifecycle:
//!   `Queued -> Submitting -> Issued -> Retired | Quarantined`.
//! - Strict separation of logical subscribers ([`TransferHandle`]) from
//!   physical operations ([`PhysicalOpId`]), with strict [`ContentKey`]
//!   join-in-flight preconditions.
//! - Residual speculative service-time bounding (`τ_hol`), knee cap, and
//!   strict `Blocking` preemption across coupled `SharedBus`es.
//! - Zero-wait work-conserving batch coalescing on issue.
//! - Multi-hop pipeline support with opaque CPU [`TransformTask`], end-to-end
//!   priority inheritance, and [`IntermediateSlotReserve`] deadlock prevention.

use crate::fabric::{
    validate_bus_spec, validate_curve, CoupledSetId, CoupledSetSpec,
    DeviceId, DomainId, Fabric, FabricError, LinkCurve, LinkId,
    NumaNodeId, RepresentationId, RootComplexId, SharedBusId, SharedBusSpec, SocId, VolumeId,
};
#[cfg(test)]
use crate::fabric::{BusCoupling, BusDirection, FabricSpec, LinkKind, LinkSpec};
use crate::fence::{FenceError, TimelineObserver, TimelinePoint};
use crate::lease::BufferLease;
use crate::metrics::{
    ActiveDemandPhase, BusLedger, BusMetrics, BusReservation, FabricMetricsStore,
    FenceBusReservation, FenceReservationId, LinkHeadroom, LinkLedger, LinkMetrics, TransferQuote,
};
use crate::schedule::{BatchCompatibility, ContentKey, PlacementRequirement, PriorityClass, ScheduleKey};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Conventional role identifiers. Only an explicit physical graph assigns
/// a bus to a role. The process-wide ledger never infers that assignment.
pub const BUS_HOST_DDR: SharedBusId = SharedBusId::HostDdr(NumaNodeId(0));
pub const BUS_PCIE_ROOT: SharedBusId = SharedBusId::PcieRoot(RootComplexId(0));
pub const BUS_UNIFIED_FABRIC: SharedBusId = SharedBusId::UnifiedFabric(SocId(0));
pub const DOMAIN_STORAGE: DomainId = DomainId::Storage(VolumeId(0));
pub const DOMAIN_HOST_RAM: DomainId = DomainId::HostRam(NumaNodeId(0));
pub const DOMAIN_DEVICE_VRAM: DomainId = DomainId::DeviceVram(DeviceId(0));
pub const LINK_COPY_H2D: LinkId = LinkId(0);
pub const LINK_COPY_D2H: LinkId = LinkId(1);
pub const LINK_STORAGE_NVME: LinkId = LinkId(2);

/// Unique identifier of one physical transfer operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhysicalOpId(pub u64);

/// Unique identifier of one logical subscriber attached to a [`PhysicalOpId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubscriberId(pub u64);

/// Unique identifier of one issuer-claimed batch in `Submitting` / `Issued`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchId(pub u64);

/// Four-state physical operation lifecycle (+ terminal `Quarantined`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpState {
    Queued,
    Submitting,
    Issued,
    Retired,
    Quarantined,
}

/// Terminal outcome observed by each [`TransferHandle`] subscriber.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransferOutcome {
    Completed { fence: Option<TimelinePoint> },
    Cancelled,
    RefusedBeforeIssue(String),
    Quarantined(String),
}

/// Request submitted to [`IoPlane::submit`].
pub struct TransferRequest {
    pub link: LinkId,
    pub key: ScheduleKey,
    pub bytes: u64,
    pub content_key: Option<ContentKey>,
    pub placement: PlacementRequirement,
    pub compatibility: BatchCompatibility,
    pub src_lease: Option<BufferLease>,
    pub dst_lease: BufferLease,
    pub direct: bool,
}

/// Optional owner discriminator tag attached to a physical op so multiple
/// independent issuers sharing one `IoPlane` (e.g. two `Copies` instances on
/// `global_plane()`) never claim each other's ops while still sharing
/// `CoupledSet` bus credits and `Blocking` preemption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OwnerTag(pub u64);

/// Why [`IoPlane::submit`] failed synchronously before enqueueing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    UnknownLink(LinkId),
    DomainMismatch { expected: DomainId, got: DomainId },
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownLink(link) => write!(f, "unknown link {link:?}"),
            Self::DomainMismatch { expected, got } => {
                write!(f, "destination lease domain {got:?} does not match link dst {expected:?}")
            }
        }
    }
}

impl std::error::Error for SubmitError {}

/// Opaque CPU transform stage scheduled by `seismic-io` between hops without
/// `seismic-io` knowing quantization formats.
pub trait TransformTask: Send + 'static {
    fn input_repr(&self) -> RepresentationId;
    fn output_repr(&self) -> RepresentationId;
    /// Total bytes read + written on host memory (debited at `weight = 2.0` on `HostDdr`).
    fn cpu_ddr_bytes(&self) -> u64;
    fn execute(&mut self, input: &BufferLease, output: &mut BufferLease) -> Result<(), String>;
}

/// Forward-progress intermediate slot pool preventing speculative (`Prefetch` /
/// `Background`) Hop-0 reads from exhausting intermediate `HostStaging` /
/// `HostRam` slots needed by `Blocking` pipelines.
pub struct IntermediateSlotReserve {
    total_slots: usize,
    blocking_reserve: usize,
    state: Mutex<ReserveState>,
}

struct ReserveState {
    in_use: usize,
    speculative_in_use: usize,
}

/// RAII token for one slot acquired from [`IntermediateSlotReserve`].
pub struct IntermediateSlotGuard {
    reserve: Arc<IntermediateSlotReserve>,
    speculative: bool,
}

impl Drop for IntermediateSlotGuard {
    fn drop(&mut self) {
        let mut s = self.reserve.state.lock().expect("intermediate slot reserve");
        s.in_use = s.in_use.saturating_sub(1);
        if self.speculative {
            s.speculative_in_use = s.speculative_in_use.saturating_sub(1);
        }
    }
}

impl IntermediateSlotReserve {
    /// Create a reserve of `total_slots` with `blocking_reserve` slots
    /// strictly reserved for `Blocking` / `Streaming` pipelines.
    pub fn new(total_slots: usize, blocking_reserve: usize) -> Arc<Self> {
        assert!(total_slots > 0, "intermediate pool must have at least 1 slot");
        assert!(
            blocking_reserve <= total_slots,
            "blocking_reserve ({blocking_reserve}) cannot exceed total_slots ({total_slots})"
        );
        Arc::new(Self {
            total_slots,
            blocking_reserve,
            state: Mutex::new(ReserveState {
                in_use: 0,
                speculative_in_use: 0,
            }),
        })
    }

    /// Try to acquire an intermediate slot for `class`.
    /// Speculative (`Prefetch` / `Background`) requests are refused whenever
    /// remaining free slots would drop below `blocking_reserve`.
    pub fn try_acquire(self: &Arc<Self>, class: PriorityClass) -> Option<IntermediateSlotGuard> {
        let mut s = self.state.lock().expect("intermediate slot reserve");
        let free = self.total_slots.saturating_sub(s.in_use);
        if class.is_speculative() {
            if free <= self.blocking_reserve {
                return None;
            }
            s.in_use += 1;
            s.speculative_in_use += 1;
            Some(IntermediateSlotGuard {
                reserve: Arc::clone(self),
                speculative: true,
            })
        } else {
            if free == 0 {
                return None;
            }
            s.in_use += 1;
            Some(IntermediateSlotGuard {
                reserve: Arc::clone(self),
                speculative: false,
            })
        }
    }

    pub fn in_use(&self) -> usize {
        self.state.lock().expect("intermediate slot reserve").in_use
    }
}

// ---------------------------------------------------------------------------
// Indexed min-heap for O(log N) push / pop / reprice / remove with zero
// steady-state allocations.
// ---------------------------------------------------------------------------

struct HeapEntry {
    key: ScheduleKey,
    op_slot: usize,
}

#[derive(Default)]
struct IndexedMinHeap {
    items: Vec<HeapEntry>,
    /// `pos[op_slot] == Some(heap_idx)` while `op_slot` is in the heap.
    pos: Vec<Option<usize>>,
}

impl IndexedMinHeap {
    fn ensure_slot(&mut self, op_slot: usize) {
        if op_slot >= self.pos.len() {
            self.pos.resize(op_slot + 1, None);
        }
    }

    #[inline]
    fn peek(&self) -> Option<(ScheduleKey, usize)> {
        self.items.first().map(|e| (e.key, e.op_slot))
    }

    fn push(&mut self, op_slot: usize, key: ScheduleKey) {
        self.ensure_slot(op_slot);
        debug_assert!(self.pos[op_slot].is_none(), "op_slot already in heap");
        let idx = self.items.len();
        self.items.push(HeapEntry { key, op_slot });
        self.pos[op_slot] = Some(idx);
        self.sift_up(idx);
    }

    fn pop(&mut self) -> Option<(ScheduleKey, usize)> {
        if self.items.is_empty() {
            return None;
        }
        Some(self.remove_at(0))
    }

    fn remove(&mut self, op_slot: usize) -> bool {
        let Some(idx) = self.pos.get(op_slot).copied().flatten() else {
            return false;
        };
        self.remove_at(idx);
        true
    }

    fn update_key(&mut self, op_slot: usize, new_key: ScheduleKey) {
        let Some(idx) = self.pos.get(op_slot).copied().flatten() else {
            return;
        };
        let old_key = self.items[idx].key;
        if old_key == new_key {
            return;
        }
        self.items[idx].key = new_key;
        if new_key < old_key {
            self.sift_up(idx);
        } else {
            self.sift_down(idx);
        }
    }

    fn remove_at(&mut self, idx: usize) -> (ScheduleKey, usize) {
        let last = self.items.len() - 1;
        let removed = self.items.swap_remove(idx);
        self.pos[removed.op_slot] = None;
        if idx < last {
            let moved_slot = self.items[idx].op_slot;
            self.pos[moved_slot] = Some(idx);
            // Restoring heap invariant may need either sift_up or sift_down.
            let parent = idx.wrapping_sub(1) / 2;
            if idx > 0 && self.items[idx].key < self.items[parent].key {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
        (removed.key, removed.op_slot)
    }

    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if self.items[idx].key < self.items[parent].key {
                self.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let left = 2 * idx + 1;
            let right = left + 1;
            let mut smallest = idx;
            if left < len && self.items[left].key < self.items[smallest].key {
                smallest = left;
            }
            if right < len && self.items[right].key < self.items[smallest].key {
                smallest = right;
            }
            if smallest != idx {
                self.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn swap(&mut self, a: usize, b: usize) {
        self.items.swap(a, b);
        let sa = self.items[a].op_slot;
        let sb = self.items[b].op_slot;
        self.pos[sa] = Some(a);
        self.pos[sb] = Some(b);
    }
}

// ---------------------------------------------------------------------------
// Subscriber completion state & Handle
// ---------------------------------------------------------------------------

struct SubscriberCompletion {
    outcome: Mutex<Option<TransferOutcome>>,
    changed: Condvar,
}

impl SubscriberCompletion {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(None),
            changed: Condvar::new(),
        })
    }

    fn set(&self, outcome: TransferOutcome) {
        let mut guard = self.outcome.lock().expect("subscriber outcome");
        if guard.is_none() {
            *guard = Some(outcome);
            drop(guard);
            self.changed.notify_all();
        }
    }

    fn try_get(&self) -> Option<TransferOutcome> {
        self.outcome.lock().expect("subscriber outcome").clone()
    }

    fn wait(&self) -> TransferOutcome {
        let mut guard = self.outcome.lock().expect("subscriber outcome");
        loop {
            if let Some(outcome) = guard.as_ref() {
                return outcome.clone();
            }
            guard = self.changed.wait(guard).expect("subscriber outcome");
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> Option<TransferOutcome> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.outcome.lock().expect("subscriber outcome");
        loop {
            if let Some(outcome) = guard.as_ref() {
                return Some(outcome.clone());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (next, _) = self
                .changed
                .wait_timeout(guard, remaining)
                .expect("subscriber outcome");
            guard = next;
        }
    }
}

/// Logical subscriber handle attached to a [`PhysicalOpId`].
///
/// - [`TransferHandle::reprice`] updates this subscriber's key and recomputes
///   the physical op's effective `min(subscriber_keys)` in O(log N) while `Queued`.
/// - `Drop` detaches ONLY this subscriber:
///   - If the physical op is still `Queued` and 0 subscribers remain, it cancels
///     immediately with zero bus debit and releases leases outside locks.
///   - If `Submitting` or `Issued`, or other subscribers remain, the physical op
///     completes normally and backing [`BufferLease`]s remain pinned until BOTH
///     hardware completion AND detachment of the last subscriber.
pub struct TransferHandle {
    pub op_id: PhysicalOpId,
    pub subscriber_id: SubscriberId,
    pub joined_existing: bool,
    pub dst_domain: DomainId,
    pub dst_slot: u32,
    pub dst_generation: u64,
    op_slot: usize,
    sub_slot: usize,
    controller: Arc<CoupledSetController>,
    completion: Arc<SubscriberCompletion>,
    detached: bool,
}

impl TransferHandle {
    /// Update this subscriber's [`ScheduleKey`].
    pub fn reprice(&self, new_key: ScheduleKey) {
        self.controller.reprice_subscriber(self.op_slot, self.sub_slot, new_key);
    }

    /// Non-blocking check for terminal outcome.
    pub fn outcome(&self) -> Option<TransferOutcome> {
        self.completion.try_get()
    }

    /// Block until this transfer reaches a terminal outcome.
    pub fn wait(&self) -> TransferOutcome {
        self.completion.wait()
    }

    /// Block up to `timeout` for a terminal outcome.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<TransferOutcome> {
        self.completion.wait_timeout(timeout)
    }

    /// Explicitly detach / cancel this subscriber (equivalent to `drop(self)`).
    pub fn detach(mut self) {
        self.detach_inner();
    }

    fn detach_inner(&mut self) {
        if !self.detached {
            self.detached = true;
            self.controller.detach_subscriber(self.op_slot, self.sub_slot);
        }
    }
}

impl Drop for TransferHandle {
    fn drop(&mut self) {
        self.detach_inner();
    }
}

/// Multi-hop pipeline handle supporting end-to-end priority inheritance:
/// calling [`PipelineHandle::reprice`] promotes whichever stage is currently
/// queued (`Hop 0`, `TransformTask`, or `Hop 1`).
pub struct PipelineHandle {
    stages: Mutex<Vec<TransferHandle>>,
}

impl PipelineHandle {
    pub fn new(stages: Vec<TransferHandle>) -> Self {
        Self {
            stages: Mutex::new(stages),
        }
    }

    /// Attach a subsequent stage handle once it is enqueued.
    pub fn push_stage(&self, handle: TransferHandle) {
        self.stages.lock().expect("pipeline stages").push(handle);
    }

    /// End-to-end priority inheritance across all active pipeline stages.
    pub fn reprice(&self, new_key: ScheduleKey) {
        let stages = self.stages.lock().expect("pipeline stages");
        for stage in stages.iter() {
            stage.reprice(new_key);
        }
    }
}

// ---------------------------------------------------------------------------
// Issuer-side ClaimedBatch / ClaimedOp
// ---------------------------------------------------------------------------

/// Metadata for one physical op inside a [`ClaimedBatch`] in `Submitting`.
#[derive(Clone, Copy, Debug)]
pub struct ClaimedOp {
    pub op_id: PhysicalOpId,
    pub bytes: u64,
    pub class: PriorityClass,
    pub dst_domain: DomainId,
    pub dst_slot: u32,
    pub dst_generation: u64,
    pub direct: bool,
}

/// One work-conserving batch claimed by a Link's issuer (`Queued -> Submitting`).
///
/// The `CoupledSet` lock is already released when this value is returned, so
/// the issuer invokes OS/driver calls with ZERO locks held, then transitions
/// the batch via exactly one of:
/// - [`IoPlane::confirm_issued`] (`Submitting -> Issued`)
/// - [`IoPlane::rollback_transient`] (`Submitting -> Queued`)
/// - [`IoPlane::refuse_before_issue`] (`Submitting -> Retired`)
/// - [`IoPlane::quarantine_batch`] (`Submitting -> Quarantined`)
#[derive(Clone, Debug)]
pub struct ClaimedBatch {
    pub batch_id: BatchId,
    pub link: LinkId,
    pub ops: Vec<ClaimedOp>,
    pub total_bytes: u64,
    pub compatibility: BatchCompatibility,
}

// ---------------------------------------------------------------------------
// CoupledSetController (Single Admission Owner)
// ---------------------------------------------------------------------------

struct SubscriberRecord {
    key: ScheduleKey,
    completion: Arc<SubscriberCompletion>,
}

struct PhysicalOpRecord {
    id: PhysicalOpId,
    owner: OwnerTag,
    link_local_idx: usize,
    state: OpState,
    effective_key: ScheduleKey,
    admitted_class: PriorityClass,
    bytes: u64,
    content_key: Option<ContentKey>,
    compatibility: BatchCompatibility,
    direct: bool,
    src_lease: Option<BufferLease>,
    dst_lease: Option<BufferLease>,
    dst_domain: DomainId,
    dst_slot: u32,
    dst_generation: u64,
    /// Active subscribers attached to this physical op (`sub_slot`s in arena).
    subscribers: Vec<usize>,
    /// Set once hardware retirement has occurred (`Issued -> Retired`).
    hw_retired: bool,
    fence: Option<TimelinePoint>,
    /// Index in `CoupledSetState::in_flight_speculative` while this op is
    /// `Submitting | Issued` with a speculative `admitted_class`.
    spec_idx: Option<usize>,
}

/// Prices belong either to a complete physical fabric or to each issuer's
/// own queue. The latter has no process-wide bandwidth or byte credit.
#[derive(Clone, Copy)]
enum Admission {
    Issuer,
    Fabric { index: usize, curve: LinkCurve },
}

struct LinkState {
    id: LinkId,
    admission: Admission,
    ready: IndexedMinHeap,
    ledger: LinkLedger,
    last_integral_at: Instant,
    /// Active demand-claim critical sections on this link (replaces
    /// `ExpertTransport::reactor_parked`).
    demand_claims: u32,
    /// Active phase-specific demand wait on this link (e.g. `LINK_STORAGE_NVME`
    /// during Phase-B `pread` wait, never holding `LINK_COPY_H2D` idle).
    demand_phase: Option<ActiveDemandPhase>,
}

impl LinkState {
    #[inline]
    fn advance_integrals(&mut self, now: Instant) {
        self.ledger.advance_integrals(&mut self.last_integral_at, now);
    }
}

struct BusState {
    fabric_idx: usize,
    /// Live calibrated shared bus specification (initialized from [`Fabric`],
    /// updated via [`IoPlane::update_bus_spec`] once hardware probes complete).
    spec: SharedBusSpec,
    ledger: BusLedger,
}

struct BatchRecord {
    link_local_idx: usize,
    op_slots: Vec<usize>,
    state: OpState,
}

struct CoupledSetState {
    links: Vec<LinkState>,
    link_map: HashMap<LinkId, usize>,
    buses: Vec<BusState>,
    bus_map: HashMap<SharedBusId, usize>,
    /// Pre-allocated arena of `PhysicalOpRecord`s + free list (zero steady-state malloc).
    ops: Vec<Option<PhysicalOpRecord>>,
    free_ops: Vec<usize>,
    /// Pre-allocated arena of `SubscriberRecord`s + free list.
    subs: Vec<Option<SubscriberRecord>>,
    free_subs: Vec<usize>,
    /// Active joinable ops indexed by `ContentKey`.
    join_index: HashMap<ContentKey, usize>,
    /// Active `Submitting` / `Issued` batches.
    batches: HashMap<BatchId, BatchRecord>,
    /// Quarantined leases retained until explicit owner-scoped or full teardown.
    quarantined_leases: Vec<(OwnerTag, BufferLease)>,
    /// Active GPU-fence-bound non-IO bus reservations.
    fence_reservations: VecDeque<FenceBusReservation>,
    /// Arena slots of currently `Submitting | Issued` speculative ops, so
    /// `residual_speculative_service_time_s` scans only active speculative
    /// flight rather than the full op arena.
    in_flight_speculative: Vec<SpeculativeService>,
}

struct SpeculativeService {
    slot: usize,
    started: Instant,
    duration_s: f64,
}

impl CoupledSetState {
    fn track_in_flight_speculative(&mut self, slot: usize, started: Instant, duration_s: f64) {
        let op = self.ops[slot].as_mut().expect("admitted operation");
        debug_assert!(op.admitted_class.is_speculative() && op.spec_idx.is_none());
        op.spec_idx = Some(self.in_flight_speculative.len());
        self.in_flight_speculative.push(SpeculativeService { slot, started, duration_s });
    }

    fn untrack_in_flight_speculative(&mut self, op_slot: usize) {
        let Some(idx) = self.ops[op_slot].as_mut().and_then(|op| op.spec_idx.take()) else {
            return;
        };
        let removed = self.in_flight_speculative.swap_remove(idx);
        debug_assert_eq!(removed.slot, op_slot);
        if idx < self.in_flight_speculative.len() {
            let moved_slot = self.in_flight_speculative[idx].slot;
            if let Some(moved_op) = self.ops[moved_slot].as_mut() {
                moved_op.spec_idx = Some(idx);
            }
        }
    }
}

/// Hook invoked strictly outside locks whenever a link's
/// `queued_ops_by_class[PriorityClass::Blocking]` transitions from `> 0` to `0`,
/// waking coupled links (e.g., storage workers or `Copies::issue`) that yielded
/// speculative work on a saturated shared bus.
pub type BlockingClearedHook = Arc<dyn Fn() + Send + Sync>;

/// RAII guard that deregisters a [`BlockingClearedHook`] from its
/// `CoupledSetController` when dropped, preventing closure accumulation across
/// model reloads.
pub struct BlockingClearedHookGuard {
    set: Option<Arc<CoupledSetController>>,
    hook_id: u64,
}

impl Drop for BlockingClearedHookGuard {
    fn drop(&mut self) {
        if let Some(set) = self.set.take() {
            set.unregister_blocking_cleared_hook(self.hook_id);
        }
    }
}

/// RAII guard for an active demand-claim critical section on one [`LinkId`],
/// owned by the link's `CoupledSet` (replaces `ExpertTransport::reactor_parked`).
#[must_use]
pub struct DemandClaimGuard {
    set: Option<Arc<CoupledSetController>>,
    link: LinkId,
}

impl Drop for DemandClaimGuard {
    fn drop(&mut self) {
        if let Some(set) = self.set.take() {
            set.exit_demand_claim(self.link);
        }
    }
}

/// RAII guard for an active phase-specific demand wait on one [`LinkId`]
/// (e.g. `LINK_STORAGE_NVME` during Phase-B `pread` wait), optionally
/// suspending a successive phase link's demand claim so `pread` never holds
/// PCIe idle. Restores both atomically on drop with zero callbacks under lock.
#[must_use]
pub struct DemandPhaseGuard {
    set: Option<Arc<CoupledSetController>>,
    link: LinkId,
    prev_phase: Option<ActiveDemandPhase>,
    paused_claim: Option<LinkId>,
}

impl Drop for DemandPhaseGuard {
    fn drop(&mut self) {
        if let Some(set) = self.set.take() {
            set.exit_demand_phase(self.link, self.prev_phase, self.paused_claim);
        }
    }
}

pub(crate) struct CoupledSetController {
    #[allow(dead_code)]
    id: CoupledSetId,
    fabric: Arc<Network>,
    next_op_id: Arc<AtomicU64>,
    next_sub_id: Arc<AtomicU64>,
    next_batch_id: Arc<AtomicU64>,
    next_res_id: Arc<AtomicU64>,
    state: Mutex<CoupledSetState>,
    active_fence_reservations: std::sync::atomic::AtomicUsize,
    next_hook_id: AtomicU64,
    blocking_cleared_hooks: Mutex<Vec<(u64, Option<LinkId>, BlockingClearedHook)>>,
}

impl CoupledSetController {
    #[allow(clippy::too_many_arguments)]
    fn new(
        spec: &CoupledSetSpec,
        fabric: Arc<Network>,
        next_op_id: Arc<AtomicU64>,
        next_sub_id: Arc<AtomicU64>,
        next_batch_id: Arc<AtomicU64>,
        next_res_id: Arc<AtomicU64>,
    ) -> Arc<Self> {
        let now = Instant::now();
        let mut links = Vec::with_capacity(spec.links.len());
        let mut link_map = HashMap::with_capacity(spec.links.len());
        for &link_id in &spec.links {
            let admission = match fabric.as_ref() {
                Network::Issuers => Admission::Issuer,
                Network::Measured { graph, .. } => {
                    let index = graph.link_index(link_id).expect("fabric set member");
                    Admission::Fabric { index, curve: graph.links()[index].curve }
                }
            };
            link_map.insert(link_id, links.len());
            links.push(LinkState {
                id: link_id,
                admission,
                ready: IndexedMinHeap::default(),
                ledger: LinkLedger::default(),
                last_integral_at: now,
                demand_claims: 0,
                demand_phase: None,
            });
        }
        let mut buses = Vec::with_capacity(spec.buses.len());
        let mut bus_map = HashMap::with_capacity(spec.buses.len());
        for &bus_id in &spec.buses {
            let (fabric, _) = fabric.physical().expect("bus belongs to measured fabric");
            let fabric_idx = fabric.bus_index(bus_id).expect("valid bus in coupled set");
            let bus_spec = fabric.buses()[fabric_idx];
            let local_idx = buses.len();
            bus_map.insert(bus_id, local_idx);
            buses.push(BusState {
                fabric_idx,
                spec: bus_spec,
                ledger: BusLedger::default(),
            });
        }

        // Pre-allocate arenas to avoid heap allocations on the steady-state hot path.
        let initial_cap = 256;
        let mut ops = Vec::with_capacity(initial_cap);
        let mut free_ops = Vec::with_capacity(initial_cap);
        for i in (0..initial_cap).rev() {
            ops.push(None);
            free_ops.push(i);
        }
        let mut subs = Vec::with_capacity(initial_cap);
        let mut free_subs = Vec::with_capacity(initial_cap);
        for i in (0..initial_cap).rev() {
            subs.push(None);
            free_subs.push(i);
        }

        Arc::new(Self {
            id: spec.id,
            fabric,
            next_op_id,
            next_sub_id,
            next_batch_id,
            next_res_id,
            state: Mutex::new(CoupledSetState {
                links,
                link_map,
                buses,
                bus_map,
                ops,
                free_ops,
                subs,
                free_subs,
                join_index: HashMap::with_capacity(128),
                batches: HashMap::with_capacity(32),
                quarantined_leases: Vec::new(),
                fence_reservations: VecDeque::new(),
                in_flight_speculative: Vec::new(),
            }),
            active_fence_reservations: std::sync::atomic::AtomicUsize::new(0),
            next_hook_id: AtomicU64::new(1),
            blocking_cleared_hooks: Mutex::new(Vec::new()),
        })
    }

    fn register_blocking_cleared_hook(
        self: &Arc<Self>,
        excluded: Option<LinkId>,
        hook: BlockingClearedHook,
    ) -> BlockingClearedHookGuard {
        let hook_id = self.next_hook_id.fetch_add(1, Ordering::Relaxed);
        self.blocking_cleared_hooks
            .lock()
            .expect("blocking_cleared_hooks")
            .push((hook_id, excluded, hook));
        BlockingClearedHookGuard {
            set: Some(Arc::clone(self)),
            hook_id,
        }
    }

    fn unregister_blocking_cleared_hook(&self, hook_id: u64) {
        self.blocking_cleared_hooks
            .lock()
            .expect("blocking_cleared_hooks")
            .retain(|(id, _, _)| *id != hook_id);
    }

    /// Call outside the admission lock. Storage scheduling additionally
    /// excludes storage callbacks, since it may hold its own queue lock.
    fn notify_blocking_cleared(&self, cleared_link: LinkId) {
        let hooks: Vec<BlockingClearedHook> = self
            .blocking_cleared_hooks
            .lock()
            .expect("blocking_cleared_hooks")
            .iter()
            .filter_map(|(_, excluded, hook)| {
                (*excluded != Some(cleared_link)).then(|| Arc::clone(hook))
            })
            .collect();
        for hook in hooks {
            hook();
        }
    }

    fn alloc_sub(state: &mut CoupledSetState, record: SubscriberRecord) -> usize {
        if let Some(slot) = state.free_subs.pop() {
            state.subs[slot] = Some(record);
            slot
        } else {
            let slot = state.subs.len();
            state.subs.push(Some(record));
            slot
        }
    }

    fn alloc_op(state: &mut CoupledSetState, record: PhysicalOpRecord) -> usize {
        if let Some(slot) = state.free_ops.pop() {
            state.ops[slot] = Some(record);
            slot
        } else {
            let slot = state.ops.len();
            state.ops.push(Some(record));
            slot
        }
    }

    fn submit(
        self: &Arc<Self>,
        req: TransferRequest,
        owner: OwnerTag,
    ) -> Result<TransferHandle, SubmitError> {
        let dst = self.fabric.destination(req.link).ok_or(SubmitError::UnknownLink(req.link))?;
        if req.dst_lease.domain != dst {
            return Err(SubmitError::DomainMismatch {
                expected: dst,
                got: req.dst_lease.domain,
            });
        }

        let sub_id = SubscriberId(self.next_sub_id.fetch_add(1, Ordering::Relaxed));
        let completion = SubscriberCompletion::new();

        // Any dropped leases (e.g. redundant leases when joining an existing op)
        // MUST be dropped strictly outside the CoupledSet mutex.
        let mut dropped_leases: Vec<BufferLease> = Vec::new();
        let handle = {
            let mut state = self.state.lock().expect("coupled set state");
            let link_local_idx = *state
                .link_map
                .get(&req.link)
                .expect("link belongs to this coupled set");

            // Check strict join-in-flight preconditions:
            // 1. content_key present (immutable content + source_gen + representation_id)
            // 2. joiner accepts AliasInDomain matching existing op's dst_domain
            // 3. existing op is Queued | Submitting | Issued on the same link.
            let join_target = req.content_key.and_then(|ck| {
                let &op_slot = state.join_index.get(&ck)?;
                let op = state.ops[op_slot].as_ref()?;
                let can_join = matches!(op.state, OpState::Queued | OpState::Submitting | OpState::Issued)
                    && op.link_local_idx == link_local_idx
                    && req.placement == PlacementRequirement::AliasInDomain(op.dst_domain);
                can_join.then_some(op_slot)
            });

            if let Some(op_slot) = join_target {
                let sub_slot = Self::alloc_sub(
                    &mut state,
                    SubscriberRecord {
                        key: req.key,
                        completion: Arc::clone(&completion),
                    },
                );
                // Recompute effective key if still Queued.
                let (op_id, dst_domain, dst_slot, dst_generation, old_class, new_key, reheap, bytes) = {
                    let op = state.ops[op_slot].as_mut().expect("join target exists");
                    op.subscribers.push(sub_slot);
                    let old_class = op.effective_key.class;
                    let reheap = op.state == OpState::Queued && req.key < op.effective_key;
                    if reheap {
                        op.effective_key = req.key;
                    }
                    (
                        op.id,
                        op.dst_domain,
                        op.dst_slot,
                        op.dst_generation,
                        old_class,
                        op.effective_key,
                        reheap,
                        op.bytes,
                    )
                };
                if reheap {
                    let link_state = &mut state.links[link_local_idx];
                    if old_class != new_key.class {
                        link_state.ledger.queued_ops_by_class[old_class.index()] -= 1;
                        link_state.ledger.queued_bytes_by_class[old_class.index()] -= bytes;
                        link_state.ledger.queued_ops_by_class[new_key.class.index()] += 1;
                        link_state.ledger.queued_bytes_by_class[new_key.class.index()] += bytes;
                    }
                    link_state.ready.update_key(op_slot, new_key);
                    self.publish_link_metrics(&state.links[link_local_idx]);
                }
                // Drop caller's unused leases outside lock.
                if let Some(src) = req.src_lease {
                    dropped_leases.push(src);
                }
                dropped_leases.push(req.dst_lease);

                TransferHandle {
                    op_id,
                    subscriber_id: sub_id,
                    joined_existing: true,
                    dst_domain,
                    dst_slot,
                    dst_generation,
                    op_slot,
                    sub_slot,
                    controller: Arc::clone(self),
                    completion,
                    detached: false,
                }
            } else {
                let op_id = PhysicalOpId(self.next_op_id.fetch_add(1, Ordering::Relaxed));
                let sub_slot = Self::alloc_sub(
                    &mut state,
                    SubscriberRecord {
                        key: req.key,
                        completion: Arc::clone(&completion),
                    },
                );
                let dst_domain = req.dst_lease.domain;
                let dst_slot = req.dst_lease.slot();
                let dst_generation = req.dst_lease.generation;
                let op_slot = Self::alloc_op(
                    &mut state,
                    PhysicalOpRecord {
                        id: op_id,
                        owner,
                        link_local_idx,
                        state: OpState::Queued,
                        effective_key: req.key,
                        admitted_class: req.key.class,
                        bytes: req.bytes,
                        content_key: req.content_key,
                        compatibility: req.compatibility,
                        direct: req.direct,
                        src_lease: req.src_lease,
                        dst_lease: Some(req.dst_lease),
                        dst_domain,
                        dst_slot,
                        dst_generation,
                        subscribers: vec![sub_slot],
                        hw_retired: false,
                        fence: None,
                        spec_idx: None,
                    },
                );
                if let Some(ck) = req.content_key {
                    if req.placement == PlacementRequirement::AliasInDomain(dst_domain) {
                        state.join_index.entry(ck).or_insert(op_slot);
                    }
                }
                let class_idx = req.key.class.index();
                let link_state = &mut state.links[link_local_idx];
                link_state.ledger.queued_ops_by_class[class_idx] += 1;
                link_state.ledger.queued_bytes_by_class[class_idx] += req.bytes;
                link_state.ready.push(op_slot, req.key);
                self.publish_link_metrics(&state.links[link_local_idx]);

                TransferHandle {
                    op_id,
                    subscriber_id: sub_id,
                    joined_existing: false,
                    dst_domain,
                    dst_slot,
                    dst_generation,
                    op_slot,
                    sub_slot,
                    controller: Arc::clone(self),
                    completion,
                    detached: false,
                }
            }
        };
        drop(dropped_leases);
        Ok(handle)
    }

    fn reprice_subscriber(&self, op_slot: usize, sub_slot: usize, new_key: ScheduleKey) {
        let mut state = self.state.lock().expect("coupled set state");
        if let Some(sub) = state.subs[sub_slot].as_mut() {
            sub.key = new_key;
        } else {
            return;
        }
        let Some(op) = state.ops[op_slot].as_ref() else {
            return;
        };
        if op.state != OpState::Queued {
            return;
        }
        let min_key = op
            .subscribers
            .iter()
            .filter_map(|&s| state.subs[s].as_ref().map(|r| r.key))
            .min()
            .unwrap_or(new_key);

        let mut blocking_cleared = false;
        let (link_local_idx, old_key, bytes) = {
            let op = state.ops[op_slot].as_mut().expect("op exists");
            let old = op.effective_key;
            if old == min_key {
                return;
            }
            op.effective_key = min_key;
            (op.link_local_idx, old, op.bytes)
        };
        let cleared_link = state.links[link_local_idx].id;
        let link_state = &mut state.links[link_local_idx];
        if old_key.class != min_key.class {
            link_state.ledger.queued_ops_by_class[old_key.class.index()] -= 1;
            link_state.ledger.queued_bytes_by_class[old_key.class.index()] -= bytes;
            link_state.ledger.queued_ops_by_class[min_key.class.index()] += 1;
            link_state.ledger.queued_bytes_by_class[min_key.class.index()] += bytes;
            if old_key.class == PriorityClass::Blocking
                && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0
            {
                blocking_cleared = true;
            }
        }
        link_state.ready.update_key(op_slot, min_key);
        self.publish_link_metrics(&state.links[link_local_idx]);
        drop(state);
        if blocking_cleared {
            self.notify_blocking_cleared(cleared_link);
        }
    }

    fn detach_subscriber(&self, op_slot: usize, sub_slot: usize) {
        let mut dropped_leases: Vec<BufferLease> = Vec::new();
        let mut cancelled_completion: Option<Arc<SubscriberCompletion>> = None;
        let mut blocking_cleared_link: Option<LinkId> = None;

        {
            let mut state = self.state.lock().expect("coupled set state");
            let removed_sub = state.subs[sub_slot].take();
            state.free_subs.push(sub_slot);

            let Some(op_state) = state.ops[op_slot].as_ref().map(|o| o.state) else {
                return;
            };

            let remaining_subs = {
                let op = state.ops[op_slot].as_mut().expect("op exists");
                op.subscribers.retain(|&s| s != sub_slot);
                op.subscribers.len()
            };

            match op_state {
                OpState::Queued => {
                    if remaining_subs == 0 {
                        // Cancel immediately with zero bus debit; drop leases outside lock.
                        let mut op = state.ops[op_slot].take().expect("op exists");
                        state.free_ops.push(op_slot);
                        if let Some(ck) = op.content_key {
                            if state.join_index.get(&ck) == Some(&op_slot) {
                                state.join_index.remove(&ck);
                            }
                        }
                        let link_state = &mut state.links[op.link_local_idx];
                        link_state.ready.remove(op_slot);
                        let class_idx = op.effective_key.class.index();
                        link_state.ledger.queued_ops_by_class[class_idx] -= 1;
                        link_state.ledger.queued_bytes_by_class[class_idx] -= op.bytes;
                        if op.effective_key.class == PriorityClass::Blocking
                            && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0
                        {
                            blocking_cleared_link = Some(link_state.id);
                        }
                        self.publish_link_metrics(&state.links[op.link_local_idx]);

                        if let Some(src) = op.src_lease.take() {
                            dropped_leases.push(src);
                        }
                        if let Some(dst) = op.dst_lease.take() {
                            dropped_leases.push(dst);
                        }
                        if let Some(sub) = removed_sub {
                            cancelled_completion = Some(sub.completion);
                        }
                    } else {
                        // Recompute effective key among remaining subscribers.
                        let min_key = state.ops[op_slot]
                            .as_ref()
                            .expect("op exists")
                            .subscribers
                            .iter()
                            .filter_map(|&s| state.subs[s].as_ref().map(|r| r.key))
                            .min()
                            .expect("at least one subscriber remains");
                        let (link_local_idx, old_key, bytes) = {
                            let op = state.ops[op_slot].as_mut().expect("op exists");
                            let old = op.effective_key;
                            op.effective_key = min_key;
                            (op.link_local_idx, old, op.bytes)
                        };
                        if old_key != min_key {
                            let link_state = &mut state.links[link_local_idx];
                            if old_key.class != min_key.class {
                                link_state.ledger.queued_ops_by_class[old_key.class.index()] -= 1;
                                link_state.ledger.queued_bytes_by_class[old_key.class.index()] -= bytes;
                                link_state.ledger.queued_ops_by_class[min_key.class.index()] += 1;
                                link_state.ledger.queued_bytes_by_class[min_key.class.index()] += bytes;
                                if old_key.class == PriorityClass::Blocking
                                    && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0
                                {
                                    blocking_cleared_link = Some(link_state.id);
                                }
                            }
                            link_state.ready.update_key(op_slot, min_key);
                            self.publish_link_metrics(&state.links[link_local_idx]);
                        }
                        if let Some(sub) = removed_sub {
                            cancelled_completion = Some(sub.completion);
                        }
                    }
                }
                OpState::Submitting | OpState::Issued => {
                    // Physical op MUST run to completion; backing leases stay pinned
                    // until BOTH hardware completion AND last subscriber detachment.
                    if let Some(sub) = removed_sub {
                        cancelled_completion = Some(sub.completion);
                    }
                }
                OpState::Retired => {
                    if remaining_subs == 0 {
                        // Hardware already retired AND last subscriber just detached ->
                        // now safe to release backing leases outside lock.
                        if let Some(mut op) = state.ops[op_slot].take() {
                            state.free_ops.push(op_slot);
                            if let Some(src) = op.src_lease.take() {
                                dropped_leases.push(src);
                            }
                            if let Some(dst) = op.dst_lease.take() {
                                dropped_leases.push(dst);
                            }
                        }
                    }
                }
                OpState::Quarantined => {
                    // Backing leases are already moved to `quarantined_leases` and
                    // permanently pinned until teardown.
                    if remaining_subs == 0 {
                        state.ops[op_slot].take();
                        state.free_ops.push(op_slot);
                    }
                }
            }
        }

        if let Some(comp) = cancelled_completion {
            comp.set(TransferOutcome::Cancelled);
        }
        drop(dropped_leases);
        if let Some(cleared_link) = blocking_cleared_link {
            self.notify_blocking_cleared(cleared_link);
        }
    }

    /// Poll and reclaim any GPU-fence-bound bus reservations whose
    /// `TimelinePoint` has been reached, invoking every observer callback
    /// strictly OUTSIDE `self.state`'s lock so synchronous callbacks can never
    /// run under reservation locks.
    fn poll_and_reclaim_fence_reservations(&self) -> Result<(), FenceError> {
        if self.active_fence_reservations.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let snapshot: Vec<(FenceReservationId, Arc<dyn TimelineObserver>, TimelinePoint)> = {
            let state = self.state.lock().expect("coupled set state");
            if state.fence_reservations.is_empty() {
                return Ok(());
            }
            state
                .fence_reservations
                .iter()
                .map(|r| (r.id, Arc::clone(&r.observer), r.point))
                .collect()
        };
        // An observer failure cannot establish physical completion. Keep
        // the reservation debited and retry on a later poll. Keep observer
        // references alive until after unlocking: their destructors may
        // re-enter this plane or a device driver.
        let mut result = Ok(());
        let mut reached = std::collections::HashSet::new();
        for (id, observer, point) in &snapshot {
            match observer.is_reached(*point) {
                Ok(true) => { reached.insert(*id); }
                Ok(false) => {}
                Err(error) => result = result.and(Err(error)),
            }
        }
        if reached.is_empty() {
            return result;
        }
        let mut state = self.state.lock().expect("coupled set state");
        let mut idx = 0;
        let mut removed = 0usize;
        while idx < state.fence_reservations.len() {
            if reached.contains(&state.fence_reservations[idx].id) {
                let res = state.fence_reservations.swap_remove_back(idx).expect("valid index");
                removed += 1;
                let bus_local_idx = state.bus_map[&res.bus];
                let bus = &mut state.buses[bus_local_idx];
                bus.ledger.reserved_bps = (bus.ledger.reserved_bps - res.rate_bps).max(0.0);
                bus.ledger.active_reservations -= 1;
                self.publish_bus_metrics(bus);
            } else {
                idx += 1;
            }
        }
        if removed > 0 {
            self.active_fence_reservations
                .fetch_sub(removed, Ordering::Release);
        }
        result
    }

    /// Compute total residual speculative service time (seconds) currently in
    /// flight across this entire `CoupledSet` at `now`.
    fn residual_speculative_service_time_s(state: &CoupledSetState, now: Instant) -> f64 {
        let mut total = 0.0f64;
        for service in &state.in_flight_speculative {
            #[cfg(test)]
            SPEC_OP_VISITS.with(|c| c.set(c.get() + 1));
            let elapsed = now.saturating_duration_since(service.started).as_secs_f64();
            total += (service.duration_s - elapsed).max(0.0);
        }
        total
    }

    /// Cross-role priority on the issuer ledger, or measured joint
    /// contention on a physical graph.
    fn blocking_has_precedence(
        &self,
        state: &CoupledSetState,
        link_state: &LinkState,
        other_state: &LinkState,
    ) -> bool {
        let Some((graph, metrics)) = self.fabric.physical() else {
            // Explicit queue precedence on a process ledger. This says
            // nothing about either link's bandwidth or bus saturation.
            return true;
        };
        let (Admission::Fabric { index, curve }, Admission::Fabric { index: other, curve: other_curve }) =
            (link_state.admission, other_state.admission) else { unreachable!("one admission policy per set") };
        metrics.shared_lanes(index, other).any(|(bus_idx, weight, other_weight)| {
            let bus = &state.buses[state.bus_map[&graph.buses()[bus_idx].id]];
            bus.ledger.reserved_bps + curve.peak_bps * weight + other_curve.peak_bps * other_weight
                >= bus.spec.peak_bps
        })
    }

    /// Include queued demand from every role sharing priority with this link.
    fn coupled_blocking_waiting(&self, state: &CoupledSetState, link_local_idx: usize) -> bool {
        let link_state = &state.links[link_local_idx];
        for other in &state.links {
            if other.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0 {
                continue;
            }
            if other.id == link_state.id {
                return true;
            }
            if self.blocking_has_precedence(state, link_state, other) {
                return true;
            }
        }
        false
    }

    fn bus_remaining_bps(bus_spec: &SharedBusSpec, reserved_bps: f64) -> f64 {
        crate::metrics::bus_remaining_bps_from_rate(bus_spec.peak_bps, reserved_bps)
    }

    fn effective_bps_for_link(&self, state: &CoupledSetState, link_local_idx: usize) -> Option<f64> {
        let Admission::Fabric { index, curve } = state.links[link_local_idx].admission else { return None };
        let (graph, metrics) = self.fabric.physical().expect("measured link");
        let mut cap = curve.peak_bps;
        for (bus_idx, weight) in metrics.required_bus_weights(index) {
            let bus = &state.buses[state.bus_map[&graph.buses()[bus_idx].id]];
            let rem = Self::bus_remaining_bps(&bus.spec, bus.ledger.reserved_bps);
            cap = cap.min(rem / weight);
        }
        Some(cap)
    }

    /// Check the three simultaneous admission invariants for `op_bytes` of `class`
    /// on `link_local_idx`.
    fn can_admit(
        &self,
        state: &CoupledSetState,
        link_local_idx: usize,
        class: PriorityClass,
        op_bytes: u64,
        now: Instant,
    ) -> bool {
        let link_state = &state.links[link_local_idx];
        if class.is_speculative() && self.coupled_blocking_waiting(state, link_local_idx) {
            return false;
        }
        let Admission::Fabric { curve, .. } = link_state.admission else {
            // The issuing queue owns the physical depth and batch window.
            return true;
        };
        let b_eff = self.effective_bps_for_link(state, link_local_idx).expect("physical link");
        if op_bytes > 0 && b_eff == 0.0 {
            return false;
        }
        let in_flight_ops = link_state.ledger.total_in_flight_ops();
        let streaming_forward_progress = class == PriorityClass::Streaming
            && link_state.ledger.in_flight_ops_by_class[PriorityClass::Streaming.index()] == 0;
        if in_flight_ops >= curve.max_in_flight_ops && !streaming_forward_progress {
            return false;
        }
        let in_flight_bytes = link_state.ledger.total_in_flight_bytes();

        if class.is_speculative() {
            // Invariant 2: Knee cap.
            if in_flight_bytes.saturating_add(op_bytes) > curve.knee_bytes && in_flight_bytes > 0 {
                return false;
            }
            // Invariant 3: Residual speculative service-time bound <= tau_hol.
            let op_service_s = if op_bytes == 0 { 0.0 } else { op_bytes as f64 / b_eff };
            let residual_s = Self::residual_speculative_service_time_s(state, now);
            let tau_hol = curve.tau_hol_s(curve.latency_s);
            if residual_s > 0.0 && residual_s + op_service_s > tau_hol {
                return false;
            }
            true
        } else {
            // Blocking / Streaming: admit up to `due_depth_bytes` (or always if
            // idle, or when Streaming exercises its guaranteed forward-progress
            // reclamation credit so demand never starves writeback).
            let due_in_flight = link_state.ledger.due_in_flight_bytes();
            streaming_forward_progress
                || due_in_flight == 0
                || due_in_flight.saturating_add(op_bytes) <= curve.due_depth_bytes
        }
    }

    /// Work-conserving batch claim (`Queued -> Submitting`):
    ///
    /// - Zero artificial wait: if a credit is available and the head op is
    ///   admissible, claims it immediately.
    /// - If the head op is `Blocking`, opportunistically drains additional
    ///   currently-ready `Blocking` ops that are [`BatchCompatibility`]-compatible
    ///   up to `(max_batch_bytes, max_batch_service_time_s)`.
    /// - Atomically debits Link + `CoupledSet` bus credits and releases the lock
    ///   BEFORE the caller invokes any OS/driver call.
    fn claim_next_batch(
        &self,
        link: LinkId,
        owner_filter: Option<OwnerTag>,
        max_batch_bytes: u64,
        max_batch_service_time_s: f64,
        now: Instant,
    ) -> Option<ClaimedBatch> {
        self.refresh_fence_reservations();
        let mut state = self.state.lock().expect("coupled set state");

        let link_local_idx = *state.link_map.get(&link)?;
        let (head_key, head_slot) = match owner_filter {
            None => state.links[link_local_idx].ready.peek()?,
            Some(tag) => {
                // Fast path: heap head belongs to `tag`.
                if let Some((k, s)) = state.links[link_local_idx].ready.peek() {
                    if state.ops[s].as_ref().is_some_and(|op| op.owner == tag) {
                        (k, s)
                    } else {
                        // Scan for lowest-key ready op owned by `tag`.
                        let best = state.links[link_local_idx]
                            .ready
                            .items
                            .iter()
                            .filter(|e| state.ops[e.op_slot].as_ref().is_some_and(|op| op.owner == tag))
                            .min_by_key(|e| e.key)?;
                        (best.key, best.op_slot)
                    }
                } else {
                    return None;
                }
            }
        };
        let head_bytes = state.ops[head_slot].as_ref()?.bytes;
        let head_compat = state.ops[head_slot].as_ref()?.compatibility;

        if !self.can_admit(&state, link_local_idx, head_key.class, head_bytes, now) {
            return None;
        }

        let b_eff = self.effective_bps_for_link(&state, link_local_idx);
        let admission = state.links[link_local_idx].admission;

        let mut claimed_slots: Vec<usize> = Vec::new();
        let mut batch_bytes = 0u64;

        // Remove the chosen head op.
        assert!(state.links[link_local_idx].ready.remove(head_slot));
        claimed_slots.push(head_slot);
        batch_bytes += head_bytes;

        // Work-conserving opportunistic drain for compatible Blocking ops.
        let coalescing_rate = b_eff.filter(|rate| {
            *rate > 0.0 && head_key.class == PriorityClass::Blocking
                && head_compat != BatchCompatibility::Isolated
        });
        if let (Admission::Fabric { curve, .. }, Some(rate)) = (admission, coalescing_rate) {
            let max_ops = curve.max_in_flight_ops;
            while let Some((next_key, next_slot)) = state.links[link_local_idx].ready.peek() {
                if next_key.class != PriorityClass::Blocking {
                    break;
                }
                if let Some(tag) = owner_filter {
                    if state.ops[next_slot].as_ref().is_none_or(|op| op.owner != tag) {
                        break;
                    }
                }
                let (next_bytes, next_compat) = {
                    let op = state.ops[next_slot].as_ref().expect("queued op exists");
                    (op.bytes, op.compatibility)
                };
                if !head_compat.compatible_with(next_compat) {
                    break;
                }
                let projected_bytes = batch_bytes.saturating_add(next_bytes);
                if projected_bytes > max_batch_bytes {
                    break;
                }
                if (projected_bytes as f64) / rate > max_batch_service_time_s {
                    break;
                }
                if state.links[link_local_idx].ledger.total_in_flight_ops() + (claimed_slots.len() as u32)
                    >= max_ops
                {
                    break;
                }
                let (_, popped) = state.links[link_local_idx].ready.pop().expect("peeked");
                claimed_slots.push(popped);
                batch_bytes = projected_bytes;
            }
        }

        // Atomically transition all claimed ops `Queued -> Submitting` and debit
        // Link + CoupledSet SharedBus ledgers.
        state.links[link_local_idx].advance_integrals(now);

        let mut claimed_ops = Vec::with_capacity(claimed_slots.len());
        let mut total_bytes = 0u64;

        for &op_slot in &claimed_slots {
            let (op_id, class, bytes, dst_domain, dst_slot, dst_generation, direct) = {
                let op = state.ops[op_slot].as_mut().expect("claimed op exists");
                let class = op.effective_key.class;
                op.state = OpState::Submitting;
                op.admitted_class = class;
                (
                    op.id,
                    class,
                    op.bytes,
                    op.dst_domain,
                    op.dst_slot,
                    op.dst_generation,
                    op.direct,
                )
            };
            if class.is_speculative() && bytes > 0 {
                if let Some(rate) = b_eff {
                    state.track_in_flight_speculative(op_slot, now, bytes as f64 / rate);
                }
            }

            let link_state = &mut state.links[link_local_idx];
            link_state.ledger.queued_ops_by_class[class.index()] -= 1;
            link_state.ledger.queued_bytes_by_class[class.index()] -= bytes;
            link_state.ledger.submitting_ops += 1;
            link_state.ledger.submitting_bytes += bytes;
            link_state.ledger.in_flight_ops_by_class[class.index()] += 1;
            link_state.ledger.in_flight_bytes_by_class[class.index()] += bytes;

            total_bytes += bytes;
            claimed_ops.push(ClaimedOp {
                op_id,
                bytes,
                class,
                dst_domain,
                dst_slot,
                dst_generation,
                direct,
            });
        }

        // Debit coupled SharedBuses atomically.
        let blocking_cleared = head_key.class == PriorityClass::Blocking
            && state.links[link_local_idx].ledger.queued_ops_by_class
                [PriorityClass::Blocking.index()]
                == 0;
        self.adjust_coupled_buses(&mut state, admission, total_bytes, true);
        self.publish_link_metrics(&state.links[link_local_idx]);

        let batch_id = BatchId(self.next_batch_id.fetch_add(1, Ordering::Relaxed));
        state.batches.insert(
            batch_id,
            BatchRecord {
                link_local_idx,
                op_slots: claimed_slots,
                state: OpState::Submitting,
            },
        );
        drop(state);
        if blocking_cleared {
            self.notify_blocking_cleared(link);
        }

        Some(ClaimedBatch {
            batch_id,
            link,
            ops: claimed_ops,
            total_bytes,
            compatibility: head_compat,
        })
    }

    /// Atomically submit and claim a single `PriorityClass::Blocking` op
    /// directly in `OpState::Submitting` under the `CoupledSet` lock (zero
    /// race with background link issuers). Debits Link + coupled `SharedBus`
    /// ledgers immediately so concurrent speculative work yields; returns
    /// `(TransferHandle, BatchId)` with ZERO locks held.
    fn claim_direct_blocking(
        self: &Arc<Self>,
        link: LinkId,
        bytes: u64,
        direct: bool,
        now: Instant,
    ) -> Option<(TransferHandle, BatchId)> {
        self.refresh_fence_reservations();
        let mut state = self.state.lock().expect("coupled set state");

        let link_local_idx = *state.link_map.get(&link)?;
        let admission = state.links[link_local_idx].admission;
        let dst_domain = self.fabric.destination(link)?;
        let b_eff = self.effective_bps_for_link(&state, link_local_idx);
        if bytes > 0 && b_eff == Some(0.0) {
            return None;
        }

        let op_id = PhysicalOpId(self.next_op_id.fetch_add(1, Ordering::Relaxed));
        let sub_id = SubscriberId(self.next_sub_id.fetch_add(1, Ordering::Relaxed));
        let key = ScheduleKey::blocking(crate::schedule::GlobalUrgency(0), 0, 0, op_id.0);
        let completion = SubscriberCompletion::new();

        let sub_slot = Self::alloc_sub(
            &mut state,
            SubscriberRecord {
                key,
                completion: Arc::clone(&completion),
            },
        );
        let dst_lease = BufferLease::unmanaged(
            dst_domain,
            std::ptr::NonNull::dangling(),
            0,
            0,
            bytes as usize,
            1,
            0,
        );
        let op_slot = Self::alloc_op(
            &mut state,
            PhysicalOpRecord {
                id: op_id,
                owner: OwnerTag(0),
                link_local_idx,
                state: OpState::Submitting,
                effective_key: key,
                admitted_class: PriorityClass::Blocking,
                bytes,
                content_key: None,
                compatibility: BatchCompatibility::Isolated,
                direct,
                src_lease: None,
                dst_lease: Some(dst_lease),
                dst_domain,
                dst_slot: 0,
                dst_generation: 0,
                subscribers: vec![sub_slot],
                hw_retired: false,
                fence: None,
                spec_idx: None,
            },
        );

        let link_state = &mut state.links[link_local_idx];
        link_state.advance_integrals(now);
        link_state.ledger.submitting_ops += 1;
        link_state.ledger.submitting_bytes += bytes;
        link_state.ledger.in_flight_ops_by_class[PriorityClass::Blocking.index()] += 1;
        link_state.ledger.in_flight_bytes_by_class[PriorityClass::Blocking.index()] += bytes;

        self.adjust_coupled_buses(&mut state, admission, bytes, true);
        self.publish_link_metrics(&state.links[link_local_idx]);

        let batch_id = BatchId(self.next_batch_id.fetch_add(1, Ordering::Relaxed));
        state.batches.insert(
            batch_id,
            BatchRecord {
                link_local_idx,
                op_slots: vec![op_slot],
                state: OpState::Submitting,
            },
        );

        let handle = TransferHandle {
            op_id,
            subscriber_id: sub_id,
            joined_existing: false,
            dst_domain,
            dst_slot: 0,
            dst_generation: 0,
            op_slot,
            sub_slot,
            controller: Arc::clone(self),
            completion,
            detached: false,
        };
        Some((handle, batch_id))
    }

    /// O(1), zero-allocation direct link accounting for self-scheduled links
    /// (e.g., `seismic-io` storage read workers): enqueue `count` pieces
    /// totaling `bytes` in `class`.
    fn direct_enqueue(&self, link: LinkId, class: PriorityClass, count: u32, bytes: u64) {
        let mut state = self.state.lock().expect("coupled set state");
        let Some(&link_local_idx) = state.link_map.get(&link) else {
            return;
        };
        let link_state = &mut state.links[link_local_idx];
        link_state.ledger.queued_ops_by_class[class.index()] += count;
        link_state.ledger.queued_bytes_by_class[class.index()] += bytes;
        self.publish_link_metrics(&state.links[link_local_idx]);
    }

    /// O(1) direct reprice of `count` pieces totaling `bytes` from `old_class` to `new_class`.
    fn direct_reprice(
        &self,
        link: LinkId,
        old_class: PriorityClass,
        new_class: PriorityClass,
        count: u32,
        bytes: u64,
    ) {
        if old_class == new_class || count == 0 {
            return;
        }
        let blocking_cleared = {
            let mut state = self.state.lock().expect("coupled set state");
            let Some(&link_local_idx) = state.link_map.get(&link) else {
                return;
            };
            let link_state = &mut state.links[link_local_idx];
            link_state.ledger.queued_ops_by_class[old_class.index()] = link_state
                .ledger
                .queued_ops_by_class[old_class.index()]
                .saturating_sub(count);
            link_state.ledger.queued_bytes_by_class[old_class.index()] = link_state
                .ledger
                .queued_bytes_by_class[old_class.index()]
                .saturating_sub(bytes);
            link_state.ledger.queued_ops_by_class[new_class.index()] += count;
            link_state.ledger.queued_bytes_by_class[new_class.index()] += bytes;
            let cleared = old_class == PriorityClass::Blocking
                && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0;
            self.publish_link_metrics(&state.links[link_local_idx]);
            cleared
        };
        if blocking_cleared {
            self.notify_blocking_cleared(link);
        }
    }

    /// O(1) direct cancel of `count` queued pieces totaling `bytes` in `class`.
    fn direct_cancel(&self, link: LinkId, class: PriorityClass, count: u32, bytes: u64) {
        if count == 0 {
            return;
        }
        let blocking_cleared = {
            let mut state = self.state.lock().expect("coupled set state");
            let Some(&link_local_idx) = state.link_map.get(&link) else {
                return;
            };
            let link_state = &mut state.links[link_local_idx];
            link_state.ledger.queued_ops_by_class[class.index()] = link_state
                .ledger
                .queued_ops_by_class[class.index()]
                .saturating_sub(count);
            link_state.ledger.queued_bytes_by_class[class.index()] = link_state
                .ledger
                .queued_bytes_by_class[class.index()]
                .saturating_sub(bytes);
            let cleared = class == PriorityClass::Blocking
                && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0;
            self.publish_link_metrics(&state.links[link_local_idx]);
            cleared
        };
        if blocking_cleared {
            self.notify_blocking_cleared(link);
        }
    }

    /// O(1) direct transition of one queued piece (`bytes`, `class`) to in-flight,
    /// debiting Link + coupled `SharedBus` ledgers in a single lock acquisition.
    fn direct_begin(&self, link: LinkId, class: PriorityClass, bytes: u64, now: Instant) {
        let blocking_cleared = {
            let mut state = self.state.lock().expect("coupled set state");
            let Some(&link_local_idx) = state.link_map.get(&link) else {
                return;
            };
            let admission = state.links[link_local_idx].admission;
            let link_state = &mut state.links[link_local_idx];
            link_state.advance_integrals(now);
            link_state.ledger.queued_ops_by_class[class.index()] = link_state
                .ledger
                .queued_ops_by_class[class.index()]
                .saturating_sub(1);
            link_state.ledger.queued_bytes_by_class[class.index()] = link_state
                .ledger
                .queued_bytes_by_class[class.index()]
                .saturating_sub(bytes);
            link_state.ledger.in_flight_ops_by_class[class.index()] += 1;
            link_state.ledger.in_flight_bytes_by_class[class.index()] += bytes;
            let cleared = class == PriorityClass::Blocking
                && link_state.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0;
            self.adjust_coupled_buses(&mut state, admission, bytes, true);
            self.publish_link_metrics(&state.links[link_local_idx]);
            cleared
        };
        if blocking_cleared {
            self.notify_blocking_cleared(link);
        }
    }

    /// O(1) direct retirement of one in-flight piece (`bytes`, `class`), crediting
    /// Link + coupled `SharedBus` ledgers in a single lock acquisition.
    fn direct_complete(
        &self,
        link: LinkId,
        class: PriorityClass,
        bytes: u64,
        direct: bool,
        now: Instant,
    ) {
        let mut state = self.state.lock().expect("coupled set state");
        let Some(&link_local_idx) = state.link_map.get(&link) else {
            return;
        };
        let admission = state.links[link_local_idx].admission;
        let link_state = &mut state.links[link_local_idx];
        link_state.advance_integrals(now);
        link_state.ledger.in_flight_ops_by_class[class.index()] = link_state
            .ledger
            .in_flight_ops_by_class[class.index()]
            .saturating_sub(1);
        link_state.ledger.in_flight_bytes_by_class[class.index()] = link_state
            .ledger
            .in_flight_bytes_by_class[class.index()]
            .saturating_sub(bytes);
        link_state.ledger.completed_ops_by_class[class.index()] += 1;
        link_state.ledger.completed_bytes_by_class[class.index()] += bytes;
        if direct {
            link_state.ledger.direct_bytes += bytes;
        } else {
            link_state.ledger.bounced_bytes += bytes;
        }
        self.adjust_coupled_buses(&mut state, admission, bytes, false);
        self.publish_link_metrics(&state.links[link_local_idx]);
    }

    /// Whether another role or another link on a saturated `SharedBusId`
    /// with `link` has a `PriorityClass::Blocking` op queued (cross-link preemption).
    fn has_other_coupled_blocking_waiting(&self, link: LinkId) -> bool {
        let state = self.state.lock().expect("coupled set state");
        let Some(&link_local_idx) = state.link_map.get(&link) else {
            return false;
        };
        let link_state = &state.links[link_local_idx];
        for other in &state.links {
            if other.id == link_state.id {
                continue;
            }
            if other.ledger.queued_ops_by_class[PriorityClass::Blocking.index()] == 0 {
                continue;
            }
            if self.blocking_has_precedence(&state, link_state, other) {
                return true;
            }
        }
        false
    }

    /// `Submitting -> Issued` after driver/OS accepts the batch and records its fence.
    fn confirm_issued(&self, batch_id: BatchId, fence: Option<TimelinePoint>) {
        let mut state = self.state.lock().expect("coupled set state");
        let Some(batch) = state.batches.get_mut(&batch_id) else {
            panic!("confirm_issued on unknown batch {batch_id:?}");
        };
        assert_eq!(
            batch.state,
            OpState::Submitting,
            "confirm_issued requires Submitting state, got {:?}",
            batch.state
        );
        batch.state = OpState::Issued;
        let link_local_idx = batch.link_local_idx;
        let op_slots = batch.op_slots.clone();
        for op_slot in op_slots {
            let bytes = {
                let op = state.ops[op_slot].as_mut().expect("batch op exists");
                op.state = OpState::Issued;
                op.fence = fence;
                op.bytes
            };
            let link_state = &mut state.links[link_local_idx];
            link_state.ledger.submitting_ops -= 1;
            link_state.ledger.submitting_bytes -= bytes;
        }
    }

    /// `Submitting -> Queued` on transient driver backpressure (credits rolled back).
    fn rollback_transient(&self, batch_id: BatchId, now: Instant) {
        let mut dropped_leases = Vec::new();
        {
            let mut state = self.state.lock().expect("coupled set state");
            let batch = state
                .batches
                .remove(&batch_id)
                .expect("rollback_transient on unknown batch");
            assert_eq!(batch.state, OpState::Submitting);

            let link_local_idx = batch.link_local_idx;
            let admission = state.links[link_local_idx].admission;
            state.links[link_local_idx].advance_integrals(now);

            let mut total_bytes = 0u64;
            for op_slot in batch.op_slots {
                state.untrack_in_flight_speculative(op_slot);
                let (class, bytes, no_subs) = {
                    let op = state.ops[op_slot].as_ref().expect("batch op exists");
                    (op.admitted_class, op.bytes, op.subscribers.is_empty())
                };
                total_bytes += bytes;

                let link_state = &mut state.links[link_local_idx];
                link_state.ledger.submitting_ops -= 1;
                link_state.ledger.submitting_bytes -= bytes;
                link_state.ledger.in_flight_ops_by_class[class.index()] -= 1;
                link_state.ledger.in_flight_bytes_by_class[class.index()] -= bytes;

                if no_subs {
                    // All subscribers detached while Submitting -> retire as cancelled now.
                    let mut op = state.ops[op_slot].take().expect("op exists");
                    state.free_ops.push(op_slot);
                    if let Some(ck) = op.content_key {
                        if state.join_index.get(&ck) == Some(&op_slot) {
                            state.join_index.remove(&ck);
                        }
                    }
                    if let Some(src) = op.src_lease.take() {
                        dropped_leases.push(src);
                    }
                    if let Some(dst) = op.dst_lease.take() {
                        dropped_leases.push(dst);
                    }
                } else {
                    let key = {
                        let op = state.ops[op_slot].as_mut().expect("batch op exists");
                        op.state = OpState::Queued;
                        op.effective_key
                    };
                    let link_state = &mut state.links[link_local_idx];
                    link_state.ledger.queued_ops_by_class[key.class.index()] += 1;
                    link_state.ledger.queued_bytes_by_class[key.class.index()] += bytes;
                    link_state.ready.push(op_slot, key);
                }
            }

            self.adjust_coupled_buses(&mut state, admission, total_bytes, false);
            self.publish_link_metrics(&state.links[link_local_idx]);
        }
        drop(dropped_leases);
    }

    /// `Submitting -> Retired` on definite pre-issue refusal: credits & pins
    /// rolled back, callers notified `RefusedBeforeIssue`, leases dropped outside lock.
    fn refuse_before_issue(&self, batch_id: BatchId, reason: String, now: Instant) {
        let mut dropped_leases = Vec::new();
        let mut notify = Vec::new();
        {
            let mut state = self.state.lock().expect("coupled set state");
            let batch = state
                .batches
                .remove(&batch_id)
                .expect("refuse_before_issue on unknown batch");
            assert_eq!(batch.state, OpState::Submitting);

            let link_local_idx = batch.link_local_idx;
            let admission = state.links[link_local_idx].admission;
            state.links[link_local_idx].advance_integrals(now);

            let mut total_bytes = 0u64;
            for op_slot in batch.op_slots {
                state.untrack_in_flight_speculative(op_slot);
                let mut op = state.ops[op_slot].take().expect("batch op exists");
                state.free_ops.push(op_slot);
                let class = op.admitted_class;
                total_bytes += op.bytes;

                if let Some(ck) = op.content_key {
                    if state.join_index.get(&ck) == Some(&op_slot) {
                        state.join_index.remove(&ck);
                    }
                }

                let link_state = &mut state.links[link_local_idx];
                link_state.ledger.submitting_ops -= 1;
                link_state.ledger.submitting_bytes -= op.bytes;
                link_state.ledger.in_flight_ops_by_class[class.index()] -= 1;
                link_state.ledger.in_flight_bytes_by_class[class.index()] -= op.bytes;

                for &sub_slot in &op.subscribers {
                    if let Some(sub) = state.subs[sub_slot].as_ref() {
                        notify.push(Arc::clone(&sub.completion));
                    }
                }
                if let Some(src) = op.src_lease.take() {
                    dropped_leases.push(src);
                }
                if let Some(dst) = op.dst_lease.take() {
                    dropped_leases.push(dst);
                }
            }

            self.adjust_coupled_buses(&mut state, admission, total_bytes, false);
            self.publish_link_metrics(&state.links[link_local_idx]);
        }

        let outcome = TransferOutcome::RefusedBeforeIssue(reason);
        for comp in notify {
            comp.set(outcome.clone());
        }
        drop(dropped_leases);
    }

    /// `Submitting | Issued -> Quarantined` on ambiguous/partial driver failure
    /// or device fault. Backing [`BufferLease`]s are quarantined and retained
    /// permanently until [`CoupledSetController::teardown_quarantined`].
    fn quarantine_batch(&self, batch_id: BatchId, reason: String, now: Instant) {
        let mut notify = Vec::new();
        let mut quarantine_callbacks = Vec::new();
        {
            let mut state = self.state.lock().expect("coupled set state");
            let batch = state
                .batches
                .remove(&batch_id)
                .expect("quarantine_batch on unknown batch");
            assert!(
                matches!(batch.state, OpState::Submitting | OpState::Issued),
                "quarantine_batch requires Submitting or Issued, got {:?}",
                batch.state
            );
            let was_submitting = batch.state == OpState::Submitting;
            let link_local_idx = batch.link_local_idx;
            let admission = state.links[link_local_idx].admission;
            state.links[link_local_idx].advance_integrals(now);

            let mut total_bytes = 0u64;
            for op_slot in batch.op_slots {
                state.untrack_in_flight_speculative(op_slot);
                let (op_owner, ck, class, bytes, src_lease, dst_lease, sub_slots, no_subs) = {
                    let op = state.ops[op_slot].as_mut().expect("batch op exists");
                    op.state = OpState::Quarantined;
                    let src = op.src_lease.take();
                    let dst = op.dst_lease.take();
                    (
                        op.owner,
                        op.content_key,
                        op.admitted_class,
                        op.bytes,
                        src,
                        dst,
                        op.subscribers.clone(),
                        op.subscribers.is_empty(),
                    )
                };
                total_bytes += bytes;

                if let Some(ck) = ck {
                    if state.join_index.get(&ck) == Some(&op_slot) {
                        state.join_index.remove(&ck);
                    }
                }
                if let Some(mut src) = src_lease {
                    if let Some(cb) = src.mark_quarantined_deferred() {
                        quarantine_callbacks.push(cb);
                    }
                    state.quarantined_leases.push((op_owner, src));
                }
                if let Some(mut dst) = dst_lease {
                    if let Some(cb) = dst.mark_quarantined_deferred() {
                        quarantine_callbacks.push(cb);
                    }
                    state.quarantined_leases.push((op_owner, dst));
                }
                for sub_slot in sub_slots {
                    if let Some(sub) = state.subs[sub_slot].as_ref() {
                        notify.push(Arc::clone(&sub.completion));
                    }
                }
                if no_subs {
                    state.ops[op_slot].take();
                    state.free_ops.push(op_slot);
                }

                let link_state = &mut state.links[link_local_idx];
                if was_submitting {
                    link_state.ledger.submitting_ops -= 1;
                    link_state.ledger.submitting_bytes -= bytes;
                }
                link_state.ledger.in_flight_ops_by_class[class.index()] -= 1;
                link_state.ledger.in_flight_bytes_by_class[class.index()] -= bytes;
                link_state.ledger.quarantined_ops += 1;
            }

            self.adjust_coupled_buses(&mut state, admission, total_bytes, false);
            self.publish_link_metrics(&state.links[link_local_idx]);
        }

        for (pool, slot, gen) in quarantine_callbacks {
            pool.quarantine_slot(slot, gen);
        }
        let outcome = TransferOutcome::Quarantined(reason);
        for comp in notify {
            comp.set(outcome.clone());
        }
    }

    /// `Issued -> Retired` on hardware/OS completion: releases Link + `CoupledSet`
    /// credits atomically, updates exact ledger & seqlock metrics, notifies
    /// subscribers `Completed`, and drops leases outside locks ONLY for ops
    /// whose last subscriber has also detached.
    fn retire_issued(&self, batch_id: BatchId, now: Instant) {
        let mut dropped_leases = Vec::new();
        let mut notify: Vec<(Arc<SubscriberCompletion>, Option<TimelinePoint>)> = Vec::new();

        {
            let mut state = self.state.lock().expect("coupled set state");
            let batch = state
                .batches
                .remove(&batch_id)
                .expect("retire_issued on unknown batch");
            assert_eq!(batch.state, OpState::Issued, "retire_issued requires Issued state");

            let link_local_idx = batch.link_local_idx;
            let admission = state.links[link_local_idx].admission;
            state.links[link_local_idx].advance_integrals(now);

            let mut total_bytes = 0u64;
            for op_slot in batch.op_slots {
                state.untrack_in_flight_speculative(op_slot);
                let (ck, class, bytes, direct, fence, sub_slots, no_subs) = {
                    let op = state.ops[op_slot].as_mut().expect("batch op exists");
                    op.state = OpState::Retired;
                    op.hw_retired = true;
                    (
                        op.content_key,
                        op.admitted_class,
                        op.bytes,
                        op.direct,
                        op.fence,
                        op.subscribers.clone(),
                        op.subscribers.is_empty(),
                    )
                };
                total_bytes += bytes;

                if let Some(ck) = ck {
                    if state.join_index.get(&ck) == Some(&op_slot) {
                        state.join_index.remove(&ck);
                    }
                }
                for sub_slot in sub_slots {
                    if let Some(sub) = state.subs[sub_slot].as_ref() {
                        notify.push((Arc::clone(&sub.completion), fence));
                    }
                }

                let link_state = &mut state.links[link_local_idx];
                link_state.ledger.in_flight_ops_by_class[class.index()] -= 1;
                link_state.ledger.in_flight_bytes_by_class[class.index()] -= bytes;
                link_state.ledger.completed_ops_by_class[class.index()] += 1;
                link_state.ledger.completed_bytes_by_class[class.index()] += bytes;
                if direct {
                    link_state.ledger.direct_bytes += bytes;
                } else {
                    link_state.ledger.bounced_bytes += bytes;
                }

                if no_subs {
                    // All subscribers already detached while in flight -> safe to drop leases now.
                    if let Some(mut op) = state.ops[op_slot].take() {
                        state.free_ops.push(op_slot);
                        if let Some(src) = op.src_lease.take() {
                            dropped_leases.push(src);
                        }
                        if let Some(dst) = op.dst_lease.take() {
                            dropped_leases.push(dst);
                        }
                    }
                }
            }

            self.adjust_coupled_buses(&mut state, admission, total_bytes, false);
            self.publish_link_metrics(&state.links[link_local_idx]);
        }

        for (comp, fence) in notify {
            comp.set(TransferOutcome::Completed { fence });
        }
        drop(dropped_leases);
    }

    /// Release all quarantined leases on explicit full-plane teardown.
    /// Per-owner or per-device teardown MUST use
    /// [`Self::teardown_quarantined_for_pool`] or
    /// [`Self::teardown_quarantined_for_domain`] so unrelated owners'
    /// quarantined backing remains pinned.
    fn teardown_quarantined(&self) -> usize {
        let leases = {
            let mut state = self.state.lock().expect("coupled set state");
            std::mem::take(&mut state.quarantined_leases)
        };
        let count = leases.len();
        for (_, lease) in leases {
            lease.release_on_teardown();
        }
        count
    }

    /// Release ONLY quarantined leases owned by `pool` (`Arc::ptr_eq`), leaving
    /// all other owners' quarantined leases pinned.
    fn teardown_quarantined_for_pool(&self, pool: &Arc<dyn crate::lease::LeasePool>) -> usize {
        let released = {
            let mut state = self.state.lock().expect("coupled set state");
            let mut keep = Vec::with_capacity(state.quarantined_leases.len());
            let mut take = Vec::new();
            for (tag, lease) in state.quarantined_leases.drain(..) {
                if lease.belongs_to_pool(pool) {
                    take.push(lease);
                } else {
                    keep.push((tag, lease));
                }
            }
            state.quarantined_leases = keep;
            take
        };
        let count = released.len();
        for lease in released {
            lease.release_on_teardown();
        }
        count
    }

    /// Release ONLY quarantined leases in `domain`, leaving quarantined leases
    /// in other devices/domains pinned.
    fn teardown_quarantined_for_domain(&self, domain: DomainId) -> usize {
        let released = {
            let mut state = self.state.lock().expect("coupled set state");
            let mut keep = Vec::with_capacity(state.quarantined_leases.len());
            let mut take = Vec::new();
            for (tag, lease) in state.quarantined_leases.drain(..) {
                if lease.domain == domain {
                    take.push(lease);
                } else {
                    keep.push((tag, lease));
                }
            }
            state.quarantined_leases = keep;
            take
        };
        let count = released.len();
        for lease in released {
            lease.release_on_teardown();
        }
        count
    }

    /// Release quarantined leases belonging strictly to `owner` on owner-scoped
    /// teardown without disturbing other active owners.
    fn teardown_quarantined_for_owner(&self, owner: OwnerTag) -> usize {
        let released: Vec<BufferLease> = {
            let mut state = self.state.lock().expect("coupled set state");
            let mut kept = Vec::with_capacity(state.quarantined_leases.len());
            let mut mine = Vec::new();
            for (tag, lease) in state.quarantined_leases.drain(..) {
                if tag == owner {
                    mine.push(lease);
                } else {
                    kept.push((tag, lease));
                }
            }
            state.quarantined_leases = kept;
            mine
        };
        let count = released.len();
        for lease in released {
            lease.release_on_teardown();
        }
        count
    }

    fn link_headroom(&self, link: LinkId) -> Option<LinkHeadroom> {
        self.refresh_fence_reservations();
        let state = self.state.lock().expect("coupled set state");
        let link_local_idx = *state.link_map.get(&link)?;
        let effective_bps = self.effective_bps_for_link(&state, link_local_idx)?;
        let coupled_blocking_waiting = self.coupled_blocking_waiting(&state, link_local_idx);
        let link_state = &state.links[link_local_idx];
        let in_flight_ops = link_state.ledger.total_in_flight_ops();
        let Admission::Fabric { curve, .. } = link_state.admission else { return None };
        let available_ops = curve.max_in_flight_ops.saturating_sub(in_flight_ops);
        let blocking_idx = PriorityClass::Blocking.index();
        let streaming_idx = PriorityClass::Streaming.index();
        let demand_ops = link_state.ledger.in_flight_ops_by_class[blocking_idx]
            .saturating_add(link_state.ledger.queued_ops_by_class[blocking_idx]);
        let demand_bytes = link_state.ledger.in_flight_bytes_by_class[blocking_idx]
            .saturating_add(link_state.ledger.queued_bytes_by_class[blocking_idx]);
        let available_bytes = curve
            .knee_bytes
            .saturating_sub(link_state.ledger.total_in_flight_bytes());
        let forward_progress_credit = link_state.ledger.in_flight_ops_by_class[streaming_idx] == 0;
        Some(LinkHeadroom {
            link,
            available_ops,
            in_flight_ops,
            demand_ops,
            available_bytes,
            demand_bytes,
            effective_bps,
            coupled_blocking_waiting,
            forward_progress_credit,
        })
    }

    fn active_demand_phase(&self, link: LinkId) -> Option<ActiveDemandPhase> {
        let state = self.state.lock().expect("coupled set state");
        let link_local_idx = *state.link_map.get(&link)?;
        state.links[link_local_idx].demand_phase
    }

    fn has_demand_claim(&self, link: LinkId) -> bool {
        let state = self.state.lock().expect("coupled set state");
        state
            .link_map
            .get(&link)
            .is_some_and(|&idx| state.links[idx].demand_claims > 0)
    }

    fn enter_demand_claim(self: &Arc<Self>, link: LinkId) -> DemandClaimGuard {
        let mut state = self.state.lock().expect("coupled set state");
        let active = if let Some(&idx) = state.link_map.get(&link) {
            state.links[idx].demand_claims = state.links[idx].demand_claims.saturating_add(1);
            true
        } else {
            false
        };
        DemandClaimGuard {
            set: active.then(|| Arc::clone(self)),
            link,
        }
    }

    fn exit_demand_claim(&self, link: LinkId) {
        let mut state = self.state.lock().expect("coupled set state");
        if let Some(&idx) = state.link_map.get(&link) {
            state.links[idx].demand_claims = state.links[idx].demand_claims.saturating_sub(1);
        }
    }

    fn enter_demand_phase(
        self: &Arc<Self>,
        link: LinkId,
        step: u64,
        layer: usize,
        pending_bytes: u64,
        pause_claim_link: Option<LinkId>,
    ) -> DemandPhaseGuard {
        let mut state = self.state.lock().expect("coupled set state");
        let mut prev_phase = None;
        let mut active = false;
        if let Some(&idx) = state.link_map.get(&link) {
            prev_phase = state.links[idx].demand_phase.replace(ActiveDemandPhase {
                link,
                step,
                layer,
                pending_bytes,
            });
            active = true;
        }
        let paused_claim = pause_claim_link.and_then(|claim_link| {
            let &idx = state.link_map.get(&claim_link)?;
            if state.links[idx].demand_claims > 0 {
                state.links[idx].demand_claims -= 1;
                Some(claim_link)
            } else {
                None
            }
        });
        DemandPhaseGuard {
            set: (active || paused_claim.is_some()).then(|| Arc::clone(self)),
            link,
            prev_phase,
            paused_claim,
        }
    }

    fn exit_demand_phase(
        &self,
        link: LinkId,
        prev_phase: Option<ActiveDemandPhase>,
        paused_claim: Option<LinkId>,
    ) {
        let mut state = self.state.lock().expect("coupled set state");
        if let Some(&idx) = state.link_map.get(&link) {
            state.links[idx].demand_phase = prev_phase;
        }
        if let Some(claim_link) = paused_claim {
            if let Some(&idx) = state.link_map.get(&claim_link) {
                state.links[idx].demand_claims = state.links[idx].demand_claims.saturating_add(1);
            }
        }
    }

    fn quarantined_lease_count(&self) -> usize {
        self.state
            .lock()
            .expect("coupled set state")
            .quarantined_leases
            .len()
    }

    fn reserve_bus_scoped(self: &Arc<Self>, bus: SharedBusId, rate_bps: f64) -> BusReservation {
        {
            let mut state = self.state.lock().expect("coupled set state");
            let bus_local_idx = *state
                .bus_map
                .get(&bus)
                .expect("bus belongs to this coupled set");
            let bus_state = &mut state.buses[bus_local_idx];
            bus_state.ledger.reserved_bps += rate_bps;
            bus_state.ledger.active_reservations += 1;
            self.publish_bus_metrics(bus_state);
        }
        let controller = Arc::clone(self);
        BusReservation::host_scoped(
            bus,
            rate_bps,
            Box::new(move || {
                let mut state = controller.state.lock().expect("coupled set state");
                if let Some(&bus_local_idx) = state.bus_map.get(&bus) {
                    let bus_state = &mut state.buses[bus_local_idx];
                    bus_state.ledger.reserved_bps =
                        (bus_state.ledger.reserved_bps - rate_bps).max(0.0);
                    bus_state.ledger.active_reservations =
                        bus_state.ledger.active_reservations.saturating_sub(1);
                    controller.publish_bus_metrics(bus_state);
                }
            }),
        )
    }

    fn reserve_bus_until_fence(
        &self,
        bus: SharedBusId,
        rate_bps: f64,
        point: TimelinePoint,
        observer: Arc<dyn TimelineObserver>,
    ) -> FenceReservationId {
        let id = FenceReservationId(self.next_res_id.fetch_add(1, Ordering::Relaxed));
        let mut state = self.state.lock().expect("coupled set state");
        let bus_local_idx = *state
            .bus_map
            .get(&bus)
            .expect("bus belongs to this coupled set");
        let bus_state = &mut state.buses[bus_local_idx];
        bus_state.ledger.reserved_bps += rate_bps;
        bus_state.ledger.active_reservations += 1;
        self.publish_bus_metrics(bus_state);

        state.fence_reservations.push_back(FenceBusReservation {
            id,
            bus,
            rate_bps,
            point,
            observer,
        });
        self.active_fence_reservations.fetch_add(1, Ordering::Release);
        id
    }

    /// Admission and headroom remain valid with unresolved reservations
    /// charged. Explicit polling also returns the observation error.
    fn refresh_fence_reservations(&self) {
        if let Err(error) = self.poll_and_reclaim_fence_reservations() {
            tracing::error!(%error, "retaining bus reservation after failed fence observation");
        }
    }

    fn link_ledger(&self, link: LinkId) -> Option<LinkLedger> {
        let state = self.state.lock().expect("coupled set state");
        let &idx = state.link_map.get(&link)?;
        Some(state.links[idx].ledger.clone())
    }

    fn bus_ledger(&self, bus: SharedBusId) -> Option<BusLedger> {
        let state = self.state.lock().expect("coupled set state");
        let &idx = state.bus_map.get(&bus)?;
        Some(state.buses[idx].ledger.clone())
    }

    fn adjust_coupled_buses(
        &self,
        state: &mut CoupledSetState,
        admission: Admission,
        bytes: u64,
        debit: bool,
    ) {
        let Admission::Fabric { index, .. } = admission else { return };
        let couplings = &self.fabric.physical().expect("measured link").0.links()[index].couplings;
        for coupling in couplings {
            let weighted = ((bytes as f64) * (coupling.weight as f64)).round() as u64;
            if let Some(&bus_local_idx) = state.bus_map.get(&coupling.bus) {
                let bus = &mut state.buses[bus_local_idx];
                if debit {
                    bus.ledger.in_flight_weighted_bytes =
                        bus.ledger.in_flight_weighted_bytes.saturating_add(weighted);
                } else {
                    bus.ledger.in_flight_weighted_bytes =
                        bus.ledger.in_flight_weighted_bytes.saturating_sub(weighted);
                }
                self.publish_bus_metrics(bus);
            }
        }
    }

    fn update_link_curve(&self, link: LinkId, curve: LinkCurve) -> Result<(), FabricError> {
        validate_curve(link, &curve)?;
        let mut state = self.state.lock().expect("coupled set state");
        let Some(&link_local_idx) = state.link_map.get(&link) else {
            return Err(FabricError::InvalidLinkCurve {
                link,
                reason: "unknown link",
            });
        };
        let Admission::Fabric {index, curve: live} = &mut state.links[link_local_idx].admission else {
            return Err(FabricError::InvalidLinkCurve { link, reason: "issuer owns calibration" });
        };
        *live = curve;
        self.fabric.physical().expect("measured link").1.publish_link_curve(*index, &curve);
        self.publish_link_metrics(&state.links[link_local_idx]);
        Ok(())
    }

    fn update_bus_spec(
        &self,
        bus: SharedBusId,
        peak_bps: f64,
        uncertainty_rel: f64,
    ) -> Result<(), FabricError> {
        validate_bus_spec(bus, peak_bps, uncertainty_rel)?;
        let mut state = self.state.lock().expect("coupled set state");
        let Some(&bus_local_idx) = state.bus_map.get(&bus) else {
            return Err(FabricError::InvalidBusSpec {
                bus,
                reason: "unknown bus",
            });
        };
        let fabric_idx = state.buses[bus_local_idx].fabric_idx;
        let updated = SharedBusSpec {
            id: bus,
            peak_bps,
            uncertainty_rel,
        };
        state.buses[bus_local_idx].spec = updated;
        self.fabric.physical().expect("measured bus").1.publish_bus_spec(fabric_idx, &updated);
        self.publish_bus_metrics(&state.buses[bus_local_idx]);
        Ok(())
    }

    fn link_curve(&self, link: LinkId) -> Option<LinkCurve> {
        let state = self.state.lock().expect("coupled set state");
        let &idx = state.link_map.get(&link)?;
        match state.links[idx].admission { Admission::Issuer => None, Admission::Fabric { curve, .. } => Some(curve) }
    }

    fn bus_spec(&self, bus: SharedBusId) -> Option<SharedBusSpec> {
        let state = self.state.lock().expect("coupled set state");
        let &idx = state.bus_map.get(&bus)?;
        Some(state.buses[idx].spec)
    }

    fn publish_link_metrics(&self, link_state: &LinkState) {
        let Admission::Fabric {index, ..} = link_state.admission else { return };
        self.fabric.physical().expect("measured link").1.publish_link(
            index,
            LinkMetrics {
                in_flight_bytes: link_state.ledger.total_in_flight_bytes(),
                queued_blocking_ops: link_state.ledger.queued_ops_by_class
                    [PriorityClass::Blocking.index()],
                in_flight_ops: link_state.ledger.total_in_flight_ops(),
            },
        );
    }

    fn publish_bus_metrics(&self, bus_state: &BusState) {
        let util = (bus_state.ledger.reserved_bps / bus_state.spec.peak_bps).clamp(0.0, 2.0);
        self.fabric.physical().expect("measured bus").1.publish_bus(
            bus_state.fabric_idx,
            BusMetrics {
                utilization: util,
                reserved_bps: bus_state.ledger.reserved_bps,
                in_flight_weighted_bytes: bus_state.ledger.in_flight_weighted_bytes,
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Top-level IoPlane façade
// ---------------------------------------------------------------------------

/// Process roles can coexist across volumes, NUMA nodes and devices. Only
/// a physical graph can assign bus weights and simultaneous capacities.
enum Network {
    Issuers,
    Measured { graph: Fabric, metrics: FabricMetricsStore },
}

impl Network {
    fn physical(&self) -> Option<(&Fabric, &FabricMetricsStore)> {
        match self {
            Self::Issuers => None,
            Self::Measured { graph, metrics } => Some((graph, metrics)),
        }
    }

    fn coupled_set_of_link(&self, link: LinkId) -> Option<CoupledSetId> {
        match self {
            Self::Issuers => self.destination(link).map(|_| CoupledSetId(0)),
            Self::Measured {graph,..} => graph.coupled_set_of_link(link),
        }
    }
    fn coupled_set_of_bus(&self, bus: SharedBusId) -> Option<CoupledSetId> {
        self.physical()?.0.coupled_set_of_bus(bus)
    }
    fn destination(&self, link: LinkId) -> Option<DomainId> {
        match self {
            Self::Issuers => match link {
                LINK_COPY_H2D => Some(DOMAIN_DEVICE_VRAM),
                LINK_COPY_D2H | LINK_STORAGE_NVME => Some(DOMAIN_HOST_RAM),
                _ => None,
            },
            Self::Measured {graph,..} => graph.link(link).map(|spec| spec.dst),
        }
    }
}

/// Top-level `seismic-io` v2 unified data-movement and contention plane.
pub struct IoPlane {
    fabric: Arc<Network>,
    sets: Vec<Arc<CoupledSetController>>,
    batch_to_set: Mutex<HashMap<BatchId, usize>>,
}

impl IoPlane {
    /// Relative dispersion of a valid measured service rate.
    pub fn uncertainty_from_spread(spread_bps: f64, rate_bps: f64) -> f64 {
        assert!(rate_bps.is_finite() && rate_bps > 0.0, "a measured rate must be positive");
        let ratio = spread_bps / rate_bps;
        assert!(ratio.is_finite() && spread_bps >= 0.0, "invalid measurement dispersion");
        ratio
    }

    /// Explicit discrete machine used in physical admission tests.
    #[cfg(test)]
    pub(crate) fn test_fabric() -> Fabric {
        let copy_curve = LinkCurve {
            latency_s: 5.1e-6,
            peak_bps: 25e9,
            knee_bytes: 8 * 1024 * 1024,
            due_depth_bytes: 64 * 1024 * 1024,
            max_in_flight_ops: 8,
            alignment_bytes: 256,
            uncertainty_rel: 0.05,
        };
        let storage_curve = LinkCurve {
            latency_s: 200e-6,
            peak_bps: 6e9,
            knee_bytes: 8 * 1024 * 1024,
            due_depth_bytes: 64 * 1024 * 1024,
            max_in_flight_ops: 32,
            alignment_bytes: 4096,
            uncertainty_rel: 0.05,
        };
        Fabric::build(FabricSpec {
            revision: 1,
            buses: vec![
                SharedBusSpec {
                    id: BUS_HOST_DDR,
                    peak_bps: 60e9,
                    uncertainty_rel: 0.05,
                },
                SharedBusSpec {
                    id: BUS_PCIE_ROOT,
                    peak_bps: 32e9,
                    uncertainty_rel: 0.05,
                },
                SharedBusSpec {
                    id: BUS_UNIFIED_FABRIC,
                    peak_bps: 250e9,
                    uncertainty_rel: 0.05,
                },
            ],
            links: vec![
                LinkSpec {
                    id: LINK_COPY_H2D,
                    kind: LinkKind::CopyEngineH2D,
                    src: DOMAIN_HOST_RAM,
                    dst: DOMAIN_DEVICE_VRAM,
                    curve: copy_curve,
                    couplings: vec![
                        BusCoupling {
                            bus: BUS_HOST_DDR,
                            direction: BusDirection::Read,
                            weight: 1.0,
                        },
                        BusCoupling {
                            bus: BUS_PCIE_ROOT,
                            direction: BusDirection::FullDuplexH2D,
                            weight: 1.0,
                        },
                    ],
                },
                LinkSpec {
                    id: LINK_COPY_D2H,
                    kind: LinkKind::CopyEngineD2H,
                    src: DOMAIN_DEVICE_VRAM,
                    dst: DOMAIN_HOST_RAM,
                    curve: copy_curve,
                    couplings: vec![
                        BusCoupling {
                            bus: BUS_HOST_DDR,
                            direction: BusDirection::Write,
                            weight: 1.0,
                        },
                        BusCoupling {
                            bus: BUS_PCIE_ROOT,
                            direction: BusDirection::FullDuplexD2H,
                            weight: 1.0,
                        },
                    ],
                },
                LinkSpec {
                    id: LINK_STORAGE_NVME,
                    kind: LinkKind::NvmeDirect,
                    src: DOMAIN_STORAGE,
                    dst: DOMAIN_HOST_RAM,
                    curve: storage_curve,
                    couplings: vec![
                        BusCoupling {
                            bus: BUS_HOST_DDR,
                            direction: BusDirection::Write,
                            weight: 1.0,
                        },
                        BusCoupling {
                            bus: BUS_PCIE_ROOT,
                            direction: BusDirection::FullDuplexD2H,
                            weight: 1.0,
                        },
                    ],
                },
            ],
        })
        .expect("default unified fabric spec is valid")
    }

    /// Coordinate priority, leases, and completion across issuing queues.
    /// Queue owners provide their own measured credits and service prices.
    pub fn new_default() -> Arc<Self> {
        Self::build(Network::Issuers)
    }

    /// Construct an explicitly measured physical contention graph.
    pub fn new(graph: Fabric) -> Arc<Self> {
        Self::build(Network::Measured { metrics: FabricMetricsStore::new(&graph), graph })
    }

    fn build(network: Network) -> Arc<Self> {
        let fabric = Arc::new(network);
        let next_op_id = Arc::new(AtomicU64::new(1));
        let next_sub_id = Arc::new(AtomicU64::new(1));
        let next_batch_id = Arc::new(AtomicU64::new(1));
        let next_res_id = Arc::new(AtomicU64::new(1));

        let roles;
        let specs = match fabric.as_ref() {
            Network::Issuers => {
                roles = CoupledSetSpec { id: CoupledSetId(0), links: vec![LINK_COPY_H2D, LINK_COPY_D2H, LINK_STORAGE_NVME], buses: vec![] };
                std::slice::from_ref(&roles)
            }
            Network::Measured { graph, .. } => graph.coupled_sets(),
        };
        let sets = specs.iter()
            .map(|spec| {
                CoupledSetController::new(
                    spec,
                    Arc::clone(&fabric),
                    Arc::clone(&next_op_id),
                    Arc::clone(&next_sub_id),
                    Arc::clone(&next_batch_id),
                    Arc::clone(&next_res_id),
                )
            })
            .collect();

        Arc::new(Self {
            fabric,
            sets,
            batch_to_set: Mutex::new(HashMap::new()),
        })
    }

    pub fn fabric(&self) -> Option<&Fabric> {
        Some(self.fabric.physical()?.0)
    }

    /// Update `link`'s live calibrated [`LinkCurve`] from measured hardware
    /// probes, atomically refreshing admission bounds (`knee_bytes`,
    /// `due_depth_bytes`, `max_in_flight_ops`, `tau_hol_s`) and lock-free
    /// [`Self::quote`] / [`Self::link_metrics`] snapshots.
    pub fn update_link_curve(&self, link: LinkId, curve: LinkCurve) -> Result<(), FabricError> {
        let Some(set_id) = self.fabric.coupled_set_of_link(link) else {
            return Err(FabricError::InvalidLinkCurve {
                link,
                reason: "unknown link",
            });
        };
        self.sets[set_id.0 as usize].update_link_curve(link, curve)
    }

    /// Update `bus`'s live calibrated peak bandwidth and uncertainty from
    /// measured hardware probes, atomically refreshing bus saturation checks,
    /// `effective_bps` for all coupled links, and lock-free [`Self::quote`] /
    /// [`Self::bus_metrics`] snapshots.
    pub fn update_bus_spec(
        &self,
        bus: SharedBusId,
        peak_bps: f64,
        uncertainty_rel: f64,
    ) -> Result<(), FabricError> {
        let Some(set_id) = self.fabric.coupled_set_of_bus(bus) else {
            return Err(FabricError::InvalidBusSpec {
                bus,
                reason: "unknown bus",
            });
        };
        self.sets[set_id.0 as usize].update_bus_spec(bus, peak_bps, uncertainty_rel)
    }

    /// Read `link`'s current live calibrated [`LinkCurve`].
    pub fn link_curve(&self, link: LinkId) -> Option<LinkCurve> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        self.sets[set_id.0 as usize].link_curve(link)
    }

    /// Read `bus`'s current live calibrated [`SharedBusSpec`].
    pub fn bus_spec(&self, bus: SharedBusId) -> Option<SharedBusSpec> {
        let set_id = self.fabric.coupled_set_of_bus(bus)?;
        self.sets[set_id.0 as usize].bus_spec(bus)
    }

    /// Lock-free seqlock quote (~15 ns) for `bytes` on `link`.
    #[inline]
    pub fn quote(&self, link: LinkId, bytes: u64) -> Option<TransferQuote> {
        let (graph,metrics) = self.fabric.physical()?;
        metrics.quote(graph, link, bytes)
    }

    /// Lock-free composite **fluid-relaxation quote** across simultaneous
    /// `(link, bytes)` demands, solving the joint multi-bus makespan LP over
    /// live [`BusLedger`]-adjusted bus capacities when routes share a contention
    /// lane. Returns a scheduling / [`crate::metrics::FabricHorizon`] fluid
    /// quote, **not** a certified physical lower bound.
    #[inline]
    pub fn quote_composite_links(
        &self,
        demands: &[(LinkId, u64)],
    ) -> Option<crate::metrics::FluidRelaxationQuote> {
        let (graph,metrics) = self.fabric.physical()?;
        metrics.quote_composite_links(graph, demands)
    }

    /// Lock-free read of one link's live metrics.
    #[inline]
    pub fn link_metrics(&self, link: LinkId) -> Option<LinkMetrics> {
        let (graph,metrics) = self.fabric.physical()?;
        Some(metrics.read_link(graph.link_index(link)?))
    }

    /// Lock-free read of one shared bus's live metrics.
    #[inline]
    pub fn bus_metrics(&self, bus: SharedBusId) -> Option<BusMetrics> {
        let (graph,metrics) = self.fabric.physical()?;
        Some(metrics.read_bus(graph.bus_index(bus)?))
    }

    /// Submit a transfer request (`Queued`, zero bus debit). Automatically
    /// joins an existing in-flight op when strict [`ContentKey`] +
    /// [`PlacementRequirement::AliasInDomain`] preconditions hold.
    pub fn submit(&self, req: TransferRequest) -> Result<TransferHandle, SubmitError> {
        self.submit_owned(req, OwnerTag(0))
    }

    /// Submit a transfer request tagged with `owner` so multiple independent
    /// issuers sharing one [`IoPlane`] only claim their own ops.
    pub fn submit_owned(
        &self,
        req: TransferRequest,
        owner: OwnerTag,
    ) -> Result<TransferHandle, SubmitError> {
        let set_id = self
            .fabric
            .coupled_set_of_link(req.link)
            .ok_or(SubmitError::UnknownLink(req.link))?;
        self.sets[set_id.0 as usize].submit(req, owner)
    }

    /// Issuer-only: work-conservingly claim the next admissible batch on `link`
    /// (`Queued -> Submitting`). Returns with ZERO locks held.
    pub fn claim_next_batch(
        &self,
        link: LinkId,
        max_batch_bytes: u64,
        max_batch_service_time_s: f64,
    ) -> Option<ClaimedBatch> {
        self.claim_next_batch_at(link, max_batch_bytes, max_batch_service_time_s, Instant::now())
    }

    /// Issuer-only: claim the next admissible batch on `link` belonging
    /// strictly to `owner`.
    pub fn claim_next_batch_for_owner(
        &self,
        link: LinkId,
        owner: OwnerTag,
        max_batch_bytes: u64,
        max_batch_service_time_s: f64,
    ) -> Option<ClaimedBatch> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        let set_idx = set_id.0 as usize;
        let batch = self.sets[set_idx].claim_next_batch(
            link,
            Some(owner),
            max_batch_bytes,
            max_batch_service_time_s,
            Instant::now(),
        )?;
        self.batch_to_set
            .lock()
            .expect("batch_to_set")
            .insert(batch.batch_id, set_idx);
        Some(batch)
    }

    /// Deterministic timestamp variant of [`Self::claim_next_batch`] for replay tests.
    pub fn claim_next_batch_at(
        &self,
        link: LinkId,
        max_batch_bytes: u64,
        max_batch_service_time_s: f64,
        now: Instant,
    ) -> Option<ClaimedBatch> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        let set_idx = set_id.0 as usize;
        let batch = self.sets[set_idx].claim_next_batch(
            link,
            None,
            max_batch_bytes,
            max_batch_service_time_s,
            now,
        )?;
        self.batch_to_set
            .lock()
            .expect("batch_to_set")
            .insert(batch.batch_id, set_idx);
        Some(batch)
    }

    /// Atomically submit and claim a synchronous `PriorityClass::Blocking` op
    /// directly in `OpState::Submitting` (for demand callers such as
    /// `land_decode_misses` that invoke the driver directly with borrowed runs
    /// while sharing the exact same `CoupledSet` wire/bus ledger).
    pub fn claim_direct_blocking(
        &self,
        link: LinkId,
        bytes: u64,
        direct: bool,
    ) -> Option<(TransferHandle, BatchId)> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        let set_idx = set_id.0 as usize;
        let (handle, batch_id) =
            self.sets[set_idx].claim_direct_blocking(link, bytes, direct, Instant::now())?;
        self.batch_to_set
            .lock()
            .expect("batch_to_set")
            .insert(batch_id, set_idx);
        Some((handle, batch_id))
    }

    /// Register a wakeup hook invoked outside the admission lock whenever any other link
    /// in `link`'s `CoupledSet` transitions `queued_ops_by_class[Blocking]`
    /// from `> 0` to `0`. Dropping the returned [`BlockingClearedHookGuard`]
    /// deregisters the hook.
    #[must_use]
    pub fn register_blocking_cleared_hook(
        &self,
        link: LinkId,
        hook: BlockingClearedHook,
    ) -> BlockingClearedHookGuard {
        self.register_wake(link, Some(link), hook)
    }

    /// An issuer with a non-reentrant event signal also needs wakeups when
    /// another owner drains the same role's last blocking item.
    #[must_use]
    pub fn register_issuer_wake(&self, link: LinkId, hook: BlockingClearedHook) -> BlockingClearedHookGuard {
        self.register_wake(link, None, hook)
    }

    fn register_wake(&self, link: LinkId, excluded: Option<LinkId>, hook: BlockingClearedHook) -> BlockingClearedHookGuard {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].register_blocking_cleared_hook(excluded, hook)
        } else {
            BlockingClearedHookGuard {
                set: None,
                hook_id: 0,
            }
        }
    }

    /// O(1), zero-allocation direct link accounting for self-scheduled storage
    /// workers (`seismic_io::scheduler::Queue`).
    pub fn direct_enqueue(&self, link: LinkId, class: PriorityClass, count: u32, bytes: u64) {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].direct_enqueue(link, class, count, bytes);
        }
    }

    pub fn direct_reprice(
        &self,
        link: LinkId,
        old_class: PriorityClass,
        new_class: PriorityClass,
        count: u32,
        bytes: u64,
    ) {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].direct_reprice(link, old_class, new_class, count, bytes);
        }
    }

    pub fn direct_cancel(&self, link: LinkId, class: PriorityClass, count: u32, bytes: u64) {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].direct_cancel(link, class, count, bytes);
        }
    }

    pub fn direct_begin(&self, link: LinkId, class: PriorityClass, bytes: u64) {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].direct_begin(link, class, bytes, Instant::now());
        }
    }

    pub fn direct_complete(&self, link: LinkId, class: PriorityClass, bytes: u64, direct: bool) {
        if let Some(set_id) = self.fabric.coupled_set_of_link(link) {
            self.sets[set_id.0 as usize].direct_complete(link, class, bytes, direct, Instant::now());
        }
    }

    /// Whether another role or another link on a saturated `SharedBusId`
    /// with `link` has a `PriorityClass::Blocking` op queued.
    pub fn has_coupled_blocking_waiting(&self, link: LinkId) -> bool {
        let Some(set_id) = self.fabric.coupled_set_of_link(link) else {
            return false;
        };
        self.sets[set_id.0 as usize].has_other_coupled_blocking_waiting(link)
    }

    /// `Submitting -> Issued`.
    pub fn confirm_issued(&self, batch_id: BatchId, fence: Option<TimelinePoint>) {
        let set_idx = *self
            .batch_to_set
            .lock()
            .expect("batch_to_set")
            .get(&batch_id)
            .expect("unknown batch_id");
        self.sets[set_idx].confirm_issued(batch_id, fence);
    }

    /// `Submitting -> Queued` on transient backpressure.
    pub fn rollback_transient(&self, batch_id: BatchId) {
        self.rollback_transient_at(batch_id, Instant::now());
    }

    pub fn rollback_transient_at(&self, batch_id: BatchId, now: Instant) {
        let set_idx = self
            .batch_to_set
            .lock()
            .expect("batch_to_set")
            .remove(&batch_id)
            .expect("unknown batch_id");
        self.sets[set_idx].rollback_transient(batch_id, now);
    }

    /// `Submitting -> Retired` on definite pre-issue refusal.
    pub fn refuse_before_issue(&self, batch_id: BatchId, reason: impl Into<String>) {
        self.refuse_before_issue_at(batch_id, reason.into(), Instant::now());
    }

    pub fn refuse_before_issue_at(&self, batch_id: BatchId, reason: String, now: Instant) {
        let set_idx = self
            .batch_to_set
            .lock()
            .expect("batch_to_set")
            .remove(&batch_id)
            .expect("unknown batch_id");
        self.sets[set_idx].refuse_before_issue(batch_id, reason, now);
    }

    /// `Submitting | Issued -> Quarantined` on ambiguous/partial driver failure.
    pub fn quarantine_batch(&self, batch_id: BatchId, reason: impl Into<String>) {
        self.quarantine_batch_at(batch_id, reason.into(), Instant::now());
    }

    pub fn quarantine_batch_at(&self, batch_id: BatchId, reason: String, now: Instant) {
        let set_idx = self
            .batch_to_set
            .lock()
            .expect("batch_to_set")
            .remove(&batch_id)
            .expect("unknown batch_id");
        self.sets[set_idx].quarantine_batch(batch_id, reason, now);
    }

    /// `Issued -> Retired` on hardware/OS completion.
    pub fn retire_issued(&self, batch_id: BatchId) {
        self.retire_issued_at(batch_id, Instant::now());
    }

    pub fn retire_issued_at(&self, batch_id: BatchId, now: Instant) {
        let set_idx = self
            .batch_to_set
            .lock()
            .expect("batch_to_set")
            .remove(&batch_id)
            .expect("unknown batch_id");
        self.sets[set_idx].retire_issued(batch_id, now);
    }

    /// Host-scoped non-IO bus reservation (debited on creation, credited on `Drop`).
    pub fn reserve_bus_scoped(&self, bus: SharedBusId, rate_bps: f64) -> Option<BusReservation> {
        let set_id = self.fabric.coupled_set_of_bus(bus)?;
        if !rate_bps.is_finite() || rate_bps < 0.0 { return None; }
        Some(self.sets[set_id.0 as usize].reserve_bus_scoped(bus, rate_bps))
    }

    /// GPU-fence-bound non-IO bus reservation (credited ONLY when `point` is reached).
    pub fn reserve_bus_until_fence(
        &self,
        bus: SharedBusId,
        rate_bps: f64,
        point: TimelinePoint,
        observer: Arc<dyn TimelineObserver>,
    ) -> Option<FenceReservationId> {
        let set_id = self.fabric.coupled_set_of_bus(bus)?;
        if !rate_bps.is_finite() || rate_bps < 0.0 { return None; }
        Some(self.sets[set_id.0 as usize].reserve_bus_until_fence(bus, rate_bps, point, observer))
    }

    /// Reclaim every observed completion, reporting the first error without
    /// skipping independent reservations. Unresolved debits remain active.
    pub fn poll_fence_reservations(&self) -> Result<(), FenceError> {
        let mut result = Ok(());
        for set in &self.sets {
            result = result.and(set.poll_and_reclaim_fence_reservations());
        }
        result
    }

    /// Release all quarantined backing leases across all coupled sets on
    /// full-plane teardown. For per-owner or per-device teardown, use
    /// [`Self::teardown_quarantined_for_pool`] or
    /// [`Self::teardown_quarantined_for_domain`].
    pub fn teardown_quarantined(&self) -> usize {
        self.sets.iter().map(|s| s.teardown_quarantined()).sum()
    }

    /// Release ONLY quarantined backing leases owned by `pool`, leaving all
    /// unrelated owners' quarantined leases pinned.
    pub fn teardown_quarantined_for_pool(&self, pool: &Arc<dyn crate::lease::LeasePool>) -> usize {
        self.sets
            .iter()
            .map(|s| s.teardown_quarantined_for_pool(pool))
            .sum()
    }

    /// Release ONLY quarantined backing leases in `domain`, leaving all
    /// unrelated devices/domains' quarantined leases pinned.
    pub fn teardown_quarantined_for_domain(&self, domain: DomainId) -> usize {
        self.sets
            .iter()
            .map(|s| s.teardown_quarantined_for_domain(domain))
            .sum()
    }

    /// Release quarantined backing leases belonging strictly to `owner` across
    /// all coupled sets without disturbing other active owners.
    pub fn teardown_quarantined_for_owner(&self, owner: OwnerTag) -> usize {
        self.sets
            .iter()
            .map(|s| s.teardown_quarantined_for_owner(owner))
            .sum()
    }

    /// Atomic, unit-hygienic headroom snapshot for `link` under its `CoupledSet`
    /// admission lock (commands, bytes, B/s, coupled blocking, forward-progress credit).
    pub fn link_headroom(&self, link: LinkId) -> Option<LinkHeadroom> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        self.sets[set_id.0 as usize].link_headroom(link)
    }

    /// Active phase-specific demand wait on `link` (e.g. `LINK_STORAGE_NVME`
    /// during Phase-B `pread` wait), read atomically under its `CoupledSet` lock.
    pub fn active_demand_phase(&self, link: LinkId) -> Option<ActiveDemandPhase> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        self.sets[set_id.0 as usize].active_demand_phase(link)
    }

    /// Whether `link` currently has an active demand-claim critical section.
    pub fn has_demand_claim(&self, link: LinkId) -> bool {
        let Some(set_id) = self.fabric.coupled_set_of_link(link) else {
            return false;
        };
        self.sets[set_id.0 as usize].has_demand_claim(link)
    }

    /// Enter a scoped RAII demand-claim critical section on `link`.
    pub fn enter_demand_claim(&self, link: LinkId) -> DemandClaimGuard {
        let Some(set_id) = self.fabric.coupled_set_of_link(link) else {
            return DemandClaimGuard { set: None, link };
        };
        self.sets[set_id.0 as usize].enter_demand_claim(link)
    }

    /// Enter a scoped RAII phase-specific demand wait on `link` (e.g.
    /// `LINK_STORAGE_NVME`), optionally suspending `pause_claim_link`'s active
    /// demand claim (e.g. `LINK_COPY_H2D`) while sleeping on `link`.
    pub fn enter_demand_phase(
        &self,
        link: LinkId,
        step: u64,
        layer: usize,
        pending_bytes: u64,
        pause_claim_link: Option<LinkId>,
    ) -> DemandPhaseGuard {
        let Some(set_id) = self.fabric.coupled_set_of_link(link) else {
            return DemandPhaseGuard {
                set: None,
                link,
                prev_phase: None,
                paused_claim: None,
            };
        };
        self.sets[set_id.0 as usize].enter_demand_phase(
            link,
            step,
            layer,
            pending_bytes,
            pause_claim_link,
        )
    }

    pub fn quarantined_lease_count(&self) -> usize {
        self.sets.iter().map(|s| s.quarantined_lease_count()).sum()
    }

    /// Exact ledger snapshot for `link`.
    pub fn link_ledger(&self, link: LinkId) -> Option<LinkLedger> {
        let set_id = self.fabric.coupled_set_of_link(link)?;
        self.sets[set_id.0 as usize].link_ledger(link)
    }

    /// Exact ledger snapshot for `bus`.
    pub fn bus_ledger(&self, bus: SharedBusId) -> Option<BusLedger> {
        let set_id = self.fabric.coupled_set_of_bus(bus)?;
        self.sets[set_id.0 as usize].bus_ledger(bus)
    }
}

/// Process-wide unified [`IoPlane`] shared across Storage (`NvmeDirect`) and
/// Device Copy Engine (`CopyEngineH2D`/`D2H`) transfers.
pub fn global_plane() -> &'static Arc<IoPlane> {
    static PLANE: OnceLock<Arc<IoPlane>> = OnceLock::new();
    PLANE.get_or_init(IoPlane::new_default)
}

#[cfg(test)]
thread_local! {
    static SPEC_OP_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod work_bound_tests {
    use super::*;
    use crate::fabric::DeviceId;
    use crate::schedule::GlobalUrgency;

    fn submit_speculative(plane: &Arc<IoPlane>, seq: u64, bytes: u64) -> TransferHandle {
        let key = ScheduleKey::prefetch(GlobalUrgency(seq), 0, 0, 0.5, seq);
        let dst_lease = BufferLease::unmanaged(
            DomainId::DeviceVram(DeviceId(0)),
            std::ptr::NonNull::dangling(),
            0,
            0,
            bytes as usize,
            1,
            0,
        );
        plane
            .submit(TransferRequest {
                link: LINK_COPY_H2D,
                key,
                bytes,
                content_key: None,
                placement: PlacementRequirement::FixedDestination,
                compatibility: BatchCompatibility::Isolated,
                direct: true,
                src_lease: None,
                dst_lease,
            })
            .expect("submit speculative")
    }

    #[test]
    fn issuer_ledger_orders_demand_without_pricing_a_bus() {
        let plane = IoPlane::new_default();
        assert!(plane.quote(LINK_COPY_H2D, 16).is_none());
        assert!(plane.reserve_bus_scoped(BUS_HOST_DDR, 1.0).is_none());
        let wakes = Arc::new(AtomicU64::default());
        let signal = wakes.clone();
        let _listener = plane.register_issuer_wake(LINK_COPY_H2D, Arc::new(move || {
            signal.fetch_add(1, Ordering::Relaxed);
        }));
        for role in [LINK_STORAGE_NVME, LINK_COPY_H2D] {
            let _queued = submit_speculative(&plane, 1, 4096);
            plane.direct_enqueue(role, PriorityClass::Blocking, 1, 32);
            assert!(plane.claim_next_batch(LINK_COPY_H2D, 0, 0.0).is_none());
            plane.direct_begin(role, PriorityClass::Blocking, 32);
            let batch = plane.claim_next_batch(LINK_COPY_H2D, 0, 0.0).unwrap();
            plane.direct_complete(role, PriorityClass::Blocking, 32, true);
            plane.confirm_issued(batch.batch_id, None);
            plane.retire_issued(batch.batch_id);
        }
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
        assert_eq!(plane.link_ledger(LINK_COPY_H2D).unwrap().total_completed_bytes(), 8224);
    }

    #[test]
    fn device_and_volume_prices_do_not_leak_between_openings() {
        let open = |id: u32| {
            let base = IoPlane::test_fabric();
            let mut links = base.links().to_vec();
            let device = DomainId::DeviceVram(DeviceId(u64::from(id)));
            for link in &mut links {
                match link.id {
                    LINK_COPY_H2D => link.dst = device,
                    LINK_COPY_D2H => link.src = device,
                    LINK_STORAGE_NVME => link.src = DomainId::Storage(VolumeId(u64::from(id))),
                    _ => unreachable!(),
                }
                link.curve.peak_bps = (f64::from(id) + f64::from(link.id.0)) * 1e9;
            }
            IoPlane::new(Fabric::build(FabricSpec {
                revision: u64::from(id), links, buses: base.buses().to_vec(),
            }).unwrap())
        };
        for (a, b) in [(1, 2), (2, 1)] {
            let first = open(a);
            let second = open(b);
            for link in [LINK_COPY_H2D, LINK_COPY_D2H, LINK_STORAGE_NVME] {
                let mut invalid = first.link_curve(link).unwrap();
                invalid.peak_bps = 0.0;
                assert!(first.update_link_curve(link, invalid).is_err());
                for (plane, id) in [(&first, a), (&second, b)] {
                    assert_eq!(plane.quote(link, 4096).unwrap().effective_bps,
                        (f64::from(id) + f64::from(link.0)) * 1e9);
                    assert!(global_plane().update_link_curve(link, plane.link_curve(link).unwrap()).is_err());
                    assert!(global_plane().quote(link, 4096).is_none());
                }
            }
        }
    }

    #[test]
    fn duplicated_lanes_match_admission_and_quote() {
        let base = IoPlane::test_fabric();
        let mut links = base.links().to_vec();
        let copy = links.iter_mut().find(|link| link.id == LINK_COPY_H2D).unwrap();
        let ddr = *copy.couplings.iter().find(|c| c.bus == BUS_HOST_DDR).unwrap();
        copy.couplings.extend([ddr, ddr]);
        let plane = IoPlane::new(Fabric::build(FabricSpec {
            revision: 1, links, buses: base.buses().to_vec(),
        }).unwrap());
        let quote = plane.quote(LINK_COPY_H2D, 4096).unwrap();
        assert_eq!(quote.effective_bps, 60e9 / 3.);
        assert_eq!(plane.link_headroom(LINK_COPY_H2D).unwrap().effective_bps, quote.effective_bps);
        plane.direct_enqueue(LINK_STORAGE_NVME, PriorityClass::Blocking, 1, 32);
        assert!(plane.has_coupled_blocking_waiting(LINK_COPY_H2D));
        plane.direct_cancel(LINK_STORAGE_NVME, PriorityClass::Blocking, 1, 32);
    }

    #[test]
    fn exhausted_bus_stops_claims_until_release() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        let _queued = submit_speculative(&plane, 1, 4096);
        let peak = plane.bus_spec(BUS_PCIE_ROOT).unwrap().peak_bps;
        let held = plane.reserve_bus_scoped(BUS_PCIE_ROOT, peak).unwrap();
        assert!(plane.claim_next_batch(LINK_COPY_H2D, 0, 0.0).is_none());
        assert!(plane.claim_direct_blocking(LINK_COPY_H2D, 1, true).is_none());
        assert_eq!(plane.link_headroom(LINK_COPY_H2D).unwrap().effective_bps, 0.0);
        drop(held);
        let batch = plane.claim_next_batch(LINK_COPY_H2D, 0, 0.0).unwrap();
        plane.confirm_issued(batch.batch_id, None);
        plane.retire_issued(batch.batch_id);
    }

    #[test]
    fn work_bound_residual_speculative_service_time_independent_of_arena_size() {
        let measure = |unrelated_queued: u64| -> usize {
            let plane = IoPlane::new(IoPlane::test_fabric());
            let now = Instant::now();
            let _active = submit_speculative(&plane, 1, 4096);
            let batch = plane
                .claim_next_batch(LINK_COPY_H2D, 1024 * 1024, 1.0)
                .expect("claim active speculative op");
            let mut _extra = Vec::with_capacity(unrelated_queued as usize);
            for i in 0..unrelated_queued {
                _extra.push(submit_speculative(&plane, 10 + i, 4096));
            }
            let set_id = plane.fabric.coupled_set_of_link(LINK_COPY_H2D).expect("set");
            let set = &plane.sets[set_id.0 as usize];
            SPEC_OP_VISITS.with(|c| c.set(0));
            {
                let state = set.state.lock().expect("state");
                assert_eq!(state.in_flight_speculative.len(), 1);
                let residual = CoupledSetController::residual_speculative_service_time_s(&state, now);
                assert!(residual >= 0.0);
            }
            let visits = SPEC_OP_VISITS.with(|c| c.get());
            // Verify retire_issued untracks the speculative op cleanly.
            plane.confirm_issued(batch.batch_id, None);
            plane.retire_issued(batch.batch_id);
            {
                let state = set.state.lock().expect("state");
                assert_eq!(state.in_flight_speculative.len(), 0);
            }
            visits
        };

        // Must visit exactly 1 active in-flight speculative op whether 0 or 256
        // unrelated ops sit in the arena.
        assert_eq!(measure(0), 1);
        assert_eq!(measure(256), 1);
    }

    #[test]
    fn calibration_updates_effective_bps_quotes_and_can_admit_bounds() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        let now = Instant::now();

        // Initially reflects this test graph (25 GB/s H2D, 60 GB/s DDR).
        let before_q = plane.quote(LINK_COPY_H2D, 8 * 1024 * 1024).unwrap();
        assert!((before_q.effective_bps - 25e9).abs() < 1e3);

        // Calibrate to RTX 5090 PCIe Gen5 + DDR5 measured hardware rates.
        plane
            .update_bus_spec(BUS_HOST_DDR, 120e9, 0.03)
            .expect("update DDR5 bus");
        plane
            .update_bus_spec(BUS_PCIE_ROOT, 53e9, 0.03)
            .expect("update PCIe Gen5 bus");
        let gen5_curve = LinkCurve {
            latency_s: 25.0e-6,
            peak_bps: 53e9,
            knee_bytes: 2 * 1024 * 1024, // 2 MiB tight knee to test can_admit
            due_depth_bytes: 64 * 1024 * 1024,
            max_in_flight_ops: 2, // tight op cap to test can_admit
            alignment_bytes: 256,
            uncertainty_rel: 0.03,
        };
        plane
            .update_link_curve(LINK_COPY_H2D, gen5_curve)
            .expect("update H2D curve");

        // Lock-free quote & link_metrics immediately reflect 53 GB/s and 25 µs latency.
        let after_q = plane.quote(LINK_COPY_H2D, 8 * 1024 * 1024).unwrap();
        assert!(
            (after_q.effective_bps - 53e9).abs() < 1e3,
            "expected calibrated 53 GB/s, got {}",
            after_q.effective_bps
        );
        assert!((after_q.latency_s - 25.0e-6).abs() < 1e-12);
        assert_eq!(plane.link_headroom(LINK_COPY_H2D).unwrap().effective_bps, 53e9);

        // CoupledSetController::effective_bps_for_link and can_admit reflect the
        // calibrated knee_bytes (2 MiB) and max_in_flight_ops (2).
        let set_id = plane.fabric.coupled_set_of_link(LINK_COPY_H2D).expect("set");
        let set = &plane.sets[set_id.0 as usize];
        let _h1 = submit_speculative(&plane, 1, 1024 * 1024);
        let b1 = plane
            .claim_next_batch_at(LINK_COPY_H2D, 1024 * 1024, 1.0, now)
            .expect("claim 1 MiB speculative op");
        {
            let state = set.state.lock().expect("state");
            let local_idx = state.link_map[&LINK_COPY_H2D];
            let eff = set.effective_bps_for_link(&state, local_idx).unwrap();
            assert!((eff - 53e9).abs() < 1e3, "effective_bps_for_link={eff}");
            // 1 MiB in flight + 1 MiB fits the 2 MiB knee (and tau_hol = 100 µs >= 38 µs).
            assert!(set.can_admit(&state, local_idx, PriorityClass::Prefetch, 1024 * 1024, now));
            // 1 MiB in flight + 2 MiB exceeds the calibrated 2 MiB knee.
            assert!(!set.can_admit(&state, local_idx, PriorityClass::Prefetch, 2 * 1024 * 1024, now));
        }

        // Claim a second 1 MiB op -> hits calibrated max_in_flight_ops = 2.
        let _h2 = submit_speculative(&plane, 2, 1024 * 1024);
        let b2 = plane
            .claim_next_batch_at(LINK_COPY_H2D, 1024 * 1024, 1.0, now)
            .expect("claim 2nd 1 MiB speculative op");
        {
            let state = set.state.lock().expect("state");
            let local_idx = state.link_map[&LINK_COPY_H2D];
            // Even a Blocking op is blocked once in_flight_ops == max_in_flight_ops (2).
            assert!(!set.can_admit(&state, local_idx, PriorityClass::Blocking, 4096, now));
        }
        plane.confirm_issued(b1.batch_id, None);
        plane.retire_issued(b1.batch_id);
        plane.confirm_issued(b2.batch_id, None);
        plane.retire_issued(b2.batch_id);

        // Lowering BUS_HOST_DDR below H2D + NVMe (53 + 6 = 59 GB/s) caps effective_bps.
        plane
            .update_bus_spec(BUS_HOST_DDR, 40e9, 0.05)
            .expect("update DDR cap");
        let capped_q = plane.quote(LINK_COPY_H2D, 8 * 1024 * 1024).unwrap();
        assert!(
            (capped_q.effective_bps - 40e9).abs() < 1e3,
            "expected DDR-capped 40 GB/s, got {}",
            capped_q.effective_bps
        );

        // Invalid curves and bus specs are rejected by construction.
        assert!(plane.update_bus_spec(BUS_HOST_DDR, 0.0, 0.05).is_err());
        assert!(plane.update_bus_spec(BUS_HOST_DDR, f64::NAN, 0.05).is_err());
        let mut bad_curve = gen5_curve;
        bad_curve.max_in_flight_ops = 0;
        assert!(plane.update_link_curve(LINK_COPY_H2D, bad_curve).is_err());
    }

    #[test]
    fn link_quantum_and_uncertainty_derive_from_curve_and_probe() {
        assert!((IoPlane::uncertainty_from_spread(1.5e9, 50.0e9) - 0.03).abs() < 1e-12);
        assert_eq!(IoPlane::uncertainty_from_spread(2.0, 1.0), 2.0);
        let bus = SharedBusSpec {
            id: BUS_PCIE_ROOT,
            peak_bps: 32.0e9,
            uncertainty_rel: 0.02,
        };
        let rem = CoupledSetController::bus_remaining_bps(&bus, 32.0e9);
        assert_eq!(rem, 0.0);
    }

    #[test]
    fn fence_reservation_only_reclaims_observed_points_across_faults() {
        use crate::fabric::ProducerId;
        use crate::fence::{FenceCapability, MultiProducerTimeline};

        let plane = IoPlane::new(IoPlane::test_fabric());
        let timeline = MultiProducerTimeline::new();
        let device = DeviceId(0);
        let point = |producer| TimelinePoint::new(device, ProducerId(producer), 1, FenceCapability::HostOnly);
        for (producer, rate) in [(1, 1e9), (2, 2e9), (3, 4e9)] {
            plane.reserve_bus_until_fence(BUS_HOST_DDR, rate, point(producer), timeline.clone()).unwrap();
        }
        timeline.register(device, ProducerId(2));
        timeline.advance(device, ProducerId(3), 1);
        assert_eq!(
            plane.poll_fence_reservations(),
            Err(FenceError::UnknownProducer { device, producer: ProducerId(1) }),
        );
        let ledger = || plane.bus_ledger(BUS_HOST_DDR).unwrap();
        assert_eq!(ledger().reserved_bps, 3e9);
        assert_eq!(ledger().active_reservations, 2);

        timeline.advance(device, ProducerId(1), 1);
        timeline.fault(device, ProducerId(2), "lost observer");
        assert_eq!(plane.poll_fence_reservations(), Err(FenceError::Faulted("lost observer".into())));
        assert_eq!(ledger().reserved_bps, 2e9);
        assert_eq!(ledger().active_reservations, 1);
        // Opportunistic admission polling must preserve that debit too.
        plane.link_headroom(LINK_COPY_H2D).unwrap();
        assert_eq!(ledger().reserved_bps, 2e9);
        assert_eq!(ledger().active_reservations, 1);
    }

    #[test]
    fn quarantine_teardown_is_owner_scoped_and_callbacks_run_outside_reservation_lock() {
        use crate::fabric::ProducerId;
        use crate::fence::{FenceCapability, FenceError, TimelineObserver, TimelinePoint};
        use crate::lease::LeasePool;
        use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

        struct ReentrantPool {
            plane: Arc<IoPlane>,
            quarantined: AtomicU32,
            released: AtomicU32,
        }
        impl LeasePool for ReentrantPool {
            fn release_slot(&self, _slot: u32, _generation: u64) {
                // Re-entering `plane` here proves no reservation lock is held.
                let _ = self.plane.quarantined_lease_count();
                self.released.fetch_add(1, AtomicOrdering::AcqRel);
            }
            fn quarantine_slot(&self, _slot: u32, _generation: u64) {
                // Re-entering `plane` here would deadlock if `quarantine_batch`
                // invoked `quarantine_slot` while holding `CoupledSetState`.
                let _ = self.plane.quarantined_lease_count();
                self.quarantined.fetch_add(1, AtomicOrdering::AcqRel);
            }
        }

        struct ReentrantObserver {
            plane: Arc<IoPlane>,
            bus: SharedBusId,
            calls: AtomicU32,
        }
        impl TimelineObserver for ReentrantObserver {
            fn is_reached(&self, _point: TimelinePoint) -> Result<bool, FenceError> {
                // Re-entering `plane.bus_ledger` would deadlock if `is_reached`
                // were called while holding `CoupledSetState`.
                let _ = self.plane.bus_ledger(self.bus);
                self.calls.fetch_add(1, AtomicOrdering::AcqRel);
                Ok(true)
            }

            fn wait(&self, point: TimelinePoint, _timeout: Duration) -> Result<bool, FenceError> {
                self.is_reached(point)
            }
        }

        let plane = IoPlane::new(IoPlane::test_fabric());
        let pool_a = Arc::new(ReentrantPool {
            plane: Arc::clone(&plane),
            quarantined: AtomicU32::new(0),
            released: AtomicU32::new(0),
        });
        let pool_b = Arc::new(ReentrantPool {
            plane: Arc::clone(&plane),
            quarantined: AtomicU32::new(0),
            released: AtomicU32::new(0),
        });
        let pool_a_dyn: Arc<dyn LeasePool> = pool_a.clone();
        let pool_b_dyn: Arc<dyn LeasePool> = pool_b.clone();

        let submit_and_quarantine = |seq: u64, link: LinkId, domain: DomainId, pool: Arc<dyn LeasePool>| {
            let lease = BufferLease::from_pool(
                domain,
                std::ptr::NonNull::dangling(),
                0,
                0,
                4096,
                1,
                seq as u32,
                seq,
                pool,
            );
            let _handle = plane
                .submit(TransferRequest {
                    link,
                    key: ScheduleKey::prefetch(GlobalUrgency(seq), 0, 0, 0.5, seq),
                    bytes: 4096,
                    content_key: None,
                    placement: PlacementRequirement::FixedDestination,
                    compatibility: BatchCompatibility::Isolated,
                    direct: true,
                    src_lease: None,
                    dst_lease: lease,
                })
                .expect("submit");
            let batch = plane
                .claim_next_batch(link, 1024 * 1024, 1.0)
                .expect("claim");
            plane.quarantine_batch(batch.batch_id, "test fault");
        };

        let dom_a = DomainId::DeviceVram(DeviceId(0));
        let dom_b = DomainId::HostRam(crate::fabric::NumaNodeId(0));
        submit_and_quarantine(1, LINK_COPY_H2D, dom_a, Arc::clone(&pool_a_dyn));
        submit_and_quarantine(2, LINK_STORAGE_NVME, dom_b, Arc::clone(&pool_b_dyn));

        assert_eq!(pool_a.quarantined.load(AtomicOrdering::Acquire), 1);
        assert_eq!(pool_b.quarantined.load(AtomicOrdering::Acquire), 1);
        assert_eq!(plane.quarantined_lease_count(), 2);

        // Pool-scoped teardown must release ONLY pool_a's lease.
        assert_eq!(plane.teardown_quarantined_for_pool(&pool_a_dyn), 1);
        assert_eq!(pool_a.released.load(AtomicOrdering::Acquire), 1);
        assert_eq!(pool_b.released.load(AtomicOrdering::Acquire), 0);
        assert_eq!(plane.quarantined_lease_count(), 1);

        // Domain-scoped teardown on dom_b releases pool_b's lease cleanly.
        assert_eq!(plane.teardown_quarantined_for_domain(dom_b), 1);
        assert_eq!(pool_b.released.load(AtomicOrdering::Acquire), 1);
        assert_eq!(plane.quarantined_lease_count(), 0);

        // Fence reservation observer callback must also run strictly outside `CoupledSetState`.
        let bus = plane.fabric().unwrap().buses()[0].id;
        let obs = Arc::new(ReentrantObserver {
            plane: Arc::clone(&plane),
            bus,
            calls: AtomicU32::new(0),
        });
        let _res = plane.reserve_bus_until_fence(
            bus,
            1e9,
            TimelinePoint::new(DeviceId(0), ProducerId(1), 1, FenceCapability::HostOnly),
            obs.clone(),
        );
        plane.poll_fence_reservations().unwrap();
        assert_eq!(obs.calls.load(AtomicOrdering::Acquire), 1);
        assert_eq!(plane.bus_ledger(bus).unwrap().active_reservations, 0);
    }

    #[test]
    fn link_headroom_keeps_qd_bytes_and_bps_distinct() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        let initial = plane.link_headroom(LINK_COPY_H2D).expect("headroom");
        assert_eq!(initial.in_flight_ops, 0);
        assert!(initial.available_ops > 0);
        assert!(initial.available_bytes > 0);
        assert_eq!(initial.demand_ops, 0);
        assert_eq!(initial.demand_bytes, 0);
        assert!(initial.effective_bps > 0.0);
        assert!(initial.forward_progress_credit);
        assert!(!initial.coupled_blocking_waiting);

        let _h = submit_speculative(&plane, 1, 2 * 1024 * 1024);
        let batch = plane
            .claim_next_batch(LINK_COPY_H2D, 4 * 1024 * 1024, 1.0)
            .expect("claim speculative");
        let busy = plane.link_headroom(LINK_COPY_H2D).expect("busy headroom");
        assert_eq!(busy.in_flight_ops, 1);
        assert_eq!(busy.available_ops, initial.available_ops - 1);
        assert_eq!(
            busy.available_bytes,
            initial.available_bytes.saturating_sub(2 * 1024 * 1024)
        );
        plane.confirm_issued(batch.batch_id, None);
        plane.retire_issued(batch.batch_id);
        let after = plane.link_headroom(LINK_COPY_H2D).expect("after headroom");
        assert_eq!(after.in_flight_ops, 0);
        assert_eq!(after.available_ops, initial.available_ops);
        assert_eq!(after.available_bytes, initial.available_bytes);
    }

    #[test]
    fn demand_claim_and_phase_handoff_suspends_h2d_during_nvme_without_underflow() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        assert!(!plane.has_demand_claim(LINK_COPY_H2D));
        assert_eq!(plane.active_demand_phase(LINK_STORAGE_NVME), None);

        {
            let _claim = plane.enter_demand_claim(LINK_COPY_H2D);
            assert!(plane.has_demand_claim(LINK_COPY_H2D));
            {
                let _phase = plane.enter_demand_phase(
                    LINK_STORAGE_NVME,
                    42,
                    7,
                    16 * 1024 * 1024,
                    Some(LINK_COPY_H2D),
                );
                assert!(!plane.has_demand_claim(LINK_COPY_H2D));
                let active = plane
                    .active_demand_phase(LINK_STORAGE_NVME)
                    .expect("active NVMe demand phase");
                assert_eq!(active.step, 42);
                assert_eq!(active.layer, 7);
                assert_eq!(active.pending_bytes, 16 * 1024 * 1024);
            }
            assert!(plane.has_demand_claim(LINK_COPY_H2D));
            assert_eq!(plane.active_demand_phase(LINK_STORAGE_NVME), None);
        }
        assert!(!plane.has_demand_claim(LINK_COPY_H2D));

        // Without an outer claim, suspending `LINK_COPY_H2D` must not underflow.
        {
            let _phase = plane.enter_demand_phase(
                LINK_STORAGE_NVME,
                43,
                8,
                8 * 1024 * 1024,
                Some(LINK_COPY_H2D),
            );
            assert!(!plane.has_demand_claim(LINK_COPY_H2D));
            assert!(plane.active_demand_phase(LINK_STORAGE_NVME).is_some());
        }
        assert!(!plane.has_demand_claim(LINK_COPY_H2D));
        assert_eq!(plane.active_demand_phase(LINK_STORAGE_NVME), None);
    }

    #[test]
    fn streaming_forward_progress_credit_survives_blocking_saturation() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        let now = Instant::now();
        let tight = LinkCurve {
            latency_s: 10e-6,
            peak_bps: 25e9,
            knee_bytes: 4 * 1024 * 1024,
            due_depth_bytes: 8 * 1024 * 1024,
            max_in_flight_ops: 1,
            alignment_bytes: 256,
            uncertainty_rel: 0.05,
        };
        plane.update_link_curve(LINK_COPY_H2D, tight).expect("tight curve");

        // Saturate `max_in_flight_ops = 1` with a Blocking op.
        let (_bh, b_batch) = plane
            .claim_direct_blocking(LINK_COPY_H2D, 8 * 1024 * 1024, true)
            .expect("claim blocking");
        let set_id = plane.fabric.coupled_set_of_link(LINK_COPY_H2D).expect("set");
        let set = &plane.sets[set_id.0 as usize];
        {
            let state = set.state.lock().expect("state");
            let local_idx = state.link_map[&LINK_COPY_H2D];
            // Second Blocking op is blocked, but Streaming still gets its 1 forward-progress credit.
            assert!(!set.can_admit(&state, local_idx, PriorityClass::Blocking, 4096, now));
            assert!(set.can_admit(&state, local_idx, PriorityClass::Streaming, 4096, now));
        }

        // Submit and claim a Streaming (writeback/reclamation) op while Blocking saturates the link.
        let streaming_lease = BufferLease::unmanaged(
            DomainId::DeviceVram(DeviceId(0)),
            std::ptr::NonNull::dangling(),
            0,
            0,
            4096,
            1,
            0,
        );
        let _sh = plane
            .submit(TransferRequest {
                link: LINK_COPY_H2D,
                key: ScheduleKey::streaming(GlobalUrgency(1), 0, 0, 1),
                bytes: 4096,
                content_key: None,
                placement: PlacementRequirement::FixedDestination,
                compatibility: BatchCompatibility::Isolated,
                direct: true,
                src_lease: None,
                dst_lease: streaming_lease,
            })
            .expect("submit streaming");
        let s_batch = plane
            .claim_next_batch_at(LINK_COPY_H2D, 1024 * 1024, 1.0, now)
            .expect("Streaming must claim forward-progress credit even under Blocking saturation");
        assert!(!plane.link_headroom(LINK_COPY_H2D).unwrap().forward_progress_credit);

        plane.confirm_issued(s_batch.batch_id, None);
        plane.retire_issued(s_batch.batch_id);
        plane.confirm_issued(b_batch, None);
        plane.retire_issued(b_batch);
        assert!(plane.link_headroom(LINK_COPY_H2D).unwrap().forward_progress_credit);
    }

    #[test]
    fn teardown_quarantined_for_owner_scopes_release_strictly_to_owner() {
        let plane = IoPlane::new(IoPlane::test_fabric());
        let owner_a = OwnerTag(101);
        let owner_b = OwnerTag(202);
        let submit_for = |owner: OwnerTag, seq: u64| {
            let lease = BufferLease::unmanaged(
                DomainId::DeviceVram(DeviceId(0)),
                std::ptr::NonNull::dangling(),
                0,
                seq,
                4096,
                1,
                0,
            );
            plane
                .submit_owned(
                    TransferRequest {
                        link: LINK_COPY_H2D,
                        key: ScheduleKey::prefetch(GlobalUrgency(seq), 0, 0, 0.5, seq),
                        bytes: 4096,
                        content_key: None,
                        placement: PlacementRequirement::FixedDestination,
                        compatibility: BatchCompatibility::Isolated,
                        direct: true,
                        src_lease: None,
                        dst_lease: lease,
                    },
                    owner,
                )
                .expect("submit_owned")
        };

        let _ha = submit_for(owner_a, 1);
        let ba = plane
            .claim_next_batch_for_owner(LINK_COPY_H2D, owner_a, 1024 * 1024, 1.0)
            .expect("claim A");
        let _hb = submit_for(owner_b, 2);
        let bb = plane
            .claim_next_batch_for_owner(LINK_COPY_H2D, owner_b, 1024 * 1024, 1.0)
            .expect("claim B");

        plane.quarantine_batch(ba.batch_id, "owner_a failure");
        plane.quarantine_batch(bb.batch_id, "owner_b failure");
        assert_eq!(plane.quarantined_lease_count(), 2);

        // Releasing owner_a leaves owner_b's quarantined lease intact.
        assert_eq!(plane.teardown_quarantined_for_owner(owner_a), 1);
        assert_eq!(plane.quarantined_lease_count(), 1);
        assert_eq!(plane.teardown_quarantined_for_owner(owner_a), 0);
        assert_eq!(plane.teardown_quarantined_for_owner(owner_b), 1);
        assert_eq!(plane.quarantined_lease_count(), 0);
    }

    #[test]
    fn fabric_horizon_combines_windows_and_consumes_cleanly() {
        let mut h = crate::metrics::FabricHorizon::new(0.5e-3, 15.0e-3, 1.5e-3);
        assert!((h.remaining() - 14.0e-3).abs() < 1e-12);
        h.consume(4.0e-3);
        assert!((h.remaining() - 10.0e-3).abs() < 1e-12);
        h.consume(20.0e-3);
        assert_eq!(h.remaining(), 0.0);
    }
}

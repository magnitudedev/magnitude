//! Expert transfers for demand, prefill, speculative staging, promotion and write-back.
//!
//! The shared `IoPlane` orders work and accounts for link and bus contention.
//! Each `Copies` owns the payloads and completion queue for one issuer. Driver
//! calls run outside both locks. Definite pre-issue refusals return credits
//! immediately. Ambiguous failures retain backing tensors until teardown.

use super::events::Events;
use super::transport::{ExpertTransport, ScratchGenId, TransferId};
use seismic::{Tensor, Transfer, TransferError, TransferItem, TransferRun, TransferSync};
use seismic_io::{
    global_plane, BatchCompatibility, BatchId, BufferLease, GlobalUrgency, IoPlane, LinkId,
    OwnerTag, PhysicalOpId, PlacementRequirement, PriorityClass, ScheduleKey, TransferHandle,
    TransferRequest, DOMAIN_DEVICE_VRAM,
    DOMAIN_HOST_RAM, LINK_COPY_D2H, LINK_COPY_H2D, LINK_STORAGE_NVME,
};
use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

/// Host RAM to device VRAM for prefill, staging and promotion.
pub(in crate::experts) const LINK_H2D: LinkId = LINK_COPY_H2D;

/// `IoPlane` Link ID for Device VRAM -> Host RAM write-back DMA (`WriteBack`).
pub(in crate::experts) const LINK_D2H: LinkId = LINK_COPY_D2H;

const HOST_DOMAIN: seismic_io::DomainId = DOMAIN_HOST_RAM;
const VRAM_DOMAIN: seismic_io::DomainId = DOMAIN_DEVICE_VRAM;

/// The longest one wait of the watch on the queue lasts before it looks
/// whether the load stopped: a bound, not a latency, as the batch's
/// completion ends the wait.
const BOUND: Duration = Duration::from_millis(50);

/// One run of a batch (`seismic::TransferRun`): `bytes` from `source` at
/// `source_offset` to `destination` at `destination_offset`, held by the
/// queue until its batch completes.
pub(in crate::experts) struct Run {
    pub source: Tensor,
    pub source_offset: u64,
    pub destination: Tensor,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// One 32-bit signal written on the transfer stream (`TransferItem::Signal`)
/// once every run before it in the same batch has landed.
pub(in crate::experts) struct Signal {
    pub word: Tensor,
    pub index: u64,
    pub value: i32,
}

/// One step of a [`Copies`] batch, in order: a DMA copy run or a stream signal.
pub(in crate::experts) enum BatchItem {
    Run(Run),
    Signal(Signal),
}

fn batch_bytes(items: &[BatchItem]) -> u64 {
    let total: u64 = items
        .iter()
        .map(|item| match item {
            BatchItem::Run(run) => run.bytes,
            BatchItem::Signal(_) => 4,
        })
        .sum();
    total.max(1)
}

/// Dispatch priority for queued DMA batches on [`Copies`], mapped directly onto
/// `seismic_io::ScheduleKey` (`Blocking` / `Prefetch` / `Background`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::experts) enum TransferPriority {
    Demand,
    PrefillFill,
    WriteBack,
    Promote,
    Stage { step: u64, layer: usize, p: f64 },
}

impl TransferPriority {
    /// Target `IoPlane` link (`LINK_D2H` for `WriteBack`, `LINK_H2D` otherwise).
    fn link(self) -> LinkId {
        match self {
            Self::WriteBack => LINK_D2H,
            Self::Demand | Self::PrefillFill | Self::Promote | Self::Stage { .. } => LINK_H2D,
        }
    }

    /// Convert to a total-ordered, NaN-free `seismic_io::ScheduleKey`.
    fn to_schedule_key(self, seq: u64) -> ScheduleKey {
        match self {
            Self::Demand | Self::PrefillFill => ScheduleKey::blocking(GlobalUrgency(0), 0, 0, seq),
            // Background VRAM->Host eviction (`LINK_D2H`) is high urgency on D2H
            // without tripping cross-link `Blocking` preemption on `LINK_STORAGE_NVME`.
            Self::WriteBack => ScheduleKey::streaming(GlobalUrgency(0), 0, 0, seq),
            Self::Stage { step, layer, p } => ScheduleKey::prefetch(
                GlobalUrgency(0),
                step,
                u16::try_from(layer).unwrap_or(u16::MAX),
                p,
                seq,
            ),
            Self::Promote => ScheduleKey::background(GlobalUrgency(0), seq),
        }
    }
}

/// Metadata attached to EVERY prefill scratch-fill batch (`PrefillFill`).
#[derive(Clone)]
pub(in crate::experts) struct PrefillBatch {
    pub layer: usize,
    pub sequence: u64,
    pub window: u64,
    pub generation: ScratchGenId,
    pub publish_sync: bool,
    /// Optional upstream fill queue fence that this
    /// transfer batch must wait on via `Transfer::copy_after` (e.g. before
    /// copying GPU-converted `ScratchRing -> Bank` seeds).
    pub wait_after: Option<TransferSync>,
    /// Optional additional fill queue fence to publish alongside this
    /// batch's own `TransferSync` when `publish_sync` is true and `wait_after`
    /// was not already chained onto the transfer stream.
    pub extra_sync: Option<TransferSync>,
}

/// Process-unique, so a different queue cannot accept a stale local index.
/// A ticket is retired by its single settlement owner or by cancellation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::experts) struct CopyTicket(std::num::NonZeroU64);

impl CopyTicket {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("copy ticket space exhausted");
        Self(std::num::NonZeroU64::new(id).expect("copy ticket starts at one"))
    }

    #[cfg(test)]
    pub(in crate::experts) fn fixture(id: u64) -> Self {
        Self(std::num::NonZeroU64::new(u64::MAX - id).unwrap())
    }
}

enum TicketState {
    Waiting(PhysicalOpId),
    Submitted,
    Landed,
    Refused(String),
    // Device-use fences on the tensors govern retirement after queue teardown.
    Quarantined { _items: Vec<BatchItem> },
}

struct QueuedPayload {
    ticket: CopyTicket,
    items: Vec<BatchItem>,
    stage_transfer: Option<TransferId>,
    prefill: Option<PrefillBatch>,
    handle: TransferHandle,
}

/// In-flight batch metadata: ticket, completion value, `IoPlane` batch id,
/// subscriber handle, held items, optional tracked `ExpertTransport` transfer
/// id.
struct RunningBatch {
    ticket: CopyTicket,
    value: u64,
    batch_id: BatchId,
    _handle: TransferHandle,
    items: Vec<BatchItem>,
    stage_transfer: Option<TransferId>,
}

/// Refusal permits a reservation to be returned. A failed submission or
/// wait does not prove that the device has stopped touching either end.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::experts) enum CopyFailure {
    Inactive,
    Refused(String),
    Quarantined(String),
}

impl std::fmt::Display for CopyFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inactive => f.write_str("foreign or retired copy ticket"),
            Self::Refused(reason) | Self::Quarantined(reason) => f.write_str(reason),
        }
    }
}

/// Queued transfers for one issuer sharing the process-wide admission ledger.
#[derive(Clone)]
pub(in crate::experts) struct Copies {
    inner: Arc<Inner>,
}

/// Process-unique owner tag generator so multiple `Copies` instances sharing
/// `seismic_io::global_plane()` never claim each other's ops.
static NEXT_COPIES_OWNER: AtomicU64 = AtomicU64::new(1);

struct Inner {
    owner: OwnerTag,
    plane: Arc<IoPlane>,
    _blocking_cleared_guard: seismic_io::BlockingClearedHookGuard,
    transfer: Transfer,
    events: Arc<Events>,
    /// Completion callbacks must not extend the lifetime of expert storage.
    transport: Weak<ExpertTransport>,
    state: Mutex<State>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Only unmanaged plane reservations belong to this owner. The
        // tensors below retain their own storage and device-use fences.
        self.plane.teardown_quarantined_for_owner(self.owner);
    }
}

#[derive(Default)]
struct State {
    /// Number of batches posted by this queue.
    posted: u64,
    /// Queued payloads keyed by `PhysicalOpId` (scheduling/order/preemption is
    /// owned exclusively by `IoPlane`).
    queued_by_op: HashMap<PhysicalOpId, QueuedPayload>,
    /// Live tickets, including completed batches awaiting settlement.
    tickets: HashMap<CopyTicket, TicketState>,
    /// Currently submitting batch `(ticket, started_at)` for diagnostics.
    issuing: Option<(CopyTicket, std::time::Instant)>,
    /// Highest ticket issued so far (for diagnostics).
    issued: u64,
    /// Issued batches awaiting hardware completion in stream order.
    running: VecDeque<RunningBatch>,
    /// Poisoned prefill generations (refused partial/final batch).
    poisoned_generations: HashMap<ScratchGenId, String>,
    /// Cancelled batches' items deferred to drop on the issuer thread (outside
    /// `residency` and `NoBlockingAllocationGuard`).
    cancelled: Vec<Vec<BatchItem>>,
    /// Terminal queue fault (after ambiguous/partial failure or wait fault).
    fault: Option<String>,
    stopped: bool,
}

impl State {
    fn closed(&self) -> Option<&str> {
        self.fault.as_deref()
            .or_else(|| self.stopped.then_some("copy issuer stopped"))
    }

    fn flight(&self) -> usize {
        self.queued_by_op.len() + usize::from(self.issuing.is_some()) + self.running.len()
            + self.fault.as_ref().map_or(0, |_| {
                self.tickets.values().filter(|t| matches!(t, TicketState::Quarantined { .. })).count()
            })
    }

    fn waiting(&self, ticket: CopyTicket) -> Option<PhysicalOpId> {
        match self.tickets.get(&ticket) {
            Some(TicketState::Waiting(op)) => Some(*op),
            _ => None,
        }
    }
}

impl Copies {
    /// Storage and copy queues coordinate pending demand on the same ledger.
    pub fn with_transport(transfer: Transfer, events: Arc<Events>, transport: Weak<ExpertTransport>) -> Self {
        Self::with_plane(Arc::clone(global_plane()), transfer, events, transport)
    }

    fn with_plane(
        plane: Arc<IoPlane>,
        transfer: Transfer,
        events: Arc<Events>,
        transport: Weak<ExpertTransport>,
    ) -> Self {
        let owner = OwnerTag(NEXT_COPIES_OWNER.fetch_add(1, Ordering::Relaxed));
        let weak_events = Arc::downgrade(&events);
        let blocking_cleared_guard = plane.register_issuer_wake(
            LINK_H2D,
            Arc::new(move || {
                if let Some(ev) = weak_events.upgrade() {
                    ev.notify();
                }
            }),
        );
        Self {
            inner: Arc::new(Inner {
                owner,
                plane,
                _blocking_cleared_guard: blocking_cleared_guard,
                transfer,
                events,
                transport,
                state: Mutex::default(),
            }),
        }
    }

    /// Underlying `seismic_io::IoPlane` single admission & contention owner.
    pub fn plane(&self) -> &Arc<IoPlane> {
        &self.inner.plane
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.state.lock().expect("the transfer queue's batches")
    }

    fn post(
        &self,
        priority: TransferPriority,
        items: Vec<BatchItem>,
        stage_transfer: Option<TransferId>,
        prefill: Option<PrefillBatch>,
    ) -> CopyTicket {
        let ticket = CopyTicket::new();
        let bytes = batch_bytes(&items);
        let link = priority.link();
        let dst_domain = if link == LINK_D2H { HOST_DOMAIN } else { VRAM_DOMAIN };
        let key = priority.to_schedule_key(ticket.0.get());

        // Hold `self.state()` across `plane.submit_owned` + `queued_by_op.insert`
        // (strict `Copies::state -> IoPlane` lock order) so `claim_next_from_plane`
        // can NEVER observe an op whose payload has not yet been inserted.
        {
            let mut state = self.state();
            // Formation may have reserved directory slots before the watch
            // faulted. Return a refused ticket so their owner can unwind them.
            state.posted += 1;
            if let Some(reason) = state.closed().map(str::to_owned) {
                state.tickets.insert(ticket, TicketState::Refused(reason));
                state.cancelled.push(items);
                drop(state);
                if let (Some(transport), Some(id)) = (self.transport(), stage_transfer) {
                    transport.cancel_unbegun_hint(id);
                }
                self.inner.events.notify();
                return ticket;
            }
            let handle = self
                .inner
                .plane
                .submit_owned(
                    TransferRequest {
                        link,
                        key,
                        bytes,
                        content_key: None,
                        placement: PlacementRequirement::FixedDestination,
                        compatibility: BatchCompatibility::Isolated,
                        src_lease: None,
                        dst_lease: BufferLease::unmanaged(
                            dst_domain,
                            NonNull::dangling(),
                            0,
                            0,
                            bytes as usize,
                            1,
                            0,
                        ),
                        direct: true,
                    },
                    self.inner.owner,
                )
                .expect("LINK_H2D/LINK_D2H submit succeeds");
            let op_id = handle.op_id;
            state.tickets.insert(ticket, TicketState::Waiting(op_id));
            state.queued_by_op.insert(
                op_id,
                QueuedPayload {
                    ticket,
                    items,
                    stage_transfer,
                    prefill,
                    handle,
                },
            );
        }
        self.inner.events.notify();
        ticket
    }

    /// Submit one blocking batch through the common issuer. The host
    /// cannot publish Ready until the driver completion watch retires it.
    pub fn copy_demand(&self, items: Vec<BatchItem>) -> Result<(), CopyFailure> {
        assert!(!items.is_empty());
        let ticket = self.post(TransferPriority::Demand, items, None, None);
        loop {
            let seen = self.inner.events.seen();
            if self.take_completed(ticket)? {
                return Ok(());
            }
            self.inner.events.wait(seen);
        }
    }

    /// Post a prefill scratch-fill DMA batch at `PriorityClass::Blocking`.
    pub fn post_prefill(&self, items: Vec<BatchItem>, prefill: PrefillBatch) -> Result<CopyTicket, String> {
        {
            let state = self.state();
            if let Some(fault) = state.closed() {
                return Err(fault.to_owned());
            }
            if let Some(reason) = state.poisoned_generations.get(&prefill.generation) {
                return Err(reason.clone());
            }
        }
        Ok(self.post(TransferPriority::PrefillFill, items, None, Some(prefill)))
    }

    /// Post an async D2H `ScratchRing -> HostTier` warming batch on `LINK_D2H`
    /// at `TransferPriority::WriteBack` (never blocks `PrefillFill` H2D).
    pub fn post_prefill_write_back(&self, items: Vec<BatchItem>) -> Result<CopyTicket, String> {
        {
            let state = self.state();
            if let Some(fault) = state.closed() {
                return Err(fault.to_owned());
            }
        }
        Ok(self.post(TransferPriority::WriteBack, items, None, None))
    }

    pub fn post_within<T>(
        &self,
        depth: usize,
        priority: TransferPriority,
        form: impl FnOnce() -> (Vec<Run>, T),
    ) -> Result<Option<(T, CopyTicket)>, String> {
        self.post_items_within(depth, priority, || {
            let (runs, formed) = form();
            (runs.into_iter().map(BatchItem::Run).collect(), formed)
        })
    }

    pub fn post_items_within<T>(
        &self,
        depth: usize,
        priority: TransferPriority,
        form: impl FnOnce() -> (Vec<BatchItem>, T),
    ) -> Result<Option<(T, CopyTicket)>, String> {
        self.post_tracked_within(depth, priority, || {
            let (items, formed) = form();
            (items, formed, None)
        })
    }

    pub fn post_tracked_within<T>(
        &self,
        depth: usize,
        priority: TransferPriority,
        form: impl FnOnce() -> (Vec<BatchItem>, T, Option<TransferId>),
    ) -> Result<Option<(T, CopyTicket)>, String> {
        assert!(depth > 0, "a transfer queue keeps a batch in flight");
        {
            let state = self.state();
            if let Some(fault) = state.closed() {
                return Err(fault.to_owned());
            }
            if state.flight() >= depth {
                return Ok(None);
            }
        }
        let (items, formed, stage_transfer) = form();
        Ok(Some((formed, self.post(priority, items, stage_transfer, None))))
    }

    /// Reprice an unbegun queued batch via `IoPlane`'s `TransferHandle::reprice`.
    pub fn reprice(&self, ticket: CopyTicket, priority: TransferPriority) -> bool {
        let state = self.state();
        let Some(op_id) = state.waiting(ticket) else {
            return false;
        };
        let payload = state.queued_by_op.get(&op_id).expect("waiting ticket owns a payload");
        payload.handle.reprice(priority.to_schedule_key(ticket.0.get()));
        true
    }

    /// Cancel an unbegun queued batch via `IoPlane` (zero bus debit; defers
    /// dropping tensor items to the issuer thread outside residency locks).
    pub fn cancel(&self, ticket: CopyTicket) -> bool {
        let stage_transfer = {
            let mut state = self.state();
            let Some(op_id) = state.waiting(ticket) else {
                return false;
            };
            state.tickets.remove(&ticket);
            let payload = state.queued_by_op.remove(&op_id).expect("waiting ticket owns a payload");
            // Detach from `IoPlane` while still holding `self.state()` (strict
            // `Copies::state -> IoPlane` lock order) so `claim_next_from_plane`
            // can never claim a cancelled op whose payload was already removed.
            // Backing tensor items are deferred to `state.cancelled` to drop
            // outside residency locks.
            payload.handle.detach();
            state.cancelled.push(payload.items);
            payload.stage_transfer
        };
        if let (Some(transport), Some(id)) = (self.transport(), stage_transfer) {
            transport.cancel_unbegun_hint(id);
        }
        self.inner.events.notify();
        true
    }

    /// Whether `ticket` has already begun issuing (not waiting in `IoPlane`).
    pub fn is_begun(&self, ticket: CopyTicket) -> bool {
        self.state().waiting(ticket).is_none()
    }

    /// Total batches posted and not yet complete.
    pub fn flight(&self) -> usize {
        self.state().flight()
    }

    /// Whether no batch is posted and not complete.
    pub fn idle(&self) -> bool {
        self.flight() == 0
    }

    #[cfg(test)]
    pub fn posted(&self) -> u64 {
        self.state().posted
    }

    /// Consume a successful receipt exactly once. Absence (cancelled,
    /// stale or foreign) can never certify completion. A fault keeps its
    /// identity and backing even if the caller retries settlement.
    pub fn take_completed(&self, ticket: CopyTicket) -> Result<bool, CopyFailure> {
        let mut state = self.state();
        match state.tickets.get(&ticket) {
            Some(TicketState::Waiting(_) | TicketState::Submitted) => Ok(false),
            Some(TicketState::Landed) => {
                state.tickets.remove(&ticket);
                Ok(true)
            }
            Some(TicketState::Refused(reason)) => Err(CopyFailure::Refused(reason.clone())),
            Some(TicketState::Quarantined { .. }) => Err(CopyFailure::Quarantined(
                state.fault.clone().expect("quarantine belongs to a faulted stream"),
            )),
            None => Err(CopyFailure::Inactive),
        }
    }

    /// Observed queue and completion state across issuers.
    pub fn describe(&self) -> String {
        let state = self.state();
        let h2d = self.inner.plane.link_ledger(LINK_H2D).unwrap_or_default();
        let d2h = self.inner.plane.link_ledger(LINK_D2H).unwrap_or_default();
        let nvme = self.inner.plane.link_ledger(LINK_STORAGE_NVME).unwrap_or_default();
        format!(
            "posted {}, {} waiting, issuing {:?}, issued through {}, running {:?}, \
             io_plane(h2d={}B, d2h={}B, nvme={}B, quarantined={}), refused {:?}, fault {:?}",
            state.posted,
            state.queued_by_op.len(),
            state.issuing.map(|(ticket, since)| (ticket, since.elapsed())),
            state.issued,
            state
                .running
                .iter()
                .map(|b| (b.ticket, b.value))
                .collect::<Vec<_>>(),
            h2d.total_in_flight_bytes(),
            d2h.total_in_flight_bytes(),
            nvme.total_in_flight_bytes(),
            h2d.quarantined_ops + d2h.quarantined_ops + nvme.quarantined_ops,
            state.tickets.iter().filter_map(|(ticket, status)| match status {
                TicketState::Refused(reason) => Some((ticket, reason)),
                _ => None,
            }).collect::<Vec<_>>(),
            state.closed(),
        )
    }

    /// Plane bookkeeping only. Removing a lease cannot certify device drain.
    #[cfg(test)]
    fn teardown_quarantined(&self) -> usize {
        self.inner.plane.teardown_quarantined_for_owner(self.inner.owner)
    }

    /// Start the issuer and completion-watch threads until `stopped` returns true.
    pub fn start(&self, stopped: impl Fn() -> bool + Send + Sync + 'static) -> Result<Vec<JoinHandle<()>>, String> {
        let stopped = Arc::new(stopped);
        let issuer = {
            let (copies, stopped) = (self.clone(), stopped.clone());
            seismic::threads::spawn("expert-copies-issue", move || {
                seismic_io::waited_on();
                copies.issue(&*stopped)
            })
            .map_err(|error| format!("the transfer queue's issuer: {error}"))?
        };
        let copies = self.clone();
        let watch = seismic::threads::spawn("expert-copies", move || {
            seismic_io::waited_on();
            copies.watch(&*stopped)
        })
        .map_err(|error| format!("the transfer queue's watch: {error}"))?;
        Ok(vec![issuer, watch])
    }

    fn transport(&self) -> Option<Arc<ExpertTransport>> {
        self.inner.transport.upgrade()
    }

    fn drain_stopped(&self) {
        let (remaining, cancelled, outstanding) = {
            let mut state = self.state();
            state.stopped = true;
            let reason = state.closed().expect("issuer stopped").to_owned();
            for status in state.tickets.values_mut() {
                if matches!(status, TicketState::Waiting(_)) {
                    *status = TicketState::Refused(reason.clone());
                }
            }
            let remaining: Vec<(Vec<BatchItem>, Option<TransferId>, Option<PrefillBatch>)> = state
                .queued_by_op
                .drain()
                .map(|(_, payload)| {
                    payload.handle.detach();
                    (payload.items, payload.stage_transfer, payload.prefill)
                })
                .collect();
            let cancelled = std::mem::take(&mut state.cancelled);
            (remaining, cancelled, !state.running.is_empty())
        };
        // The watch may already have exited. This is the last issuer
        // turn, so no driver submission can appear after this check.
        if outstanding {
            self.fault("copy issuer stopped before completion".into(), None);
        }
        drop(cancelled);
        let transport = self.transport();
        for (items, stage_transfer, prefill) in remaining {
            if let Some(transport) = &transport {
                if let Some(prefill) = &prefill {
                    transport.poison_prefill_generation(
                        prefill.generation,
                        prefill.sequence,
                        "copy issuer stopped".to_string(),
                    );
                }
                if let Some(id) = stage_transfer {
                    transport.cancel_unbegun_hint(id);
                }
            }
            drop(items);
        }
        if let Some(transport) = &transport {
            transport.drain_deferred_syncs();
        }
    }

    /// Claim the next admissible batch from `IoPlane`: checks `Blocking`
    /// `LINK_H2D` (`PrefillFill`), then `LINK_D2H` (`WriteBack`), then
    /// remaining staging and promotions. The bank already sized each batch
    /// and reserved its records. The ledger decides cross-owner priority.
    fn claim_next_from_plane(&self) -> Option<(BatchId, QueuedPayload)> {
        // Hold `self.state()` across `plane.claim_next_batch_for_owner` +
        // `queued_by_op.remove` (strict `Copies::state -> IoPlane` lock order),
        // eliminating both publish-before-insert and cancel-before-detach races
        // AND cross-instance claims on `global_plane()` by construction.
        let mut state = self.state();
        if state.closed().is_some() || state.queued_by_op.is_empty() {
            return None;
        }
        let h2d_has_blocking = self
            .inner
            .plane
            .link_ledger(LINK_H2D)
            .is_some_and(|l| l.queued_ops_by_class[PriorityClass::Blocking.index()] > 0);
        let order = if h2d_has_blocking {
            [LINK_H2D, LINK_D2H]
        } else {
            [LINK_D2H, LINK_H2D]
        };
        for link in order {
            // Every queue item is already a complete, isolated device batch.
            // A zero coalescing budget admits the head and no extra item.
            if let Some(claimed) = self.inner.plane.claim_next_batch_for_owner(
                link,
                self.inner.owner,
                0,
                0.0,
            ) {
                let op_id = claimed.ops[0].op_id;
                let payload = state
                    .queued_by_op
                    .remove(&op_id)
                    .expect("claimed op has payload in Copies");
                state.tickets.insert(payload.ticket, TicketState::Submitted);
                state.issuing = Some((payload.ticket, std::time::Instant::now()));
                return Some((claimed.batch_id, payload));
            }
        }
        None
    }

    /// The single issuer loop driven by `IoPlane`.
    fn issue(&self, stopped: &dyn Fn() -> bool) {
        let events = &self.inner.events;
        loop {
            let seen = events.seen();
            let stopped = stopped();
            let cancelled = {
                let mut state = self.state();
                if stopped || state.fault.is_some() {
                    drop(state);
                    self.drain_stopped();
                    events.notify();
                    return;
                }
                std::mem::take(&mut state.cancelled)
            };
            drop(cancelled);

            let Some((batch_id, payload)) = self.claim_next_from_plane() else {
                // The same event observes local posts, cancellations and
                // blocking demand cleared by other owners of any role.
                events.wait(seen);
                continue;
            };
            if let Some(prefill) = &payload.prefill {
                let poisoned = self.state().poisoned_generations.get(&prefill.generation).cloned();
                if let Some(reason) = poisoned {
                    self.refuse(batch_id, payload, reason);
                    events.notify();
                    continue;
                }
            }

            let items = payload.items
                .iter()
                .map(|item| match item {
                    BatchItem::Run(run) => TransferItem::Run(TransferRun {
                        source: &run.source,
                        source_offset: run.source_offset,
                        destination: &run.destination,
                        destination_offset: run.destination_offset,
                        bytes: run.bytes,
                    }),
                    BatchItem::Signal(signal) => TransferItem::Signal {
                        word: &signal.word,
                        index: signal.index,
                        value: signal.value,
                    },
                })
                .collect::<Vec<_>>();
            let wait_after = payload.prefill.as_ref().and_then(|p| p.wait_after.as_ref());
            let need_sync = payload.stage_transfer.is_some()
                || payload.prefill.as_ref().is_some_and(|p| p.publish_sync)
                || wait_after.is_some();

            // ZERO locks held across the driver call.
            let issued = if let Some(fence) = wait_after {
                self.inner
                    .transfer
                    .copy_after(&items, &[fence])
                    .map(|(value, sync)| (value, Some(sync)))
            } else if need_sync {
                self.inner
                    .transfer
                    .copy_synced(&items)
                    .map(|(value, sync)| (value, Some(sync)))
            } else {
                self.inner.transfer.copy(&items).map(|value| (value, None))
            };
            drop(items);

            self.finish_issue(batch_id, payload, issued);
            events.notify();
        }
    }

    fn refuse(&self, batch_id: BatchId, payload: QueuedPayload, reason: String) {
        self.inner.plane.refuse_before_issue(batch_id, reason.clone());
        if let Some(transport) = self.transport() {
            if let Some(id) = payload.stage_transfer {
                transport.cancel_unbegun_hint(id);
            }
            if let Some(prefill) = &payload.prefill {
                transport.poison_prefill_generation(prefill.generation, prefill.sequence, reason.clone());
            }
        }
        let mut state = self.state();
        if let Some(prefill) = &payload.prefill {
            state.poisoned_generations.entry(prefill.generation).or_insert_with(|| reason.clone());
        }
        state.issuing = None;
        state.issued = state.issued.max(payload.ticket.0.get());
        state.tickets.insert(payload.ticket, TicketState::Refused(reason));
    }

    fn finish_issue(
        &self,
        batch_id: BatchId,
        mut payload: QueuedPayload,
        issued: Result<(u64, Option<TransferSync>), TransferError>,
    ) {
        let (value, sync) = match issued {
            Ok(result) => result,
            Err(error) if error.refused_before_issue() => {
                return self.refuse(batch_id, payload, error.to_string());
            }
            Err(error) => {
                self.fault(error.to_string(), Some((batch_id, payload)));
                return;
            }
        };
        self.inner.plane.confirm_issued(batch_id, sync.as_ref().map(TransferSync::timeline_point));
        let transport = self.transport();
        // Publish before making this batch waitable. Transport rejects
        // publication and lookup once ended, including a racing head fault.
        // Dropping the last event can enter the driver, so keep it outside
        // the queue lock.
        if let (Some(transport), Some(id), Some(sync)) = (&transport, payload.stage_transfer, sync.as_ref()) {
            transport.attach_sync(id, sync.clone());
        }
        if let (Some(transport), Some(prefill), Some(sync)) =
            (&transport, payload.prefill.take().filter(|p| p.publish_sync), sync)
        {
            let mut syncs = vec![sync];
            syncs.extend(prefill.extra_sync);
            transport.publish_prefill_sync(
                prefill.layer, prefill.sequence, prefill.window, prefill.generation, syncs,
            );
        }
        let mut state = self.state();
        if let Some(fault) = &state.fault {
            // The head failed while the issuer was inside the driver.
            let reason = fault.clone();
            drop(state);
            self.fault(reason, Some((batch_id, payload)));
            return;
        }
        let QueuedPayload { ticket, items, stage_transfer, handle, .. } = payload;
        state.issuing = None;
        state.issued = state.issued.max(ticket.0.get());
        state.running.push_back(RunningBatch {
            ticket, value, batch_id, _handle: handle, items, stage_transfer,
        });
        drop(state);
        if let (Some(_), Some(transport)) = (stage_transfer, transport) {
            transport.drain_deferred_syncs();
        }
    }

    /// A partial submission or a lost wait invalidates every outstanding
    /// submission on this stream. Keep the first failure, including when
    /// the other thread returns from a driver call after the fault.
    fn fault(&self, reason: String, mut issuing: Option<(BatchId, QueuedPayload)>) {
        // A failed submission can still carry the last upstream event.
        let _prefill = issuing.as_mut().and_then(|(_, payload)| payload.prefill.take());
        let transport = self.transport();
        let mut state = self.state();
        let running = std::mem::take(&mut state.running);
        if let Some((_, payload)) = &issuing {
            state.issuing = None;
            state.issued = state.issued.max(payload.ticket.0.get());
        }
        let fault = state.fault.get_or_insert(reason).clone();
        if let Some(transport) = &transport {
            transport.end_serving(fault.clone());
        }
        let mut quarantine = |ticket, batch_id, stage_transfer, items| {
            self.inner.plane.quarantine_batch(batch_id, fault.clone());
            if let (Some(transport), Some(id)) = (&transport, stage_transfer) {
                transport.fault_transfer(id, fault.clone());
            }
            state.tickets.insert(ticket, TicketState::Quarantined { _items: items });
        };
        for b in running {
            quarantine(b.ticket, b.batch_id, b.stage_transfer, b.items);
        }
        if let Some((batch_id, payload)) = issuing {
            quarantine(payload.ticket, batch_id, payload.stage_transfer, payload.items);
        }
        drop(state);
        if let Some(transport) = transport {
            transport.drain_deferred_syncs();
        }
    }

    /// Completion watch loop: retires `Issued -> Retired` (or `Quarantined` on
    /// fault) on `IoPlane` and releases backing tensors outside locks.
    fn watch(&self, stopped: &dyn Fn() -> bool) {
        let events = &self.inner.events;
        loop {
            let seen = events.seen();
            if stopped() {
                return;
            }
            let earliest = {
                let state = self.state();
                if state.fault.is_some() {
                    return;
                }
                state.running.front().map(|b| b.value)
            };
            let Some(value) = earliest else {
                events.wait(seen);
                continue;
            };
            match self.inner.transfer.wait(value, BOUND) {
                Ok(false) => continue,
                result => self.finish_wait(result),
            }
            events.notify();
        }
    }

    fn finish_wait(&self, result: Result<bool, TransferError>) {
        match result {
            Ok(false) => {}
            Ok(true) => {
                let transport = self.transport();
                let mut state = self.state();
                if state.fault.is_some() {
                    return;
                }
                let batch = state.running.pop_front().expect("waited for the running head");
                if let (Some(id), Some(transport)) = (batch.stage_transfer, &transport) {
                    transport.complete_dma(id);
                }
                state.tickets.insert(batch.ticket, TicketState::Landed);
                drop(state);
                self.inner.plane.retire_issued(batch.batch_id);
                if let (Some(_), Some(transport)) = (batch.stage_transfer, transport) {
                    transport.drain_deferred_syncs();
                }
            }
            Err(error) => self.fault(error.to_string(), None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_io::TransferOutcome;
    use std::sync::atomic::AtomicBool;

    fn cpu_copies() -> (seismic::Device, Copies) {
        let devices = seismic::Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(seismic::BackendName::Cpu)
            .expect("open CPU device");
        let transfer = Transfer::new(&device).expect("CPU transfer");
        let events = Arc::new(Events::default());
        let copies = Copies::with_plane(IoPlane::new_default(), transfer, events, Weak::new());
        (device, copies)
    }

    fn lost_completion() -> TransferError {
        TransferError::Execution(seismic::ExecutionError::SubmissionFailed("lost fence".into()).unfenced())
    }

    #[test]
    fn copy_ticket_wait_fault_preserves_prior_outcomes_and_quarantines_late_issue() {
        use crate::experts::transport::{DestSlot, ExpertKey};

        let (device, mut copies) = cpu_copies();
        let transport = ExpertTransport::new_registry_only();
        Arc::get_mut(&mut copies.inner).unwrap().transport = Arc::downgrade(&transport);
        let charges = seismic::Charges::tally(&device);
        let claim = |slot: usize| {
            let dest = DestSlot { group: 0, slot };
            let id = transport.register_hint(ExpertKey { group: 0, layer: 0, expert: slot }, slot, dest);
            let word = Tensor::from_host(&charges, seismic::Element::i32(), &[1], &[0; 4]).unwrap();
            let storage = word.observe_storage();
            let items = vec![BatchItem::Signal(Signal { word, index: 0, value: 1 })];
            let ticket = copies.post(TransferPriority::PrefillFill, items, Some(id), None);
            let (batch, payload) = copies.claim_next_from_plane().unwrap();
            assert_eq!(ticket, payload.ticket);
            (batch, payload, (ticket, dest, storage))
        };
        let (batch, payload, (done, _, done_storage)) = claim(0);
        copies.finish_issue(batch, payload, Ok((1, None)));
        copies.finish_wait(Ok(false));
        assert_eq!(copies.take_completed(done), Ok(false));
        copies.finish_wait(Ok(true));
        assert_eq!(done_storage.charged_bytes(), None);

        let (batch, payload, (refused, slot, refused_storage)) = claim(1);
        copies.finish_issue(batch, payload, Err(TransferError::Run("bad view".into())));
        let refusal = copies.take_completed(refused);
        assert!(matches!(refusal, Err(CopyFailure::Refused(_))));
        assert!(transport.can_reuse_slot(slot));
        assert_eq!(refused_storage.charged_bytes(), None);

        // The issuer has left the lock to submit a third batch when the
        // head fails. A previously published prefill must also stop being usable.
        let (batch, payload, head) = claim(2);
        copies.finish_issue(batch, payload, Ok((2, None)));
        let (batch, payload, tail) = claim(3);
        copies.finish_issue(batch, payload, Ok((3, None)));
        let (batch, payload, late) = claim(4);
        let queued = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        transport.publish_prefill_sync(0, 7, 0, ScratchGenId(1), Vec::new());
        copies.finish_wait(Err(lost_completion()));
        assert!(transport.take_prefill_sync(0, 7, 0).is_err());
        assert_eq!(copies.take_completed(late.0), Ok(false));
        copies.finish_issue(batch, payload, Ok((4, None)));
        assert!(copies.claim_next_from_plane().is_none());
        copies.drain_stopped();
        assert!(matches!(copies.take_completed(queued), Err(CopyFailure::Refused(_))));
        assert_eq!(copies.take_completed(done), Ok(true));
        assert_eq!(copies.take_completed(refused), refusal);
        assert_eq!(copies.flight(), 3);
        assert_eq!(copies.teardown_quarantined(), 3);
        for (ticket, slot, storage) in [head, tail, late] {
            assert!(matches!(copies.take_completed(ticket), Err(CopyFailure::Quarantined(_))));
            assert!(transport.is_quarantined(slot));
            assert!(storage.charged_bytes().is_some());
        }
    }

    #[test]
    fn copy_ticket_cancellation_foreign_queue_and_repeated_settlement_never_succeed() {
        let (_device, copies) = cpu_copies();
        let (_, other) = cpu_copies();
        let cancelled = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        assert!(copies.cancel(cancelled));
        assert_eq!(copies.take_completed(cancelled), Err(CopyFailure::Inactive));
        let ticket = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let (batch, payload) = copies.claim_next_from_plane().unwrap();
        copies.finish_issue(batch, payload, Ok((1, None)));
        copies.finish_wait(Ok(true));
        assert_eq!(other.take_completed(ticket), Err(CopyFailure::Inactive));
        assert_eq!(copies.take_completed(ticket), Ok(true));
        assert_eq!(copies.take_completed(ticket), Err(CopyFailure::Inactive));
        assert!(copies.state().tickets.is_empty());
    }

    #[test]
    fn copy_ticket_shutdown_releases_plane_credits_without_claiming_completion() {
        let (_, copies) = cpu_copies();
        let plane = Arc::clone(copies.plane());
        let ticket = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let (batch, payload) = copies.claim_next_from_plane().unwrap();
        copies.finish_issue(batch, payload, Ok((1, None)));
        copies.drain_stopped();
        assert!(matches!(copies.take_completed(ticket), Err(CopyFailure::Quarantined(_))));
        let ledger = plane.link_ledger(LINK_H2D).unwrap();
        assert_eq!(ledger.total_in_flight_bytes(), 0);
        assert_eq!(ledger.total_completed_bytes(), 0);
        assert_eq!(plane.quarantined_lease_count(), 1);
        drop(copies);
        assert_eq!(plane.quarantined_lease_count(), 0);
    }

    #[test]
    fn copy_ticket_partial_issue_invalidates_outstanding_wait_and_closes_admission() {
        let (_device, copies) = cpu_copies();
        let head = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let (batch, payload) = copies.claim_next_from_plane().unwrap();
        copies.finish_issue(batch, payload, Ok((1, None)));
        let partial = copies.post(TransferPriority::WriteBack, Vec::new(), None, None);
        let (batch, payload) = copies.claim_next_from_plane().unwrap();
        copies.finish_issue(batch, payload, Err(lost_completion()));
        copies.finish_wait(Ok(true));
        for ticket in [head, partial] {
            assert!(matches!(copies.take_completed(ticket), Err(CopyFailure::Quarantined(_))));
        }
        assert!(copies.post_prefill_write_back(Vec::new()).is_err());
        assert_eq!(copies.teardown_quarantined(), 2);
    }

    /// Priority ordering (`PrefillFill > WriteBack > Stage { step, layer, p } > Promote`),
    /// `reprice`, and `cancel` enforced by `IoPlane` (never cancels an in-flight batch).
    #[test]
    fn priority_preemption_reprice_and_cancel_never_cancels_in_flight() {
        seismic::testing::setup_only();
        let (_dev, copies) = cpu_copies();
        let t_promote = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let t_stage_late = copies.post(
            TransferPriority::Stage { step: 5, layer: 2, p: 0.9 },
            Vec::new(),
            None,
            None,
        );
        let t_stage_l1_low = copies.post(
            TransferPriority::Stage { step: 4, layer: 1, p: 0.4 },
            Vec::new(),
            None,
            None,
        );
        let t_stage_l1_high = copies.post(
            TransferPriority::Stage { step: 4, layer: 1, p: 0.85 },
            Vec::new(),
            None,
            None,
        );
        let t_stage_l0 = copies.post(
            TransferPriority::Stage { step: 4, layer: 0, p: 0.3 },
            Vec::new(),
            None,
            None,
        );
        let t_wb = copies.post(TransferPriority::WriteBack, Vec::new(), None, None);
        let t_prefill = copies.post(TransferPriority::PrefillFill, Vec::new(), None, None);

        // PrefillFill (`Blocking` on H2D) preempts WriteBack, Stage, and Promote.
        let (b_prefill, p_prefill) = copies.claim_next_from_plane().expect("prefill claimed");
        assert_eq!(p_prefill.ticket, t_prefill);
        copies.inner.plane.confirm_issued(b_prefill, None);
        copies.inner.plane.retire_issued(b_prefill);

        // WriteBack (`Streaming` on D2H) preempts all Stage and Promote batches.
        let (b_wb, p_wb) = copies.claim_next_from_plane().expect("wb claimed");
        assert_eq!(p_wb.ticket, t_wb);
        assert!(!copies.cancel(t_wb), "cannot cancel a batch already claimed/submitting");
        copies.inner.plane.confirm_issued(b_wb, None);
        copies.inner.plane.retire_issued(b_wb);

        // Reprice `t_stage_late` to step 4, layer 0, p = 0.95 -> jumps ahead of `t_stage_l0`.
        assert!(copies.reprice(
            t_stage_late,
            TransferPriority::Stage { step: 4, layer: 0, p: 0.95 }
        ));
        let (b1, p1) = copies.claim_next_from_plane().expect("repriced stage");
        assert_eq!(p1.ticket, t_stage_late);
        copies.inner.plane.confirm_issued(b1, None);
        copies.inner.plane.retire_issued(b1);

        let (b2, p2) = copies.claim_next_from_plane().expect("stage l0");
        assert_eq!(p2.ticket, t_stage_l0);
        copies.inner.plane.confirm_issued(b2, None);
        copies.inner.plane.retire_issued(b2);

        // Cancel `t_stage_l1_low` while queued -> succeeds, removes from IoPlane.
        assert!(copies.cancel(t_stage_l1_low));
        assert!(!copies.cancel(t_stage_l1_low));

        // Remaining order: `t_stage_l1_high` (`Prefetch`) before `t_promote` (`Background`).
        let (b3, p3) = copies.claim_next_from_plane().expect("stage l1 high");
        assert_eq!(p3.ticket, t_stage_l1_high);
        copies.inner.plane.confirm_issued(b3, None);
        copies.inner.plane.retire_issued(b3);

        let (b4, p4) = copies.claim_next_from_plane().expect("promote");
        assert_eq!(p4.ticket, t_promote);
        copies.inner.plane.confirm_issued(b4, None);
        copies.inner.plane.retire_issued(b4);

        assert!(copies.claim_next_from_plane().is_none());
        let h2d = copies.plane().link_ledger(LINK_H2D).unwrap();
        let d2h = copies.plane().link_ledger(LINK_D2H).unwrap();
        assert_eq!(h2d.total_in_flight_bytes(), 0);
        assert_eq!(d2h.total_in_flight_bytes(), 0);
    }

    #[test]
    fn blocking_and_background_transfers_share_credits_and_drain_cleanly() {
        let (device, copies) = cpu_copies();
        let charges = seismic::Charges::tally(&device);
        let src = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &[42, 0, 0, 0, 99, 0, 0, 0]).unwrap();
        let dst = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &[0u8; 8]).unwrap();

        let plane = copies.plane();
        let (handle, batch) = plane.claim_direct_blocking(LINK_H2D, 8, true).unwrap();
        assert_eq!(plane.link_ledger(LINK_H2D).unwrap().submitting_bytes, 8);
        let items = [TransferItem::Run(TransferRun {
            source: &src,
            source_offset: 0,
            destination: &dst,
            destination_offset: 0,
            bytes: 8,
        })];
        let (_, sync) = copies.inner.transfer.copy_synced(&items).expect("blocking DMA");
        let fence = Some(sync.timeline_point());
        plane.confirm_issued(batch, fence);
        assert!(sync.is_reached().unwrap());
        assert_eq!(handle.outcome(), None);
        assert_eq!(plane.link_ledger(LINK_H2D).unwrap().total_in_flight_bytes(), 8);
        assert!(plane.quote(LINK_H2D, 2 * 1024 * 1024).is_none());

        plane.retire_issued(batch);
        assert_eq!(handle.outcome(), Some(TransferOutcome::Completed { fence }));
        let ledger = plane.link_ledger(LINK_H2D).unwrap();
        assert_eq!(ledger.total_in_flight_bytes(), 0);
        assert_eq!(ledger.completed_bytes_by_class[PriorityClass::Blocking.index()], 8);

        // Start issuer + watch threads, post background copy, and verify clean shutdown.
        let stopped = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stopped);
        let threads = copies.start(move || stop_flag.load(Ordering::Acquire)).unwrap();
        // Distinguish a newly fenced demand batch from the direct copy
        // above. Both carriers must be visible before any later submission.
        copies.copy_demand([0, 4].map(|offset| BatchItem::Run(Run {
            source: src.clone(),
            source_offset: offset,
            destination: dst.clone(),
            destination_offset: 4 - offset,
            bytes: 4,
        })).into()).expect("tier demand copy");
        assert_eq!(dst.read_to_host().unwrap(), [99, 0, 0, 0, 42, 0, 0, 0]);
        let ticket = copies.post(
            TransferPriority::Promote,
            vec![BatchItem::Run(Run {
                source: src,
                source_offset: 0,
                destination: dst,
                destination_offset: 0,
                bytes: 8,
            })],
            None,
            None,
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !copies.take_completed(ticket).unwrap() {
            assert!(std::time::Instant::now() < deadline, "promote copy timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        stopped.store(true, Ordering::Release);
        copies.inner.events.notify();
        for t in threads {
            t.join().expect("thread exited cleanly");
        }
        let ledger = plane.link_ledger(LINK_H2D).unwrap();
        assert_eq!(ledger.total_in_flight_bytes(), 0);
        assert_eq!(ledger.completed_bytes_by_class[PriorityClass::Blocking.index()], 16);
        assert_eq!(ledger.completed_bytes_by_class[PriorityClass::Background.index()], 8);
        assert_eq!(copies.teardown_quarantined(), 0);
    }

    #[test]
    fn blocking_prefill_preempts_promotion_and_teardown_is_owner_scoped() {
        let (device, copies) = cpu_copies();
        let plane = copies.plane();
        let other = Copies::with_plane(
            Arc::clone(plane),
            Transfer::new(&device).unwrap(),
            Arc::new(Events::default()),
            Weak::new(),
        );
        let background = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        for queue in [&copies, &other] {
            let ticket = queue.post(TransferPriority::PrefillFill, Vec::new(), None, None);
            let (batch, payload) = queue.claim_next_from_plane().expect("blocking prefill");
            assert_eq!(payload.ticket, ticket);
            plane.confirm_issued(batch, None);
            plane.quarantine_batch(batch, "device fault after issue");
            assert!(matches!(payload.handle.outcome(), Some(TransferOutcome::Quarantined(_))));
        }
        assert!(copies.cancel(background));
        let ledger = plane.link_ledger(LINK_H2D).unwrap();
        assert_eq!(ledger.total_in_flight_bytes(), 0);
        assert_eq!(ledger.quarantined_ops, 2);
        assert_eq!(plane.quarantined_lease_count(), 2);
        assert_eq!(copies.teardown_quarantined(), 1);
        assert_eq!(plane.quarantined_lease_count(), 1);
        assert_eq!(other.teardown_quarantined(), 1);
        assert_eq!(plane.quarantined_lease_count(), 0);
    }

    /// Stage 3 + regression guard (Causes A & B):
    /// - `TransferPriority::WriteBack` (`Streaming`) never trips cross-link
    ///   `Blocking` preemption on `LINK_STORAGE_NVME`.
    /// - Queued storage demand preempts speculative copies and wakes them
    ///   when cleared, without claiming a particular physical topology.
    #[test]
    fn cross_link_storage_blocking_preempts_h2d_speculative_on_shared_plane() {
        seismic::testing::setup_only();
        let devices = seismic::Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(seismic::BackendName::Cpu)
            .expect("open CPU device");
        let transfer = Transfer::new(&device).expect("CPU transfer");
        let shared_plane = IoPlane::new_default();
        let events = Arc::new(Events::default());
        let copies = Copies::with_plane(
            Arc::clone(&shared_plane),
            transfer,
            Arc::clone(&events),
            Weak::new(),
        );

        // 1. WriteBack (`Streaming` on `LINK_D2H`) must NEVER trip cross-link
        //    `Blocking` preemption on `LINK_STORAGE_NVME`, even on a saturated bus.
        let t_wb = copies.post(TransferPriority::WriteBack, Vec::new(), None, None);
        assert!(
            !shared_plane.has_coupled_blocking_waiting(LINK_STORAGE_NVME),
            "WriteBack must not trip cross-link Blocking preemption on LINK_STORAGE_NVME"
        );
        assert!(copies.cancel(t_wb));
        let t_bg_unsat = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let (bid_unsat, payload_unsat) = copies
            .claim_next_from_plane()
            .expect("no pending storage demand");
        assert_eq!(payload_unsat.ticket, t_bg_unsat);
        shared_plane.confirm_issued(bid_unsat, None);
        shared_plane.retire_issued(bid_unsat);
        let t_bg = copies.post(TransferPriority::Promote, Vec::new(), None, None);
        let storage_blocking = shared_plane
            .submit(TransferRequest {
                link: LINK_STORAGE_NVME,
                key: ScheduleKey::blocking(GlobalUrgency(0), 1, 0, 2),
                bytes: 2 * 1024 * 1024,
                content_key: None,
                placement: PlacementRequirement::FixedDestination,
                compatibility: BatchCompatibility::Isolated,
                src_lease: None,
                dst_lease: BufferLease::unmanaged(
                    DOMAIN_HOST_RAM,
                    NonNull::dangling(),
                    0,
                    0,
                    2 * 1024 * 1024,
                    4096,
                    0,
                ),
                direct: true,
            })
            .unwrap();

        assert!(
            copies.claim_next_from_plane().is_none(),
            "H2D Background promote must yield while Blocking NVMe is queued"
        );

        assert!(shared_plane.quote(LINK_STORAGE_NVME, 2 * 1024 * 1024).is_none());
        assert!(shared_plane.quote(LINK_H2D, 2 * 1024 * 1024).is_none());

        // Drop (cancel) the Blocking NVMe read -> H2D Promote is immediately admitted!
        drop(storage_blocking);
        let (bid, payload) = copies
            .claim_next_from_plane()
            .expect("H2D promote admitted once Blocking NVMe clears");
        assert_eq!(payload.ticket, t_bg);
        shared_plane.confirm_issued(bid, None);
        shared_plane.retire_issued(bid);

        assert_eq!(shared_plane.link_ledger(LINK_H2D).unwrap().total_in_flight_bytes(), 0);
        assert_eq!(shared_plane.link_ledger(LINK_D2H).unwrap().total_in_flight_bytes(), 0);
    }

    /// Regression test for `expert-copies-issue` panic ("claimed op has payload
    /// in Copies"): hammers concurrent `post` + `reprice` + `cancel` + live
    /// `issue`/`watch` threads across TWO independent `Copies` instances sharing
    /// one `IoPlane`, proving neither publish-before-insert, cancel-before-detach,
    /// nor cross-instance claim can occur.
    #[test]
    fn concurrent_post_cancel_reprice_across_two_copies_on_shared_plane() {
        let devices = seismic::Devices::discover(&[]).expect("discover devices");
        let device = devices
            .open_backend(seismic::BackendName::Cpu)
            .expect("open CPU device");
        let charges = seismic::Charges::tally(&device);
        let src = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
        let dst = seismic::Tensor::from_host(&charges, seismic::Element::i32(), &[2], &[0u8; 8]).unwrap();

        let shared_plane = IoPlane::new_default();
        let copies_a = Copies::with_plane(
            Arc::clone(&shared_plane),
            Transfer::new(&device).expect("CPU transfer A"),
            Arc::new(Events::default()),
            Weak::new(),
        );
        let copies_b = Copies::with_plane(
            Arc::clone(&shared_plane),
            Transfer::new(&device).expect("CPU transfer B"),
            Arc::new(Events::default()),
            Weak::new(),
        );

        let stopped = Arc::new(AtomicBool::new(false));
        let stop_a = Arc::clone(&stopped);
        let stop_b = Arc::clone(&stopped);
        let threads_a = copies_a.start(move || stop_a.load(Ordering::Acquire)).unwrap();
        let threads_b = copies_b.start(move || stop_b.load(Ordering::Acquire)).unwrap();

        let mut tickets_a = Vec::new();
        let mut tickets_b = Vec::new();
        for i in 0..200u64 {
            let ta = copies_a.post(
                if i % 3 == 0 {
                    TransferPriority::Promote
                } else {
                    TransferPriority::Stage { step: i, layer: 0, p: 0.7 }
                },
                vec![BatchItem::Run(Run {
                    source: src.clone(),
                    source_offset: 0,
                    destination: dst.clone(),
                    destination_offset: 0,
                    bytes: 8,
                })],
                None,
                None,
            );
            let tb = copies_b.post(
                TransferPriority::WriteBack,
                vec![BatchItem::Run(Run {
                    source: src.clone(),
                    source_offset: 0,
                    destination: dst.clone(),
                    destination_offset: 0,
                    bytes: 8,
                })],
                None,
                None,
            );
            if i % 4 == 0 {
                copies_a.reprice(ta, TransferPriority::Stage { step: 0, layer: 0, p: 0.99 });
            }
            if i % 5 == 0 {
                let _ = copies_a.cancel(ta);
            } else {
                tickets_a.push(ta);
            }
            if i % 7 == 0 {
                let _ = copies_b.cancel(tb);
            } else {
                tickets_b.push(tb);
            }
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        for &t in &tickets_a {
            while !copies_a.take_completed(t).unwrap() {
                assert!(std::time::Instant::now() < deadline, "copies_a ticket {t:?} timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        for &t in &tickets_b {
            while !copies_b.take_completed(t).unwrap() {
                assert!(std::time::Instant::now() < deadline, "copies_b ticket {t:?} timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        stopped.store(true, Ordering::Release);
        copies_a.inner.events.notify();
        copies_b.inner.events.notify();
        for t in threads_a.into_iter().chain(threads_b) {
            t.join().expect("thread exited cleanly without panic");
        }
        assert_eq!(shared_plane.link_ledger(LINK_H2D).unwrap().total_in_flight_bytes(), 0);
        assert_eq!(shared_plane.link_ledger(LINK_D2H).unwrap().total_in_flight_bytes(), 0);
        assert_eq!(shared_plane.link_ledger(LINK_H2D).unwrap().total_in_flight_bytes(), 0);
        assert_eq!(shared_plane.link_ledger(LINK_D2H).unwrap().total_in_flight_bytes(), 0);
    }

    /// Proof cases #1, #2, and #4 end-to-end on `ExpertTransport` + `Copies`.
    #[test]
    fn delayed_fill_overlapping_readers_and_cancellation_slot_reuse_safety() {
        use crate::experts::transport::{DestSlot, ExpertKey, ExpertTransport, ScratchGenId, SourceRef};

        let transport = ExpertTransport::new_registry_only();

        let producer_transport = Arc::clone(&transport);
        let producer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            producer_transport.publish_prefill_sync(2, 10, 0, ScratchGenId(1), Vec::new());
        });
        let got = transport.take_prefill_sync(2, 10, 0).expect("delayed prefill sync");
        assert_eq!(got.generation, ScratchGenId(1));
        assert!(got.syncs.is_empty());
        producer.join().unwrap();

        let key_unbegun = ExpertKey { group: 0, layer: 1, expert: 3 };
        let slot_unbegun = DestSlot { group: 0, slot: 1 };
        let unbegun_id = transport.register_hint(key_unbegun, 11, slot_unbegun);
        assert!(!transport.can_reuse_slot(slot_unbegun));
        assert!(transport.cancel_unbegun_hint(unbegun_id));
        assert!(transport.can_reuse_slot(slot_unbegun));

        let key_live = ExpertKey { group: 0, layer: 1, expert: 7 };
        let src_live = SourceRef { tier_record: 22, generation: 2 };
        let slot_live = DestSlot { group: 0, slot: 2 };
        let live_id = transport.register_in_flight_hint(key_live, src_live, slot_live, None);
        assert!(!transport.cancel_unbegun_hint(live_id));
        let joined1 = transport.join_by_key(key_live, src_live).expect("reader 1");
        let joined2 = transport.join_by_key(key_live, src_live).expect("reader 2");
        assert!(!transport.can_reuse_slot(slot_live));

        transport.complete_dma(live_id);
        assert!(!transport.try_release_hint_slot(slot_live));
        assert!(!transport.can_reuse_slot(slot_live));

        joined1.lease.cancel();
        assert!(!transport.can_reuse_slot(slot_live));

        joined2.lease.release();
        assert!(transport.can_reuse_slot(slot_live));
        assert!(transport.try_release_hint_slot(slot_live));
    }

    #[test]
    fn submitting_refusal_releases_storage_but_partial_issue_quarantines_it() {
        let plane = IoPlane::new_default();
        let (before, batch) = plane.claim_direct_blocking(LINK_H2D, 4096, true).unwrap();
        plane.refuse_before_issue(batch, "no work issued");
        assert!(matches!(before.outcome(), Some(TransferOutcome::RefusedBeforeIssue(_))));
        assert_eq!(plane.link_ledger(LINK_H2D).unwrap().total_in_flight_bytes(), 0);
        assert_eq!(plane.quarantined_lease_count(), 0);

        let (partial, batch) = plane.claim_direct_blocking(LINK_H2D, 4096, true).unwrap();
        plane.quarantine_batch(batch, "tail refused after first copy");
        assert!(matches!(partial.outcome(), Some(TransferOutcome::Quarantined(_))));
        let ledger = plane.link_ledger(LINK_H2D).unwrap();
        assert_eq!(ledger.submitting_bytes, 0);
        assert_eq!(ledger.total_in_flight_bytes(), 0);
        assert_eq!(ledger.total_completed_bytes(), 0);
        assert_eq!(plane.quarantined_lease_count(), 1);
        assert_eq!(plane.teardown_quarantined(), 1);
    }
}

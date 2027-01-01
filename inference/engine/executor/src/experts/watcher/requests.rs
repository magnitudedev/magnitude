//! The request service: the one owner of noticing what the device asks and
//! answering it. It takes each layer's decode requests (file misses) and
//! scratch requests and rounds, and the hint rings, and serves them through
//! residency's methods (`residency`), never waiting inside one: each
//! request waits on its own slot of the exchange (`experts::exchange`),
//! carried a step further at each pass its events allow, so a scratch round
//! awaiting its arrival or its experts never holds back a decode request,
//! nor another layer's round.
//!
//! The device's request is a word it writes, which the host sees only by
//! reading it: where kernels wait in place (CUDA, Metal, the CPU) nothing
//! announces it, so while a step that may ask anything runs, the service
//! looks again within a bounded rest ([`IDLE`] backing off to `MAX_IDLE_POLL`)
//! of its last look: the one poll of serving, which the hardware forces. Each
//! turn looks at the decode requests first, before residency's lock: the look
//! posts each request's reads with no decision of residency's before them
//! (`decode::Look`), and the pass under the lock then serves what it took.
//! Everything else it waits for is an event of the load (a landing's or a
//! read's end, a copy's completion, a step's begin or end), which ends the
//! rest at once. Where parks are submission boundaries (Vulkan) the device's
//! words are the host's only at a park, and the parks' keeper announces each
//! change it sees: there the service never polls.

use super::decode::{Began, Decode, Look, Posted};
use super::liveness;
use super::residency::{Residency, lock, lock_counted};
use super::scratch::Pending;
use super::Shared;
use crate::experts::ExchangeTable;
use crate::experts::yielding::Yielding;
use magnitude_kernels::constants;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The longest the request service rests between two looks at the
/// device's words while a step that may ask anything runs (module
/// documentation). A request waits at worst one rest and one pass to be
/// noticed. Measured (an M4 Pro, 64k, 2026-10-25): this rest sleeps
/// 33.6 µs and a miss's notice averages ~18 µs, ~1.6% of a ~1.1 ms miss,
/// while the service spins on no memory the device uses. Its thread's
/// rests are precise (`seismic_io::waited_on`): no timer slack lengthens them.
pub(super) const IDLE: Duration = Duration::from_micros(20);

/// A poller's rest now, as others read it: the exchange's watchdog bounds an
/// answer by it (`liveness::Answers::longest`).
#[derive(Clone, Default)]
pub(super) struct Rested(Arc<AtomicU64>);

impl Rested {
    /// A fixed rest, for pollers with a constant bound ([`IDLE`]).
    pub(super) fn fixed(duration: Duration) -> Self {
        Self(Arc::new(AtomicU64::new(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX))))
    }

    /// Publish the poller's current bounded rest.
    pub(super) fn set(&self, duration: Duration) {
        self.0.store(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
    }

    /// The rest the poller last set.
    pub(super) fn get(&self) -> Duration {
        Duration::from_nanos(self.0.load(Ordering::Relaxed))
    }
}

/// First backoff step during non-decode spans (`Poll::Backoff`): reached after
/// `BACKOFF_AFTER_EMPTY_POLLS` empty polls (~320 µs) and held through normal
/// inter-layer prefill gaps (~100 ms) so active prefill bursts pay at most
/// 200 µs notice latency.
const MAX_IDLE_POLL: Duration = Duration::from_micros(200);
/// Sustained-stall poll ceiling: reached smoothly only after >100 ms of
/// continuous empty polls with zero events, reducing `pthread_cond_timedwait`
/// hammering from 5,000 Hz to 200 Hz during long stalls while resetting
/// immediately to [`IDLE`] on any event or progress.
const MAX_STALL_POLL: Duration = Duration::from_millis(5);
const BACKOFF_AFTER_EMPTY_POLLS: u32 = 16;
/// Empty polls spent at [`MAX_IDLE_POLL`] (~100 ms) before ramping smoothly
/// toward [`MAX_STALL_POLL`].
const STALL_RAMP_START_POLLS: u32 = BACKOFF_AFTER_EMPTY_POLLS + 500;
/// Empty polls per doubling step during the sustained-stall ramp.
const STALL_RAMP_STEP_POLLS: u32 = 64;

/// Bounded poll rest for `empty_polls` consecutive idle turns in `Poll::Backoff`.
fn backoff_rest(empty_polls: u32) -> Duration {
    if empty_polls <= BACKOFF_AFTER_EMPTY_POLLS {
        return IDLE;
    }
    if empty_polls <= STALL_RAMP_START_POLLS {
        return MAX_IDLE_POLL;
    }
    let steps = (empty_polls - STALL_RAMP_START_POLLS - 1) / STALL_RAMP_STEP_POLLS + 1;
    let shift = steps.min(6);
    let micros = (MAX_IDLE_POLL.as_micros() as u64).saturating_mul(1u64 << shift);
    Duration::from_micros(micros).min(MAX_STALL_POLL)
}
/// On Windows, `SleepConditionVariableSRW` rounds sub-millisecond
/// `Condvar::wait_timeout_while` sleeps up to 1 ms (~1.5–2 ms actual sleep).
/// During active decode (`Poll::Decode`), yield for up to this window after
/// progress or an event so inter-layer `FILE_REQUEST`s keep the [`IDLE`]
/// (20 µs) cadence, then park via `events.wait_at_most` on longer quiet spans.
#[cfg(target_os = "windows")]
const WINDOWS_DECODE_YIELD_WINDOW: Duration = Duration::from_micros(500);

/// Polling cadence for [`Requests::serve`]: during active decode we stay at
/// [`IDLE`] (20 µs) so inter-layer compute gaps (~1–2 ms) never trigger the
/// 200 µs backoff; during long prefill/clearing spans we allow backoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Poll {
    Off,
    Decode,
    Backoff,
}

/// The request service: what it serves through, and its own state.
pub(super) struct Requests {
    residency: Arc<Yielding<Residency>>,
    shared: Arc<Shared>,
    /// Path 0 link copier handle (`Copier` is `Clone` and posts lock-free to
    /// `Copies`'s priority queue without ever blocking on CUDA), so
    /// `Residency::rings()` dispatches `HINT_LEADS=2` DMA staging immediately
    /// after resolving live hints instead of waiting for `Residency::keep`'s
    /// background `TURN`.
    copier: Option<super::Copier>,
    /// Held by its thread through each pass, beside residency's lock: the
    /// exchange's watchdog reads it ([`Service::report`]).
    service: Arc<Mutex<Service>>,
}

/// The request service's own state: its look at the decode requests, the
/// misses waiting, immutable per-layer scratch tables (so scratch arrival
/// observation runs outside `residency`'s lock), and per layer the scratch
/// request being served.
pub(super) struct Service {
    look: Look,
    decode: Decode,
    scratch_tables: Vec<ExchangeTable>,
    window_rounds: u64,
    /// Per layer, the scratch request taken and not yet served whole: a
    /// layer's requests are served in step order, one at a time, as the
    /// device runs their rounds.
    pending: Vec<Option<Pending>>,
    /// The service's rest ([`IDLE`] while a step runs; waits on events when
    /// idle), for the exchange's watchdog.
    rested: Rested,
}

impl Service {
    /// Its rest now, for the exchange's watchdog.
    pub(super) fn rested(&self) -> Rested {
        self.rested.clone()
    }

    /// What the service waits on, for the exchange's watchdog: each decode
    /// miss waiting, and each layer's scratch request in serving, by stage.
    pub(super) fn report(&self) -> String {
        let pending = self
            .pending
            .iter()
            .enumerate()
            .filter_map(|(layer, pending)| pending.as_ref().map(|pending| format!("layer {layer}: {}", pending.describe())))
            .collect::<Vec<_>>();
        format!("decode {}; scratch [{}]", self.decode.describe(), pending.join("; "))
    }
}

impl Requests {
    pub(super) fn new(residency: Arc<Yielding<Residency>>, shared: Arc<Shared>, copier: Option<super::Copier>) -> Self {
        let service = {
            let held = lock(&residency);
            let layers = held.core.layers.len();
            Service {
                look: Look::new(&held.core, held.prefetch.staging.clone()),
                decode: Decode::new(),
                scratch_tables: held.core.layers.iter().map(|layer| layer.scratch.clone()).collect(),
                window_rounds: held.core.extents.window_rounds,
                pending: (0..layers).map(|_| None).collect(),
                rested: Rested::fixed(IDLE),
            }
        };
        Self { residency, shared, copier, service: Arc::new(Mutex::new(service)) }
    }

    /// Its state, as the exchange's watchdog reads it.
    pub(super) fn service(&self) -> Arc<Mutex<Service>> {
        self.service.clone()
    }

    /// The service's thread: a look then a pass on every event, and while
    /// a step that may ask anything runs where kernels wait in place, within
    /// its rest of the last ([`Rest`]: a turn that changed nothing is a
    /// look's price, and each request and round it took a notice); a pass
    /// that progressed is an event itself
    /// (residency reads what it changed). Once serving ended, each pass
    /// refuses what the device waits on instead, and nothing is looked at.
    /// Every device and every completing step waits on this thread, so a
    /// panic while serving must not end it: it is recorded before
    /// residency's lock is released, and the state it left is never served
    /// from again.
    pub(super) fn serve(self) {
        let events = self.shared.events().clone();
        let residency = self.residency.clone();
        let rested = self.service.lock().expect("the request service is never left by a panic").rested();
        let mut ended = Instant::now();
        let mut empty_polls: u32 = 0;
        #[cfg(target_os = "windows")]
        let mut decode_active_since = Instant::now();
        #[cfg(target_os = "windows")]
        let mut prev_poll = Poll::Off;
        loop {
            let seen = events.seen();
            if self.shared.life.stopping() {
                return;
            }
            // Poll completed prefill `Pass` signals outside `residency`'s lock
            // and `NoBlockingAllocationGuard` so CUDA event teardown never runs
            // under a mutex. Do NOT call `end_serving` yet: apply drained
            // lifecycle events (including `Quarantined`) under `residency`
            // first so `ScratchRing` never drops a quarantine.
            let (completed_passes, pass_error) = self.shared.transport.poll_completed_passes();
            // The look runs once the service is counted waiting for
            // residency, so the keeper starts no job before its pass.
            let began = Began { ended, looked: Instant::now() };
            let mut posted = Vec::new();
            let mut scratch_arrived = Vec::new();
            let (progressed, polls) = {
                let mut held = lock_counted(&residency, || {
                    let (p, s) = self.look(began);
                    posted = p;
                    scratch_arrived = s;
                });
                let released_passes = apply_polled_passes(
                    &mut *held,
                    &self.shared,
                    &completed_passes,
                    pass_error,
                );
                // When the pass holds residency, for the read timeline: the
                // look's requests wait for it, their reads already running.
                for request in &posted {
                    seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("held"), request.sequence, (request.layer as i64, 0, 0));
                }
                let mut service = self.service.lock().expect("the request service is never left by a panic");
                let mut progressed = released_passes
                    | match self.shared.life.ended() {
                        // Serving ended: each request the look posted is given
                        // up, its reads' staging freed as they end, and refused.
                        Some(_) => {
                            let held = &mut *held;
                            let gave_up = posted.into_iter().fold(false, |gave_up, request| request.give_up(&mut held.core, &held.prefetch, &self.shared) | gave_up);
                            liveness::refuse(&held.core, &self.shared) | gave_up
                        }
                        None => self.pass(&mut service, &mut held, posted, &mut scratch_arrived, released_passes),
                    };
                if self.shared.life.ended().is_none()
                    && !held.rehoming
                    && self.shared.parks.settled()
                    && !self.shared.steps.scratch_running()
                    && !residency.has_waiters()
                {
                    // Yield `Residency` to any waiting `DecodeReactor` before
                    // running ring/prefetch/promotion maintenance, re-acquiring
                    // as a foreground holder so `Residency::keep` can never
                    // starve `expert-requests`.
                    held = held.yield_to_waiters(&residency);
                    if self.shared.life.ended().is_none() && !held.rehoming {
                        progressed |= held.rings(&self.shared, service.look.served(), progressed, self.copier.as_ref());
                    }
                }
                (progressed, self.polls(&held))
            };
            ended = Instant::now();
            if progressed {
                empty_polls = 0;
                #[cfg(target_os = "windows")]
                {
                    decode_active_since = ended;
                    prev_poll = polls;
                }
                rested.set(IDLE);
                events.notify();
                continue;
            }
            match polls {
                Poll::Decode => {
                    empty_polls = 0;
                    rested.set(IDLE);
                    #[cfg(target_os = "windows")]
                    {
                        if prev_poll != Poll::Decode || events.seen() != seen {
                            decode_active_since = ended;
                        }
                        if ended.saturating_duration_since(decode_active_since) < WINDOWS_DECODE_YIELD_WINDOW {
                            events.wait_at_most_yielding(seen, IDLE);
                        } else {
                            events.wait_at_most(seen, IDLE);
                            if events.seen() != seen {
                                decode_active_since = Instant::now();
                            }
                        }
                    }
                    #[cfg(not(target_os = "windows"))]
                    events.wait_at_most(seen, IDLE);
                }
                Poll::Backoff => {
                    if events.seen() != seen {
                        empty_polls = 0;
                    } else {
                        empty_polls = empty_polls.saturating_add(1);
                    }
                    let rest = backoff_rest(empty_polls);
                    rested.set(rest);
                    events.wait_at_most(seen, rest);
                }
                Poll::Off => {
                    empty_polls = 0;
                    rested.set(IDLE);
                    events.wait(seen);
                    #[cfg(target_os = "windows")]
                    {
                        decode_active_since = Instant::now();
                    }
                }
            }
            #[cfg(target_os = "windows")]
            {
                prev_poll = polls;
            }
        }
    }

    /// The decode requests the device posted since the last look, each
    /// absent expert's read submitted (`Look::look`), and any pending scratch
    /// arrivals observed on `Service::scratch_tables` outside `residency`'s
    /// lock: none once serving ended.
    fn look(&self, began: Began) -> (Vec<Posted>, Vec<Option<Instant>>) {
        let _no_alloc = seismic::memory::enter_no_blocking_allocation();
        if self.shared.life.ended().is_some() {
            return (Vec::new(), Vec::new());
        }
        let mut service = self.service.lock().expect("the request service is never left by a panic");
        let posted = service.look.look(&self.shared, began);
        let arrived = service
            .pending
            .iter()
            .enumerate()
            .map(|(layer, pending)| match pending {
                Some(Pending::Arriving { at, window, .. }) => {
                    let lane = constants::ROUND_LANE(*window * service.window_rounds);
                    service.scratch_tables[layer].requested(at.point.sequence, lane).then(Instant::now)
                }
                _ => None,
            })
            .collect();
        (posted, arrived)
    }

    /// Whether the device's words are polled while a step runs: where kernels
    /// wait in place, while a step runs that may emit NVMe `FILE_REQUEST`s
    /// (`!all_resolved`) or run a scratch prompt group (`scratch_running`);
    /// and under `tier_copy_dma`, while a scratch prompt group runs or clears
    /// so `poll_completed_passes` and `settle_prefill_copies` keep retiring
    /// `Pass(L)` completions and `PrefillFill` DMA batches even when parks
    /// are kept at submission boundaries.
    fn polls(&self, residency: &Residency) -> Poll {
        if self.shared.life.ended().is_some() {
            return Poll::Off;
        }
        let steps = &self.shared.steps;
        let should_poll = (!self.shared.parks.kept()
            && steps.in_flight() > 0
            && (!residency.all_resolved() || steps.scratch_running()))
            || residency.scratch.clearing()
            || (residency.core.extents.tier_copy_dma && steps.in_flight() > 0 && steps.scratch_running());
        if !should_poll {
            return Poll::Off;
        }
        if steps.decode_running() {
            Poll::Decode
        } else {
            Poll::Backoff
        }
    }

    /// One pass: the misses waiting resumed, the conveyor carried, then
    /// each layer's requests served in step order (`posted`, the look's)
    /// and the hints read. A route publishes its request and the next
    /// layer's hints at once, and the look submitted the request's reads
    /// before this pass, so they reach the readers before any read of those
    /// hints, and a ring whose hinted layer's request is noticed is
    /// decided, not read (`Prefetch::rings`). True when it changed anything;
    /// each scratch round that arrived is counted `noticed`.
    fn pass(
        &self,
        service: &mut Service,
        residency: &mut Residency,
        posted: Vec<Posted>,
        scratch_arrived: &mut [Option<Instant>],
        released_passes: bool,
    ) -> bool {
        // A panic of the executor's work, or the device lost under the
        // parks, ends serving, as the service's own panic does.
        if let Some(reason) = self.shared.fault() {
            self.shared.end_serving(reason);
        }
        if residency.rehoming {
            return false;
        }
        // A growth's slots joined since are landed into and hinted into
        // from this pass on.
        let joined = residency.join();
        // Settle `PrefillFill` DMA batches on `Copies` (prefill `Pass` GPU
        // reader lifecycle events were already applied in `apply_polled_passes`).
        let mut released = released_passes
            | residency.scratch.settle_prefill_copies(&mut residency.core, &self.shared);
        // If an active prompt group is waiting to acquire its lent records
        // while promotions, write-backs, or deferred demand landings are
        // recorded as moving, settle completed `LinkMover` copies, cancel any
        // unbegun copies targeting `0..lent`, and post queued write-backs here
        // on the foreground thread so a prompt lease can never deadlock behind
        // background `Residency::keep` starvation or lost wakeups.
        if residency.scratch.awaiting_lease(&residency.core) && residency.core.directory.moving() {
            let progress = residency.prefetch.reached();
            if let Some(copier) = &self.copier {
                released |= residency.link.settle(
                    &mut residency.core,
                    &mut residency.ledger,
                    &self.shared,
                    copier,
                    progress,
                );
                if self.shared.life.ended().is_none() {
                    released |= residency.link.cancel_unbegun_lent(&mut residency.core, copier);
                    released |= residency.link.post_backs(
                        &mut residency.core,
                        &self.shared,
                        copier,
                    );
                }
            } else {
                released |= super::link::LinkMover::drain_directory(
                    &mut residency.core,
                    &self.shared,
                    progress,
                );
            }
        }
        let mut refilled = if residency.core.extents.tier_copy_dma && residency.core.directory.refill_short() {
            residency.refill_tier()
        } else {
            false
        };
        if residency.core.extents.tier_copy_dma
            && residency.scratch.has_held_demand()
            && residency.core.directory.needs_scratch_dma_reclaim()
        {
            refilled |= residency.reclaim_for_scratch_dma();
        }
        if residency.core.extents.tier_copy_dma && residency.scratch.awaiting_lease(&residency.core) {
            refilled |= residency.free_graces();
        }
        // The misses waiting for a tier or staging record, or a read
        // ahead's landing.
        let resumed = service.decode.resume(residency.serving());
        // A served group's reads that landed move on, ahead of its rounds.
        let conveyed = residency.scratch.convey(&mut residency.core, &self.shared);
        let served = self.serve_requests(
            service,
            residency,
            posted,
            scratch_arrived,
        );
        // Dispatch any write-backs newly queued by `Scratch::publish`,
        // `convey`, `serve_async_dma`, or `claim_scratch` on this same
        // foreground pass so a prompt lease never stalls waiting for
        // `Residency::keep` to wake up and post `Back { batch: None }`.
        let mut posted_backs = false;
        if let Some(copier) = &self.copier {
            if self.shared.life.ended().is_none()
                && residency.scratch.awaiting_lease(&residency.core)
                && !residency.core.directory.backs_queued().is_empty()
            {
                posted_backs = residency.link.post_backs(
                    &mut residency.core,
                    &self.shared,
                    copier,
                );
            }
        }
        joined | released | refilled | resumed | conveyed | served | posted_backs
    }

    /// Each layer's decode and scratch requests, served in step order. What the
    /// host alone holds (a scratch request taken, its rounds, the decode
    /// requests the look took, `posted`) is carried every pass. Whether it
    /// served any.
    fn serve_requests(
        &self,
        service: &mut Service,
        residency: &mut Residency,
        posted: Vec<Posted>,
        scratch_arrived: &mut [Option<Instant>],
    ) -> bool {
        let parked = self.shared.parks.parked();
        let tier_copy_dma = residency.core.extents.tier_copy_dma;
        let layers = residency.core.layers.len();
        let mut progressed = false;
        let mut posted = posted.into_iter().peekable();
        for layer in 0..layers {
            // The look's requests, by layer: their reads already run, and
            // what decides their landings follows (the device's progress to
            // the request, `Residency::advance` — including reserve refill so
            // newly settled landings unmapped into the reserve are restamped
            // and readied by this park before the request is answered — and a
            // tier record each).
            while let Some(request) = posted.next_if(|request| request.layer == layer) {
                let at = self.shared.steps.at(request.sequence, layer, layers);
                residency.advance(at.point);
                service.decode.serve(request, at, residency.serving());
                progressed = true;
            }
            if parked || tier_copy_dma {
                progressed |= residency.publish(layer);
            }
            let arrived = scratch_arrived.get_mut(layer).and_then(Option::take);
            progressed |= self.scratch(service, residency, layer, arrived);
        }
        assert!(posted.next().is_none(), "the look takes requests of the load's layers, in order");
        progressed
    }

    /// Carry layer `layer`'s scratch requests, in step order, as far as
    /// each goes without waiting: one arriving is served once its round 0
    /// arrives (requests its lane of the step's scratch slot), which parks
    /// behind the backs of the group's steps before it there, so the device
    /// is then past them; then served round by round (`Scratch::carry`).
    /// Once one arrives every front of the layer has run, so every request
    /// of the layer is taken then: the layer is served whole before the
    /// next, whose requests wait on its backs. A step that ended before its
    /// round 0 arrived (a device error) fails its request. Whether any
    /// moved.
    fn scratch(&self, service: &mut Service, residency: &mut Residency, layer: usize, mut pre_arrived: Option<Instant>) -> bool {
        let layers = residency.core.layers.len();
        let mut moved = false;
        loop {
            let pending = match service.pending[layer].take() {
                Some(pending) => pending,
                None => match residency.scratch.unserved(&self.shared, layer) {
                    Some((place, window, sequence)) => Pending::Arriving {
                        at: self.shared.steps.at(sequence, layer, layers),
                        place,
                        window,
                    },
                    None => return moved,
                },
            };
            let serve = match pending {
                Pending::Served(serve) => serve,
                Pending::Arriving { at, place, window } => {
                    let sequence = at.point.sequence;
                    if residency.core.extents.tier_copy_dma {
                        if self.shared.steps.ended(sequence) {
                            residency.scratch.unarrived(at, place, window, &mut residency.core, &self.shared);
                            moved = true;
                            continue;
                        }
                        if !residency.scratch.can_arrive_async(layer, at.point.group, place) {
                            service.pending[layer] = Some(Pending::Arriving { at, place, window });
                            return moved;
                        }
                        residency.publish(layer);
                        if window == 0 {
                            residency.advance(at.point);
                        } else {
                            residency.advance_window();
                        }
                        moved = true;
                        let Some(serve) = residency.scratch.arrived(at, place, window, Instant::now(), &mut residency.core, &self.shared) else {
                            continue;
                        };
                        serve
                    } else {
                        let lane = constants::ROUND_LANE(window * service.window_rounds);
                        let arrived = match pre_arrived.take() {
                            Some(arrived) => arrived,
                            None => {
                                if !service.scratch_tables[layer].requested(sequence, lane) {
                                    if !self.shared.steps.ended(sequence) {
                                        service.pending[layer] = Some(Pending::Arriving { at, place, window });
                                        return moved;
                                    }
                                    residency.scratch.unarrived(at, place, window, &mut residency.core, &self.shared);
                                    moved = true;
                                    continue;
                                }
                                Instant::now()
                            }
                        };
                        residency.publish(layer);
                        if window == 0 {
                            residency.advance(at.point);
                        } else {
                            residency.advance_window();
                        }
                        moved = true;
                        // While the device arrived, the layers the group published
                        // since may have taken the request's tier with its layer.
                        let Some(serve) = residency.scratch.arrived(at, place, window, arrived, &mut residency.core, &self.shared) else {
                            continue;
                        };
                        serve
                    }
                }
            };
            let Residency { scratch, core, prefetch, ledger, .. } = residency;
            let (serve, carried) = scratch.carry(serve, core, prefetch, ledger, &self.shared);
            moved |= carried;
            if let Some(serve) = serve {
                service.pending[layer] = Some(Pending::Served(serve));
                return moved;
            }
        }
    }
}

/// Apply drained prefill `Pass` reader lifecycle events under `residency`
/// BEFORE ending serving on any `pass_error`.
///
/// Ordering matters: a failed GPU `Pass` poll emits `PassReaderEvent::Quarantined`
/// alongside `Some(error)`. Applying the events first guarantees `ScratchRing`
/// always quarantines the generation (even if `Registered` + `Closed` +
/// `Quarantined` arrived together in the same poll) before `end_serving`
/// switches the request loop to the ended-serving branch.
fn apply_polled_passes(
    residency: &mut Residency,
    shared: &Shared,
    completed_passes: &[crate::experts::transport::PassReaderEvent],
    pass_error: Option<String>,
) -> bool {
    let Residency { scratch, core, .. } = residency;
    apply_polled_passes_with(
        || scratch.release_passes(completed_passes, core),
        pass_error,
        |reason| shared.end_serving(reason),
    )
}

fn apply_polled_passes_with(
    apply_events: impl FnOnce() -> bool,
    pass_error: Option<String>,
    end_serving: impl FnOnce(String),
) -> bool {
    let released = apply_events();
    if let Some(error) = pass_error {
        end_serving(format!("a prefill pass failed: {error}"));
    }
    released
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression test (`m8ked4`): a failed GPU `Pass` poll emits
    /// `PassReaderEvent::Quarantined` alongside `Some(error)`. Drained pass
    /// lifecycle events MUST be applied before `end_serving` runs so
    /// `Quarantined` is never skipped by the ended-serving branch.
    #[test]
    fn failed_gpu_pass_poll_applies_quarantined_before_end_serving() {
        use crate::experts::transport::{PassKey, PassReaderEvent, ReaderId, ScratchGenId};

        let key = PassKey {
            generation: ScratchGenId(1),
            group: 1,
            layer: 0,
            set_start: 0,
            window: 0,
        };
        let events = vec![
            PassReaderEvent::Registered { key, reader: ReaderId(1) },
            PassReaderEvent::Closed { key },
            PassReaderEvent::Quarantined { key },
        ];
        let order = std::cell::RefCell::new(Vec::<&'static str>::new());
        let saw_quarantined = std::cell::Cell::new(false);
        let ended_reason = std::cell::RefCell::new(None::<String>);

        let released = apply_polled_passes_with(
            || {
                assert!(ended_reason.borrow().is_none(), "lifecycle events must run before end_serving");
                for &event in &events {
                    if matches!(event, PassReaderEvent::Quarantined { .. }) {
                        saw_quarantined.set(true);
                    }
                }
                order.borrow_mut().push("apply_events");
                false
            },
            Some("cuEventSynchronize failed".into()),
            |reason| {
                assert!(saw_quarantined.get(), "Quarantined must be applied before end_serving");
                order.borrow_mut().push("end_serving");
                *ended_reason.borrow_mut() = Some(reason);
            },
        );

        assert!(!released);
        assert_eq!(*order.borrow(), vec!["apply_events", "end_serving"]);
        assert_eq!(
            ended_reason.borrow().as_deref(),
            Some("a prefill pass failed: cuEventSynchronize failed")
        );
    }

    #[test]
    fn backoff_rest_preserves_burst_latency_and_ramps_smoothly_during_long_stalls() {
        assert_eq!(backoff_rest(0), IDLE);
        assert_eq!(backoff_rest(BACKOFF_AFTER_EMPTY_POLLS), IDLE);
        assert_eq!(backoff_rest(BACKOFF_AFTER_EMPTY_POLLS + 1), MAX_IDLE_POLL);
        assert_eq!(backoff_rest(STALL_RAMP_START_POLLS), MAX_IDLE_POLL);
        assert_eq!(backoff_rest(STALL_RAMP_START_POLLS + 1), Duration::from_micros(400));
        assert_eq!(backoff_rest(STALL_RAMP_START_POLLS + STALL_RAMP_STEP_POLLS + 1), Duration::from_micros(800));
        assert_eq!(backoff_rest(u32::MAX), MAX_STALL_POLL);
        // Monotonic non-decreasing across the full range.
        let mut prev = Duration::ZERO;
        for polls in [0, 1, 16, 17, 516, 517, 581, 645, 709, 773, 10_000, u32::MAX] {
            let cur = backoff_rest(polls);
            assert!(cur >= prev, "non-monotonic backoff at {polls}: {cur:?} < {prev:?}");
            assert!(cur <= MAX_STALL_POLL);
            prev = cur;
        }
    }
}

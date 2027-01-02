//! The host's side of the streamed entries' parks where a park is a
//! submission boundary (Vulkan: `seismic::BackendName::parks_in_kernels` is
//! false), the one way the device waits for the host there: the Vulkan spec makes
//! no host write visible to running work, nor the device's writes to the
//! host before its submission ends.
//!
//! A graph places a park node (`seismic::timeline::Park`) before each
//! call that waits on a slot of the exchange (`experts::exchange`): a
//! decode layer's landing launch (`routed_land`, its file slot), a scratch
//! round's launch (`routed_round`, its round's lane) and a sited
//! combine's sum (`routed_down_sited`, `routed_output_sited`, its site
//! slot); and a publication (`seismic::timeline::Publish`) right after a site
//! request (`routed_site_request`), so the CPU pool reads the request while
//! the device's hits run, before the sum's park. Every node binds the
//! load's one park timeline (`NativeGraphBindings::set_park`). Where
//! kernels wait in place (Metal, CUDA) a node binds nothing and takes no
//! value, nothing is registered, and the kernels spin on their slots.
//!
//! Where parks are boundaries, a run takes the timeline's next values when
//! it is queued, in the order of the device's one queue, so the device
//! reaches them in order, and each park and publication is registered here
//! with its value ([`Parks::register`], [`Parks::publish`]). At a park the
//! device stops before the call, its every write before visible to the
//! host, until the host raises the timeline past it. A registered park is
//! answered by the exchange's one rule, the kernels' own
//! (`ExchangeTable::answered`): once its slot is not requested for its step (the
//! call waits for nothing) or holds the step's answer or failure. A wait
//! whose request is its arrival (a scratch round's) stores it in its kernel
//! after the park, too late for the host: the keeper stores it as the device
//! reaches the park, its realization of the wait's first act. A park is
//! answered once the host can read its slot's request: once the device is
//! parked at it, or, for a sited combine's, once the device reached its
//! site request's publication ([`Parks::published`]), so the CPU's answer
//! (or a request for nothing) opens the park before the device reaches it
//! and the device runs on through it. The device's queue holds the one
//! submission behind the first shut gate (`seismic`'s Vulkan hold), which
//! starts as the gate is raised. Each answer is monotone by construction:
//! parks are answered strictly in value order, each only once its request
//! is the host's to read, so no answer opens a later park.
//!
//! Every answerer of a slot (a landing's file answer, the watcher's round
//! answers and failures, the CPU pool's site answers, which the pool
//! announces through its gate, `site::SiteGate`) settles the parks at once,
//! so an answer opens its park with no thread between. The keeper, a thread
//! of its own, settles what no answer does (a park whose slot was answered
//! before the device reached it, or one that waits for nothing). While the
//! head is unreached it looks again within its own rest (`requests::Rest`,
//! priced on its own looks and the arrivals they found, rested precisely:
//! `seismic_io::waited_on`), as the request service looks at the device's
//! words where kernels wait in place: the one poll of serving, which the
//! hardware forces here too. A blocking wait on the timeline
//! (`vkWaitSemaphores`) returns 25 to 97 µs after the device reached the
//! value on GB10 (`seismic_vulkan`'s `the_keepers_wait_is_measured`), and a
//! landing launch's or a round's request is the host's only from then.
//! Otherwise the keeper waits on the parks' changes.
//!
//! While the device runs between parks its writes are not visible to the
//! host, so the request service reads the device's words only while the
//! device is parked ([`Parks::parked`]), which it learns from the load's
//! events: the device newly parked at a head no answer opens yet, and a
//! round's arrival, are each one event, so where parks are boundaries the
//! service never polls. A park answered as the device reaches it waits on
//! no host job and is no event, so a decode whose parks wait for nothing
//! wakes no other thread. The CPU
//! pool takes a site request only once the device reached its publication
//! ([`Parks::published`]), which the graph places right after the request
//! and before the combine's park: the one point the request is the host's
//! to read, and one the device reaches without the host.

use super::Step;
use super::requests::{IDLE, Rested};
use magnitude_kernels::constants;
use crate::experts::ExchangeTable;
use crate::experts::events::Events;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Upper bound on timed wait notice latency reported to the exchange watchdog
/// (`10 * IDLE`), preserving the watchdog's `rested` guarantee while
/// [`Keeping`] adapts the micro-spin budget to measured layer duration.
const MAX_POLL: Duration = Duration::from_micros(200);

/// Bounded slice for blocking [`seismic::Timeline::wait`] calls (`vkWaitSemaphores`
/// on Vulkan) while a park head is unreached after the initial micro-spin.
/// Arrival wakes directly on the device timeline signal (~25–97 µs on Vulkan,
/// bypassing OS timer-tick quantization such as Windows' 15.625 ms 64 Hz tick);
/// the slice only bounds shutdown/retire re-check latency when the device never
/// reaches `target`.
const UNREACHED_WAIT_SLICE: Duration = Duration::from_millis(5);

/// Which park of a streamed layer: which slot of the exchange its call
/// waits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParkKind {
    /// The decode landing launch (`routed_land`): the file slot.
    Land,
    /// A scratch round's launch (`routed_round`), by its round: its
    /// lane of the scratch slot, which its arrival requests.
    Round(u64),
    /// A sited combine's wait for the CPU's answer (`routed_down_sited`,
    /// `routed_output_sited`): the site slot.
    Site,
}

impl ParkKind {
    /// The kind's name in a trace of the work that waited at it
    /// (`seismic::ParkAnswer::park`).
    fn label(self) -> &'static str {
        match self {
            Self::Land => "landing launch",
            Self::Round(_) => "scratch round",
            Self::Site => "sited combine",
        }
    }
}

/// A park of a graph: its streamed layer (the bank's index) and kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParkSite {
    pub layer: usize,
    pub kind: ParkKind,
}

/// A streamed layer's tables of the exchange its parks wait on: its file
/// and scratch tables, and its site's, where it has a site.
pub(in crate::experts) struct ParkLayer {
    pub file: ExchangeTable,
    pub scratch: ExchangeTable,
    pub site: Option<ExchangeTable>,
}

impl ParkLayer {
    /// The lane `kind` waits on, and whether its request is its arrival;
    /// none for a site park of a layer without a site, which waits for
    /// nothing.
    fn lane(&self, kind: ParkKind) -> Option<(&ExchangeTable, u64, bool)> {
        match kind {
            ParkKind::Land => Some((&self.file, 0, false)),
            ParkKind::Round(round) => Some((&self.scratch, constants::ROUND_LANE(round), true)),
            ParkKind::Site => self.site.as_ref().map(|site| (site, 0, false)),
        }
    }

    /// Whether a wait of `step`'s at this layer ended on its still pulse,
    /// before its answer ([`ExchangeTable::expired`]): its landing launch's,
    /// any round's, or its sited combine's.
    ///
    /// # Panics
    /// When a kernel found a state the protocol never reaches at this layer
    /// ([`ExchangeTable::violated`]).
    fn expired(&self, step: u64) -> bool {
        let any = |lane_is: &dyn Fn(&ExchangeTable, u64) -> bool| {
            [&self.file, &self.scratch]
                .into_iter()
                .chain(self.site.as_ref())
                .any(|table| (0..table.table().lanes()).any(|lane| lane_is(table, lane)))
        };
        // A step that unwinds from this panic reads it again as it drops:
        // reported, not asserted twice.
        let violated = any(&|table, lane| table.violated(step, lane));
        if std::thread::panicking() {
            if violated {
                eprintln!("a kernel found a state the exchange protocol never reaches at step {step}");
            }
        } else {
            assert!(!violated, "a kernel found a state the exchange protocol never reaches at step {step}");
        }
        any(&|table, lane| table.expired(step, lane))
    }
}

/// A registered park: its value, its step and its site.
#[derive(Clone, Copy)]
struct Pending {
    value: u64,
    sequence: Step,
    site: ParkSite,
}

/// Adaptive poll state while a head is unreached ([`Parks::look`]):
/// scales its micro-spin budget (`dt / 4`) and condvar backoff ceiling
/// (`dt / 2`, clamped within `[IDLE, IDLE * 10]`) from the measured
/// inter-park layer duration `dt`, publishing the current bound to `rested`
/// for the exchange watchdog.
struct Keeping {
    empty_polls: u32,
    rested: Rested,
    last_arrival: Option<Instant>,
    measured_layer: Option<Duration>,
}

impl Keeping {
    fn new(rested: Rested) -> Self {
        rested.set(IDLE);
        Self {
            empty_polls: 0,
            rested,
            last_arrival: None,
            measured_layer: None,
        }
    }

    fn reset(&mut self) {
        let now = Instant::now();
        if let Some(prev) = self.last_arrival {
            let dt = now.saturating_duration_since(prev);
            if !dt.is_zero() {
                self.measured_layer = Some(match self.measured_layer {
                    Some(prev_dt) => Duration::from_secs_f64(
                        0.75 * prev_dt.as_secs_f64() + 0.25 * dt.as_secs_f64(),
                    ),
                    None => dt,
                });
            }
        }
        self.last_arrival = Some(now);
        self.empty_polls = 0;
        self.rested.set(IDLE);
    }

    fn active_spin_budget(&self) -> Duration {
        #[cfg(target_os = "macos")]
        {
            Duration::ZERO
        }
        #[cfg(not(target_os = "macos"))]
        {
            let cap = self.max_poll_bound();
            match self.measured_layer {
                Some(dt) => (dt / 4).min(cap),
                None => IDLE,
            }
        }
    }

    fn max_poll_bound(&self) -> Duration {
        let ceiling = IDLE.saturating_mul(10);
        match self.measured_layer {
            Some(dt) => (dt / 2).clamp(IDLE, ceiling),
            None => ceiling,
        }
    }

    fn backoff_polls(&self) -> u32 {
        let idle_ns = IDLE.as_nanos().max(1);
        match self.measured_layer {
            Some(dt) => ((dt.as_nanos() / idle_ns) as u32).clamp(1, 16),
            None => 1,
        }
    }

    fn next_rest(&mut self) -> Duration {
        self.empty_polls = self.empty_polls.saturating_add(1);
        let rest = if self.empty_polls <= self.backoff_polls() {
            IDLE
        } else {
            self.max_poll_bound()
        };
        self.rested.set(rest);
        rest
    }
}

#[cfg(test)]
mod m20_keeping_tests {
    use super::*;

    #[test]
    fn keeping_adapts_spin_and_poll_to_measured_layer_duration() {
        let mut keeping = Keeping::new(Rested::fixed(IDLE));
        // Unmeasured defaults to IDLE active spin (disabled on macOS).
        #[cfg(target_os = "macos")]
        assert_eq!(keeping.active_spin_budget(), Duration::ZERO);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(keeping.active_spin_budget(), IDLE);
        // Fast 80 µs layer -> 20 µs active spin (0 on macOS), 40 µs max poll.
        keeping.measured_layer = Some(Duration::from_micros(80));
        #[cfg(target_os = "macos")]
        assert_eq!(keeping.active_spin_budget(), Duration::ZERO);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(keeping.active_spin_budget(), Duration::from_micros(20));
        assert_eq!(keeping.max_poll_bound(), Duration::from_micros(40));
        // Slow 2 ms prefill layer -> capped at 10 * IDLE (200 µs).
        keeping.measured_layer = Some(Duration::from_millis(2));
        assert_eq!(keeping.max_poll_bound(), IDLE.saturating_mul(10));
    }
}

/// Where settling stopped: what the parks wait on next.
enum Stop {
    /// Nothing is registered.
    Empty,
    /// The head waits for the device to reach this timeline value: the head's
    /// own, or its site request's publication's while that is unreached.
    Unreached(u64),
    /// The device is parked at the head, which took this value, and its
    /// slot is unanswered.
    Unanswered(u64),
}

/// What one settling did: the parks it took to answer, as the value of the
/// last (the caller answers it, which opens every one before it) and the
/// site of the first (the one the device waits at, if any does), whether it
/// is an event for the load (`announces`), and where it stopped.
struct Settled {
    answer: Option<(u64, ParkSite)>,
    announces: bool,
    stop: Stop,
}

struct State {
    pending: VecDeque<Pending>,
    /// The value of the last head announced as parked unanswered: each such
    /// park is one event, however many settlings see it.
    announced: u64,
    /// Whether the load stopped: the keeper ends.
    stopped: bool,
}

/// The load's parks: its timeline, the registered parks not yet answered,
/// in the device's order, and each site slot's last publication.
pub(crate) struct Parks {
    /// Whether a park binds operations on the load's device: none where
    /// kernels wait in place, so nothing registers and no keeper runs.
    pub(super) kept: bool,
    #[cfg(test)]
    test_kept: std::sync::atomic::AtomicU8,
    timeline: seismic::Timeline<seismic::timeline::Parks>,
    layers: Vec<ParkLayer>,
    state: Mutex<State>,
    /// What the keeper waits on while the head is parked or none is
    /// registered: a registration, an answer, a retirement or the load
    /// stopping, each of which may change what it waits for.
    changed: Condvar,
    /// Per streamed layer and site slot, the step and value of the last
    /// publication registered of its site request.
    publications: Vec<Vec<[AtomicU64; 2]>>,
    /// Per streamed layer, the highest step whose `Front` submission has
    /// completed on the device under `tier_copy_dma` prefill (where
    /// `OnceStage::Fill` is skipped and registers no park).
    prefill_front_visible: Vec<AtomicU64>,
    /// Per streamed layer, the highest step whose `DecodeFront` submission has
    /// completed on the device under unified decode DMA (`DecodeReactor`,
    /// where `routed_land` is not encoded and registers no `ParkKind::Land`).
    decode_front_visible: Vec<AtomicU64>,
    /// The load's events: the device's words in place for the request
    /// service ([`Self::settled`]) is one.
    events: Arc<Events>,
    /// Why the parks can go no further: the device could not say where its
    /// timeline is, or refused an answer (it is lost). Serving ends with it
    /// ([`Self::lost`]), and the keeper ends. Set only under the parks'
    /// lock ([`Self::lose`]), read without it.
    loss: std::sync::OnceLock<String>,
    /// The keeper's rest while the head is unreached ([`Self::look`]).
    rested: Rested,
}

impl Parks {
    /// Whether a wait of `step`'s, at any streamed layer, ended on its still
    /// pulse before its answer: the one way a live host's step can run on
    /// without an answer (`exchange::Pulse`), which the waiting kernel
    /// records. Read once the device is past the step.
    pub(super) fn expired(&self, step: u64) -> bool {
        self.layers.iter().any(|layer| layer.expired(step))
    }

    pub(in crate::experts) fn new(timeline: seismic::Timeline<seismic::timeline::Parks>, layers: Vec<ParkLayer>, events: Arc<Events>) -> Self {
        Self {
            events,
            kept: !timeline.parks_in_kernels(),
            #[cfg(test)]
            test_kept: std::sync::atomic::AtomicU8::new(0),
            timeline,
            publications: layers
                .iter()
                .map(|layer| {
                    let slots = layer.site.as_ref().map_or(0, |site| site.table().slots());
                    (0..slots).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect()
                })
                .collect(),
            prefill_front_visible: (0..layers.len()).map(|_| AtomicU64::new(0)).collect(),
            decode_front_visible: (0..layers.len()).map(|_| AtomicU64::new(0)).collect(),
            layers,
            state: Mutex::new(State { pending: VecDeque::new(), announced: 0, stopped: false }),
            changed: Condvar::new(),
            loss: std::sync::OnceLock::new(),
            rested: Rested::fixed(IDLE),
        }
    }

    /// The keeper's rest now, for the exchange's watchdog.
    pub(super) fn rested(&self) -> Rested {
        self.rested.clone()
    }

    /// Why the device was lost under the parks, where it was: serving
    /// ends with it (`Shared::fault`).
    pub(super) fn lost(&self) -> Option<String> {
        self.loss.get().cloned()
    }

    /// Record the device's loss, the first only, under the parks' lock
    /// (`held`), and wake the keeper and the request service, which end
    /// with it. The keeper decides to wait under the same lock and looks at
    /// the loss last before it waits ([`Self::look`]), so no loss is missed
    /// between the two.
    fn lose(&self, _held: &State, reason: String) {
        if self.loss.set(reason).is_ok() {
            self.changed.notify_all();
            self.events.notify();
        }
    }

    /// What the device said of its timeline (`said`): never yes where it
    /// cannot say, its loss recorded under `held` ([`Self::lose`]), so
    /// nothing it wrote is read.
    fn device_says(&self, held: &State, said: Result<bool, seismic::ExecutionError>) -> bool {
        said.unwrap_or_else(|error| {
            self.lose(held, format!("the device lost the parks' timeline: {error}"));
            false
        })
    }

    /// Whether the device reached `value`, as [`Self::device_says`].
    fn device_reached(&self, held: &State, value: u64) -> bool {
        self.device_says(held, self.timeline.reached(value))
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("parks")
    }

    /// Whether a park binds operations on the load's device (`!parks_in_kernels`).
    pub(crate) fn kept(&self) -> bool {
        #[cfg(test)]
        match self.test_kept.load(Ordering::Acquire) {
            1 => return false,
            2 => return true,
            _ => {}
        }
        self.kept
    }

    #[cfg(test)]
    pub(super) fn set_kept_for_test(&self, kept: bool) {
        self.test_kept.store(if kept { 2 } else { 1 }, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn for_test(device: &seismic::Device) -> Arc<Self> {
        let charges = seismic::Charges::tally(device);
        let make_slots = |table: magnitude_kernels::SlotTable| {
            ExchangeTable::new(
                seismic::Tensor::shared(&charges, seismic::Element::i32(), &[table.words()])
                    .expect("exchange tensor"),
                table,
                &crate::experts::exchange::Pulse::new(),
            )
            .expect("exchange table")
        };
        let layer = ParkLayer {
            file: make_slots(magnitude_kernels::SlotTable::file(4, 4)),
            scratch: make_slots(magnitude_kernels::SlotTable::scratch(4, 2)),
            site: Some(make_slots(magnitude_kernels::SlotTable::site(2, 4))),
        };
        let parks = Arc::new(Self::new(
            seismic::Timeline::new(device).expect("park timeline"),
            vec![layer],
            Arc::default(),
        ));
        parks.set_kept_for_test(true);
        parks
    }

    #[cfg(test)]
    pub(crate) fn pending_values_for_test(&self) -> Vec<u64> {
        self.state().pending.iter().map(|park| park.value).collect()
    }

    /// The highest step whose `Front` submission has completed on the device
    /// for `layer` under `tier_copy_dma` prefill (`0` if none yet).
    pub(crate) fn prefill_front_visible(&self, layer: usize) -> Step {
        self.prefill_front_visible[layer].load(Ordering::Acquire)
    }

    /// Record that `Front` for `layer` has completed on the device through
    /// step `through` (for `tier_copy_dma` prefill on boundary-parked
    /// backends where `OnceStage::Fill` registers no park), and wake the
    /// request service so `Residency::publish` can read its scratch request.
    pub(crate) fn mark_prefill_front_visible(&self, layer: usize, through: Step) {
        self.prefill_front_visible[layer].fetch_max(through, Ordering::Release);
        self.events.notify();
    }

    /// The highest step whose unified `DecodeFront` submission has completed
    /// on the device for `layer` (`0` if none yet).
    pub(crate) fn decode_front_visible(&self, layer: usize) -> Step {
        self.decode_front_visible[layer].load(Ordering::Acquire)
    }

    /// Record that `DecodeFront` for `layer` has completed on the device
    /// through step `through` without waking `events` (used on hit-only /
    /// zero-DMA layers and `ParkKind::Land` completions where no file miss was
    /// posted).
    pub(crate) fn mark_decode_front_visible_quiet(&self, layer: usize, through: Step) {
        if let Some(slot) = self.decode_front_visible.get(layer) {
            slot.fetch_max(through, Ordering::Release);
        }
    }

    /// Record that unified `DecodeFront` for `layer` has completed on the
    /// device through step `through` (for boundary-parked backends such as
    /// Vulkan where unified decode gates on `DecodeReactor`'s timeline rather
    /// than `ParkKind::Land`), and wake the request service so `Look::look`
    /// can read its file request.
    pub(crate) fn mark_decode_front_visible(&self, layer: usize, through: Step) {
        self.mark_decode_front_visible_quiet(layer, through);
        self.events.notify();
    }

    /// Exclusive upper bound of steps whose decode file requests at `layer`
    /// are host-visible for `Look::request`: unbounded (`live_end`) where
    /// kernels wait in place (`!self.kept()`) or while parked at a `Park`
    /// (`parked == true`), and up through the last completed unified
    /// `DecodeFront` (`Self::mark_decode_front_visible`) otherwise.
    pub(super) fn decode_visible_end(&self, layer: usize, parked: bool, live_end: Step) -> Step {
        if !self.kept() || parked {
            live_end
        } else {
            let visible = self.decode_front_visible(layer);
            if visible == 0 { 0 } else { visible.saturating_add(1).min(live_end) }
        }
    }

    /// Exclusive upper bound of steps whose scratch requests at `layer` are
    /// host-visible for `Scratch::published`: unbounded (`live_end`) where
    /// kernels wait in place (`!self.kept()`), up through the last completed
    /// `Front` submission (`Self::mark_prefill_front_visible`) under
    /// `tier_copy_dma` where `OnceStage::Fill` registers no park, and
    /// `live_end` only while parked (`Self::parked`) otherwise.
    pub(super) fn scratch_visible_end(&self, layer: usize, tier_copy_dma: bool, live_end: Step) -> Step {
        if !self.kept() {
            live_end
        } else if tier_copy_dma {
            let visible = self.prefill_front_visible(layer);
            if visible == 0 { 0 } else { visible.saturating_add(1).min(live_end) }
        } else if self.parked() {
            live_end
        } else {
            0
        }
    }

    /// The timeline every park of the load binds.
    pub(crate) fn timeline(&self) -> &seismic::Timeline<seismic::timeline::Parks> {
        &self.timeline
    }

    /// Register the park that took `value` (`NativeGraphOutputs::park`), of
    /// step `sequence`, once its run is queued.
    pub(crate) fn register(&self, value: u64, sequence: Step, site: ParkSite) {
        self.state().pending.push_back(Pending { value, sequence, site });
        self.changed.notify_all();
    }

    /// The publication's place of `layer`'s site request of `step`.
    fn publication(&self, layer: usize, step: Step) -> &[AtomicU64; 2] {
        let slots = &self.publications[layer];
        &slots[(step % slots.len() as u64) as usize]
    }

    /// Register the publication that took `value` of `layer`'s site request
    /// of step `sequence`, once its run is queued: its value first, then
    /// its step, which [`Self::published`] reads first.
    pub(crate) fn publish(&self, value: u64, layer: usize, step: Step) {
        let [registered, at] = self.publication(layer, step);
        at.store(value, Ordering::Release);
        registered.store(step, Ordering::Release);
    }

    /// Whether `layer`'s site request of `step` is the host's to read: where
    /// parks are boundaries, once the device reached its publication, every
    /// write before it visible; where kernels wait in place, always (the
    /// slot's request, stored last with system-scope release, orders the
    /// rest).
    pub(in crate::experts) fn published(&self, layer: usize, step: u64) -> bool {
        if !self.kept() {
            return true;
        }
        let [registered, at] = self.publication(layer, step);
        // The lock is taken only to record a loss: a read is lock-free.
        registered.load(Ordering::Acquire) == step
            && match self.timeline.reached(at.load(Ordering::Acquire)) {
                Ok(reached) => reached,
                failed @ Err(_) => self.device_says(&self.state(), failed),
            }
    }

    /// A step's issued work has retired: its registrations not yet answered
    /// (a failed step's tail, never reached) leave the queue.
    pub(super) fn retire(&self, sequence: Step) {
        self.state().pending.retain(|park| park.sequence != sequence);
        self.changed.notify_all();
    }

    /// Remove specific unsubmitted or uncommitted park values from `pending`,
    /// waking the keeper so it never waits on a park whose submission was
    /// refused before running (or failed partway after its committed prefix
    /// drained).
    pub(crate) fn retire_values(&self, values: &[u64]) {
        if values.is_empty() {
            return;
        }
        let mut state = self.state();
        let before = state.pending.len();
        state.pending.retain(|park| !values.contains(&park.value));
        if state.pending.len() != before {
            self.changed.notify_all();
        }
    }

    /// Undo a site-request publication if its slot still holds `(step, value)`
    /// (when the sequence carrying that publication was never submitted).
    pub(crate) fn unpublish(&self, value: u64, layer: usize, step: Step) {
        let [registered, at] = self.publication(layer, step);
        if at.load(Ordering::Acquire) == value {
            let _ = registered.compare_exchange(step, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    /// Whether the device's words are in place for the host to read: no
    /// registered park is pending, or the device is parked at the first.
    /// "None pending" is not "the device is past every park": a sited
    /// combine's park is answered and leaves the queue once the device
    /// reached its publication, possibly before the device reaches the
    /// park, so with none pending the device may still run toward the last
    /// park answered. Only the words visible at the last boundary it
    /// reached are in place then, as when it runs past its last park.
    pub(super) fn settled(&self) -> bool {
        let state = self.state();
        state.pending.front().is_none_or(|head| self.device_reached(&state, head.value))
    }

    /// Whether the device's requests are the host's to read: it is parked
    /// at the first registered park. Unlike [`Self::settled`], none pending
    /// is not enough: a request is written in a run the device may be
    /// running, whose park after it is not registered yet (`run_fill`
    /// submits a front before it queues the fill), and its word can reach
    /// the host before the words it names. Every request has a park after
    /// it, so the device parks there, an event, and the host reads it then.
    /// Where kernels wait in place nothing is registered, and every word is
    /// the host's to read as it lands.
    pub(super) fn parked(&self) -> bool {
        let state = self.state();
        match state.pending.front() {
            Some(head) => self.device_reached(&state, head.value),
            None => !self.kept(),
        }
    }

    /// Answer every registered park, in order, whose request is the host's
    /// to read and whose slot the exchange's rule answers (the module
    /// documentation). True when it answered any.
    pub(in crate::experts) fn settle(&self) -> bool {
        let settled = self.settle_held(&mut self.state());
        if settled.announces {
            self.events.notify();
        }
        // An answerer settles as its answer lands.
        self.answer(settled.answer, seismic::AnsweredBy::Ready)
    }

    /// Raise the timeline past `answer`, the last park a settling took,
    /// outside the parks' lock (the timeline orders its signals), `by` an
    /// answerer or the keeper; true when there is one and the device took
    /// it (a refusal is its loss, [`Self::lose`]). Its answer opens every
    /// park before it.
    fn answer(&self, answer: Option<(u64, ParkSite)>, by: seismic::AnsweredBy) -> bool {
        let Some((value, first)) = answer else {
            return false;
        };
        let answered = self.timeline.answer(value, seismic::ParkAnswer { by, park: first.kind.label(), layer: first.layer });
        if let Err(error) = answered {
            self.lose(&self.state(), format!("the device refused a park's answer: {error}"));
            return false;
        }
        self.changed.notify_all();
        true
    }

    /// The timeline value the device must reach before the host may read
    /// `head`'s request: the head's own, or a sited combine's site request's
    /// publication's once registered; none for a park that waits for nothing
    /// (a layer without a site).
    fn wait_value(&self, head: &Pending) -> Option<u64> {
        let layer = &self.layers[head.site.layer];
        match head.site.kind {
            ParkKind::Site if layer.site.is_none() => None,
            ParkKind::Site => {
                let [registered, at] = self.publication(head.site.layer, head.sequence);
                Some(match registered.load(Ordering::Acquire) == head.sequence {
                    true => at.load(Ordering::Acquire),
                    false => head.value,
                })
            }
            ParkKind::Land | ParkKind::Round(_) => Some(head.value),
        }
    }

    /// [`Self::settle`] under the parks' lock: the parks it takes to
    /// answer, removed (the caller answers, outside the lock), whether it
    /// is an event, and where it stopped, which is what the parks wait on
    /// next. What stays under the lock is the queue and what the settling
    /// decides from it: the head's pops, its arrival's request, and the
    /// head last announced. Its events are the two things a host job waits
    /// for from the parks: a round's arrival it requested (the request
    /// service learns the device arrived only from it), and the device
    /// newly parked at an unanswered head, whose words are now the host's to
    /// read (`Self::settled`). A park it answers at once waits on no host
    /// job, so it is no event, nor is a look that changed nothing.
    fn settle_held(&self, state: &mut State) -> Settled {
        let (mut answer, mut arrived) = (None, false);
        let stop = loop {
            let Some(&head) = state.pending.front() else {
                break Stop::Empty;
            };
            if let Some(value) = self.wait_value(&head) {
                if !self.device_reached(state, value) {
                    break Stop::Unreached(value);
                }
            }
            if head.site.kind == ParkKind::Land {
                self.mark_decode_front_visible_quiet(head.site.layer, head.sequence);
            }
            if let Some((slots, lane, arrives)) = self.layers[head.site.layer].lane(head.site.kind) {
                if arrives && !slots.requested(head.sequence, lane) {
                    slots.request(head.sequence, lane);
                    arrived = true;
                }
                if !slots.answered(head.sequence, lane) {
                    break match self.device_reached(state, head.value) {
                        true => Stop::Unanswered(head.value),
                        false => Stop::Unreached(head.value),
                    };
                }
            }
            state.pending.pop_front();
            answer = Some((head.value, answer.map_or(head.site, |(_, first)| first)));
        };
        let newly_parked = match stop {
            Stop::Unanswered(value) => std::mem::replace(&mut state.announced, value) != value,
            Stop::Empty | Stop::Unreached(_) => false,
        };
        Settled { answer, announces: arrived || newly_parked, stop }
    }

    /// One look of the keeper: settle, then answer what it took, or else
    /// wait for what may settle the parks further, decided under the same
    /// lock as the settling, so no arrival between the two is missed: while
    /// the head is unreached, micro-spin briefly on the lock-free timeline
    /// counter on the first empty look (`active_spin_budget`) and thereafter
    /// block directly on `self.timeline.wait(target, UNREACHED_WAIT_SLICE)`
    /// (`vkWaitSemaphores` on Vulkan) so arrival wakes on the GPU signal
    /// without OS timer-tick quantization (`SleepConditionVariableSRW` 15.6 ms
    /// ticks on Windows); when empty or parked unanswered, block indefinitely
    /// on `changed` with zero CPU wakeups. False once the load stopped or the
    /// device was lost ([`Self::lose`]).
    fn look(&self, keeping: &mut Keeping) -> bool {
        let mut state = self.state();
        if state.stopped || self.loss.get().is_some() {
            return false;
        }
        let Settled { answer, announces, stop } = self.settle_held(&mut state);
        if announces {
            self.events.notify();
        }
        if answer.is_some() {
            keeping.reset();
            drop(state);
            // The keeper answers what was ready before: it saw the device
            // arrive, or what a park reads become the host's.
            self.answer(answer, seismic::AnsweredBy::Arrival);
            return true;
        }
        if announces {
            keeping.reset();
        }
        match stop {
            Stop::Unreached(target) => {
                if self.loss.get().is_some() {
                    return false;
                }
                if keeping.empty_polls == 0 {
                    let spin_budget = keeping.active_spin_budget();
                    if !spin_budget.is_zero() {
                        drop(state);
                        let spin_until = Instant::now() + spin_budget;
                        loop {
                            match self.timeline.reached(target) {
                                Ok(true) => return true,
                                Ok(false) => {}
                                Err(error) => {
                                    self.lose(&self.state(), format!("the device lost the parks' timeline: {error}"));
                                    return false;
                                }
                            }
                            if Instant::now() >= spin_until || self.loss.get().is_some() {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        keeping.empty_polls = 1;
                        return true;
                    }
                    keeping.empty_polls = 1;
                }
                let _ = keeping.next_rest();
                drop(state);
                match self.timeline.wait(target, UNREACHED_WAIT_SLICE) {
                    Ok(_) => {}
                    Err(error) => {
                        self.lose(&self.state(), format!("the device lost the parks' timeline: {error}"));
                        return false;
                    }
                }
            }
            // Its own settling may have lost the device.
            Stop::Unanswered(_) | Stop::Empty if self.loss.get().is_some() => return false,
            Stop::Unanswered(_) | Stop::Empty => {
                keeping.reset();
                drop(self.changed.wait(state).expect("parks"));
            }
        }
        true
    }

    /// The park the device has reached and no answer has released, for the
    /// exchange's watchdog (`exchange::Park`): the head once the device is
    /// parked there (an answer removes it), whoever writes its lane's
    /// request. Clear where kernels wait in place or while nothing is
    /// reached; unseen while another thread holds the parks, which the
    /// watchdog never waits on.
    pub(in crate::experts) fn reached(&self) -> crate::experts::exchange::Park {
        use crate::experts::exchange::{Park, Parked};
        let Ok(state) = self.state.try_lock() else {
            return Park::Unseen;
        };
        match state.pending.front().filter(|head| self.device_reached(&state, head.value)) {
            Some(head) => Park::Reached(Parked {
                value: head.value,
                step: head.sequence,
                site: format!("layer {} {:?}", head.site.layer, head.site.kind),
            }),
            None => Park::Clear,
        }
    }

    /// The parks' state, for the exchange's watchdog: the timeline's value,
    /// and each registered park pending, in order, the head's whether the
    /// device is parked there and whether its slot answers it. None while
    /// another thread holds the parks (a stuck holder).
    pub(in crate::experts) fn describe(&self) -> Option<String> {
        if !self.kept() {
            return Some("kernels wait in place: none kept".into());
        }
        let state = self.state.try_lock().ok()?;
        let head = state.pending.front().map(|head| {
            let answered = self.layers[head.site.layer].lane(head.site.kind).is_none_or(|(slots, lane, _)| slots.answered(head.sequence, lane));
            format!("parked {:?}, its slot answered {answered}", self.timeline.reached(head.value))
        });
        let pending = state
            .pending
            .iter()
            .map(|park| format!("{} step {} layer {} {:?}", park.value, park.sequence, park.site.layer, park.site.kind))
            .collect::<Vec<_>>();
        Some(format!(
            "timeline at {:?}; head {}; pending (value step layer kind) [{}]; stopped {}",
            self.timeline.current(),
            head.unwrap_or_else(|| "none".into()),
            pending.join(", "),
            state.stopped
        ))
    }

    /// The load stopped: the keeper ends.
    pub(super) fn stop(&self) {
        self.state().stopped = true;
        self.changed.notify_all();
    }

    /// The keeper: looks at the parks ([`Self::look`]) until the load
    /// stops. A look is an event only where it found one
    /// ([`Self::settle_held`]), so a keeper with nothing to act on wakes no
    /// host job.
    pub(super) fn keep(parks: Arc<Self>) -> Result<JoinHandle<()>, String> {
        seismic::threads::spawn("expert-parks", move || {
            seismic_io::waited_on();
            let mut keeping = Keeping::new(parks.rested());
            while parks.look(&mut keeping) {}
        })
        .map_err(|error| format!("expert parks' keeper: {error}"))
    }
}

impl crate::experts::site::SiteGate for Parks {
    fn published(&self, layer: usize, step: u64) -> bool {
        Parks::published(self, layer, step)
    }

    /// The pool's answer settles the parks it may open: a sited combine's
    /// opens at its answer.
    fn answered(&self) {
        self.settle();
    }
}

/// One deferred park or publication registration captured when a run is
/// queued into a `NativeGraphSequence` prior to submission.
enum QueuedPark {
    Register {
        parks: Arc<Parks>,
        value: u64,
        sequence: Step,
        site: ParkSite,
    },
    Publish {
        parks: Arc<Parks>,
        value: u64,
        layer: usize,
        step: Step,
    },
}

/// Deferred park registrations and site-request publications collected while
/// queuing runs into a `NativeGraphSequence` before submission.
///
/// Holding registrations here until `flush()` guarantees that if queuing fails
/// before submission, zero unsubmitted parks ever enter [`Parks`]. Calling
/// [`Self::activate`] immediately before `sequence.submit()` inserts every
/// entry so the keeper sees them before the device can reach them, returning
/// an [`ActiveParks`] guard that unwinds still-pending entries on drop unless
/// [`ActiveParks::commit`] is called after a clean submission.
#[derive(Default)]
pub(crate) struct QueuedParks {
    entries: Vec<QueuedPark>,
}

impl QueuedParks {
    pub(crate) fn register(&mut self, parks: Arc<Parks>, value: u64, sequence: Step, site: ParkSite) {
        self.entries.push(QueuedPark::Register {
            parks,
            value,
            sequence,
            site,
        });
    }

    pub(crate) fn publish(&mut self, parks: Arc<Parks>, value: u64, layer: usize, step: Step) {
        self.entries.push(QueuedPark::Publish {
            parks,
            value,
            layer,
            step,
        });
    }

    /// Insert every queued park and publication into its [`Parks`] immediately
    /// before submitting the sequence.
    pub(crate) fn activate(self) -> ActiveParks {
        for entry in &self.entries {
            match entry {
                QueuedPark::Register {
                    parks,
                    value,
                    sequence,
                    site,
                } => parks.register(*value, *sequence, *site),
                QueuedPark::Publish {
                    parks,
                    value,
                    layer,
                    step,
                } => parks.publish(*value, *layer, *step),
            }
        }
        ActiveParks {
            entries: self.entries,
            committed: false,
        }
    }
}

/// RAII guard for parks activated immediately before `NativeGraphSequence::submit()`.
///
/// Call [`Self::commit`] once submission succeeds without an issue failure;
/// dropping without committing immediately retires every still-pending park
/// and unpublishes any still-matching publication of this batch so an
/// unsubmitted or partially-submitted sequence never leaves phantom parks
/// wedged in [`Parks`].
pub(crate) struct ActiveParks {
    entries: Vec<QueuedPark>,
    committed: bool,
}

impl ActiveParks {
    pub(crate) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for ActiveParks {
    fn drop(&mut self) {
        if self.committed || self.entries.is_empty() {
            return;
        }
        let mut by_parks: Vec<(Arc<Parks>, Vec<u64>)> = Vec::new();
        for entry in &self.entries {
            match entry {
                QueuedPark::Register { parks, value, .. } => {
                    if let Some((_, values)) = by_parks
                        .iter_mut()
                        .find(|(existing, _)| Arc::ptr_eq(existing, parks))
                    {
                        values.push(*value);
                    } else {
                        by_parks.push((Arc::clone(parks), vec![*value]));
                    }
                }
                QueuedPark::Publish {
                    parks,
                    value,
                    layer,
                    step,
                } => {
                    parks.unpublish(*value, *layer, *step);
                }
            }
        }
        for (parks, values) in by_parks {
            parks.retire_values(&values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_kernels::{SlotTable, constants};
    use seismic::{BackendName, Devices, Element, Tensor};

    /// Far past a rest and a look on a loaded test host: the bound a
    /// keeper's notice is held to here.
    const NOTICE: std::time::Duration = std::time::Duration::from_millis(50);

    /// Whether the host answered the park that took `value` within
    /// `timeout`: the keeper answers on its own thread, and an answer is the
    /// host's, never anything the device raises.
    fn answered_within(timeline: &seismic::Timeline<seismic::timeline::Parks>, value: u64, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while !timeline.answered(value).unwrap() {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    /// A device whose parks are submission boundaries (Vulkan). The tests
    /// taking one are a Vulkan host's checks, run on one by name with
    /// `--ignored`.
    fn boundary_device() -> seismic::Device {
        let catalog = Devices::discover(&[]).expect("devices are discovered");
        crate::test_support::open_backend(&catalog, BackendName::Vulkan).expect("a Vulkan device opens")
    }

    fn slots(device: &seismic::Device, table: SlotTable) -> ExchangeTable {
        ExchangeTable::new(Tensor::shared(&seismic::Charges::tally(device), Element::i32(), &[table.words()]).unwrap(), table, &crate::experts::exchange::Pulse::new()).unwrap()
    }

    fn parks(device: &seismic::Device) -> Parks {
        let layer = ParkLayer {
            file: slots(device, SlotTable::file(4, 4)),
            scratch: slots(device, SlotTable::scratch(4, 2)),
            site: Some(slots(device, SlotTable::site(2, 4))),
        };
        Parks::new(seismic::Timeline::new(device).unwrap(), vec![layer], Arc::default())
    }

    /// Each registered park is answered once the device is parked at it and
    /// its slot's rule holds, in order: a landing launch without a request at
    /// once, one with a request once its slot is answered, a round once its
    /// lane is answered, its arrival requested as the device reaches it.
    #[test]
    #[ignore]
    fn a_parked_park_is_answered_by_the_exchanges_rule() {
        let device = boundary_device();
        let parks = parks(&device);
        assert!(parks.kept);
        assert!(!parks.parked(), "with no park registered, a request may be in flight");
        let wait = ParkSite { layer: 0, kind: ParkKind::Land };
        let round = ParkSite { layer: 0, kind: ParkKind::Round(1) };
        // The values runs take when queued, each park two.
        let values = [1, 3, 5];
        parks.register(values[0], 7, wait);
        parks.register(values[1], 8, wait);
        parks.register(values[2], 8, round);
        // Not parked: the device's words are not in place.
        assert!(!parks.settled());
        assert!(!parks.settle());
        // The device reaches the first: step 7 requested nothing.
        parks.timeline.reach(values[0]).unwrap();
        assert!(parks.settled());
        assert!(parks.parked());
        assert!(parks.settle());
        assert!(parks.timeline.answered(values[0]).unwrap());
        // Step 8 requested its file slot: answered once the slot is.
        parks.timeline.reach(values[1]).unwrap();
        let file = &parks.layers[0].file;
        file.request(8, 0);
        assert!(!parks.settle());
        file.answer(4, 0, false);
        assert!(!parks.settle(), "the slot's earlier step answers nothing");
        file.answer(8, 0, false);
        assert!(parks.settle());
        // Its round 1: requested as reached, answered once its lane is.
        parks.timeline.reach(values[2]).unwrap();
        assert!(!parks.settle());
        let scratch = &parks.layers[0].scratch;
        assert!(scratch.requested(8, constants::ROUND_LANE(1)), "the keeper requests a round as the device arrives");
        scratch.answer(8, constants::ROUND_LANE(1), false);
        assert!(parks.settle());
        assert!(parks.timeline.answered(values[2]).unwrap());
        assert!(parks.settled());
    }

    /// The site path through parks: the pool takes a step's request only
    /// once the device reached its publication, right after the request,
    /// and never a later step's in the slot; the combine's park after it is
    /// answered once the pool answered the slot, a step that requested
    /// nothing at once. Run on an RTX 3090 (Vulkan) by
    /// `the_site_path_through_parks_publishes_then_answers`.
    #[test]
    #[ignore]
    fn the_site_path_through_parks_publishes_then_answers() {
        let device = boundary_device();
        let parks = parks(&device);
        let site = parks.layers[0].site.clone().unwrap();
        let combine = ParkSite { layer: 0, kind: ParkKind::Site };
        // Step 7 requests the CPU: its publication takes value 1, its
        // combine's park 3, as the run is queued.
        site.store(7, 0, constants::SITE_COUNT, 1);
        site.request(7, 0);
        assert!(!parks.published(0, 7), "nothing registered");
        parks.publish(1, 0, 7);
        parks.register(3, 7, combine);
        assert!(!parks.published(0, 7), "not reached");
        parks.timeline.reach(1).unwrap();
        assert!(parks.published(0, 7), "the device reached the publication");
        assert!(!parks.published(0, 7 + site.table().slots()), "the slot's next step");
        // The device parks at the combine: answered once the pool answers.
        parks.timeline.reach(3).unwrap();
        assert!(!parks.settle());
        site.answer(7, 0, false);
        assert!(parks.settle());
        assert!(parks.timeline.answered(3).unwrap());
        // Step 8 requests nothing of the CPU: its combine's park opens as
        // reached.
        parks.register(5, 8, combine);
        parks.timeline.reach(5).unwrap();
        assert!(parks.settle());
        assert!(parks.timeline.answered(5).unwrap());
    }

    /// A sited combine's park is answered before the device reaches it,
    /// once the device reached its request's publication: at once where
    /// the step requested nothing of the CPU, else once the pool answers.
    /// Neither answer reads as the device having reached the park, and a
    /// landing launch, whose request the host reads only at the park, waits for
    /// the device. The keeper answers the first as the device reaches the
    /// publication.
    #[test]
    #[ignore]
    fn a_sited_park_is_answered_before_the_device_reaches_it() {
        let device = boundary_device();
        let parks = Arc::new(parks(&device));
        let site = parks.layers[0].site.clone().unwrap();
        let combine = ParkSite { layer: 0, kind: ParkKind::Site };
        // Step 7 requests the CPU: publication 1, combine 3.
        site.store(7, 0, constants::SITE_COUNT, 1);
        site.request(7, 0);
        parks.publish(1, 0, 7);
        parks.register(3, 7, combine);
        assert!(!parks.settle(), "the request is not the host's to read before its publication");
        parks.timeline.reach(1).unwrap();
        assert!(!parks.settle(), "the pool has not answered");
        site.answer(7, 0, false);
        assert!(parks.settle());
        assert!(parks.timeline.answered(3).unwrap() && !parks.timeline.reached(3).unwrap(), "the pool's answer opens the park first");
        // Step 8's landing launch reads a request the device has not made
        // visible: it waits for the device to park.
        parks.register(5, 8, ParkSite { layer: 0, kind: ParkKind::Land });
        assert!(!parks.settle());
        parks.timeline.reach(5).unwrap();
        assert!(parks.settle());
        // Step 9 requests nothing of the CPU: the keeper answers its
        // combine's park as the device reaches the publication.
        let keeper = Parks::keep(parks.clone()).unwrap();
        parks.publish(7, 0, 9);
        parks.register(9, 9, combine);
        parks.timeline.reach(7).unwrap();
        let began = std::time::Instant::now();
        while !parks.timeline.answered(9).unwrap() {
            assert!(began.elapsed() < NOTICE, "the keeper left a published park unanswered");
            std::hint::spin_loop();
        }
        assert!(!parks.timeline.reached(9).unwrap(), "an answer reads as no arrival");
        parks.stop();
        keeper.join().unwrap();
    }

    /// While the head is unreached the keeper looks again within a rest,
    /// so it answers a park that waits for nothing as the device reaches
    /// it, not a blocking wait's wake later.
    #[test]
    #[ignore]
    fn the_keeper_answers_a_reached_head_within_a_rest() {
        let device = boundary_device();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        parks.register(1, 7, ParkSite { layer: 0, kind: ParkKind::Land });
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(!parks.timeline.answered(1).unwrap(), "a park answered before the device reached it");
        parks.timeline.reach(1).unwrap();
        let began = std::time::Instant::now();
        while !parks.timeline.answered(1).unwrap() {
            assert!(began.elapsed() < NOTICE, "the keeper did not answer the reached head");
            std::hint::spin_loop();
        }
        parks.stop();
        keeper.join().unwrap();
    }

    /// With nothing registered the keeper waits for a change, not a time:
    /// a registration ends its wait, and once the load stopped it ends.
    #[test]
    fn the_keeper_waits_for_a_change_and_ends_once_stopped() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let register = {
            let parks = parks.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                parks.register(1, 7, ParkSite { layer: 0, kind: ParkKind::Land });
            })
        };
        let mut keeping = Keeping::new(parks.rested());
        assert!(parks.look(&mut keeping), "a registration ends the wait");
        register.join().unwrap();
        assert_eq!(parks.state().pending.len(), 1);
        parks.stop();
        assert!(!parks.look(&mut keeping), "stopped, the keeper ends");
    }

    /// The keeper answers every park whatever moment the device reaches it,
    /// the moment it looks included: a park reached between its settling
    /// and its wait was left waiting for a change that never came
    /// (a Vulkan prompt-group hang: the head parked, its lane never
    /// requested).
    #[test]
    fn the_keeper_answers_a_park_reached_at_any_moment() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        let wait = ParkSite { layer: 0, kind: ParkKind::Land };
        for (index, value) in (1..4000u64).step_by(2).enumerate() {
            parks.register(value, 7, wait);
            // The device arrives after a varying delay, which sweeps the
            // keeper's look.
            for _ in 0..index % 97 {
                std::hint::spin_loop();
            }
            parks.timeline.reach(value).unwrap();
            assert!(answered_within(&parks.timeline, value, std::time::Duration::from_secs(1)), "park {value} reached and never answered");
        }
        parks.stop();
        keeper.join().unwrap();
    }

    /// A round's arrival, which the keeper requests as the device reaches
    /// its park, is an event: the request service, which looks at the
    /// device's words only on the load's events, sees each arrival whenever
    /// the device reaches the park, and its answer opens the park.
    #[test]
    fn the_keeper_announces_a_rounds_arrival() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        let round = ParkSite { layer: 0, kind: ParkKind::Round(0) };
        let scratch = &parks.layers[0].scratch;
        for (index, value) in (1..800u64).step_by(2).enumerate() {
            let step = 8 + index as u64;
            parks.register(value, step, round);
            for _ in 0..index % 97 {
                std::hint::spin_loop();
            }
            parks.timeline.reach(value).unwrap();
            // The request service: it looks at the round's lane on each event.
            loop {
                let seen = parks.events.seen();
                if scratch.requested(step, constants::ROUND_LANE(0)) {
                    break;
                }
                parks.events.wait_at_most(seen, std::time::Duration::from_secs(1));
                assert_ne!(parks.events.seen(), seen, "step {step}'s round arrived and no event announced it");
            }
            scratch.answer(step, constants::ROUND_LANE(0), false);
            parks.settle();
            assert!(answered_within(&parks.timeline, value, std::time::Duration::from_secs(1)), "park {value} answered and never opened");
        }
        parks.stop();
        keeper.join().unwrap();
    }

    /// The keeper wakes no host job while nothing it acts on changes:
    /// parks answered as the device reaches them (a decode's all-hit
    /// layers) are no event, a keeper waiting on an unreached head or on
    /// nothing is none, and a head the device parks at unanswered is
    /// exactly one, however often it is looked at, until it opens.
    #[test]
    fn the_keeper_announces_only_what_a_host_job_waits_for() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        let wait = ParkSite { layer: 0, kind: ParkKind::Land };
        let quiet = parks.events.seen();
        // A decode's parks that wait for nothing: none requested its slot.
        for value in (1..400u64).step_by(2) {
            parks.register(value, 7, wait);
            parks.timeline.reach(value).unwrap();
            assert!(answered_within(&parks.timeline, value, std::time::Duration::from_secs(1)), "park {value} never opened");
        }
        assert_eq!(parks.events.seen(), quiet, "parks answered as reached woke the load");
        // Waiting on nothing, then on a head the device has not reached.
        std::thread::sleep(std::time::Duration::from_millis(20));
        parks.register(401, 8, wait);
        std::thread::sleep(NOTICE * 3);
        assert_eq!(parks.events.seen(), quiet, "an idle keeper woke the load");
        // The device parks at a head whose slot it requested: one event.
        let file = &parks.layers[0].file;
        file.request(8, 0);
        parks.timeline.reach(401).unwrap();
        while parks.events.seen() == quiet {
            std::hint::spin_loop();
        }
        for _ in 0..50 {
            assert!(!parks.settle(), "the head is unanswered");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(parks.events.seen(), quiet + 1, "one parked head announced more than once");
        file.answer(8, 0, false);
        assert!(parks.settle());
        assert!(parks.timeline.answered(401).unwrap());
        parks.stop();
        keeper.join().unwrap();
    }

    /// A retired step's registrations leave the queue; the others keep
    /// their order.
    #[test]
    fn retiring_a_step_removes_its_parks() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = parks(&device);
        let site = ParkSite { layer: 0, kind: ParkKind::Land };
        for (value, sequence) in [(1, 3), (3, 4), (5, 3), (7, 5)] {
            parks.register(value, sequence, site);
        }
        parks.retire(3);
        assert!(parks.state().pending.iter().map(|park| park.value).eq([3, 7]));
        parks.retire(4);
        parks.retire(5);
        assert!(parks.state().pending.is_empty());
    }

    /// Under `parks.kept == true` (boundary-parked backends such as Vulkan) and
    /// `tier_copy_dma == true`, `OnceStage::Fill` is skipped so `pending` stays
    /// empty and `parked()` is false. `scratch_visible_end` must withhold every
    /// layer's scratch requests until `mark_prefill_front_visible` marks that
    /// layer's completed `Front` submission and wakes `events`, without
    /// exposing another layer's still-in-flight `Front` or relaxing non-DMA
    /// visibility.
    #[test]
    fn tier_copy_dma_prefill_front_visibility_under_kept_parks() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let make_layer = || ParkLayer {
            file: slots(&device, SlotTable::file(4, 4)),
            scratch: slots(&device, SlotTable::scratch(4, 2)),
            site: Some(slots(&device, SlotTable::site(2, 4))),
        };
        let mut parks = Parks::new(
            seismic::Timeline::new(&device).unwrap(),
            vec![make_layer(), make_layer()],
            Arc::default(),
        );
        // Simulate a boundary-parked backend (Vulkan: `!parks_in_kernels()`).
        parks.kept = true;
        assert!(parks.state().pending.is_empty());
        assert!(!parks.parked(), "kept parks with empty pending queue must report not parked");

        // Before Front completes: neither non-DMA nor tier_copy_dma may read in-flight scratch words.
        assert_eq!(parks.scratch_visible_end(0, false, 10), 0);
        assert_eq!(parks.scratch_visible_end(0, true, 10), 0);
        assert_eq!(parks.scratch_visible_end(1, true, 10), 0);

        // Front(0) completes through step 3: notifies events and exposes steps <= 3 on layer 0 only.
        let seen = parks.events.seen();
        parks.mark_prefill_front_visible(0, 3);
        assert_ne!(parks.events.seen(), seen, "marking prefill front visible must wake Requests::serve");
        assert_eq!(parks.scratch_visible_end(0, true, 10), 4);
        assert_eq!(parks.scratch_visible_end(1, true, 10), 0, "in-flight Front(1) must stay hidden");
        assert_eq!(parks.scratch_visible_end(0, false, 10), 0, "non-DMA still requires a reached park");

        // Monotonicity and clamping to live_end.
        parks.mark_prefill_front_visible(0, 2);
        assert_eq!(parks.scratch_visible_end(0, true, 10), 4);
        assert_eq!(parks.scratch_visible_end(0, true, 2), 2);

        // When parks are not kept (in-kernel waiting), visibility is always unbounded.
        parks.kept = false;
        assert_eq!(parks.scratch_visible_end(1, false, 10), 10);
        assert_eq!(parks.scratch_visible_end(1, true, 10), 10);
    }

    /// Active decode `ParkKind::Land` arrivals are answered with microsecond
    /// latency (no coarse millisecond sleep accumulation across layers), and
    /// long waits keep `rested` bounded by `MAX_POLL` while remaining
    /// immediately interruptible by `stop()`.
    #[test]
    fn active_land_parks_answer_without_coarse_sleep_and_rest_stays_bounded() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        let land = ParkSite { layer: 0, kind: ParkKind::Land };
        // Simulate 40 streamed layers of a decode step where each layer's
        // GPU arrival lands shortly after registration.
        let began = Instant::now();
        for value in (1..80u64).step_by(2) {
            parks.register(value, 7, land);
            std::hint::spin_loop();
            parks.timeline.reach(value).unwrap();
            assert!(
                answered_within(&parks.timeline, value, Duration::from_millis(50)),
                "park {value} was not answered promptly"
            );
        }
        let elapsed = began.elapsed();
        assert!(
            elapsed < Duration::from_millis(100),
            "40 sequential Land parks took {elapsed:?}, indicating coarse sleep overhead"
        );
        // An unreached park backs off to at most MAX_POLL (never unbounded).
        parks.register(81, 8, land);
        std::thread::sleep(Duration::from_millis(5));
        assert!(
            parks.rested().get() <= MAX_POLL,
            "keeper rest {:?} exceeded MAX_POLL {:?}",
            parks.rested().get(),
            MAX_POLL
        );
        // Stopping interrupts the bounded timeline wait promptly.
        let stopping = Instant::now();
        parks.stop();
        keeper.join().unwrap();
        assert!(
            stopping.elapsed() < Duration::from_millis(100),
            "stop() did not wake keeper promptly: {:?}",
            stopping.elapsed()
        );
    }

    /// When a layer's GPU work takes longer than the micro-spin budget
    /// (`> MAX_POLL`, e.g. 1 ms on a 180B streamed MoE layer), the keeper
    /// enters `self.timeline.wait` (`vkWaitSemaphores` on Vulkan) and wakes
    /// directly on timeline arrival rather than waiting out `UNREACHED_WAIT_SLICE`
    /// or coarse OS timer ticks (15.625 ms on Windows).
    #[test]
    fn post_spin_land_park_wakes_directly_on_timeline_arrival() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let parks = Arc::new(parks(&device));
        let keeper = Parks::keep(parks.clone()).unwrap();
        let land = ParkSite { layer: 0, kind: ParkKind::Land };

        // Wait past the micro-spin budget (`MAX_POLL = 200 µs`) so the keeper
        // is guaranteed to be inside `self.timeline.wait(target, UNREACHED_WAIT_SLICE)`.
        parks.register(1, 7, land);
        std::thread::sleep(Duration::from_millis(1));
        let arrived = Instant::now();
        parks.timeline.reach(1).unwrap();
        assert!(
            answered_within(&parks.timeline, 1, Duration::from_millis(50)),
            "post-spin park 1 was not answered promptly"
        );
        let wake_latency = arrived.elapsed();
        assert!(
            wake_latency < UNREACHED_WAIT_SLICE,
            "keeper took {wake_latency:?} after reach() (expected direct wake < UNREACHED_WAIT_SLICE {:?})",
            UNREACHED_WAIT_SLICE
        );

        parks.stop();
        keeper.join().unwrap();
    }

    /// Under `POLICY_RESOLVED == 1 && POLICY_WHOLE == 0` on a boundary-parked
    /// backend (Vulkan: `kept == true`), `routed_land` is skipped so no
    /// `ParkKind::Land` is registered; the early conditional `Publish` right
    /// after `routed_route_streamed` registers via `Parks::publish`, making
    /// `Parks::published(layer, step)` true as soon as the device reaches that
    /// publication so the CPU site pool claims and answers the site request
    /// and unblocks `ParkKind::Site` without deadlocking.
    #[test]
    fn early_publish_under_resolved_not_whole_unblocks_sited_combine_park() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let mut parks = parks(&device);
        parks.kept = true;
        let site = parks.layers[0].site.clone().unwrap();
        let combine = ParkSite { layer: 0, kind: ParkKind::Site };

        // Step 7 (`POLICY_RESOLVED == 1 && POLICY_WHOLE == 0`): early publish
        // takes timeline value 1 right after `routed_route_streamed`, and
        // `ParkKind::Site` before `routed_output_sited` takes value 3.
        site.store(7, 0, constants::SITE_COUNT, 1);
        site.request(7, 0);
        parks.publish(1, 0, 7);
        parks.register(3, 7, combine);
        assert!(!parks.published(0, 7), "not yet visible before device reaches early publish");
        assert!(!parks.settle(), "cannot settle before publication is reached");

        parks.timeline.reach(1).unwrap();
        assert!(parks.published(0, 7), "early publish must expose site request to CPU pool");
        assert!(!parks.settle(), "CPU pool has not answered yet");

        site.answer(7, 0, false);
        assert!(parks.settle(), "answering published site request must open ParkKind::Site");
        assert!(
            parks.timeline.answered(3).unwrap(),
            "ParkKind::Site (value 3) must be answered before device stalls at it"
        );

        // Contrast with missing publish (the old bug when `Publish` followed
        // skipped `routed_land`): `published(0, 8)` stays false forever even
        // once the GPU parks at `ParkKind::Site` (value 5).
        site.store(8, 0, constants::SITE_COUNT, 1);
        site.request(8, 0);
        parks.register(5, 8, combine);
        parks.timeline.reach(5).unwrap();
        assert!(
            !parks.published(0, 8),
            "without a registered Publish, CPU site pool never sees the request"
        );
        assert!(!parks.settle(), "unanswered site request leaves ParkKind::Site parked");
    }

    /// Under `parks.kept == true` (boundary-parked backends such as Vulkan) and
    /// unified decode DMA (`DecodeReactor`), `routed_land` is not encoded so
    /// `pending` stays empty and `parked()` is false. `decode_visible_end` must
    /// withhold every layer's file requests until `mark_decode_front_visible`
    /// marks that layer's completed `DecodeFront` submission and wakes `events`,
    /// without exposing another layer's still-in-flight `DecodeFront`.
    #[test]
    fn unified_decode_front_visible_exposes_file_requests_without_land_park() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let make_layer = || ParkLayer {
            file: slots(&device, SlotTable::file(4, 4)),
            scratch: slots(&device, SlotTable::scratch(4, 2)),
            site: Some(slots(&device, SlotTable::site(2, 4))),
        };
        let mut parks = Parks::new(
            seismic::Timeline::new(&device).unwrap(),
            vec![make_layer(), make_layer()],
            Arc::default(),
        );
        parks.kept = true;
        assert!(parks.state().pending.is_empty());
        assert!(!parks.parked(), "kept parks with empty pending queue must report not parked");

        // Before DecodeFront completes: neither layer is host-visible when unparked.
        assert_eq!(parks.decode_visible_end(0, false, 10), 0);
        assert_eq!(parks.decode_visible_end(1, false, 10), 0);

        // DecodeFront(0) completes for step 1: wakes Requests::serve and exposes step 1 on layer 0 only.
        let seen = parks.events.seen();
        parks.mark_decode_front_visible(0, 1);
        assert_ne!(parks.events.seen(), seen, "marking decode front visible must wake Requests::serve");
        assert_eq!(parks.decode_visible_end(0, false, 10), 2);
        assert_eq!(parks.decode_visible_end(1, false, 10), 0, "in-flight DecodeFront(1) must stay hidden");

        // Monotonicity and clamping to live_end.
        parks.mark_decode_front_visible(0, 1);
        assert_eq!(parks.decode_visible_end(0, false, 10), 2);
        assert_eq!(parks.decode_visible_end(0, false, 1), 1);

        // Parked at a non-unified ParkKind::Land, or in-kernel parking (!kept): always unbounded.
        assert_eq!(parks.decode_visible_end(1, true, 10), 10);
        parks.kept = false;
        assert_eq!(parks.decode_visible_end(1, false, 10), 10);
    }

    /// On non-unified boundary-parked backends (`ParkKind::Land`), reaching the
    /// land park timeline advances `decode_front_visible(layer)` for both
    /// zero-miss (immediately opened) and miss (unanswered/parked) layers.
    #[test]
    fn land_park_reached_advances_decode_front_visible() {
        let device = crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu).unwrap();
        let make_layer = || ParkLayer {
            file: slots(&device, SlotTable::file(4, 4)),
            scratch: slots(&device, SlotTable::scratch(4, 2)),
            site: Some(slots(&device, SlotTable::site(2, 4))),
        };
        let mut parks = Parks::new(
            seismic::Timeline::new(&device).unwrap(),
            vec![make_layer(), make_layer()],
            Arc::default(),
        );
        parks.kept = true;

        // Layer 0 step 7: zero-miss park (slot unanswered = false -> immediately popped on settle).
        parks.register(1, 7, ParkSite { layer: 0, kind: ParkKind::Land });
        // Layer 1 step 7: miss park (slot requested and unanswered -> remains parked).
        parks.layers[1].file.request(7, 0);
        parks.register(2, 7, ParkSite { layer: 1, kind: ParkKind::Land });

        assert_eq!(parks.decode_front_visible(0), 0);
        assert_eq!(parks.decode_front_visible(1), 0);

        // Before timeline reaches 1: nothing visible.
        assert!(!parks.settle());
        assert_eq!(parks.decode_front_visible(0), 0);

        // Timeline reaches 1 (zero-miss layer 0 completes DecodeFront).
        parks.timeline.reach(1).unwrap();
        assert!(parks.settle());
        assert_eq!(parks.decode_front_visible(0), 7);
        assert_eq!(parks.decode_front_visible(1), 0);

        // Timeline reaches 2 (miss layer 1 completes DecodeFront, still parked unanswered).
        parks.timeline.reach(2).unwrap();
        assert!(!parks.settle());
        assert_eq!(parks.decode_front_visible(1), 7);
    }

    #[test]
    fn queued_parks_defer_registration_and_unwind_on_uncommitted_drop() {
        let device =
            crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu)
                .unwrap();
        let parks = Arc::new(parks(&device));
        parks.set_kept_for_test(true);

        // Earlier committed park on the same step (value 1) must survive unwinding of
        // a later uncommitted batch.
        parks.register(1, 2, ParkSite { layer: 0, kind: ParkKind::Round(0) });

        // 1. Unsubmitted QueuedParks never enters Parks::pending or publications.
        {
            let mut queued = QueuedParks::default();
            queued.register(
                Arc::clone(&parks),
                3,
                2,
                ParkSite { layer: 0, kind: ParkKind::Round(1) },
            );
            queued.publish(Arc::clone(&parks), 5, 0, 2);
            assert_eq!(parks.state().pending.len(), 1);
            assert!(!parks.published(0, 2));
        }
        assert_eq!(
            parks.state().pending.len(),
            1,
            "dropping unactivated QueuedParks leaves Parks untouched"
        );

        // 2. Activated batch dropped without commit() (e.g. vkBeginCommandBuffer OOM)
        //    immediately unwinds its parks and site publications without disturbing value 1.
        {
            let mut queued = QueuedParks::default();
            queued.register(
                Arc::clone(&parks),
                7,
                2,
                ParkSite { layer: 0, kind: ParkKind::Round(1) },
            );
            queued.register(
                Arc::clone(&parks),
                9,
                2,
                ParkSite { layer: 0, kind: ParkKind::Round(2) },
            );
            queued.publish(Arc::clone(&parks), 11, 0, 2);
            let _active = queued.activate();
            assert_eq!(parks.state().pending.len(), 3);
            let [registered, at] = parks.publication(0, 2);
            assert_eq!(registered.load(Ordering::Acquire), 2);
            assert_eq!(at.load(Ordering::Acquire), 11);
        }
        assert_eq!(
            parks.state().pending.iter().map(|p| p.value).collect::<Vec<_>>(),
            vec![1],
            "uncommitted ActiveParks drop must immediately retire only that batch's parks"
        );
        assert_eq!(
            parks.publication(0, 2)[0].load(Ordering::Acquire),
            0,
            "uncommitted ActiveParks drop must undo matching site publication"
        );

        // 3. Partial-issue unwind: prefix park (value 13) arrives and is answered during
        //    drain while ActiveParks is still alive; dropping ActiveParks removes only
        //    the uncommitted tail (values 15, 17).
        parks.retire(2);
        assert!(parks.state().pending.is_empty());
        {
            let mut queued = QueuedParks::default();
            queued.register(
                Arc::clone(&parks),
                13,
                3,
                ParkSite { layer: 0, kind: ParkKind::Round(0) },
            );
            queued.register(
                Arc::clone(&parks),
                15,
                3,
                ParkSite { layer: 0, kind: ParkKind::Round(1) },
            );
            queued.register(
                Arc::clone(&parks),
                17,
                3,
                ParkSite { layer: 0, kind: ParkKind::Round(2) },
            );
            let _active = queued.activate();
            // Committed prefix signals 13 and host answers round 0.
            parks.timeline.reach(13).unwrap();
            parks.layers[0].scratch.answer(3, constants::ROUND_LANE(0), false);
            assert!(parks.settle(), "committed prefix park must settle before unwind");
            assert_eq!(
                parks.state().pending.iter().map(|p| p.value).collect::<Vec<_>>(),
                vec![15, 17]
            );
        }
        assert!(
            parks.state().pending.is_empty(),
            "dropping ActiveParks after partial-issue drain must retire uncommitted tail parks"
        );
        assert!(parks.settled());

        // 4. Committed ActiveParks leaves registrations live in Parks.
        let mut queued = QueuedParks::default();
        queued.register(
            Arc::clone(&parks),
            19,
            4,
            ParkSite { layer: 0, kind: ParkKind::Land },
        );
        queued.activate().commit();
        assert_eq!(
            parks.state().pending.iter().map(|p| p.value).collect::<Vec<_>>(),
            vec![19]
        );
    }

    #[test]
    fn parks_device_loss_records_loss_without_forging_round_request() {
        let device =
            crate::test_support::open_backend(&Devices::discover(&[]).unwrap(), BackendName::Cpu)
                .unwrap();
        let parks = parks(&device);
        parks.set_kept_for_test(true);
        parks.register(345, 2, ParkSite { layer: 0, kind: ParkKind::Round(0) });

        let seen_before = parks.events.seen();
        let reached = {
            let state = parks.state();
            parks.device_says(
                &state,
                Err(seismic::ExecutionError::DeviceLost(
                    "vkGetSemaphoreCounterValue: timeline semaphore counter returned u64::MAX (18446744073709551615) (possible silent driver TDR / device reset)".into(),
                )),
            )
        };
        assert!(!reached, "DeviceLost must never report a park as reached");
        assert!(
            parks.lost().is_some_and(|reason| reason.contains("u64::MAX")),
            "Parks::lost must record the DeviceLost reason: {:?}",
            parks.lost()
        );
        assert_ne!(
            parks.events.seen(),
            seen_before,
            "recording DeviceLost must wake Requests::serve"
        );
        assert!(
            !parks.layers[0].scratch.requested(2, constants::ROUND_LANE(0)),
            "DeviceLost must not forge a scratch round arrival request"
        );
    }
}

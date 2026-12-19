//! What serving costs: each request's and step's misses and reads, the
//! prompt groups' layers, the facts the group size rule reads, and the
//! routing the ranking's stack is fed (the performance model's inputs, and
//! the one ranking's feed: `Reuse`).

use crate::operation::LaunchWork;
use super::core::{Extents, Layer, RoutingRecord};
use super::passes::{DEPTHS, Measured, Pass, Passes, Routed, LAGS};
use super::steps::{CompletedRoute, CompletedStep, DecodeDomain, DecodeRouting, Decoded, EndedReads, Recording, Step, Steps};
use crate::assessment::{GroupLayerTerms, GroupUnion, LayerStep, Notice, RequestReads, Stages};
use magnitude_cost_model::{ExpertLines, ExpertPass, FileLine, Hits, Miss, ReadLine};
use crate::experts::Words;
use crate::experts::directory::{CountedLaunch, Point, RoutedRead, Stack};
use crate::experts::horizon::{RegimeEpoch, RegimeWindow, Time};
use crate::experts::interest::{Accepted, Basis, Chosen, Judged, Source, Spent, Stands};
use crate::experts::reuse::{Gap, Ranking, Shadows, StepKeys};
use crate::planning::RegionWords;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The tracing target of each completed step's reads (`complete_step`),
/// at debug: what a step that ran slow read.
pub const STEP_TRACE: &str = "magnitude_executor::expert_steps";

/// What steps cost a streamed layer, summed over the requests served: the
/// performance model's per-layer inputs (`assessment::streaming`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerCost {
    /// Experts the bank lacked (`n_l`), and their stored bytes (`β_l`).
    pub misses: u64,
    pub missed_bytes: u64,
    /// The misses the device served from the host tier, which read nothing; the rest
    /// by what prediction had done when they were requested
    /// (`Anticipation`): already reading (a hint's read, promoted), or not
    /// (read on demand). They sum to `misses`.
    pub hosted: u64,
    /// Of `hosted`, those the CPU site served: the device read the rest
    /// over the link.
    pub sited: u64,
    pub reading: u64,
    pub unanticipated: u64,
    /// Each request's lead summed over the requests it is measured on
    /// (`led`): the layers between the submission of its last-submitted
    /// read and the request (0 when it read on demand), the `h` it hid. A
    /// request every miss of which had landed already saw none of its
    /// reads, so has none.
    pub lead: u64,
    pub led: u64,
    /// From the host's notice of a request (its publication, within one
    /// idle rest) to its acknowledgement, on the host's clock.
    pub parked: Duration,
    /// From the reads' submission to their end.
    pub read: Duration,
}

/// What one step cost every streamed layer together, and each layer's
/// misses and reads (the performance model's timeline inputs, in decoder
/// order).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepCost {
    /// The experts the step read on demand (`m`), and their stored bytes.
    pub misses: u64,
    pub missed_bytes: u64,
    pub parked: Duration,
    pub read: Duration,
    pub layers: Vec<LayerStep>,
    /// Each streamed layer's experts: what the bank and tier lacked, and
    /// what the step routed to there.
    pub experts: Vec<LayerExperts>,
    /// Its time from the later of its begin and the end of the step before
    /// ([`step_seconds`]); none of a prompt step.
    pub seconds: f64,
    /// What each volume the model's files lie on did since the step before
    /// ([`seismic_io::Totals`]): its bytes, requests, busy time, depth and
    /// demand waits by class, the same on every backend.
    pub storage: Vec<(seismic_io::Volume, seismic_io::Totals)>,
    /// What the reads ahead's bytes were spent on since the step before:
    /// those issued, and of those the drive read, those a later exact row
    /// used (the rest wasted).
    pub ahead: AheadUse,
}

/// One streamed layer's experts in one step, by index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerExperts {
    /// The experts its request named absent, in request order.
    pub missed: Vec<usize>,
    /// Of its tier misses, those the CPU site served, and its request's
    /// path there (taken to answered).
    pub sited: u64,
    pub site_path: Duration,
    /// Every expert the step routed to here, ascending, and its choices,
    /// from its routing record; none of a grouped step
    /// ([`Telemetry::routed`]).
    pub routed: Option<RoutedRead>,
}

impl StepCost {
    fn of(layers: usize) -> Self {
        Self {
            layers: vec![LayerStep::default(); layers],
            experts: vec![LayerExperts::default(); layers],
            ..Self::default()
        }
    }

    /// The seconds of its time the drive held no piece in flight: its time
    /// less its busiest volume's busy time.
    pub fn drive_idle(&self) -> f64 {
        (self.seconds - self.busiest(|totals| totals.busy)).max(0.)
    }

    /// The seconds its busiest volume held due pieces beside pieces read
    /// ahead (`seismic_io::Totals::shared`): the time reads ahead shared the
    /// drive with its parked reads, within the knee ("Order and depth"), the
    /// most they delayed them.
    pub fn ahead_stall(&self) -> f64 {
        self.busiest(|totals| totals.shared)
    }

    /// The most of `count` of any of its volumes.
    fn busiest(&self, count: impl Fn(&seismic_io::Totals) -> f64) -> f64 {
        self.storage.iter().map(|(_, totals)| count(totals)).fold(0., f64::max)
    }
}

/// What steps have cost the load: each streamed layer's sums, in decoder
/// order, its decode requests' demand reads and what its volume delivered
/// (the served file's read line), and the last step completed (its sequence and
/// cost).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExpertCosts {
    pub layers: Vec<LayerCost>,
    pub reads: RequestReads,
    /// The drive's line now (`seismic_io::Totals::line`, of the volumes
    /// the model's files lie on): none before a demand read ended.
    pub line: Option<ReadLine>,
    /// Each streamed layer's landing line at the one site its bank lands
    /// at: the host's landings observed beside a host tier, none until
    /// observed; the device's convert (its landing launch's) where the bank
    /// places, once measured.
    pub landings: Vec<Option<magnitude_cost_model::LandingLine>>,
    /// What the front rows skipped since the load.
    pub front: FrontSkips,
    /// What the reads ahead's bytes were spent on since the load.
    pub ahead: AheadUse,
    pub completed: Option<(u64, StepCost)>,
    /// The latest prompt group served.
    pub group: Option<GroupCost>,
    /// The promotions asked since the load.
    pub promoted: u64,
    /// The bank's shape: the slots each layer commits, each group's decode
    /// capacity (`Directory::capacities`), each streamed
    /// layer's group, and a layer's experts.
    pub slots: usize,
    pub records: Vec<usize>,
    pub layer_groups: Vec<usize>,
    pub layer_stacks: Vec<usize>,
    pub experts: usize,
    /// What the CPU site's answered requests took since the load: the
    /// misses it served (the rest of the tier's misses the device read over
    /// the link) and each term of their path.
    pub site: crate::experts::site::SiteServed,
}

/// What a prompt group's steps took at each streamed layer (in decoder
/// order): the bound `Σ_l max(compute_l, read_l)` is computed from these
/// and a read line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupCost {
    /// Its first sequence and its steps.
    pub first: u64,
    pub steps: u64,
    pub layers: Vec<GroupLayer>,
}

/// A prompt group's cost as serving counts it.
struct Counted {
    cost: GroupCost,
    /// Its last request served whole, whose compute interval runs from its
    /// acknowledgement. A newer group's count drops it with this group.
    acknowledged: Option<Acknowledged>,
    /// When its first request was taken: what its layers' timelines
    /// ([`LayerTimeline`]) count from.
    opened: Option<Instant>,
}

/// One instant of a prompt group's serving at a layer ([`LayerTimeline`]):
/// a read's, or the step `Step` of the group's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mark {
    /// The step's request there was taken, as its front published it.
    Requested(Step),
    /// A cold expert's read into the conveyor was submitted.
    Submitted,
    /// A cold expert's read into the conveyor ended.
    Landed,
    /// The step's round 0 there arrived: the device reached the step's
    /// fill, its pass past the layer before.
    Arrived(Step),
    /// The step's request there was served whole: the device released to
    /// its pass and back.
    Served(Step),
}

/// When a group's events at a layer came, from the group's first request
/// taken ([`Counted::opened`]): its cold experts' reads submitted and
/// ended, first and last, and each step's own ([`StepTimeline`]). The
/// layer's pass runs from its first step's round 0 to after its last
/// step's request served whole; its reads overlap the layer before where
/// they end before its first round 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerTimeline {
    pub submitted: Option<Span>,
    pub landed: Option<Span>,
    /// Per step of the group, in its order.
    pub steps: Vec<StepTimeline>,
}

/// A step's events at a layer, from its group's first request taken: its
/// request taken, its round 0 arrived, and its request served whole. Its
/// rounds run from its arrival to its service;
/// the device's time from its service to the next step's arrival is
/// compute.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepTimeline {
    pub requested: Option<Duration>,
    pub arrived: Option<Duration>,
    pub served: Option<Duration>,
}

/// The first and last of an event, from a group's first request taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub first: Duration,
    pub last: Duration,
}

impl LayerTimeline {
    /// `mark` came at `at` of the group whose first step is `group`.
    fn mark(&mut self, group: Step, mark: Mark, at: Duration) {
        let span = |span: &mut Option<Span>| {
            *span = Some(span.map_or(Span { first: at, last: at }, |span| Span { first: span.first.min(at), last: span.last.max(at) }));
        };
        // A step's request is taken, arrives and is served once at a layer.
        let once = |slot: &mut Option<Duration>, what: &str| {
            assert!(slot.replace(at).is_none(), "a step's request {what} twice at a layer");
        };
        match mark {
            Mark::Submitted => span(&mut self.submitted),
            Mark::Landed => span(&mut self.landed),
            Mark::Requested(sequence) => once(&mut self.step(group, sequence).requested, "taken"),
            Mark::Arrived(sequence) => once(&mut self.step(group, sequence).arrived, "arrived"),
            Mark::Served(sequence) => once(&mut self.step(group, sequence).served, "served"),
        }
    }

    /// Step `sequence`'s events, of the group whose first step is `group`.
    fn step(&mut self, group: Step, sequence: Step) -> &mut StepTimeline {
        let index = usize::try_from(sequence - group).expect("a group's steps fit usize");
        if self.steps.len() <= index {
            self.steps.resize_with(index + 1, StepTimeline::default);
        }
        &mut self.steps[index]
    }
}

/// A group's window fill served whole: its point, when its last round was
/// acknowledged, and whether it was the step's last scratch window there.
#[derive(Clone, Copy)]
struct Acknowledged {
    point: Point,
    at: Instant,
    last_window: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupLayer {
    /// The experts the group's steps routed to (the union), of them the
    /// bank's hits, and the rest: conveyed (read into the conveyor, or its
    /// ring, as their requests were published), and their stored bytes;
    /// and pulled from the host tier into the scratch tier, and their
    /// resident bytes. Each counted once.
    pub union: u64,
    pub hits: u64,
    pub conveyed: u64,
    pub cold_bytes: u64,
    pub pulled: u64,
    pub tier_bytes: u64,
    /// The experts the group seeded into the bank: its last step's seed
    /// copies beside a host tier, its reads landed in place of less ranked
    /// experts on the one store.
    pub seeded: u64,
    /// What the group's steps waited here for their experts: the watcher's
    /// serving of each step's request, from its round 0 to its last.
    pub parked: Duration,
    /// The compute of the group's steps here, measured: each from its last
    /// round's acknowledgement to the device's next round 0, the last
    /// layer's last step's to its completion, so the `computed` steps
    /// measured. A group runs as a wavefront over merge sets, so that is
    /// the step's back and the next layer's front it carries (the host sees
    /// no boundary between), its back alone at the last layer; of a merge
    /// set, its fills' tails and, at its last step, its pass and backs.
    /// Their sum is the layer's compute whatever its sets.
    pub compute: Duration,
    pub computed: u32,
    /// When the group's events here came ([`LayerTimeline`]).
    pub timeline: LayerTimeline,
}

impl GroupLayer {
    /// The compute of a group of `steps` steps here: the sum measured once
    /// every step is, each step at the mean of those measured before:
    /// none while none is.
    pub fn compute_of(&self, steps: u32) -> Option<Duration> {
        (self.computed > 0).then(|| self.compute / self.computed * steps)
    }
}

/// The front rows' record since the load: the decode passes with front
/// rows completed, and the reads ahead their names made (their front rings'
/// and their lead hints'), counted here and never as hints' (their bytes
/// are [`AheadUse`]'s); and their guesses the verdicts judged, and of them
/// those that stood, by the guess's kind (`interest::Judged`,
/// `crate::GuessKind::index`) and by depth (index 0 a pass's first front
/// row): a deeper row is judged only where every shallower row of its pass
/// stood, so `stood[d] / judged[d]` is the depth's stand rate given its
/// basis stood, since the load: a report's (the rate a name is priced by is
/// the one owner's over the latest turnover, `interest::Stands`). Beside them,
/// the verify passes' acceptable rows its own verdicts judged
/// (`acceptable_at`) and of them those that stood (`accepted_at`), by
/// depth alike (`interest::Accepted`). An acceptable row deeper than the decode form's
/// (a verification wider than it) is of no pass the regime prices, and
/// counts into none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontSkips {
    pub passes: u64,
    pub reads: u64,
    pub judged: [u64; crate::GuessKind::ALL.len()],
    pub stood: [u64; crate::GuessKind::ALL.len()],
    pub judged_at: [u64; FRONT_DEPTHS],
    pub stood_at: [u64; FRONT_DEPTHS],
    pub acceptable_at: [u64; FRONT_DEPTHS],
    pub accepted_at: [u64; FRONT_DEPTHS],
}

/// The most front rows a pass runs: the decode form's rows past its exact
/// row (`VERIFY_ROWS`).
pub const FRONT_DEPTHS: usize = magnitude_kernels::constants::VERIFY_ROWS as usize - 1;

impl FrontSkips {
    /// What was counted after `start`, a count of the same load taken earlier.
    pub fn since(&self, start: &Self) -> Self {
        fn less<const N: usize>(now: [u64; N], then: [u64; N]) -> [u64; N] {
            std::array::from_fn(|at| now[at] - then[at])
        }
        Self {
            passes: self.passes - start.passes,
            reads: self.reads - start.reads,
            judged: less(self.judged, start.judged),
            stood: less(self.stood, start.stood),
            judged_at: less(self.judged_at, start.judged_at),
            stood_at: less(self.stood_at, start.stood_at),
            acceptable_at: less(self.acceptable_at, start.acceptable_at),
            accepted_at: less(self.accepted_at, start.accepted_at),
        }
    }
}

/// The bytes of the reads ahead since the load, by the kind of name each
/// was issued for (`interest::Basis`) and whether that name's guess fell
/// (`interest::Spent`): issued, fallen, and of each class cancelled before
/// any piece began and used by a later exact row before it was evicted. The
/// interest ledger is their one producer: the issuing executor counts a
/// read as it issues it, and the ledger's resolution, verdict and expiry
/// spend it. And the reads themselves by the depth of the row whose name
/// led them (`interest::Source::depth`, 0 an exact row's hint), apart by
/// whether that row was a front row or an exact row (index 0) or a verify
/// row (index 1, `interest::Source::verifies`): issued, cancelled and
/// used, of which the rest are moves nothing used. A verify row's route is
/// not among them ([`moves`]): its pass reads every expert its rows route
/// to, fallen or not, each among the pass's reads its misses count (`U`),
/// so the moves nothing used it counts apart (`W'`) are only those no row
/// of the pass reads, its rows' lookahead hints'.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AheadUse {
    issued: [u64; Basis::ALL.len()],
    fell: [u64; Basis::ALL.len()],
    cancelled: [[u64; 2]; Basis::ALL.len()],
    used: [[u64; 2]; Basis::ALL.len()],
    /// Reads ahead settled unused, by `(verify, depth)` (never counting
    /// pending reads awaiting a future step).
    unused: [[u64; DEPTHS]; 2],
}

/// One class of reads ahead's bytes over a window ([`AheadUse::classes`]):
/// those the drive read (issued, less cancelled before any piece began),
/// and of them those a later exact row used. Signed: a read issued before a
/// window and fallen or cancelled within it moves its bytes across the
/// window's edge, so a short window may show a class below zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadUse {
    pub read: i64,
    pub used: i64,
}

impl ReadUse {
    /// The bytes read that no exact row used before they were evicted.
    pub fn unused(&self) -> i64 {
        self.read - self.used
    }
}

/// Whether a read ahead issued for `basis`, led by a verify row where
/// `verify`, counts among the moves by depth ([`AheadUse::unused`]): every
/// one but a verify row's route, which its own pass reads ([`AheadUse`]).
fn moves(basis: Basis, verify: bool) -> bool {
    !(verify && basis == Basis::Front)
}

impl AheadUse {
    fn issue(&mut self, source: Source, bytes: u64) {
        let basis = Basis::of(source);
        self.issued[basis.index()] += bytes;
    }

    /// Each depth's reads ahead settled unused (never counting pending reads
    /// awaiting a future step), those front and exact rows led at index 0 and
    /// those verify rows led at 1.
    pub fn unused(&self) -> [[f64; DEPTHS]; 2] {
        self.unused.map(|form| form.map(|unused| unused as f64))
    }

    /// The bytes of the reads issued for the front rows' names
    /// ([`FrontSkips::reads`]).
    pub fn front_issued(&self) -> u64 {
        self.issued[Basis::Front.index()]
    }

    fn spend(&mut self, spent: Spent) {
        match spent {
            Spent::Fell { basis: Basis::Token, .. } => panic!("a token route guesses nothing, so no guess of its falls"),
            Spent::Fell { basis, bytes } => self.fell[basis.index()] += bytes,
            Spent::Cancelled { basis, fell, bytes, .. } => {
                self.cancelled[basis.index()][usize::from(fell)] += bytes;
            }
            Spent::Used { basis, fell, bytes, .. } => {
                self.used[basis.index()][usize::from(fell)] += bytes;
            }
            Spent::Unused { basis, depth, verify, .. } => {
                if moves(basis, verify) {
                    self.unused[usize::from(verify)][usize::from(depth)] += 1;
                }
            }
        }
    }

    /// Every class's bytes together: those issued, and those read and used
    /// ([`Self::classes`]).
    pub fn total(&self) -> (u64, ReadUse) {
        let issued = self.issued.iter().sum();
        let read = self.classes().iter().fold(ReadUse { read: 0, used: 0 }, |total, (_, class)| ReadUse { read: total.read + class.read, used: total.used + class.used });
        (issued, read)
    }

    /// What was counted after `start`, a count of the same load taken earlier.
    pub fn since(&self, start: &Self) -> Self {
        let mut since = *self;
        for at in 0..Basis::ALL.len() {
            since.issued[at] -= start.issued[at];
            since.fell[at] -= start.fell[at];
            for fell in 0..2 {
                since.cancelled[at][fell] -= start.cancelled[at][fell];
                since.used[at][fell] -= start.used[at][fell];
            }
        }
        for (since, start) in since.unused.iter_mut().flatten().zip(start.unused.iter().flatten()) {
            *since -= *start;
        }
        since
    }

    /// Each class's bytes read and used, named: a front row's route
    /// (`front`), of a guess that stood or fell (`_stood`, `_wrong`: a wrong
    /// guess, or a pass or request that never came), and token-conditioned
    /// routing foresight (`token`), which guesses nothing.
    pub fn classes(&self) -> [(&'static str, ReadUse); 3] {
        let signed = |bytes: u64| i64::try_from(bytes).expect("a load's bytes fit i64");
        let class = |basis: Basis, fell: bool| {
            let (at, of) = (basis.index(), usize::from(fell));
            let named = match fell {
                true => signed(self.fell[at]),
                false => signed(self.issued[at]) - signed(self.fell[at]),
            };
            ReadUse { read: named - signed(self.cancelled[at][of]), used: signed(self.used[at][of]) }
        };
        [
            ("front_stood", class(Basis::Front, false)),
            ("front_wrong", class(Basis::Front, true)),
            ("token", class(Basis::Token, false)),
        ]
    }
}

/// Whether a chosen expert, by the source the route resolved it to (the
/// route resolved it to (the routing record's, before any promotion), was a
/// miss a hint of it saves: one the route found absent (the file's) or in
/// the records misses land into, whoever landed it there, its hint read or
/// not, so a rank's measured precision never depends on whether its hints
/// were read. One the route found in a bank record no landing writes (a
/// discrete bank's, promoted from the tier) needed no read; so one promoted
/// between its ring and its route counts wrong, though a read of it would
/// have served: rare, and on the cautious side.
fn saves(used: Use) -> bool {
    match used {
        Use::File | Use::Tier => true,
        Use::Bank(_) => false,
    }
}

/// One definition of a step's time, from the later of its begin and the
/// last step's end (`previous`) to its end, `now`: a gap with no step in
/// flight (a client's, a tool call's) is no step's time.
fn step_seconds(previous: Option<Instant>, begun: Instant, now: Instant) -> f64 {
    let start = previous.map_or(begun, |previous| previous.max(begun));
    now.saturating_duration_since(start).as_secs_f64()
}

/// Exact wall-clock length of the union of `[start, end]` park intervals
/// clipped to `[step_start, step_end]`. Overlapping concurrent layer reads
/// merge rather than double-count, so the result is guaranteed `<= step_end - step_start`
/// by construction.
fn parked_union(intervals: Vec<(Instant, Instant)>, step_start: Instant, step_end: Instant) -> Duration {
    let mut clipped: Vec<(Instant, Instant)> = intervals
        .into_iter()
        .filter_map(|(start, end)| {
            let s = start.max(step_start);
            let e = end.min(step_end);
            (e > s).then_some((s, e))
        })
        .collect();
    if clipped.is_empty() {
        return Duration::ZERO;
    }
    clipped.sort_unstable_by_key(|&(start, _)| start);
    let mut total = Duration::ZERO;
    let (mut cur_start, mut cur_end) = clipped[0];
    for (start, end) in clipped.into_iter().skip(1) {
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            total += cur_end.saturating_duration_since(cur_start);
            cur_start = start;
            cur_end = end;
        }
    }
    total + cur_end.saturating_duration_since(cur_start)
}

/// What a read ahead is priced by ([`Telemetry::price`]), whatever named it
/// (its probability is the interest ledger's, `experts::interest`): wraps
/// [`magnitude_cost_model::ReadAdmission`] (the single owner of drive
/// binding, drive line, and demand/plain stall) with a test-only override.
pub(super) struct ReadPrice {
    admission: magnitude_cost_model::ReadAdmission,
    /// The break-even a test admits at in place of the measured one
    /// ([`Telemetry::admit_at`]).
    #[cfg(test)]
    even: Option<f64>,
}

impl ReadPrice {
    /// A price before anything is measured.
    #[cfg(test)]
    pub(super) fn unpriced() -> Self {
        Self { admission: magnitude_cost_model::ReadAdmission::default(), even: None }
    }

    /// A price with an explicit [`magnitude_cost_model::ReadAdmission`].
    #[cfg(test)]
    pub(super) fn priced(admission: magnitude_cost_model::ReadAdmission) -> Self {
        Self { admission, even: None }
    }

    /// Whether a read ahead of `bytes` of an expert used with probability
    /// `p` is admitted with no idle compute overlap (`idle = 0`).
    #[cfg(test)]
    pub(super) fn admits(&self, p: f64, bytes: u64) -> bool {
        self.admits_with_idle(p, bytes, 0.)
    }

    /// Whether a read ahead of `bytes` of an expert used with probability `p`
    /// is admitted given the per-layer idle slack `((C - U * t_bw).max(0.0)) / L`.
    pub(super) fn admits_for_layers(&self, p: f64, bytes: u64, layers: usize) -> bool {
        self.admits_with_idle(p, bytes, self.layer_idle(layers))
    }

    /// Whether a read ahead of `bytes` of an expert used with probability
    /// `p` is admitted given `idle` seconds of remaining per-layer idle
    /// compute (`ReadAdmission::break_even`).
    /// Before the line is measured a read's transfer time is 0, and every
    /// read is admitted.
    pub(super) fn admits_with_idle(&self, p: f64, bytes: u64, idle: f64) -> bool {
        assert!(bytes > 0, "a read ahead reads an expert's bytes");
        #[cfg(test)]
        if let Some(even) = self.even {
            return p >= even;
        }
        self.admission.admits(
            p,
            magnitude_cost_model::Bytes(bytes),
            magnitude_cost_model::Seconds::non_negative(idle),
        )
    }

    /// Whether a test-only fixed break-even override (`Telemetry::admit_at`) is active.
    #[cfg(test)]
    pub(super) fn has_test_even(&self) -> bool {
        self.even.is_some()
    }

    /// Mean resident compute seconds per decode pass (`Terms::compute`).
    #[cfg(test)]
    pub(super) fn compute(&self) -> f64 {
        self.admission.terms.compute
    }

    /// Mean non-drive pass duration (`compute.max(link).max(cpu).max(memory)`)
    /// during which `PathKind::Drive` I/O overlaps with GPU compute and
    /// RAM -> VRAM DMA.
    pub(super) fn non_drive_pass_seconds(&self) -> f64 {
        self.admission.terms.non_drive_time()
    }

    /// Whether the drive (or shared `HostMemory`) is the binding resource
    /// (`ReadAdmission::binds`).
    pub(super) fn binds(&self) -> bool {
        self.admission.binds()
    }

    /// Whether the drive transport itself is the binding resource
    /// (`PathAdmission::drive_binds`).
    pub(super) fn drive_binds(&self) -> bool {
        self.admission.drive_binds()
    }

    /// Whether exposed synchronous drive misses are actively parking decode
    /// steps (`PathAdmission::has_exposed_stall`).
    pub(super) fn has_exposed_stall(&self) -> bool {
        self.admission.has_exposed_stall()
    }

    /// Whether live decode layers have `drive >= compute` with exposed
    /// per-layer drive demand stalls (`PathAdmission::drive_exceeds_compute`),
    /// even when PCIe H2D `link` dominates whole-step pass time.
    pub(super) fn drive_exceeds_compute(&self) -> bool {
        self.admission.drive_exceeds_compute()
    }

    /// Whether the shared `ContentionDomain::HostMemory` bus is a binding
    /// resource (`PathAdmission::host_memory_binds`).
    #[cfg(test)]
    pub(super) fn host_memory_binds(&self) -> bool {
        self.admission.host_memory_binds()
    }

    /// Single-owner signed expected critical-path saving in miss-equivalent
    /// uses (`PathAdmission::expected_saving_uses`).
    pub(super) fn expected_saving_uses(&self, p: f64, bytes: u64, free_slack: f64) -> f64 {
        #[cfg(test)]
        if let Some(even) = self.even {
            return if p >= even { p } else { 0.0 };
        }
        self.admission.expected_saving_uses(
            p,
            magnitude_cost_model::Bytes(bytes),
            magnitude_cost_model::Seconds::non_negative(free_slack),
        )
    }

    /// Per-step idle drive slack `(C - U * t_bw).max(0.0)`.
    pub(super) fn slack_seconds(&self) -> f64 {
        self.admission.slack_seconds()
    }

    /// Per-layer idle drive slack `((C - U * t_bw).max(0.0)) / L`.
    pub(super) fn layer_idle(&self, layers: usize) -> f64 {
        self.admission.layer_idle(layers)
    }

    /// Per-step speculative prefetch byte budget `(C - U * t_bw).max(0.0) * P_peak`.
    pub(super) fn prefetch_byte_budget(&self) -> u64 {
        self.admission.prefetch_byte_budget()
    }

    /// Pipelined marginal bandwidth time `t_bw = b / P_peak` of an expert of
    /// `bytes` on the measured drive line; `0.0` before the line is measured.
    pub(super) fn transfer_seconds(&self, bytes: u64) -> f64 {
        self.admission.transfer_seconds(bytes)
    }

    /// Measured per-expert drive service time for speculative budget
    /// accounting: live `effective_stall(bytes)` (capturing scattered read
    /// latency + filesystem overhead such as APFS `F_NOCACHE`), floored at
    /// `transfer_seconds(bytes)` so pipelined bandwidth is never underpriced.
    pub(super) fn measured_read_seconds(&self, bytes: u64) -> f64 {
        let t_bw = self.admission.transfer_seconds(bytes);
        self.admission
            .effective_stall(bytes)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(t_bw)
            .max(t_bw)
    }

    /// Remaining physical drive service time for an inbound read with
    /// `remaining_bytes` left out of `total_bytes`: scales
    /// `measured_read_seconds(total_bytes)` linearly by
    /// `remaining_bytes / total_bytes`, so an unstarted read
    /// (`remaining_bytes == total_bytes`) carries the exact same physical
    /// service cost as when newly admitted, and completed progress is credited
    /// once.
    pub(super) fn remaining_read_seconds(&self, total_bytes: u64, remaining_bytes: u64) -> f64 {
        if total_bytes == 0 || remaining_bytes == 0 {
            return 0.0;
        }
        let full = self.measured_read_seconds(total_bytes);
        let frac = (remaining_bytes.min(total_bytes) as f64) / (total_bytes as f64);
        full * frac
    }
}

/// Where a route served a choice from, by its routing record's source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// A bank record no landing writes: a source `>= 0` where the device
    /// places beside a host tier, the record.
    Bank(u32),
    /// A record misses land into: a host tier's, read in place (a source
    /// `-2 - t`), or on unified memory the bank's own, the one store (a
    /// source `>= 0`).
    Tier,
    /// Neither (a source `-1`): read from the file and landed into the tier.
    File,
}

impl Use {
    /// Where a source word served a choice from, by who places into the
    /// bank (`placer`): beside a host tier a record `>= 0` is the device's
    /// bank, on unified memory the one store misses land into.
    fn of(source: i32, placer: crate::planning::Placer) -> Self {
        match source {
            0.. => match placer {
                crate::planning::Placer::Tier => Self::Bank(source.unsigned_abs()),
                crate::planning::Placer::Bank => Self::Tier,
            },
            -1 => Self::File,
            _ => Self::Tier,
        }
    }
}

/// What a decode pass's misses beside a host tier held each resource, of
/// its streamed layers' refined lines (`Telemetry::with_observed`): the
/// link's seconds of its reads in place (each layer's misses the CPU site
/// did not serve, at the link's line) and its moves; the CPU site's
/// requests' path time; host memory's reads (every miss served, read by
/// the CPU or over the link, every file miss landed, every record moved)
/// at the memory's line; and what its misses served on the CPU or over the
/// link held the pass past its hits, each layer's by the cost function
/// (`ExpertLines::serve`). None of a layer without a host tier: on unified
/// memory the GPU reads its misses in place from the memory `C` reads.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PassService {
    link: f64,
    cpu: f64,
    memory: f64,
    served: f64,
}

impl PassService {
    /// The pass's service, each layer's `routed` experts, of them `tiered`
    /// served from the host tier and `absent` from the file (landed into
    /// it), `sites` the CPU site's served misses and path time, beside
    /// `moved` (the moves' link seconds and records), `ahead_landings` (hidden
    /// Drive prefetch landings into host memory), and `staged_records`
    /// (`LinkMover` opportunistic staging records read from host memory) of `lines`.
    #[allow(clippy::too_many_arguments)]
    fn of(
        lines: &[ExpertLines],
        routed: &[RoutedRead],
        tiered: &[Vec<usize>],
        absent: &[u64],
        sites: &[(u64, Duration)],
        moved: (f64, f64),
        ahead_landings: f64,
        staged_records: f64,
    ) -> Self {
        let mut service = Self { link: moved.0, ..Self::default() };
        let (mut memory, layers) = (0., lines.len() as f64);
        for (layer, lines) in lines.iter().enumerate() {
            let Some(line) = lines.host.memory else {
                continue;
            };
            let tiered_count = tiered[layer].len() as u64;
            let misses = tiered_count + absent[layer];
            let (cpu, path) = sites[layer];
            let experts = routed[layer].experts.len();
            let rows = match experts {
                0 => 1.,
                experts => routed[layer].choices as f64 / experts as f64,
            };
            // Only host-tier misses (`tiered`) are served without parking on
            // the file; file misses (`absent`) are already accounted in
            // `Pass::parked`, so excluding them here avoids double-subtracting
            // them in `Terms::compute`.
            let hits = Hits { experts: experts.saturating_sub(tiered_count as usize) as f64, rows };
            let served = lines.serve(magnitude_cost_model::Pass::Decode, &[hits], &vec![Miss { rows, ready_seconds: 0. }; tiered_count as usize]);
            service.served += served.exposed.total();
            service.link += misses.saturating_sub(cpu) as f64 * lines.gpu.link.nanoseconds(rows) * 1e-9;
            service.cpu += path.as_secs_f64();
            service.memory += (misses + absent[layer]) as f64 * line.get() * 1e-9;
            memory += line.get() * 1e-9 / layers;
        }
        service.memory += (moved.1 + ahead_landings + staged_records) * memory;
        service
    }
}

/// Mean host DDR transfer time per byte (`1 / B_joint` or `1 / B_mem`,
/// seconds/byte) across layers with a host tier; `None` on unified memory.
fn host_memory_secs_per_byte(lines: &[ExpertLines]) -> Option<f64> {
    let (mut sum, mut count) = (0.0, 0usize);
    for layer in lines {
        if let Some(mem) = layer.host.contended_memory() {
            if layer.host.record_bytes > 0 {
                sum += (mem.get() * 1e-9) / layer.host.record_bytes as f64;
                count += 1;
            }
        }
    }
    (count > 0).then(|| sum / count as f64)
}

/// What one sequence's tokens' routes show (`routed`, each streamed layer's
/// experts, ascending; `absent`, each layer's file misses among them; `keys`,
/// per-layer per-row choices when available on multi-row verify/front passes),
/// lagged against its tokens before (`recent`, most recent first), which they
/// then join: at each lag `j`, the experts a token chose that none of the `j`
/// tokens before chose, at every layer they were seen; its picks, and those
/// the bank held.
///
/// On multi-row single-sequence passes (e.g. `Verify(5)` with 6 rows), feeding
/// each row `0..=k` individually from `keys` measures true per-token lag
/// sharing (`fresh[0..LAGS]`) on the very first pass instead of pushing the
/// multi-row union as a single token (which flattened `fresh[j]` and caused
/// `shadow_verify_misses` to overestimate wider verify passes linearly).
fn lagged(
    recent: &mut std::collections::VecDeque<Vec<Vec<usize>>>,
    routed: &[RoutedRead],
    absent: &[u64],
    keys: Option<&StepKeys>,
) -> Routed {
    let mut lags = Routed::default();
    for (layer, read) in routed.iter().enumerate() {
        lags.picks += read.choices as f64;
        lags.held += read.choices.saturating_sub(absent[layer]) as f64;
    }
    let mut push_token = |token_experts: Vec<Vec<usize>>| {
        for (layer, experts) in token_experts.iter().enumerate() {
            if experts.is_empty() {
                continue;
            }
            let mut seen = Vec::<usize>::new();
            for (lag, before) in recent.iter().enumerate() {
                if before[layer].is_empty() {
                    break;
                }
                seen.extend(&before[layer]);
                lags.fresh[lag] += experts.iter().filter(|expert| !seen.contains(*expert)).count() as f64;
                lags.layers[lag] += 1.;
            }
        }
        recent.push_front(token_experts);
        recent.truncate(LAGS);
    };
    if let Some(keys) = keys.filter(|k| k.layers.len() == routed.len() && k.depths.len() > 1) {
        let per_layer: Vec<_> = (0..routed.len()).map(|layer| keys.rows(layer)).collect();
        let rows = per_layer[0].row_count();
        for row in 0..rows {
            let token_experts = per_layer.iter().map(|layer_rows| layer_rows.row_experts(row)).collect();
            push_token(token_experts);
        }
    } else {
        let token_experts = routed.iter().map(|read| read.experts.clone()).collect();
        push_token(token_experts);
    }
    lags
}

/// Deduplication multiplier `M(depth) / u_1` matching
/// `Regime::shadow_verify_misses`: converts a verify pass's total distinct
/// misses across `1 + depth` rows back to the equivalent single-token miss
/// rate `u_1` so `shadow_verify_misses(u_1, depth) == missed_total` exactly.
fn verify_miss_scale(routed: &Routed, depth: usize) -> f64 {
    if depth == 0 {
        return 1.0;
    }
    let Some(f1) = (routed.layers[0] > 0.0).then(|| routed.fresh[0] / routed.layers[0]).filter(|&f| f > 0.0) else {
        return (1 + depth) as f64;
    };
    let mut last = f1;
    let mut extra = 0.0;
    for j in 1..=depth {
        let fj = if j - 1 < LAGS && routed.layers[j - 1] > 0.0 {
            let v = routed.fresh[j - 1] / routed.layers[j - 1];
            last = v;
            v
        } else {
            last
        };
        extra += fj / f1;
    }
    1.0 + extra
}

/// A step still running: its accumulated cost and wall-clock wait intervals.
struct RunningStep {
    cost: StepCost,
    /// Wall-clock `[start, end]` intervals during which the step was parked
    /// waiting on request dispatch (`Telemetry::serve`) or demand reads
    /// landing (`Telemetry::landed`). Taking their union clipped to the step
    /// window avoids double-counting overlapping concurrent layer reads.
    layer_wait: Vec<(Instant, Instant)>,
}

impl RunningStep {
    fn of(layers: usize) -> Self {
        Self {
            cost: StepCost::of(layers),
            layer_wait: Vec::new(),
        }
    }
}

/// The costs as serving records them: the steps still running keep theirs
/// until they complete.
struct Costs {
    layers: Vec<LayerCost>,
    reads: RequestReads,
    /// Each bank group's landing line, observed from its requests' landings
    /// ([`Telemetry::landings_ended`]).
    landings: Vec<seismic::measure::Line<2>>,
    /// Each streamed layer's CPU site requests, observed as they took
    /// (`Telemetry::complete_step`).
    sites: Vec<SiteRequests>,
    /// Each streamed layer's block line, observed from sampled decode
    /// steps (`Telemetry::complete_step`): its block's device time over its
    /// hits, link misses and sited misses, each an expert of one row, the
    /// time its rows past each one's first take at the step's lines taken
    /// from it, as a site's requests are (`SiteRequests`).
    blocks: Vec<seismic::measure::Line<4>>,
    /// Each bank group's device convert (its landing launches'), once the job measured
    /// it ([`Telemetry::device_convert`]).
    convert: Vec<Option<magnitude_cost_model::RecordLine>>,
    /// Measured host DDR transfer time per byte (`1 / B_joint` or `1 / B_mem`,
    /// seconds/byte) from the latest observed `ExpertLines`; `None` on unified
    /// memory or before lines are observed.
    host_memory_secs_per_byte: Option<f64>,
    front: FrontSkips,
    /// What the reads ahead's bytes were spent on ([`Telemetry::spent`]),
    /// and as the last step's end saw it.
    spent: AheadUse,
    spent_seen: AheadUse,
    /// The reads ahead an exact row used since the last decode pass was
    /// timed, and their bytes: the drive time of those its exact rows
    /// needed that were read ahead, which the next pass counts.
    used_ahead: (u64, u64),
    /// The promotions' copies completed since the last decode pass was
    /// timed: the seconds they held the link and the records they read
    /// ([`Telemetry::moved`]), which the next pass counts.
    moved: (f64, f64),
    /// Opportunistic link staging transfers completed since the last decode
    /// pass was timed: tracked separately from permanent `moved` so
    /// `POLICY_LINK_BUSY_NS` and promotion earning are never polluted.
    staged_link: (f64, f64),
    /// The decode passes as measured ([`Passes`]).
    passes: Passes,
    /// The experts each streamed layer's exact row chose at its sequence's
    /// latest passes, most recent first, at most [`LAGS`] of them: what a
    /// pass's routes are lagged against ([`lagged`]). A pass of several
    /// sequences' rows, or a prompt, begins them again.
    recent: std::collections::VecDeque<Vec<Vec<usize>>>,
    /// True immediately after a `LaunchWork::Prompt` step churned the bank:
    /// the next target decode step warms the decode working set and still
    /// executes / advances `Stands` / feeds `Shadows::log`, but is excluded
    /// from `Passes::sums` and `Shadows::verify_delta` so a 3x cold-bank
    /// post-prefill spike never poisons regime pricing.
    after_prompt: bool,
    /// Each volume's counts (`Routing::volumes`) as the last step's end
    /// saw it, from none: the first step counts what each read since the
    /// process began.
    looked: Vec<seismic_io::Totals>,
    running: BTreeMap<Step, RunningStep>,
    completed: Option<(Step, StepCost)>,
    group: Option<Counted>,
}

/// What prediction had done for a miss when its request came, as the
/// performance model takes it (`assessment::streaming`): a hint's read
/// still reading it, which the request
/// waits out (a hint is always the layer before's route's), or neither:
/// read on demand. The one classification a layer's cost
/// ([`LayerCost`]) and its step's anticipation read.
#[derive(Clone, Copy)]
pub(super) enum Anticipation {
    Reading,
    Demand,
}

/// One request's cost.
#[derive(Default)]
pub(super) struct RequestCost {
    pub(super) misses: u64,
    pub(super) bytes: u64,
    /// The misses the device served from the host tier, and the rest by
    /// [`Anticipation`].
    pub(super) hosted: u64,
    pub(super) anticipated: [u64; 2],
    /// Its lead (`LayerCost::lead`), where it saw a read of its misses.
    pub(super) lead: Option<u64>,
    /// The absent experts it read (not kept already).
    pub(super) missed: Vec<usize>,
    pub(super) parked: Duration,
    /// What the request waited for its reads (a scratch request's; a
    /// decode request's reads land after it is served, [`Telemetry::landed`]).
    pub(super) read: Duration,
}

/// What the prompt-group size and merge-set rules read for one streamed layer
/// ([`GroupFacts`]): the compute of one scratch-served step there, measured
/// on this run (the mean of the latest group's steps measured there:
/// [`GroupLayer::compute_of`]), the experts the layer holds, the experts
/// the last scratch-served group to end there read from the file and
/// pulled from the host tier there (its [`GroupLayer::conveyed`] and
/// [`GroupLayer::pulled`] once its last step's request there is taken:
/// [`Telemetry::group`]), the union the last prompt group the stack was fed
/// read there (`union`: its experts at their depths and the choices routed
/// to each, [`Telemetry::flush`]), one expert's stored bytes, one pull's
/// resident bytes where prompt groups pull from a host tier
/// (`TierPulls::bytes`), and the layer's experts.
#[derive(Clone)]
pub(super) struct LayerFacts {
    pub(super) compute: Option<Duration>,
    pub(super) held: usize,
    /// The experts its host records hold alone (a host tier's, exclusive of
    /// the bank), as the watcher last published them.
    pub(super) alone: usize,
    pub(super) read: Option<u64>,
    pub(super) pulled: Option<u64>,
    pub(super) union: Option<GroupUnion>,
    pub(super) bytes: u64,
    /// The resident bytes one pull of its experts copies, where prompt groups
    /// pull from a host tier (`TierPulls::bytes`).
    pub(super) resident: Option<u64>,
    pub(super) experts: usize,
}

impl LayerFacts {
    /// The experts the next group will read from the file and pull from
    /// the host tier at this layer ([`GroupFacts::terms`]), which need no
    /// measured compute.
    fn cold(&self) -> (u64, u64) {
        let lacked = self
            .experts
            .checked_sub(self.held)
            .expect("a layer's bank holds no more experts than the layer has");
        let alone = self.resident.map_or(0, |_| self.alone);
        let filed = lacked
            .checked_sub(alone)
            .expect("the host tier holds alone no more experts than the bank lacks");
        (self.read.unwrap_or(filed as u64), self.pulled.unwrap_or(alone as u64))
    }
}

/// What the prompt-group size rule reads ([`Telemetry::group_size`]), per
/// streamed layer ([`LayerFacts`]), and the scratch tier's window count.
pub(super) struct GroupFacts {
    pub(super) layers: Vec<LayerFacts>,
    pub(super) windows: u64,
}

impl GroupFacts {
    /// Each layer's terms of its group's stages ([`Stages`]): its step's
    /// compute, and the experts the next group will read from the file and
    /// pull from the host tier there. That is what the last group to end
    /// there read and pulled: a request's prompt groups have one size and
    /// route over a bank that only grows as its use fills it, so the reads of
    /// the group before predict a group's. Before any group has ended there,
    /// every expert the layer lacks now (a prompt's first group reads cold),
    /// those the host tier holds alone pulled where prompt groups pull, the
    /// rest read. A group that reads more than this (a new prompt's first,
    /// routing elsewhere) exposes read time: its steps wait for every expert
    /// they route whatever their merge sets, so nothing computes wrongly.
    /// None until the run has measured every layer's compute.
    pub(super) fn terms(&self) -> Option<Vec<GroupLayerTerms>> {
        self.layers
            .iter()
            .map(|layer| {
                let (filed, tiered) = layer.cold();
                Some(GroupLayerTerms { compute_seconds: layer.compute?.as_secs_f64(), filed, tiered })
            })
            .collect()
    }

    /// [`Telemetry::group_size`] along each layer's `lines` and the read
    /// line `line`: a group runs to capacity until the run has measured
    /// every layer and priced its lines.
    pub(super) fn group_size(&self, lines: Option<&[ExpertLines]>, line: Option<ReadLine>, notice: Notice, capacity: usize) -> usize {
        match (self.terms(), lines, line) {
            (Some(layers), Some(lines), Some(line)) => Stages { layers: layers.as_slice(), lines, line, notice }.size(capacity),
            _ => capacity,
        }
    }

    /// [`Telemetry::merge_sets`] along each layer's `lines`, the read line
    /// `line` and the passes' price `pass`. Until the run has measured
    /// every layer, counted a group's union at each and priced its lines
    /// and passes, nothing prices a set: a layer with nothing cold after it
    /// merges whole, as the rule would, and any other runs its first back
    /// alone, the least compute that starts the next layer's reads before
    /// the pass ends.
    pub(super) fn merge_sets(&self, lines: Option<&[ExpertLines]>, line: Option<ReadLine>, pass: Option<&ExpertPass>, notice: Notice, steps: usize) -> Vec<usize> {
        if self.windows > 1 {
            return vec![steps; self.layers.len()];
        }
        let unions = self.layers.iter().map(|layer| layer.union.as_ref()).collect::<Option<Vec<_>>>();
        match (self.terms(), unions, lines, line, pass) {
            (Some(layers), Some(unions), Some(lines), Some(line), Some(pass)) => {
                Stages { layers: layers.as_slice(), lines, line, notice }.merge_sets(steps, &unions, pass)
            }
            _ => (0..self.layers.len())
                .map(|layer| match self.layers.get(layer + 1).is_some_and(|next| next.cold() != (0, 0)) {
                    true => steps.saturating_sub(1).max(1),
                    false => steps,
                })
                .collect(),
        }
    }
}

/// What the load's routing is read from: each streamed layer's group and
/// map, its routing records (`routed_route_streamed`, shaped by `words`),
/// and its group reads of the places a group holds, the layer's `experts`
/// words each.
struct Routing {
    // Resident record pitches from the tier allocation, including padding.
    // These estimate the payload of the selected records, not PCIe traffic.
    mesh_tier_pitches: Option<Vec<u64>>,
    maps: Vec<(usize, crate::experts::map::MapView)>,
    stacks: Vec<usize>,
    records: Vec<Words>,
    words: RegionWords,
    reads: Mutex<GroupReadWords>,
    experts: Vec<usize>,
    /// Who places into the bank, which tells what a source `>= 0` is
    /// ([`Use`]).
    placer: crate::planning::Placer,
    /// `K`: a row's choices.
    selected: usize,
    /// Per streamed layer, whether it belongs to a separate draft model
    /// (`Layer::draft`). Target decode steps write routing records only for
    /// non-draft layers, and draft decode steps only for draft layers.
    draft: Vec<bool>,
    /// The volumes its files lie on (`ExpertSource::volumes`).
    volumes: Vec<seismic_io::Volume>,
}

/// Each streamed layer's group reads (`BankPart::GroupReads`) of `places`
/// chain places, as the bank holds them now (`ExpertBank::hold_places`).
pub(super) struct GroupReadWords {
    pub(super) layers: Vec<super::PlacedLayerWords>,
    pub(super) places: usize,
}

/// What the ranking's stack is fed, in the device's order: a prompt group's reads
/// as it ends (its passes' records, `Telemetry::group_read`) and a decode
/// step's as it completes (its routing records), fed once every step of the
/// group and of those before it has ended, by group, layer, then sequence.
/// A completed speculative verify step awaiting its per-request `accepted`
/// verdict(s) (`Shared::decided` / `Shared::discarded`) before entering
/// `Feed::pending`, so rejected draft rows past `accepted` never pollute
/// `History` or `Calibration`.
struct PendingVerifyFeed {
    sequence: Step,
    group: Step,
    row_requests: Vec<crate::operation::RequestId>,
    row_experts: Vec<Vec<(u8, u16)>>,
    keys: std::sync::Arc<StepKeys>,
    counted: Option<CountedLaunch>,
    clock: crate::experts::horizon::Tokens,
}

struct Feed {
    /// The reads not yet fed, each with its group and what it is.
    pending: Vec<(Step, RoutedRead, Fed)>,
    /// At most one completed verify step waiting for its verdict(s).
    pending_verify: Option<PendingVerifyFeed>,
    /// Verdicts accumulated for a verify step `(step, [(request, outcome)], complete)`.
    verify_verdicts: Option<(Step, Vec<(crate::operation::RequestId, super::VerifyOutcome)>, bool)>,
    /// The last step's end.
    ended: Option<Instant>,
}

impl Feed {
    /// If `pending_verify` and its completed `verify_verdicts` are both present
    /// for the same step, filter out rejected draft rows (`depth > accepted`)
    /// and move the accepted rows into `self.pending`.
    fn flush_verify(&mut self) {
        let ready = matches!(
            (&self.pending_verify, &self.verify_verdicts),
            (Some(pv), Some((step, _, true))) if pv.sequence == *step
        );
        if !ready {
            return;
        }
        let pv = self.pending_verify.take().expect("checked ready");
        let (_, verdicts, _) = self.verify_verdicts.take().expect("checked ready");
        let keep: Vec<bool> = pv
            .row_requests
            .iter()
            .zip(&pv.keys.depths)
            .map(|(&req, &depth)| match verdicts.iter().find_map(|&(r, o)| (r == req).then_some(o)) {
                Some(super::VerifyOutcome::Committed(accepted)) => u32::from(depth) <= accepted,
                Some(super::VerifyOutcome::Discarded) => false,
                None => depth == 0,
            })
            .collect();
        let filtered_keys = std::sync::Arc::new(pv.keys.filter_rows(&keep));
        for (layer, row_choices) in pv.row_experts.into_iter().enumerate() {
            if row_choices.is_empty() {
                continue;
            }
            let mut experts = Vec::new();
            let mut choices = 0u64;
            for (row, expert) in row_choices {
                if keep.get(usize::from(row)).copied().unwrap_or(false) {
                    experts.push(usize::from(expert));
                    choices += 1;
                }
            }
            experts.sort_unstable();
            experts.dedup();
            if !experts.is_empty() {
                let read = RoutedRead { sequence: pv.sequence, layer, experts, choices };
                self.pending.push((
                    pv.group,
                    read,
                    Fed::TargetDecode { counted: pv.counted, keys: Some(filtered_keys.clone()), clock: pv.clock },
                ));
            }
        }
    }
}

/// What a read fed to the stack is: a decode step's, counted while its load
/// records it, or a prompt group's union, counted into the group-read
/// curve (`Stack::read_group`), with the group's steps, the steps its pass
/// merged at the layer, and the choices its rows routed to each expert read,
/// in the read's order.
enum Fed {
    /// A target decode (or grouped target verify) read, counted with its
    /// step's launch where the step is (`counted`), its step's selection keys
    /// where its launch wrote them (`keys`), and its target token-clock
    /// position captured while the step was still live on `Clock`'s ring.
    TargetDecode {
        counted: Option<CountedLaunch>,
        keys: Option<std::sync::Arc<StepKeys>>,
        clock: crate::experts::horizon::Tokens,
    },
    /// A banked draft decode read (`StepRoute::DraftDecode`): updates shared
    /// ranking and decode-depth accounting without a target clock stamp or
    /// target shadow feed.
    DraftDecode {
        keys: Option<std::sync::Arc<StepKeys>>,
    },
    Group { steps: usize, merged: usize, choices: Vec<u32> },
}

/// What the stack's readers read of it, as its last feed left it
/// ([`Telemetry::feed_stack`]): none of them feeds it or waits on its lock,
/// so a reader never waits behind the milliseconds a feed takes.
struct Ranked {
    /// The load's counted decode ([`Stack::live`]).
    live: Option<magnitude_cost_model::LiveDecode>,
}

/// Everything telemetry records, under its one lock.
struct Recorded {
    costs: Costs,
    facts: GroupFacts,
    feed: Feed,
    ranked: Ranked,
    /// Each group's decode capacity, as residency last published it
    /// (`Directory::capacities`).
    records: Vec<usize>,
}

/// One completed decode step's measured misses per token queued for
/// `Shadows::executed` on `expert-residenc` without blocking `magnitude-main`.
/// Epoch and clock are read under `self.shadows` in [`Telemetry::shadow`], so
/// `Shadows::deltas` never receives a detached stale epoch or clock.
struct ExecutedStep {
    verifies: bool,
    depth: usize,
    real: f64,
    verify_delta_epoch: u64,
}

/// Short-locked bridge between `magnitude-main` and `Shadows` on
/// `expert-residenc`: never held during `Shadows::step()`, so `complete_step`
/// and `measured` never block behind shadow stepping.
struct ShadowState {
    pending_executed: Vec<ExecutedStep>,
    /// Monotonic epoch incremented synchronously by `complete_step` whenever a
    /// verify re-probe clears stale verify measurements. `expert-shadows`
    /// resets `Shadows::verify_delta` when its applied epoch lags this and
    /// discards older queued verify observations; while an in-flight batch's
    /// epoch lags `verify_delta_epoch`, published `gaps[1]` deltas are kept
    /// `Delta::Unmeasured` synchronously.
    verify_delta_epoch: u64,
    gaps: [[Option<Gap>; DEPTHS]; 2],
    front_delta: Option<(RegimeEpoch, f64)>,
}

impl Default for ShadowState {
    fn default() -> Self {
        Self {
            pending_executed: Vec::new(),
            verify_delta_epoch: 0,
            gaps: [[None; DEPTHS]; 2],
            front_delta: None,
        }
    }
}

/// Per-regime/epoch tally of inter-park per-layer compute gaps (`c_layer_tail`).
#[derive(Clone, Copy, Debug, Default)]
struct LayerTailTally {
    sum_secs: f64,
    count: u64,
}

impl crate::experts::horizon::Tally for LayerTailTally {
    fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Per-regime/epoch tally of decode-step volume I/O totals for `Telemetry::line()`.
#[derive(Clone, Copy, Debug, Default)]
struct StorageTotalsTally {
    totals: seismic_io::Totals,
}

impl crate::experts::horizon::Tally for StorageTotalsTally {
    fn is_empty(&self) -> bool {
        self.totals.busy <= 0.0
    }
}

/// Contiguous active-burst wall time and drive-active interval accumulator,
/// locked only on `0 <-> 1` active-read transitions, burst start/end, and
/// summary snapshots. Never counts idle server time between requests.
struct DriveClock {
    active_decode_steps: usize,
    in_draft_window: bool,
    burst_since: Option<Instant>,
    burst_wall_ns: u64,
    active_since: Option<Instant>,
    active_ns: u64,
    /// Instant when the last in-flight demand read for a layer finished during
    /// an active decode step, cleared when the next layer's `FILE_REQUEST`
    /// arrives or the decode step ends. Measuring demand-idle -> next-request
    /// avoids feedback collapse when speculative reads fill the gap.
    demand_idle_since: Option<Instant>,
    /// Model/step-derived upper bound (`4 * layer_compute_s`) on a single
    /// inter-layer compute gap sample to reject scheduler pauses or inter-request
    /// spans without dropping valid slow-GPU / large-model layer tails. `None`
    /// before pricing or the first decode step completes (all finite positive
    /// samples accepted).
    max_layer_tail_secs: Option<f64>,
    /// Current `(regime_epoch, bank_epoch)` keying `c_layer_tail`.
    regime: RegimeEpoch,
    bank_epoch: u64,
    /// Regime- and bank-epoch-windowed inter-park per-layer compute gap
    /// (`c_layer_tail`), automatically invalidated when `regime` advances.
    c_layer_tail: RegimeWindow<LayerTailTally>,
}

impl Default for DriveClock {
    fn default() -> Self {
        Self {
            active_decode_steps: 0,
            in_draft_window: false,
            burst_since: None,
            burst_wall_ns: 0,
            active_since: None,
            active_ns: 0,
            demand_idle_since: None,
            max_layer_tail_secs: None,
            regime: RegimeEpoch::ZERO,
            bank_epoch: 0,
            c_layer_tail: RegimeWindow::new(RegimeEpoch::ZERO, 0),
        }
    }
}

impl DriveClock {
    fn is_burst_active(&self) -> bool {
        self.active_decode_steps > 0 || self.in_draft_window
    }

    fn is_decode_active(&self) -> bool {
        self.active_decode_steps > 0 && !self.in_draft_window
    }

    fn observe_layer_tail(&mut self, now: Instant) {
        if let Some(since) = self.demand_idle_since.take() {
            let gap = now.saturating_duration_since(since).as_secs_f64();
            let within_bound = self.max_layer_tail_secs.is_none_or(|bound| gap <= bound);
            if gap > 0.0 && gap.is_finite() && within_bound {
                let tally = self.c_layer_tail.count(self.regime, self.bank_epoch);
                tally.sum_secs += gap;
                tally.count += 1;
            }
        }
    }

    fn c_layer_tail_secs(&mut self) -> f64 {
        self.c_layer_tail
            .read(self.regime, self.bank_epoch)
            .map_or(0.0, |(prev, curr)| {
                let count = prev.count + curr.count;
                if count > 0 {
                    (prev.sum_secs + curr.sum_secs) / count as f64
                } else {
                    0.0
                }
            })
    }

    fn sync_burst(&mut self, now: Instant, reads_active: bool) {
        if !self.is_decode_active() {
            self.demand_idle_since = None;
        }
        if self.is_burst_active() {
            if self.burst_since.is_none() {
                self.burst_since = Some(now);
            }
            if reads_active && self.active_since.is_none() {
                self.active_since = Some(now);
            }
        } else {
            if let Some(since) = self.burst_since.take() {
                self.burst_wall_ns =
                    self.burst_wall_ns.saturating_add(now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64);
            }
            if let Some(since) = self.active_since.take() {
                self.active_ns =
                    self.active_ns.saturating_add(now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64);
            }
        }
    }
}

/// Current bank residency reported alongside engagement lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ResidencySnapshot {
    pub(super) vram_slots: u64,
    pub(super) host_slots: u64,
    pub(super) total_experts: u64,
    pub(super) vram_held: u64,
    pub(super) vram_capacity: u64,
    pub(super) vram_reserve: u64,
}

/// Cumulative baseline of counters at the end of the previous completed
/// request, used to compute per-request deltas without touching hot paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RequestBaseline {
    burst_wall_ns: u64,
    active_ns: u64,
    ssd_bytes_decode_burst: u64,
    ssd_bytes_request_total: u64,
    bytes_hidden: u64,
    bytes_exposed: u64,
    staged_hits: u64,
    link_staged_hits: u64,
    link_staged_bytes: u64,
    landed_hits: u64,
    carryover_hits: u64,
    carryover_wasted: u64,
    dma_calls: u64,
    dma_skipped_zero_miss: u64,
    dma_experts_landed: u64,
    dma_bytes_landed: u64,
    dma_overflow_experts: u64,
    dma_host_wait_ns: u64,
    growth_refusals: u64,
    cpu_site_jobs: u64,
    cpu_site_experts: u64,
}

/// Snapshot of [`DriveEngagement`] cumulative counters emitted on load
/// settlement.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct EngagementSnapshot {
    pub(super) drive_busy_fraction: f64,
    pub(super) burst_wall_ns: u64,
    pub(super) active_drive_ns: u64,
    pub(super) ssd_bytes_decode_burst: u64,
    pub(super) ssd_bytes_request_total: u64,
    pub(super) bytes_hidden: u64,
    pub(super) bytes_exposed: u64,
    pub(super) staged_hits: u64,
    pub(super) link_staged_hits: u64,
    pub(super) link_staged_bytes: u64,
    pub(super) landed_hits: u64,
    pub(super) carryover_hits: u64,
    pub(super) carryover_wasted: u64,
    pub(super) dma_calls: u64,
    pub(super) dma_skipped_zero_miss: u64,
    pub(super) dma_experts_landed: u64,
    pub(super) dma_bytes_landed: u64,
    pub(super) dma_overflow_experts: u64,
    pub(super) dma_host_wait_ns: u64,
    pub(super) growth_refusals: u64,
    pub(super) cpu_site_jobs: u64,
    pub(super) cpu_site_experts: u64,
}

impl EngagementSnapshot {
    pub(super) fn has_activity(&self) -> bool {
        self.drive_busy_fraction > 0.0
            || self.ssd_bytes_decode_burst > 0
            || self.ssd_bytes_request_total > 0
            || self.bytes_hidden > 0
            || self.bytes_exposed > 0
            || self.staged_hits > 0
            || self.link_staged_hits > 0
            || self.link_staged_bytes > 0
            || self.landed_hits > 0
            || self.carryover_hits > 0
            || self.carryover_wasted > 0
            || self.dma_calls > 0
            || self.dma_experts_landed > 0
            || self.dma_bytes_landed > 0
            || self.dma_overflow_experts > 0
            || self.dma_host_wait_ns > 0
            || self.growth_refusals > 0
            || self.cpu_site_jobs > 0
            || self.cpu_site_experts > 0
    }

    pub(super) fn format_line(&self, residency: ResidencySnapshot) -> String {
        let burst_wall_ms = self.burst_wall_ns as f64 / 1_000_000.0;
        let active_drive_ms = self.active_drive_ns as f64 / 1_000_000.0;
        let dma_wait_ms = self.dma_host_wait_ns as f64 / 1_000_000.0;
        format!(
            "drive_busy_fraction={:.3} burst_wall_ms={:.3} active_drive_ms={:.3} ssd_bytes_decode_burst={} ssd_bytes_request_total={} bytes_hidden={} bytes_exposed={} staged_hits={} link_staged_hits={} link_staged_bytes={} landed_hits={} carryover_hits={} carryover_wasted={} dma_calls={} dma_skipped_zero_miss={} dma_experts={} dma_bytes={} dma_overflow={} dma_wait_ms={:.3} growth_refusals={} cpu_site_jobs={} cpu_site_experts={} vram_slots={} host_slots={} total_experts={}",
            self.drive_busy_fraction,
            burst_wall_ms,
            active_drive_ms,
            self.ssd_bytes_decode_burst,
            self.ssd_bytes_request_total,
            self.bytes_hidden,
            self.bytes_exposed,
            self.staged_hits,
            self.link_staged_hits,
            self.link_staged_bytes,
            self.landed_hits,
            self.carryover_hits,
            self.carryover_wasted,
            self.dma_calls,
            self.dma_skipped_zero_miss,
            self.dma_experts_landed,
            self.dma_bytes_landed,
            self.dma_overflow_experts,
            dma_wait_ms,
            self.growth_refusals,
            self.cpu_site_jobs,
            self.cpu_site_experts,
            residency.vram_slots,
            residency.host_slots,
            residency.total_experts,
        )
    }
}

/// Per-request delta of [`DriveEngagement`] counters emitted on request
/// completion (`expert engagement (request X)`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct RequestEngagementDelta {
    pub(super) drive_busy_fraction: f64,
    pub(super) req_burst_wall_ns: u64,
    pub(super) req_active_drive_ns: u64,
    pub(super) req_ssd_bytes_decode_burst: u64,
    pub(super) req_ssd_bytes_request_total: u64,
    pub(super) req_bytes_hidden: u64,
    pub(super) req_bytes_exposed: u64,
    pub(super) req_staged_hits: u64,
    pub(super) req_link_staged_hits: u64,
    pub(super) req_link_staged_bytes: u64,
    pub(super) req_landed_hits: u64,
    pub(super) req_carryover_hits: u64,
    pub(super) req_carryover_wasted: u64,
    pub(super) req_dma_calls: u64,
    pub(super) req_dma_skipped_zero_miss: u64,
    pub(super) req_dma_experts: u64,
    pub(super) req_dma_bytes: u64,
    pub(super) req_dma_overflow: u64,
    pub(super) req_dma_wait_ns: u64,
    pub(super) req_growth_refusals: u64,
    pub(super) req_cpu_site_jobs: u64,
    pub(super) req_cpu_site_experts: u64,
}

impl RequestEngagementDelta {
    pub(super) fn has_activity(&self) -> bool {
        self.drive_busy_fraction > 0.0
            || self.req_ssd_bytes_decode_burst > 0
            || self.req_ssd_bytes_request_total > 0
            || self.req_bytes_hidden > 0
            || self.req_bytes_exposed > 0
            || self.req_staged_hits > 0
            || self.req_link_staged_hits > 0
            || self.req_link_staged_bytes > 0
            || self.req_landed_hits > 0
            || self.req_carryover_hits > 0
            || self.req_carryover_wasted > 0
            || self.req_dma_calls > 0
            || self.req_dma_experts > 0
            || self.req_dma_bytes > 0
            || self.req_dma_overflow > 0
            || self.req_dma_wait_ns > 0
            || self.req_growth_refusals > 0
            || self.req_cpu_site_jobs > 0
            || self.req_cpu_site_experts > 0
    }

    pub(super) fn format_request_line(&self, residency: ResidencySnapshot) -> String {
        let burst_wall_ms = self.req_burst_wall_ns as f64 / 1_000_000.0;
        let active_drive_ms = self.req_active_drive_ns as f64 / 1_000_000.0;
        let dma_wait_ms = self.req_dma_wait_ns as f64 / 1_000_000.0;
        format!(
            "drive_busy_fraction={:.3} req_burst_wall_ms={:.3} req_active_drive_ms={:.3} req_ssd_bytes_decode_burst={} req_ssd_bytes_request_total={} req_bytes_hidden={} req_bytes_exposed={} req_staged_hits={} req_link_staged_hits={} req_link_staged_bytes={} req_landed_hits={} req_carryover_hits={} req_carryover_wasted={} req_dma_calls={} req_dma_skipped_zero_miss={} req_dma_experts={} req_dma_bytes={} req_dma_overflow={} req_dma_wait_ms={:.3} req_growth_refusals={} req_cpu_site_jobs={} req_cpu_site_experts={} vram_slots={} host_slots={} total_experts={} vram_held={}/{} vram_reserve={}",
            self.drive_busy_fraction,
            burst_wall_ms,
            active_drive_ms,
            self.req_ssd_bytes_decode_burst,
            self.req_ssd_bytes_request_total,
            self.req_bytes_hidden,
            self.req_bytes_exposed,
            self.req_staged_hits,
            self.req_link_staged_hits,
            self.req_link_staged_bytes,
            self.req_landed_hits,
            self.req_carryover_hits,
            self.req_carryover_wasted,
            self.req_dma_calls,
            self.req_dma_skipped_zero_miss,
            self.req_dma_experts,
            self.req_dma_bytes,
            self.req_dma_overflow,
            dma_wait_ms,
            self.req_growth_refusals,
            self.req_cpu_site_jobs,
            self.req_cpu_site_experts,
            residency.vram_slots,
            residency.host_slots,
            residency.total_experts,
            residency.vram_held,
            residency.vram_capacity,
            residency.vram_reserve,
        )
    }
}

/// Lightweight real-route engagement counters for drive prefetch, staging,
/// M7 decode DMA, and bank growth refusals: zero hot-path overhead (relaxed
/// atomics for all counters; mutexes only on `0 <-> 1` active-read transitions
/// and once per completed request for delta snapshotting).
pub(super) struct DriveEngagement {
    active_reads: AtomicUsize,
    active_demand_reads: AtomicUsize,
    burst_active: std::sync::atomic::AtomicBool,
    clock: Mutex<DriveClock>,
    last_request: Mutex<RequestBaseline>,
    /// Physical SSD bytes completed strictly inside the active decode/draft
    /// burst clock window (`burst_active == true`), so
    /// `ssd_bytes_decode_burst / active_drive_s` is an exact same-window
    /// physical SSD service rate.
    ssd_bytes_decode_burst: AtomicU64,
    /// Total physical SSD bytes completed across the full request (including
    /// inter-round gaps, straddling reads, and partial tensors completed before
    /// cancel/failure), so `ssd_bytes_request_total / committed_tokens` tracks
    /// true physical SSD work without allowing bytes to hide in inter-round gaps.
    ssd_bytes_request_total: AtomicU64,
    bytes_hidden: AtomicU64,
    bytes_exposed: AtomicU64,
    staged_hits: AtomicU64,
    /// On-time `LinkMover` RAM->VRAM `MAP_STAGE` hits and bytes (PCIe DMA only,
    /// kept strictly separate from SSD `bytes_hidden` / `staged_hits`).
    link_staged_hits: AtomicU64,
    link_staged_bytes: AtomicU64,
    landed_hits: AtomicU64,
    carryover_hits: AtomicU64,
    carryover_wasted: AtomicU64,
    dma_calls: AtomicU64,
    dma_skipped_zero_miss: AtomicU64,
    dma_experts_landed: AtomicU64,
    dma_bytes_landed: AtomicU64,
    dma_overflow_experts: AtomicU64,
    dma_host_wait_ns: AtomicU64,
    /// Per-phase breakdown of `dma_host_wait_ns`:
    /// `[phase_a_claim, phase_a_copy, phase_b_wait, phase_b_issue, signal_gate]`.
    dma_phase_ns: [AtomicU64; 5],
    dma_phase_last: Mutex<[u64; 5]>,
    /// Per-layer GPU decode timeline observed lock-free by `DecodeReactor`:
    /// `[ce_tail_file_ns, ce_tail_ram_ns, decode_back_ns, pre_ready_ns, self_gated_ns, inter_round_ns, reactor_file_cnt, reactor_ram_cnt, self_gated_cnt, self_gated_experts]`.
    decode_timeline: [AtomicU64; 10],
    decode_timeline_last: Mutex<[u64; 10]>,
    /// Monotonic epoch bumped whenever `take_decode_timeline_line()` seals a
    /// request's decode telemetry so `DecodeReactor` drops stale inter-round /
    /// self-gated timestamps across request boundaries (never leaking idle or
    /// prefill time into the next request's decode timeline).
    decode_timeline_epoch: AtomicU64,
    growth_refusals: AtomicU64,
}

impl Default for DriveEngagement {
    fn default() -> Self {
        Self {
            active_reads: AtomicUsize::new(0),
            active_demand_reads: AtomicUsize::new(0),
            burst_active: std::sync::atomic::AtomicBool::new(false),
            clock: Mutex::new(DriveClock::default()),
            last_request: Mutex::new(RequestBaseline::default()),
            ssd_bytes_decode_burst: AtomicU64::new(0),
            ssd_bytes_request_total: AtomicU64::new(0),
            bytes_hidden: AtomicU64::new(0),
            bytes_exposed: AtomicU64::new(0),
            staged_hits: AtomicU64::new(0),
            link_staged_hits: AtomicU64::new(0),
            link_staged_bytes: AtomicU64::new(0),
            landed_hits: AtomicU64::new(0),
            carryover_hits: AtomicU64::new(0),
            carryover_wasted: AtomicU64::new(0),
            dma_calls: AtomicU64::new(0),
            dma_skipped_zero_miss: AtomicU64::new(0),
            dma_experts_landed: AtomicU64::new(0),
            dma_bytes_landed: AtomicU64::new(0),
            dma_overflow_experts: AtomicU64::new(0),
            dma_host_wait_ns: AtomicU64::new(0),
            dma_phase_ns: std::array::from_fn(|_| AtomicU64::new(0)),
            dma_phase_last: Mutex::new([0; 5]),
            decode_timeline: std::array::from_fn(|_| AtomicU64::new(0)),
            decode_timeline_last: Mutex::new([0; 10]),
            decode_timeline_epoch: AtomicU64::new(0),
            growth_refusals: AtomicU64::new(0),
        }
    }
}

impl DriveEngagement {
    /// Mark a decode/verify burst step starting so `drive_busy_fraction`
    /// accumulates pure active-burst wall time (never inter-request idle gaps).
    pub(super) fn on_decode_began(&self, now: Instant) {
        let mut clock = self.clock.lock().expect("drive engagement clock");
        clock.active_decode_steps = clock.active_decode_steps.saturating_add(1);
        clock.in_draft_window = false;
        clock.sync_burst(now, self.active_reads.load(Ordering::Acquire) > 0);
        self.burst_active.store(clock.is_burst_active(), Ordering::Release);
    }

    /// Mark a decode/verify burst step ending.
    pub(super) fn on_decode_ended(&self, now: Instant) {
        let mut clock = self.clock.lock().expect("drive engagement clock");
        clock.active_decode_steps = clock.active_decode_steps.saturating_sub(1);
        clock.sync_burst(now, self.active_reads.load(Ordering::Acquire) > 0);
        self.burst_active.store(clock.is_burst_active(), Ordering::Release);
    }

    /// Mark an MTP draft window active or inactive (e.g. closed when a request
    /// finishes so idle post-request time is never counted).
    pub(super) fn on_draft_window(&self, active: bool, now: Instant) {
        let mut clock = self.clock.lock().expect("drive engagement clock");
        clock.in_draft_window = active;
        clock.sync_burst(now, self.active_reads.load(Ordering::Acquire) > 0);
        self.burst_active.store(clock.is_burst_active(), Ordering::Release);
    }

    /// Record a drive read starting (must be paired 1:1 with [`Self::read_finished`]).
    pub(super) fn read_started(&self) {
        if self.active_reads.fetch_add(1, Ordering::AcqRel) == 0 {
            let mut clock = self.clock.lock().expect("drive engagement clock");
            if clock.burst_since.is_some() && clock.active_since.is_none() {
                clock.active_since = Some(Instant::now());
            }
        }
    }

    /// Record a drive read finishing (paired 1:1 with [`Self::read_started`]).
    /// `completed_bytes` is the physical on-disk byte count completed by the
    /// drive (`0` if canceled/failed) and is credited to `ssd_bytes_decode_burst`
    /// only when finishing inside an active decode/draft burst window.
    pub(super) fn read_finished(&self, completed_bytes: u64) {
        if completed_bytes > 0 {
            self.ssd_bytes_request_total.fetch_add(completed_bytes, Ordering::Relaxed);
            if self.burst_active.load(Ordering::Acquire) {
                self.ssd_bytes_decode_burst.fetch_add(completed_bytes, Ordering::Relaxed);
            }
        }
        let prev = self.active_reads.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "invariant violated: DriveEngagement::read_finished without matching read_started");
        if prev == 1 {
            let mut clock = self.clock.lock().expect("drive engagement clock");
            if let Some(since) = clock.active_since.take() {
                clock.active_ns = clock.active_ns.saturating_add(since.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            }
        }
    }

    /// Number of drive reads currently in flight (demand + ahead).
    pub(super) fn active_reads(&self) -> usize {
        self.active_reads.load(Ordering::Acquire)
    }

    /// Number of demand drive reads currently in flight.
    pub(super) fn active_demand_reads(&self) -> usize {
        self.active_demand_reads.load(Ordering::Acquire)
    }

    /// Record a demand drive read starting (paired 1:1 with [`Self::demand_read_finished`]).
    pub(super) fn demand_read_started(&self) {
        self.active_demand_reads.fetch_add(1, Ordering::AcqRel);
        self.read_started();
    }

    /// Record a demand drive read finishing (paired 1:1 with [`Self::demand_read_started`]).
    /// When the last in-flight demand read for a layer finishes during active
    /// decode, marks the start of the inter-park compute gap `c_layer_tail`.
    pub(super) fn demand_read_finished(&self, completed_bytes: u64) {
        let prev_demand = self.active_demand_reads.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev_demand > 0, "invariant violated: DriveEngagement::demand_read_finished without matching demand_read_started");
        if prev_demand == 1 {
            let mut clock = self.clock.lock().expect("drive engagement clock");
            if clock.is_decode_active() {
                clock.demand_idle_since = Some(Instant::now());
            }
        }
        self.read_finished(completed_bytes);
    }

    /// Record a new layer's `FILE_REQUEST` arriving at `now`, closing any
    /// open inter-park compute gap from the previous layer's last demand read.
    pub(super) fn on_layer_request(&self, now: Instant) {
        let mut clock = self.clock.lock().expect("drive engagement clock");
        if clock.is_decode_active() {
            clock.observe_layer_tail(now);
        } else {
            clock.demand_idle_since = None;
        }
    }

    /// Update the model/step-derived outlier bound (`4 * layer_compute_secs`)
    /// for `c_layer_tail` so slow GPUs / large models never drop valid layer
    /// tails while scheduler pauses and inter-request spans are rejected.
    pub(super) fn set_layer_compute_bound(&self, layer_compute_secs: f64) {
        if layer_compute_secs.is_finite() && layer_compute_secs > 0.0 {
            self.clock.lock().expect("drive engagement clock").max_layer_tail_secs =
                Some(4.0 * layer_compute_secs);
        }
    }

    /// Advance the `(regime_epoch, bank_epoch)` keying `c_layer_tail`.
    pub(super) fn sync_regime_epoch(&self, regime: RegimeEpoch, bank_epoch: u64) {
        let mut clock = self.clock.lock().expect("drive engagement clock");
        if regime > clock.regime {
            clock.regime = regime;
            clock.bank_epoch = bank_epoch;
        } else if regime == clock.regime && bank_epoch > clock.bank_epoch {
            clock.bank_epoch = bank_epoch;
        }
    }

    /// Windowed live per-layer inter-park compute gap `c_layer_tail` in seconds
    /// (`0.0` before the first inter-layer gap is observed in the current regime).
    pub(super) fn c_layer_tail(&self) -> f64 {
        self.clock.lock().expect("drive engagement clock").c_layer_tail_secs()
    }

    /// Record a demand-stalled miss (`bytes_exposed`).
    pub(super) fn record_exposed(&self, bytes: u64) {
        self.bytes_exposed.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Record an in-flight drive prefetch hit.
    pub(super) fn record_staged_hit(&self, bytes: u64, carryover: bool) {
        self.staged_hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_hidden.fetch_add(bytes, Ordering::Relaxed);
        if carryover {
            self.carryover_hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record an on-time `LinkMover` RAM->VRAM `MAP_STAGE` hit (PCIe DMA only,
    /// never credited to SSD `bytes_hidden` or `staged_hits`).
    pub(super) fn record_link_staged_hit(&self, bytes: u64) {
        self.link_staged_hits.fetch_add(1, Ordering::Relaxed);
        self.link_staged_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Record a zero-park hit on a prefetched expert that landed before use.
    pub(super) fn record_landed_hit(&self, bytes: u64, carryover: bool) {
        self.landed_hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_hidden.fetch_add(bytes, Ordering::Relaxed);
        if carryover {
            self.carryover_hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a carryover prefetch that read from the drive and was evicted or
    /// failed without being used.
    pub(super) fn record_carryover_wasted(&self) {
        self.carryover_wasted.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one M7 decode DMA layer invocation (`land_decode_misses`).
    pub(super) fn record_dma_call(
        &self,
        skipped_zero_miss: bool,
        experts_landed: u64,
        bytes_landed: u64,
        overflow_experts: u64,
    ) {
        self.dma_calls.fetch_add(1, Ordering::Relaxed);
        if skipped_zero_miss {
            self.dma_skipped_zero_miss.fetch_add(1, Ordering::Relaxed);
        }
        if experts_landed > 0 {
            self.dma_experts_landed.fetch_add(experts_landed, Ordering::Relaxed);
        }
        if bytes_landed > 0 {
            self.dma_bytes_landed.fetch_add(bytes_landed, Ordering::Relaxed);
        }
        if overflow_experts > 0 {
            self.dma_overflow_experts.fetch_add(overflow_experts, Ordering::Relaxed);
        }
    }

    /// Record wall time spent waiting on `DecodeFront` + submitting M7 decode DMA.
    pub(super) fn record_dma_host_wait(&self, elapsed: Duration) {
        let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        self.dma_host_wait_ns.fetch_add(ns, Ordering::Relaxed);
    }

    /// Record per-phase nanoseconds inside `land_decode_misses_unified`:
    /// `[phase_a_claim, phase_a_copy, phase_b_wait, phase_b_issue, signal_gate]`.
    pub(super) fn record_dma_wait_phases(&self, phases: [u64; 5]) {
        for (slot, ns) in self.dma_phase_ns.iter().zip(phases) {
            if ns > 0 {
                slot.fetch_add(ns, Ordering::Relaxed);
            }
        }
    }

    /// Per-request delta of `dma_phase_ns`, formatted for diagnostic logging.
    pub(super) fn take_dma_phases_line(&self) -> Option<String> {
        let cur: [u64; 5] = std::array::from_fn(|i| self.dma_phase_ns[i].load(Ordering::Relaxed));
        let mut prev = self.dma_phase_last.lock().expect("dma phase baseline");
        let delta: [u64; 5] = std::array::from_fn(|i| cur[i].saturating_sub(prev[i]));
        *prev = cur;
        if delta.iter().all(|&v| v == 0) {
            return None;
        }
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        Some(format!(
            "a_claim_ms={:.3} a_copy_ms={:.3} b_wait_ms={:.3} b_issue_ms={:.3} sig_ms={:.3}",
            ms(delta[0]),
            ms(delta[1]),
            ms(delta[2]),
            ms(delta[3]),
            ms(delta[4]),
        ))
    }

    /// Record one counter delta into `decode_timeline[idx]`.
    pub(super) fn add_decode_timeline(&self, idx: usize, delta: u64) {
        if delta > 0 {
            if let Some(slot) = self.decode_timeline.get(idx) {
                slot.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    /// Current request-boundary epoch for `decode_timeline`.
    pub(super) fn decode_timeline_epoch(&self) -> u64 {
        self.decode_timeline_epoch.load(Ordering::Acquire)
    }

    /// Per-request delta of `decode_timeline`, formatted for diagnostic logging.
    pub(super) fn take_decode_timeline_line(&self) -> Option<String> {
        self.decode_timeline_epoch.fetch_add(1, Ordering::Release);
        let cur: [u64; 10] = std::array::from_fn(|i| self.decode_timeline[i].load(Ordering::Relaxed));
        let mut prev = self.decode_timeline_last.lock().expect("decode timeline baseline");
        let d: [u64; 10] = std::array::from_fn(|i| cur[i].saturating_sub(prev[i]));
        *prev = cur;
        if d.iter().all(|&v| v == 0) {
            return None;
        }
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        Some(format!(
            "ce_tail_file_ms={:.3} ce_tail_ram_ms={:.3} decode_back_ms={:.3} pre_ready_ms={:.3} self_gated_ms={:.3} inter_round_ms={:.3} reactor_file={} reactor_ram={} self_gated={} self_gated_experts={}",
            ms(d[0]), ms(d[1]), ms(d[2]), ms(d[3]), ms(d[4]), ms(d[5]), d[6], d[7], d[8], d[9]
        ))
    }

    /// Per-request delta of `(staged_hits, dma_calls)` since the last completed
    /// request baseline, used to detect dead link-only `routed_hint_select`
    /// (`tier_complete && req_staged_hits == 0` once decode DMA is active).
    pub(super) fn request_staged_and_dma(&self) -> (u64, u64) {
        let base = self.last_request.lock().expect("drive engagement baseline");
        let staged = self.staged_hits.load(Ordering::Relaxed).saturating_sub(base.staged_hits);
        let dma = self.dma_calls.load(Ordering::Relaxed).saturating_sub(base.dma_calls);
        (staged, dma)
    }

    /// Record an expert bank growth refusal (`BankResized::GrowthRefused` or
    /// partial `BankResized::Grown { refused: Some(_), .. }`).
    pub(super) fn record_growth_refusal(&self) {
        self.growth_refusals.fetch_add(1, Ordering::Relaxed);
    }

    /// Read the current cumulative counters (clock + relaxed atomics + CPU site totals).
    fn current_baseline(&self, cpu_site_jobs: u64, cpu_site_experts: u64) -> RequestBaseline {
        let (burst_wall_ns, active_ns) = {
            let clock = self.clock.lock().expect("drive engagement clock");
            let now = Instant::now();
            let wall_ns = clock.burst_wall_ns.saturating_add(
                clock.burst_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
            );
            let active_ns = clock.active_ns.saturating_add(
                clock.active_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
            );
            (wall_ns, active_ns)
        };
        RequestBaseline {
            burst_wall_ns,
            active_ns,
            ssd_bytes_decode_burst: self.ssd_bytes_decode_burst.load(Ordering::Relaxed),
            ssd_bytes_request_total: self.ssd_bytes_request_total.load(Ordering::Relaxed),
            bytes_hidden: self.bytes_hidden.load(Ordering::Relaxed),
            bytes_exposed: self.bytes_exposed.load(Ordering::Relaxed),
            staged_hits: self.staged_hits.load(Ordering::Relaxed),
            link_staged_hits: self.link_staged_hits.load(Ordering::Relaxed),
            link_staged_bytes: self.link_staged_bytes.load(Ordering::Relaxed),
            landed_hits: self.landed_hits.load(Ordering::Relaxed),
            carryover_hits: self.carryover_hits.load(Ordering::Relaxed),
            carryover_wasted: self.carryover_wasted.load(Ordering::Relaxed),
            dma_calls: self.dma_calls.load(Ordering::Relaxed),
            dma_skipped_zero_miss: self.dma_skipped_zero_miss.load(Ordering::Relaxed),
            dma_experts_landed: self.dma_experts_landed.load(Ordering::Relaxed),
            dma_bytes_landed: self.dma_bytes_landed.load(Ordering::Relaxed),
            dma_overflow_experts: self.dma_overflow_experts.load(Ordering::Relaxed),
            dma_host_wait_ns: self.dma_host_wait_ns.load(Ordering::Relaxed),
            growth_refusals: self.growth_refusals.load(Ordering::Relaxed),
            cpu_site_jobs,
            cpu_site_experts,
        }
    }

    /// Current cumulative drive busy fraction (`active_ns / burst_wall_ns`),
    /// or `None` before any decode burst has elapsed.
    pub(super) fn drive_busy_fraction(&self) -> Option<f64> {
        let clock = self.clock.lock().expect("drive engagement clock");
        let now = Instant::now();
        let wall_ns = clock.burst_wall_ns.saturating_add(
            clock.burst_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
        );
        if wall_ns == 0 {
            return None;
        }
        let active_ns = clock.active_ns.saturating_add(
            clock.active_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
        );
        Some((active_ns as f64 / wall_ns as f64).clamp(0.0, 1.0))
    }

    /// Current request's measured idle drive fraction (`1 - active_ns / wall_ns`)
    /// since the previous completed request baseline, falling back to cumulative
    /// `drive_busy_fraction` when no burst wall time has elapsed in the current
    /// request yet, and `0.0` before any burst has elapsed.
    pub(super) fn request_drive_idle_fraction(&self) -> f64 {
        let (wall_ns, active_ns) = {
            let clock = self.clock.lock().expect("drive engagement clock");
            let now = Instant::now();
            let wall = clock.burst_wall_ns.saturating_add(
                clock.burst_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
            );
            let active = clock.active_ns.saturating_add(
                clock.active_since.map_or(0, |since| now.saturating_duration_since(since).as_nanos().min(u64::MAX as u128) as u64),
            );
            (wall, active)
        };
        let (base_wall, base_active) = {
            let base = self.last_request.lock().expect("drive engagement baseline");
            (base.burst_wall_ns, base.active_ns)
        };
        let req_wall = wall_ns.saturating_sub(base_wall);
        if req_wall > 0 {
            let req_active = active_ns.saturating_sub(base_active);
            return (1.0 - (req_active as f64 / req_wall as f64)).clamp(0.0, 1.0);
        }
        if wall_ns > 0 {
            return (1.0 - (active_ns as f64 / wall_ns as f64)).clamp(0.0, 1.0);
        }
        0.0
    }

    /// Take a consistent cumulative snapshot of all engagement counters.
    pub(super) fn snapshot_with_site(&self, cpu_site_jobs: u64, cpu_site_experts: u64) -> EngagementSnapshot {
        let cur = self.current_baseline(cpu_site_jobs, cpu_site_experts);
        let drive_busy_fraction = if cur.burst_wall_ns > 0 {
            (cur.active_ns as f64 / cur.burst_wall_ns as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        EngagementSnapshot {
            drive_busy_fraction,
            burst_wall_ns: cur.burst_wall_ns,
            active_drive_ns: cur.active_ns,
            ssd_bytes_decode_burst: cur.ssd_bytes_decode_burst,
            ssd_bytes_request_total: cur.ssd_bytes_request_total,
            bytes_hidden: cur.bytes_hidden,
            bytes_exposed: cur.bytes_exposed,
            staged_hits: cur.staged_hits,
            link_staged_hits: cur.link_staged_hits,
            link_staged_bytes: cur.link_staged_bytes,
            landed_hits: cur.landed_hits,
            carryover_hits: cur.carryover_hits,
            carryover_wasted: cur.carryover_wasted,
            dma_calls: cur.dma_calls,
            dma_skipped_zero_miss: cur.dma_skipped_zero_miss,
            dma_experts_landed: cur.dma_experts_landed,
            dma_bytes_landed: cur.dma_bytes_landed,
            dma_overflow_experts: cur.dma_overflow_experts,
            dma_host_wait_ns: cur.dma_host_wait_ns,
            growth_refusals: cur.growth_refusals,
            cpu_site_jobs: cur.cpu_site_jobs,
            cpu_site_experts: cur.cpu_site_experts,
        }
    }

    /// Take a cumulative snapshot with zero CPU site jobs (for unit tests).
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> EngagementSnapshot {
        self.snapshot_with_site(0, 0)
    }

    /// Take the per-request delta since the previous call to [`Self::take_request_delta`]
    /// and advance the stored request baseline.
    pub(super) fn take_request_delta(&self, cpu_site_jobs: u64, cpu_site_experts: u64) -> RequestEngagementDelta {
        let cur = self.current_baseline(cpu_site_jobs, cpu_site_experts);
        let mut prev = self.last_request.lock().expect("drive engagement request baseline");
        let wall_ns = cur.burst_wall_ns.saturating_sub(prev.burst_wall_ns);
        let active_ns = cur.active_ns.saturating_sub(prev.active_ns);
        let drive_busy_fraction = if wall_ns > 0 {
            (active_ns as f64 / wall_ns as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let delta = RequestEngagementDelta {
            drive_busy_fraction,
            req_burst_wall_ns: wall_ns,
            req_active_drive_ns: active_ns,
            req_ssd_bytes_decode_burst: cur.ssd_bytes_decode_burst.saturating_sub(prev.ssd_bytes_decode_burst),
            req_ssd_bytes_request_total: cur.ssd_bytes_request_total.saturating_sub(prev.ssd_bytes_request_total),
            req_bytes_hidden: cur.bytes_hidden.saturating_sub(prev.bytes_hidden),
            req_bytes_exposed: cur.bytes_exposed.saturating_sub(prev.bytes_exposed),
            req_staged_hits: cur.staged_hits.saturating_sub(prev.staged_hits),
            req_link_staged_hits: cur.link_staged_hits.saturating_sub(prev.link_staged_hits),
            req_link_staged_bytes: cur.link_staged_bytes.saturating_sub(prev.link_staged_bytes),
            req_landed_hits: cur.landed_hits.saturating_sub(prev.landed_hits),
            req_carryover_hits: cur.carryover_hits.saturating_sub(prev.carryover_hits),
            req_carryover_wasted: cur.carryover_wasted.saturating_sub(prev.carryover_wasted),
            req_dma_calls: cur.dma_calls.saturating_sub(prev.dma_calls),
            req_dma_skipped_zero_miss: cur.dma_skipped_zero_miss.saturating_sub(prev.dma_skipped_zero_miss),
            req_dma_experts: cur.dma_experts_landed.saturating_sub(prev.dma_experts_landed),
            req_dma_bytes: cur.dma_bytes_landed.saturating_sub(prev.dma_bytes_landed),
            req_dma_overflow: cur.dma_overflow_experts.saturating_sub(prev.dma_overflow_experts),
            req_dma_wait_ns: cur.dma_host_wait_ns.saturating_sub(prev.dma_host_wait_ns),
            req_growth_refusals: cur.growth_refusals.saturating_sub(prev.growth_refusals),
            req_cpu_site_jobs: cur.cpu_site_jobs.saturating_sub(prev.cpu_site_jobs),
            req_cpu_site_experts: cur.cpu_site_experts.saturating_sub(prev.cpu_site_experts),
        };
        *prev = cur;
        delta
    }

    /// Formatted per-request delta summary line with current residency, or
    /// `None` when no engagement activity occurred during the request.
    pub(super) fn request_summary_line(
        &self,
        cpu_site_jobs: u64,
        cpu_site_experts: u64,
        residency: ResidencySnapshot,
    ) -> Option<String> {
        let delta = self.take_request_delta(cpu_site_jobs, cpu_site_experts);
        delta.has_activity().then(|| delta.format_request_line(residency))
    }

    /// Formatted cumulative load summary line with current residency, or
    /// `None` when no decode engagement occurred.
    pub(super) fn summary_line_with(
        &self,
        cpu_site_jobs: u64,
        cpu_site_experts: u64,
        residency: ResidencySnapshot,
    ) -> Option<String> {
        let snap = self.snapshot_with_site(cpu_site_jobs, cpu_site_experts);
        snap.has_activity().then(|| snap.format_line(residency))
    }

    #[cfg(test)]
    pub(super) fn summary_line(&self) -> Option<String> {
        self.summary_line_with(0, 0, ResidencySnapshot::default())
    }
}

const ROUTE_STATS_M: [usize; 6] = [1, 2, 4, 6, 8, 12];
const ROUTE_STATS_K: [usize; 5] = [8, 16, 32, 64, 128];
const ROUTE_STATS_MAX_M: usize = 12;

fn route_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MAGNITUDE_ROUTE_STATS")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
    })
}

/// Empirical floor telemetry (`MAGNITUDE_ROUTE_STATS=1`): tracks per-layer
/// expert histograms `hist[L][E]` and sliding windows `win[L]` (cap 12) to
/// report `R(M)`, `H_l(k)`, and uniform vs water-filling optimal hit rates on
/// request close. Zero overhead when `MAGNITUDE_ROUTE_STATS` is unset.
struct RouteStats {
    hist: Vec<Vec<u64>>,
    total_picks: Vec<u64>,
    tokens: u64,
    win: Vec<VecDeque<Vec<usize>>>,
    unique_sum: [u64; ROUTE_STATS_M.len()],
    unique_samples: [u64; ROUTE_STATS_M.len()],
    seen: Vec<u32>,
    stamp: u32,
}

impl RouteStats {
    fn new(experts: &[usize]) -> Self {
        let max_experts = experts.iter().copied().max().unwrap_or(0);
        Self {
            hist: experts.iter().map(|&n| vec![0u64; n]).collect(),
            total_picks: vec![0u64; experts.len()],
            tokens: 0,
            win: (0..experts.len()).map(|_| VecDeque::with_capacity(ROUTE_STATS_MAX_M)).collect(),
            unique_sum: [0; ROUTE_STATS_M.len()],
            unique_samples: [0; ROUTE_STATS_M.len()],
            seen: vec![0u32; max_experts],
            stamp: 0,
        }
    }

    fn record_token(&mut self, token_experts: Vec<Vec<usize>>) {
        self.tokens += 1;
        for (layer, experts) in token_experts.into_iter().enumerate() {
            if layer >= self.hist.len() {
                break;
            }
            let layer_hist = &mut self.hist[layer];
            for &expert in &experts {
                if let Some(slot) = layer_hist.get_mut(expert) {
                    *slot += 1;
                }
            }
            self.total_picks[layer] += experts.len() as u64;
            let win = &mut self.win[layer];
            win.push_front(experts);
            win.truncate(ROUTE_STATS_MAX_M);

            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen.fill(0);
                self.stamp = 1;
            }
            let stamp = self.stamp;
            let mut unique = 0u64;
            let mut m_idx = 0usize;
            for (depth_idx, past) in win.iter().enumerate() {
                for &expert in past {
                    if let Some(mark) = self.seen.get_mut(expert) {
                        if *mark != stamp {
                            *mark = stamp;
                            unique += 1;
                        }
                    }
                }
                let depth = depth_idx + 1;
                while m_idx < ROUTE_STATS_M.len() && ROUTE_STATS_M[m_idx] == depth {
                    self.unique_sum[m_idx] += unique;
                    self.unique_samples[m_idx] += 1;
                    m_idx += 1;
                }
            }
        }
    }

    fn record_step(&mut self, routed: &[RoutedRead], keys: Option<&StepKeys>) {
        if let Some(keys) = keys.filter(|k| k.layers.len() == routed.len() && k.depths.len() > 1) {
            let per_layer: Vec<_> = (0..routed.len()).map(|layer| keys.rows(layer)).collect();
            let rows = per_layer[0].row_count();
            for row in 0..rows {
                let token_experts = per_layer.iter().map(|layer_rows| layer_rows.row_experts(row)).collect();
                self.record_token(token_experts);
            }
        } else {
            let token_experts = routed.iter().map(|read| read.experts.clone()).collect();
            self.record_token(token_experts);
        }
    }

    fn reset(&mut self) {
        for layer in &mut self.hist {
            layer.fill(0);
        }
        self.total_picks.fill(0);
        self.tokens = 0;
        for win in &mut self.win {
            win.clear();
        }
        self.unique_sum = [0; ROUTE_STATS_M.len()];
        self.unique_samples = [0; ROUTE_STATS_M.len()];
    }

    fn take_summary_line(&mut self, residency: ResidencySnapshot) -> Option<String> {
        if self.tokens == 0 {
            return None;
        }
        let num_layers = self.hist.len();
        let total_all: u64 = self.total_picks.iter().sum();
        let inv_all = if total_all > 0 { 1.0 / total_all as f64 } else { 0.0 };

        let mut sorted_layers: Vec<Vec<u64>> = self
            .hist
            .iter()
            .map(|counts| {
                let mut v = counts.clone();
                v.sort_unstable_by(|a, b| b.cmp(a));
                v
            })
            .collect();

        // Global sorted counts across all (layer, expert) pairs for exact water-filling.
        let mut all_counts: Vec<u64> = self.hist.iter().flat_map(|c| c.iter().copied()).collect();
        all_counts.sort_unstable_by(|a, b| b.cmp(a));

        let vram_slots = residency.vram_slots as usize;
        let host_slots = residency.host_slots as usize;
        let mem_slots = vram_slots.saturating_add(host_slots);

        let uniform_hit = |per_layer_k: usize| -> f64 {
            let hits: u64 = sorted_layers
                .iter()
                .map(|c| c.iter().take(per_layer_k).sum::<u64>())
                .sum();
            hits as f64 * inv_all
        };
        let optimal_hit = |per_layer_k: usize| -> f64 {
            let total_k = per_layer_k.saturating_mul(num_layers);
            let hits: u64 = all_counts.iter().take(total_k).sum();
            hits as f64 * inv_all
        };

        let mut out = String::with_capacity(512 + num_layers * 36);
        let _ = write!(
            out,
            "{{\"tokens\":{},\"layers\":{},\"vram_slots\":{},\"host_slots\":{},\"R\":{{",
            self.tokens, num_layers, vram_slots, host_slots
        );
        for (i, &m) in ROUTE_STATS_M.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let r_m = if self.unique_samples[i] > 0 {
                self.unique_sum[i] as f64 / self.unique_samples[i] as f64
            } else {
                0.0
            };
            let _ = write!(out, "\"{m}\":[{:.3},{:.3}]", r_m, r_m / m as f64);
        }
        out.push_str("},\"H_mean\":{");
        for (i, &k) in ROUTE_STATS_K.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{k}\":{:.4}", uniform_hit(k));
        }
        let _ = write!(
            out,
            "}},\"H_vram\":{{\"uniform\":{:.4},\"optimal\":{:.4}}},\"H_mem\":{{\"uniform\":{:.4},\"optimal\":{:.4}}},\"H_layers\":[",
            uniform_hit(vram_slots),
            optimal_hit(vram_slots),
            uniform_hit(mem_slots),
            optimal_hit(mem_slots),
        );
        for (layer, counts) in sorted_layers.iter_mut().enumerate() {
            if layer > 0 {
                out.push(',');
            }
            out.push('[');
            let inv_layer = if self.total_picks[layer] > 0 {
                1.0 / self.total_picks[layer] as f64
            } else {
                0.0
            };
            let mut prefix = 0u64;
            let mut cursor = 0usize;
            for (ki, &k) in ROUTE_STATS_K.iter().enumerate() {
                let target = k.min(counts.len());
                while cursor < target {
                    prefix += counts[cursor];
                    cursor += 1;
                }
                if ki > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{:.3}", prefix as f64 * inv_layer);
            }
            out.push(']');
        }
        out.push_str("]}");

        self.reset();
        Some(out)
    }
}

/// What serving and steps record of the load, and the routing they read.
pub(super) struct Telemetry {
    routing: Routing,
    /// Per-bank cadence, independent of single-request and prompt traffic.
    mesh_group_samples: AtomicU64,
    /// Every streamed layer's key records ([`KeyRecords`](super::routes::KeyRecords)),
    /// and the trace of a load recording its routes.
    keys: super::routes::KeyRecords,
    routes: Option<super::routes::RouteRecorder>,
    /// The load's token clock and turnovers (`horizon::Time`, shared via
    /// `Reuse::rates`), and the one owner of the guesses' stand rates
    /// (`interest::Stands`), which the regime reads.
    horizon: Time,
    stands: Stands,
    /// The one placement ranking, shared with `Residency` and `Stack`: used
    /// outside `recorded`'s lock to record fallen front rows (`Reuse::fell`),
    /// feed the shadows (`Self::shadow`), and read the A1 diagnostic
    /// (`Reuse::far_deciles`).
    ranking: Ranking,
    recorded: Mutex<Recorded>,
    /// Raw 1D bank coordinate committed by the bank (`Commitment::slots`, its
    /// one owner): every resize of every placer's, as it happens. Mapped to
    /// per-layer target VRAM slots via `target_vram_slots` before reporting.
    slots: Arc<AtomicU64>,
    /// Precomputed lookup mapping raw 1D bank coordinate `slots` to mean
    /// per-layer target VRAM slots (`0..=widest`); `None` when raw `slots` is
    /// already a per-layer count (single-group / test harnesses).
    target_vram_slots: Option<Arc<[u64]>>,
    /// The host slots each layer commits, as the host tier commits them
    /// (`HostTier::commitment.slots`, its one owner); always 0 without a host tier.
    host_slots: Arc<AtomicU64>,
    /// Counted decode steps published in `recorded.ranked.live` (0 before any
    /// step is counted): lock-free change check for [`Self::live_steps`].
    live_steps: AtomicU64,
    /// The ranking's stack, under a lock of its own: feeding it takes
    /// milliseconds, which no step's completion waits behind, and its
    /// readers read what each feed publishes (`Recorded::ranked`), not the
    /// stack. Taken before `recorded`, never while holding it.
    stack: Mutex<Stack>,
    /// The ranking's shadows at every depth of foresight, lazily allocated on
    /// `expert-shadows` once a caller asks for regime pricing (`measured`),
    /// under a lock only `Telemetry::shadow_while` ever acquires.
    shadows: Mutex<Option<Shadows>>,
    /// Whether any caller has asked for regime pricing (`measured`): while
    /// false (e.g. plain decode with no fronting), shadows neither allocate
    /// nor step.
    shadows_needed: AtomicBool,
    /// Short-locked queue of executed-step observations and latest published
    /// shadow gaps, decoupling `magnitude-main` from `self.shadows`.
    shadow_state: Mutex<ShadowState>,
    /// Wake signal for the dedicated `expert-shadows` thread, notified only
    /// when new shadow work is produced or serving stops.
    shadow_events: Arc<crate::experts::events::Events>,
    /// Per layer, whether it is whole: every expert held at its home, so
    /// it has no reads of a decode step (its routing record, which its
    /// route writes beside its keys, is a trace's alone)
    /// ([`Residency::publish_policy`](super::residency::Residency::publish_policy),
    /// while no step runs).
    whole: Arc<[AtomicBool]>,
    /// Per layer, whether `POLICY_RESOLVED` is published (`whole` or group's
    /// host tier settled outside `0..lent`), updated atomically beside
    /// `whole` in [`Residency::publish_policy`].
    resolved: Arc<[AtomicBool]>,
    /// The first step whose group has not ended: the reads of every group
    /// before it are ready to feed ([`Self::ended`], [`Self::feed`]). A
    /// step's end only raises it, so the thread ending steps never waits
    /// on the stack.
    feedable: AtomicU64,
    /// Monotonic counter incremented whenever a bank resize publishes, so a
    /// decode step whose wall time spanned a resize does not poison `Passes`.
    resize_generation: AtomicU64,
    /// Per-volume `seismic_io::accounting::totals` snapshot taken when
    /// `Telemetry` starts (excluding prior `ImportingWeights` I/O).
    storage_baseline: Vec<seismic_io::Totals>,
    /// Regime- and bank-epoch-windowed decode-step volume totals so
    /// `Telemetry::line()` tracks live active SSD throughput in the current
    /// residency regime without an arbitrary fixed step count.
    decode_storage: Mutex<RegimeWindow<StorageTotalsTally>>,
    /// The break-even reads ahead are admitted at in place of the measured
    /// one ([`Self::admit_at`]).
    #[cfg(test)]
    even: Mutex<Option<f64>>,
    /// Test-only explicit [`magnitude_cost_model::ReadAdmission`] override.
    #[cfg(test)]
    test_admission: Mutex<Option<magnitude_cost_model::ReadAdmission>>,
    /// Static EP expert ownership range `[own_start, own_end)` for non-draft
    /// layers when `own_masked` is set (`P >= 2`); lock-free on the hot path.
    own_masked: AtomicBool,
    own_start: AtomicUsize,
    own_end: AtomicUsize,
    hot_stacks: AtomicUsize,
    hot_records: AtomicUsize,
    /// Whether a block's span is the device's cost of its work: its backend
    /// times spans of a graph run (`seismic::BackendName::times_spans`) and
    /// its parks wait inside kernels (`parks_in_kernels`). Where parks are
    /// submission boundaries (Vulkan), a block's span holds its parks' host
    /// answers and its submissions' starts, which its line would price as
    /// the device's cost of a hit or a link miss. Where either fails, no
    /// step is sampled and the job's lines stand.
    spans: bool,
    /// The block runs a sampled step's streamed layers took, by step and
    /// layer, until the step completes or ends ([`Self::block_sampled`]);
    /// under a lock of its own, never held with another.
    sampled: Mutex<BTreeMap<(Step, usize), Sampled>>,
    /// Real-route drive duty, hidden vs exposed bytes, and prefetch hit/waste
    /// engagement counters.
    engagement: DriveEngagement,
    /// Optional empirical floor telemetry (`MAGNITUDE_ROUTE_STATS=1`).
    route_stats: Option<Mutex<RouteStats>>,
}

/// A sampled block run: its spans and the marks at its ends.
struct Sampled {
    spans: seismic::NativeSpans,
    marks: (usize, usize),
}

/// A completed sampled decode step's blocks: the lines it was sampled by,
/// whose rows past each expert's first its blocks' times are taken less
/// (`block_point`), the device seconds of each streamed layer's block that
/// was sampled (a whole block's, `PreparedTargetBlockGraph::span`), and
/// what each layer read, none of a whole layer ([`Telemetry::read_rows`]).
struct SampledBlocks {
    lines: Arc<[ExpertLines]>,
    seconds: BTreeMap<usize, f64>,
    rows: Vec<Option<ReadRows>>,
}

/// A streamed layer's experts one step read, each as its rows (the choices
/// that named it), by where its route served them (`Use::of`): its hits
/// (`Use::Bank`), then its misses, those a record misses land into served
/// (`Use::Tier`) and those the file's (`Use::File`, as `Telemetry::absent`).
struct ReadRows {
    hits: Vec<u64>,
    misses: Vec<u64>,
}

impl Costs {
    /// Step `step`'s running record, creating it on first observation.
    fn running_step(&mut self, step: Step) -> &mut RunningStep {
        let layers = self.layers.len();
        self.running.entry(step).or_insert_with(|| RunningStep::of(layers))
    }

    /// Group `group`'s landing line now, none until landings of two counts
    /// make one. Its points are counts and clock seconds, finite and not
    /// negative, so every fit of them is a line.
    fn landing(&self, group: usize) -> Option<FileLine> {
        self.landings[group].state().expect("landings' counts and clock seconds make a line").line().map(FileLine::of)
    }

    /// Streamed layer `layer`'s CPU site line as its requests took in the
    /// current regime and turnover window, the job's site line of `lines`
    /// settling what they leave undetermined ([`SiteRequests::line`]); none
    /// before a request, after a regime change or an unobserved turnover
    /// epoch, or without a site line.
    fn site(
        &mut self,
        layer: usize,
        regime: crate::experts::horizon::RegimeEpoch,
        epoch: u64,
        lines: &ExpertLines,
    ) -> Option<[f64; 2]> {
        lines.host.cpu.and_then(|cpu| self.sites[layer].line(regime, epoch, cpu))
    }

    /// Streamed layer `layer`'s block line as its sampled steps took,
    /// `[fixed, per hit, per link miss, per sited miss]` seconds, each an
    /// expert of one row; none before a step was observed. Its experts'
    /// costs are seeded by the job's `lines`, which settle only what the
    /// observations leave undetermined: a decode that routes as many
    /// experts each step pays the fixed term in step with their sum, which
    /// its observations alone never tell apart.
    fn block(&self, layer: usize, lines: &ExpertLines) -> Option<[f64; 4]> {
        let mut line = self.blocks[layer];
        let cpu = lines.host.cpu.map_or(0., |cpu| cpu.expert.one.get() * 1e-9);
        for (term, seconds) in [(1, lines.gpu.resident.nanoseconds(1.) * 1e-9), (2, lines.gpu.link.nanoseconds(1.) * 1e-9), (3, cpu)] {
            line.seed(std::array::from_fn(|at| f64::from(u8::from(at == term))), seconds);
        }
        match line.state().expect("blocks' counts and device seconds make a line") {
            seismic::measure::LineState::Pending => None,
            seismic::measure::LineState::Observed(terms) => Some(terms.costs()),
            seismic::measure::LineState::Seeded(_) => unreachable!("the seeds leave a block's fixed term unplaced"),
        }
    }
}

/// Why a completed step's costs could not be recorded: a sampled block's
/// stamps at `layer` did not read (the device's error, the step having
/// passed them). It ends serving (`Shared::failed_completion`).
#[derive(Debug)]
pub(super) struct CompletionError {
    pub layer: usize,
    pub error: String,
}

/// A streamed layer's CPU site requests as they took, each observed at its
/// experts against its path's time less its rows past each expert's first
/// at the job's row cost, as a block's are (`block_point`): the site's line
/// of a row an expert (`ExpertLines::sited`).
///
/// Keyed to `(RegimeEpoch, bank_epoch)` and rolled across bank-turnover
/// epochs so transient warmup contention cannot permanently poison the OLS
/// fit and lock CPU-site out: advancing `regime` clears immediately, and a
/// full unobserved turnover epoch expires `previous` back to `None` (the
/// load's measured job `CpuLines`).
#[derive(Clone, Copy, Debug, Default)]
struct SiteRequests {
    regime: crate::experts::horizon::RegimeEpoch,
    epoch: u64,
    previous: seismic::measure::Line<2>,
    current: seismic::measure::Line<2>,
}

impl SiteRequests {
    /// Roll the window to `(regime, epoch)`. A regime advance clears both
    /// epochs immediately; a bank-epoch advance rolls `current` into
    /// `previous` (even when `current` is empty, so one full unobserved
    /// turnover epoch expires a stale fit back to the load's measured lines).
    fn roll(&mut self, regime: crate::experts::horizon::RegimeEpoch, epoch: u64) {
        assert!(regime >= self.regime, "site requests at {:?} read at {regime:?}", self.regime);
        assert!(epoch >= self.epoch, "site requests at epoch {} read at epoch {epoch}", self.epoch);
        if regime > self.regime {
            self.regime = regime;
            self.epoch = epoch;
            self.previous = seismic::measure::Line::new();
            self.current = seismic::measure::Line::new();
        } else if epoch > self.epoch {
            self.previous = if epoch == self.epoch + 1 {
                std::mem::take(&mut self.current)
            } else {
                seismic::measure::Line::new()
            };
            self.current = seismic::measure::Line::new();
            self.epoch = epoch;
        }
    }

    /// A request that served `experts` experts of `rows` rows in `seconds`,
    /// a row past an expert's first at `row` seconds, at `(regime, epoch)`.
    fn observe(
        &mut self,
        regime: crate::experts::horizon::RegimeEpoch,
        epoch: u64,
        experts: u64,
        rows: u64,
        seconds: f64,
        row: f64,
    ) {
        self.roll(regime, epoch);
        let extra = rows.checked_sub(experts).expect("every expert a request serves names a row");
        self.current.observe([1., experts as f64], seconds - row * extra as f64);
    }

    /// The `[fixed, per expert]` seconds of a request whose experts each
    /// take one row, as the requests took in the current regime and turnover
    /// window; none before one or once expired. The job's lines `cpu` (its
    /// handshake the fixed term's, its expert of one row the other's) settle
    /// only what the requests leave undetermined: requests of one expert
    /// count alone tell the two terms' sum, which is all such a request pays.
    fn line(
        &mut self,
        regime: crate::experts::horizon::RegimeEpoch,
        epoch: u64,
        cpu: magnitude_cost_model::CpuLines,
    ) -> Option<[f64; 2]> {
        self.roll(regime, epoch);
        let mut line = self.previous.joined(self.current);
        if line.is_empty() {
            return None;
        }
        line.seed([1., 0.], cpu.handshake.get() * 1e-9);
        line.seed([0., 1.], cpu.expert.one.get() * 1e-9);
        match line.state().expect("site requests' experts and clock seconds make a line") {
            seismic::measure::LineState::Pending => unreachable!("the job's handshake and expert tell both terms apart"),
            seismic::measure::LineState::Seeded(_) => None,
            seismic::measure::LineState::Observed(terms) => Some(terms.costs()),
        }
    }
}

impl Telemetry {
    /// The telemetry of `layers` of `extents`, their group reads `reads`,
    /// committing the bank's `slots` slots and each group `records` records,
    /// each layer's pull of `resident`
    /// bytes where prompt groups pull from a host tier, nothing recorded.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        layers: &[Layer],
        reads: GroupReadWords,
        extents: Extents,
        slots: Arc<AtomicU64>,
        target_vram_slots: Option<Arc<[u64]>>,
        host_slots: Arc<AtomicU64>,
        records: Vec<usize>,
        resident: Option<Vec<u64>>,
        ranking: Ranking,
        volumes: Vec<seismic_io::Volume>,
        spans: bool,
    ) -> Self {
        let groups = layers.iter().map(|layer| layer.group + 1).max().unwrap_or(0);
        let storage_baseline: Vec<seismic_io::Totals> = volumes.iter().map(|&volume| seismic_io::accounting::totals(volume)).collect();
        let looked = storage_baseline.clone();
        let (horizon, stands) = crate::experts::reuse::Reuse::of(&ranking).rates();
        let shadows = Mutex::new(None);
        let shadows_needed = AtomicBool::new(false);
        let shadow_state = Mutex::new(ShadowState::default());
        let stack = Stack::with_stacks(
            ranking.clone(),
            layers.iter().map(|layer| layer.stack).collect(),
            extents.widest,
        );
        Self {
            keys: super::routes::KeyRecords::of(layers, extents.words, extents.selected),
            routes: extents.recording.then(|| super::routes::RouteRecorder::of(layers, extents.words, extents.selected)),
            stands,
            ranking,
            routing: Routing {
                mesh_tier_pitches: resident.clone(),
                maps: layers.iter().map(|layer| (layer.group, layer.map.clone())).collect(),
                stacks: layers.iter().map(|layer| layer.stack).collect(),
                records: layers.iter().map(|layer| layer.routing.clone()).collect(),
                words: extents.words,
                selected: extents.selected,
                reads: Mutex::new(reads),
                experts: layers.iter().map(|layer| layer.experts).collect(),
                placer: extents.placer,
                draft: layers.iter().map(|layer| layer.draft).collect(),
                volumes,
            },
            recorded: Mutex::new(Recorded {
                costs: Costs {
                    layers: vec![LayerCost::default(); layers.len()],
                    reads: RequestReads::default(),
                    landings: vec![seismic::measure::Line::new(); groups],
                    sites: vec![SiteRequests::default(); layers.len()],
                    blocks: vec![seismic::measure::Line::new(); layers.len()],
                    convert: vec![None; groups],
                    host_memory_secs_per_byte: None,
                    front: FrontSkips::default(),
                    spent: AheadUse::default(),
                    spent_seen: AheadUse::default(),
                    used_ahead: (0, 0),
                    moved: (0., 0.),
                    staged_link: (0., 0.),
                    passes: Passes::new(horizon.clone()),
                    recent: std::collections::VecDeque::new(),
                    after_prompt: false,
                    looked,
                    running: BTreeMap::new(),
                    completed: None,
                    group: None,
                },
                facts: GroupFacts {
                    layers: {
                        if let Some(resident) = &resident {
                            assert_eq!(resident.len(), layers.len(), "resident byte counts must match streamed layers");
                        }
                        layers
                            .iter()
                            .enumerate()
                            .map(|(layer_index, layer)| LayerFacts {
                                compute: None,
                                held: 0,
                                alone: 0,
                                read: None,
                                pulled: None,
                                union: None,
                                bytes: layer.expert_bytes(),
                                resident: resident.as_ref().map(|resident| resident[layer_index]),
                                experts: layer.experts,
                            })
                            .collect()
                    },
                    windows: extents.windows,
                },
                feed: Feed { pending: Vec::new(), pending_verify: None, verify_verdicts: None, ended: None },
                ranked: Ranked { live: stack.live() },
                records,
            }),
            slots,
            target_vram_slots,
            host_slots,
            live_steps: AtomicU64::new(0),
            mesh_group_samples: AtomicU64::new(0),
            stack: Mutex::new(stack),
            shadows,
            shadows_needed,
            shadow_state,
            shadow_events: Arc::new(crate::experts::events::Events::default()),
            whole: Arc::from(layers.iter().map(|_| AtomicBool::new(false)).collect::<Vec<_>>()),
            resolved: Arc::from(layers.iter().map(|_| AtomicBool::new(false)).collect::<Vec<_>>()),
            feedable: AtomicU64::new(0),
            resize_generation: AtomicU64::new(0),
            storage_baseline,
            decode_storage: Mutex::new(RegimeWindow::new(RegimeEpoch::ZERO, 0)),
            #[cfg(test)]
            even: Mutex::new(None),
            #[cfg(test)]
            test_admission: Mutex::new(None),
            own_masked: AtomicBool::new(false),
            own_start: AtomicUsize::new(0),
            own_end: AtomicUsize::new(0),
            hot_stacks: AtomicUsize::new(0),
            hot_records: AtomicUsize::new(0),
            spans,
            sampled: Mutex::new(BTreeMap::new()),
            engagement: DriveEngagement::default(),
            route_stats: route_stats_enabled().then(|| Mutex::new(RouteStats::new(&layers.iter().map(|l| l.experts).collect::<Vec<_>>()))),
            horizon,
        }
    }

    pub(super) fn engagement(&self) -> &DriveEngagement {
        &self.engagement
    }

    pub(super) fn layer_count(&self) -> usize {
        self.routing.maps.len()
    }

    /// Configure static EP expert ownership `[start, end)` on every non-draft
    /// streamed layer (`None` for unsharded `P = 1`).
    pub(super) fn set_owned_experts(&self, owned: Option<(usize, usize)>) {
        match owned {
            Some((start, end)) => {
                self.own_start.store(start, Ordering::Relaxed);
                self.own_end.store(end, Ordering::Relaxed);
                self.own_masked.store(true, Ordering::Release);
            }
            None => {
                self.own_masked.store(false, Ordering::Release);
                self.own_start.store(0, Ordering::Relaxed);
                self.own_end.store(0, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn set_hot_experts(&self, stacks: usize, records: usize) {
        self.hot_records.store(records, Ordering::Relaxed);
        self.hot_stacks.store(stacks, Ordering::Release);
    }

    #[inline]
    fn owns_expert(&self, layer: usize, expert: usize) -> bool {
        if !self.own_masked.load(Ordering::Acquire) || self.routing.draft[layer] {
            return true;
        }
        let start = self.own_start.load(Ordering::Relaxed);
        let end = self.own_end.load(Ordering::Relaxed);
        (start..end).contains(&expert)
    }

    /// Sample the already-owned routing mirror before exact() removes front
    /// rows. A shared route is an opportunity, not proof of transferred bytes.
    /// Source -1 (missing) has no physical record and is never a shared group.
    fn sample_mesh_groups(
        &self,
        sequence: Step,
        placed: &[(crate::operation::RequestId, u64)],
        records: &[RoutingRecord],
    ) {
        let selected = self.routing.selected;
        if selected == 0 || placed.len() < 2 || placed.len() > 32
            || placed.iter().all(|row| row.0 == placed[0].0)
        {
            return;
        }
        let sample = self.mesh_group_samples.fetch_add(1, Ordering::Relaxed);
        if sample >= 2 && sample % 128 != 0 {
            return;
        }
        let mut lane_bits = [0u32; 32];
        for (row, &(id, _)) in placed.iter().enumerate() {
            let first = placed[..row].iter().position(|p| p.0 == id).unwrap_or(row);
            lane_bits[row] = 1u32 << first;
        }
        let lanes = lane_bits.iter().fold(0u32, |m, &bit| m | bit).count_ones();
        let (mut layers, mut choices, mut unresolved, mut unique) = (0usize, 0usize, 0usize, 0usize);
        let (mut host_choices, mut host_unique, mut cross, mut cross_host) = (0usize, 0usize, 0usize, 0usize);
        let (mut host_bytes, mut repeated_bytes, mut max_misses) = (0u64, 0u64, 0usize);
        let mut groups = std::collections::HashMap::<(i32, i32), u32>::new();
        for (layer, record) in records.iter().enumerate() {
            if self.routing.draft[layer] || record.count() != placed.len() * selected {
                continue;
            }
            layers += 1;
            groups.clear();
            let before = (host_choices, host_unique);
            for (idx, (expert, source)) in record.choices().enumerate() {
                if expert < 0 || !self.owns_expert(layer, expert as usize) {
                    continue;
                }
                if source == -1 {
                    unresolved += 1;
                    continue;
                }
                choices += 1;
                host_choices += usize::from(source <= -2);
                *groups.entry((expert, source)).or_default() |= lane_bits[idx / selected];
            }
            unique += groups.len();
            for (&(_, source), &mask) in &groups {
                let extra = mask.count_ones() as usize - 1;
                cross += extra;
                if source <= -2 {
                    host_unique += 1;
                    cross_host += extra;
                }
            }
            let misses = host_unique - before.1;
            max_misses = max_misses.max(misses);
            if let Some(pitches) = self.routing.mesh_tier_pitches.as_ref() {
                host_bytes += misses as u64 * pitches[layer];
                repeated_bytes += (host_choices - before.0 - misses) as u64 * pitches[layer];
            }
        }
        eprintln!("mesh-tier-payload step={sequence} lanes={lanes} rows={} known={} unique_bytes={host_bytes} repeated_bytes={repeated_bytes} max_layer_unique={max_misses}",
            placed.len(), self.routing.mesh_tier_pitches.is_some());
        let hot_stacks = self.hot_stacks.load(Ordering::Acquire);
        let hot_records = self.hot_records.load(Ordering::Relaxed);
        let own_start = self.own_start.load(Ordering::Relaxed);
        let own_end = if hot_stacks > 0 && !self.own_masked.load(Ordering::Acquire) {
            self.routing.experts.iter().zip(&self.routing.draft)
                .filter_map(|(&experts, &draft)| (!draft).then_some(experts)).max().unwrap_or(0)
        } else {
            self.own_end.load(Ordering::Relaxed)
        };
        let totals = crate::experts::mesh_expert_totals();
        eprintln!(
            "mesh-expert-routes step={sequence} owned={own_start}..{own_end} lanes={lanes} rows={} layers={layers} sourced={choices} unique={unique} cross_request={cross} host_choices={host_choices} host_unique={host_unique} host_cross_request={cross_host} unresolved={unresolved} process_direct_prepared={} process_staged_prepared={} process_reactor_landings={} process_dma_fresh={} process_dma_joined={} process_dma_overflow={} process_host_us={} hot_experts={} hot_stacks={hot_stacks} hot_records={hot_records} process_target_reads={} process_hot_reads={} process_hot_swap_kept={} process_demand_promoted={}",
            placed.len(),
            totals.direct_prepared.load(Ordering::Relaxed),
            totals.staged_prepared.load(Ordering::Relaxed),
            totals.reactor_landings.load(Ordering::Relaxed),
            totals.dma_fresh.load(Ordering::Relaxed),
            totals.joined.load(Ordering::Relaxed),
            totals.overflow.load(Ordering::Relaxed),
            totals.host_ns.load(Ordering::Relaxed) / 1000,
            hot_stacks > 0,
            totals.target_reads.load(Ordering::Relaxed),
            totals.hot_reads.load(Ordering::Relaxed),
            totals.hot_swap_kept.load(Ordering::Relaxed),
            totals.demand_promoted.load(Ordering::Relaxed),
        );
    }

    fn layer_owned_ranges(&self) -> Option<Arc<[Option<(usize, usize)>]>> {
        if !self.own_masked.load(Ordering::Acquire) {
            return None;
        }
        let range = (
            self.own_start.load(Ordering::Relaxed),
            self.own_end.load(Ordering::Relaxed),
        );
        Some(Arc::from(
            self.routing
                .draft
                .iter()
                .map(|&is_draft| (!is_draft).then_some(range))
                .collect::<Vec<_>>(),
        ))
    }

    pub(super) fn take_route_stats_summary(&self, residency: ResidencySnapshot) -> Option<String> {
        self.route_stats
            .as_ref()
            .and_then(|stats| stats.lock().expect("route stats").take_summary_line(residency))
    }

    fn target_slots(&self, raw: u64) -> u64 {
        match &self.target_vram_slots {
            Some(table) if !table.is_empty() => table[(raw as usize).min(table.len() - 1)],
            _ => raw,
        }
    }

    pub(super) fn residency(&self) -> ResidencySnapshot {
        ResidencySnapshot {
            vram_slots: self.target_slots(self.slots.load(Ordering::Relaxed)),
            host_slots: self.host_slots.load(Ordering::Relaxed),
            total_experts: self.routing.experts.first().copied().unwrap_or(0) as u64,
            ..Default::default()
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Recorded> {
        self.recorded.lock().expect("watcher telemetry")
    }

    pub(super) fn resize_generation(&self) -> u64 {
        self.resize_generation.load(Ordering::Acquire)
    }

    pub(super) fn note_resized(&self) {
        self.resize_generation.fetch_add(1, Ordering::Release);
        if self.shadows_needed.load(Ordering::Acquire) {
            self.shadow_events.notify();
        }
    }

    /// Wake signal for the dedicated `expert-shadows` background thread.
    pub(super) fn shadow_events(&self) -> &Arc<crate::experts::events::Events> {
        &self.shadow_events
    }

    /// Hold `self.shadows` in tests to simulate a slow shadow simulation batch
    /// and verify `expert-residency` never blocks on it.
    #[cfg(test)]
    pub(super) fn lock_shadows(&self) -> std::sync::MutexGuard<'_, Option<Shadows>> {
        self.shadows.lock().expect("watcher telemetry shadows")
    }

    /// The drive's line now: the one line of the volumes the model's files
    /// lie on (`seismic_io::Totals::line`), together; none before a demand
    /// read ended.
    ///
    /// # Panics
    /// Where the volumes' line makes no read line: its latency is never
    /// below none and its rate is a busy volume's, so that is an invariant
    /// violation.
    pub(super) fn line(&self) -> Option<ReadLine> {
        let (regime, bank_epoch) = {
            let times = self.horizon.lock();
            (times.regime_epoch(), times.bank_epoch())
        };
        let decode_line = self
            .decode_storage
            .lock()
            .expect("watcher decode storage")
            .read(regime, bank_epoch)
            .and_then(|(prev, curr)| {
                [prev.totals, curr.totals]
                    .into_iter()
                    .sum::<seismic_io::Totals>()
                    .line()
            });
        let line = decode_line.or_else(|| {
            self.routing
                .volumes
                .iter()
                .zip(&self.storage_baseline)
                .map(|(&volume, baseline)| seismic_io::accounting::totals(volume).since(baseline))
                .sum::<seismic_io::Totals>()
                .line()
        })?;
        Some(ReadLine::new(line.latency, line.byte_seconds).unwrap_or_else(|error| panic!("invariant violated: the drive's line {line:?} makes no read line: {error:?}")))
    }

    /// `count` landings of `layer`'s request ended `seconds` after their
    /// read (`FileLine`): a point of its group's landing line.
    pub(super) fn landings_ended(&self, layer: usize, count: usize, seconds: f64) {
        let group = self.routing.maps[layer].0;
        self.lock().costs.landings[group].observe([1., count as f64], seconds);
    }

    /// Each bank group's device convert takes its `lines` from now on.
    pub(super) fn device_convert(&self, lines: &[magnitude_cost_model::RecordLine]) {
        self.lock().costs.convert = lines.iter().copied().map(Some).collect();
    }

    /// Each streamed layer's landing line now, none until landings of two
    /// counts make one.
    pub(super) fn landing_lines(&self) -> Vec<Option<FileLine>> {
        let recorded = self.lock();
        self.routing.maps.iter().map(|&(group, _)| recorded.costs.landing(group)).collect()
    }

    /// Whether a decode step `sequence` is sampled for its blocks' device
    /// time, where the backend times spans: one step of each flight, the
    /// interval the steps in flight already are, so a block line follows
    /// the load at a stamp a block in each. The step decides it once, as
    /// it begins (`ExpertStep::samples`).
    pub(super) fn samples(&self, sequence: Step) -> bool {
        self.spans && sequence % self.routing.words.flight == 0
    }

    /// Step `sequence`'s run of streamed layer `layer`'s block was sampled
    /// (`spans`, `marks` at its ends): its device time is read once the
    /// step completes ([`Self::complete_step`]), or dropped as it ends
    /// ([`Self::end_step`]).
    pub(super) fn block_sampled(&self, sequence: Step, layer: usize, spans: seismic::NativeSpans, marks: (usize, usize)) {
        self.sampled.lock().expect("the sampled blocks").insert((sequence, layer), Sampled { spans, marks });
    }

    /// Completed step `sequence`'s sampled blocks, sampled by `lines`: each
    /// one's device time, and what each layer read.
    fn sampled_blocks(&self, sequence: Step, lines: Arc<[ExpertLines]>, records: &[RoutingRecord]) -> Result<SampledBlocks, CompletionError> {
        let runs = {
            let mut sampled = self.sampled.lock().expect("the sampled blocks");
            let mut runs = sampled.split_off(&(sequence, 0));
            sampled.append(&mut runs.split_off(&(sequence + 1, 0)));
            runs
        };
        // The step completed, so its work passed both marks: a stamp that
        // does not read is the device's error.
        let seconds = runs
            .into_iter()
            .map(|((_, layer), Sampled { spans, marks: (from, to) })| {
                spans.seconds(from, to).map(|seconds| (layer, seconds)).map_err(|error| CompletionError { layer, error: error.to_string() })
            })
            .collect::<Result<_, _>>()?;
        Ok(SampledBlocks { lines, seconds, rows: self.read_rows(records) })
    }

    /// What each streamed layer's routing record of `records` read
    /// ([`ReadRows`]); none of a whole layer, whose record is not read
    /// (`Self::records`): its block ran every expert from its home.
    fn read_rows(&self, records: &[RoutingRecord]) -> Vec<Option<ReadRows>> {
        let placer = self.routing.placer;
        records
            .iter()
            .map(|record| {
                record.written().then(|| {
                    let [mut hits, mut tiered, mut absent] = [(); 3].map(|_| BTreeMap::new());
                    for (expert, source) in record.choices() {
                        let rows = match Use::of(source, placer) {
                            Use::Bank(_) => &mut hits,
                            Use::Tier => &mut tiered,
                            Use::File => &mut absent,
                        };
                        *rows.entry(expert).or_insert(0_u64) += 1;
                    }
                    ReadRows { hits: hits.into_values().collect(), misses: tiered.into_values().chain(absent.into_values()).collect() }
                })
            })
            .collect()
    }

    /// `lines` refined by the load's real work now ([`Self::with_observed`]).
    pub(super) fn refined(&self, lines: &[ExpertLines]) -> Arc<[ExpertLines]> {
        self.with_observed(&mut self.lock().costs, lines)
    }

    /// `lines` with each layer's landing line, CPU site line, GPU lines and
    /// moves now, which the load observes beside the lines it was priced
    /// on: the landing line of the one site its bank lands at
    /// ([`Self::landing`]), and an even share of the decode passes' moves
    /// ([`Passes::moves`]; the copy engine moves whatever layer a step is
    /// at).
    fn with_observed(&self, costs: &mut Costs, lines: &[ExpertLines]) -> Arc<[ExpertLines]> {
        let share = 1. / lines.len().max(1) as f64;
        let moves = costs.passes.moves().map(|(link, records)| (link * share, records * share));
        let (regime, bank_epoch) = {
            let times = self.horizon.lock();
            (times.regime_epoch(), times.bank_epoch())
        };
        lines
            .iter()
            .zip(&self.routing.maps)
            .enumerate()
            .map(|(layer, (lines, &(group, _)))| {
                let site = costs.site(layer, regime, bank_epoch, lines);
                lines.landed_by(self.landing(costs, group)).sited(site).passed(costs.block(layer, lines)).moving(moves)
            })
            .collect()
    }

    /// Group `group`'s landing line at the one site its bank lands at: the
    /// host's landings observed beside a host tier, the device's convert as
    /// the job measured it where the bank places.
    fn landing(&self, costs: &Costs, group: usize) -> Option<magnitude_cost_model::LandingLine> {
        use magnitude_cost_model::LandingLine;
        match self.routing.placer {
            crate::planning::Placer::Tier => costs.landing(group).map(LandingLine::Host),
            crate::planning::Placer::Bank => costs.convert.get(group).copied().flatten().map(LandingLine::Device),
        }
    }

    /// Mean per-layer target VRAM slots the bank commits.
    fn slots(&self) -> usize {
        usize::try_from(self.target_slots(self.slots.load(Ordering::Acquire))).expect("bank slots fit the host")
    }

    /// Each group's decode capacity is `records` from now
    /// (`Directory::capacities`), as a resize or a lease changed it.
    pub(super) fn capacity(&self, records: Vec<usize>) {
        self.lock().records = records;
    }

    /// The steps a prompt group runs while decode waits, at most `capacity`:
    /// the fewest whose compute covers each layer's read, `g · compute_l ≥
    /// λ + β_l / D`, with `compute_l` measured on this run, `β_l` the stored
    /// bytes the layer's next group reads ([`GroupFacts::terms`]), and `λ`,
    /// `D` the run's own read line. A group runs to capacity until the run
    /// has measured every layer's compute.
    pub(super) fn group_size(&self, lines: Option<&[ExpertLines]>, notice: Notice, capacity: usize) -> usize {
        let mut recorded = self.lock();
        let lines = lines.map(|lines| self.with_observed(&mut recorded.costs, lines));
        recorded.facts.group_size(lines.as_deref(), self.line(), notice, capacity)
    }

    /// Each streamed layer's merge set in a scratch-served group of `steps`
    /// steps (`Stages::merge_sets`), from this run's measured compute, what
    /// each layer's next group moves ([`GroupFacts::terms`]), each layer's
    /// last group union, each layer's `lines`, the run's own read line and
    /// the passes' price `pass`.
    pub(super) fn merge_sets(&self, lines: Option<&[ExpertLines]>, pass: Option<&ExpertPass>, notice: Notice, steps: usize) -> Vec<usize> {
        let mut recorded = self.lock();
        let lines = lines.map(|lines| self.with_observed(&mut recorded.costs, lines));
        recorded.facts.merge_sets(lines.as_deref(), self.line(), pass, notice, steps)
    }

    /// The costs so far, beside what the CPU site's requests took, `site`.
    pub(super) fn costs(&self, site: crate::experts::site::SiteServed, promoted: u64) -> ExpertCosts {
        let recorded = self.lock();
        let costs = &recorded.costs;
        ExpertCosts {
            layers: costs.layers.clone(),
            reads: costs.reads,
            line: self.line(),
            landings: self.routing.maps.iter().map(|&(group, _)| self.landing(costs, group)).collect(),
            front: costs.front,
            ahead: costs.spent,
            completed: costs.completed.clone(),
            group: costs.group.as_ref().map(|counted| counted.cost.clone()),
            promoted,
            slots: self.slots(),
            records: recorded.records.clone(),
            layer_groups: self.routing.maps.iter().map(|(group, _)| *group).collect(),
            layer_stacks: self.routing.stacks.clone(),
            experts: self.routing.experts.iter().copied().max().unwrap_or(0),
            site,
        }
    }

    /// Every group before `earliest` has ended: their reads are ready to
    /// feed. Fed by residency's thread before each of its turns, and by any
    /// reader of the stack before it reads ([`Self::fed`]).
    pub(super) fn ended(&self, earliest: Step) {
        self.feedable.fetch_max(earliest, Ordering::AcqRel);
    }

    /// Feed the stack every read ready to feed ([`Self::fed`]).
    #[cfg(test)]
    pub(super) fn feed(&self) {
        drop(self.fed());
    }

    /// Feed the stack ready reads cooperatively while `keep_going()` remains
    /// true (yielding immediately when a `ResizeHandoff` arrives so bank
    /// shrinks never wait out a large `feed_stack` batch).
    pub(super) fn feed_while(&self, keep_going: impl Fn() -> bool) {
        if !keep_going() {
            return;
        }
        let mut stack = self.stack.lock().expect("watcher telemetry stack");
        self.feed_stack_while(&mut stack, keep_going);
    }

    /// Whether the stack has been fed every read recorded so far: a test's
    /// wait for what a completed step read to rank.
    #[cfg(test)]
    pub(super) fn fed_all(&self) -> bool {
        self.feed();
        self.lock().feed.pending.is_empty()
    }

    /// `layer` is now `whole`, or not.
    pub(super) fn whole(&self, layer: usize, whole: bool) {
        self.whole[layer].store(whole, Ordering::Release);
    }

    /// `layer` is now `resolved` (`POLICY_RESOLVED`), or not.
    pub(super) fn set_resolved(&self, layer: usize, resolved: bool) {
        self.resolved[layer].store(resolved, Ordering::Release);
    }

    /// Whether `layer` currently has `POLICY_RESOLVED == 1` published on the
    /// device, read lock-free.
    pub(super) fn is_resolved(&self, layer: usize) -> bool {
        self.resolved.get(layer).is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Shared live per-layer `POLICY_WHOLE` flags, updated atomically whenever
    /// staged policy words are written between flights.
    pub(super) fn whole_flags(&self) -> Arc<[AtomicBool]> {
        Arc::clone(&self.whole)
    }

    /// The stack, fed ([`Self::feed_stack`]).
    fn fed(&self) -> std::sync::MutexGuard<'_, Stack> {
        let mut stack = self.stack.lock().expect("watcher telemetry stack");
        self.feed_stack(&mut stack);
        stack
    }

    /// Record one request's verify verdict `accepted` for step `step` (with
    /// `final_request` true once every request in the verify step has been
    /// decided), flushing the filtered accepted rows into `Feed::pending`.
    pub(super) fn verify_decided(
        &self,
        step: Step,
        request: crate::operation::RequestId,
        outcome: super::VerifyOutcome,
        final_request: bool,
    ) {
        let feed = &mut self.lock().feed;
        match &mut feed.verify_verdicts {
            Some((existing_step, verdicts, complete)) if *existing_step == step => {
                verdicts.push((request, outcome));
                *complete |= final_request;
            }
            slot => {
                *slot = Some((step, vec![(request, outcome)], final_request));
            }
        }
        feed.flush_verify();
    }

    /// Clear any pending verify feed/verdicts for a failed or unsubmitted step
    /// so `feed_stack` never stalls behind it.
    pub(super) fn cancel_verify(&self, step: Step) {
        let feed = &mut self.lock().feed;
        if feed.pending_verify.as_ref().is_some_and(|pv| pv.sequence == step) {
            feed.pending_verify = None;
        }
        if feed.verify_verdicts.as_ref().is_some_and(|(s, _, _)| *s == step) {
            feed.verify_verdicts = None;
        }
    }

    /// Feed `stack` the reads of every group that has ended
    /// ([`Self::ended`]), each of whose steps has ended, in the device's
    /// order: a prompt group's union at a layer, ranked at its depths, is
    /// the layer's last group union ([`LayerFacts::union`]). Only the
    /// taking of the reads and each union's note hold `recorded`.
    fn feed_stack(&self, stack: &mut Stack) {
        self.feed_stack_while(stack, || true);
    }

    fn feed_stack_while(&self, stack: &mut Stack, keep_going: impl Fn() -> bool) {
        let ended = self.feedable.load(Ordering::Acquire);
        let mut reads = {
            let feed = &mut self.lock().feed;
            // Hold back any group at or past an undecided verify step so stack
            // feeding stays strictly in step order.
            let limit = feed.pending_verify.as_ref().map_or(ended, |pv| ended.min(pv.group));
            let (reads, pending) = std::mem::take(&mut feed.pending)
                .into_iter()
                .partition::<Vec<_>, _>(|(group, ..)| *group < limit);
            feed.pending = pending;
            reads
        };
        reads.retain(|(_, read, _)| !read.experts.is_empty());
        reads.sort_by_key(|(group, read, _)| (*group, read.layer, read.sequence));
        let mut fed_any = false;
        let (mut decoded, mut unions) = (false, Vec::new());
        let mut iter = reads.into_iter();
        let mut deferred = Vec::new();
        while let Some(item) = iter.next() {
            if !keep_going() {
                deferred.push(item);
                deferred.extend(iter);
                break;
            }
            let (_, read, fed) = item;
            fed_any = true;
            match fed {
                Fed::TargetDecode { counted, keys, clock } => {
                    stack.read_target_batched(&read, counted, keys.as_deref(), clock);
                    decoded = true;
                }
                Fed::DraftDecode { keys } => {
                    stack.read_draft_batched(&read, keys.as_deref());
                    decoded = true;
                }
                Fed::Group { steps, merged, choices } => {
                    let routed = read.experts.iter().copied().zip(choices.iter().copied()).collect::<Vec<_>>();
                    let rows = crate::experts::reuse::Rows::union(self.routing.experts[read.layer], self.routing.selected, &routed);
                    let depths = stack.read_group_batched(&read, rows);
                    unions.push((read.layer, GroupUnion::new(steps, merged, depths.into_iter().zip(choices).collect())));
                }
            }
        }
        if !deferred.is_empty() {
            let feed = &mut self.lock().feed;
            deferred.append(&mut feed.pending);
            feed.pending = deferred;
        }
        if !fed_any {
            return;
        }
        stack.finish_batch();
        if fed_any && self.shadows_needed.load(Ordering::Acquire) {
            self.shadow_events.notify();
        }
        // What the feed counted, in one take.
        let live = decoded.then(|| stack.live());
        let recorded = &mut *self.lock();
        for (layer, union) in unions {
            recorded.facts.layers[layer].union = Some(union);
        }
        if let Some(live) = live {
            let steps = live.as_ref().map_or(0, |l| l.steps);
            recorded.ranked.live = live;
            self.live_steps.store(steps, Ordering::Release);
        }
    }

    /// The depth curve of every decode step the ranking's stack read since
    /// the load ([`Stack::decoded`]), where it read one since `seen` of
    /// them, which it then counts.
    pub(super) fn decoded_since(&self, seen: &mut u64) -> Option<crate::experts::directory::MissCurve> {
        let stack = self.stack.lock().expect("watcher telemetry stack");
        let decoded = stack.decoded();
        (std::mem::replace(seen, decoded.steps) != decoded.steps).then(|| decoded.clone())
    }

    /// Whether layer `layer` holds a group union, every ended step's group
    /// fed: a prompt group's read there ([`LayerFacts::union`]).
    #[cfg(test)]
    pub(super) fn group_union(&self, layer: usize) -> bool {
        drop(self.fed());
        self.lock().facts.layers[layer].union.is_some()
    }

    /// The step the stack last fed a read of a layer's expert into the
    /// ranking: the reads of every ended step's group; none for an expert
    /// no step has read.
    #[cfg(test)]
    pub(super) fn last_read(&self) -> impl Fn(usize, usize) -> Option<Step> {
        let ranking = self.fed().ranking();
        move |layer, expert| crate::experts::reuse::Reuse::of(&ranking).last(layer, expert)
    }

    /// Whether the ranking's share of a layer holds its expert
    /// (`Reuse::in_top`), every ended step's group fed.
    #[cfg(test)]
    pub(super) fn in_top(&self) -> impl Fn(usize, usize) -> bool {
        let ranking = self.fed().ranking();
        move |layer, expert| crate::experts::reuse::Reuse::of(&ranking).in_top(layer, expert)
    }

    /// Step `sequence` ended, completed or not: what it left uncompleted,
    /// its cost and its sampled blocks, is dropped.
    pub(super) fn end_step(&self, sequence: Step) {
        self.lock().costs.running.remove(&sequence);
        if self.samples(sequence) {
            self.sampled.lock().expect("the sampled blocks").retain(|&(step, _), _| step != sequence);
        }
    }

    /// Step `sequence` completed (`completion`): its cost is the last
    /// completed step's, and a decode step's routing is fed to the stack,
    /// counted while its load records it, and returned: at each streamed
    /// layer, the experts its exact rows chose, by which the interest
    /// ledger resolves the step's interests (`interest::Told::Completed`).
    /// A decode pass is timed into the measured passes ([`Passes`]). Fails
    /// where a sampled block's stamps do not read.
    pub(super) fn complete_step(
        &self,
        steps: &Steps,
        sequence: Step,
        completion: CompletedStep,
        sited: &dyn Fn(usize) -> (u64, u64, Duration),
        priced: Option<&[ExpertLines]>,
    ) -> Result<Option<DecodeRouting>, CompletionError> {
        let CompletedStep { work, begun, resized, timing, route } = completion;
        // A decode step's routing at each streamed layer, read from its
        // records before anything is recorded.
        let decoded = match route {
            CompletedRoute::Grouped => None,
            CompletedRoute::Decode(mut decoded) => {
                // The step completes, so it holds its records until it ends.
                // Its exact rows' choices: a front row's are the next
                // step's, which its exact row routes again.
                let front = decoded.launch.map_or(0, |launch| launch.front());
                let draft = decoded.domain == DecodeDomain::DraftDecode;
                // Its rows' keys, which placement ranks by and a recording
                // load traces. When no route trace is active and every layer
                // of this domain is whole (resident), the device writes no
                // keys and `records` skips every layer.
                let needs_keys = self.routes.is_some()
                    || self.routing.draft.iter().enumerate().any(|(layer, &is_draft)| {
                        is_draft == draft && !self.whole[layer].load(Ordering::Acquire)
                    });
                let keys = decoded
                    .launch
                    .filter(|_| needs_keys)
                    .map(|launch| {
                        let mut k = self.keys.read(steps, sequence, launch);
                        k.layer_owned = self.layer_owned_ranges();
                        std::sync::Arc::new(k)
                    });
                if decoded.domain == DecodeDomain::TargetDecode {
                    if let Some(routes) = &self.routes {
                        let launch = decoded.launch.expect("a recording load's decode step has its launch");
                        routes.record(steps, sequence, launch, keys.as_deref().expect("a launch's keys"));
                    }
                }
                let selected = self.routing.selected;
                let records = self.records(steps, sequence, draft);
                if !draft && (crate::experts::mesh_expert_group_enabled() || crate::experts::mesh_hot_experts_enabled()) {
                    if let Some(launch) = decoded.launch {
                        self.sample_mesh_groups(sequence, launch.placed(), &records);
                    }
                }
                // Actual physical row count dispatched for this step (including
                // front rows), used to train the matching narrow/wide DMA gate lane.
                let physical_rows = decoded
                    .launch
                    .map(|launch| launch.rows)
                    .unwrap_or_else(|| {
                        records
                            .iter()
                            .map(|record| if selected > 0 { record.count().div_ceil(selected) } else { 0 })
                            .max()
                            .unwrap_or(1)
                    })
                    .max(1) as u64;
                // Its front rows' guess kinds, as every record it wrote
                // carries them.
                let guesses = records.iter().filter_map(RoutingRecord::guesses).reduce(|first, other| {
                    assert_eq!(first, other, "step {sequence}'s routing records disagree on its guess kinds");
                    first
                });
                let row_experts = records
                    .iter()
                    .enumerate()
                    .map(|(layer, record)| {
                        let mut pairs = record.row_experts(front, selected);
                        if self.own_masked.load(Ordering::Acquire) && !self.routing.draft[layer] {
                            pairs.retain(|&(_, expert)| self.owns_expert(layer, expert as usize));
                        }
                        pairs
                    })
                    .collect::<Vec<_>>();
                let records = records.into_iter().map(|record| record.exact(front, selected)).collect::<Vec<_>>();
                if seismic_io::timeline::recording() {
                    for (layer, record) in records.iter().enumerate() {
                        for (expert, source) in record.choices() {
                            seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("route"), sequence, (layer as i64, expert as i64, source as i64));
                        }
                    }
                }
                let blocks = decoded.sampled.take().map(|lines| self.sampled_blocks(sequence, lines, &records)).transpose()?;
                let sourced = self.sourced(&records);
                // Each layer's experts its exact rows chose, ascending, each
                // where a read ahead saves it ([`saves`]) and where the tier
                // served it: what resolves the step's interests.
                let mut chose = vec![Vec::<Chosen>::new(); records.len()];
                for &(layer, expert, used) in &sourced {
                    chose[layer].push(Chosen { expert, saves: saves(used), tier: used == Use::Tier });
                }
                for chose in &mut chose {
                    chose.sort_unstable_by_key(|chosen| chosen.expert);
                    // A record's choices name an expert once per row: the
                    // first standing choice's source serves every one.
                    chose.dedup_by_key(|chosen| chosen.expert);
                }
                Some(((decoded, keys), self.routed(sequence, &records), self.tiered(&records), chose, self.absent(&records), blocks, guesses, row_experts, physical_rows))
            }
        };
        let mut recorded = self.lock();
        let Recorded { costs, facts, feed, .. } = &mut *recorded;
        // The last request served whole is its group's last step's at the
        // last streamed layer: its compute runs to the step's completion.
        if let Some(group) = &mut costs.group {
            if let Some(Acknowledged { point, at, .. }) = group
                .acknowledged
                .take_if(|served| served.point.sequence == sequence && served.last_window)
            {
                compute(&mut group.cost, facts, point, at.elapsed(), true);
            }
        }
        let layers = costs.layers.len();
        let RunningStep { mut cost, layer_wait } = costs
            .running
            .remove(&sequence)
            .unwrap_or_else(|| RunningStep::of(layers));
        // Each streamed layer's misses the CPU site served and its request's
        // path time, which the pass's terms count.
        let mut sites = vec![(0u64, Duration::ZERO); layers];
        let mut layer_misses = vec![(0u64, 0u64); layers];
        if let Some((_, routed, tiered, _, absent, blocks, _, _, _)) = &decoded {
            for (experts, read) in cost.experts.iter_mut().zip(routed) {
                experts.routed = Some(read.clone());
            }
            // What the step routed at each layer: the experts and their
            // choices, whose hits and misses the cost function prices
            // (`LayerStep::exposed`).
            for (step, read) in cost.layers.iter_mut().zip(routed) {
                step.routed = read.experts.len() as u64;
                step.choices = read.choices;
            }
            // The misses the device served from the host tier: the step's
            // tier misses (`LayerStep::hosted`), and reads the tier ranks
            // by.
            let (regime, bank_epoch) = {
                let times = self.horizon.lock();
                (times.regime_epoch(), times.bank_epoch())
            };
            for (layer, served) in tiered.iter().enumerate() {
                let hosted = served.len() as u64;
                let bytes = facts.layers[layer].bytes;
                let total = &mut costs.layers[layer];
                total.misses += hosted;
                total.hosted += hosted;
                total.missed_bytes += hosted * bytes;
                cost.misses += hosted;
                cost.missed_bytes += hosted * bytes;
                cost.layers[layer].hosted += hosted;
                // Of them, those the CPU site served; the device read the
                // rest over the link.
                // Of the step's misses, from its routing record (those
                // resolved to a tier record, and those resolved absent and
                // landed from the file during the step), those the CPU
                // site served; the device read the rest over the link.
                // Its rows past each expert's first at the priced row cost: a
                // site serves only a priced layer, and a request whose lines
                // were unpriced since has no row cost to place it by.
                let (cpu, rows, path) = sited(layer);
                let row = priced.and_then(|lines| lines[layer].host.cpu).map(|cpu| cpu.expert.row.bound().get() * 1e-9);
                if work == LaunchWork::Generation {
                    if let Some(row) = row.filter(|_| cpu > 0) {
                        costs.sites[layer].observe(regime, bank_epoch, cpu, rows, path.as_secs_f64(), row);
                    }
                }
                served_within(cpu, hosted, absent[layer], layer, sequence);
                layer_misses[layer] = (hosted.saturating_add(absent[layer]).saturating_sub(cpu), cpu);
                // A sampled step's block at this layer, over what it read,
                // where its route recorded it.
                if work == LaunchWork::Generation {
                    if let Some((blocks, read, &seconds)) =
                        blocks.as_ref().and_then(|blocks| Some((blocks, blocks.rows[layer].as_ref()?, blocks.seconds.get(&layer)?)))
                    {
                        let (x, seconds) = block_point(&blocks.lines[layer], read, (cpu, rows), seconds);
                        costs.blocks[layer].observe(x, seconds);
                    }
                }
                total.sited += cpu;
                (cost.experts[layer].sited, cost.experts[layer].site_path) = (cpu, path);
                sites[layer] = (cpu, path);
                cost.experts[layer].missed.extend(served.iter().copied());
            }
        }
        // Every target/grouped step's end, from which the next decode step's
        // time is taken. Draft-head steps (`DecodeDomain::DraftDecode`) complete
        // inside `finish_front` before their target step completes and must not
        // overwrite `feed.ended`.
        let now = Instant::now();
        let is_draft_decode = matches!(
            &decoded,
            Some(((decoded, _), ..)) if decoded.domain == DecodeDomain::DraftDecode
        );
        let ended = if is_draft_decode {
            (feed.ended, now)
        } else {
            (feed.ended.replace(now), now)
        };
        if let Some(begun_at) = seismic_io::timeline::stamp(begun) {
            let previous = ended.0.and_then(seismic_io::timeline::stamp).map_or(-1, |previous| previous as i64);
            seismic_io::timeline::note_at(now, seismic_io::timeline::Kind::Noted("step"), sequence, (begun_at as i64, previous, (work == LaunchWork::Generation) as i64));
        }
        // What the reads ahead's bytes were spent on since the step before.
        cost.ahead = costs.spent.since(&costs.spent_seen);
        costs.spent_seen = costs.spent;
        // A generation step's time, whatever its form (a verify wider than
        // the decode form ranks no hints), what it parked, its file misses
        // and the drive time its exact rows needed, read on demand or ahead
        // along the drive's line, are a measured pass ([`Passes`]), its
        // front rows' among them. A prompt step's reads drain a burst no
        // pass measured: it leaves no pass, and the reads ahead used
        // meanwhile no pass's drive.
        match work {
            LaunchWork::Generation => {
                let launch = decoded.as_ref().and_then(|decoded| decoded.0.0.launch);
                // Depth-0 non-verify passes measure pure plain target decode
                // (`T(0)`), ending at target submission completion rather than
                // waiting on any chained front head launch (`finish_front`).
                // Front passes (`depth >= 1`) genuinely run `Target + FrontHead`
                // on every step and time through `now`.
                let depth_zero_front = launch.is_some_and(|launch| launch.depth() == 0 && !launch.verifies());
                let pass_end = if depth_zero_front { timing.target_ended.min(ended.1) } else { ended.1 };
                let pass_timed = if depth_zero_front { timing.target_timed } else { timing.timed };
                let step_start = ended.0.map_or(begun, |previous| previous.max(begun));
                cost.seconds = step_seconds(ended.0, begun, pass_end);
                if !layer_wait.is_empty() {
                    cost.parked = parked_union(layer_wait, step_start, pass_end);
                }
                cost.storage = self.delivered(costs);
                {
                    let (regime, bank_epoch) = {
                        let times = self.horizon.lock();
                        (times.regime_epoch(), times.bank_epoch())
                    };
                    self.engagement.sync_regime_epoch(regime, bank_epoch);
                    if !resized && cost.seconds > 0.0 && !self.routing.maps.is_empty() {
                        self.engagement
                            .set_layer_compute_bound(cost.seconds / self.routing.maps.len() as f64);
                    }
                    let step_totals: seismic_io::Totals = cost.storage.iter().map(|&(_, span)| span).sum();
                    if step_totals.busy > 0.0 {
                        let mut decode_storage = self.decode_storage.lock().expect("watcher decode storage");
                        let tally = decode_storage.count(regime, bank_epoch);
                        tally.totals = [tally.totals, step_totals].into_iter().sum();
                    }
                }
                let line = self.line();
                let (used, used_bytes) = std::mem::take(&mut costs.used_ahead);
                let post_prompt_cold = !is_draft_decode && std::mem::take(&mut costs.after_prompt);
                if let Some(launch) = decoded.as_ref().and_then(|decoded| decoded.0.0.launch) {
                    let decoded = decoded.as_ref().expect("a launch's step is decoded");
                    let absent = &decoded.4;
                    // One sequence's exact row (and its verify/front rows when
                    // per-row keys are present) lags against its tokens before.
                    let routed = match launch.rows - launch.guessed.mask().count_ones() as usize {
                        1 => lagged(&mut costs.recent, &decoded.1, absent, decoded.0.1.as_deref()),
                        _ => {
                            costs.recent.clear();
                            Routed::default()
                        }
                    };
                    if let Some(stats) = &self.route_stats {
                        stats.lock().expect("route stats").record_step(&decoded.1, decoded.0.1.as_deref());
                    }
                    // Before the drive's line is measured no read is timed:
                    // the pass's drive counts none. Use transfer time (bytes / D)
                    // rather than `line.latency_seconds()` (saturated queue wait
                    // from `seismic_io::Totals::line`), which otherwise inflates
                    // `miss_ms` by 3x–10x and swamps compute and turn overhead
                    // in `Regime`.
                    let drive = line.map_or(0., |line| {
                        let missed = absent
                            .iter()
                            .zip(&facts.layers)
                            .map(|(&misses, layer)| line.transfer_seconds((misses * layer.bytes) as f64))
                            .sum::<f64>();
                        missed + line.transfer_seconds(used_bytes as f64)
                    });
                    let moved = std::mem::take(&mut costs.moved);
                    let staged_link = std::mem::take(&mut costs.staged_link);
                    let ahead_landings = used as f64 + cost.ahead.unused().into_iter().flatten().sum::<f64>();
                    let tiered = &decoded.2;
                    let served = priced.map(|lines| self.with_observed(costs, lines)).map(|lines| {
                        costs.host_memory_secs_per_byte = host_memory_secs_per_byte(&lines);
                        PassService::of(&lines, &decoded.1, tiered, absent, &sites, moved, ahead_landings, staged_link.1)
                    });
                    let PassService { link, cpu, memory, served } = served.unwrap_or_default();
                    // Its exact rows' misses of the memory the GPU computes
                    // from: its file and host tier misses, and where reads
                    // ahead land there (unified memory, the bank the one
                    // store) the reads ahead they used.
                    let landed = match self.routing.placer {
                        crate::planning::Placer::Bank => used,
                        crate::planning::Placer::Tier => 0,
                    };
                    let tier = tiered.iter().map(Vec::len).sum::<usize>() as u64;
                    let missed_total = (absent.iter().sum::<u64>() + tier + landed) as f64;
                    let depth = launch.depth();
                    let pass_rows = u32::try_from(launch.rows).expect("a launch's rows fit u32");
                    // A pass whose wall time spanned a bank resize, was
                    // `Timed::Untimed` (cold prep, graph recording, cover
                    // transition, or `FrontEntry::Verify` re-anchor), or was
                    // the first decode step immediately after `LaunchWork::Prompt`
                    // (when prefill churned the bank) is not steady-state:
                    // exclude it from both `Passes` and `Shadows::executed`.
                    if !resized && pass_timed && !post_prompt_cold {
                        let cleared_verify = costs.passes.timed(Pass {
                            rows: pass_rows,
                            depth,
                            verifies: launch.verifies(),
                            seconds: cost.seconds,
                            parked: cost.parked.as_secs_f64(),
                            misses: absent.iter().sum::<u64>() as f64,
                            missed: missed_total,
                            reads: (absent.iter().sum::<u64>() + used) as f64,
                            unused: cost.ahead.unused(),
                            drive,
                            link: link + staged_link.0,
                            moved: moved.0,
                            moved_records: moved.1,
                            staged_link: staged_link.0,
                            staged_records: staged_link.1,
                            cpu,
                            memory,
                            served,
                            routed,
                        });
                        let push_shadow = depth < DEPTHS
                            && pass_rows > 0
                            && self.shadows_needed.load(Ordering::Acquire);
                        if cleared_verify || push_shadow {
                            let mut state = self.shadow_state.lock().expect("watcher telemetry shadow state");
                            if cleared_verify {
                                state.verify_delta_epoch = state.verify_delta_epoch.saturating_add(1);
                                state.pending_executed.retain(|ev| !ev.verifies);
                                for gap in state.gaps[1].iter_mut().flatten() {
                                    gap.delta = crate::experts::reuse::Delta::Unmeasured;
                                }
                            }
                            if push_shadow {
                                let verifies = launch.verifies();
                                // Front/plain passes emit 1.0 token per step (`missed_total`);
                                // verify passes run `1 + depth` rows, so per-row misses
                                // `missed_total / (1 + depth)` calibrate the shared verify
                                // baseline without baking in noisy single-step rejection
                                // spikes (`Regime::verify_pass_and_emitted` accounts for
                                // discarded rows analytically via `shadow_verify_misses` and
                                // live `Stands`).
                                let real = if verifies {
                                    missed_total / verify_miss_scale(&routed, depth)
                                } else {
                                    missed_total
                                };
                                let verify_delta_epoch = state.verify_delta_epoch;
                                state.pending_executed.push(ExecutedStep {
                                    verifies,
                                    depth,
                                    real,
                                    verify_delta_epoch,
                                });
                            }
                            drop(state);
                            if self.shadows_needed.load(Ordering::Acquire) {
                                self.shadow_events.notify();
                            }
                        }
                    }
                    if launch.front() != 0 {
                        costs.front.passes += 1;
                    }
                }
            }
            LaunchWork::Prompt => {
                cost.storage = self.delivered(costs);
                costs.used_ahead = (0, 0);
                costs.moved = (0., 0.);
                costs.staged_link = (0., 0.);
                costs.recent.clear();
                costs.after_prompt = true;
            }
        }
        let chose = decoded.map(|((decoded, keys), routed, _, chose, _, _, guesses, row_experts, physical_rows)| {
            if work == LaunchWork::Generation {
                match decoded.domain {
                    DecodeDomain::TargetDecode => {
                        // Target decode/verify steps are registered on the
                        // target token clock; a missing stamp fails loudly.
                        let clock = self.horizon.lock().clock.at(sequence);
                        feed_target_decode(feed, sequence, routed, &row_experts, decoded, keys, clock);
                    }
                    DecodeDomain::DraftDecode => {
                        // Banked draft steps share `Reuse` ranking/accounting
                        // without touching the target token clock or shadows.
                        feed_draft_decode(feed, routed, decoded.group, keys);
                    }
                }
            }
            DecodeRouting { chose, guesses, row_experts, physical_rows, layer_misses }
        });
        // What the step cost in reads, for whoever traces steps (a step slow
        // of its own is read by its misses and reads).
        tracing::debug!(
            target: STEP_TRACE,
            sequence,
            misses = cost.misses,
            missed_bytes = cost.missed_bytes,
            read_micros = cost.read.as_micros() as u64,
            parked_micros = cost.parked.as_micros() as u64,
            storage = ?cost.storage,
            "expert step completed"
        );
        // Steps run in submission order on one queue: the device is past
        // every earlier one too.
        costs.running.retain(|running, _| *running > sequence);
        costs.completed = Some((sequence, cost));
        Ok(chose)
    }

    /// Visit the words of group reads record `record` at chain place `place`
    /// of each streamed layer (`BankPart::GroupReads`), as the bank holds
    /// them now: the layer, its words, where the place's begin, and its
    /// experts.
    fn reads_at(&self, record: usize, place: usize, mut visit: impl FnMut(usize, &Words, usize, usize)) {
        let reads = self.routing.reads.lock().expect("watcher group reads");
        for (layer, (placed, &experts)) in reads.layers.iter().zip(&self.routing.experts).enumerate() {
            visit(layer, &placed.group_reads, (record * reads.places + place) * placed.stride, experts);
        }
    }

    /// The bank holds `reads` from now: the group reads of the places a
    /// group holds. Between flights, when no group holds a record.
    pub(super) fn place(&self, reads: GroupReadWords) {
        *self.routing.reads.lock().expect("watcher group reads") = reads;
    }

    /// Zero group reads record `record` at the first `places` chain places,
    /// as a group of that many steps takes it, before any of them is queued.
    pub(super) fn clear_reads(&self, record: usize, places: usize) {
        for place in 0..places {
            self.reads_at(record, place, |_, words, base, experts| {
                (base..base + experts).for_each(|word| words.store(word, 0));
            });
        }
    }

    /// A group of grouped steps ended (`reads`): each streamed layer's
    /// experts its passes grouped a choice to, at any of its places, are
    /// read at its last step, in the device's order. A prompt group's are
    /// its group read, with the choices routed to each over its places and
    /// the steps the layer's pass merged; a generation group's (a verify
    /// wider than the decode form) are a decode's reads, each expert read
    /// once, which rank the bank as any decode's do and price no prompt.
    /// Neither is counted into the decode record, which counts the decode
    /// form's routing records alone.
    pub(super) fn group_read(&self, reads: EndedReads) {
        let EndedReads { first, steps, record, merges, prompt } = reads;
        let mut choices = self.routing.experts.iter().map(|&experts| vec![0u32; experts]).collect::<Vec<_>>();
        for place in 0..steps as usize {
            self.reads_at(record, place, |layer, words, base, _| {
                for (expert, count) in choices[layer].iter_mut().enumerate() {
                    *count += u32::try_from(words.load(base + expert)).expect("a group read counts choices");
                }
            });
        }
        let clock = (!prompt).then(|| self.horizon.lock().clock.at(first + steps - 1));
        let mut recorded = self.lock();
        for ((layer, choices), merged) in choices.into_iter().enumerate().zip(merges) {
            let (experts, choices): (Vec<_>, Vec<_>) = choices
                .into_iter()
                .enumerate()
                .filter(|&(expert, count)| count > 0 && self.owns_expert(layer, expert))
                .unzip();
            let routed = choices.iter().map(|&count| u64::from(count)).sum();
            let read = RoutedRead { sequence: first + steps - 1, layer, experts, choices: routed };
            let fed = match clock {
                None => Fed::Group { steps: steps as usize, merged, choices },
                Some(clock) => Fed::TargetDecode { counted: None, keys: None, clock },
            };
            recorded.feed.pending.push((first, read, fed));
        }
    }

    /// What a load recording its routes recorded since last taken; none of
    /// a load that records none.
    pub(super) fn take_routes(&self) -> Option<super::routes::RecordedRoutes> {
        self.routes.as_ref().map(super::routes::RouteRecorder::take)
    }

    /// What the load's counted decode read and ran so far, as the stack's
    /// last feed left it ([`Ranked`]); none before it counted a step.
    pub(super) fn live(&self) -> Option<magnitude_cost_model::LiveDecode> {
        self.lock().ranked.live.clone()
    }

    /// The counted decode steps published in [`Self::live`], read lock-free.
    pub(super) fn live_steps(&self) -> u64 {
        self.live_steps.load(Ordering::Acquire)
    }

    /// Step `sequence`'s routing record at each streamed layer, by layer:
    /// each copied while the step holds them ([`RoutingRecord::copy`]),
    /// none of a whole layer or a layer not belonging to this step's model
    /// (`draft`), then read.
    fn records(&self, steps: &Steps, sequence: Step, draft: bool) -> Vec<RoutingRecord> {
        let Routing { records, words, draft: layer_draft, .. } = &self.routing;
        let copied = steps
            .while_owned(sequence, |owned| {
                records
                    .iter()
                    .enumerate()
                    .map(|(layer, record)| {
                        (layer_draft[layer] == draft && !self.whole[layer].load(Ordering::Acquire))
                            .then(|| RoutingRecord::copy(owned, record, *words))
                    })
                    .collect::<Vec<_>>()
            })
            .expect("a completing step owns its routing records");
        copied
            .into_iter()
            .enumerate()
            .map(|(layer, copied)| copied.map_or_else(RoutingRecord::unwritten, |copied| RoutingRecord::read(copied, *words, layer)))
            .collect()
    }

    /// What completed decode step `sequence` routed to at each streamed
    /// layer, by its `records`, ascending: a choice of no expert is the
    /// device's broken invariant.
    fn routed(&self, sequence: Step, records: &[RoutingRecord]) -> Vec<RoutedRead> {
        records
            .iter()
            .enumerate()
            .map(|(layer, record)| {
                let mut owned_choices = 0u64;
                let mut routed = record
                    .choices()
                    .filter_map(|(expert, _)| {
                        let expert = usize::try_from(expert)
                            .ok()
                            .filter(|expert| *expert < self.routing.experts[layer])
                            .unwrap_or_else(|| panic!("step {sequence}'s routing record at layer {layer} names expert {expert}"));
                        if self.owns_expert(layer, expert) {
                            owned_choices += 1;
                            Some(expert)
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>();
                routed.sort_unstable();
                routed.dedup();
                RoutedRead { sequence, layer, experts: routed, choices: owned_choices }
            })
            .collect()
    }

    /// The experts each streamed layer's routing record of `records`
    /// resolved absent (`routed.seismic`'s `resolve`: the file's), each
    /// once: misses landed into the tier during the step.
    fn absent(&self, records: &[RoutingRecord]) -> Vec<u64> {
        records
            .iter()
            .enumerate()
            .map(|(layer, record)| {
                let mut absent = record
                    .choices()
                    .filter(|&(expert, source)| source == -1 && usize::try_from(expert).is_ok_and(|e| self.owns_expert(layer, e)))
                    .map(|(expert, _)| expert)
                    .collect::<Vec<_>>();
                absent.sort_unstable();
                absent.dedup();
                absent.len() as u64
            })
            .collect()
    }

    /// The experts each streamed layer's routing record of `records`
    /// names served from the host tier (a source the route resolved to a
    /// tier record, `routed.seismic`'s `resolve`), each once.
    fn tiered(&self, records: &[RoutingRecord]) -> Vec<Vec<usize>> {
        records
            .iter()
            .enumerate()
            .map(|(layer, record)| {
                let mut served = record
                    .choices()
                    .filter(|&(expert, source)| source <= -2 && usize::try_from(expert).is_ok_and(|e| self.owns_expert(layer, e)))
                    .map(|(expert, _)| expert as usize)
                    .collect::<Vec<_>>();
                served.sort_unstable();
                served.dedup();
                served
            })
            .collect()
    }

    /// Each choice of each streamed layer's routing record of `records`,
    /// (layer, expert, use), by the source the route resolved
    /// it to (`routed.seismic`'s `resolve`): a bank record no landing writes
    /// served it, a record misses land into, or none (absent: the file's).
    fn sourced(&self, records: &[RoutingRecord]) -> Vec<(usize, usize, Use)> {
        let placer = self.routing.placer;
        records
            .iter()
            .enumerate()
            .flat_map(|(layer, record)| {
                record
                    .choices()
                    .filter(|&(expert, _)| usize::try_from(expert).is_ok_and(|e| self.owns_expert(layer, e)))
                    .map(|(expert, source)| (layer, expert as usize, Use::of(source, placer)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The experts each streamed layer's slot map names held, ascending.
    pub(super) fn held(&self) -> Vec<Vec<usize>> {
        self.routing
            .maps
            .iter()
            .map(|(_, map)| (0..map.experts()).filter(|&expert| map.held(expert).is_some()).collect())
            .collect()
    }

    /// Count a request of step `sequence` at `layer` that read experts.
    pub(super) fn serve(&self, layer: usize, sequence: Step, served: RequestCost) {
        if served.misses == 0 {
            return;
        }
        let costs = &mut self.lock().costs;
        let [reading, demand] = served.anticipated;
        let cost = &mut costs.layers[layer];
        cost.misses += served.misses;
        cost.missed_bytes += served.bytes;
        cost.hosted += served.hosted;
        cost.reading += reading;
        cost.unanticipated += demand;
        if let Some(lead) = served.lead {
            cost.lead += lead;
            cost.led += 1;
        }
        cost.parked += served.parked;
        cost.read += served.read;
        let running = costs.running_step(sequence);
        let step = &mut running.cost;
        step.misses += served.misses;
        step.missed_bytes += served.bytes;
        step.parked += served.parked;
        step.read += served.read;
        let end = Instant::now();
        if let Some(start) = end.checked_sub(served.parked) {
            running.layer_wait.push((start, end));
        }
        let timeline = &mut step.layers[layer];
        timeline.misses += served.misses - served.hosted;
        timeline.hosted += served.hosted;
        timeline.hinted += reading;
        let experts = &mut step.experts[layer];
        experts.missed.extend(served.missed);
    }

    /// A read step `sequence`'s decode request at `layer` named landed,
    /// `read` after the request named it: where it was the request's one
    /// demand job of all its missed bytes (`timed`: those bytes, and the
    /// job's own seconds from its submit, of which `queued` is what it
    /// waited for a worker), counted into the demand reads
    /// (`ExpertCosts::reads`).
    pub(super) fn landed(&self, layer: usize, sequence: Step, read: Duration, timed: Option<(u64, Duration)>, queued: Duration) {
        let mut recorded = self.lock();
        let costs = &mut recorded.costs;
        let cost = &mut costs.layers[layer];
        cost.read += read;
        if let Some(running) = costs.running.get_mut(&sequence) {
            running.cost.read += read;
            let end = Instant::now();
            if let Some(start) = end.checked_sub(read) {
                running.layer_wait.push((start, end));
            }
        }
        if let Some((bytes, job)) = timed {
            costs.reads.add(bytes, job.saturating_sub(queued).as_secs_f64());
        }
    }

    /// What each of the source's volumes read since the step before, from
    /// their counts (`seismic_io::accounting`): each volume's span, the
    /// step's attribution.
    fn delivered(&self, costs: &mut Costs) -> Vec<(seismic_io::Volume, seismic_io::Totals)> {
        self.routing
            .volumes
            .iter()
            .zip(&mut costs.looked)
            .map(|(&volume, looked)| {
                let now = seismic_io::accounting::totals(volume);
                let span = now.since(looked);
                *looked = now;
                (volume, span)
            })
            .collect()
    }

    /// What a read ahead is priced by now ([`ReadPrice`]): what a miss
    /// costs over the measured passes' window and the drive's line, read
    /// once for a pass over the interests.
    pub(super) fn price(&self) -> ReadPrice {
        #[cfg(test)]
        if let Some(admission) = self.test_admission.lock().expect("test admission").clone() {
            return ReadPrice {
                admission,
                even: *self.even.lock().expect("the admitted break-even"),
            };
        }
        let line = self.line();
        let mut recorded = self.lock();
        let costs = &mut recorded.costs;
        ReadPrice {
            admission: costs
                .passes
                .read_admission(line)
                .with_host_memory_secs_per_byte(costs.host_memory_secs_per_byte),
            #[cfg(test)]
            even: *self.even.lock().expect("the admitted break-even"),
        }
    }

    #[cfg(test)]
    pub(super) fn set_test_admission(&self, admission: Option<magnitude_cost_model::ReadAdmission>) {
        if admission.is_some() {
            *self.even.lock().expect("the admitted break-even") = None;
        }
        *self.test_admission.lock().expect("test admission") = admission;
    }

    /// Admit reads ahead at break-even `even` in place of the measured one:
    /// a harness's steps compute nothing and park on every miss, so the one
    /// measured prices the reads of a read-bound load; their mechanics are
    /// tested at a break-even of their own.
    #[cfg(test)]
    pub(super) fn admit_at(&self, even: f64) {
        *self.even.lock().expect("the admitted break-even") = Some(even);
    }

    /// Count a read ahead of `bytes` of `expert` of `layer`, issued for
    /// the interest of `source` that led its expert: an ahead row's counts
    /// among the front rows' ([`FrontSkips`]), and its bytes as issued for its
    /// source's class ([`AheadUse`]).
    pub(super) fn read_ahead(&self, source: Source, _step: Step, _staged: (usize, usize), _from: usize, bytes: u64) {
        let mut recorded = self.lock();
        let costs = &mut recorded.costs;
        costs.spent.issue(source, bytes);
        match source {
            Source::Ahead(_) => {
                costs.front.reads += 1;
            }
            Source::Token | Source::CrossPass => {}
            Source::Exact => unreachable!("no read ahead is an exact request's"),
        }
    }

    /// What the interest ledger learned the reads ahead's bytes were spent
    /// on (`interest::Spent`): counted by their class, and each an exact
    /// row used into the next pass's drive time ([`Pass::drive`]).
    pub(super) fn spent(&self, spent: &[Spent]) {
        let mut recorded = self.lock();
        let costs = &mut recorded.costs;
        for &spent in spent {
            costs.spent.spend(spent);
            if let Spent::Used { bytes, .. } = spent {
                costs.used_ahead.0 += 1;
                costs.used_ahead.1 += bytes;
            }
        }
    }

    /// The verdicts judged front rows' guesses (`interest::Judged`): into
    /// the front rows' record by kind and by depth; and verify passes'
    /// acceptable rows' (`interest::Accepted`), into the record by depth.
    /// The stand rates decisions read are their one owner's
    /// (`interest::Stands`), which the ledger counts as it judges.
    pub(super) fn judged(&self, judged: &[Judged], accepted: &[Accepted]) {
        if let Some(routes) = &self.routes {
            routes.judged(judged);
        }
        let mut fallen = BTreeMap::<Step, usize>::new();
        {
            let front = &mut self.lock().costs.front;
            for judged in judged {
                if let Some(stood) = judged.stood {
                    let depth = usize::from(judged.depth);
                    front.judged[judged.kind.index()] += 1;
                    front.stood[judged.kind.index()] += u64::from(stood);
                    front.judged_at[depth - 1] += 1;
                    front.stood_at[depth - 1] += u64::from(stood);
                    if !stood && (1..DEPTHS).contains(&depth) {
                        fallen
                            .entry(judged.step)
                            .and_modify(|first| *first = (*first).min(depth))
                            .or_insert(depth);
                    }
                }
            }
            for accepted in accepted.iter().filter(|accepted| usize::from(accepted.depth) <= FRONT_DEPTHS) {
                let depth = usize::from(accepted.depth) - 1;
                front.acceptable_at[depth] += 1;
                front.accepted_at[depth] += u64::from(accepted.stood);
            }
        }
        if !fallen.is_empty() {
            let mut reuse = crate::experts::reuse::Reuse::of(&self.ranking);
            for (step, first_fall) in fallen {
                reuse.fell_all(step, first_fall);
            }
        }
    }

    /// Link-path admission pricer (`PathKind::Link`) over the measured passes.
    pub(super) fn link_admission(&self, link_line: Option<magnitude_cost_model::ReadLine>) -> magnitude_cost_model::PathAdmission {
        self.lock().costs.passes.link_admission(link_line)
    }

    /// The promotions' copies completed: `records` records whose copies
    /// held the link `link` seconds, which the next decode pass counts.
    pub(super) fn moved(&self, link: f64, records: usize) {
        let moved = &mut self.lock().costs.moved;
        moved.0 += link;
        moved.1 += records as f64;
    }

    /// Opportunistic link staging transfers completed: `records` records whose
    /// DMA copies held the link `link` seconds, tracked separately from
    /// permanent `moved` so `POLICY_LINK_BUSY_NS` and promotion earning are
    /// never polluted.
    pub(super) fn staged_link(&self, link: f64, records: usize) {
        let staged = &mut self.lock().costs.staged_link;
        staged.0 += link;
        staged.1 += records as f64;
    }

    /// The shares of the decode's time a promotion's copy runs beside, as
    /// the measured passes say ([`Passes::beside`]).
    pub(super) fn beside(&self) -> crate::assessment::Beside {
        self.lock().costs.passes.beside()
    }

    /// The passes' mean terms, the drive's seconds a read, and exposed
    /// synchronous demand stall per miss, as the measured passes say
    /// ([`Passes::terms`]).
    pub(super) fn terms(&self) -> Option<(magnitude_cost_model::Terms, f64, f64)> {
        self.lock().costs.passes.terms()
    }

    /// Enable shadow logging and wake `expert-shadows` (idempotent).
    pub(super) fn enable_shadows(&self) {
        if !self.shadows_needed.swap(true, Ordering::AcqRel) {
            crate::experts::reuse::Reuse::of(&self.ranking).enable_shadows();
            self.shadow_events.notify();
        }
    }

    /// What the regime is decided on, as the measured passes say
    /// ([`Passes::measured`]), beside the ranking's misses at each depth of
    /// foresight as its shadows last read them ([`Self::shadow`]), and the
    /// guesses' stand rates as their one owner holds them; none before a
    /// decode pass is timed.
    pub(super) fn measured(&self) -> Option<Measured> {
        self.enable_shadows();
        let current_regime = self.horizon.lock().regime_epoch();
        let (gaps, live_front_delta) = {
            let state = self.shadow_state.lock().expect("watcher telemetry shadow state");
            (state.gaps, state.front_delta)
        };
        // If live execution in the current physical regime beats the shadow
        // (`Δ = U_real − U_shadow < 0`), carry that negative baseline offset
        // onto unmeasured depths' shadow bounds so they are compared
        // apples-to-apples against executing depths rather than penalized by
        // `|Δ|` and locked out of exploration.
        let min_negative_delta = (0..2usize)
            .flat_map(|form| (0..DEPTHS).map(move |depth| (form, depth)))
            .filter_map(|(form, depth)| {
                let gap = gaps[form][depth]?;
                match gap.delta {
                    crate::experts::reuse::Delta::Measured { regime, delta, .. } if regime == current_regime => Some(delta),
                    _ => None,
                }
            })
            .fold(0.0_f64, f64::min);
        // Every front depth is calibrated by the single shared live front
        // baseline `Δ_front` in the current regime (mirroring `Δ_verify`
        // below) so single-step `n = 1` noise at `depth >= 1` can never freeze
        // out `Front(0)` with a hallucinated miss advantage.
        let shared_front_offset = match live_front_delta {
            Some((regime, delta)) if regime == current_regime => delta,
            _ => min_negative_delta,
        };
        let front = std::array::from_fn(|depth| {
            gaps[0][depth].map(|gap| {
                let misses = (gap.shadow + shared_front_offset).max(0.0);
                match gap.delta {
                    crate::experts::reuse::Delta::Measured { regime, .. } if regime == current_regime => {
                        magnitude_cost_model::Needed::Executed(misses)
                    }
                    _ => magnitude_cost_model::Needed::Shadow(misses),
                }
            })
        });
        // Every verify depth is priced via `Needed::Shadow(u_row)` calibrated
        // by the single shared live verify baseline `Δ_verify` in the current
        // regime (falling back to `min_negative_delta` before the first verify
        // pass in this regime). `Regime::verify_pass_and_emitted` then applies
        // `shadow_verify_misses(u_row, k)` + live `Stands` analytically, so no
        // verify depth can freeze out others via single-step route variance.
        let verify = std::array::from_fn(|depth| {
            gaps[1][depth].map(|gap| {
                let offset = match gap.delta {
                    crate::experts::reuse::Delta::Measured { regime, delta, .. } if regime == current_regime => delta,
                    _ => min_negative_delta,
                };
                magnitude_cost_model::Needed::Shadow((gap.shadow + offset).max(0.0))
            })
        });
        let needed = [front, verify];
        let measured = self.lock().costs.passes.measured(self.routing.experts.len(), needed, &self.stands);
        if measured.is_some() && gaps[0].iter().any(Option::is_some) {
            tracing::debug!(
                "expert shadow gaps: {}",
                gaps[0]
                    .iter()
                    .enumerate()
                    .filter_map(|(depth, gap)| gap.map(|gap| format!("d{depth}={gap}")))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
        measured
    }

    /// Formatted §8 A1 `history` vs `far` per-decile summary across streamed
    /// layers; none where no decile has observations.
    pub(super) fn far_deciles_line(&self) -> Option<String> {
        let deciles = crate::experts::reuse::Reuse::of(&self.ranking).far_deciles();
        if deciles.iter().all(|&(h, f)| h.is_none() && f.is_none()) {
            return None;
        }
        let fmt = |stat: Option<(f64, f64)>| match stat {
            Some((rate, se)) => format!("{rate:.4}±{se:.4}"),
            None => "-".to_owned(),
        };
        let parts: Vec<String> = deciles
            .iter()
            .enumerate()
            .map(|(d, &(h, f))| format!("d{d}=({} vs {})", fmt(h), fmt(f)))
            .collect();
        Some(format!("A1 history vs far: {}", parts.join(" ")))
    }

    /// The ranking's shadows read what it logged for them
    /// (`Shadows::read_log_while`) and drain any executed-step observations
    /// queued by `magnitude-main`, publishing the updated shadow gaps snapshot
    /// into `shadow_state` so neither `magnitude-main` nor `expert-residency`
    /// ever blocks on `self.shadows`. No-op until a caller asks for regime
    /// pricing (`measured`).
    #[cfg(test)]
    pub(super) fn shadow(&self) {
        self.shadow_while(|| true);
    }

    /// Cooperative version of [`Self::shadow`] for the dedicated
    /// `expert-shadows` thread: stops between shadow steps when `keep_going()`
    /// returns false so watcher teardown never waits on a shadow backlog.
    pub(super) fn shadow_while(&self, keep_going: impl Fn() -> bool) {
        if !self.shadows_needed.load(Ordering::Acquire) || !keep_going() {
            return;
        }
        let reentries = {
            let mut guard = self.shadows.lock().expect("watcher telemetry shadows");
            let fed = {
                let mut reuse = crate::experts::reuse::Reuse::of(&self.ranking);
                if guard.is_none() {
                    *guard = Some(reuse.build_shadows());
                }
                reuse.take_shadowed()
            };
            let (executed, target_verify_epoch) = {
                let mut state = self.shadow_state.lock().expect("watcher telemetry shadow state");
                (
                    std::mem::take(&mut state.pending_executed),
                    state.verify_delta_epoch,
                )
            };
            let need_reset = guard
                .as_ref()
                .is_some_and(|shadows| shadows.verify_delta_epoch() < target_verify_epoch);
            if fed.is_empty() && executed.is_empty() && !need_reset {
                return;
            }
            let shadows = guard.as_mut().expect("shadows initialized");
            shadows.read_log_while(fed, &keep_going);
            if !keep_going() {
                return;
            }
            if shadows.verify_delta_epoch() < target_verify_epoch {
                shadows.reset_verify_delta(target_verify_epoch);
            }
            let (regime, epoch, now) = {
                let times = self.horizon.lock();
                (times.regime_epoch(), times.bank_epoch(), times.clock.through_latest())
            };
            for ev in executed {
                if ev.verifies && ev.verify_delta_epoch < shadows.verify_delta_epoch() {
                    continue;
                }
                shadows.executed(ev.verifies, ev.depth, ev.real, regime, epoch, now);
            }
            let reentries = shadows.take_reentries();
            let mut gaps = shadows.gaps(regime, epoch, now);
            let front_delta = shadows.live_front_delta(regime, epoch).map(|delta| (regime, delta));
            let mut state = self.shadow_state.lock().expect("watcher telemetry shadow state");
            if state.verify_delta_epoch != target_verify_epoch {
                for gap in gaps[1].iter_mut().flatten() {
                    gap.delta = crate::experts::reuse::Delta::Unmeasured;
                }
            }
            state.gaps = gaps;
            state.front_delta = front_delta;
            reentries
        };
        for reentry in reentries {
            tracing::info!("{reentry}");
        }
    }

    /// Count what a scratch request at `point` of the group whose last step
    /// is `last` took into its group's cost: the union of the requests taken
    /// so far, its own hits, reads, conveyed, pulled and seeded experts and
    /// wait.
    /// The group's last step's request there ends its reads there: what
    /// they read is the size rule's ([`GroupFacts::terms`]). A layer's
    /// requests are taken in their steps' order, every step's front of a
    /// layer publishing before any back runs.
    pub(super) fn group(&self, point: Point, last: Step, took: GroupLayer) {
        let mut recorded = self.lock();
        let Recorded { costs, facts, .. } = &mut *recorded;
        let fact = &mut facts.layers[point.layer];
        let group = counted(costs, point.group, last);
        let layer = &mut group.cost.layers[point.layer];
        layer.union = took.union;
        layer.hits += took.hits;
        layer.conveyed += took.conveyed;
        layer.cold_bytes += took.conveyed * fact.bytes;
        layer.pulled += took.pulled;
        layer.tier_bytes += took.pulled * fact.resident.unwrap_or(0);
        layer.seeded += took.seeded;
        layer.parked += took.parked;
        if point.sequence == last {
            fact.read = Some(layer.conveyed);
            fact.pulled = Some(layer.pulled);
        }
    }

    /// `mark` came at `at` at layer `layer` of the group `group`, whose
    /// last step is `last` ([`LayerTimeline`]).
    pub(super) fn mark(&self, group: Step, last: Step, layer: usize, mark: Mark, at: Instant) {
        let mut recorded = self.lock();
        let counted = counted(&mut recorded.costs, group, last);
        let opened = *counted.opened.get_or_insert(at);
        counted.cost.layers[layer].timeline.mark(group, mark, at.saturating_duration_since(opened));
    }

    /// The scratch request at `served`'s point was served whole at its
    /// instant (none after a failed one: the device's time after it is no
    /// layer's compute).
    pub(super) fn served_whole(&self, served: Option<(Point, Instant, bool)>) {
        if let Some(group) = &mut self.lock().costs.group {
            group.acknowledged = served
                .filter(|(served, _, _)| served.group == group.cost.first)
                .map(|(point, at, last_window)| Acknowledged { point, at, last_window });
        }
    }

    /// A request of group `group` arrived at its round 0 at `started`: the
    /// device waited for nothing since the group's request before it in
    /// device order was served whole (its own reads come after), so that is
    /// the request's compute: its back, and the fronts at the next layer it
    /// carries, or its share of its merge set's (a set's pass and backs
    /// follow its last fill, the rest its fills' tails).
    pub(super) fn arrived(&self, group: Step, started: Instant) {
        let mut recorded = self.lock();
        let Recorded { costs, facts, .. } = &mut *recorded;
        if let Some(counted) = costs.group.as_mut().filter(|counted| counted.cost.first == group) {
            if let Some(Acknowledged { point, at, last_window }) = counted.acknowledged.take() {
                compute(&mut counted.cost, facts, point, started.saturating_duration_since(at), last_window);
            }
        }
    }

    /// Publish the experts each layer holds, `held`, to the size rule, and
    /// those its host records hold alone.
    pub(super) fn publish_held(&self, held: &[usize], alone: &[usize]) {
        let mut recorded = self.lock();
        let layers = &mut recorded.facts.layers;
        assert_eq!(held.len(), layers.len(), "held length must match streamed layers");
        assert_eq!(alone.len(), layers.len(), "alone length must match streamed layers");
        for ((layer, &held), &alone) in layers.iter_mut().zip(held).zip(alone) {
            layer.held = held;
            layer.alone = alone;
        }
    }

    /// Per layer, the experts its bank holds and those its host records hold
    /// alone, as last published together.
    pub(super) fn holdings(&self) -> (Vec<usize>, Vec<usize>) {
        let recorded = self.lock();
        recorded.facts.layers.iter().map(|layer| (layer.held, layer.alone)).unzip()
    }
}

/// The count of group `first`, whose last step is `last`: a newer group's
/// count replaces an older one's.
fn counted(costs: &mut Costs, first: Step, last: Step) -> &mut Counted {
    if costs.group.as_ref().is_none_or(|group| group.cost.first != first) {
        costs.group = Some(Counted {
            cost: GroupCost {
                first,
                steps: last - first + 1,
                layers: vec![GroupLayer::default(); costs.layers.len()],
            },
            acknowledged: None,
            opened: None,
        });
    }
    costs.group.as_mut().expect("the group's count, just made where it was another's")
}

/// Count `interval`, the device's time from the request at `served`,
/// `group`'s, being served whole to the next round 0, or the group's last
/// step's to its completion, into `served`'s compute at its layer
/// ([`GroupLayer::compute`]), and publish the layer's step there to the
/// size and merge-set rules (`facts`).
fn compute(group: &mut GroupCost, facts: &mut GroupFacts, served: Point, interval: Duration, last_window: bool) {
    let steps = u32::try_from(group.steps).expect("a group's steps");
    let layer = &mut group.layers[served.layer];
    layer.compute += interval;
    if last_window {
        layer.computed += 1;
    }
    let step = layer.compute_of(steps).map(|compute| compute / steps);
    facts.layers[served.layer].compute = step;
}

/// A sampled block's point of its layer's block line: its hits, link
/// misses and sited misses (`sited`: the CPU site's experts and their rows)
/// as experts of one row, against its device `seconds` less what their rows
/// past each one's first take at the step's `lines` (the resident line a
/// hit's, the link line a link miss's, the CPU's row cost a sited one's,
/// as `SiteRequests` takes it). Which misses the site served is known by
/// their count and rows alone, so those are taken off the misses' rows
/// along the link line at their mean rows.
fn block_point(lines: &ExpertLines, read: &ReadRows, sited: (u64, u64), seconds: f64) -> ([f64; 4], f64) {
    let (cpu, cpu_rows) = sited;
    let past = |line: &magnitude_cost_model::PassLine, rows: &[u64]| rows.iter().map(|&rows| ExpertLines::rows_past_first(line, rows as f64)).sum::<f64>();
    let links = (read.misses.len() as u64).checked_sub(cpu).expect("the CPU site serves only misses");
    let sited_link = match cpu {
        0 => 0.,
        _ => cpu as f64 * ExpertLines::rows_past_first(&lines.gpu.link, cpu_rows as f64 / cpu as f64),
    };
    let sited_rows = cpu_rows.checked_sub(cpu).expect("every expert a request serves names a row");
    let sited_cpu = lines.host.cpu.map_or(0., |site| site.expert.row.bound().get() * 1e-9) * sited_rows as f64;
    let rows = past(&lines.gpu.resident, &read.hits) + past(&lines.gpu.link, &read.misses) - sited_link + sited_cpu;
    ([1., read.hits.len() as f64, links as f64, cpu as f64], seconds - rows)
}

/// Layer `layer`'s CPU site served `cpu` of step `sequence`'s misses, of
/// which its routing record resolved `tiered` to tier records and `absent`
/// to the file (landed into the tier during the step): the site serves
/// only misses, so more is an invariant violation.
fn served_within(cpu: u64, tiered: u64, absent: u64, layer: usize, sequence: Step) {
    assert!(
        cpu <= tiered + absent,
        "layer {layer}'s site served {cpu} of step {sequence}'s {tiered} tier and {absent} file misses"
    );
}

/// A completed target decode step's routing at every layer, `routed`, is fed
/// with its pre-captured target token-clock stamp `clock` and its rows' keys
/// `keys` where its launch wrote them; while its load records it, counted with
/// its launch. Speculative verify passes hold in `feed.pending_verify` until
/// their verdict arrives so rejected draft rows past `accepted` never enter
/// `History` or `Calibration`.
fn feed_target_decode(
    feed: &mut Feed,
    sequence: Step,
    routed: Vec<RoutedRead>,
    row_experts: &[Vec<(u8, u16)>],
    decoded: Decoded,
    keys: Option<std::sync::Arc<StepKeys>>,
    clock: crate::experts::horizon::Tokens,
) {
    let Decoded { recording, launch, group, .. } = decoded;
    // A recorded decode step runs its launch (`ExpertStep::decoding`). Its
    // reads are its exact rows' (a front row's are the next step's), so it
    // counts those rows: every decode launch has one.
    let counted = recording.map(|Recording| {
        let launch = launch.expect("a recorded decode step has its launch");
        let rows = launch.rows as u64 - u64::from(launch.front().count_ones());
        assert!(rows > 0, "a decode launch has an exact row");
        CountedLaunch { rows, tokens: launch.tokens }
    });
    if let (Some(launch), Some(keys)) = (launch.filter(|l| l.verifies()), keys.as_ref()) {
        let row_requests = launch.placed().iter().map(|&(req, _)| req).collect();
        feed.pending_verify = Some(PendingVerifyFeed {
            sequence,
            group,
            row_requests,
            row_experts: row_experts.to_vec(),
            keys: std::sync::Arc::clone(keys),
            counted,
            clock,
        });
        feed.flush_verify();
        return;
    }
    feed.pending
        .extend(routed.into_iter().map(|read| (group, read, Fed::TargetDecode { counted, keys: keys.clone(), clock })));
}

/// A completed banked draft decode step's routing at every layer, `routed`,
/// enters the shared `Reuse` ranking/accounting path without a target token
/// clock stamp or shadow feed.
fn feed_draft_decode(
    feed: &mut Feed,
    routed: Vec<RoutedRead>,
    group: Step,
    keys: Option<std::sync::Arc<StepKeys>>,
) {
    feed.pending
        .extend(routed.into_iter().map(|read| (group, read, Fed::DraftDecode { keys: keys.clone() })));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass's misses beside a host tier hold each resource as the lines
    /// price them: of a layer's three misses (two the tier's, one the
    /// file's, landed), the CPU site served one in 50 µs and the link read
    /// two in place at 86 µs, beside 0.5 ms of moves of four records; host
    /// memory read the three, landed the one and read the four moved, at
    /// 38 µs a record; and the cost function prices only the two host-tier
    /// misses (the file miss is already in `Pass::parked`), holding the layer
    /// 44 µs past its 40 µs of hits (the CPU's two end at 84 µs). A layer that
    /// missed nothing, and one without a host tier (unified memory), hold
    /// nothing.
    #[test]
    fn a_pass_holds_each_resource_its_misses_cross() {
        let tiered = ExpertLines::reference(ExpertLines::REFERENCE_RECORD);
        let unified = ExpertLines { host: magnitude_cost_model::HostLines { cpu: None, memory: None, ..tiered.host }, ..tiered };
        let routed = |layer: usize, experts: usize| RoutedRead { sequence: 0, layer, experts: (0..experts).collect(), choices: experts as u64 };
        let service = PassService::of(
            &[tiered, tiered, unified],
            &[routed(0, 10), routed(1, 8), routed(2, 8)],
            &[vec![3, 4], Vec::new(), vec![1]],
            &[1, 0, 2],
            &[(1, Duration::from_micros(50)), (0, Duration::ZERO), (0, Duration::ZERO)],
            (0.5e-3, 4.),
            0.,
            0.,
        );
        let close = |actual: f64, expected: f64| assert!((actual - expected).abs() < 1e-12, "{actual} ≠ {expected}: {service:?}");
        close(service.link, 0.5e-3 + 2. * 86e-6);
        close(service.cpu, 50e-6);
        close(service.memory, (3. + 1.) * 38e-6 + 4. * 38e-6 * 2. / 3.);
        // Under shared HostRam contention (`memory = 38 µs`, `link = 86 µs`),
        // `effective_cpu()` throttles CPU to `t_spare ≈ 68.1 µs`, so 2 misses
        // split 1 on GPU link (`30 + 86 = 116 µs`) + 1 on CPU (`4 + 68.1 = 72.1 µs`),
        // exposing `116 - 30 = 86 µs`.
        close(service.served, 86e-6);

        // Hidden Drive prefetch landings and LinkMover staged records also
        // consume shared HostMemory bandwidth.
        let with_ahead = PassService::of(
            &[tiered, tiered, unified],
            &[routed(0, 10), routed(1, 8), routed(2, 8)],
            &[vec![3, 4], Vec::new(), vec![1]],
            &[1, 0, 2],
            &[(1, Duration::from_micros(50)), (0, Duration::ZERO), (0, Duration::ZERO)],
            (0.5e-3, 4.),
            3.,
            2.,
        );
        close(with_ahead.memory, (3. + 1.) * 38e-6 + (4. + 3. + 2.) * 38e-6 * 2. / 3.);
    }

    /// A candidate the route chose is a miss a hint of it saves wherever a
    /// landing put it, its hint read or not; one a bank record no landing
    /// writes served is not. On unified memory every record the route names
    /// (a source `>= 0`) is one misses land into, so a hint that landed
    /// before its route counts.
    #[test]
    fn a_chosen_candidate_counts_wherever_a_landing_put_it() {
        use crate::planning::Placer;
        assert!(saves(Use::of(-1, Placer::Bank)) && saves(Use::of(-1, Placer::Tier)), "absent: the file's");
        assert!(saves(Use::of(7, Placer::Bank)), "unified: the one store, landed");
        assert!(saves(Use::of(-2 - 7, Placer::Tier)), "a host tier record, landed");
        assert!(!saves(Use::of(7, Placer::Tier)), "a discrete bank record no landing writes");
    }

    /// A site's line is its requests' time less their rows past each
    /// expert's first at the row cost: requests of 5 µs and 40 µs an expert,
    /// some experts of several rows at 2 µs a row, fit 5 and 40 alone,
    /// whatever the job measured; none before a request.
    #[test]
    fn a_site_line_leaves_out_the_rows_its_row_cost_prices() {
        let job = job_site(1e-6, 3e-6);
        let regime = crate::experts::horizon::RegimeEpoch::ZERO;
        let mut requests = SiteRequests::default();
        assert_eq!(requests.line(regime, 0, job), None);
        requests.observe(regime, 0, 2, 2, 85e-6, 2e-6);
        requests.observe(regime, 0, 4, 8, 165e-6 + 4. * 2e-6, 2e-6);
        requests.observe(regime, 0, 3, 5, 125e-6 + 2. * 2e-6, 2e-6);
        let [fixed, expert] = requests.line(regime, 0, job).unwrap();
        assert!((fixed - 5e-6).abs() < 1e-12 && (expert - 40e-6).abs() < 1e-12, "{fixed} {expert}");
    }

    /// Requests of one expert each tell only what such a request takes: the
    /// line prices it at exactly that (370 µs), however far the job's idle
    /// handshake and expert (4 and 40 µs) fall short of it, which settle
    /// only how it splits between its terms.
    #[test]
    fn a_site_of_one_expert_requests_is_priced_at_what_they_take() {
        let job = job_site(4e-6, 40e-6);
        let regime = crate::experts::horizon::RegimeEpoch::ZERO;
        let mut requests = SiteRequests::default();
        for seconds in [360e-6, 380e-6] {
            requests.observe(regime, 0, 1, 1, seconds, 1e-6);
        }
        let [fixed, expert] = requests.line(regime, 0, job).unwrap();
        assert!((fixed + expert - 370e-6).abs() < 1e-12, "{fixed} {expert}");
        assert!(fixed > 0. && expert > 0., "{fixed} {expert}");
    }

    /// Warmup contention that temporarily pushes `SiteRequests` above the
    /// link line must never permanently lock CPU-site out: advancing either
    /// `RegimeEpoch` (residency/tier change) or letting one full unobserved
    /// `bank_epoch` turnover elapse expires the stale fit back to `None`
    /// (the load's measured job `CpuLines`), allowing clean post-warmup
    /// observations to re-establish the true CPU line.
    #[test]
    fn warmup_contention_cannot_permanently_lock_out_cpu_site() {
        let job = job_site(4e-6, 40e-6);
        let r0 = crate::experts::horizon::RegimeEpoch::ZERO;
        let r1 = r0.next();

        // Path A: regime turnover clears warmup poisoning immediately.
        let mut by_regime = SiteRequests::default();
        by_regime.observe(r0, 0, 1, 1, 500e-6, 1e-6);
        let [fixed, expert] = by_regime.line(r0, 0, job).unwrap();
        assert!((fixed + expert - 500e-6).abs() < 1e-12, "poisoned in r0: {fixed} {expert}");
        assert_eq!(by_regime.line(r1, 0, job), None, "regime turnover must clear stale warmup fit");
        by_regime.observe(r1, 0, 1, 1, 44e-6, 1e-6);
        let [fixed, expert] = by_regime.line(r1, 0, job).unwrap();
        assert!((fixed + expert - 44e-6).abs() < 1e-12, "clean fit in r1: {fixed} {expert}");

        // Path B: within the same regime, an unobserved bank-epoch turnover
        // expires the poisoned warmup sample so CPU-site is re-probed.
        let mut by_epoch = SiteRequests::default();
        by_epoch.observe(r0, 0, 1, 1, 500e-6, 1e-6);
        // Epoch 1 still holds epoch 0 as `previous`.
        assert!(by_epoch.line(r0, 1, job).is_some());
        // No CPU requests ran in epoch 1 (locked out). Advancing to epoch 2
        // rolls the empty epoch 1 into `previous`, expiring the stale fit.
        assert_eq!(by_epoch.line(r0, 2, job), None, "unobserved turnover epoch must expire stale fit");
        // Clean post-warmup observations in epoch 2 restore the fast CPU line.
        by_epoch.observe(r0, 2, 1, 1, 44e-6, 1e-6);
        let [fixed, expert] = by_epoch.line(r0, 2, job).unwrap();
        assert!((fixed + expert - 44e-6).abs() < 1e-12, "clean fit in epoch 2: {fixed} {expert}");
    }

    /// The job's site line of a `handshake` and an `expert` of one row, in
    /// seconds.
    fn job_site(handshake: f64, expert: f64) -> magnitude_cost_model::CpuLines {
        let ns = |seconds: f64| magnitude_cost_model::Nanoseconds::try_from((seconds * 1e9).round() as u32).unwrap();
        magnitude_cost_model::CpuLines {
            expert: magnitude_cost_model::RowLine { one: ns(expert), row: magnitude_cost_model::RowCost::Measured(ns(1e-6)) },
            handshake: ns(handshake),
        }
    }

    /// A pass's time runs from the later of its begin and the step before's
    /// end: a gap between passes (a tool call's) is no pass's time.
    #[test]
    fn a_pass_begun_after_an_idle_gap_counts_from_its_begin() {
        let begun = Instant::now();
        let previous = begun - std::time::Duration::from_secs(30);
        let seconds = step_seconds(Some(previous), begun, begun + std::time::Duration::from_millis(50));
        assert!((seconds - 0.05).abs() < 1e-6, "{seconds}");
    }

    /// A read ahead is admitted where its probability of use reaches the
    /// break-even of a read of its bytes on the drive's line
    /// (`magnitude_cost_model::ReadAdmission::break_even`), whatever named it, an exact row's
    /// hint or a front row's name: where the drive binds (68 ms of reads a
    /// 100 ms pass computing 35 ms, a miss stalling 0.96 ms), a 1 MB expert
    /// read in 1 ms is admitted from about 0.511, so a front hint at 0.15
    /// is not; beside a resident-bound pass the drive's slack admits it.
    /// Before the line is measured every read is admitted.
    #[test]
    fn a_read_ahead_is_admitted_at_its_measured_break_even() {
        let line = ReadLine::new(0.25e-3, 1e-9).expect("a line");
        let price = |pass: Pass, line: Option<ReadLine>| {
            let mut passes = Passes::new(Time::new(&[vec![1]], 8));
            passes.timed(pass);
            ReadPrice::priced(passes.read_admission(line))
        };
        let bound = price(
            Pass { rows: 1, depth: 0, seconds: 0.1, parked: 0.085, misses: 68., drive: 0.068, ..Pass::default() },
            Some(line),
        );
        // t_bw = 1.0 ms (for 1 MB), stall = 1.25 ms -> break_even(1.0ms, 0.0) = 1.0 / 1.25 = 0.80.
        assert!(bound.admits(0.81, 1_000_000) && !bound.admits(0.79, 1_000_000) && !bound.admits(0.15, 1_000_000));
        assert!(bound.admits(1., 1_000_000));
        let resident = price(
            Pass { rows: 1, depth: 0, seconds: 0.05, parked: 0.018, misses: 21., drive: 0.021, ..Pass::default() },
            Some(line),
        );
        assert!(resident.admits(0.15, 1_000_000), "an idle drive's read saves a stall at no cost");
        let unmeasured = price(
            Pass { rows: 1, depth: 0, seconds: 0.1, parked: 0.085, misses: 68., drive: 0.068, ..Pass::default() },
            None,
        );
        assert!(unmeasured.admits(0.01, 1_000_000), "no line: every read admitted");
    }

    /// A window's classes of reads ahead: bytes issued for a front row's
    /// route stand until their guess falls, cancelled bytes were never
    /// read, and the rest is used or unused.
    #[test]
    fn reads_ahead_are_classed_by_their_basis_and_guess() {
        let mut spent = AheadUse::default();
        let front = Source::Ahead(crate::experts::interest::Row { index: 0, front: Some(crate::GuessKind::Chained) });
        let token = Source::Token;
        spent.issue(front, 100);
        spent.issue(front, 40);
        spent.issue(token, 30);
        let start = spent;
        spent.issue(front, 50);
        spent.spend(Spent::Fell { basis: Basis::Front, bytes: 50 });
        spent.spend(Spent::Cancelled { basis: Basis::Front, depth: 1, verify: false, fell: true, bytes: 50 });
        spent.spend(Spent::Fell { basis: Basis::Front, bytes: 40 });
        spent.spend(Spent::Unused { basis: Basis::Front, depth: 1, verify: false, fell: true, bytes: 40 });
        spent.spend(Spent::Used { basis: Basis::Front, depth: 1, verify: false, fell: false, bytes: 100 });
        spent.spend(Spent::Used { basis: Basis::Token, depth: 0, verify: false, fell: false, bytes: 30 });
        let class = |use_: &AheadUse, name: &str| use_.classes().into_iter().find(|(named, _)| *named == name).map(|(_, class)| class).unwrap();
        assert_eq!(class(&spent, "front_stood"), ReadUse { read: 100, used: 100 });
        assert_eq!(class(&spent, "front_wrong"), ReadUse { read: 40, used: 0 });
        assert_eq!(class(&spent, "front_wrong").unused(), 40);
        // By depth: only the settled-unused 40-byte read counts as unused, at depth 1
        // (never negative across a window boundary, and 0 while pending).
        assert_eq!(spent.unused()[0][..2], [0., 1.]);
        assert_eq!(spent.since(&start).unused()[0][..2], [0., 1.]);
        assert_eq!(class(&spent, "token"), ReadUse { read: 30, used: 30 });
        // The window since `start`: 40 bytes issued before it fell within it.
        let window = spent.since(&start);
        assert_eq!(class(&window, "front_stood"), ReadUse { read: -40, used: 100 });
        assert_eq!(class(&window, "front_wrong"), ReadUse { read: 40, used: 0 });
    }

    /// A front read ahead issued on step `s` for `s + 1` is pending when step `s`
    /// completes: it reports 0 waste at step `s`, and only reports waste once
    /// step `s + 1` settles without using it.
    #[test]
    fn pending_front_read_ahead_reports_zero_waste_until_target_step_settles() {
        let mut spent = AheadUse::default();
        let front = Source::Ahead(crate::experts::interest::Row { index: 0, front: Some(crate::GuessKind::Chained) });
        // Step s: front row 1 issues two reads ahead for step s + 1.
        spent.issue(front, 100);
        spent.issue(front, 100);
        let at_s = spent;
        assert_eq!(at_s.unused()[0][1], 0., "pending reads for step s + 1 must report 0 waste at step s");
        // Step s + 1: one read is used, the other settles unused.
        spent.spend(Spent::Used { basis: Basis::Front, depth: 1, verify: false, fell: false, bytes: 100 });
        spent.spend(Spent::Unused { basis: Basis::Front, depth: 1, verify: false, fell: false, bytes: 100 });
        assert_eq!(spent.since(&at_s).unused()[0][1], 1., "only the read settled unused at step s + 1 counts as waste");
    }
}

#[cfg(test)]
mod served_tests {
    /// A resident load's first decode step: its routing record resolves one
    /// expert to the tier and seven absent, which land into the tier during
    /// the step; the site serves all eight. More than the step missed is an
    /// invariant violation.
    #[test]
    fn the_site_serves_a_steps_tier_and_landed_misses() {
        super::served_within(8, 1, 7, 0, 1);
    }

    #[test]
    #[should_panic(expected = "site served 9 of step 1's 1 tier and 7 file misses")]
    fn the_site_serving_more_than_the_step_missed_panics() {
        super::served_within(9, 1, 7, 0, 1);
    }

    #[test]
    fn drive_engagement_tracks_busy_fraction_bytes_and_hit_counters() {
        let engagement = super::DriveEngagement::default();
        assert!(engagement.summary_line().is_none(), "no activity before decode");
        engagement.on_decode_began(std::time::Instant::now());
        engagement.read_started();
        engagement.read_started();
        std::thread::sleep(std::time::Duration::from_millis(5));
        engagement.read_finished(1_410_000);
        engagement.read_finished(1_410_000);
        engagement.on_decode_ended(std::time::Instant::now());
        // Idle gap between requests must NOT dilute drive_busy_fraction.
        std::thread::sleep(std::time::Duration::from_millis(10));
        engagement.record_exposed(1_410_000);
        engagement.record_staged_hit(1_410_000, true);
        engagement.record_landed_hit(1_410_000, true);
        engagement.record_landed_hit(1_410_000, false);
        engagement.record_carryover_wasted();

        let snap = engagement.snapshot();
        assert!(snap.drive_busy_fraction > 0.70 && snap.drive_busy_fraction <= 1.0, "idle gap must not dilute busy fraction: {snap:?}");
        assert_eq!(snap.bytes_exposed, 1_410_000);
        assert_eq!(snap.bytes_hidden, 3 * 1_410_000);
        assert_eq!(snap.staged_hits, 1);
        assert_eq!(snap.landed_hits, 2);
        assert_eq!(snap.carryover_hits, 2);
        assert_eq!(snap.carryover_wasted, 1);
        let line = engagement.summary_line().expect("active summary line");
        assert!(line.contains("drive_busy_fraction="));
        assert!(line.contains("bytes_hidden=4230000"));
        assert!(line.contains("bytes_exposed=1410000"));
        assert!(line.contains("staged_hits=1"));
        assert!(line.contains("landed_hits=2"));
        assert!(line.contains("carryover_hits=2"));
        assert!(line.contains("carryover_wasted=1"));
    }

    #[test]
    fn drive_engagement_request_deltas_and_dma_counters() {
        let engagement = super::DriveEngagement::default();
        let residency = super::ResidencySnapshot {
            vram_slots: 63,
            host_slots: 286,
            total_experts: 384,
            vram_held: 2100,
            vram_capacity: 2200,
            vram_reserve: 0,
        };
        assert!(engagement.request_summary_line(0, 0, residency).is_none());

        // Request 1: drive prefetch + M7 DMA + growth refusal + CPU site jobs
        engagement.record_exposed(2_000_000);
        engagement.record_staged_hit(1_000_000, false);
        engagement.record_landed_hit(1_000_000, true);
        engagement.record_carryover_wasted();
        engagement.record_dma_call(false, 6, 8_400_000, 2);
        engagement.record_dma_call(true, 0, 0, 0);
        engagement.record_dma_host_wait(std::time::Duration::from_micros(1_250));
        engagement.record_growth_refusal();

        let line1 = engagement
            .request_summary_line(42, 126, residency)
            .expect("request 1 delta line");
        assert!(line1.contains("req_bytes_hidden=2000000"), "{line1}");
        assert!(line1.contains("req_bytes_exposed=2000000"), "{line1}");
        assert!(line1.contains("req_staged_hits=1"), "{line1}");
        assert!(line1.contains("req_landed_hits=1"), "{line1}");
        assert!(line1.contains("req_carryover_hits=1"), "{line1}");
        assert!(line1.contains("req_carryover_wasted=1"), "{line1}");
        assert!(line1.contains("req_dma_calls=2"), "{line1}");
        assert!(line1.contains("req_dma_skipped_zero_miss=1"), "{line1}");
        assert!(line1.contains("req_dma_experts=6"), "{line1}");
        assert!(line1.contains("req_dma_bytes=8400000"), "{line1}");
        assert!(line1.contains("req_dma_overflow=2"), "{line1}");
        assert!(line1.contains("req_dma_wait_ms=1.250"), "{line1}");
        assert!(line1.contains("req_growth_refusals=1"), "{line1}");
        assert!(line1.contains("req_cpu_site_jobs=42"), "{line1}");
        assert!(line1.contains("req_cpu_site_experts=126"), "{line1}");
        assert!(line1.contains("vram_slots=63 host_slots=286 total_experts=384 vram_held=2100/2200 vram_reserve=0"), "{line1}");

        // Second call with no new activity yields None (baseline advanced)
        assert!(engagement.request_summary_line(42, 126, residency).is_none());

        // Request 2: only new activity appears in delta (never cumulative from request 1)
        engagement.record_exposed(500_000);
        engagement.record_dma_call(false, 3, 4_200_000, 0);
        engagement.record_dma_host_wait(std::time::Duration::from_micros(500));
        let line2 = engagement
            .request_summary_line(50, 150, residency)
            .expect("request 2 delta line");
        assert!(line2.contains("req_bytes_hidden=0"), "{line2}");
        assert!(line2.contains("req_bytes_exposed=500000"), "{line2}");
        assert!(line2.contains("req_staged_hits=0"), "{line2}");
        assert!(line2.contains("req_landed_hits=0"), "{line2}");
        assert!(line2.contains("req_dma_calls=1"), "{line2}");
        assert!(line2.contains("req_dma_skipped_zero_miss=0"), "{line2}");
        assert!(line2.contains("req_dma_experts=3"), "{line2}");
        assert!(line2.contains("req_dma_bytes=4200000"), "{line2}");
        assert!(line2.contains("req_dma_overflow=0"), "{line2}");
        assert!(line2.contains("req_dma_wait_ms=0.500"), "{line2}");
        assert!(line2.contains("req_growth_refusals=0"), "{line2}");
        assert!(line2.contains("req_cpu_site_jobs=8"), "{line2}");
        assert!(line2.contains("req_cpu_site_experts=24"), "{line2}");

        // Cumulative snapshot still holds the sum of both requests
        let total = engagement.snapshot_with_site(50, 150);
        assert_eq!(total.bytes_exposed, 2_500_000);
        assert_eq!(total.dma_calls, 3);
        assert_eq!(total.dma_skipped_zero_miss, 1);
        assert_eq!(total.dma_experts_landed, 9);
        assert_eq!(total.dma_bytes_landed, 12_600_000);
        assert_eq!(total.dma_overflow_experts, 2);
        assert_eq!(total.dma_host_wait_ns, 1_750_000);
        assert_eq!(total.growth_refusals, 1);
        assert_eq!(total.cpu_site_jobs, 50);
        assert_eq!(total.cpu_site_experts, 150);
    }

    #[test]
    fn route_stats_computes_r_of_m_h_l_of_k_and_water_filling_optimality() {
        use super::{ResidencySnapshot, RouteStats, RoutedRead};
        // Two layers of 128 experts each.
        // Layer 0 (skewed): always routes the exact same 2 experts [0, 1] ->
        //   R_0(M) = 2 for all M, H_0(2) = 1.0, H_0(8) = 1.0.
        // Layer 1 (flat): routes 2 distinct experts every step [2*t % 128, (2*t+1) % 128] ->
        //   R_1(M) = 2*M for M <= 12, H_1(k) = min(k, 24) / 24 over 12 steps.
        let mut stats = RouteStats::new(&[128, 128]);
        let residency = ResidencySnapshot { vram_slots: 1, host_slots: 1, total_experts: 128, ..Default::default() };
        assert!(stats.take_summary_line(residency).is_none(), "empty stats emits nothing");

        for step in 0..12usize {
            let routed = vec![
                RoutedRead { sequence: step as u64 + 1, layer: 0, experts: vec![0, 1], choices: 2 },
                RoutedRead { sequence: step as u64 + 1, layer: 1, experts: vec![step * 2, step * 2 + 1], choices: 2 },
            ];
            stats.record_step(&routed, None);
        }
        let line = stats.take_summary_line(residency).expect("12 tokens recorded");
        // Verify single-line JSON structure and exact values:
        // Mean R(M) across layer 0 (const 2) and layer 1 (2*M):
        //   M=1: (2 + 2)/2 = 2.000, ratio = 2.000
        //   M=2: (2 + 4)/2 = 3.000, ratio = 1.500
        //   M=4: (2 + 8)/2 = 5.000, ratio = 1.250
        //   M=6: (2 + 12)/2 = 7.000, ratio = 1.167
        //   M=8: (2 + 16)/2 = 9.000, ratio = 1.125
        //   M=12: (2 + 24)/2 = 13.000, ratio = 1.083
        assert!(!line.contains('\n'), "must be single-line: {line}");
        assert!(line.contains("\"tokens\":12,\"layers\":2,\"vram_slots\":1,\"host_slots\":1"), "{line}");
        assert!(line.contains("\"1\":[2.000,2.000]"), "{line}");
        assert!(line.contains("\"2\":[3.000,1.500]"), "{line}");
        assert!(line.contains("\"4\":[5.000,1.250]"), "{line}");
        assert!(line.contains("\"6\":[7.000,1.167]"), "{line}");
        assert!(line.contains("\"8\":[9.000,1.125]"), "{line}");
        assert!(line.contains("\"12\":[13.000,1.083]"), "{line}");
        // At vram_slots = 1/layer (total 2 slots across 2 layers, 48 total picks):
        //   Uniform (1 slot each): layer 0 gets 12 hits, layer 1 gets 1 hit -> 13/48 = 0.2708
        //   Optimal water-filling (2 slots to layer 0): 24/48 = 0.5000!
        assert!(
            line.contains("\"H_vram\":{\"uniform\":0.2708,\"optimal\":0.5000}"),
            "expected exact uniform vs optimal water-filling VRAM hit rates: {line}"
        );
        // At mem_slots = 2/layer (total 4 slots across 2 layers):
        //   Uniform (2 slots each): layer 0 gets 24 hits, layer 1 gets 2 hits -> 26/48 = 0.5417
        //   Optimal (2 slots to layer 0, 2 to layer 1): 26/48 = 0.5417
        assert!(line.contains("\"H_mem\":{\"uniform\":0.5417,\"optimal\":0.5417}"), "{line}");
        // Per-layer H_l(k) at k = [8, 16, 32, 64, 128]:
        //   Layer 0: [1.000,1.000,1.000,1.000,1.000]
        //   Layer 1 (24 distinct experts each picked once): [8/24=0.333, 16/24=0.667, 1.000, 1.000, 1.000]
        assert!(
            line.contains("\"H_layers\":[[1.000,1.000,1.000,1.000,1.000],[0.333,0.667,1.000,1.000,1.000]]"),
            "{line}"
        );
        // Reset after dump:
        assert!(stats.take_summary_line(residency).is_none(), "stats must reset after request dump");
    }

    #[test]
    fn drive_busy_fraction_is_none_before_decode_bursts_and_some_after() {
        let engagement = super::DriveEngagement::default();
        assert!(engagement.drive_busy_fraction().is_none());
        let t0 = std::time::Instant::now();
        engagement.on_decode_began(t0);
        engagement.on_decode_ended(t0 + std::time::Duration::from_millis(10));
        assert_eq!(engagement.drive_busy_fraction(), Some(0.0));
    }

    #[test]
    fn c_layer_tail_measures_demand_idle_gap_even_when_speculative_reads_overlap() {
        let engagement = super::DriveEngagement::default();
        assert_eq!(engagement.c_layer_tail(), 0.0);
        let t0 = std::time::Instant::now();
        engagement.on_decode_began(t0);
        // Layer L demand read starts and finishes.
        engagement.demand_read_started();
        engagement.demand_read_finished(1_000_000);
        assert_eq!(engagement.active_reads(), 0);
        // Speculative ahead read runs during the inter-layer compute gap.
        engagement.read_started();
        assert_eq!(engagement.active_reads(), 1);
        // Layer L+1 FILE_REQUEST arrives 2 ms after layer L demand finished.
        engagement.on_layer_request(std::time::Instant::now() + std::time::Duration::from_millis(2));
        engagement.read_finished(1_000_000);
        let tail = engagement.c_layer_tail();
        assert!((1.5e-3..=5.0e-3).contains(&tail), "expected ~2 ms inter-layer tail despite overlapping ahead read, got {tail}");
        engagement.on_decode_ended(std::time::Instant::now());
    }

    #[test]
    fn c_layer_tail_scales_bound_with_model_compute_and_resets_on_regime_epoch() {
        let engagement = super::DriveEngagement::default();
        // Slow GPU / large model: 80 ms/layer -> outlier bound is 4 * 80 ms = 320 ms.
        // Old hardcoded 50 ms clamp would drop every valid 80 ms sample.
        engagement.set_layer_compute_bound(0.080);
        let t0 = std::time::Instant::now();
        engagement.on_decode_began(t0);
        engagement.demand_read_started();
        engagement.demand_read_finished(1_000_000);
        engagement.on_layer_request(std::time::Instant::now() + std::time::Duration::from_millis(80));
        let tail = engagement.c_layer_tail();
        assert!(
            (0.075..=0.095).contains(&tail),
            "80 ms layer tail must be accepted under 320 ms model-derived bound, got {tail}"
        );

        // Scheduler pause (500 ms > 320 ms bound) must be rejected without poisoning the window.
        engagement.demand_read_started();
        engagement.demand_read_finished(1_000_000);
        engagement.on_layer_request(std::time::Instant::now() + std::time::Duration::from_millis(500));
        let tail_after_pause = engagement.c_layer_tail();
        assert!(
            (tail_after_pause - tail).abs() < 1e-9,
            "500 ms outlier above 4x bound must be ignored, got {tail_after_pause} vs {tail}"
        );

        // Advancing regime_epoch invalidates stale measurements from the old regime.
        engagement.sync_regime_epoch(crate::experts::horizon::RegimeEpoch::ZERO.next(), 1);
        assert_eq!(engagement.c_layer_tail(), 0.0, "regime_epoch advance must reset c_layer_tail");
        engagement.on_decode_ended(std::time::Instant::now());
    }

    #[test]
    fn drive_engagement_same_window_ssd_bytes_and_link_staged_separation() {
        let engagement = super::DriveEngagement::default();
        let residency = super::ResidencySnapshot {
            vram_slots: 54,
            host_slots: 128,
            total_experts: 384,
            vram_held: 2100,
            vram_capacity: 2300,
            vram_reserve: 48,
        };

        // Prefill / inter-round read outside decode burst must NOT credit ssd_bytes_decode_burst,
        // but MUST still credit ssd_bytes_request_total so reads cannot hide in inter-round gaps.
        engagement.read_started();
        engagement.read_finished(8_600_000);
        let pre = engagement.snapshot();
        assert_eq!(pre.ssd_bytes_decode_burst, 0);
        assert_eq!(pre.ssd_bytes_request_total, 8_600_000);

        // Inside decode burst: completed demand + ahead reads credit both counters;
        // partial-before-cancel bytes (2_100_000) credit both; 0-byte unstarted cancel credits 0;
        // LinkMover RAM->VRAM hits stay separate from SSD bytes_hidden.
        let t0 = std::time::Instant::now();
        engagement.on_decode_began(t0);
        engagement.demand_read_started();
        std::thread::sleep(std::time::Duration::from_millis(2));
        engagement.demand_read_finished(8_600_000);
        engagement.read_started();
        engagement.read_finished(4_300_000);
        engagement.read_started();
        engagement.read_finished(2_100_000);
        engagement.read_started();
        engagement.read_finished(0);
        engagement.on_decode_ended(std::time::Instant::now());

        engagement.record_link_staged_hit(8_600_000);
        let snap = engagement.snapshot();
        assert_eq!(snap.ssd_bytes_decode_burst, 15_000_000);
        assert_eq!(snap.ssd_bytes_request_total, 23_600_000);
        assert!(snap.burst_wall_ns > 0);
        assert!(snap.active_drive_ns > 0);
        assert_eq!(snap.link_staged_hits, 1);
        assert_eq!(snap.link_staged_bytes, 8_600_000);
        assert_eq!(snap.staged_hits, 0, "LinkMover hits must not pollute SSD staged_hits");
        assert_eq!(snap.bytes_hidden, 0, "LinkMover bytes must not pollute SSD bytes_hidden");

        let line = engagement.request_summary_line(0, 0, residency).expect("delta line");
        assert!(line.contains("req_burst_wall_ms="), "{line}");
        assert!(line.contains("req_active_drive_ms="), "{line}");
        assert!(line.contains("req_ssd_bytes_decode_burst=15000000"), "{line}");
        assert!(line.contains("req_ssd_bytes_request_total=23600000"), "{line}");
        assert!(line.contains("req_link_staged_hits=1"), "{line}");
        assert!(line.contains("req_link_staged_bytes=8600000"), "{line}");
        assert!(line.contains("req_bytes_hidden=0"), "{line}");
    }

    /// Fix 3: `Feed::flush_verify` holds a completed speculative verify step
    /// until its verdict arrives, strips rejected draft rows past `accepted`,
    /// and forwards only accepted experts and filtered `StepKeys` to `Feed::pending`.
    #[test]
    fn pending_verify_feed_strips_rejected_draft_rows() {
        use super::{Fed, Feed, PendingVerifyFeed, StepKeys};
        use crate::operation::RequestId;
        let req = RequestId(42);
        let keys = std::sync::Arc::new(StepKeys {
            choices: 1,
            depths: vec![0, 1, 2, 3],
            verifies: true,
            positions: std::sync::Arc::from([(req.0, 10)]),
            layers: vec![vec![
                1.0, 0.0, 0.0, 0.0, // row 0 -> expert 0
                0.0, 1.0, 0.0, 0.0, // row 1 -> expert 1
                0.0, 0.0, 1.0, 0.0, // row 2 -> expert 2 (rejected)
                0.0, 0.0, 0.0, 1.0, // row 3 -> expert 3 (rejected)
            ]],
            layer_owned: None,
        });
        let mut feed = Feed {
            pending: Vec::new(),
            pending_verify: Some(PendingVerifyFeed {
                sequence: 5,
                group: 5,
                row_requests: vec![req, req, req, req],
                row_experts: vec![vec![(0, 0), (1, 1), (2, 2), (3, 3)]],
                keys,
                counted: None,
                clock: crate::experts::horizon::Tokens::default(),
            }),
            verify_verdicts: None,
            ended: None,
        };
        // Before verdict arrives: nothing flushed.
        feed.flush_verify();
        assert!(feed.pending.is_empty());
        assert!(feed.pending_verify.is_some());

        // Verdict arrives with accepted = 1 (rows 0 and 1 accepted, rows 2 and 3 rejected).
        feed.verify_verdicts = Some((5, vec![(req, super::super::VerifyOutcome::Committed(1))], true));
        feed.flush_verify();
        assert!(feed.pending_verify.is_none());
        assert_eq!(feed.pending.len(), 1);
        let (group, read, fed) = &feed.pending[0];
        assert_eq!(*group, 5);
        assert_eq!(read.experts, vec![0, 1], "rejected experts 2 and 3 must be excluded");
        assert_eq!(read.choices, 2);
        let Fed::TargetDecode { keys: Some(filtered_keys), .. } = fed else {
            panic!("expected Fed::TargetDecode with filtered StepKeys");
        };
        assert_eq!(filtered_keys.depths, vec![0, 1]);
        assert_eq!(filtered_keys.rows(0).row_count(), 2);

        // Discarded verify request drops ALL rows (including depth 0).
        let mut discarded_feed = Feed {
            pending: Vec::new(),
            pending_verify: Some(PendingVerifyFeed {
                sequence: 6,
                group: 6,
                row_requests: vec![req, req],
                row_experts: vec![vec![(0, 0), (1, 1)]],
                keys: std::sync::Arc::new(StepKeys {
                    choices: 1,
                    depths: vec![0, 1],
                    verifies: true,
                    positions: std::sync::Arc::from([(req.0, 11)]),
                    layers: vec![vec![1.0, 0.0, 0.0, 1.0]],
                    layer_owned: None,
                }),
                counted: None,
                clock: crate::experts::horizon::Tokens::default(),
            }),
            verify_verdicts: Some((6, vec![(req, super::super::VerifyOutcome::Discarded)], true)),
            ended: None,
        };
        discarded_feed.flush_verify();
        assert!(discarded_feed.pending_verify.is_none());
        assert!(discarded_feed.pending.is_empty(), "discarded verify step must not retain depth 0");
    }

    /// On a whole-resident bank (`WholeForm::Bank`), `RoutedRead.experts` is empty
    /// because routing is not read back to the host. `lagged()` must treat empty
    /// expert lists as unobserved (preserving explicit unknown token positions in
    /// `recent` and stopping each layer's cumulative lag loop at the first unknown
    /// intervening token) rather than fabricating `fresh = 0.0` or collapsing lags
    /// across an unknown gap.
    #[test]
    fn lagged_ignores_unobserved_whole_bank_empty_routes() {
        use super::{lagged, RoutedRead};
        let mut recent = std::collections::VecDeque::new();
        let empty_routed = vec![
            RoutedRead { sequence: 1, layer: 0, experts: Vec::new(), choices: 0 },
            RoutedRead { sequence: 1, layer: 1, experts: Vec::new(), choices: 0 },
        ];
        let absent = vec![0u64; 2];
        for _ in 0..5 {
            let lags = lagged(&mut recent, &empty_routed, &absent, None);
            assert!(lags.layers.iter().all(|&l| l == 0.0), "unobserved layers must not record 0-fresh samples");
            assert!(lags.fresh.iter().all(|&f| f == 0.0));
        }

        // Case 1: observed({1,2}) -> unknown -> observed({1,2}) -> observed({2,5})
        // - Token 3 ({1,2}) immediately follows unknown, so it must record 0 samples
        //   at all lags (must not compare against token 1 across the unknown gap).
        // - Token 4 ({2,5}) sees token 3 ({1,2}) at lag 0 (1 fresh per layer) and
        //   stops at the unknown token at lag 1 (0 samples at lag >= 1).
        let mut seq_recent = std::collections::VecDeque::new();
        let obs_a = vec![
            RoutedRead { sequence: 1, layer: 0, experts: vec![1, 2], choices: 2 },
            RoutedRead { sequence: 1, layer: 1, experts: vec![3, 4], choices: 2 },
        ];
        let obs_b = vec![
            RoutedRead { sequence: 4, layer: 0, experts: vec![2, 5], choices: 2 },
            RoutedRead { sequence: 4, layer: 1, experts: vec![3, 6], choices: 2 },
        ];
        let _ = lagged(&mut seq_recent, &obs_a, &absent, None);
        let l_unk = lagged(&mut seq_recent, &empty_routed, &absent, None);
        assert!(l_unk.layers.iter().all(|&l| l == 0.0));
        let l_after_unk = lagged(&mut seq_recent, &obs_a, &absent, None);
        assert!(
            l_after_unk.layers.iter().all(|&l| l == 0.0),
            "observed token right after unknown must not record lag samples across the gap"
        );
        let l_next = lagged(&mut seq_recent, &obs_b, &absent, None);
        assert_eq!(l_next.layers[0], 2.0, "lag 1 sees immediately preceding observed token");
        assert_eq!(l_next.fresh[0], 2.0, "1 fresh expert per layer at lag 1");
        assert!(
            l_next.layers[1..].iter().all(|&l| l == 0.0),
            "cumulative lag sampling must break at the first unknown intervening token"
        );

        // Case 2: mixed-layer gap — layer 0 has an unknown gap on token 2 while
        // layer 1 stays continuously observed across tokens 1, 2, 3.
        let mut mixed_recent = std::collections::VecDeque::new();
        let t1 = vec![
            RoutedRead { sequence: 1, layer: 0, experts: vec![1, 2], choices: 2 },
            RoutedRead { sequence: 1, layer: 1, experts: vec![10, 11], choices: 2 },
        ];
        let t2_gap_l0 = vec![
            RoutedRead { sequence: 2, layer: 0, experts: Vec::new(), choices: 0 },
            RoutedRead { sequence: 2, layer: 1, experts: vec![11, 12], choices: 2 },
        ];
        let t3 = vec![
            RoutedRead { sequence: 3, layer: 0, experts: vec![1, 2], choices: 2 },
            RoutedRead { sequence: 3, layer: 1, experts: vec![10, 13], choices: 2 },
        ];
        let _ = lagged(&mut mixed_recent, &t1, &absent, None);
        let m2 = lagged(&mut mixed_recent, &t2_gap_l0, &absent, None);
        assert_eq!(m2.layers[0], 1.0, "only continuously observed layer 1 samples lag 1");
        assert_eq!(m2.fresh[0], 1.0); // expert 12
        let m3 = lagged(&mut mixed_recent, &t3, &absent, None);
        // Layer 0 hits unknown at lag 0 and breaks (0 samples at any lag).
        // Layer 1 sees t2 ({11,12}) at lag 0 (fresh: 10, 13 -> 2) and t2 U t1 ({10,11,12}) at lag 1 (fresh: 13 -> 1).
        assert_eq!(m3.layers[0], 1.0, "only unaffected layer 1 retains lag 1 continuity");
        assert_eq!(m3.fresh[0], 2.0);
        assert_eq!(m3.layers[1], 1.0, "unaffected layer 1 retains lag 2 continuity");
        assert_eq!(m3.fresh[1], 1.0);
    }
}

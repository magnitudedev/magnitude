//! The steps the watcher serves, from their beginning in a group until
//! each ends, completed or dropped, and why one failed.
//!
//! Steps end in any order, by any exit: completed, refused, dropped, or
//! never queued (an admission that unwinds). Whatever the exit, the device
//! runs nothing of a step once it has ended (submission owners drain issued
//! work before releasing a step). The one completion fact every reuse of a
//! record rests on is the frontier ([`Steps::frontier`]): the least step not
//! yet ended, below which every step has ended. Every exit advances it.
//!
//! The steps are the one owner of the device's order (`Point`): the pieces
//! each group runs as ([`Piece`]), a group's own from its begin, and one
//! more each time a group is cut in before one of its layers
//! ([`Shared::begin_cut_in`]). Every point a step's resolution has yet to
//! reach is read from them when it is compared ([`Steps::after`],
//! [`Steps::point`], [`Steps::park`], [`Steps::served`]), since a cut moves
//! it later; only points the device has reached are kept.

use super::Shared;
use super::core::At;
use magnitude_cost_model::ExpertLines;
use crate::experts::Words;
use crate::experts::directory::{Park, Piece, Point};
use crate::experts::events::Events;
use crate::FlightDepth;
use crate::operation::{LaunchWork, RequestId};
use magnitude_kernels::constants::VERIFY_ROWS;
use crate::programs::Chain;
use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroU8};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// A step's sequence, the host's one step type: the u64 the host and the
/// device share (`streaming_words.seismic`'s steps), consecutive from one.
pub(crate) type Step = u64;

/// A decode batch row that runs ahead of its pass's exact rows
/// ([`ExpertStep::decoding`]), derived from its pass's rows ([`AheadOf::new`],
/// `crate::Rows`) and its index among them: its index among its pass's
/// ahead rows (`row`, 0 the first after the exact rows); its pass's
/// acceptable rows (`acceptable`), a verification's proposals, which its
/// pass may commit, so their routes are their step's; or else one of its
/// pass's front rows, which only run ahead and which their route resolves
/// to skip what the step does not hold. A pass's front rows are its ahead
/// rows of a pass of no acceptable rows, front row `d` (its depth, from 1)
/// on the `d`-th guess of the pass's chain, exact `d` passes later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AheadOf {
    row: u8,
    acceptable: u8,
}

impl AheadOf {
    /// Ahead row `row` of a pass of `exact` exact rows and `acceptable`
    /// acceptable rows: an acceptable row where `row` is below them, else
    /// a front row (trailing behind either an exact-only pass or a verify
    /// pass's acceptable rows). Panics when `exact == 0`.
    pub(crate) fn new(exact: usize, acceptable: usize, row: usize) -> Self {
        assert!(
            exact > 0,
            "a pass's ahead rows follow at least one exact row: {exact} exact, {acceptable} acceptable, ahead row {row}"
        );
        let byte = |count: usize| u8::try_from(count).expect("a pass's ahead rows fit a byte");
        Self { row: byte(row), acceptable: byte(acceptable) }
    }

    /// Its index among its pass's ahead rows.
    pub(crate) fn row(&self) -> u8 {
        self.row
    }

    /// Its pass's acceptable rows.
    pub(crate) fn acceptable(&self) -> u8 {
        self.acceptable
    }

    /// Its pass's guessed rows up to it, it among them: every ahead row's
    /// token is a guess, and each rests on the guesses before it.
    pub(crate) fn guessed(&self) -> NonZeroU8 {
        NonZeroU8::MIN.checked_add(self.row).expect("a pass's ahead rows fit a byte")
    }

    /// Whether it only runs ahead, a front row (STEP_FRONT's bit).
    pub(crate) fn front(&self) -> bool {
        self.row >= self.acceptable
    }

    /// The passes of its request after its own at which its token is
    /// exact:
    /// - `0` for an acceptable row (exact in its own pass),
    /// - `1` for a trailing front row behind acceptable rows (exact in the
    ///   next verify pass `pass + 1` once all acceptable rows + bonus stand),
    /// - `row + 1` for a pure front pass (`acceptable == 0`, depth `d` exact
    ///   `d` passes later).
    pub(crate) fn exact_in(&self) -> u8 {
        if !self.front() {
            0
        } else if self.acceptable > 0 {
            1
        } else {
            self.row + 1
        }
    }
}

/// A decode launch's batch row: its position, the request whose pass runs
/// it, its ahead-row descriptor, and (for host-token launches) its exact
/// input token for live token-conditioned routing foresight (`Source::Token`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeRow {
    pub position: u64,
    pub request: RequestId,
    pub ahead: Option<AheadOf>,
    pub token: Option<crate::operation::TokenId>,
}

/// Step `step`'s low word: what the words that tell steps apart only within
/// a flight carry (rings, lists and routing records,
/// `streaming_words.seismic`), taken here alone.
pub(crate) fn low_word(step: Step) -> i32 {
    step as u32 as i32
}

/// Why a submitted step failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StepFailure {
    /// It could not obtain its experts: a read failed (the step's rows that
    /// named them fail). The load goes on.
    Read { rows: FailedRows, reason: String },
    /// The CPU site failed its share of the step's tier-served choices (a
    /// layer's request answered `-1 - q`): the rows its entries name fail.
    /// The load goes on.
    Site { rows: FailedRows, reason: String },
    /// The watcher stopped serving, for this reason (it panicked, or a
    /// demand read left the served file with no read line): it serves no
    /// request again, so the load completes no step.
    Watcher(String),
    /// A wait of the step ended on its still pulse before its answer
    /// (`exchange::Pulse`, which its kernel recorded: `Parks::expired`), so
    /// its outputs are not to be used and its seeds are never mapped, but
    /// its inputs are whole: it is to be re-run from its accepted state.
    /// The load goes on.
    Interrupted(String),
}

impl std::fmt::Display for StepFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read { reason, .. } | Self::Site { reason, .. } => f.write_str(reason),
            Self::Watcher(reason) => write!(f, "the expert watcher stopped serving: {reason}"),
            Self::Interrupted(reason) => f.write_str(reason),
        }
    }
}

/// The rows of a step a failure fails: every one (a failure no expert's,
/// such as the watcher's), or
/// those whose choices named an expert that could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FailedRows {
    Every,
    Only(std::collections::BTreeSet<usize>),
}

impl FailedRows {
    /// Whether any of the step's rows `rows` fails.
    pub(crate) fn fails(&self, rows: std::ops::Range<usize>) -> bool {
        match self {
            Self::Every => true,
            Self::Only(failed) => failed.range(rows).next().is_some(),
        }
    }

    /// What fails once `other` fails too.
    pub(crate) fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Only(mut rows), Self::Only(more)) => {
                rows.extend(more);
                Self::Only(rows)
            }
            _ => Self::Every,
        }
    }
}

/// One of a group's pieces ([`Piece`]): its layers from `from` up to the
/// next piece's, and where it begins in the device's order of layer runs.
#[derive(Clone, Copy, Debug)]
struct Opened {
    from: usize,
    piece: Piece,
    base: Base,
}

/// Where a piece begins among the device's layer runs, `steps` steps' runs
/// (the bank's streamed layers each) and `runs` more, which a step's point
/// counts from (`At`): a group begun after every other is past the runs of
/// every step before it, and a group cut in before a layer of another is
/// past that group's runs before the layer and its fronts at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Base {
    steps: u64,
    runs: u64,
}

impl Base {
    fn at(self, layers: usize) -> u64 {
        self.steps * layers as u64 + self.runs
    }
}

/// How a group of steps runs, by its form:
/// - `Decode`: every step routes by the decode form (no group reads record,
///   never scratch-served, no per-layer merge sets).
/// - `Grouped`: at least one step routes by the grouped form, so the group
///   holds a group reads record (`BankPart::GroupReads`) until every step of
///   it has ended, each streamed layer's merge set (`Telemetry::merge_sets`),
///   and whether its steps are scratch-served (not resident).
enum GroupKind {
    Decode,
    Grouped {
        /// The group reads record a group of grouped steps holds
        /// (`BankPart::GroupReads`), until every step of it has ended.
        reads: Option<GroupRecord>,
        /// Each streamed layer's merge set, the steps the group ends with
        /// whose backs run in one pass (`Telemetry::merge_sets`).
        merges: Vec<usize>,
        /// Each streamed layer's first active chain place (`0` when every step
        /// runs that layer; `> 0` when leading prompt chunks stop early before
        /// `windowed_tail`).
        first_places: Vec<usize>,
        /// Whether its steps are scratch-served (not resident).
        scratch: bool,
    },
}

impl GroupKind {
    /// Whether the group's steps are scratch-served: only a grouped group
    /// that is not resident can be.
    fn is_scratch(&self) -> bool {
        match self {
            Self::Decode => false,
            Self::Grouped { scratch, .. } => *scratch,
        }
    }
}

/// How a newly begun group's kernels interact with the expert exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupServing {
    /// Whether grouped steps are scratch-served (at least one non-whole layer).
    pub scratch: bool,
    /// Whether every streamed layer is wholly resident (`POLICY_WHOLE == 1`),
    /// meaning no kernel in this group spins on an exchange table.
    pub all_whole: bool,
}

impl GroupServing {
    /// A streamed group whose kernels may wait on exchange tables.
    pub const fn streamed(scratch: bool) -> Self {
        Self { scratch, all_whole: false }
    }
}

/// A group of steps begun: its steps, those ended, when it began, whether the
/// watcher has retired it (the device is past it), its work, and its form.
struct Begun {
    steps: u64,
    /// The pieces it runs as, by their first layer: one, its own, until a
    /// group is cut in before one of its layers.
    pieces: Vec<Opened>,
    ended: u64,
    begun: Instant,
    retired: bool,
    /// Whether a launch of it is a prompt's (`LaunchWork::Prompt`), apart
    /// from its form: its reads are a prompt's, and it runs as one.
    work: LaunchWork,
    /// Its form's state: decode (no group reads record, never scratch-served)
    /// or grouped (group reads record, per-layer merge sets, scratch-served).
    kind: GroupKind,
    /// Whether any kernel in this group may wait on an exchange table and
    /// therefore requires the host pulse to beat while it runs.
    pulsed: bool,
}

/// A group's hold of one of the group reads records, one for each group in
/// flight ([`FlightDepth::groups`])
/// (`BankPart::GroupReads`): taken from the pool as the group begins and
/// returned once every step of it has ended.
struct GroupRecord(usize);

/// What a step's launch routes by, its form's protocol: a grouped launch's
/// rows (more than the decode form's) run its group's passes, which record
/// the group's reads (`BankPart::GroupReads`); a decode launch's route
/// writes its routing record. Which work the rows are, a prompt's or
/// generation's, is the launch's own (`LaunchWork`), apart from its form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepRoute {
    Grouped,
    Decode,
    /// A separate draft model's decode step: writes routing records only for
    /// draft bank layers (`Layer::draft`), never for target bank layers.
    DraftDecode,
}

/// A group of grouped steps whose every step has ended, with the group
/// reads record it held, each streamed layer's merge set, and whether it
/// was a prompt's: only a prompt's reads price a prompt's group reads.
pub(super) struct EndedReads {
    pub first: Step,
    pub steps: u64,
    pub record: usize,
    pub merges: Vec<usize>,
    pub prompt: bool,
}

/// A step's hold of its slot while [`Steps::while_owned`] runs, the one
/// way to name it: no later step of the slot begins meanwhile.
pub(in crate::experts) struct Owned {
    sequence: Step,
}

impl Owned {
    /// The step that owns the slot.
    pub(in crate::experts) fn sequence(&self) -> Step {
        self.sequence
    }
}

/// The steps' state, under one lock.
struct State {
    /// The last sequence begun, and the steps begun and not yet ended.
    last: Step,
    running: usize,
    /// In-flight steps belonging to non-whole groups whose kernels may spin on
    /// an exchange table and therefore require the host pulse to be active.
    pulsed_running: usize,
    /// The frontier, the least step not yet ended, and the steps above it
    /// that have ended: every step below the frontier has.
    frontier: Step,
    ended: BTreeSet<Step>,
    /// The step owning each routing record (sequence modulo the flight,
    /// `RegionWords::flight`), none where no step does (sequences begin at
    /// one): no step begins on a record a running step still owns, whatever
    /// order steps end in.
    slots: Box<[Option<NonZeroU64>]>,
    /// The group reads records no group holds.
    records: Vec<GroupRecord>,
    /// The groups begun, by first sequence (its name, [`Point::group`]),
    /// each kept until it is both retired and ended.
    groups: BTreeMap<Step, Begun>,
    /// Steps a request of which failed, the rows that fails and why (the
    /// first failure's). Recorded before the request's failure is
    /// published, so before its step can complete.
    failed: BTreeMap<Step, (FailedRows, String)>,
    /// The runs every cut added before the groups begun since
    /// ([`State::open`]): a group begun after every other begins past
    /// them.
    cut_runs: u64,
    /// Steps whose runs serve their streamed layers from `layer` on over a
    /// window of the step's rows starting at batch row `first` (a stateless
    /// tail's, `Shared::window`): (layer, first). A request of such a layer
    /// names its rows within the window.
    windows: BTreeMap<Step, (usize, usize)>,
    /// Steps a wait of which ended on its still pulse before its answer
    /// (`Parks::expired`), so their seeds are never mapped
    /// (`Core::advance`). Kept until residency is past their group.
    tainted: BTreeSet<Step>,
    /// When `running` last dropped to zero; `None` before any step has ended.
    last_ended: Option<Instant>,
}

impl Begun {
    /// The piece its steps resolve `layer` in: its pass there (a back's
    /// read of the layer's experts).
    fn pass(&self, layer: usize) -> &Opened {
        self.pieces.iter().rev().find(|opened| opened.from <= layer).expect("a group's first piece is from its first layer")
    }

    /// The piece its steps request `layer` in: a front's, which at a layer a
    /// group was cut in before runs before the group cut in (only the pass
    /// after it is cut), and so in the piece before.
    fn front(&self, layer: usize) -> &Opened {
        self.pieces.iter().rev().find(|opened| opened.from < layer.max(1)).expect("a group's first piece is from its first layer")
    }

    /// The point past every layer of every one of its steps.
    ///
    /// Uses the group's actual last step (`group + self.steps - 1`) rather than
    /// `Step::MAX` so `Point` comparisons still order after every real layer of
    /// `piece` (`layer == usize::MAX`) while `HostRecords::progress()` preserves
    /// the completed step sequence for `is_future_read` protection of upcoming
    /// read-aheads and `refill_cache` invalidation.
    fn after(&self, group: Step) -> Point {
        let piece = self.pieces.last().expect("a group runs a piece").piece;
        Point { piece, layer: usize::MAX, sequence: group + self.steps.saturating_sub(1), group }
    }

    /// Whether the group's steps are scratch-served.
    fn is_scratch(&self) -> bool {
        self.kind.is_scratch()
    }

    /// Whether any launch of the group is a prompt's.
    fn is_prompt(&self) -> bool {
        self.work == LaunchWork::Prompt
    }
}

impl State {
    /// Publish the exact active step set (`frontier..=last` minus `ended`) and
    /// whether any grouped step is active to `pulse`, so `Pulse` beats only
    /// live step slots and skips multi-lane scratch tables during decode.
    fn sync_pulse(&self, pulse: &crate::experts::exchange::Pulse) {
        if self.pulsed_running == 0 {
            pulse.set_active(false);
            return;
        }
        let mut grouped = false;
        let mut sequences = Vec::new();
        for (&first, group) in &self.groups {
            if !group.pulsed || group.ended >= group.steps {
                continue;
            }
            if matches!(group.kind, GroupKind::Grouped { .. }) {
                grouped = true;
            }
            for seq in first..first + group.steps {
                if !self.ended.contains(&seq) {
                    sequences.push(seq);
                }
            }
        }
        pulse.set_steps(&sequences, grouped);
    }

    fn served(&self, from: Step, until: Step, layer: usize, progress: Point) -> bool {
        let (from, until) = (from.max(self.frontier), until.min(self.last + 1));
        if from >= until {
            return true;
        }
        let first = self.groups.range(..=from).next_back().map_or(from, |(&first, _)| first);
        self.groups.range(first..until).all(|(&group, begun)| {
            let mut running = (group.max(from)..(group + begun.steps).min(until))
                .rev()
                .filter(|step| !self.ended.contains(step));
            running
                .next()
                .is_none_or(|last| Point { piece: begun.pass(layer).piece, layer, sequence: last, group } < progress)
        })
    }

    /// The request at layer `layer` of step `sequence` in the device's
    /// order, of a bank of `layers` layers.
    fn at(&mut self, sequence: Step, layer: usize, layers: usize) -> At {
        let (group, begun) = self.group(sequence);
        let opened = *begun.front(layer);
        let position = opened.base.at(layers) + (layer - opened.from) as u64 * begun.steps + (sequence - group);
        At::new(Point { piece: opened.piece, layer, sequence, group }, position)
    }

    /// The point of layer `layer` of step `sequence` of group `group` that
    /// its pass there reaches ([`Begun::pass`]): the start of the device's
    /// order for a group forgotten, every step of which ended.
    fn pass_point(&self, group: Step, layer: usize, sequence: Step) -> Point {
        self.groups.get(&group).map_or(Point::START, |begun| Point { piece: begun.pass(layer).piece, layer, sequence, group })
    }

    /// The pieces of the group of `count` steps from `first` beginning now,
    /// beside the cut it makes where it is cut in `before` (group, layer):
    /// that group's layers from `layer` on become a piece of their own,
    /// behind the new group's, which begins past that group's runs before
    /// the layer and its fronts there. A cut takes the group whose piece
    /// is the latest submitted (nothing but groups cut in before it began
    /// since), at a layer past its first and none before its last piece's:
    /// none of its runs from the layer on can have been submitted. At its
    /// last piece's own layer (another group cut in at the same cut) that
    /// piece moves behind the new group. Any other cut is an invariant
    /// violation.
    fn open(&mut self, first: Step, count: u64, before: Option<(Step, usize)>) -> Vec<Opened> {
        let Some((group, layer)) = before else {
            return vec![Opened { from: 0, piece: Piece::of(first), base: Base { steps: first, runs: self.cut_runs } }];
        };
        let latest = self.groups.values().map(|begun| begun.pieces.last().expect("a group runs a piece").piece).max();
        let cut = self.groups.get_mut(&group).unwrap_or_else(|| panic!("a group cut in before group {group}, which is not running"));
        let last = *cut.pieces.last().expect("a group runs a piece");
        assert_eq!(Some(last.piece), latest, "a group cut in before group {group}, whose piece {:?} is not the latest submitted", last.piece);
        assert!(cut.ended < cut.steps, "a group cut in before group {group}, every step of which ended");
        assert!(layer > 0 && layer >= last.from, "a group cut in before layer {layer} of group {group}, whose last piece runs from layer {}", last.from);
        let base = match layer == last.from {
            true => last.base,
            false => {
                let runs = (layer - last.from + 1) as u64 * cut.steps;
                self.cut_runs += cut.steps;
                Base { runs: last.base.runs + runs, ..last.base }
            }
        };
        let behind = Opened { from: layer, piece: Piece { opened: first, behind: true }, base: Base { steps: base.steps + count, ..base } };
        if layer == last.from {
            cut.pieces.pop();
        }
        cut.pieces.push(behind);
        vec![Opened { from: 0, piece: Piece::of(first), base }]
    }

    /// The first step of the group of `point` or a later one whose pass at
    /// `layer` lies after `point` (`Park::unresolved`): the first such
    /// group's first step, or the parked step's next at its own layer; the
    /// first step not yet begun where none.
    fn first_unresolved(&self, point: Point, layer: usize) -> Step {
        use std::cmp::Ordering;
        for (&first, begun) in self.groups.range(point.group..) {
            let unresolved = match begun.pass(layer).piece.cmp(&point.piece) {
                Ordering::Greater => Some(first),
                Ordering::Less => None,
                Ordering::Equal => match layer.cmp(&point.layer) {
                    Ordering::Greater => Some(first),
                    Ordering::Equal => Some(point.sequence + 1).filter(|&next| next < first + begun.steps),
                    Ordering::Less => None,
                },
            };
            if let Some(unresolved) = unresolved {
                return unresolved;
            }
        }
        self.last + 1
    }

    /// The steps of groups begun before `point`'s whose pass at `layer`
    /// lies after it, (first, last) (`Park::earlier`): a group's steps
    /// resolve a layer in one piece, all after a point of another's or none.
    fn unresolved_before(&self, point: Point, layer: usize) -> Option<(Step, Step)> {
        self.groups
            .range(..point.group)
            .filter(|(_, begun)| begun.pass(layer).piece > point.piece)
            .map(|(&first, begun)| (first, first + begun.steps - 1))
            .reduce(|(first, _), (_, last)| (first, last))
    }

    /// The group step `sequence` began in, by first sequence.
    fn group(&mut self, sequence: Step) -> (Step, &mut Begun) {
        self.groups
            .range_mut(..=sequence)
            .next_back()
            .filter(|(first, group)| sequence - **first < group.steps)
            .map(|(&first, group)| (first, group))
            .unwrap_or_else(|| panic!("step {sequence} began in no group"))
    }

    /// Whether a scratch-served group has begun that is not retired: from
    /// its begin until the device is past it, its lender's lent host
    /// records are its lease (`HostRecords::lease`), so the reserve unmaps
    /// none meanwhile, which would grace one for the group's own steps and
    /// hold its lease behind them (`HostRecords::refill`). The lease is
    /// claimed record by record later, as the group's first request is
    /// taken: this span is what covers the begin before it.
    fn lending(&self) -> bool {
        self.groups.values().any(|group| group.is_scratch() && !group.retired)
    }

    /// Bounding `(min_first, max_end)` of all currently running (unended)
    /// scratch-served groups, or `None` when none is running.
    fn live_scratch_bounds(&self) -> Option<(Step, Step)> {
        self.groups
            .iter()
            .filter(|(_, group)| group.is_scratch() && group.ended < group.steps)
            .map(|(&first, group)| (first, first + group.steps))
            .reduce(|(lo0, hi0), (lo1, hi1)| (lo0.min(lo1), hi0.max(hi1)))
    }

    /// Whether any running (unended) scratch-served group overlaps `[covered, until)`.
    fn overlaps_live_scratch(&self, covered: Step, until: Step) -> bool {
        covered < until
            && self.groups.iter().any(|(&first, group)| {
                group.is_scratch()
                    && group.ended < group.steps
                    && covered < first + group.steps
                    && first < until
            })
    }

    /// Forget the groups both retired and ended.
    fn forget(&mut self) {
        self.groups.retain(|_, group| !(group.retired && group.ended == group.steps));
    }
}

/// The steps yet to resolve each layer, the device known at `point`, while
/// the lock every step begins under is held ([`Steps::unresolved`]): the
/// one rule a map entry whose record is whole is stored from where the
/// device may run anywhere ([`Self::from`]), so a step begun that has yet
/// to resolve its layer hits it rather than wait on bytes already there. A
/// read ahead's landing (the step it is for may have begun: a queued pass)
/// and a tier upload's map by it. A park reads the exact first unresolved
/// step instead (`Park::unresolved`), what its unmappings and its landings
/// are stored from.
pub(in crate::experts) struct Unresolved<'a> {
    state: &'a State,
    point: Point,
    maps_at_begin: bool,
}

impl Unresolved<'_> {
    /// Whether a step reads the maps as they held when it began
    /// ([`Steps::maps_at_begin`]).
    pub(in crate::experts) fn maps_at_begin(&self) -> bool {
        self.maps_at_begin
    }

    /// Whether any running scratch-served group overlaps `[covered, until)`.
    pub(in crate::experts) fn overlaps_live_scratch(&self, covered: Step, until: Step) -> bool {
        self.state.overlaps_live_scratch(covered, until)
    }

    /// The first step of the group of `point` or a later one whose
    /// resolution of `layer` lies after `point`
    /// ([`State::first_unresolved`]); past every running scratch-served
    /// group from it on, whose rounds read a cold expert from the file
    /// unless the map held it as its request was taken (`scratch::hit`),
    /// which may precede this mapping while its pass, which resolves the
    /// map, follows it: so no entry may start resolving for its steps.
    /// Never past the first step not yet begun.
    ///
    /// Where a step reads the maps as they held when it began
    /// (`self.maps_at_begin`), strictly `unbegun`. On boundary-parked
    /// backends (Vulkan), already-submitted compute batches (`< unbegun`)
    /// have neither a semaphore wait on a newly completed `side_family` DMA
    /// batch nor a post-write `ALL_COMMANDS | HOST -> COMPUTE_SHADER` barrier;
    /// through a `DeviceTableMirror`, they resolve the entries its last sync
    /// copied.
    pub(in crate::experts) fn from(&self, layer: usize) -> MapFrom {
        let state = self.state;
        let unbegun = state.last + 1;
        if self.maps_at_begin {
            return MapFrom { step: unbegun, strict: true };
        }
        let mut from = state.first_unresolved(self.point, layer);
        for (&first, group) in &state.groups {
            if group.is_scratch() && group.ended < group.steps && first + group.steps > from {
                from = from.max(first + group.steps);
            }
        }
        MapFrom { step: from.min(unbegun), strict: false }
    }
}

/// The step a map entry whose record is whole is stored from where the
/// device may run anywhere ([`Unresolved::from`], its one maker): pushed
/// past every running scratch-served group, and where a step reads the maps as
/// they held when it began ([`Steps::maps_at_begin`]) clamped strictly to
/// `unbegun` (`strict == true`, forbidding `StampedMap::map_covering` from
/// pulling `MAP_FROM` back below `unbegun`).
/// It reaches a mapping alone, as a [`MapStep`]: no [`UnmapStep`] is made of
/// it, as an unmapping stored past the exact first step yet to resolve its
/// layer leaves a step that resolves the layer after the unmapping reading a
/// record taken back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct MapFrom {
    step: Step,
    strict: bool,
}

impl MapFrom {
    /// Whether the mapping must be published strictly from `self.step` without
    /// pulling `MAP_FROM` back to an earlier `[covered, until)` range
    /// ([`Steps::maps_at_begin`]).
    pub(in crate::experts) fn is_strict(self) -> bool {
        self.strict
    }

    /// From step `step`, where a test plays the steps.
    #[cfg(test)]
    pub(in crate::experts) fn at(step: Step) -> Self {
        Self { step, strict: false }
    }
}

/// The exact first step yet to resolve a layer, the device parked
/// ([`Steps::park`], its one maker, by [`State::first_unresolved`]): never
/// pushed past a running scratch-served group. What a park's unmappings and
/// its landings' mappings are stored from (`Park::unresolved`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct ParkFrom(Step);

/// The first step not yet begun, while the lock every step begins under is
/// held ([`Steps::unbegun`], its one maker): what a map entry is stored
/// from or until so that it holds for every step that begins after it;
/// and whether a scratch-served group's lease is out ([`State::lending`]),
/// read under the same lock, so no group begins between the two.
pub(in crate::experts) struct Unbegun {
    next: Step,
    frontier: Step,
    lending: bool,
    maps_at_begin: bool,
    live_scratch: Option<(Step, Step)>,
    /// Whether every currently running step belongs to a scratch-served prompt
    /// group (zero decode steps in flight). On `tier_copy_dma`, no GPU kernel
    /// reads `HostTier` via `tier_map` while this holds, so unheld `Host::Kept`
    /// victims evicted by `refill` can become `Host::Ready` immediately.
    all_scratch: bool,
}

impl Unbegun {
    fn of(state: &State, maps_at_begin: bool) -> Self {
        // Admission keeps the step after the last one begun representable.
        let all_scratch = state.groups.values().all(|group| group.is_scratch() || group.ended >= group.steps);
        Self {
            next: state.last + 1,
            frontier: state.frontier,
            lending: state.lending(),
            maps_at_begin,
            live_scratch: state.live_scratch_bounds(),
            all_scratch,
        }
    }

    pub(in crate::experts) fn next(&self) -> Step {
        self.next
    }

    pub(in crate::experts) fn frontier(&self) -> Step {
        self.frontier
    }

    pub(in crate::experts) fn maps_at_begin(&self) -> bool {
        self.maps_at_begin
    }

    /// Whether any running scratch-served group overlaps `[covered, until)`.
    pub(in crate::experts) fn overlaps_live_scratch(&self, covered: Step, until: Step) -> bool {
        covered < until
            && self
                .live_scratch
                .is_some_and(|(lo, hi)| covered < hi && lo < until)
    }

    /// Whether a scratch-served group begun is not yet retired: its
    /// lender's lent records are its lease.
    pub(in crate::experts) fn lending(&self) -> bool {
        self.lending
    }

    /// Whether every currently running step belongs to a scratch-served prompt
    /// group (zero decode steps in flight).
    pub(in crate::experts) fn all_scratch(&self) -> bool {
        self.all_scratch
    }

    /// The first step not yet begun at `next`, no group lending, where a
    /// test plays the steps.
    #[cfg(test)]
    pub(in crate::experts) fn at(next: Step) -> Self {
        Self { next, frontier: next, lending: false, maps_at_begin: false, live_scratch: None, all_scratch: false }
    }

    /// The first step not yet begun at `next`, a scratch-served group's
    /// lease out, where a test plays the steps.
    #[cfg(test)]
    pub(in crate::experts) fn lending_at(next: Step) -> Self {
        Self { next, frontier: next, lending: true, maps_at_begin: false, live_scratch: None, all_scratch: false }
    }
}

/// A scratch-served group, a prompt's steps grouped and not resident: its
/// first step and its steps, read from the steps that began it
/// ([`Steps::scratch_group`], its one maker). Its steps read none of the
/// records it takes but their hits, and every step before its first runs
/// before it writes one (a group cut in after its first step runs after the
/// taking): so an expert a record it takes held is unmapped from its first
/// step ([`UnmapStep`]), the victims of its lend, its claims and its seeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScratchGroup {
    first: Step,
    steps: u64,
}

impl ScratchGroup {
    /// Its first step.
    pub(crate) fn first(self) -> Step {
        self.first
    }

    /// Its last step.
    pub(crate) fn last(self) -> Step {
        self.first + self.steps - 1
    }

    /// Its steps.
    pub(crate) fn steps(self) -> u64 {
        self.steps
    }

    /// The group of `steps` steps from `first`, where a test plays the
    /// steps, or a replay does (a directory of no device, whose bank maps
    /// nothing, `directory::replay`).
    #[cfg(any(test, feature = "expert-routing"))]
    pub(in crate::experts) fn at(first: Step, steps: u64) -> Self {
        Self { first, steps }
    }
}

/// The step a map entry is stored from (its FROM), the record holding its
/// expert whole, made only by a map rule: a park's exact first step yet to
/// resolve the layer ([`ParkFrom`]), the first step not yet begun
/// ([`Unbegun`]), the step pushed past every running scratch-served group
/// ([`MapFrom`]), or every step ([`Self::EVERY`]). None is later than a
/// step that must read the record: no step its rule makes resolve the
/// expert there misses it. An earlier one is as sound: a step that
/// resolves the entry reads the expert whole, and the record is reused
/// only once every step from its FROM is past (`Steps::served`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::experts) struct MapStep(Step);

impl MapStep {
    /// Every step: what a bank imported whole, before any step, is mapped
    /// from, and what an entry is held mapped from where its own FROM is
    /// not known as it is recorded (a read ahead's landing, mapped from its
    /// pushed step, `HostRecords`' `Whole::from`).
    pub(in crate::experts) const EVERY: Self = Self(0);

    pub(in crate::experts) fn step(self) -> Step {
        self.0
    }

    /// From step `step`, where a test plays the steps.
    #[cfg(test)]
    pub(in crate::experts) fn at(step: Step) -> Self {
        Self(step)
    }
}

impl From<ParkFrom> for MapStep {
    fn from(ParkFrom(step): ParkFrom) -> Self {
        Self(step)
    }
}

impl From<&Unbegun> for MapStep {
    fn from(at: &Unbegun) -> Self {
        Self(at.next)
    }
}

impl From<ScratchGroup> for MapStep {
    fn from(group: ScratchGroup) -> Self {
        Self(group.first)
    }
}

impl From<MapFrom> for MapStep {
    fn from(from: MapFrom) -> Self {
        Self(from.step)
    }
}

/// The step an entry is unmapped from (its UNTIL), made only by an unmap
/// rule: a park's exact first step yet to resolve the layer
/// ([`ParkFrom`]), the first step not yet begun ([`Unbegun`]), or a scratch
/// group's first step ([`ScratchGroup`]). Each is exact: every step of the
/// groups below it has resolved the layer, or reads the record while it
/// holds the expert (it is reused only once each is past,
/// `Steps::served`), and no step from it on that resolves the layer after
/// the store reads the record, so none resolves an expert in another's
/// bytes. Never the pushed step ([`MapFrom`]), past running steps that
/// resolve the layer after it; the earlier of two is one of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::experts) struct UnmapStep(Step);

impl UnmapStep {
    pub(in crate::experts) fn step(self) -> Step {
        self.0
    }

    /// From step `step`, where a test plays the steps.
    #[cfg(test)]
    pub(in crate::experts) fn at(step: Step) -> Self {
        Self(step)
    }
}

impl From<ParkFrom> for UnmapStep {
    fn from(ParkFrom(step): ParkFrom) -> Self {
        Self(step)
    }
}

impl From<&Unbegun> for UnmapStep {
    fn from(at: &Unbegun) -> Self {
        Self(at.next)
    }
}

impl From<ScratchGroup> for UnmapStep {
    fn from(group: ScratchGroup) -> Self {
        Self(group.first)
    }
}

/// A deferred `LandingMap::Tier` publication on a boundary-parked backend
/// (Vulkan): stored only once every step `< ready_at` has ended
/// (`frontier >= ready_at`), so no already-submitted compute batch whose
/// leading `ALL_COMMANDS | HOST -> COMPUTE_SHADER` barrier predates the host
/// write to `HostTier` can resolve the recycled slot via non-coherent
/// `direct_tier` loads.
struct DeferredTier {
    tier: Words,
    record: i32,
    ready_at: Step,
}

/// The steps begun and how far they are: the one owner of the groups they
/// begin in. Serving holds its lock across no wait. Every begin, end and
/// resize asked is one of the load's events ([`Self::events`]), whose
/// count it owns.
pub(in crate::experts) struct Steps {
    state: Mutex<State>,
    events: Arc<Events>,
    /// The frontier as its readers read it ([`Self::frontier`]), stored
    /// under the lock as each end advances it.
    frontier: AtomicU64,
    /// The steps in flight each layer keeps a routing record for
    /// (`RegionWords::flight`): no step begins beyond them.
    flight: usize,
    /// The load's pulse, which every table of its exchange beats with
    /// (`exchange::Pulse`).
    pulse: crate::experts::exchange::Pulse,
    mirrored_maps: bool,
    /// The steps the load interrupted (`StepFailure::Interrupted`), each re-run:
    /// reported with the load's end, so a host that interrupts every step
    /// shows as a count, not a silent slowdown.
    interrupted: AtomicU64,
    /// Leaf lock (never acquires `state`) holding deferred `LandingMap::Tier`
    /// publishes on boundary-parked backends (Vulkan) until `frontier >= ready_at`.
    deferred_tier: Mutex<BTreeMap<(u64, usize), DeferredTier>>,
    /// Lock-free fast-path flag indicating whether `deferred_tier` is non-empty.
    deferred_tier_pending: AtomicBool,
    /// Monotonic identifier for each `LandingMap::Tier` instance.
    next_tier_map_id: AtomicU64,
}

impl Steps {
    /// Steps of a load of `places` chain places flying at `flights`: a
    /// routing record for each step in flight ([`FlightDepth::steps`]) and a
    /// group reads record for each group, whose tables beat with `pulse`.
    pub(in crate::experts) fn new(flights: FlightDepth, places: u64, pulse: crate::experts::exchange::Pulse) -> Self {
        let flight = usize::try_from(flights.steps(places)).expect("the steps in flight fit the host");
        // No step is in flight yet: park the pulse until a step begins.
        pulse.set_active(false);
        Self {
            flight,
            state: Mutex::new(State {
                last: 0,
                running: 0,
                pulsed_running: 0,
                frontier: 1,
                ended: BTreeSet::new(),
                slots: vec![None; flight].into_boxed_slice(),
                records: (0..flights.groups()).rev().map(GroupRecord).collect(),
                groups: BTreeMap::new(),
                failed: BTreeMap::new(),
                tainted: BTreeSet::new(),
                windows: BTreeMap::new(),
                cut_runs: 0,
                last_ended: None,
            }),
            events: Arc::default(),
            frontier: AtomicU64::new(1),
            pulse,
            mirrored_maps: false,
            interrupted: AtomicU64::new(0),
            deferred_tier: Mutex::new(BTreeMap::new()),
            deferred_tier_pending: AtomicBool::new(false),
            next_tier_map_id: AtomicU64::new(1),
        }
    }

    pub(in crate::experts) fn with_mirrored_maps(mut self, mirrored: bool) -> Self {
        self.mirrored_maps = mirrored;
        self
    }

    /// How many of the load's steps were interrupted, and how many beats of
    /// its pulse came late: the load's report of its starved host.
    pub(in crate::experts) fn interruptions(&self) -> String {
        format!(
            "steps interrupted by a wait ending on a still pulse and re-run: {} ({} late beats)",
            self.interrupted.load(Ordering::Acquire),
            self.pulse.late_beats()
        )
    }

    /// The load's pulse, which every table of its exchange joins as it is
    /// made (`ExchangeTable::new`).
    pub(in crate::experts) fn pulse(&self) -> &crate::experts::exchange::Pulse {
        &self.pulse
    }

    /// Whether these steps execute on a boundary-parked backend
    /// (`!parks_in_kernels`, Vulkan), where host writes to non-protocol
    /// device-read storage (such as `Contract::Upload` bank slabs and slab
    /// address tables) are only visible to GPU batches opened after the write.
    pub(in crate::experts) fn boundary_parked(&self) -> bool {
        self.pulse.is_boundary_parked()
    }

    pub(in crate::experts) fn maps_at_begin(&self) -> bool {
        self.mirrored_maps || self.boundary_parked()
    }

    /// Allocate a unique identifier for a `LandingMap::Tier` bound to these steps.
    pub(in crate::experts) fn next_tier_map_id(&self) -> u64 {
        self.next_tier_map_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Publish `tier[expert] = record` on these steps.
    ///
    /// On non-boundary-parked backends (CUDA, Metal), writes directly.
    /// On boundary-parked backends (Vulkan), drains x86 WC store buffers with
    /// `SeqCst` first and publishes immediately when idle (`frontier >= unbegun`);
    /// when a compute batch `< unbegun` is in flight, defers the store until
    /// `frontier >= unbegun` (flushed inside `Steps::end`) and clears any prior
    /// mapping (`-1`) so no in-flight compute batch can resolve a newly written
    /// `HostTier` slot via non-coherent `direct_tier` weight loads without a
    /// post-write `ALL_COMMANDS | HOST -> COMPUTE_SHADER` barrier.
    pub(in crate::experts) fn publish_tier(
        &self,
        map_id: u64,
        tier: &Words,
        expert: usize,
        record: u32,
        at: Option<&Unbegun>,
    ) {
        let value = record as i32;
        if !self.boundary_parked() {
            tier.store(expert, value);
            return;
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        let apply = |frontier: Step, next: Step| {
            let mut pending = self.deferred_tier.lock().expect("deferred tier map");
            if frontier >= next {
                pending.remove(&(map_id, expert));
                self.deferred_tier_pending.store(!pending.is_empty(), Ordering::Release);
                tier.store(expert, value);
            } else {
                if tier.load(expert) != -1 {
                    tier.store(expert, -1);
                }
                pending.insert((map_id, expert), DeferredTier { tier: tier.clone(), record: value, ready_at: next });
                self.deferred_tier_pending.store(true, Ordering::Release);
            }
        };
        if let Some(at) = at {
            apply(at.frontier(), at.next());
        } else {
            let state = self.lock();
            apply(state.frontier, state.last + 1);
        }
    }

    /// Unmap `tier[expert]` (setting `-1`) and cancel any matching deferred
    /// publication on boundary-parked backends so a revoked record can never
    /// be published later when `frontier` advances.
    pub(in crate::experts) fn unmap_tier(
        &self,
        map_id: u64,
        tier: &Words,
        expert: usize,
        expected_record: Option<u32>,
    ) {
        if !self.boundary_parked() {
            tier.store(expert, -1);
            return;
        }
        let mut pending = self.deferred_tier.lock().expect("deferred tier map");
        match expected_record {
            None => {
                pending.remove(&(map_id, expert));
                self.deferred_tier_pending.store(!pending.is_empty(), Ordering::Release);
                tier.store(expert, -1);
            }
            Some(record) => {
                let record = record as i32;
                let has_other_pending = match pending.get(&(map_id, expert)) {
                    Some(entry) if entry.record == record => {
                        pending.remove(&(map_id, expert));
                        self.deferred_tier_pending.store(!pending.is_empty(), Ordering::Release);
                        false
                    }
                    Some(_) => true,
                    None => false,
                };
                if !has_other_pending || tier.load(expert) == record {
                    tier.store(expert, -1);
                }
            }
        }
    }

    /// Flush all deferred `LandingMap::Tier` publishes whose `ready_at <= frontier`.
    /// Caller holds `self.state`.
    fn flush_deferred_tier(&self, frontier: Step) {
        if !self.deferred_tier_pending.load(Ordering::Acquire) {
            return;
        }
        let mut pending = self.deferred_tier.lock().expect("deferred tier map");
        pending.retain(|&(_, expert), entry| {
            if entry.ready_at <= frontier {
                entry.tier.store(expert, entry.record);
                false
            } else {
                true
            }
        });
        self.deferred_tier_pending.store(!pending.is_empty(), Ordering::Release);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("watcher steps")
    }

    /// The load's events, which every host job of streaming waits on.
    pub(in crate::experts) fn events(&self) -> &Arc<Events> {
        &self.events
    }

    /// The routing record step `sequence` owns while it runs.
    fn slot(&self, sequence: Step) -> usize {
        (sequence % self.flight as u64) as usize
    }

    /// The group step `sequence` began in where it is scratch-served
    /// ([`ScratchGroup`], its one maker); none where it is served otherwise.
    pub(in crate::experts) fn scratch_group(&self, sequence: Step) -> Option<ScratchGroup> {
        let mut state = self.lock();
        let (first, group) = state.group(sequence);
        group.is_scratch().then_some(ScratchGroup { first, steps: group.steps })
    }

    /// Group `group`'s merge set size at streamed layer `layer`.
    pub(super) fn merges_of(&self, group: Step, layer: usize) -> usize {
        let state = self.lock();
        state.groups.get(&group).map_or(1, |begun| match &begun.kind {
            GroupKind::Decode => begun.steps as usize,
            GroupKind::Grouped { merges, .. } => merges.get(layer).copied().unwrap_or(begun.steps as usize),
        })
    }

    /// Group `group`'s first active chain place at streamed layer `layer` (`0`
    /// when every step of the group runs `layer`; `> 0` when leading prompt
    /// chunks stopped early at `windowed_tail`).
    pub(super) fn first_place_of(&self, group: Step, layer: usize) -> usize {
        let state = self.lock();
        state.groups.get(&group).map_or(0, |begun| match &begun.kind {
            GroupKind::Decode => 0,
            GroupKind::Grouped { first_places, .. } => first_places.get(layer).copied().unwrap_or(0),
        })
    }

    /// Record each streamed layer's first active chain place for prompt group
    /// `group` before its blocks are submitted to the device.
    pub(super) fn set_group_first_places(&self, group: Step, first_places: Vec<usize>) {
        let mut state = self.lock();
        if let Some(begun) = state.groups.get_mut(&group) {
            if let GroupKind::Grouped { first_places: dst, .. } = &mut begun.kind {
                *dst = first_places;
            }
        }
    }

    /// Step `sequence`'s group and when it began.
    fn begun(&self, sequence: Step) -> (Step, Instant) {
        let mut state = self.lock();
        let (first, group) = state.group(sequence);
        (first, group.begun)
    }

    /// Step `sequence` ended, by whichever exit, its failure forgotten, and
    /// the frontier advanced past it where it was the least step running:
    /// `ended` takes its group with its group reads record, where it was the
    /// group's last step to end and the group holds one, and the first
    /// sequence of the earliest group not every step of which has ended
    /// (every group before it has), before anything between flights can
    /// observe the step's end. The record is free once `ended` has read it.
    fn end(&self, sequence: Step, ended: impl FnOnce(Option<EndedReads>, Step)) {
        let mut state = self.lock();
        let owner = state.slots[self.slot(sequence)].take();
        assert_eq!(owner.map(NonZeroU64::get), Some(sequence), "an ending step owns its routing record");
        state.failed.remove(&sequence);
        state.windows.remove(&sequence);
        let State { ended: above, frontier, .. } = &mut *state;
        above.insert(sequence);
        let before = *frontier;
        while above.remove(frontier) {
            *frontier += 1;
        }
        if *frontier != before {
            let new_frontier = *frontier;
            self.frontier.store(new_frontier, Ordering::Release);
            self.flush_deferred_tier(new_frontier);
        }
        let (first, group) = state.group(sequence);
        group.ended += 1;
        let steps = group.steps;
        let prompt = group.is_prompt();
        let pulsed = group.pulsed;
        let held = match (&mut group.kind, group.ended == steps) {
            (GroupKind::Grouped { reads, merges, .. }, true) => reads.take().map(|record| (record, merges.clone())),
            (GroupKind::Decode, _) | (GroupKind::Grouped { .. }, false) => None,
        };
        state.running -= 1;
        if state.running == 0 {
            state.last_ended = Some(Instant::now());
        }
        if pulsed {
            state.pulsed_running -= 1;
            state.sync_pulse(&self.pulse);
        }
        state.forget();
        let earliest = state
            .groups
            .iter()
            .find(|(_, group)| group.ended < group.steps)
            .map_or(state.last + 1, |(&first, _)| first);
        let (record, reads) = held
            .map(|(GroupRecord(record), merges)| (GroupRecord(record), EndedReads { first, steps, record, merges, prompt }))
            .unzip();
        ended(reads, earliest);
        state.records.extend(record);
        drop(state);
        self.events.notify();
    }

    /// The request at layer `layer` of step `sequence` in the device's
    /// order, of a bank of `layers` layers: its front's point
    /// ([`Begun::front`]), and the layer runs before it.
    pub(in crate::experts) fn at(&self, sequence: Step, layer: usize, layers: usize) -> At {
        self.lock().at(sequence, layer, layers)
    }

    /// The point of layer `layer` of step `sequence` of group `group`
    /// (which may name the step after the group's last) that its pass
    /// there reaches, read now: the start of the device's order for a
    /// group forgotten, every step of which ended.
    pub(super) fn point(&self, group: Step, layer: usize, sequence: Step) -> Point {
        self.lock().pass_point(group, layer, sequence)
    }

    /// The point past every layer of every step of group `group`, read
    /// now: the start of the device's order for a group forgotten, every
    /// step of which ended.
    pub(in crate::experts) fn after(&self, group: Step) -> Point {
        self.lock().groups.get(&group).map_or(Point::START, |begun| begun.after(group))
    }

    /// `write` given the steps yet to resolve each layer with the device
    /// known at `progress` ([`Unresolved`]), under the lock every step
    /// begins under: a map entry it stores from [`Unresolved::from`] is read
    /// by every step that has yet to resolve its layer, begun or not.
    pub(in crate::experts) fn unresolved<T>(&self, progress: Point, write: impl FnOnce(&Unresolved) -> T) -> T {
        let state = self.lock();
        write(&Unresolved { state: &state, point: progress, maps_at_begin: self.maps_at_begin() })
    }

    /// The device parked at `point` (a decode request at its layer), of a
    /// bank of `layers` layers ([`Park`]): each layer's exact first step yet
    /// to resolve it, never pushed past a running group
    /// ([`Unresolved::from`]'s rule is a mapping's alone).
    pub(in crate::experts) fn park(&self, point: Point, layers: usize) -> Park {
        let state = self.lock();
        Park {
            point,
            unresolved: (0..layers).map(|layer| ParkFrom(state.first_unresolved(point, layer))).collect(),
            earlier: (0..layers).map(|layer| state.unresolved_before(point, layer)).collect(),
        }
    }

    /// Whether every step of `[from, until)` has passed `layer` (its pass
    /// there lies before `progress`) or ended, read now: an entry of the
    /// layer mapped for those steps and unmapped is then read by none, so
    /// its record is reused. Steps not yet begun read what was stored
    /// before they begin. A group's steps pass a layer in sequence order, so each group
    /// running in the range is past where its last step there not ended is.
    pub(in crate::experts) fn served(&self, from: Step, until: Step, layer: usize, progress: Point) -> bool {
        self.lock().served(from, until, layer, progress)
    }

    /// Like [`Self::unbegun`], also exposing a [`Park`] at `(progress, layers)`
    /// and a lock-free `is_served` predicate evaluated against the
    /// already-locked [`State`] so callers holding `&Unbegun` can compute
    /// per-layer exact unresolved unmap steps and check
    /// `served(from, unmap_until, layer, progress)` without re-acquiring the
    /// `Steps` mutex.
    pub(in crate::experts) fn unbegun_with_served<T>(
        &self,
        progress: Point,
        layers: usize,
        write: impl FnOnce(&Unbegun, &Park, &dyn Fn(Step, Step, usize, Point) -> bool) -> T,
    ) -> T {
        let state = self.lock();
        let at = Unbegun::of(&state, self.maps_at_begin());
        let park = Park {
            point: progress,
            unresolved: (0..layers).map(|layer| ParkFrom(state.first_unresolved(progress, layer))).collect(),
            earlier: (0..layers).map(|layer| state.unresolved_before(progress, layer)).collect(),
        };
        let is_served = |from: Step, until: Step, layer: usize, progress: Point| {
            state.served(from, until, layer, progress)
        };
        write(&at, &park, &is_served)
    }

    /// Whether `step` has already passed `layer` (its pass there lies strictly
    /// before `progress`) or ended; `false` while `step` has not yet begun
    /// (e.g. a future step staged during a draft window).
    pub(in crate::experts) fn step_served(&self, step: Step, layer: usize, progress: Point) -> bool {
        let state = self.lock();
        if step < state.frontier || state.ended.contains(&step) {
            return true;
        }
        if step > state.last {
            return false;
        }
        let first = state.groups.range(..=step).next_back().map_or(step, |(&first, _)| first);
        state.groups.range(first..=step).all(|(&group, begun)| {
            !(group..group + begun.steps).contains(&step)
                || Point { piece: begun.pass(layer).piece, layer, sequence: step, group } < progress
        })
    }

    /// The first group the device is not past at `progress`: the earlier
    /// of `progress`'s own and the first whose last piece it is not past
    /// (one it runs inside, cut in before that one's later layers).
    pub(super) fn first_unpassed(&self, progress: Point) -> Step {
        let state = self.lock();
        let unpassed = state.groups.iter().find(|&(&first, begun)| begun.after(first) > progress).map(|(&first, _)| first);
        unpassed.map_or(progress.group, |first| first.min(progress.group))
    }

    /// Retire the groups whose every step is below `frontier`: the device
    /// is past them. The point past the latest of them in the device's
    /// order, read before any is forgotten.
    pub(super) fn retire_groups(&self, frontier: Step) -> Option<Point> {
        let mut state = self.lock();
        let mut past = None::<Point>;
        for (&first, group) in &mut state.groups {
            if first + group.steps <= frontier {
                group.retired = true;
                past = past.max(Some(group.after(first)));
            }
        }
        state.forget();
        past
    }

    /// Whether a scratch-served group's lease is out ([`State::lending`]),
    /// as of now: what a choice made outside the steps' lock reads, which
    /// [`Unbegun::lending`] confirms under it.
    pub(in crate::experts) fn lending(&self) -> bool {
        self.lock().lending()
    }

    /// The step begun in flight whose low word is `low` ([`low_word`]): the
    /// step a word that carries only its low word names. The steps from the
    /// frontier to the last begun are fewer than the routing records (a step
    /// begins only once the step a flight before it ended), far fewer than
    /// 2^32, so at most one has it; none where that step has ended, or none
    /// such has begun.
    pub(in crate::experts) fn of_low_word(&self, low: i32) -> Option<Step> {
        let state = self.lock();
        let span = state.frontier..=state.last;
        let step = (state.last & !u64::from(u32::MAX)) | u64::from(low as u32);
        [step, step.wrapping_sub(1 << 32)]
            .into_iter()
            .find(|step| span.contains(step) && !state.ended.contains(step))
    }

    /// [`Self::at`] of the step not ended whose low word is `low`
    /// ([`Self::of_low_word`]), read under one lock so the step cannot end
    /// and be forgotten between naming it and reading its position.
    pub(in crate::experts) fn at_low_word(&self, low: i32, layer: usize, layers: usize) -> Option<At> {
        let mut state = self.lock();
        let span = state.frontier..=state.last;
        let step = (state.last & !u64::from(u32::MAX)) | u64::from(low as u32);
        let sequence = [step, step.wrapping_sub(1 << 32)]
            .into_iter()
            .find(|step| span.contains(step) && !state.ended.contains(step))?;
        Some(state.at(sequence, layer, layers))
    }

    /// The frontier: the least step not yet ended, every step below it
    /// ended by whichever exit, so the device runs none of them. A record
    /// unmapped from a step on is reusable once the frontier reaches it.
    pub(in crate::experts) fn frontier(&self) -> Step {
        self.frontier.load(Ordering::Acquire)
    }

    /// The first step not yet begun (`last + 1`), read under the steps' lock.
    /// When a background growth queues a device-ordered slab table repoint
    /// (`moves::submit`) on the compute queue and reads `next_unbegun()`
    /// immediately afterwards, every step `< ready_at` may have been submitted
    /// ahead of the repoint while every step `>= ready_at` is guaranteed to
    /// begin and submit after it; once `frontier() >= ready_at`, no running
    /// step can observe the stale `pool.absent` table entry.
    pub(in crate::experts) fn next_unbegun(&self) -> Step {
        self.lock().last + 1
    }

    /// Whether step `step` has ended, by whichever exit: below the
    /// frontier, or above it and ended out of order.
    pub(in crate::experts) fn ended(&self, step: Step) -> bool {
        let state = self.lock();
        step < state.frontier || state.ended.contains(&step)
    }

    /// `write` given the first step not yet begun, under the lock every step
    /// begins under: no step begins until it returns, so every step from
    /// that one on is queued after what it stores (a map entry's FROM or
    /// UNTIL, `experts::map`).
    pub(in crate::experts) fn unbegun<T>(&self, write: impl FnOnce(&Unbegun) -> T) -> T {
        write(&Unbegun::of(&self.lock(), self.maps_at_begin()))
    }

    /// `write` given the frontier and the first step not yet begun, read
    /// together under the lock every step begins and ends under: every step
    /// in between is in flight, so they are at most the flight apart.
    pub(in crate::experts) fn unbegun_beside_frontier<T>(&self, write: impl FnOnce(Step, &Unbegun) -> T) -> T {
        let state = self.lock();
        write(state.frontier, &Unbegun::of(&state, self.maps_at_begin()))
    }

    /// Whether step `last` is the last begun: no group began after its own.
    pub(super) fn latest(&self, last: Step) -> bool {
        self.lock().last == last
    }

    /// Whether a running group is a prompt group's, however it is served
    /// (scratch or resident): its steps run many at once.
    pub(super) fn prompt_running(&self) -> bool {
        self.lock().groups.values().any(|group| group.is_prompt() && group.ended < group.steps)
    }

    /// Whether any running group is a decode/verify group (not a prompt group).
    pub(super) fn decode_running(&self) -> bool {
        self.lock().groups.values().any(|group| !group.is_prompt() && group.ended < group.steps)
    }

    /// Steps through `last` begun, each a group of one run whole, where a
    /// test plays them without launches: what an entry stored from the
    /// first step not yet begun is stored from.
    #[cfg(test)]
    pub(in crate::experts) fn begin_through(&self, last: Step) {
        while self.lock().last < last {
            self.begin_group(1, None);
        }
    }

    /// A group of `count` steps begun, where a test plays it without
    /// launches, cut in `before` a running group's layer where given
    /// ([`Shared::begin_cut_in`]): its first step.
    #[cfg(test)]
    pub(in crate::experts) fn begin_group(&self, count: u64, before: Option<(Step, usize)>) -> Step {
        let mut state = self.lock();
        let first = state.last + 1;
        let pieces = state.open(first, count, before);
        let begun = Begun {
            steps: count,
            pieces,
            ended: 0,
            begun: Instant::now(),
            retired: false,
            work: LaunchWork::Generation,
            kind: GroupKind::Decode,
            pulsed: true,
        };
        state.groups.insert(first, begun);
        state.last = first + count - 1;
        state.running += count as usize;
        state.pulsed_running += count as usize;
        state.sync_pulse(&self.pulse);
        first
    }

    /// A scratch-served prompt group of `count` steps begun, where a test
    /// plays it without launches: its first step.
    #[cfg(test)]
    pub(in crate::experts) fn begin_scratch_group(&self, count: u64) -> Step {
        let first = self.begin_group(count, None);
        let mut state = self.lock();
        let group = state.groups.get_mut(&first).expect("just-begun group");
        group.work = LaunchWork::Prompt;
        group.kind = GroupKind::Grouped { reads: None, merges: Vec::new(), first_places: Vec::new(), scratch: true };
        first
    }

    /// Claim slot ownership for test-played step `sequence` so `while_owned`
    /// authorizes exchange answers for it.
    #[cfg(test)]
    pub(in crate::experts) fn own_played(&self, sequence: Step) {
        let mut state = self.lock();
        let idx = self.slot(sequence);
        state.slots[idx] = Some(NonZeroU64::new(sequence).expect("sequences begin at one"));
    }

    /// Step `sequence` of a group a test began ([`Self::begin_group`])
    /// ended: the frontier advanced past it where it was the least
    /// running.
    #[cfg(test)]
    pub(in crate::experts) fn end_played(&self, sequence: Step) {
        let mut state = self.lock();
        let State { ended, frontier, .. } = &mut *state;
        ended.insert(sequence);
        while ended.remove(frontier) {
            *frontier += 1;
        }
        let frontier = *frontier;
        self.frontier.store(frontier, Ordering::Release);
        self.flush_deferred_tier(frontier);
        let pulsed = {
            let group = state.group(sequence).1;
            group.ended += 1;
            group.pulsed
        };
        state.running -= 1;
        if state.running == 0 {
            state.last_ended = Some(Instant::now());
        }
        if pulsed {
            state.pulsed_running -= 1;
            state.sync_pulse(&self.pulse);
        }
    }

    /// The steps that may hold a request now: from the frontier through
    /// the last begun.
    pub(super) fn live(&self) -> std::ops::Range<Step> {
        let state = self.lock();
        state.frontier..state.last + 1
    }

    pub(super) fn in_flight(&self) -> usize {
        self.lock().running
    }

    /// Run `work` on step `sequence`'s slot (its routing records, its
    /// slot of a layer's answers) while the step owns it, under the lock
    /// its begin and end take: the slot is the step's alone until it ends,
    /// and the next step of the slot begins only after, so neither the
    /// device (whose route of a step runs only once it began) nor an answer
    /// writes another step's words there while `work` runs. What `work`
    /// returned, or none, running nothing, once the step ended.
    pub(in crate::experts) fn while_owned<T>(&self, sequence: Step, work: impl FnOnce(&Owned) -> T) -> Option<T> {
        let state = self.lock();
        (state.slots[self.slot(sequence)].map(NonZeroU64::get) == Some(sequence)).then(|| work(&Owned { sequence }))
    }

    pub(super) fn fail(&self, sequence: Step, reason: String) {
        self.fail_rows(sequence, FailedRows::Every, reason);
    }

    /// How the work at `point` ended, read under one lock: its step and
    /// every earlier step of its group, whose scratch rounds converted
    /// experts it may read (a seed copies them), running still, or all
    /// ended whole, or one tainted. A step is tainted before it ends
    /// (`ExpertStep::drop`), so one read ended carries its taint. In a
    /// scratch-served merged prompt group, any tainted step of the group
    /// taints the group's shared scratch window.
    pub(super) fn ending(&self, point: Point) -> crate::experts::directory::Ending {
        use crate::experts::directory::Ending;
        let state = self.lock();
        let steps = point.group..=point.sequence;
        let ended = steps.clone().all(|sequence| sequence < state.frontier || state.ended.contains(&sequence));
        let taint_range = state
            .groups
            .get(&point.group)
            .filter(|group| group.is_scratch())
            .map_or(point.group..point.sequence + 1, |group| point.group..point.group + group.steps);
        match (ended, state.tainted.range(taint_range).next().is_some()) {
            (false, _) => Ending::Running,
            (true, false) => Ending::Ended,
            (true, true) => Ending::Tainted,
        }
    }

    /// The steps sharing expiry fate with `sequence` (its whole scratch-served
    /// prompt group, whose merged passes read the shared scratch window
    /// populated by all steps of the group; otherwise `sequence` alone), and
    /// whether any of those steps is already recorded as tainted.
    pub(super) fn expiry_scope(&self, sequence: Step) -> (std::ops::Range<Step>, bool) {
        let state = self.lock();
        let range = state
            .groups
            .range(..=sequence)
            .next_back()
            .filter(|(&first, group)| sequence - first < group.steps && group.is_scratch())
            .map_or(sequence..sequence + 1, |(&first, group)| first..first + group.steps);
        let tainted = state.tainted.range(range.clone()).next().is_some();
        (range, tainted)
    }

    /// Residency is past every group before `group`: their taints are done
    /// with.
    pub(super) fn untaint_before(&self, group: Step) {
        self.lock().tainted.retain(|&sequence| sequence >= group);
    }

    /// Step `sequence`'s runs serve its streamed layers from `layer` on over
    /// a window of its rows starting at batch row `first`.
    pub(super) fn window(&self, sequence: Step, layer: usize, first: usize) {
        self.lock().windows.insert(sequence, (layer, first));
    }

    /// The batch rows of step `sequence` that rows `rows` of its request at
    /// `layer` are: past the window the layer is served over
    /// ([`Self::window`]). Every failure a request's rows name reaches the
    /// step through this one translation.
    fn batch_rows(&self, sequence: Step, layer: usize, rows: &BTreeSet<usize>) -> BTreeSet<usize> {
        let first = match self.lock().windows.get(&sequence) {
            Some(&(from, first)) if layer >= from => first,
            _ => 0,
        };
        rows.iter().map(|row| first + row).collect()
    }

    /// Step `sequence`'s request at `layer` failed for `reason` at its rows
    /// `rows`: the step's batch rows they are ([`Self::batch_rows`]) fail.
    pub(super) fn fail_request_rows(&self, sequence: Step, layer: usize, rows: &BTreeSet<usize>, reason: String) {
        self.fail_rows(sequence, FailedRows::Only(self.batch_rows(sequence, layer, rows)), reason);
    }

    /// Step `sequence`'s `rows` fail for `reason` (beside any that failed
    /// before, whose reason is kept).
    fn fail_rows(&self, sequence: Step, rows: FailedRows, reason: String) {
        let mut state = self.lock();
        match state.failed.remove(&sequence) {
            Some((failed, first)) => state.failed.insert(sequence, (failed.and(rows), first)),
            None => state.failed.insert(sequence, (rows, reason)),
        };
    }

    /// Between flights (no step runs), `then`, an event; why not while
    /// steps run, which the owner rules out by asking only in a gap
    /// (`Shared::in_gap`).
    pub(super) fn between_flights(&self, then: impl FnOnce()) -> Result<(), String> {
        let state = self.lock();
        if state.running != 0 {
            return Err(format!("a bank resize while {} steps run", state.running));
        }
        then();
        drop(state);
        self.events.notify();
        Ok(())
    }

    /// `write` while no step runs, under the lock every step begins under:
    /// no step begins until it returns, so every run encoded after it reads
    /// what it wrote (the policy words, `Residency::publish_policy`). None
    /// while steps run.
    pub(super) fn while_idle<T>(&self, write: impl FnOnce() -> T) -> Option<T> {
        let state = self.lock();
        (state.running == 0).then(write)
    }

    /// Whether no step runs, as of now.
    pub(super) fn idle(&self) -> bool {
        self.lock().running == 0
    }

    /// How long the load has been continuously idle since the last step ended,
    /// or `None` while any step is running. Returns `Some(Duration::MAX)`
    /// before any step has ever ended so idle-debounced work proceeds at once
    /// right after load.
    pub(super) fn idle_since_end(&self) -> Option<std::time::Duration> {
        let state = self.lock();
        if state.running > 0 {
            return None;
        }
        Some(state.last_ended.map_or(std::time::Duration::MAX, |t| t.elapsed()))
    }

    /// Whether a running group is scratch-served: its requests may come
    /// whatever its layers hold.
    pub(super) fn scratch_running(&self) -> bool {
        self.lock().groups.values().any(|group| group.is_scratch() && group.ended < group.steps)
    }

    /// Snapshot of the earliest running scratch-served prompt group
    /// `(first_step, steps, ended, frontier)` for lock-free prefill liveness
    /// monitoring, or `None` when no scratch-served group is running.
    pub(super) fn active_scratch_group(&self) -> Option<(Step, u64, u64, Step)> {
        let state = self.lock();
        let (&first, group) = state
            .groups
            .iter()
            .find(|(_, group)| group.is_scratch() && group.ended < group.steps)?;
        Some((first, group.steps, group.ended, state.frontier))
    }

    /// The steps' state, for the exchange's watchdog: the frontier, the
    /// last begun, those running and ended above the frontier, each group
    /// begun, and the failures recorded.
    pub(in crate::experts) fn describe(&self) -> String {
        let state = self.lock();
        let groups = state
            .groups
            .iter()
            .map(|(first, group)| {
                format!(
                    "{first}: {} steps, {} ended, began {:?} ago, retired {}, scratch {}",
                    group.steps,
                    group.ended,
                    group.begun.elapsed(),
                    group.retired,
                    group.is_scratch()
                )
            })
            .collect::<Vec<_>>();
        format!(
            "frontier {}, last begun {}, running {}, ended above the frontier {:?}; groups [{}]; failed {:?}",
            state.frontier,
            state.last,
            state.running,
            state.ended,
            groups.join("; "),
            state.failed.iter().map(|(step, (_, reason))| (step, reason)).collect::<Vec<_>>(),
        )
    }
}

impl Shared {
    /// Begin the next group of steps of `launches`' rows, in sequence
    /// order: a chain's launches, which the device runs layer-major, or one
    /// step; `scratch` says whether they are scratch-served, read where no
    /// publication of the whole words runs (they are published while no
    /// step runs, under this lock), so what it reads of them holds until
    /// the group ends. A scratch-served group's lease of the lent records
    /// is out from its begin, under this lock, until it retires
    /// ([`State::lending`]): it waits on nothing, as no promotion copies
    /// into a lent record. Each streamed layer's merge set comes with them: the
    /// priced one (`Telemetry::merge_sets`) for a scratch-served group, the
    /// whole group otherwise. A group with a grouped step takes a group reads
    /// record from the pool, one for each group the queue can have in
    /// flight (`FlightDepth::groups`), zeroed for its steps' places before any
    /// is queued. No group begins beyond the steps in flight (`Steps::flight`):
    /// each step's routing record, its sequence's modulo them, then holds
    /// until the step ends. Each launch comes with its step; why the group
    /// cannot begin comes with the launches. The group runs after every
    /// group begun before it: one piece, its own.
    pub fn begin<L>(
        self: &Arc<Self>,
        launches: Chain<L>,
        route: impl Fn(&L) -> StepRoute,
        work: impl Fn(&L) -> LaunchWork,
        serving: impl FnOnce() -> Result<GroupServing, String>,
    ) -> Result<(Chain<(L, ExpertStep)>, Vec<usize>), (String, Chain<L>)> {
        self.open(launches, route, work, serving, None)
    }

    /// [`Self::begin`] a group cut in before layer `layer` of running group
    /// `group` (a decode step run between two layers of a prompt chain):
    /// it runs after that group's runs before the layer and its fronts and
    /// fills at the layer, and before its passes from the layer on, which
    /// become a piece of their own behind it (`Piece`), in the one lock its
    /// begin takes, so no point of it is read before the cut. Its runs are
    /// submitted before any of that group's from the layer on, and that
    /// group's piece is the latest submitted (no group but those cut in
    /// before it began since); any other cut is an invariant violation.
    pub fn begin_cut_in<L>(
        self: &Arc<Self>,
        launches: Chain<L>,
        route: impl Fn(&L) -> StepRoute,
        work: impl Fn(&L) -> LaunchWork,
        serving: impl FnOnce() -> Result<GroupServing, String>,
        (group, layer): (Step, usize),
    ) -> Result<(Chain<(L, ExpertStep)>, Vec<usize>), (String, Chain<L>)> {
        self.open(launches, route, work, serving, Some((group, layer)))
    }

    /// Begin the next group of `launches` ([`Self::begin`]), cut in
    /// `before` a running group's layer where given
    /// ([`Self::begin_cut_in`]).
    fn open<L>(
        self: &Arc<Self>,
        launches: Chain<L>,
        route: impl Fn(&L) -> StepRoute,
        work: impl Fn(&L) -> LaunchWork,
        serving: impl FnOnce() -> Result<GroupServing, String>,
        before: Option<(Step, usize)>,
    ) -> Result<(Chain<(L, ExpertStep)>, Vec<usize>), (String, Chain<L>)> {
        // A step beginning where none runs is a pipeline's break: the
        // policy words staged are written first, so its runs read them.
        self.write_staged();
        let grouped = launches.iter().any(|launch| route(launch) == StepRoute::Grouped);
        let group_work = match launches.iter().any(|launch| work(launch) == LaunchWork::Prompt) {
            true => LaunchWork::Prompt,
            false => LaunchWork::Generation,
        };
        let begun = (|| -> Result<_, String> {
            let count = launches.len() as u64;
            let mut state = self.steps.lock();
            if launches.len() > self.steps.flight {
                return Err(format!("a group of {} steps exceeds the {} routing records", launches.len(), self.steps.flight));
            }
            // Retirement names the sequence after the last one begun, so
            // that one must be representable too.
            let first = state
                .last
                .checked_add(1)
                .filter(|first| first.checked_add(count).is_some())
                .ok_or("the load's step sequences are exhausted")?;
            for sequence in first..first + count {
                if let Some(held) = state.slots[self.steps.slot(sequence)] {
                    return Err(format!("step {sequence}'s routing record is still owned by step {held}"));
                }
            }
            let mode = serving()?;
            let scratch = mode.scratch;
            let pulsed = !mode.all_whole;
            assert!(grouped || !scratch, "a decode group is never scratch-served");
            let record = match grouped {
                false => None,
                true => {
                    let record = state
                        .records
                        .pop()
                        .ok_or("a group of grouped steps begun beyond the groups the queue holds in flight")?;
                    self.telemetry.clear_reads(record.0, launches.len());
                    Some(record)
                }
            };
            let merges = if scratch {
                self.telemetry
                    .merge_sets(self.priced().as_deref(), self.passes().as_deref(), self.notice(), launches.len())
            } else {
                vec![launches.len(); self.telemetry.layer_count()]
            };
            let (index, kind) = match record {
                None => (None, GroupKind::Decode),
                Some(record) => (Some(record.0), GroupKind::Grouped { reads: Some(record), merges: merges.clone(), first_places: Vec::new(), scratch }),
            };
            // Known to the watcher before any of its steps' requests can be.
            let pieces = state.open(first, count, before);
            state.groups.insert(
                first,
                Begun {
                    steps: count,
                    pieces,
                    ended: 0,
                    begun: Instant::now(),
                    retired: false,
                    work: group_work,
                    kind,
                    pulsed,
                },
            );
            for sequence in first..first + count {
                state.slots[self.steps.slot(sequence)] = Some(NonZeroU64::new(sequence).expect("sequences begin at one"));
            }
            state.last = first + count - 1;
            state.running += launches.len();
            if pulsed {
                state.pulsed_running += launches.len();
                state.sync_pulse(&self.steps.pulse);
            }
            Ok((first, index, merges))
        })();
        let (first, index, merges) = match begun {
            Ok(begun) => begun,
            Err(error) => return Err((error, launches)),
        };
        // A grouped generation group (e.g. a verification or batched decode
        // wider than the decode form) never calls `ExpertStep::decoding`, yet
        // `Telemetry::group_read` feeds its reads as `Fed::TargetDecode` at its last
        // step (`first + count - 1`): register that step on the clock now,
        // before any later step can begin and register a higher sequence.
        if grouped && group_work == LaunchWork::Generation && launches.iter().all(|launch| route(launch) == StepRoute::Grouped) {
            self.register_step(
                first + launches.len() as u64 - 1,
                crate::experts::horizon::Advance::Known(crate::experts::horizon::Tokens::new(1.0)),
                &[],
            );
        }
        // Known to serving before any of its steps' requests can be.
        self.steps.events.notify();
        // Each launch's step, in chain order from `first`. The admission
        // owns every sequence no step owns yet: should mapping a launch
        // unwind, it ends them, so none keeps its routing record.
        let mut admission = Admission { shared: self, next: first, remaining: launches.len() };
        let steps = launches.map(|launch| {
            let work = work(&launch);
            let step_route = route(&launch);
            let form = match step_route {
                StepRoute::Grouped => StepForm::Grouped { prompt_routes: None },
                StepRoute::Decode => StepForm::Decode(DecodeStep {
                    domain: DecodeDomain::TargetDecode,
                    launch: None,
                    recorded: None,
                    // A decode step issues a site flight, through which one of
                    // the executor's workers polls the site's requests: none
                    // where no layer's split leaves the CPU features, nor while
                    // every sited layer is whole, which asks the CPU nothing.
                    _flight: self
                        .sites_served
                        .load(std::sync::atomic::Ordering::Acquire)
                        .then(|| self.compute.flight())
                        .flatten(),
                    // A decode step on its flight's stamp times its blocks by
                    // the lines it begins under, once they are priced.
                    sampled: self.telemetry.samples(admission.next).then(|| self.priced()).flatten(),
                }),
                StepRoute::DraftDecode => StepForm::Decode(DecodeStep {
                    domain: DecodeDomain::DraftDecode,
                    launch: None,
                    recorded: None,
                    _flight: self
                        .sites_served
                        .load(std::sync::atomic::Ordering::Acquire)
                        .then(|| self.compute.flight())
                        .flatten(),
                    sampled: self.telemetry.samples(admission.next).then(|| self.priced()).flatten(),
                }),
            };
            let step = ExpertStep {
                work,
                reads: index,
                sequence: admission.next,
                shared: self.clone(),
                form,
                resize_generation: self.telemetry.resize_generation(),
                ending: Ending::Unrun,
            };
            admission.remaining -= 1;
            admission.next += 1;
            (launch, step)
        });
        Ok((steps, merges))
    }
}

/// A step the watcher serves, from before its first launch is queued until
/// it ends: `complete`d once the device is past it, or dropped when nothing
/// will take its outputs. Either ends it, so the watcher stops serving when
/// no step runs.
#[must_use = "a step's completion is how its read failures reach its sequences"]
pub(crate) struct ExpertStep {
    sequence: Step,
    /// Its launch's work, a prompt's or generation's.
    work: LaunchWork,
    /// Its group's group reads record, of a group with a grouped step.
    reads: Option<usize>,
    shared: Arc<Shared>,
    form: StepForm,
    /// `Telemetry::resize_generation` snapshotted when this step began, so a
    /// pass whose wall time spanned a bank resize does not poison `Passes`.
    resize_generation: u64,
    /// How it ends, as the interest ledger is told ([`Ending`]).
    ending: Ending,
}

/// A step's route form and its form-specific state: a grouped step carries
/// none; a decode step owns its launch, recording flag, site flight, and
/// block-timing sample lines.
/// Per-row prompt routes exported from grouped prefill (`SplitValues::crossing.routes`)
/// to seed `TokenRoutes` before decode step 1.
pub(crate) struct PromptRoutes {
    pub(crate) tokens: Box<[crate::operation::TokenId]>,
    pub(crate) row_requests: Box<[Option<crate::operation::RequestId>]>,
    pub(crate) layer_routes: Vec<Vec<u16>>,
    pub(crate) selected: usize,
}

enum StepForm {
    Grouped { prompt_routes: Option<PromptRoutes> },
    Decode(DecodeStep),
}

/// Typed decode domain derived at step admission from [`StepRoute`] and carried
/// to completion and ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeDomain {
    /// Target-model decode step: registered on the target token clock and fed
    /// to target `Shadows`.
    TargetDecode,
    /// Banked draft-model decode step (`StepRoute::DraftDecode`): updates
    /// shared `Reuse` ranking and decode accounting without advancing or
    /// consulting the target token clock or `Shadows`.
    DraftDecode,
}

struct DecodeStep {
    /// Typed decode domain derived at admission (`TargetDecode` vs `DraftDecode`).
    domain: DecodeDomain,
    /// Its decode launch's rows and context.
    launch: Option<DecodeLaunch>,
    recorded: Option<Recording>,
    /// The site flight a decode step issues while it runs, where the load
    /// has site work.
    _flight: Option<crate::experts::compute::Flight>,
    /// The lines a sampled decode step's blocks are timed by
    /// (`Telemetry::samples`), decided as it begins; none of a step not
    /// sampled.
    sampled: Option<Arc<[ExpertLines]>>,
}

/// How a step ends, as the interest ledger is told
/// (`interest::Told::Ended`): never run on the device, or completed (it
/// ran, whatever its outputs), with a decode step's routing.
enum Ending {
    Unrun,
    Completed {
        decode: Option<DecodeRouting>,
        prompt: Option<PromptRoutes>,
    },
}

/// A completed decode step's routing (`interest::Told::Completed`): at each
/// streamed layer the experts its exact rows chose, its front rows' guess
/// kinds, actual physical row count dispatched (including front rows), and
/// per-layer post-site `(gpu_host_misses, cpu_sited)` counts.
pub(super) struct DecodeRouting {
    pub(super) chose: Vec<Vec<crate::experts::interest::Chosen>>,
    pub(super) guesses: Option<u32>,
    pub(super) row_experts: Vec<Vec<(u8, u16)>>,
    pub(super) physical_rows: u64,
    pub(super) layer_misses: Vec<(u64, u64)>,
}

/// A step whose load counts its decode (`Stack::live`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Recording;

/// Timing of a completed target step as the domain observed it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepTiming {
    /// When the target submission itself finished (before any chained front
    /// head launch completed), used for depth-0 passes so `T(0)` measures pure
    /// plain target decode without front-head latency.
    pub(crate) target_ended: Instant,
    /// Whether the target submission alone was timed (not `Timed::Untimed`: no
    /// cold prep, graph recording, resize, or cover transition).
    pub(crate) target_timed: bool,
    /// Whether the full step including any front head launch was timed.
    pub(crate) timed: bool,
}

impl StepTiming {
    pub(crate) fn measured(target_ended: Instant, target_timed: bool, timed: bool) -> Self {
        Self { target_ended, target_timed, timed }
    }

    pub(crate) fn timed_now() -> Self {
        Self { target_ended: Instant::now(), target_timed: true, timed: true }
    }

    pub(crate) fn untimed() -> Self {
        Self { target_ended: Instant::now(), target_timed: false, timed: false }
    }
}

/// A step completed: its launch's work, when its group began, its domain
/// timing, and how its route feeds it.
pub(super) struct CompletedStep {
    pub(super) work: LaunchWork,
    pub(super) begun: Instant,
    pub(super) resized: bool,
    pub(super) timing: StepTiming,
    pub(super) route: CompletedRoute,
}

/// How a completed step is fed: a grouped step, whose reads its group's
/// passes recorded (fed when the group ends), or a decode step, fed from its
/// routing record.
pub(super) enum CompletedRoute {
    Grouped,
    Decode(Decoded),
}

/// The guessed rows of a decode launch: none (`Plain`), front rows
/// (`Front`, STEP_FRONT's bits: bit r where row r is a front row), or
/// The guessed rows of a decode launch: disjoint bitmasks of acceptable
/// verify rows (`acceptable`) and trailing front rows (`front`, `STEP_FRONT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GuessedRows {
    pub(super) acceptable: u32,
    pub(super) front: u32,
}

impl GuessedRows {
    /// The bitmask of all guessed rows (front or acceptable), 0 if plain.
    pub(super) fn mask(self) -> u32 {
        self.acceptable | self.front
    }

    /// The bitmask of front rows (STEP_FRONT's bits), 0 if none.
    pub(super) fn front(self) -> u32 {
        self.front
    }

    /// Whether this launch runs any acceptable verify rows.
    pub(super) fn verifies(self) -> bool {
        self.acceptable != 0
    }
}

/// A decode launch: its rows; the mean tokens its rows that read (all
/// but its front rows, whose reads are a later step's) read (`tokens`);
/// and its guessed rows ([`GuessedRows`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct DecodeLaunch {
    pub(super) rows: usize,
    /// Its rows' requests and positions, the first `rows` ([`Self::placed`]).
    placed: [(RequestId, u64); VERIFY_ROWS as usize],
    pub(super) tokens: u64,
    pub(super) guessed: GuessedRows,
}

impl DecodeLaunch {
    /// Each row's request and position, rows in order: what a recording
    /// load records it at (`RouteRecorder::record`).
    pub(super) fn placed(&self) -> &[(RequestId, u64)] {
        &self.placed[..self.rows]
    }

    /// Its front rows (STEP_FRONT's bits: bit r where row r is a front row),
    /// 0 of a launch without front rows.
    pub(super) fn front(&self) -> u32 {
        self.guessed.front()
    }

    /// Its depth: the most guessed rows it ran a sequence, front or
    /// acceptable, the longest run of them (each sequence's follow its
    /// exact row, `decode_rows`), 0 of a launch of none.
    pub(super) fn depth(&self) -> usize {
        let (mut guessed, mut depth) = (self.guessed.mask(), 0);
        while guessed != 0 {
            guessed &= guessed << 1;
            depth += 1;
        }
        depth
    }

    /// Whether its passes are verify passes: it ran acceptable rows.
    pub(super) fn verifies(&self) -> bool {
        self.guessed.verifies()
    }
}

/// A decode step completed: how its load records it, its launch, its
/// group, and the lines its blocks were
/// sampled by, where they were.
pub(super) struct Decoded {
    pub(super) domain: DecodeDomain,
    pub(super) recording: Option<Recording>,
    pub(super) launch: Option<DecodeLaunch>,
    pub(super) group: Step,
    pub(super) sampled: Option<Arc<[ExpertLines]>>,
}

impl ExpertStep {
    /// The sequence the step's runs set the step word to (`routed_step`).
    pub fn sequence(&self) -> Step {
        self.sequence
    }

    /// Its group where it is scratch-served ([`Steps::scratch_group`]).
    pub(crate) fn scratch_group(&self) -> Option<ScratchGroup> {
        self.shared.steps.scratch_group(self.sequence)
    }

    /// Whether the step's runs time their blocks, each whose ends are
    /// marked (`Telemetry::samples`).
    pub fn samples(&self) -> bool {
        matches!(&self.form, StepForm::Decode(decode) if decode.sampled.is_some())
    }

    /// The group reads record its group's passes write their reads to
    /// (`BankPart::GroupReads`), of a group with a grouped step.
    pub fn group_reads(&self) -> Option<usize> {
        self.reads
    }

    /// The step's decode launch: its `rows` ([`DecodeRow`]), each at its
    /// position, of its request's pass, and, an ahead row, its
    /// [`AheadOf`]; then the `padding` rows its class runs past them, which
    /// the device masks out via STEP_ROWS so they never resolve, request, or
    /// publish choices: the interest ledger
    /// learns them before the launch is
    /// queued (`interest::Told::Began`), by which the rings' rows name the
    /// step their names are for and the request whose pass ran them. Its
    /// front rows (those that only run ahead, which their route resolves to
    /// skip what the step does not hold, `resolve`) are STEP_FRONT's bits.
    /// Each ahead row is noted on the read timeline (`ahead_row`: its
    /// request, index and passes to exact), the key a pass's record joins
    /// its guess's verdict by (`Shared::decided`). It is counted at the mean
    /// context of its rows that are not front rows (`Stack::live`), so rows
    /// of several sequences at their own depths take theirs, not the first
    /// row's, and a front row, whose reads are a later step's, takes none.
    /// Its class counts its sequences by their exact rows, one each, and
    /// takes their mean history alone: a verification's acceptable rows are
    /// rows of its sequence, not sequences of their own.
    pub fn decoding(mut self, rows: impl ExactSizeIterator<Item = DecodeRow>, padding: usize) -> Self {
        let StepForm::Decode(decode) = &mut self.form else {
            panic!("a grouped step has no decode launch (`Self::guessing`)");
        };
        assert_eq!(decode.domain, DecodeDomain::TargetDecode, "a draft decode step has no target decode launch");
        let count = rows.len();
        assert!(count > 0, "a decode launch runs a row");
        assert!((count + padding) as u64 <= magnitude_kernels::constants::VERIFY_ROWS, "a decode launch of {count} rows and {padding} padding");
        let (mut front, mut acceptable, mut reading, mut tokens, mut sequences) = (0u32, 0u32, 0u64, 0u64, 0u32);
        let mut verifying = [RequestId(0); VERIFY_ROWS as usize];
        let mut verifying_requests = 0usize;
        let rows = rows.collect::<Box<[_]>>();
        for (index, row) in rows.iter().enumerate() {
            let fronted = row.ahead.is_some_and(|ahead| ahead.front());
            let accepts = row.ahead.is_some_and(|ahead| !ahead.front());
            front |= u32::from(fronted) << index;
            acceptable |= u32::from(accepts) << index;
            if accepts && !verifying[..verifying_requests].contains(&row.request) {
                verifying[verifying_requests] = row.request;
                verifying_requests += 1;
            }
            if !fronted {
                reading += 1;
                tokens += row.position + 1;
            }
            sequences += u32::from(row.ahead.is_none());
            if let Some(ahead) = row.ahead {
                seismic_io::timeline::note(
                    seismic_io::timeline::Kind::Noted("ahead_row"),
                    self.sequence,
                    (row.request.0 as i64, i64::from(ahead.row()), i64::from(ahead.exact_in())),
                );
            }
        }
        let mut placed = [(RequestId(0), 0); VERIFY_ROWS as usize];
        for (at, row) in placed.iter_mut().zip(rows.iter()) {
            *at = (row.request, row.position);
        }
        // Every pass runs its exact row in its launch (`AheadOf::new`), so a
        // launch has a sequence, and a row that reads.
        assert!(sequences > 0, "a decode launch of {count} rows runs no exact row");
        debug_assert_eq!(front & acceptable, 0, "a row cannot be both front and acceptable");
        let guessed = GuessedRows { acceptable, front };
        if self.work == LaunchWork::Generation {
            let advance = if guessed.verifies() {
                crate::experts::horizon::Advance::Pending { requests: verifying_requests as u32 }
            } else {
                crate::experts::horizon::Advance::Known(crate::experts::horizon::Tokens::new(1.0))
            };
            self.shared.register_step(self.sequence, advance, &verifying[..verifying_requests]);
        }
        self.shared.tell(crate::experts::interest::Told::Began { step: self.sequence, launch: crate::experts::interest::Launched::Decode { rows, padding } });
        decode.launch = Some(DecodeLaunch { rows: count, placed, tokens: tokens / reading, guessed });
        self
    }

    /// Its grouped launch's passes of `requests` run rows ahead (a
    /// verification wider than the decode form): the interest ledger
    /// learns them before the launch is queued (`interest::Told::Began`),
    /// so each awaits its verdict by this step, as a decode launch's does.
    /// Its rows name nothing ahead. Nothing is told of a launch without
    /// one (a prompt chunk's).
    pub fn guessing(self, requests: impl Iterator<Item = RequestId>) -> Self {
        assert!(matches!(self.form, StepForm::Grouped { .. }), "a decode launch's rows ahead are its rows' (`Self::decoding`)");
        let requests = requests.collect::<Box<[_]>>();
        if !requests.is_empty() {
            self.shared.tell(crate::experts::interest::Told::Began { step: self.sequence, launch: crate::experts::interest::Launched::Grouped(requests) });
        }
        self
    }

    /// Attach per-row prompt routes exported from grouped prefill to this
    /// grouped step so completion emits `Told::PromptRoutes` to `NameLedger`.
    pub fn with_prompt_routes(mut self, routes: PromptRoutes) -> Self {
        if let StepForm::Grouped { prompt_routes } = &mut self.form {
            *prompt_routes = Some(routes);
        }
        self
    }

    /// Its front rows (STEP_FRONT's bits): none but of a decode launch
    /// that has them.
    pub fn front(&self) -> u32 {
        match &self.form {
            StepForm::Decode(decode) => decode.launch.map_or(0, |launch| launch.front()),
            StepForm::Grouped { .. } => 0,
        }
    }

    /// The step's load counts its decode.
    pub fn recorded(mut self, recording: Recording) -> Self {
        if let StepForm::Decode(decode) = &mut self.form {
            decode.recorded = Some(recording);
        }
        self
    }

    /// The device has completed the step: the watcher retires its fills,
    /// and why its requests failed, if one did, is returned. A step
    /// not [`Self::recorded`] (a load's
    /// warm-up's) is fed to the stack but not counted. Once the watcher has
    /// stopped serving every step completes with why.
    pub fn complete(self) -> Result<(), StepFailure> {
        self.complete_with(StepTiming::timed_now())
    }

    /// Like [`Self::complete`], passing the domain's [`StepTiming`] so
    /// untimed cold/graph-recording steps never enter `Passes` and depth-0
    /// passes time to target completion rather than chained front-head finish.
    pub(crate) fn complete_with(mut self, timing: StepTiming) -> Result<(), StepFailure> {
        let shared = &self.shared;
        let (group, begun) = shared.steps.begun(self.sequence);
        let mut prompt = None;
        let route = match &mut self.form {
            StepForm::Grouped { prompt_routes } => {
                prompt = prompt_routes.take();
                CompletedRoute::Grouped
            }
            StepForm::Decode(decode) => CompletedRoute::Decode(Decoded {
                domain: decode.domain,
                recording: decode.recorded.take(),
                launch: decode.launch,
                group,
                sampled: decode.sampled.take(),
            }),
        };
        let resized = self.resize_generation != shared.telemetry.resize_generation();
        let completion = CompletedStep { work: self.work, begun, resized, timing, route };
        let sequence = self.sequence;
        // Told as the step ends, once its group's reads are feedable.
        let decode = match shared.telemetry.complete_step(&shared.steps, sequence, completion, &|layer| shared.compute.sited(layer, sequence), shared.priced().as_deref()) {
            Ok(routed) => routed,
            Err(error) => {
                shared.failed_completion(error);
                None
            }
        };
        self.ending = Ending::Completed { decode, prompt };
        if let Some(reason) = shared.life.ended() {
            shared.cancel_verify(self.sequence);
            return Err(StepFailure::Watcher(reason));
        }
        let read = shared.steps.lock().failed.remove(&self.sequence);
        let both = |first: (FailedRows, String), second: (FailedRows, String)| {
            (first.0.and(second.0), format!("{}; {}", first.1, second.1))
        };
        let site = shared.compute.take_site_failure(self.sequence).map(|failure| {
            let layers = failure.rows.keys().map(usize::to_string).collect::<Vec<_>>().join(", ");
            let rows = failure
                .rows
                .iter()
                .flat_map(|(&layer, rows)| shared.steps.batch_rows(self.sequence, layer, rows))
                .collect();
            (
                FailedRows::Only(rows),
                format!(
                    "the CPU site failed step {}'s tier-served choices at streamed layers {layers} ({})",
                    self.sequence,
                    failure.reasons.join("; ")
                ),
            )
        });
        // A step a wait of which ended on its still pulse ran on without
        // that answer: it is interrupted, to be re-run.
        if self.expired() {
            shared.steps.interrupted.fetch_add(1, Ordering::AcqRel);
            shared.cancel_verify(self.sequence);
            return Err(StepFailure::Interrupted(format!(
                "a wait of step {} ended on its still pulse before its answer (the host's pulse beat late)",
                self.sequence
            )));
        }
        match (read, site) {
            (None, None) => Ok(()),
            (Some((rows, reason)), None) => {
                shared.cancel_verify(self.sequence);
                Err(StepFailure::Read { rows, reason })
            }
            (None, Some((rows, reason))) => {
                shared.cancel_verify(self.sequence);
                Err(StepFailure::Site { rows, reason })
            }
            (Some(read), Some(site)) => {
                shared.cancel_verify(self.sequence);
                let (rows, reason) = both(read, site);
                Err(StepFailure::Read { rows, reason })
            }
        }
    }

    /// The device is past the step, whose runs its chain's submission
    /// refused: nothing of it is fed (its records hold what no run of it
    /// wrote) and it ends uncompleted. Why the watcher stopped serving, if
    /// it did.
    pub fn refuse(self) -> Result<(), StepFailure> {
        match self.shared.life.ended() {
            Some(reason) => Err(StepFailure::Watcher(reason)),
            None => Ok(()),
        }
    }
}

impl Drop for ExpertStep {
    /// The step has ended: it is no longer in flight, and a failure of it
    /// no consumer took is forgotten. One a wait of which ended on its still
    /// pulse is tainted first, so its seeds are never mapped, whether or not
    /// anything took its outputs: the device is past it, as every exit
    /// drains its issued work first ([`Self::expired`]).
    fn drop(&mut self) {
        if self.expired() {
            self.shared.steps.lock().tainted.insert(self.sequence);
        }
        let ending = std::mem::replace(&mut self.ending, Ending::Unrun);
        if matches!(ending, Ending::Unrun) && !std::thread::panicking() {
            self.shared.cancel_verify(self.sequence);
        }
        self.shared.end_step(self.sequence, ending);
    }
}

impl ExpertStep {
    /// Whether a wait of the step ended on its still pulse before its
    /// answer (`Parks::expired`), read once the device is past the step: as
    /// it completes, or as it drops, by whichever exit; the device runs
    /// nothing of a step once it has ended, since its submission's owner
    /// drains the work it issued before releasing the step (this module's
    /// rule), and a step never queued requested nothing, so none of its
    /// waits stored an expiry.
    fn expired(&self) -> bool {
        let (range, tainted) = self.shared.steps.expiry_scope(self.sequence);
        tainted || range.into_iter().any(|sequence| self.shared.parks.expired(sequence))
    }
}

/// The sequences a group admitted that no [`ExpertStep`] owns yet, ended
/// should their mapping unwind.
struct Admission<'a> {
    shared: &'a Arc<Shared>,
    next: Step,
    remaining: usize,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        for sequence in (self.next..).take(self.remaining) {
            self.shared.end_step(sequence, Ending::Unrun);
        }
    }
}

impl Shared {
    /// Step `sequence` has ended. Submission owners drain issued work before
    /// releasing a step: its parks retire before its routing record is free
    /// for another sequence.
    fn end_step(&self, sequence: Step, ending: Ending) {
        self.parks.retire(sequence);
        self.telemetry.end_step(sequence);
        // A group is fed only once its every step has ended, its passes'
        // reads with it: residency's thread feeds it before its next turn,
        // which is where a shrink between flights ranks its reads
        // (`resize::plan`), and before which this end's event wakes it.
        self.steps.end(sequence, |reads, ended| {
            if let Some(reads) = reads {
                self.telemetry.group_read(reads);
            }
            self.telemetry.ended(ended);
        });
        let completed = matches!(ending, Ending::Completed { .. });
        if let Ending::Completed { decode, prompt } = ending {
            if let Some(DecodeRouting { chose, guesses, row_experts, physical_rows, layer_misses }) = decode {
                self.tell(crate::experts::interest::Told::Completed {
                    step: sequence,
                    chose,
                    guesses,
                    row_experts,
                    physical_rows,
                    layer_misses,
                });
            }
            if let Some(PromptRoutes { tokens, row_requests, layer_routes, selected }) = prompt {
                self.tell(crate::experts::interest::Told::PromptRoutes {
                    tokens,
                    row_requests,
                    layer_routes,
                    selected,
                });
            }
        }
        // Told once the steps know it ended, so a ring of it read after this
        // is drained finds it ended (`Steps::of_low_word`).
        self.tell(crate::experts::interest::Told::Ended { step: sequence, completed });
    }
}

#[cfg(test)]
impl ExpertStep {
    /// A step whose request failed for `reason`, of steps shared with no
    /// watcher and no layer: what a failed expert read leaves a step with,
    /// for the domain's failure tests.
    pub fn failed(reason: &str) -> Self {
        let step = Self::unwatched();
        step.shared.steps.fail(step.sequence, reason.to_owned());
        step
    }

    /// A decode step of steps shared with no watcher and no layer: what a
    /// fixture's flight runs in, for the domain's tests of what it tells
    /// its bank by the step.
    pub fn unwatched() -> Self {
        let shared = Self::unbanked(FlightDepth::PIPELINED, 1);
        let begun = shared.begin(Chain::one(()), |_| StepRoute::Decode, |_| LaunchWork::Generation, || Ok(GroupServing::streamed(false)));
        let ((_, step), _) = begun.map_err(|(error, _)| error).unwrap().0.split_first();
        shared.register_step(
            step.sequence,
            crate::experts::horizon::Advance::Known(crate::experts::horizon::Tokens::new(1.0)),
            &[],
        );
        step
    }

    /// Probe whether this step's shared watcher currently has zero running
    /// steps (`Steps::idle`), matching `ExpertBank::execute_shrink(SyncReclaim)`.
    #[cfg(test)]
    pub(crate) fn idle_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static {
        let shared = Arc::clone(&self.shared);
        move || shared.steps_idle()
    }

    /// A watcher's shared state of no layer, of `places` chain places flying
    /// at `flights`, on the CPU, whose kernels park.
    pub(crate) fn unbanked(flights: FlightDepth, places: u64) -> Arc<Shared> {
        use super::{Extents, Life, ResizeHandoff, Telemetry};
        use crate::planning::RegionWords;
        let words = RegionWords {
            choices: 0,
            rounds: 1,
            flight: flights.steps(places),
            sites: flights.steps(1),
        };
        let extents = Extents {
            widest: 0,
            windows: 1,
            window_rounds: 1,
            pass_launches: 1,
            round_records: 1,
            words,
            selected: 1,
            decode_rows: 1,
            demand: 1,
            placer: crate::planning::Placer::Tier,
            tier_copy_dma: false,
            recording: false,
        };
        let steps = Arc::new(Steps::new(flights, places, crate::experts::exchange::Pulse::new()));
        let events = steps.events().clone();
        let behind = crate::planning::FlightDepth::PIPELINED.steps(crate::experts::DEPTHS as u64) as usize + crate::experts::DEPTHS;
        let time = crate::experts::horizon::Time::new(&[vec![1]], behind);
        Arc::new(Shared {
            steps,
            time: time.clone(),
            pending_verify: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            telemetry: Telemetry::new(
                &[],
                super::telemetry::GroupReadWords { layers: Vec::new(), places: 1 },
                extents,
                Arc::new(std::sync::atomic::AtomicU64::new(0)),
                None,
                Arc::new(std::sync::atomic::AtomicU64::new(0)),
                Vec::new(),
                None,
                crate::experts::reuse::Reuse::ranking(&[], &[], &[], time),
                Vec::new(),
                false,
            ),
            // No ledger drains it: what it is told is dropped.
            told: std::sync::mpsc::channel().0,
            lend: Default::default(),
            covers: Default::default(),
            resizing: ResizeHandoff::new(),
            traffic_held: Default::default(),
            traffic_quiet: Default::default(),
            backing: Default::default(),
            joins: super::Joins::new(),
            life: Life::new(),
            // An executor of no thread and no site layer.
            sites_served: std::sync::atomic::AtomicBool::new(true),
            compute: crate::experts::HostCompute::start(Vec::new(), &crate::experts::ComputeThreads::unplaced(Vec::new()))
                .unwrap()
                .handle(),
            // Parks of no layer, on the CPU's timeline: kernels wait in
            // place, so nothing registers.
            parks: {
                let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu)
                    .unwrap();
                Arc::new(super::Parks::new(seismic::Timeline::new(&cpu).unwrap(), Vec::new(), events))
            },
            landings: Default::default(),
            priced: std::sync::Mutex::new(None),
            passes: std::sync::Mutex::new(None),
            prices: std::sync::Mutex::new(None),
            settled: Default::default(),
            transport: crate::experts::transport::ExpertTransport::new_registry_only(),
            read_line: None,
            policy: Default::default(),
            mirror: None,
            overflow: Arc::new(crate::experts::overflow::HostOverflow::empty()),
            promoted: Default::default(),
            copy: std::sync::Mutex::new(None),
        })
    }
}

#[cfg(test)]
mod slot_tests {
    use super::*;

    fn begin(shared: &Arc<Shared>, labels: &[usize]) -> Vec<ExpertStep> {
        let mut chain = Chain::one(labels[0]);
        for &label in &labels[1..] { chain.push(label); }
        let steps: Vec<ExpertStep> = shared
            .begin(chain, |_| StepRoute::Decode, |_| LaunchWork::Generation, || Ok(GroupServing::streamed(false)))
            .map_err(|(error, _)| error).unwrap().0.into_iter().map(|(_, step)| step).collect();
        for step in &steps {
            shared.register_step(
                step.sequence,
                crate::experts::horizon::Advance::Known(crate::experts::horizon::Tokens::new(1.0)),
                &[],
            );
        }
        steps
    }

    /// The load's traffic is held while any hold stands: each holder
    /// releases only its own, and one that panics releases its own as it
    /// unwinds.
    #[test]
    fn each_traffic_hold_releases_only_its_own() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 2);
        let (claim, tool) = (shared.hold_traffic(), shared.hold_traffic());
        drop(claim);
        assert!(shared.traffic_held(), "a second holder's hold stands");
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _panicking = shared.hold_traffic();
            panic!("a holder panics");
        }));
        assert!(unwound.is_err());
        assert!(shared.traffic_held(), "the panicking holder released only its own");
        drop(tool);
        assert!(!shared.traffic_held(), "every hold released");
    }

    /// A request that failed names its rows within the window its layer is
    /// served over: from the windowed layer on, its step's failed batch rows
    /// are the window's from its first row; before it, the rows themselves.
    #[test]
    fn a_failed_requests_rows_are_its_steps_batch_rows() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 2);
        let step = begin(&shared, &[0]).pop().unwrap();
        let sequence = step.sequence();
        shared.window(sequence, 2, 4);
        let rows = |rows: &[usize]| rows.iter().copied().collect::<BTreeSet<_>>();
        shared.steps.fail_request_rows(sequence, 1, &rows(&[0]), "before the window".into());
        shared.steps.fail_request_rows(sequence, 3, &rows(&[0, 1]), "in the window".into());
        let failed = shared.steps.lock().failed.get(&sequence).cloned();
        assert_eq!(failed, Some((FailedRows::Only(rows(&[0, 4, 5])), "before the window".to_owned())));
    }

    /// A CPU site failure names its request's rows, which its step's window
    /// at that layer places in the batch as a file read's are: from the
    /// windowed layer on, the window's from its first row; before it, the
    /// rows themselves.
    #[test]
    fn a_site_failures_rows_are_its_steps_batch_rows() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 2);
        let step = begin(&shared, &[0]).pop().unwrap();
        let sequence = step.sequence();
        shared.window(sequence, 2, 4);
        let rows = |rows: &[usize]| rows.iter().copied().collect::<BTreeSet<_>>();
        shared.compute.fail_site(sequence, 1, rows(&[0]));
        shared.compute.fail_site(sequence, 3, rows(&[0, 1]));
        match step.complete() {
            Err(StepFailure::Site { rows: failed, .. }) => assert_eq!(failed, FailedRows::Only(rows(&[0, 4, 5]))),
            outcome => panic!("a step its site failed completed {:?}", outcome.map(|_| ())),
        }
    }

    /// A step still running keeps its routing record however many later
    /// steps end first: a sequence landing on it is refused, untouched.
    #[test]
    fn routing_records_stay_owned_without_fifo_completion() {
        for flight in [1, 2, 5] {
            let shared = ExpertStep::unbanked(FlightDepth::SERIAL, flight as u64);
            let mut initial = begin(&shared, &(0..flight).collect::<Vec<_>>());
            let live = initial.pop().unwrap();
            drop(initial);
            for label in 0..flight - 1 {
                drop(begin(&shared, &[label]));
            }
            let (last, running, slots) = {
                let state = shared.steps.lock();
                (state.last, state.running, state.slots.clone())
            };
            for _ in 0..3 {
                let refused = shared.begin(Chain::one(91usize), |_| StepRoute::Decode, |_| LaunchWork::Generation,
                    || panic!("a refused admission prepares nothing"));
                let (error, labels) = match refused { Err(refused) => refused, Ok(_) => panic!("a live record overwritten") };
                assert!(error.contains("routing record"), "{error}");
                assert_eq!(labels.into_iter().collect::<Vec<_>>(), [91]);
                let state = shared.steps.lock();
                assert_eq!((state.last, state.running, &state.slots), (last, running, &slots));
            }
            drop(live);
            assert_eq!(shared.steps.in_flight(), 0);
            drop(begin(&shared, &[92]));
            assert_eq!(shared.steps.lock().last, last + 1);
        }
    }

    /// The frontier is the least step not yet ended, whatever the exit: a
    /// later step ending first moves it nowhere, and the earlier one's drop
    /// moves it past both.
    #[test]
    fn the_frontier_is_the_least_step_not_yet_ended() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 4);
        let mut steps = begin(&shared, &[0, 1, 2]).into_iter();
        let (first, second, third) = (steps.next().unwrap(), steps.next().unwrap(), steps.next().unwrap());
        let start = first.sequence();
        assert_eq!(shared.steps.frontier(), start);
        third.complete().unwrap();
        second.refuse().unwrap();
        assert_eq!(shared.steps.frontier(), start, "later steps ended out of order");
        assert!(!shared.steps.ended(start) && shared.steps.ended(start + 2));
        drop(first);
        assert_eq!(shared.steps.frontier(), start + 3, "a dropped step ends too");
    }

    /// A word that carries a step's low word names the step in flight with
    /// it, across a 2^32 boundary, and none once that step has ended.
    #[test]
    fn a_low_word_names_its_step_in_flight() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 4);
        {
            let mut state = shared.steps.lock();
            state.last = (1 << 32) - 2;
            state.frontier = (1 << 32) - 1;
        }
        let steps = begin(&shared, &[0, 1]);
        let (below, above) = (steps[0].sequence(), steps[1].sequence());
        assert_eq!((below, above), ((1 << 32) - 1, 1 << 32));
        assert_eq!(shared.steps.of_low_word(low_word(below)), Some(below));
        assert_eq!(shared.steps.of_low_word(low_word(above)), Some(above));
        assert_eq!(shared.steps.of_low_word(low_word(above + 1)), None, "not begun");
        drop(steps);
        assert_eq!(shared.steps.of_low_word(low_word(below)), None, "ended");
    }

    /// Mapping a launch that unwinds ends every admitted sequence.
    #[test]
    fn an_unwinding_admission_frees_its_routing_records() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 3);
        let calls = std::cell::Cell::new(0);
        let mut launches = Chain::one(0usize);
        launches.push(1);
        launches.push(2);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = shared.begin(launches, |_| {
                calls.set(calls.get() + 1);
                // The grouped scan routes all three; then the second mapping panics.
                if calls.get() == 5 { panic!("second step mapping"); }
                StepRoute::Decode
            }, |_| LaunchWork::Generation, || Ok(GroupServing::streamed(false)));
        }));
        assert!(unwind.is_err());
        assert_eq!(shared.steps.in_flight(), 0);
        assert!(shared.steps.lock().slots.iter().all(Option::is_none));
        drop(begin(&shared, &[99]));
    }

    /// The sequence after the last one begun, which retirement names, stays
    /// representable.
    #[test]
    fn admission_keeps_the_retirement_watermark_representable() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 1);
        shared.steps.lock().last = Step::MAX - 2;
        drop(begin(&shared, &[1]));
        assert_eq!(shared.steps.lock().last, Step::MAX - 1);
        let (reason, launches) = match shared.begin(Chain::one(2usize), |_| StepRoute::Decode, |_| LaunchWork::Generation,
            || panic!("sequence refusal precedes preparation")) {
            Err(error) => error, Ok(_) => panic!("an unrepresentable watermark admitted"),
        };
        assert!(reason.contains("exhausted"));
        assert_eq!(launches.into_iter().collect::<Vec<_>>(), [2]);
    }

    /// Begin a prompt group of one step, `scratch`-served, and end it: the
    /// steps it began, or why it could not begin.
    fn prompt(shared: &Arc<Shared>, scratch: bool) -> Result<usize, String> {
        shared
            .begin(Chain::one(0usize), |_| StepRoute::Grouped, |_| LaunchWork::Prompt, || Ok(GroupServing::streamed(scratch)))
            .map(|(steps, _)| steps.len())
            .map_err(|(error, _)| error)
    }

    #[test]
    fn whole_group_does_not_activate_pulse_while_streamed_group_does() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 4);
        assert_eq!(shared.steps.lock().pulsed_running, 0);

        let whole_steps = shared
            .begin(
                Chain::one(0usize),
                |_| StepRoute::Decode,
                |_| LaunchWork::Generation,
                || Ok(GroupServing { scratch: false, all_whole: true }),
            )
            .map_err(|(error, _)| error)
            .unwrap()
            .0;
        assert_eq!(shared.steps.lock().running, 1);
        assert_eq!(shared.steps.lock().pulsed_running, 0, "whole group must not activate pulse");
        drop(whole_steps);
        assert_eq!(shared.steps.lock().running, 0);
        assert_eq!(shared.steps.lock().pulsed_running, 0);

        let streamed_steps = shared
            .begin(
                Chain::one(1usize),
                |_| StepRoute::Decode,
                |_| LaunchWork::Generation,
                || Ok(GroupServing::streamed(false)),
            )
            .map_err(|(error, _)| error)
            .unwrap()
            .0;
        assert_eq!(shared.steps.lock().running, 1);
        assert_eq!(shared.steps.lock().pulsed_running, 1, "streamed group must activate pulse");
        drop(streamed_steps);
        assert_eq!(shared.steps.lock().running, 0);
        assert_eq!(shared.steps.lock().pulsed_running, 0);
    }

    /// A scratch-served group's lease is out from its begin until the
    /// device is past it ([`State::lending`]), read alike outside the
    /// steps' lock and under it, and it begins at once, waiting on no
    /// record; a group that serves no scratch puts none out.
    #[test]
    fn a_scratch_served_group_lends_from_its_begin_until_it_retires() {
        let shared = ExpertStep::unbanked(FlightDepth::SERIAL, 4);
        assert_eq!(prompt(&shared, false), Ok(1), "a group serving no scratch begins at once");
        assert!(!shared.steps.lending(), "and lends nothing");
        shared.steps.retire_groups(shared.steps.frontier());
        assert_eq!(prompt(&shared, true), Ok(1), "a scratch-served group begins at once");
        assert!(shared.steps.lending(), "its lease is out from its begin");
        assert!(shared.steps.unbegun(Unbegun::lending), "under the steps' lock too");
        shared.steps.retire_groups(shared.steps.frontier());
        assert!(!shared.steps.lending() && !shared.steps.unbegun(Unbegun::lending), "and no longer once it retires");
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;

    /// The streamed layers of a test's bank.
    const LAYERS: usize = 4;

    fn steps() -> Steps {
        Steps::new(FlightDepth::SERIAL, 4, crate::experts::exchange::Pulse::new())
    }

    /// A chain of steps 1 and 2, and a decode step 3 cut in before its
    /// layer 2: the chain's layers 0 and 1, then its fronts at layer 2,
    /// then step 3's every layer, then the chain's passes from layer 2 on.
    fn cut() -> Steps {
        let steps = steps();
        assert_eq!(steps.begin_group(2, None), 1);
        assert_eq!(steps.begin_group(1, Some((1, 2))), 3);
        steps
    }

    /// A group cut in before a layer of another runs between that group's
    /// passes before the layer and those from it on, its fronts there
    /// before it; its runs are counted between them in the device's order,
    /// and a group begun after both follows both.
    #[test]
    fn a_group_cut_in_runs_between_the_layers_it_is_cut_before() {
        let steps = cut();
        let decode = |layer| steps.point(3, layer, 3);
        assert!(steps.point(1, 1, 2) < decode(0), "the chain's layer 1 runs before");
        assert!(decode(LAYERS - 1) < steps.point(1, 2, 1), "its layer 2's passes after");
        assert!(steps.at(2, 2, LAYERS).point < decode(0), "its fronts at layer 2 before");
        assert!(steps.at(1, 3, LAYERS).point > decode(LAYERS - 1), "its fronts past layer 2 after");
        assert!(steps.after(3) < steps.after(1), "the chain ends past the step cut in");
        // Every request's position follows the device's order, the
        // chain's passes at layer 2 (which request nothing) between the
        // step cut in and its fronts at layer 3.
        let order = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3), (1, 3), (2, 3)];
        let positions = order.map(|(sequence, layer)| steps.at(sequence, layer, LAYERS));
        let runs = positions.windows(2).map(|pair| pair[0].runs_until(pair[1])).collect::<Vec<_>>();
        assert_eq!(runs, [1, 1, 1, 1, 1, 1, 1, 3, 1]);
        // A step begun after both follows the chain's last layer.
        let next = steps.begin_group(1, None);
        assert!(steps.point(next, 0, next) > steps.after(1));
        assert!(steps.at(2, 3, LAYERS).runs_until(steps.at(next, 0, LAYERS)) >= 1);
    }

    /// A second group cut in at the same cut runs after the first, the
    /// cut layers behind both.
    #[test]
    fn a_second_group_cut_in_at_one_cut_runs_after_the_first() {
        let steps = cut();
        assert_eq!(steps.begin_group(1, Some((1, 2))), 4);
        assert!(steps.after(3) < steps.point(4, 0, 4));
        assert!(steps.after(4) < steps.point(1, 2, 1));
        assert!(steps.point(1, 1, 2) < steps.point(3, 0, 3));
        assert_eq!(steps.at(3, 3, LAYERS).runs_until(steps.at(4, 0, LAYERS)), 1);
        assert_eq!(steps.at(4, 3, LAYERS).runs_until(steps.at(1, 3, LAYERS)), 3, "past the chain's passes at layer 2");
    }

    /// A park reads every step's resolution from the order: the step cut
    /// in, parked, finds the chain it runs inside unresolved at the layers
    /// past the cut, and every later resolution its own group's or later;
    /// the chain parked before the cut finds the step cut in after its
    /// every layer.
    #[test]
    fn a_park_reads_the_order_of_every_group() {
        let steps = cut();
        let park = steps.park(steps.at(3, 3, LAYERS).point, LAYERS);
        assert!(park.cut_in());
        assert_eq!(park.earlier, [None, None, Some((1, 2)), Some((1, 2))]);
        assert_eq!(park.unresolved, [ParkFrom(4); LAYERS], "the step cut in resolved every layer to its own");
        assert!(!park.frees(2, 0, Step::MAX) && park.frees(2, 3, Step::MAX) && park.frees(1, 0, Step::MAX));
        let chain = steps.park(steps.at(1, 1, LAYERS).point, LAYERS);
        assert!(!chain.cut_in());
        assert_eq!(chain.unresolved, [3, 2, 1, 1].map(ParkFrom), "the step cut in, the chain's next, its first, its first");
        let last = steps.park(steps.at(2, 1, LAYERS).point, LAYERS);
        assert_eq!(last.unresolved, [3, 3, 1, 1].map(ParkFrom));
    }

    /// A park's unmappings are stored from the exact first step yet to
    /// resolve each layer, never pushed past a running scratch-served group,
    /// so no step that resolves a layer after an unmapping reads the record
    /// taken back; a mapping where the device may run anywhere is pushed
    /// past that group, whose requests may be taken before its passes
    /// resolve the map.
    #[test]
    fn a_park_unmaps_from_the_exact_first_unresolved_step_and_a_mapping_past_a_scratch_group() {
        let steps = steps();
        let decode = steps.begin_group(1, None);
        let prompt = steps.begin_group(2, None);
        {
            let mut state = steps.lock();
            let group = state.groups.get_mut(&prompt).expect("the prompt group");
            group.work = LaunchWork::Prompt;
            group.kind = GroupKind::Grouped { reads: None, merges: Vec::new(), first_places: Vec::new(), scratch: true };
        }
        let parked = steps.at(decode, 1, LAYERS).point;
        let park = steps.park(parked, LAYERS);
        assert_eq!(park.unresolved, [prompt, prompt, decode, decode].map(ParkFrom), "the parked step's own from layer 2, the prompt group's below");
        let mapped = steps.unresolved(parked, |unresolved| (0..LAYERS).map(|layer| unresolved.from(layer)).collect::<Vec<_>>());
        assert_eq!(mapped, [MapFrom::at(prompt + 2); LAYERS], "past the prompt group, the first step not yet begun");
    }

    /// A record is served once each step it could serve is past its layer
    /// or ended: the step cut in needs no wait for the chain at a layer
    /// before the cut, nor for the chain's steps below its FROM; the chain's
    /// steps past the cut are past it only once their passes are, or once
    /// they end.
    #[test]
    fn a_record_is_served_once_its_steps_pass_its_layer_or_end() {
        let steps = cut();
        let decoded = steps.after(3);
        assert!(steps.served(1, 4, 1, decoded), "the chain passed layer 1 before the step cut in");
        assert!(!steps.served(1, 4, 2, decoded), "its layer 2 runs after");
        assert!(steps.served(3, 4, 2, decoded), "no chain step is mapped from 3");
        assert!(steps.served(1, 4, 2, steps.point(1, 3, 1)));
        steps.end_played(1);
        steps.end_played(2);
        assert!(steps.served(1, 4, 2, decoded), "ended, the chain reads it no more");
        assert_eq!(steps.first_unpassed(decoded), 1, "while running, the chain was not past");
    }

    /// The first group the device is not past is the chain it runs inside,
    /// before the step cut in; with nothing cut in, its own.
    #[test]
    fn the_first_unpassed_group_is_the_one_run_inside() {
        let steps = cut();
        assert_eq!(steps.first_unpassed(steps.point(3, 2, 3)), 1);
        let whole = self::steps();
        whole.begin_through(4);
        assert_eq!(whole.first_unpassed(Point::whole(3, 1, 3)), 3);
        assert_eq!(whole.first_unpassed(whole.after(3)), 3);
    }

    /// Retiring both, the point past them is the chain's, past the step
    /// cut in.
    #[test]
    fn retiring_past_a_cut_names_the_latest_in_the_order() {
        let steps = cut();
        for step in 1..=3 {
            steps.end_played(step);
        }
        let chain = steps.after(1);
        assert_eq!(steps.retire_groups(4), Some(chain));
        assert_eq!(steps.after(1), Point::START, "a group forgotten is past");
    }

    /// Only the latest piece submitted is cut: a group begun since runs
    /// after it whole, so no group cuts in before it.
    #[test]
    #[should_panic(expected = "is not the latest submitted")]
    fn a_cut_behind_a_later_group_panics() {
        let steps = steps();
        steps.begin_group(2, None);
        steps.begin_group(1, None);
        steps.begin_group(1, Some((1, 2)));
    }

    /// No cut lies before a layer already cut past.
    #[test]
    #[should_panic(expected = "whose last piece runs from layer 2")]
    fn a_cut_before_an_earlier_cut_panics() {
        let steps = cut();
        steps.begin_group(1, Some((1, 1)));
    }
}

//! Serialized ownership of logical generation and one executor resource domain.
//!
//! The owner is the one schedule. Admission is logical: it records a request
//! and replies. Residency, rounds, reclamation and eviction all happen in
//! [`Owner::run`], between flights, where the owner holds the
//! [`StateBindings`] that every binding change requires. The pipeline waits
//! only on its own flight; a request that cannot proceed waits alone, in
//! exactly one [`State`].
use super::{
    domain::{
        DomainFlight, ExecutorDomain, FlightOutcomes, OperationGroup, ResumeState, finish, group,
        requirements, submit_group,
    },
    policy::{
        AvailabilityEpoch, Operation as ScheduledOperation, Phase, Scheduler, Selection,
        ServiceLimits,
    },
    prefix_cache::{
        CachePoint, MIN_BRANCH_GAIN, MIN_PREFIX_HIT, PrefixCache, PrefixCacheCapacity, PrefixPath,
        PrefixRetention,
    },
    protocol::{RequestSnapshot, RoomGrant, RoomRefusal, WorkerReply},
    publication::{
        CapacityResource, ModelUnloadCause, PublicationPermit, PublicationQueue,
        PublicationReceiver, PublicationSender, PublicationWake, PublicationWakeKind, PublishError,
        RequestError, RequestTimings, Retirement, ServiceCapacityError,
    },
    round_driver::{RoundError, lower_round, reconcile_forward},
    serving::ServingCensus,
    worker::{Reread, Wakes},
};
use magnitude_executor::{
    BankResize, BankResized, BankStep, BankTier, DomainError, Followed, HeadPhase, LoadMeasures,
    InvariantError, MemoryReading, StateBytes, StoreAllocation, NativeFamily, SizingTerm,
    SizingTerms, Operation, Outcome, PendingOperationOutcome, PhysicalDecision,
    ProgramFamily, RequestId, ResourceKind, ResourcePlan, StateBindings, SubmitError,
    BuiltForm, FrontGrant, FrontPass, GuessKind, SubmitFailure, WorkKind, Yielded,
};
use magnitude_executor::memory::ledger::{CacheKind, Relief};
use magnitude_family_contracts::PreparedModelInput;
use magnitude_generation::{
    FinishReason, Generation, InputLayout, MethodCheckpoint, MethodChoice, OutputToken,
    PrefixReuse, RoundStart, StartedRound, TimedLaunch,
};

/// Idle cache kinds protected from relief while opening a request in
/// `Service::make_resident`.
fn make_resident_excluded(uses_drafter: bool, needs_vision: bool) -> &'static [CacheKind] {
    match (uses_drafter, needs_vision) {
        (true, true) => &[CacheKind::Drafter, CacheKind::Vision],
        (true, false) => &[CacheKind::Drafter],
        (false, true) => &[CacheKind::Vision],
        (false, false) => &[],
    }
}

/// Cache kinds that must not be evicted while relieving a prompt group's own
/// `provision()` / `submit_group()` capacity shortfall:
/// - a mandatory 1-place `IdleClass` (`CacheKind::GraphSlots`) would only be
///   reallocated identically on retry and livelock;
/// - when binding/restoring an unbound optional drafter head fails ledger
///   admission, `Ledger::admit_or_reclaim` already accounted for all
///   `Reclaim::Backed` `CacheKind::Bank` bytes, so excluding `CacheKind::Bank`
///   avoids thrashing hot expert slots when `free + Bank < drafter_bytes`
///   while still letting `Prefix` / `Spare` / `Vision` relief run and retry
///   `admit_or_reclaim` (which synchronously reclaims `Bank` once total room
///   suffices).
fn group_provision_excluded<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    operations: &[Operation],
) -> &'static [CacheKind] {
    let protect_graph = domain.idle_class_required_by(operations);
    let skip_bank = !domain.head_is_bound() && magnitude_executor::operations_require_head(operations);
    match (protect_graph, skip_bank) {
        (true, true) => &[CacheKind::GraphSlots, CacheKind::Bank],
        (true, false) => &[CacheKind::GraphSlots],
        (false, true) => &[CacheKind::Bank],
        (false, false) => &[],
    }
}
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

/// Where a newly admitted request stops its prefill to retain branch
/// points, and the shared prefix it waits for a live peer to retain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BranchPlan {
    branches: BTreeSet<usize>,
    awaited: Option<(RequestId, usize)>,
}

/// Whether retaining a state at `point` is worth a split prefill chunk and a
/// retained state: a hit, inside the prompt, and at least
/// [`MIN_BRANCH_GAIN`] rows beyond `from`, where the request resumes.
fn worthwhile(point: usize, from: usize, prompt: usize) -> bool {
    point >= MIN_PREFIX_HIT && point >= from + MIN_BRANCH_GAIN && point < prompt
}

/// Plan a branch point at `point` when it is worthwhile over both `from`
/// and the deepest branch point already planned below it.
fn plan_branch(branches: &mut BTreeSet<usize>, point: usize, from: usize, prompt: usize) {
    let below = branches.range(..point).next_back().copied().unwrap_or(0);
    if !branches.contains(&point) && worthwhile(point, from.max(below), prompt) {
        branches.insert(point);
    }
}

/// Plan a declared cache point at `point` when it is a hit inside the prompt
/// beyond `from`, where the request resumes. Unlike a discovered divergence,
/// a declared point is not held to [`MIN_BRANCH_GAIN`]: the host declares it
/// where later requests are expected to diverge, and each turn of a
/// conversation resumes at the point its previous turn declared. A turn
/// shorter than the gain would otherwise retain nothing beyond where it
/// resumed, so every following turn would resume there too and recompute
/// all the turns since.
fn plan_declared(branches: &mut BTreeSet<usize>, point: usize, from: usize, prompt: usize) {
    if point >= MIN_PREFIX_HIT && point > from && point < prompt {
        branches.insert(point);
    }
}

/// Where a peer's prefill stops within the prefix it shares with a new
/// request, up to `shared` rows: its deepest planned point there. That is
/// `shared` itself, or a point fewer than [`MIN_BRANCH_GAIN`] rows below it
/// (such as a declared cache point) that kept `shared` from being planned.
fn peer_stop(branches: &BTreeSet<usize>, shared: usize) -> Option<usize> {
    branches.range(..=shared).next_back().copied()
}

/// The prefix a new request waits for: `in_flight`, the deepest stop a peer
/// is still prefilling toward, when it is worth resuming from over the
/// deepest cached entry (`resumed`) and within [`MIN_BRANCH_GAIN`] rows of
/// the deepest prefix the request shares with a cached path or a peer
/// (`deepest`); otherwise the request plans its own branch. Only an entry is
/// a resume point: a cached path sharing the prefix without an entry ending
/// in it saves the request nothing, so it never stands in for the peer.
fn awaited_prefix(in_flight: usize, deepest: usize, resumed: usize, prompt: usize) -> Option<usize> {
    (worthwhile(in_flight, resumed, prompt) && in_flight + MIN_BRANCH_GAIN > deepest)
        .then_some(in_flight)
}

/// Whether a request outside a round may take the device before a member's
/// queued successor chunk, which would then be discarded: it is unfinished
/// (or still owes its reconciliation) and is not waiting on a prefix that a
/// member computes.
fn competes(request: &Request, status: Status) -> bool {
    !matches!(status, Status::Terminal(_))
        && !matches!(request.state, State::Between(_, Stage::AwaitingPrefix { .. }))
}

/// Where a request's prompt is retained: one row before the prompt end, the
/// deepest point a request with the same prompt can resume from (it must
/// compute the row it samples from). None when that is not an exact input
/// boundary, too short to be a hit, or already retained.
fn prompt_boundary(record: &Record, generation: &Generation) -> Option<usize> {
    let prefix = record.prefix.as_ref()?;
    let boundary = generation.prompt().len().checked_sub(1)?;
    (!prefix.prefill_retained
        && boundary >= MIN_PREFIX_HIT
        && generation.layout().boundary(boundary))
    .then_some(boundary)
}

/// Whether a stopped request's work is retained at `position`, the rows its
/// state reached. A stop lands anywhere in a round, so it is retained only
/// where a request can resume from it: deep enough to be a hit, at an exact
/// input boundary of `layout` (never inside an indivisible media span), and
/// beside a method checkpoint that accounts for the same rows.
fn resumes_from_stop(layout: &InputLayout, position: usize, method: &MethodCheckpoint) -> bool {
    position >= MIN_PREFIX_HIT && layout.boundary(position) && method.accounts_for(position)
}

/// The first position after `position` where the request's prefill stops
/// for the prefix cache: a planned branch point or its prompt boundary.
fn next_stop(record: &Record, generation: &Generation, position: usize) -> Option<usize> {
    let prefix = record.prefix.as_ref()?;
    let branch = prefix.branches.range(position + 1..).next().copied();
    [branch, prompt_boundary(record, generation)]
        .into_iter()
        .flatten()
        .filter(|&stop| stop > position)
        .min()
}

/// The prompt chunks, at most `chunks` of at most `chunk_rows` rows, a lone
/// prefill group's request submits next, when they are known now, so the
/// domain queues them behind this group (a chain, or a pipelined successor;
/// `ExecutorDomain::plan_prompt`). Planning stops at a planned branch or
/// retention point: the chunk ending there is followed by that retention,
/// not planned past.
fn planned_prefill(
    round: &Round,
    operations: &[Operation],
    chunk_rows: usize,
    chunks: usize,
) -> Result<Vec<Operation>, RequestError> {
    let [Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens,
        position,
        ..
    }] = operations
    else {
        return Ok(Vec::new());
    };
    let Some(Member {
        record,
        state: Membership::Started(started),
    }) = round.members.get(request)
    else {
        return Ok(Vec::new());
    };
    let end = position + tokens.len();
    let stop = next_stop(record, started.generation(), *position);
    if stop.is_some_and(|stop| stop <= end) {
        return Ok(Vec::new());
    }
    started
        .planned_prefill(*request, chunk_rows, stop, chunks)
        .map_err(invariant("planned prefill"))
}

/// Whether `operations` are one primed prompt chunk that closes its request's
/// prompt, so its target result publishes before its drafter entry finishes.
/// The prompt's end says so, never the entry's shape: a drafter that enters
/// each row with its successor enters every row of a chunk but a prompt's
/// first.
fn closes_prompt(round: &Round, operations: &[Operation]) -> bool {
    let [Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens,
        position,
        prime: Some(_),
        ..
    }] = operations
    else {
        return false;
    };
    let member = round
        .members
        .get(request)
        .unwrap_or_else(|| panic!("a primed prefill of request {request:?} is not a member of its round"));
    position + tokens.len() == member.state.generation().prompt_end()
}

/// The selection bound `operations` spend: every selected target row, and one
/// per drafting request.
fn selection_charge(operations: &[Operation]) -> usize {
    operations
        .iter()
        .map(|operation| match operation {
            Operation::Forward { .. } => operation.selected_rows(),
            Operation::Head { proposals, .. } => usize::from(!proposals.is_empty()),
            Operation::Encode { .. } => 0,
        })
        .sum()
}

/// Whether `candidate`'s next round is a pass in the form its launch grants
/// (`Generation::chains`): a front pass, entering the MTP head behind it,
/// or a verify pass, entering nothing. A launch's forwards chain all or
/// none (`ExecutorDomain::shares_launch`), and its passes are of the one
/// form its regime prices ([`FrontRows`]), within a chained launch's rows
/// (`ExecutorDomain::chained_rows`), so a decode launch takes the selected
/// requests alike in this with the first.
fn chained(state: &State) -> bool {
    matches!(state, State::Between(generation, Stage::Ready) if generation.chains())
}

/// A decode launch's guessed rows (front-row decode): front rows, or a
/// verify pass's acceptable rows on the chain. A launch may have them only
/// where every request it selected decodes in front passes ([`chained`]),
/// so no request's rows, a drafting request's verify rows among them, are
/// ever held for a guessed row. Such a launch reserves every request
/// before it is priced ([`ReservedRound::reserve`]), so a request turned
/// back, its publication full or closed, is neither counted nor granted:
/// the launch is priced for the requests it builds, by
/// `ExecutorDomain::front_pass`, which owns each pass's form and depth.
/// Every request's round is held to its exact row and its guessed rows, so
/// the launch never holds more rows than its grant counted.
enum FrontRows {
    /// A pass the host builds, every request's in the one `form` its regime
    /// prices: of the requests whose round would run guessed rows
    /// (`Generation::front_guess`; one that would fall back to one row runs
    /// none, and is not counted), which run them and up to how deep, held
    /// to the launch's decode row budget past a row a request
    /// ([`Self::of`]); every other request runs its exact row alone in that
    /// form, so a verify launch's forwards chain none, whether or not any
    /// request is granted a guessed row.
    /// Only a request holding a guess, or drafting its chain first, runs
    /// guessed rows: first those whose first guess is chained, whose chain
    /// of standing guesses a grant continues, then those of the head's
    /// guess alone, each in request order, so a request keeps its guessed
    /// rows from launch to launch while the cap allows, whatever order the
    /// requests are selected in.
    Built {
        form: BuiltForm,
        granted: BTreeMap<RequestId, usize>,
    },
    /// The claim of the pass queued behind the last, whose requests the
    /// launch holds, each at its queued depth: its rows are that pass's,
    /// held to its request's context and a chained launch's rows as it was
    /// queued (`ExecutorDomain::chained_rows`, this launch's budget), its
    /// chain's guesses then idle rows past them, so nothing here reshapes
    /// it.
    Claim(BTreeMap<RequestId, usize>),
}

impl FrontRows {
    /// The guessed rows of a decode launch of the requests it reserved,
    /// each with the kind of the first guess its round would run at the
    /// deepest grant (`passes`), within `rows`, its decode row budget,
    /// `fronts` granting each request's pass given the launch's requests
    /// and those that could front, in the order they take them
    /// (`ExecutorDomain::front_pass`): the claim of the queued pass, or a
    /// pass the host builds, of one form. Of the latter, guessed rows take
    /// rows of the budget beyond their request's one, so a grant is no
    /// deeper than the budget holds past a row a request, and grants stop,
    /// in that order, at the first the rows left do not hold. A launch
    /// reserves no more requests than its rows (`Service::select`), a row
    /// each.
    fn of<E>(
        passes: impl ExactSizeIterator<Item = (RequestId, Option<GuessKind>)>,
        rows: usize,
        fronts: impl FnOnce(&[RequestId], &[RequestId]) -> Result<FrontPass, E>,
    ) -> Result<Self, E> {
        let passes = passes.collect::<Vec<_>>();
        let requests = passes.iter().map(|&(id, _)| id).collect::<Vec<_>>();
        let mut fronted = passes
            .iter()
            .filter_map(|&(id, kind)| Some((kind? != GuessKind::Chained, id)))
            .collect::<Vec<_>>();
        // Chains of standing guesses continued first, then in request
        // order.
        fronted.sort_unstable();
        let fronted = fronted.into_iter().map(|(_, id)| id).collect::<Vec<_>>();
        let (form, depths) = match fronts(&requests, &fronted)? {
            FrontPass::Claim(claim) => return Ok(Self::Claim(claim)),
            FrontPass::Built { form, depths } => (form, depths),
        };
        // The budget past a row a request holds the grants.
        let mut left = rows
            .checked_sub(requests.len())
            .unwrap_or_else(|| panic!("invariant violated: a launch of {rows} rows reserved {} requests", requests.len()));
        let room = left;
        let mut granted = BTreeMap::new();
        for id in fronted {
            let Some(depth) = depths.get(&id).map(|&depth| depth.min(room)).filter(|&depth| depth > 0) else {
                continue;
            };
            if depth > left {
                break;
            }
            left -= depth;
            granted.insert(id, depth);
        }
        Ok(Self::Built { form, granted })
    }

    /// Request `id`'s grant of guessed rows, and the rows its round takes:
    /// its exact row and the guessed rows granted, of a pass the host
    /// builds in the launch's form (up to none, of none), or exactly its
    /// queued depth of the claim. Together they take no more than the rows
    /// the grants were held to ([`Self::of`]), so the depth priced is the
    /// depth built.
    fn grant(&self, id: RequestId) -> (FrontGrant, usize) {
        match self {
            Self::Built { form, granted } => {
                let depth = granted.get(&id).copied().unwrap_or(0);
                (form.grant(depth), 1 + depth)
            }
            Self::Claim(claim) => {
                let depth = *claim
                    .get(&id)
                    .unwrap_or_else(|| panic!("invariant violated: {id:?} builds a claim of the queued pass it is not in"));
                let grant = if claim.values().all(|&d| d == 0) {
                    FrontGrant::Plain
                } else {
                    FrontGrant::Exactly(depth)
                };
                (grant, 1 + depth)
            }
        }
    }
}

/// Whether `generation` is resident, unfinished, and not yet past `position`.
fn prefilling_toward(generation: &Generation, position: usize) -> bool {
    generation.is_resident()
        && generation.finish_reason().is_none()
        && generation.resident_position() < position
}

/// Whether a request outside the pipeline will compute its prompt up to
/// `position`: it prefills toward it now, or it is admitted and unfinished
/// but not yet resident, and its first round prefills from where the cache
/// resumes it (`resumes`), below `position`. A request admitted while an
/// earlier one has not yet started otherwise prefills the shared prefix
/// beside it; one the cache resumes beyond `position` never computes it. A
/// request awaiting a prefix computes nothing until a peer caches it, so
/// waiters never wait on each other.
fn computes_toward(state: &State, position: usize, resumes: impl FnOnce(&Generation) -> usize) -> bool {
    match state {
        State::Between(generation, Stage::NonResident(_)) => {
            generation.finish_reason().is_none() && resumes(generation) < position
        }
        State::Between(_, Stage::AwaitingPrefix { .. }) => false,
        _ => prefilling_toward(state.generation(), position),
    }
}

/// Whether a finished request still owes the prefix cache its reconciliation
/// round: numerical state trails its accepted path.
fn owes_reconciliation(record: &Record, generation: &Generation) -> bool {
    record
        .prefix
        .as_ref()
        .is_some_and(|prefix| prefix.terminal_retention == TerminalRetention::Pending)
        && matches!(
            generation.finish_reason(),
            Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context)
        )
        && generation.pending_reconciliation().is_some()
}

fn ended(generation: &Generation) -> bool {
    matches!(
        generation.finish_reason(),
        Some(FinishReason::Cancelled | FinishReason::Failed)
    )
}

/// Whether a finished request's terminal prefix retention is still owed,
/// completed, or abandoned after a non-fatal failure during post-finish
/// reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalRetention {
    Pending,
    Retained,
    Abandoned,
}

/// Prefix-cache participation for a request admitted with
/// [`PrefixRetention::Retain`]. Absent when the request is transient, so
/// dead prefix-cache state cannot exist without participation.
struct PrefixParticipation {
    /// The cached prefix the request's residency forked, protected while
    /// work derived from it is submitted.
    source: Option<u64>,
    /// The most recent cached prefix entry retained (or refreshed) by this
    /// request, tracked in O(1) so `held_entries` never rescans prefix tokens.
    last_retained: Option<u64>,
    /// Every prefix cache entry retained (or refreshed) by this request, so
    /// failing (for example on non-finite sampling) evicts every entry this
    /// request may have tainted instead of poisoning repeat prompts.
    retained: Vec<u64>,
    prefill_retained: bool,
    terminal_retention: TerminalRetention,
    /// Planned branch points, in prompt order: where this request diverges
    /// from a path the engine holds, and the cache points its admission
    /// declared. Prefill stops at each so the cache can retain a state every
    /// later request diverging there resumes from.
    branches: BTreeSet<usize>,
    /// The opening boundary of the latest user turn, when declared, so
    /// retaining it tags the entry as [`CachePoint::UserBranch`].
    user_branch: Option<usize>,
}

impl PrefixParticipation {
    fn new(branches: BTreeSet<usize>, user_branch: Option<usize>) -> Self {
        Self {
            source: None,
            last_retained: None,
            retained: Vec::new(),
            prefill_retained: false,
            terminal_retention: TerminalRetention::Pending,
            branches,
            user_branch,
        }
    }
}

/// The host's live output stream and its in-flight publication state.
/// Taking or dropping it atomically drops pending tokens and permits.
struct ActivePublication {
    sender: PublicationSender,
    batch_limit: usize,
    pending: Option<Vec<OutputToken>>,
    permits: VecDeque<PublicationPermit>,
}

impl ActivePublication {
    fn new(sender: PublicationSender, batch_limit: usize) -> Self {
        Self {
            sender,
            batch_limit,
            pending: None,
            permits: VecDeque::new(),
        }
    }

    fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    fn extend_permits(&mut self, permits: impl IntoIterator<Item = PublicationPermit>) {
        self.permits.extend(permits);
    }

    fn clear_pending(&mut self) {
        self.pending = None;
        self.permits.clear();
    }

    /// Drain accepted output into reserved permits. Returns whether the
    /// receiver has closed.
    fn drain(&mut self, generation: &mut Generation) -> bool {
        if !self.sender.receiver_open() {
            return true;
        }
        loop {
            let tokens = match self.pending.take() {
                Some(tokens) => tokens,
                None if generation.output_len() > 0 => match generation.take(self.batch_limit) {
                    Ok(tokens) => tokens,
                    Err(_) => break,
                },
                None => break,
            };
            let Some(permit) = self.permits.pop_front() else {
                // Output beyond the reserved bound waits for the next round's
                // reservation.
                self.pending = Some(tokens);
                break;
            };
            match self.sender.output_with_permit(tokens, permit) {
                Ok(()) => {}
                Err((PublishError::Full | PublishError::ExceedsCapacity, _)) => {
                    unreachable!("a publication permit owns an exact output slot")
                }
                Err((PublishError::ReceiverClosed, _)) => return true,
            }
        }
        if self.pending.is_none() && generation.output_len() == 0 {
            self.permits.clear();
        }
        false
    }
}

/// What stays with a request wherever its state is.
struct Record {
    waiting_since: u64,
    /// Monotonic nanosecond timestamp (`Service::now`) when this request began
    /// waiting on `WaitsOn::Memory` with no other progressing request holding
    /// state, cleared whenever it becomes resident or waits behind an active
    /// peer (#698).
    solo_memory_wait_since: Option<u64>,
    service_ns: u64,
    clock: RequestClock,
    error: Option<RequestError>,
    preemption_debt: u32,
    /// Prefix-cache participation; `None` when the request is transient.
    prefix: Option<PrefixParticipation>,
    /// Optional verified MongrelKV binary page injection payload hydrated atomically
    /// when the request opens residency.
    mongrel_kv: Option<magnitude_state::mongrelkv::VerifiedMongrelKvPayload>,
    /// Whether `pos_offset > 0` MongrelKV requests may reuse a warmed system-prompt prefix
    /// (false when caller explicitly requested `PromptCache::Disabled`).
    allow_mongrel_prefix_reuse: bool,
    /// The host's stream and its publication state; `None` once the host
    /// released the request or its terminal outcome was delivered.
    publication: Option<ActivePublication>,
    retirement: Retirement,
}

/// A request's wall-clock timing, kept as llama.cpp's server keeps a slot's:
/// its prompt from the first service it receives to its first accepted output
/// token, its generation from there to its latest accepted token. Everything in
/// between counts, whatever the engine spent it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestClock {
    /// Admitted, never served.
    Waiting,
    /// Served since `started`, no output accepted yet.
    Prompt { started: Instant },
    /// Output accepted: the first token at `first`, the latest at `latest`.
    Generating { started: Instant, first: Instant, latest: Instant },
}

impl RequestClock {
    /// The request receives service at `now`: its prompt starts at its first.
    fn serve(&mut self, now: Instant) {
        if let Self::Waiting = self {
            *self = Self::Prompt { started: now };
        }
    }

    /// The request's generation accepted output at `now`.
    fn accepted(&mut self, now: Instant) {
        *self = match *self {
            Self::Waiting => panic!("output accepted for a request never served"),
            Self::Prompt { started } => Self::Generating { started, first: now, latest: now },
            Self::Generating { started, first, .. } => Self::Generating { started, first, latest: now },
        };
    }

    /// The timings of a request that completes at `now`.
    fn timings(self, now: Instant) -> RequestTimings {
        let nanos = |duration: Duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        match self {
            Self::Waiting => RequestTimings::default(),
            Self::Prompt { started } => RequestTimings {
                prompt_ns: nanos(now - started),
                predicted_ns: 0,
            },
            Self::Generating { started, first, latest } => RequestTimings {
                prompt_ns: nanos(first - started),
                predicted_ns: nanos(latest - first),
            },
        }
    }
}

impl Record {
    /// Drop everything the host would still receive.
    fn release_publication(&mut self) {
        self.publication = None;
    }
}

/// Lowered operations a request submits before anything new. Never empty.
struct Work(Vec<Operation>);

impl Work {
    fn new(operations: Vec<Operation>) -> Option<Self> {
        (!operations.is_empty()).then_some(Self(operations))
    }
}

/// A residency or provisioning that waits on memory once the cache the
/// ledger took was freed: a request standing beside it holds what it
/// lacks, or the cache it took frees off this thread, or a real shortage
/// holds new work back (`MemoryResponse::admission_waits`). It retries at
/// the next change of ours past `at` (an eviction, a release, a request
/// ending, a reading that ends the shortage); one no change of ours can
/// let in fails at once with the typed capacity error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wait {
    at: AvailabilityEpoch,
    on: WaitsOn,
}

/// What a wait is for: memory, or the end of another request's prompt
/// chain, whose queued chunks an open would orphan (a flight boundary,
/// which advances the epoch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitsOn {
    Memory,
    Chain,
}

enum Stage {
    /// Not resident; a live peer (`producer`) is computing the prefix through
    /// `through`, and this request will resume from it.
    AwaitingPrefix { producer: RequestId, through: usize },
    /// Not resident. Selection makes it resident.
    NonResident(Option<Wait>),
    /// Resident; selection starts a round. A finished request waits here for
    /// its output to drain, or for its reconciliation round.
    Ready,
    /// Resident; its host must drain output before the next round's
    /// publication permits fit.
    AwaitingCredit,
    /// Resident with work outside a target round to submit first: image
    /// encodes after residency, or method (drafter) operations.
    Pending(Work, Option<Wait>),
}

/// A request outside the pipeline.
enum State {
    /// No round started.
    Between(Generation, Stage),
    /// A started target round whose next operation couldn't be provisioned.
    /// It is submitted unchanged when selected.
    Parked(StartedRound, Work, Option<Wait>),
}

impl State {
    /// All composed work has completed. Only this state may be retained or
    /// retired successfully; a logical terminal decision can precede priming.
    fn settled(&self) -> Option<&Generation> {
        match self {
            Self::Between(
                generation,
                Stage::Ready
                | Stage::NonResident(_)
                | Stage::AwaitingCredit
                | Stage::AwaitingPrefix { .. },
            ) => Some(generation),
            _ => None,
        }
    }

    fn generation(&self) -> &Generation {
        match self {
            Self::Between(generation, _) => generation,
            Self::Parked(round, ..) => round.generation(),
        }
    }

    fn add_prefix_stop(&mut self, stop: usize) {
        match self {
            Self::Between(generation, _) => generation.add_prefix_stop(stop),
            Self::Parked(round, ..) => round.add_prefix_stop(stop),
        }
    }

    fn wait(&self) -> Option<Wait> {
        match self {
            Self::Between(_, Stage::NonResident(wait) | Stage::Pending(_, wait))
            | Self::Parked(_, _, wait) => *wait,
            Self::Between(_, _) => None,
        }
    }

    /// Terminate the request's generation, discarding any started round.
    fn terminate(self, cancel: bool) -> Generation {
        match self {
            Self::Between(generation, _) => terminated(generation, cancel),
            Self::Parked(round, ..) if cancel => round.cancel(),
            Self::Parked(round, ..) => round.fail(),
        }
    }
}

struct Request {
    record: Record,
    state: State,
}

/// A request whose work is in the current round.
enum Membership {
    /// Encodes or drafter work: no target round started.
    Generation(Generation),
    Started(StartedRound),
}

impl Membership {
    fn generation(&self) -> &Generation {
        match self {
            Self::Generation(generation) => generation,
            Self::Started(round) => round.generation(),
        }
    }

    fn add_prefix_stop(&mut self, stop: usize) {
        match self {
            Self::Generation(generation) => generation.add_prefix_stop(stop),
            Self::Started(round) => round.add_prefix_stop(stop),
        }
    }

    fn terminate(self, cancel: bool) -> Generation {
        match self {
            Self::Generation(generation) => terminated(generation, cancel),
            Self::Started(round) if cancel => round.cancel(),
            Self::Started(round) => round.fail(),
        }
    }
}

/// A terminated request's finish: cancelled when withdrawn by its client, failed otherwise, so a
/// failure always publishes its classified error rather than an empty completion.
fn terminated(mut generation: Generation, cancel: bool) -> Generation {
    if cancel {
        generation.cancel();
    } else {
        generation.fail();
    }
    generation
}

struct Member {
    record: Record,
    state: Membership,
}

/// A request selection can take, moved out of the map while a round forms.
enum Candidate {
    NonResident(Generation),
    Ready(Generation),
    Pending(Generation, Work),
    Parked(StartedRound, Work),
}

impl Candidate {
    fn from_state(state: State) -> Self {
        match state {
            State::Between(generation, Stage::Ready) => Self::Ready(generation),
            State::Between(generation, Stage::NonResident(_)) => Self::NonResident(generation),
            State::Between(generation, Stage::Pending(work, _)) => Self::Pending(generation, work),
            State::Parked(round, work, _) => Self::Parked(round, work),
            State::Between(_, Stage::AwaitingPrefix { .. } | Stage::AwaitingCredit) => {
                unreachable!("unselectable state reached reservation")
            }
        }
    }

    /// The operations already composed for this candidate, which join a
    /// round as they are.
    fn composed(&self) -> Option<&[Operation]> {
        match self {
            Self::Pending(_, work) | Self::Parked(_, work) => Some(&work.0),
            Self::NonResident(_) | Self::Ready(_) => None,
        }
    }

    fn into_state(self) -> State {
        match self {
            Self::NonResident(generation) => State::Between(generation, Stage::NonResident(None)),
            Self::Ready(generation) => State::Between(generation, Stage::Ready),
            Self::Pending(generation, work) => State::Between(generation, Stage::Pending(work, None)),
            Self::Parked(round, work) => State::Parked(round, work, None),
        }
    }
}

/// How starting a selected request ended.
enum Start {
    /// Its work joins the round.
    Joined(Member, Vec<Operation>),
    /// It waits, or ended, outside the round.
    Returned(Request),
}

fn fail_generation(record: &mut Record, generation: &mut Generation, error: RequestError) {
    // A request that already reached a normal completion only ran a
    // post-finish reconciliation round for prefix retention. Failing that
    // round abandons terminal retention without turning the accepted
    // completion into a request failure.
    if matches!(
        generation.finish_reason(),
        Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context)
    ) {
        if let Some(prefix) = &mut record.prefix {
            prefix.terminal_retention = TerminalRetention::Abandoned;
        }
        return;
    }
    // Accepted output still precedes the terminal failure on this
    // request's stream. Its reserved permits must survive until that
    // output has drained.
    if generation.finish_reason().is_none() {
        generation.fail();
    }
    record.error = Some(error);
}

/// `generation` failed to start its round on an engine invariant: it ends,
/// outside the round.
fn failed(mut record: Record, mut generation: Generation, detail: String) -> Request {
    fail_generation(&mut record, &mut generation, invariant("generation round start")(detail));
    Request {
        record,
        state: State::Between(generation, Stage::Ready),
    }
}

/// How reserving a selected request's start ended (`Service::reserve`).
enum Reservation {
    /// Work composed before the round: it joins as it is.
    Composed(Member, Vec<Operation>),
    /// A round, everything that could turn it back passed: it joins.
    Round(ReservedRound),
    /// It waits, or ended, outside the round.
    Returned(Request),
}

/// A request's next round reserved for its launch: room held for all a
/// round of its allowance publishes, so building it within no more rows
/// ([`Self::build`]) turns nothing back. A launch
/// prices only the rounds it reserved ([`FrontRows`]), which are the rounds
/// it builds.
struct ReservedRound {
    record: Record,
    generation: Generation,
    /// The most rows its round takes.
    allowance: usize,
}

impl ReservedRound {
    /// Reserve `generation`'s next round of at most `allowance` rows, with
    /// `selections` of the round's selection bound left, or turn it back:
    /// no row left it, its publication full (it awaits credit) or its
    /// receiver closed (it is cancelled). A round of fewer rows publishes no
    /// more, so the room held covers any round its launch builds.
    fn reserve(
        mut record: Record,
        generation: Generation,
        allowance: usize,
        selections: usize,
        epoch: &mut AvailabilityEpoch,
    ) -> Reservation {
        if owes_reconciliation(&record, &generation) {
            return Reservation::Round(Self { record, generation, allowance });
        }
        // A prefill chunk ends exactly at each planned branch point, and at
        // the prompt's retained boundary one row before its end.
        let resident = generation.resident_position();
        let allowance = next_stop(&record, &generation, resident)
            .map_or(allowance, |stop| allowance.min(stop - resident));
        // With the round's selection bound spent, a chunk that would reach
        // the end of the prompt (and select there) stops one row short and
        // finishes in a later round; with no row left before the end, the
        // request waits. Decode never gets here with the bound spent.
        let allowance = if selections == 0 {
            allowance.min(
                generation
                    .resume_bound()
                    .saturating_sub(1)
                    .saturating_sub(resident),
            )
        } else {
            allowance
        };
        if allowance == 0 {
            return Reservation::Returned(Request {
                record,
                state: State::Between(generation, Stage::Ready),
            });
        }
        let mut allowance = allowance;
        let mut bound = match generation.publication_bound(allowance) {
            Ok(bound) => bound,
            Err(detail) => return Reservation::Returned(failed(record, generation, detail)),
        };
        if bound != 0 {
            if let Some(publication) = &mut record.publication {
                let capacity = publication.sender.capacity();
                let max_bound = capacity.saturating_mul(publication.batch_limit);
                if bound > max_bound && max_bound > 0 {
                    allowance = allowance.min(max_bound);
                    bound = match generation.publication_bound(allowance) {
                        Ok(bound) => bound,
                        Err(detail) => {
                            return Reservation::Returned(failed(record, generation, detail));
                        }
                    };
                }
                if bound != 0 {
                    let slots = bound.div_ceil(publication.batch_limit);
                    match publication.sender.reserve_outputs(slots) {
                        Ok(permits) => publication.extend_permits(permits),
                        Err(PublishError::Full) => {
                            return Reservation::Returned(Request {
                                record,
                                state: State::Between(generation, Stage::AwaitingCredit),
                            });
                        }
                        Err(PublishError::ExceedsCapacity) => {
                            return Reservation::Returned(failed(
                                record,
                                generation,
                                format!(
                                    "round requires {slots} publication slots, exceeding queue capacity {capacity}"
                                ),
                            ));
                        }
                        Err(PublishError::ReceiverClosed) => {
                            let mut generation = generation;
                            generation.cancel();
                            generation.discard_output();
                            record.release_publication();
                            epoch.advance();
                            return Reservation::Returned(Request {
                                record,
                                state: State::Between(generation, Stage::Ready),
                            });
                        }
                    }
                }
            }
        }
        Reservation::Round(Self { record, generation, allowance })
    }

    /// The kind of the first guess its round runs if granted every guessed
    /// row it holds (`Generation::front_guess`), as the context allows.
    fn front_guess(&self) -> Option<GuessKind> {
        self.generation.front_guess()
    }

    fn into_request(self) -> Request {
        Request {
            record: self.record,
            state: State::Between(self.generation, Stage::Ready),
        }
    }

    /// Build request `id`'s round within `rows` of its rows, with the
    /// guessed rows its `grant` gives, in the form it gives;
    /// `publish_behind` takes whether the decode queued behind a target
    /// round publishes its feature. Nothing turns it back: only its
    /// generation failing an invariant leaves it out of the launch.
    fn build(self, id: RequestId, rows: usize, grant: FrontGrant, publish_behind: impl FnOnce(bool)) -> Start {
        let Self { record, generation, allowance } = self;
        let allowance = allowance.min(rows);
        if owes_reconciliation(&record, &generation) {
            return match generation.start_reconciliation(allowance) {
                Ok(round) => match lower_round(&round, id, round.generation().resident_position(), None) {
                    Ok(operation) => Start::Joined(
                        Member {
                            record,
                            state: Membership::Started(round),
                        },
                        vec![operation],
                    ),
                    Err(detail) => Start::Returned(failed(record, round.fail(), detail)),
                },
                Err((generation, detail)) => Start::Returned(failed(record, generation, detail)),
            };
        }
        match generation.start_round(id, allowance, grant) {
            Ok(RoundStart::Target(round)) => {
                // Where the next round prepares to draft, the decode queued
                // behind this one publishes its feature as that round.
                publish_behind(round.publishes_behind());
                match lower_round(&round, id, round.generation().resident_position(), None) {
                    Ok(operation) => Start::Joined(
                        Member {
                            record,
                            state: Membership::Started(round),
                        },
                        vec![operation],
                    ),
                    Err(detail) => Start::Returned(failed(record, round.fail(), detail)),
                }
            }
            Ok(RoundStart::Method(generation, operations)) => {
                if operations.iter().any(|operation| operation.request() != id) {
                    Start::Returned(failed(
                        record,
                        generation,
                        "method returned an operation for another request".into(),
                    ))
                } else {
                    Start::Joined(
                        Member {
                            record,
                            state: Membership::Generation(generation),
                        },
                        operations,
                    )
                }
            }
            Err((generation, detail)) => Start::Returned(failed(record, generation, detail)),
        }
    }
}

/// A round's launch as its requests join it: their members and work, the
/// rows that work takes, and the selection bound it leaves.
struct Launch {
    members: BTreeMap<RequestId, Member>,
    operations: Vec<Operation>,
    rows: usize,
    selections: usize,
}

/// Physical rows that composed `work` charges against the round's row budget
/// (matching [`Launch::join`]).
fn composed_rows(work: &[Operation]) -> usize {
    work.iter()
        .filter(|operation| matches!(operation, Operation::Forward { .. } | Operation::Head { .. }))
        .map(Operation::row_count)
        .sum()
}

impl Launch {
    fn new(selections: usize) -> Self {
        Self {
            members: BTreeMap::new(),
            operations: Vec::new(),
            rows: 0,
            selections,
        }
    }

    /// Request `id` started (`start`): its work joins the launch, or it goes
    /// back to `requests`. A member whose work passes the selection bound
    /// left joins all the same, so the owner terminates it with that error.
    fn join(
        &mut self,
        id: RequestId,
        start: Start,
        requests: &mut BTreeMap<RequestId, Request>,
    ) -> Result<(), RequestError> {
        let (member, mut work) = match start {
            Start::Joined(member, work) => (member, work),
            Start::Returned(request) => {
                requests.insert(id, request);
                return Ok(());
            }
        };
        self.rows += composed_rows(&work);
        let charge = selection_charge(&work);
        self.members.insert(id, member);
        self.operations.append(&mut work);
        self.selections = self.selections.checked_sub(charge).ok_or_else(|| {
            invariant("scheduler")("a started member exceeds the round's selection bound".into())
        })?;
        Ok(())
    }

    /// Build the rounds a launch that may pair reserved (`reserved`, in
    /// selection order), `fronts` its front rows: each at its exact row and
    /// the guessed rows granted it, or of a claim of the queued pass, at
    /// that pass's rows ([`FrontRows::grant`]). Every round joins, past a
    /// selection-bound violation too, the first of which it returns.
    fn build(
        &mut self,
        reserved: Vec<(RequestId, ReservedRound)>,
        fronts: &FrontRows,
        requests: &mut BTreeMap<RequestId, Request>,
        mut publish_behind: impl FnMut(RequestId, bool),
    ) -> Result<(), RequestError> {
        let mut joined = Ok(());
        for (id, round) in reserved {
            let (grant, rows) = fronts.grant(id);
            let start = round.build(id, rows, grant, |publishes| publish_behind(id, publishes));
            joined = joined.and(self.join(id, start, requests));
        }
        joined
    }
}

fn classify_domain_error(error: DomainError) -> RequestError {
    match error {
        DomainError::Capacity(error) | DomainError::Submit(SubmitError::Capacity(error)) => {
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(error.resource),
                required: error.required,
                available: error.available,
            })
        }
        DomainError::Input(error) => RequestError::Input(error),
        DomainError::State(error) => RequestError::State(error),
        DomainError::Device(error) | DomainError::Submit(SubmitError::Device(error)) => {
            RequestError::Device(error)
        }
        DomainError::Invariant(error) | DomainError::Submit(SubmitError::Invariant(error)) => {
            RequestError::Invariant(error)
        }
        DomainError::WeightRead(error) => RequestError::WeightRead(error),
        error @ DomainError::StateCeiling { .. } => RequestError::Invariant(InvariantError {
            context: "state ceiling",
            detail: error.to_string(),
        }),
    }
}

/// Retryable capacity refusal (HTTP 503 `insufficient_memory`) returned when
/// a request parked on `WaitsOn::Memory` with no progressing peer exceeds
/// [`SOLO_MEMORY_WAIT_TIMEOUT`] (#698).
fn memory_pressure_timeout_error() -> RequestError {
    RequestError::Capacity(ServiceCapacityError {
        resource: CapacityResource::Execution(ResourceKind::RequestState),
        required: 0,
        available: 0,
    })
}

/// A request's refusal where nothing of ours is left to free for it: if its
/// state exceeded the store's structural capacity (`min(capacity, user_cap)`)
/// even alone with all reclaimable cache freed, it fails with permanent
/// [`RequestError::ContextExceedsMemory`] (HTTP 400); if it fits structurally
/// and was only pinched by transient live OS memory pressure, it falls through
/// to [`classify_domain_error`] -> retryable `InsufficientMemory` (HTTP 503)
/// (#620).
fn refused_alone(error: DomainError) -> RequestError {
    match error {
        DomainError::Capacity(ref cap)
            if cap.resource == ResourceKind::RequestState && cap.is_structural() =>
        {
            RequestError::ContextExceedsMemory {
                required: cap.required,
                available: cap.available,
            }
        }
        error => classify_domain_error(error),
    }
}

/// Whether a domain error stops execution rather than one request.
fn is_fatal(error: &DomainError) -> bool {
    matches!(
        error,
        DomainError::Device(_)
            | DomainError::Invariant(_)
            | DomainError::State(_)
            | DomainError::Submit(SubmitError::Device(_) | SubmitError::Invariant(_))
    )
}

fn invariant(context: &'static str) -> impl FnOnce(String) -> RequestError {
    move |detail| RequestError::Invariant(InvariantError { context, detail })
}

/// An eviction that failed an engine invariant, as the domain's own
/// releases fail.
fn release_invariant(context: &'static str) -> impl FnOnce(String) -> DomainError {
    move |detail| DomainError::Invariant(InvariantError { context, detail })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Runnable,
    AwaitingCompletion,
    OutputBlocked,
    Preempted,
    /// It never ran, and waits on memory: a reading that is not blind, a
    /// standing request's end, or the cache the ledger took to be freed.
    MemoryBlocked,
    Terminal(FinishReason),
}

/// A request refused before it acquires accepted numerical state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    ModelUnloaded {
        cause: ModelUnloadCause,
    },
    /// The request cannot be admitted: the typed failure it would otherwise
    /// have reported (invalid input or a failed engine invariant).
    Refused(RequestError),
}

impl AdmissionError {
    /// An engine invariant failed while admitting.
    fn invariant(context: &'static str) -> impl FnOnce(String) -> Self {
        move |detail| Self::Refused(RequestError::Invariant(InvariantError { context, detail }))
    }
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            } => formatter.write_str("model unloaded due to memory pressure"),
            Self::Refused(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for AdmissionError {}

impl From<DomainError> for AdmissionError {
    fn from(error: DomainError) -> Self {
        Self::Refused(classify_domain_error(error))
    }
}

/// What one [`Owner::run`] left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ran {
    /// Whether a group is on the device.
    pub in_flight: bool,
    /// Memory escalation decided to unload the model. Every request has been
    /// terminated with memory pressure; the caller drains the flight.
    pub unload: bool,
    /// The owner's next reading of memory that no arrival brings.
    pub reread: Reread,
}

/// How a running expert bank resize relates to the tier's previous resize:
/// a store's first resize follows the load's own reading (term `"load"`,
/// nothing moved before it, and no prior reading generation); each later
/// resize records the previous resize's reading generation, the terms that
/// moved between the two, and the one whose change set the target
/// (`SizingTerms::term`).
#[derive(Clone, Debug)]
enum ResizeOrigin {
    Load,
    Delta {
        before: Option<u64>,
        moved: Vec<SizingTerm>,
        term: Option<&'static str>,
    },
}

impl ResizeOrigin {
    fn from_previous(previous: Option<SizingTerms>, reading: &SizingTerms) -> Self {
        match previous {
            Some(before) => Self::Delta {
                before: before.reading,
                moved: reading.moved(&before),
                term: reading.term(&before),
            },
            None => Self::Load,
        }
    }

    fn before_generation(&self) -> Option<u64> {
        match self {
            Self::Load => None,
            Self::Delta { before, .. } => *before,
        }
    }

    fn moved(&self) -> &[SizingTerm] {
        match self {
            Self::Load => &[],
            Self::Delta { moved, .. } => moved,
        }
    }

    fn term(&self) -> Option<&'static str> {
        match self {
            Self::Load => Some("load"),
            Self::Delta { term, .. } => *term,
        }
    }
}

/// A running expert bank resize: what the process held in the tier's
/// store when it began (`ExecutorDomain::held_bytes_of`), and why it began:
/// the reading its store's target was derived from, and how it relates to the
/// store's previous resize ([`ResizeOrigin`]), which traces the resize to the
/// event that moved its sizing terms.
#[derive(Clone, Debug)]
struct BankBegun {
    held: u64,
    cause: BankBegunFor,
    reading: SizingTerms,
    origin: ResizeOrigin,
}

/// Why an expert bank resize began: a shrink to the bank's derived target,
/// or a growth into free memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankBegunFor {
    Shrink,
    Growth,
}

impl BankBegunFor {
    /// The resize from `from` to `to` that finished, at `at_unix_ms`, as the
    /// census states it: the shrink or growth it began as, by at least one.
    fn finished(self, from: u64, to: u64, at_unix_ms: u64) -> Result<BankResize, String> {
        let by = |less: u64, more: u64| more.checked_sub(less).and_then(NonZeroU64::new);
        match self {
            Self::Shrink => by(to, from).map(|by| BankResize::Shrank { to, by, at_unix_ms }),
            Self::Growth => by(from, to).map(|by| BankResize::Grew { from, by, at_unix_ms }),
        }
        .ok_or_else(|| format!("a resize begun for {self:?} went from {from} to {to}"))
    }
}

struct ActiveGroup<F: ProgramFamily> {
    flight: DomainFlight<F>,
    operations: Vec<Operation>,
    prefix_uses: Vec<u64>,
}

struct Round {
    selection: Selection,
    started: u64,
    /// The requests whose work is in this round, moved out of the map.
    members: BTreeMap<RequestId, Member>,
    /// Groups not yet submitted, in order; reconciliation appends follow-ups.
    groups: VecDeque<OperationGroup>,
}

enum Pipeline<F: ProgramFamily> {
    /// Between flights: the right to change store bindings is here.
    Idle(StateBindings),
    /// One group on the device. Its flight holds the bindings until
    /// completion returns them.
    InFlight(Round, ActiveGroup<F>),
}

/// How provisioning a group ended.
enum Provisioned {
    /// The group fits: submit it.
    Fits(OperationGroup),
    /// Capacity fits the leading operations: submit them first.
    Split(OperationGroup, OperationGroup),
    /// It waits on memory: its requests wait.
    Short(OperationGroup, Wait),
    /// Optional drafter work (or binding/restoring the drafter head) hit a
    /// capacity shortfall after cache relief: degrade its drafting requests
    /// to target-only (`Plain`) decoding rather than failing them.
    DegradeDrafter(OperationGroup, magnitude_executor::CapacityError),
    /// A single-operation prefill batch's mandatory 1-place elastic
    /// `prefill_arena` exceeded remaining device room after cache and peer
    /// relief: rebuild the round at a smaller sealed prefill row bucket (down
    /// to the zero-arena `VERIFY_ROWS` decode floor) instead of failing.
    ShrinkPrefill(OperationGroup, usize),
    /// Over budget once every release was tried and it holds one operation:
    /// its requests fail at once with the typed capacity error.
    Refused(OperationGroup, RequestError),
}

/// Sub-phase breakdown of `pre_submit_ms` (from target `finish()` return to
/// head `submit_group()` entry) emitted under `MAGNITUDE_TRACE_FLIGHTS`.
struct PreSubmitTrace {
    finish_done: Instant,
    reconcile_target: Duration,
    step_boundary: Duration,
    publish_members: Duration,
    finish_round: Duration,
    step_idle: Duration,
    publish_ready: Duration,
    select: Duration,
    plan_prompt: Duration,
    provision: Duration,
    drive_exits: usize,
}

impl PreSubmitTrace {
    fn new(finish_done: Instant) -> Self {
        Self {
            finish_done,
            reconcile_target: Duration::ZERO,
            step_boundary: Duration::ZERO,
            publish_members: Duration::ZERO,
            finish_round: Duration::ZERO,
            step_idle: Duration::ZERO,
            publish_ready: Duration::ZERO,
            select: Duration::ZERO,
            plan_prompt: Duration::ZERO,
            provision: Duration::ZERO,
            drive_exits: 0,
        }
    }
}

fn trace_flights_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MAGNITUDE_TRACE_FLIGHTS").is_some())
}

/// Prefix cache pinning state shared with the domain's synchronous
/// `PrefixReclaimer` without borrowing `Service`.
#[derive(Default)]
struct PinnedPrefixes {
    /// Prefix entry IDs held by live resident requests (soft preference:
    /// evicted last under genuine capacity deficits).
    held: BTreeSet<u64>,
    /// Prefix entry ID whose `Rc<ResumeState>` is actively pinned on the stack
    /// during `open_state_at` (hard exclusion: evicting it while the stack `Rc`
    /// lives frees zero bytes and would orphan or prematurely destroy the hit).
    opening: Option<u64>,
}

/// RAII guard clearing [`PinnedPrefixes::opening`] when `open_state_at` exits.
struct OpeningPrefixGuard {
    pinned: std::rc::Rc<std::cell::RefCell<PinnedPrefixes>>,
}

impl Drop for OpeningPrefixGuard {
    fn drop(&mut self) {
        self.pinned.borrow_mut().opening = None;
    }
}

/// Prefix metadata captured atomically from a [`PrefixHit`] before calling
/// `open_state_at`, eliminating any post-open re-lookup into `prefix_cache`.
struct OpenedPrefix {
    id: u64,
    position: usize,
    method: magnitude_generation::MethodCheckpoint,
}

/// Everything the owner holds except its pipeline.
struct Service<F: ProgramFamily> {
    scheduler: Scheduler,
    /// Requests outside the pipeline.
    requests: BTreeMap<RequestId, Request>,
    epoch: AvailabilityEpoch,
    now: u64,
    prefix_cache: std::rc::Rc<std::cell::RefCell<PrefixCache<std::rc::Rc<ResumeState>>>>,
    /// Snapshot of prefix entry IDs currently held by live resident requests
    /// (plus any prefix actively being opened in `open_state_at`), read by the
    /// domain's synchronous `PrefixReclaimer` without borrowing `Service`.
    pinned_prefixes: std::rc::Rc<std::cell::RefCell<PinnedPrefixes>>,
    /// What the owner holds of memory between flights ([`between_flights`]).
    memory: BetweenFlights,
    /// Latched true once the model has unloaded for memory pressure
    /// ([`MemoryHost::unload`]). Never cleared so an in-flight drain never
    /// forgets the unload, re-runs memory probes, or launches another flight.
    unloaded: bool,
    /// The timed reading the run's last step that read memory left
    /// ([`Self::ran`]).
    reread: Reread,
    wakes: Arc<dyn Wakes>,
    pre_submit: Option<PreSubmitTrace>,
    /// Most recent 1-row-per-sequence plain target decode step duration
    /// (seconds), consumed once by runtime drafter yield counterfactual verification.
    last_plain_step_seconds: Option<f64>,
    /// Most recent adaptive drafting signal observed from an active or just-retired
    /// request, so idle-boundary `evaluate_runtime_drafter_yield` (`self.requests.is_empty()`)
    /// can trigger Trigger A runtime drafter yield cleanly without mid-request stalls.
    last_adaptive_yield_signal: Option<magnitude_executor::DrafterYieldSignal>,
    /// Boxed as it is made (`ExecutorDomain::with_family`). Declared last so
    /// `requests` and `prefix_cache` (which may hold `OwnedTensor`-backed
    /// `FeatureRef`s and `StateCheckpoint`s) drop while the domain's ledger
    /// owner is still registered on this thread and `StateStore` drops inside
    /// the domain's teardown change.
    domain: Box<ExecutorDomain<F>>,
}

/// One bank tier's resize state: its running resize (if any) and the reading
/// its last resize began on, against which the next one's moved terms are read.
struct TierResize {
    /// The running expert bank resize this owner began: the stores resize on
    /// their own (`BankStep::Begun`).
    began: Option<BankBegun>,
    /// The reading this tier's last resize began on.
    sized: Option<SizingTerms>,
}

/// Whether a memory reading is owed at the next step and whether the worker is
/// waking from a [`Reread::Settled`] idle period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadingState {
    /// Active: no reading owed, not waking from an idle period.
    Active,
    /// A reading is owed at the next step whatever brings it: the load's
    /// first, the worker's timed one ([`Owner::reread`]), or one a change
    /// beside it deferred (`MemoryReading::Beside`).
    Owed,
    /// The worker went idle with [`Reread::Settled`] (no flight and no timed
    /// reading running) at this `readings_generation`; no reading is owed yet.
    Settled(u64),
    /// Was [`Self::Settled`] at this `readings_generation` and now owes a
    /// fresh reading (e.g., after admission or a deferred wake reading): an
    /// unpressured wake whose stores were unread while asleep opens a fresh
    /// baseline.
    WakingFromIdle(u64),
}

impl ReadingState {
    fn is_owed(self) -> bool {
        matches!(self, Self::Owed | Self::WakingFromIdle(_))
    }

    /// Mark a reading owed at the next step, preserving any settled idle
    /// baseline generation.
    fn owe(&mut self) {
        *self = match *self {
            Self::Active | Self::Owed => Self::Owed,
            Self::Settled(generation) | Self::WakingFromIdle(generation) => {
                Self::WakingFromIdle(generation)
            }
        };
    }

    /// A new request was admitted: if the worker was idle-settled, it owes a
    /// fresh reading before selection/provisioning while keeping its idle
    /// baseline generation.
    fn on_admit(&mut self) {
        if let Self::Settled(generation) = *self {
            *self = Self::WakingFromIdle(generation);
        }
    }

    /// The worker went idle with [`Reread::Settled`] at `generation`.
    fn mark_settled(&mut self, generation: u64) {
        *self = match *self {
            Self::Active | Self::Settled(_) => Self::Settled(generation),
            Self::Owed | Self::WakingFromIdle(_) => Self::WakingFromIdle(generation),
        };
    }

    /// Begin a memory observation step: consume any owed flag, clear any idle
    /// baseline if `pressured`, and return `(owed, after_idle)`.
    fn begin_step(&mut self, pressured: bool, readings_generation: u64) -> (bool, bool) {
        let owed = self.is_owed();
        let after_idle = if pressured {
            *self = Self::Active;
            false
        } else {
            match *self {
                Self::Active | Self::Owed => {
                    *self = Self::Active;
                    false
                }
                Self::Settled(generation) | Self::WakingFromIdle(generation) => {
                    *self = Self::Settled(generation);
                    generation == readings_generation
                }
            }
        };
        (owed, after_idle)
    }

    /// A reading completed: clear any idle baseline.
    fn on_read(&mut self) {
        *self = Self::Active;
    }
}

const ACTIVE_MIN_REREAD: Duration = Duration::from_millis(50);
const ACTIVE_MAX_REREAD: Duration = Duration::from_secs(1);
const OPPORTUNITY_REREAD: Duration = Duration::from_secs(2);
const PENDING_RETRY_MIN_REREAD: Duration = Duration::from_millis(25);
const PENDING_RETRY_MAX_REREAD: Duration = Duration::from_millis(50);
/// Maximum wall-clock time a request parked on `WaitsOn::Memory` waits when no
/// other progressing request holds state to free memory for it (for example
/// while `admission_waits` stands or async cache reclaim is pending). Covers
/// transient 1–2 s OS pressure blips and async bank shrinks while ensuring
/// persistent shortages return retryable `RequestError::Capacity` (HTTP 503
/// `insufficient_memory`) instead of hanging silently forever (#698).
const SOLO_MEMORY_WAIT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum interval between synchronous OS/driver memory readings during
/// steady-state decode when our own `holdings_generation()` has not moved
/// (external pressure, completed resizes, owed readings, and holdings changes
/// still trigger an immediate read).
const STEADY_MEMORY_READ_INTERVAL: Duration = Duration::from_millis(250);

/// What a loaded model's owner holds of its memory between flights
/// ([`between_flights`]): the expert bank's running resizes, the load's
/// newly stored measures, and whether new work waits on a real shortage.
pub struct BetweenFlights {
    /// Each store's expert bank resize state.
    tiers: [TierResize; BankTier::COUNT],
    /// Costs the executor stored since the load was priced, which price it
    /// from the next flight boundary on ([`Owner::measure_load`]).
    measures: Option<LoadMeasures>,
    /// The last reading's shortage holds the bank at its floor: no request
    /// becomes resident anew until a reading finds none (the ordered
    /// response's second step, `MemoryResponse::admission_waits`).
    admission_waits: bool,
    /// A synchronous cache reclaimer reported [`ReclaimOutcome::Pending`] while
    /// idle (for example, transiently pinned bank slots or fenced GPU pool
    /// blocks): keeps `check_no_unwakeable_wait` satisfied and schedules a
    /// bounded timed reread wakeup whose arrival advances the epoch so parked
    /// requests retry without busy-spinning (#620).
    reclaim_pending: bool,
    /// Whether a memory reading is owed and whether the worker is waking from
    /// an idle [`Reread::Settled`] period.
    reading: ReadingState,
    /// Whether the worker currently holds a live scheduled reread timer
    /// (`Rereading::Scheduled`): armed when `Owner::run` returns
    /// `Reread::Stands` or `Reread::After`, cleared when `Owner::run` returns
    /// `Reread::Settled` (including while a flight is in progress) or when
    /// `Owner::reread` consumes a fired timer (`Rereading::Fired`). Prevents
    /// an idle owner from returning `Reread::Unread` into a disarmed worker
    /// while `admission_waits`, an active/opportunity standing, or a deferred
    /// owed reading (`MemoryReading::Beside`) still requires a wake (#660).
    worker_rereading: bool,
    /// The domain's `holdings_generation()` at the last completed memory
    /// reading: lets a pure speculative `Head` flight boundary skip redundant
    /// synchronous OS/driver reads when our own holdings did not change.
    last_read_holdings: Option<u64>,
    /// Wall-clock time of the last completed memory reading, used to bound
    /// external-pressure polling during steady-state decode.
    last_read_at: Option<Instant>,
}

impl BetweenFlights {
    /// A resize of `tier` storage began, as `begun`: the bank begins none of
    /// a store while one of it runs.
    fn bank_begun(&mut self, tier: BankTier, begun: BankBegun) -> Result<(), String> {
        match &mut self.tiers[tier.index()].began {
            Some(running) => Err(format!("a {tier:?} resize began beside one running since {:?}", running.cause)),
            slot => {
                *slot = Some(begun);
                Ok(())
            }
        }
    }

    /// A load's memory as it opens: nothing in motion, read at its first
    /// step.
    pub fn new() -> Self {
        Self {
            tiers: [const { TierResize { began: None, sized: None } }; BankTier::COUNT],
            measures: None,
            admission_waits: false,
            reclaim_pending: false,
            reading: ReadingState::Owed,
            worker_rereading: false,
            last_read_holdings: None,
            last_read_at: None,
        }
    }
    /// Whether a flight boundary should perform a synchronous OS/driver memory
    /// read: true whenever our own `holdings_generation()` moved since the last
    /// completed reading, or (when `allow_steady`) once `STEADY_MEMORY_READ_INTERVAL`
    /// has elapsed since the last reading. External pressure, completed resizes,
    /// and owed readings still force a read inside `observe_memory`.
    fn boundary_read_due(&self, holdings: u64, allow_steady: bool) -> bool {
        self.boundary_read_due_at(holdings, allow_steady, Instant::now())
    }

    fn boundary_read_due_at(&self, holdings: u64, allow_steady: bool, now: Instant) -> bool {
        let steady_due = allow_steady
            && self
                .last_read_at
                .is_none_or(|at| now.saturating_duration_since(at) >= STEADY_MEMORY_READ_INTERVAL);
        self.last_read_holdings != Some(holdings) || steady_due
    }
}

/// What [`between_flights`] runs on: the loaded model's domain and the
/// owner's memory, the service clock and its completion wakes, and the
/// model's unload (below the scheduler, an instrument has no requests): the
/// one owner of the between-flight memory step is that function, and a host
/// gives it only these.
pub trait MemoryHost {
    type Family: ProgramFamily;
    fn domain(&mut self) -> &mut ExecutorDomain<Self::Family>;
    fn memory(&mut self) -> &mut BetweenFlights;
    /// The service clock, in nanoseconds.
    fn now(&self) -> u64;
    fn completion(&self) -> magnitude_executor::CompletionWake;
    /// An availability change: what waits on one retries.
    fn advance_epoch(&mut self);
    /// Unload the model for memory: every request is terminated.
    fn unload(&mut self);
    /// Sync any pinned-prefix hint before invoking domain memory paths that
    /// may synchronously reclaim `CacheKind::Prefix` through the ledger.
    fn sync_pinned_prefixes(&self) {}
    /// Evict the retained prefixes worth least while the ledger owes their
    /// cache (`ExecutorDomain::prefix_owed`), settling the slabs after
    /// each: whether any was. A host without a prefix cache retains none.
    fn evict_owed_prefixes(&mut self) -> bool;
    /// Evict the single retained prefix worth least (including spared
    /// conversation checkpoints) and settle the freed state slabs: used when
    /// `StateStore` row or recurrent-bank capacity (`ResourceKind::StateRows`
    /// or `ResourceKind::RecurrentBanks`) is short.
    fn evict_one_prefix(&mut self) -> bool {
        false
    }
    /// Live valuation summary of unsubmitted retained prefixes across both
    /// state pools (`ExecutorDomain::value_cache`); none without one.
    fn prefix_value(&self) -> Option<magnitude_executor::PrefixValuation>;
    /// The requests the host can evict now: the only ones a real
    /// shortage's relief names ([`Self::preempt`]).
    fn evictable(&self) -> BTreeSet<RequestId>;
    /// Evict `sequences`, the requests a real shortage's relief named, each
    /// of them evictable since the reading that named them.
    fn preempt(&mut self, sequences: &[RequestId]) -> Result<(), RequestError>;
    /// Evaluate runtime drafter memory yield between unchained flights (if any
    /// active adaptive drafting method or existing runtime yield applies) and
    /// propagate the resulting yielded flag into live generations.
    fn evaluate_runtime_drafter_yield(&mut self, _bindings: &mut StateBindings) -> Result<(), RequestError> {
        Ok(())
    }
    /// Propagate the domain's live `drafter_is_runtime_yielded()` state into
    /// all resident generations after a pressure yield.
    fn sync_drafter_yielded(&self) {}
}

pub struct Owner<F: ProgramFamily = NativeFamily> {
    /// Declared before `service` so `StateBindings` and any in-flight flight
    /// or member drop before `service.domain` releases its ledger owner.
    pipeline: Pipeline<F>,
    service: Service<F>,
}

impl<F: ProgramFamily> Owner<F> {
    pub fn new(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        Self::with_prefix_cache_capacity(
            domain,
            bindings,
            limits,
            PrefixCacheCapacity::disabled(),
            wakes,
        )
    }

    pub fn with_prefix_cache_capacity(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        capacity: PrefixCacheCapacity,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        // The OS's pressure events wake the owner, whose run reads memory.
        domain.watch_pressure(wakes.pressure());
        let prefix_cache = std::rc::Rc::new(std::cell::RefCell::new(PrefixCache::new(capacity)));
        let pinned_prefixes = std::rc::Rc::new(std::cell::RefCell::new(PinnedPrefixes::default()));
        {
            let cache = std::rc::Rc::downgrade(&prefix_cache);
            let pinned = std::rc::Rc::downgrade(&pinned_prefixes);
            domain.register_prefix_evictor(std::rc::Rc::new(move || {
                let (Some(cache), Some(pinned)) = (cache.upgrade(), pinned.upgrade()) else {
                    return false;
                };
                let pinned = pinned.borrow();
                let evicted = cache
                    .borrow_mut()
                    .evict_one_excluding(&pinned.held, pinned.opening);
                evicted
            }));
            let cache = std::rc::Rc::downgrade(&prefix_cache);
            domain.register_prefix_valuer(std::rc::Rc::new(move || {
                cache.upgrade().and_then(|cache| cache.borrow().valuation())
            }));
        }
        Ok(Self {
            service: Service {
                domain,
                scheduler: Scheduler::new(limits)?,
                requests: BTreeMap::new(),
                epoch: AvailabilityEpoch::default(),
                now: 0,
                prefix_cache,
                pinned_prefixes,
                memory: BetweenFlights::new(),
                unloaded: false,
                reread: Reread::Unread,
                wakes,
                pre_submit: None,
                last_plain_step_seconds: None,
                last_adaptive_yield_signal: None,
            },
            pipeline: Pipeline::Idle(bindings),
        })
    }

    pub fn with_resource_plan(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        plan: &ResourcePlan,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        Self::with_prefix_cache_capacity(
            domain,
            bindings,
            limits,
            PrefixCacheCapacity::from_resource_plan(plan),
            wakes,
        )
    }

    /// Logical admission: record the request and hand the host its stream.
    /// It opens no state and grows nothing; it becomes resident when a round
    /// selects it.
    pub fn admit(
        &mut self,
        generation: Generation,
        input: PreparedModelInput,
        retention: PrefixRetention,
        output_capacity: usize,
        now: u64,
    ) -> Result<(RequestId, PublicationReceiver), AdmissionError> {
        self.admit_with_mongrelkv(generation, input, retention, output_capacity, now, None)
    }

    /// Logical admission with an optional verified MongrelKV page injection payload.
    pub fn admit_with_mongrelkv(
        &mut self,
        generation: Generation,
        input: PreparedModelInput,
        retention: PrefixRetention,
        output_capacity: usize,
        now: u64,
        mongrel_kv: Option<magnitude_state::mongrelkv::VerifiedMongrelKvPayload>,
    ) -> Result<(RequestId, PublicationReceiver), AdmissionError> {
        let members = match &mut self.pipeline {
            Pipeline::InFlight(round, _) => Some(&mut round.members),
            Pipeline::Idle(_) => None,
        };
        self.service.admit(
            generation,
            input,
            retention,
            output_capacity,
            now,
            members,
            mongrel_kv,
        )
    }

    /// Stop a live request through its ordered stream. Work in flight still
    /// reconciles before the request retires.
    pub fn stop(&mut self, request: RequestId) {
        self.terminate_request(request, false);
    }

    /// Release a request the host abandoned: no terminal outcome reaches it.
    pub fn cancel(&mut self, request: RequestId) {
        self.terminate_request(request, true);
    }

    fn terminate_request(&mut self, id: RequestId, release: bool) {
        if let Pipeline::InFlight(round, _) = &mut self.pipeline {
            if let Some(Member { mut record, state }) = round.members.remove(&id) {
                // Work in flight reconciles as aborted; queued work is dropped.
                let mut generation = state.terminate(true);
                generation.discard_output();
                if release {
                    record.release_publication();
                } else if let Some(publication) = &mut record.publication {
                    publication.clear_pending();
                }
                round.members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
                return;
            }
        }
        self.service.terminate_request(id, release);
    }

    fn member_snapshot(member: &Member) -> RequestSnapshot {
        snapshot(
            member.state.generation(),
            match member.state.generation().finish_reason() {
                Some(finish) if ended(member.state.generation()) => Status::Terminal(finish),
                _ => Status::AwaitingCompletion,
            },
        )
    }

    pub fn snapshot(&self, request: RequestId) -> Option<RequestSnapshot> {
        if let Pipeline::InFlight(round, _) = &self.pipeline {
            if let Some(member) = round.members.get(&request) {
                return Some(Self::member_snapshot(member));
            }
        }
        let request = self.service.requests.get(&request)?;
        Some(snapshot(
            request.state.generation(),
            self.service.status(request),
        ))
    }

    /// Snapshot every live request in this owner (both queued and in-flight)
    /// so the worker's IPC session thread can answer `HostMessage::Status`
    /// without queuing behind `Owner::run`.
    pub fn snapshots(&self) -> std::collections::HashMap<RequestId, RequestSnapshot> {
        let in_flight = match &self.pipeline {
            Pipeline::InFlight(round, _) => round.members.len(),
            Pipeline::Idle(_) => 0,
        };
        let mut out = std::collections::HashMap::with_capacity(
            self.service.requests.len() + in_flight,
        );
        for (&id, request) in &self.service.requests {
            out.insert(
                id,
                snapshot(request.state.generation(), self.service.status(request)),
            );
        }
        if let Pipeline::InFlight(round, _) = &self.pipeline {
            for (&id, member) in &round.members {
                out.insert(id, Self::member_snapshot(member));
            }
        }
        out
    }

    /// A fresh reading of every memory domain, then what each store's
    /// ledger holds allocated, by class.
    pub fn observe(&self) -> Result<WorkerReply, String> {
        Ok(WorkerReply::Observed {
            readings: self.service.domain.observe_memory(),
            stores: self.store_allocations(),
            serving: self.serving_census()?,
        })
    }

    /// How the model serves now ([`ServingCensus`]).
    pub fn serving_census(&self) -> Result<ServingCensus, String> {
        let service = &self.service;
        let experts = service.domain.expert_residency().map_err(|error| error.to_string())?;
        Ok(ServingCensus {
            group_places: service.domain.group_places(),
            group_capacity: service.domain.chain_capacity(),
            experts,
        })
    }

    /// What each store's ledger holds allocated, by class.
    pub fn store_allocations(&self) -> Vec<StoreAllocation> {
        self.service.domain.store_allocations()
    }

    /// The state stores' bytes, every holder's (cached prefixes included)
    /// read from the stores' own records.
    pub fn state_bytes(&self) -> StateBytes {
        self.service.domain.state_bytes()
    }

    pub fn completed_service_ns(&self) -> u128 {
        self.service.scheduler.completed_service_ns()
    }

    pub fn cached_prefixes(&self) -> usize {
        self.service.prefix_cache.borrow().len()
    }

    /// Claim `bytes` of memory beside the model for the service's
    /// measurement job, in place of any claim before, which is released
    /// (`ExecutorDomain::claim_measurement_room`): a committed claim on the
    /// device's ledger, which cache yields to at once, so it is answered
    /// now, refused only where the model's committed memory leaves it short.
    /// A measurement waits for no request's end: short is short.
    pub fn claim_measurement_room(&mut self, bytes: u64) -> RoomGrant {
        let (granter, grant) = RoomGrant::new();
        let claimed = self.service.domain.claim_measurement_room(bytes);
        granter.answer(claimed.map_err(|short| RoomRefusal::Short { bytes: short.over }));
        grant
    }

    /// The measurement job holding the room was started as `process`
    /// (`ExecutorDomain::attach_measurement_process`).
    pub fn attach_measurement_process(&mut self, process: magnitude_executor::ProcessId) {
        self.service.domain.attach_measurement_process(process);
    }

    /// The measurement job ended: its claim is released.
    pub fn release_measurement_room(&mut self) {
        self.service.domain.release_measurement_room();
    }

    /// Price the load by `measures` from the next flight boundary on
    /// ([`between_flights`]), a later call's replacing an earlier one's not
    /// yet applied: no step in flight is recorded or priced by measures it
    /// did not run under.
    pub fn measure_load(&mut self, measures: LoadMeasures) {
        self.service.memory.measures = Some(measures);
    }

    /// The worker's timed reading of memory is due ([`Reread`]): the next
    /// run reads memory.
    pub fn reread(&mut self) {
        self.service.memory.worker_rereading = false;
        self.service.memory.reading.owe();
        if std::mem::take(&mut self.service.memory.reclaim_pending) {
            self.service.advance_epoch();
        }
    }

    /// What the census counts moves only with: the generation of what the
    /// load's ledgers hold (`ExecutorDomain::holdings_generation`), and the
    /// expert bank's cover (`ExecutorDomain::expert_cover`), which moves
    /// through decode with no holding moving. Equal across two runs,
    /// nothing the census counts changed.
    pub fn census_key(&self) -> (u64, Option<magnitude_executor::ExpertCover>) {
        (self.service.domain.holdings_generation(), self.service.domain.expert_cover())
    }

    pub fn inspect_domain<R>(
        &self,
        inspect: impl FnOnce(&ExecutorDomain<F>) -> Result<R, String>,
    ) -> Result<R, String> {
        inspect(&self.service.domain)
    }

    /// Consume a reserved wake for this request's exact queue. Output credit
    /// lets a request waiting on it start its next round; receiver closure
    /// releases the request.
    pub fn publication_wake(&mut self, request: RequestId, wake: PublicationWake) {
        let cancelled = match wake.kind() {
            PublicationWakeKind::OutputCredit => {
                self.service.output_credit(request, wake, &mut self.pipeline);
                false
            }
            PublicationWakeKind::Cancelled => self
                .service
                .publication_sender(request, &mut self.pipeline)
                .is_some_and(|sender| sender.process_cancelled(wake)),
        };
        if cancelled {
            self.cancel(request);
        }
    }

    /// Terminate every live request with `error`: the lifecycle is draining.
    pub fn terminate_all(&mut self, error: RequestError) {
        let members = match &mut self.pipeline {
            Pipeline::InFlight(round, _) => Some(&mut round.members),
            Pipeline::Idle(_) => None,
        };
        self.service.terminalize_all(error, members);
    }

    /// Run every transition that is possible now. An error is fatal: every
    /// request has been terminated with it and execution must stop.
    pub fn run(self, now: u64) -> Result<(Self, Ran), RequestError> {
        let Owner {
            mut service,
            pipeline,
        } = self;
        match service.drive(pipeline, now) {
            Ok((pipeline, ran)) => {
                if let Pipeline::Idle(_) = &pipeline {
                    assert!(
                        ran.unload
                            || (!service.memory.admission_waits
                                && !service.memory.reclaim_pending
                                && !service.memory.reading.is_owed())
                            || service.memory.worker_rereading,
                        "invariant violated: an idle owner exited with admission_waits={}, reclaim_pending={}, reading_owed={} without an armed reread timer (reread={:?})",
                        service.memory.admission_waits,
                        service.memory.reclaim_pending,
                        service.memory.reading.is_owed(),
                        ran.reread,
                    );
                    service.check_no_unwakeable_wait();
                }
                Ok((Owner { service, pipeline }, ran))
            }
            Err((mut members, error)) => {
                // Members are dropped with the owner; terminating them first
                // delivers their outcome.
                service.terminalize_all(error.clone(), members.as_mut());
                Err(error)
            }
        }
    }
}

fn snapshot(generation: &Generation, status: Status) -> RequestSnapshot {
    let usage = generation.detailed_usage();
    RequestSnapshot {
        status,
        prompt_tokens: usage.prompt_tokens,
        cached_tokens: usage.cached_tokens,
        resident_position: generation.resident_position(),
        output_tokens: generation.output_len(),
    }
}

type Fatal = (Option<BTreeMap<RequestId, Member>>, RequestError);

/// Classify a drafter launch consistently for both the queued and synchronous owners.
pub fn head_timed_launch(phase: HeadPhase, proposals_empty: bool) -> Option<TimedLaunch> {
    match phase {
        HeadPhase::Priming { .. } => None,
        HeadPhase::Generation if proposals_empty => Some(TimedLaunch::Entry),
        HeadPhase::Generation => Some(TimedLaunch::Draft),
    }
}

impl<F: ProgramFamily> Service<F> {
    fn time(&mut self, now: u64) -> Result<(), RequestError> {
        if now < self.now {
            return Err(invariant("service clock")("service clock moved backwards".into()));
        }
        self.now = now;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn admit(
        &mut self,
        mut generation: Generation,
        input: PreparedModelInput,
        retention: PrefixRetention,
        output_capacity: usize,
        now: u64,
        members: Option<&mut BTreeMap<RequestId, Member>>,
        mongrel_kv: Option<magnitude_state::mongrelkv::VerifiedMongrelKvPayload>,
    ) -> Result<(RequestId, PublicationReceiver), AdmissionError> {
        self.time(now).map_err(AdmissionError::Refused)?;
        self.domain.stop_expert_rehome();
        self.domain.served_request(!input.vision().is_empty());
        if generation.is_resident() || generation.usage().completion_tokens != 0 {
            return Err(AdmissionError::invariant("admission")(
                "only a fresh generation can be admitted".into(),
            ));
        }
        let allow_mongrel_prefix_reuse = !matches!(retention, PrefixRetention::Transient);
        let (reuse, mut cache_points, user_branch) = if mongrel_kv.is_some() {
            // Hydrated MongrelKV sequences shift logical positions by `n_tokens`,
            // which cannot be indexed by unshifted `PrefixPath` retention without
            // failing `exact_boundary`; keep them strictly transient and isolated
            // (`spec/SECURITY.md` §5) while still permitting exact `pos_offset > 0`
            // warmed system-prompt reuse inside `make_resident`.
            (PrefixReuse::Transient, Vec::new(), None)
        } else {
            match retention {
                PrefixRetention::Transient => (PrefixReuse::Transient, Vec::new(), None),
                PrefixRetention::Retain {
                    cache_points,
                    user_branch,
                    partition,
                } => {
                    // Defense-in-depth (spec/SECURITY.md §5): escape any standard request's
                    // partition starting with "mongrelkv:" so untrusted callers cannot
                    // collide with reserved MongrelKV namespaces.
                    let safe_partition =
                        magnitude_state::mongrelkv::sanitize_standard_cache_salt(partition);
                    (
                        PrefixReuse::Reusable {
                            partition: safe_partition.map(Arc::from),
                        },
                        cache_points,
                        user_branch,
                    )
                }
            }
        };
        let prefix_cache = matches!(reuse, PrefixReuse::Reusable { .. });
        if let Some(point) = user_branch {
            if !cache_points.contains(&point) {
                cache_points.push(point);
            }
        }
        generation
            .set_prefix_reuse(reuse)
            .map_err(AdmissionError::invariant("admission"))?;
        if !input.tokens().is_empty()
            && (input.tokens() != generation.prompt()
                || input.layout() != generation.layout()
                || input.prompt_coordinates() != *generation.coordinates())
        {
            return Err(AdmissionError::invariant("admission")(
                "prepared input does not match generation prompt, layout, or coordinates".into(),
            ));
        }
        let path = PrefixPath::of(&generation);
        if cache_points
            .iter()
            .any(|&point| point >= generation.prompt().len() || !path.exact_boundary(point))
        {
            return Err(AdmissionError::invariant("admission")(
                "a cache point must be an exact boundary inside the prompt".into(),
            ));
        }
        let id = RequestId::admitted();
        let wakes = self.wakes.clone();
        let (sender, receiver) = PublicationQueue::bounded(output_capacity, move |wake| {
            wakes.publication(id, wake);
        })
        .map_err(|error| AdmissionError::invariant("publication")(error.to_owned()))?;
        self.domain
            .install_input(id, input)
            .map_err(|error| AdmissionError::Refused(RequestError::Input(error)))?;
        let is_idle = members.is_none();
        let (prefix, stage) = if prefix_cache {
            let plan = self.plan_branches(path, generation.resume_bound(), &cache_points, members);
            let stops: Vec<usize> = plan.branches.iter().copied().collect();
            generation.set_prefix_stops(&stops);
            let stage = match plan.awaited {
                Some((producer, through)) => Stage::AwaitingPrefix { producer, through },
                None => Stage::NonResident(None),
            };
            (Some(PrefixParticipation::new(plan.branches, user_branch)), stage)
        } else {
            (None, Stage::NonResident(None))
        };
        if is_idle
            && self
                .memory
                .last_read_at
                .is_none_or(|at| at.elapsed() >= STEADY_MEMORY_READ_INTERVAL)
        {
            self.memory.reading.owe();
        } else {
            self.memory.reading.on_admit();
        }
        self.requests.insert(
            id,
            Request {
                record: Record {
                    waiting_since: now,
                    solo_memory_wait_since: None,
                    service_ns: 0,
                    clock: RequestClock::Waiting,
                    error: None,
                    preemption_debt: 0,
                    prefix,
                    mongrel_kv,
                    allow_mongrel_prefix_reuse,
                    publication: Some(ActivePublication::new(sender, output_capacity)),
                    retirement: receiver.retirement(),
                },
                state: State::Between(generation, stage),
            },
        );
        Ok((id, receiver))
    }

    /// Branch points for a new request's `path`: each declared cache point
    /// no entry holds yet, and the deepest position where it diverges from a
    /// cached path or a live request's prompt. A live request that has not
    /// yet prefilled to its divergence from this one stops there too, so the
    /// shared prefix is cached by whichever request reaches it first and
    /// every later request resumes at it instead of recomputing.
    fn plan_branches(
        &mut self,
        path: PrefixPath,
        bound: usize,
        cache_points: &[usize],
        mut members: Option<&mut BTreeMap<RequestId, Member>>,
    ) -> BranchPlan {
        let resumed = self.prefix_cache.borrow().deepest(path, bound);
        let mut branches = BTreeSet::new();
        for &point in cache_points {
            if !self.prefix_cache.borrow().holds(path, point) {
                plan_declared(&mut branches, point, resumed, path.len());
            }
        }
        // When retained checkpoints are endpoint-only (hybrid/recurrent or
        // sliding-window models, or drafter-coupled states where interior
        // forking is impossible), plan pass-aligned periodic interior
        // checkpoints so a follow-up request sharing a long single-message
        // document prefix with a different trailing question hits the deepest
        // stride checkpoint instead of cold-prefilling from token 0 (#532),
        // without ever splitting a streamed MoE prompt-group pass.
        let endpoint_only = !self.domain.supports_unbounded_interior_fork()
            || path.method() != MethodChoice::Plain;
        // Skip extra periodic interior checkpoints only when defending a live
        // wholly-resident expert bank that is already past its hold ceiling;
        // streamed MoEs (`!whole`) always keep pass-aligned `#532` checkpoints.
        if endpoint_only
            && self.prefix_cache.borrow().max_entries() > 0
            && !self.domain.resident_bank_exceeds_headroom()
        {
            let chunk_rows = self
                .domain
                .fitting_prefill_rows(self.scheduler.limits().prefill_tokens().max(1))
                .max(1);
            let pass_tokens = chunk_rows.saturating_mul(self.domain.prompt_group_places().get());
            let stride = crate::prefix_cache::periodic_checkpoint_stride(pass_tokens);
            let cache = self.prefix_cache.borrow();
            crate::prefix_cache::plan_periodic_checkpoints(
                &mut branches,
                path,
                resumed,
                stride,
                |point| cache.holds(path, point),
            );
        }
        let mut deepest = self.prefix_cache.borrow().shared_boundary(path);
        // The deepest shared prefix a live peer is still prefilling toward
        // and will cache at its branch point, with that peer's identity.
        let mut in_flight: Option<(RequestId, usize)> = None;
        let mut added_peer_stops: Vec<(RequestId, usize)> = Vec::new();
        let live = self
            .requests
            .iter_mut()
            .filter_map(|(&id, request)| {
                let prefix = request.record.prefix.as_mut()?;
                Some((id, prefix, request.state.generation(), Some(&request.state)))
            })
            .chain(
                members
                    .as_deref_mut()
                    .into_iter()
                    .flat_map(|members| members.iter_mut())
                    .filter_map(|(&id, member)| {
                        let prefix = member.record.prefix.as_mut()?;
                        Some((id, prefix, member.state.generation(), None))
                    }),
            );
        for (peer_id, prefix, generation, outside) in live {
            let shared = path.shared_with_prompt_of(PrefixPath::of(generation));
            deepest = deepest.max(shared);
            let before_len = prefix.branches.len();
            plan_branch(
                &mut prefix.branches,
                shared,
                generation.resident_position(),
                generation.prompt().len(),
            );
            if prefix.branches.len() > before_len {
                added_peer_stops.push((peer_id, shared));
            }
            if let Some(stop) = peer_stop(&prefix.branches, shared) {
                // A round member is resident; a request outside the
                // pipeline may not be yet.
                let computes = match outside {
                    Some(state) => computes_toward(state, stop, |peer| {
                        self.prefix_cache
                            .borrow()
                            .deepest(PrefixPath::of(peer), peer.resume_bound())
                    }),
                    None => prefilling_toward(generation, stop),
                };
                if computes && in_flight.is_none_or(|(_, best)| stop > best) {
                    in_flight = Some((peer_id, stop));
                }
            }
        }
        for (peer_id, stop) in added_peer_stops {
            if let Some(request) = self.requests.get_mut(&peer_id) {
                request.state.add_prefix_stop(stop);
            } else if let Some(member) = members.as_deref_mut().and_then(|m| m.get_mut(&peer_id)) {
                member.state.add_prefix_stop(stop);
            }
        }
        if !worthwhile(deepest, resumed, path.len()) {
            return BranchPlan {
                branches,
                awaited: None,
            };
        }
        if let Some((producer, through)) = in_flight.and_then(|(producer, stop)| {
            awaited_prefix(stop, deepest, resumed, path.len()).map(|through| (producer, through))
        }) {
            // A peer computes this prefix now: wait for it to be cached.
            return BranchPlan {
                branches,
                awaited: Some((producer, through)),
            };
        }
        plan_branch(&mut branches, deepest, resumed, path.len());
        BranchPlan {
            branches,
            awaited: None,
        }
    }

    /// The cached entries live requests hold, among the service's requests
    /// and the in-flight round's `members`: the entry each resumed from and
    /// the deepest within its resident rows (see [`PrefixCache::held`]).
    /// Each costs one bank while its holder lives: the cache releases it
    /// last.
    fn held_entries(&self, members: Option<&BTreeMap<RequestId, Member>>) -> BTreeSet<u64> {
        self.requests
            .values()
            .map(|request| (&request.record, request.state.generation()))
            .chain(
                members
                    .into_iter()
                    .flat_map(BTreeMap::values)
                    .map(|member| (&member.record, member.state.generation())),
            )
            .filter(|(_, generation)| generation.is_resident() && generation.finish_reason().is_none())
            .filter_map(|(record, _)| record.prefix.as_ref())
            .flat_map(|prefix| [prefix.source, prefix.last_retained].into_iter().flatten())
            .collect()
    }

    fn sync_pinned_prefixes(&self, members: Option<&BTreeMap<RequestId, Member>>) {
        self.pinned_prefixes.borrow_mut().held = self.held_entries(members);
    }

    /// Whether `peer` is a live, prefix-compatible producer still computing
    /// toward a planned branch point at `through` for `waiter`.
    fn is_prefix_producer(&self, waiter: &Generation, peer: &Request, through: usize) -> bool {
        peer.record
            .prefix
            .as_ref()
            .is_some_and(|prefix| prefix.branches.contains(&through))
            && PrefixPath::of(waiter)
                .shared_with_prompt_of(PrefixPath::of(peer.state.generation()))
                >= through
            && computes_toward(&peer.state, through, |generation| {
                self.prefix_cache
                    .borrow()
                    .deepest(PrefixPath::of(generation), generation.resume_bound())
            })
    }

    fn status(&self, request: &Request) -> Status {
        let generation = request.state.generation();
        if let Some(finish) = generation.finish_reason() {
            if !owes_reconciliation(&request.record, generation) {
                return Status::Terminal(finish);
            }
        }
        match request.state.wait() {
            Some(_) if self.waits_on_memory(request) => return Status::MemoryBlocked,
            // Behind another request's chain it waits on no memory: it runs
            // once the chain ends.
            Some(Wait { on: WaitsOn::Chain, .. }) => {}
            Some(_) => return Status::Preempted,
            None => {}
        }
        match &request.state {
            State::Between(_, Stage::AwaitingCredit) => Status::OutputBlocked,
            State::Between(_, Stage::NonResident(_)) if request.record.preemption_debt > 0 => {
                Status::Preempted
            }
            _ => Status::Runnable,
        }
    }

    fn publication_sender<'a>(
        &'a mut self,
        request: RequestId,
        pipeline: &'a mut Pipeline<F>,
    ) -> Option<&'a mut PublicationSender> {
        if let Pipeline::InFlight(round, _) = pipeline {
            if let Some(member) = round.members.get_mut(&request) {
                return member.record.publication.as_mut().map(|publication| &mut publication.sender);
            }
        }
        self.requests
            .get_mut(&request)
            .and_then(|request| request.record.publication.as_mut().map(|publication| &mut publication.sender))
    }

    /// A credit wake sends a request waiting on credit back to selection,
    /// whatever the ring holds now: its next reservation either fits or,
    /// refused, re-arms the queue's next wake.
    fn output_credit(&mut self, id: RequestId, wake: PublicationWake, pipeline: &mut Pipeline<F>) {
        if let Some(sender) = self.publication_sender(id, pipeline) {
            sender.process_output_credit(wake);
        }
        if let Some(request) = self.requests.get_mut(&id) {
            if let State::Between(_, stage @ Stage::AwaitingCredit) = &mut request.state {
                *stage = Stage::Ready;
            }
        }
    }

    /// Terminate a request outside the pipeline, and retire it once nothing
    /// remains for its host.
    fn terminate_request(&mut self, id: RequestId, release: bool) {
        let Some(Request { mut record, state }) = self.requests.remove(&id) else {
            return;
        };
        let mut generation = state.terminate(true);
        generation.discard_output();
        if release {
            record.release_publication();
        } else if let Some(publication) = &mut record.publication {
            publication.clear_pending();
        }
        self.requests.insert(
            id,
            Request {
                record,
                state: State::Between(generation, Stage::Ready),
            },
        );
        self.epoch.advance();
    }

    /// Terminate every live request with `error`, delivering each host its
    /// outcome now.
    fn terminalize_all(
        &mut self,
        error: RequestError,
        members: Option<&mut BTreeMap<RequestId, Member>>,
    ) {
        let terminate = |record: &mut Record, generation: &mut Generation| {
            if generation.finish_reason().is_none() {
                generation.fail();
                record.error.get_or_insert_with(|| error.clone());
            }
            // Only output already accepted by the queue precedes a terminal
            // outcome. Unpublished generation output is not promoted by a
            // second, unbounded failure delivery channel.
            if let Some(publication) = record.publication.take() {
                generation.discard_output();
                match generation.finish_reason() {
                    Some(FinishReason::Failed) | None => {
                        publication.sender.fail(record.error.clone().unwrap_or_else(|| error.clone()));
                    }
                    Some(finish) => publication.sender.complete(
                        finish,
                        generation.detailed_usage(),
                        generation.method_identity().to_owned(),
                        record.clock.timings(Instant::now()),
                    ),
                }
            }
        };
        let ids = self.requests.keys().copied().collect::<Vec<_>>();
        for id in ids {
            let Request { mut record, state } = self.requests.remove(&id).expect("listed request");
            let mut generation = match state {
                State::Between(generation, _) => generation,
                State::Parked(round, ..) => round.fail(),
            };
            terminate(&mut record, &mut generation);
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::Ready),
                },
            );
        }
        if let Some(members) = members {
            let ids = members.keys().copied().collect::<Vec<_>>();
            for id in ids {
                let Member { mut record, state } = members.remove(&id).expect("listed member");
                let mut generation = match state {
                    Membership::Generation(generation) => generation,
                    Membership::Started(round) => round.fail(),
                };
                terminate(&mut record, &mut generation);
                members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
    }

    fn drive(&mut self, mut pipeline: Pipeline<F>, now: u64) -> Result<(Pipeline<F>, Ran), Fatal> {
        self.time(now).map_err(|error| (None, error))?;
        // A flight submitted by this run is reconciled by a later one, even
        // when the device completed it during submission (CPU): its
        // completion event returns the worker here only after it has applied
        // the controls and events that arrived during the flight.
        let mut submitted = false;
        let mut deferred_boundary = false;
        loop {
            pipeline = match pipeline {
                Pipeline::InFlight(mut round, mut active) => {
                    if submitted || !active.flight.completion().is_complete() {
                        // A routine flight-boundary memory probe runs here in
                        // the shadow of the submitted GPU flight rather than
                        // stalling the next submission on the critical path.
                        let boundary = std::mem::take(&mut deferred_boundary);
                        // The round's members end with a fatal error, not
                        // dropped with the round.
                        if !self.unloaded {
                            if let Err(error) = self.step(None, boundary) {
                                return Err((Some(round.members), error));
                            }
                        }
                        if self.unloaded {
                            // `MemoryHost::unload` terminalizes `self.requests`
                            // with `members = None`; terminalize the in-flight
                            // round's members right away so their
                            // `PublicationSender`s fail immediately rather than
                            // hanging during `Draining` or on `DRAIN_TIMEOUT`,
                            // and so `reconcile` aborts their flight outcomes
                            // instead of launching another flight (#982).
                            let error = RequestError::ModelUnloaded {
                                cause: ModelUnloadCause::MemoryPressure,
                            };
                            self.terminalize_all(error, Some(&mut round.members));
                        }
                        if let Some(trace) = &mut self.pre_submit {
                            trace.drive_exits += 1;
                        }
                        let ran = match self.ran(true, self.unloaded) {
                            Ok(ran) => ran,
                            Err(error) => return Err((Some(round.members), error)),
                        };
                        return Ok((Pipeline::InFlight(round, active), ran));
                    }
                    // Reconciling runs in-memory boundary bookkeeping and
                    // submits the round's next flight; routine OS/driver reads
                    // run in the shadow of that flight above.
                    submitted = true;
                    self.reconcile(round, active, &mut deferred_boundary)?
                }
                Pipeline::Idle(mut bindings) => {
                    if !self.unloaded {
                        let t_step = self.pre_submit.is_some().then(Instant::now);
                        self.step(Some(&mut bindings), false).map_err(|error| (None, error))?;
                        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_step) {
                            trace.step_idle += t.elapsed();
                        }
                    }
                    // Unloading terminated every request: nothing is left to
                    // select, and observing again would decide it again.
                    if self.unloaded {
                        self.publish_ready().map_err(|error| (None, error))?;
                        return Ok((
                            Pipeline::Idle(bindings),
                            self.ran(false, true).map_err(|error| (None, error))?,
                        ));
                    }
                    self.expire_solo_memory_waits();
                    let t_pub = self.pre_submit.is_some().then(Instant::now);
                    self.publish_ready().map_err(|error| (None, error))?;
                    if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_pub) {
                        trace.publish_ready += t.elapsed();
                    }
                    let t_sel = self.pre_submit.is_some().then(Instant::now);
                    let selected = self.select(&mut bindings)?;
                    if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_sel) {
                        trace.select += t.elapsed();
                    }
                    match selected {
                        Selected::Round(round) => {
                            submitted = true;
                            self.advance(round, bindings)?
                        }
                        Selected::Retry => Pipeline::Idle(bindings),
                        Selected::Empty => {
                            let had_admission_wait = self.memory.admission_waits;
                            let holdings_changed_under_wait = had_admission_wait
                                && self.memory.last_read_holdings
                                    != Some(self.domain.byte_holdings_generation());
                            let boundary = std::mem::take(&mut deferred_boundary)
                                || holdings_changed_under_wait;
                            let idle_drafter_check = self.requests.is_empty()
                                && (self.last_adaptive_yield_signal.is_some()
                                    || self.domain.drafter_is_runtime_yielded());
                            if boundary || idle_drafter_check {
                                self.step(Some(&mut bindings), boundary)
                                    .map_err(|error| (None, error))?;
                                if self.unloaded {
                                    self.publish_ready().map_err(|error| (None, error))?;
                                    return Ok((
                                        Pipeline::Idle(bindings),
                                        self.ran(false, true).map_err(|error| (None, error))?,
                                    ));
                                }
                                // If retiring a finished request or settling yields
                                // just cleared `admission_waits`, re-enter selection
                                // immediately so waiting requests launch without
                                // waiting for a timer tick.
                                if had_admission_wait
                                    && !self.memory.admission_waits
                                    && !self.requests.is_empty()
                                {
                                    pipeline = Pipeline::Idle(bindings);
                                    continue;
                                }
                            }
                            // Waiting for work is no launch's service.
                            self.domain.host_idle();
                            self.pre_submit = None;
                            let ran = self.ran(false, self.unloaded).map_err(|error| (None, error))?;
                            if ran.reread == Reread::Settled {
                                self.memory.reading.mark_settled(self.domain.readings_generation());
                            }
                            return Ok((Pipeline::Idle(bindings), ran));
                        }
                    }
                }
            };
        }
    }

    /// The memory step at an event ([`MemoryStep::observe`]), `boundary`
    /// where it is a flight's: the timed reading it leaves kept for the
    /// run's end ([`Self::ran`]); an unload is the host's
    /// ([`MemoryHost::unload`]).
    fn step(&mut self, bindings: Option<&mut StateBindings>, boundary: bool) -> Result<(), RequestError> {
        let observed = self.observe(bindings, boundary)?;
        if observed.reread != Reread::Unread {
            self.reread = observed.reread;
        }
        Ok(())
    }

    /// What the run came to. A flight in progress, or an unload, owes no
    /// timed reading (`Reread::Settled`, clearing `worker_rereading`);
    /// otherwise the last step that read memory this run sets it, and when
    /// the worker has no live scheduled timer (`!worker_rereading` — e.g.
    /// right after transitioning `InFlight -> Idle` within the steady-state
    /// read interval, or after `Event::Reread` hit `MemoryReading::Beside`)
    /// or `reclaim_pending` / `reading.is_owed()` / `admission_waits` stands,
    /// `ran` re-derives the standing `Reread` so the worker never parks
    /// unwakeable on the condvar (#660).
    fn ran(&mut self, in_flight: bool, unload: bool) -> Result<Ran, RequestError> {
        let reread = std::mem::replace(&mut self.reread, Reread::Unread);
        let short_retry = || Reread::Stands {
            cost: PENDING_RETRY_MIN_REREAD,
            changed: true,
            ceiling: Some(PENDING_RETRY_MAX_REREAD),
        };
        let reread = if in_flight || unload {
            Reread::Settled
        } else {
            let needs_short_retry = self.memory.reclaim_pending || self.memory.reading.is_owed();
            let base = match reread {
                Reread::Stands { .. } | Reread::After(_) => reread,
                Reread::Settled if needs_short_retry => short_retry(),
                Reread::Settled if self.memory.admission_waits => {
                    self.standing_reread(ACTIVE_MIN_REREAD, false)?
                }
                Reread::Settled => Reread::Settled,
                Reread::Unread if needs_short_retry => short_retry(),
                Reread::Unread if !self.memory.worker_rereading => {
                    self.standing_reread(ACTIVE_MIN_REREAD, false)?
                }
                Reread::Unread => Reread::Unread,
            };
            // While any request is parked on a solo `WaitsOn::Memory` wait
            // without a progressing peer, cap the reread deadline so the
            // worker wakes promptly on recovery or at `SOLO_MEMORY_WAIT_TIMEOUT`
            // instead of backing off indefinitely (#698).
            match self.solo_memory_wait_remaining() {
                Some(remaining) => {
                    let bound = remaining.max(Duration::from_millis(1)).min(ACTIVE_MAX_REREAD);
                    match base {
                        Reread::Stands { cost, changed, ceiling } => Reread::Stands {
                            cost: cost.min(bound),
                            changed,
                            ceiling: Some(ceiling.map_or(bound, |c| c.min(bound))),
                        },
                        Reread::After(delay) => Reread::After(delay.min(bound)),
                        Reread::Settled | Reread::Unread => Reread::After(bound),
                    }
                }
                None => base,
            }
        };
        match reread {
            Reread::Stands { .. } | Reread::After(_) => self.memory.worker_rereading = true,
            Reread::Settled => self.memory.worker_rereading = false,
            Reread::Unread => {}
        }
        Ok(Ran { in_flight, unload, reread })
    }
}

/// What one memory step came to: whether the model unloaded, and the timed
/// reading it leaves ([`Reread`]).
struct Observed {
    unload: bool,
    reread: Reread,
}

/// The owner's memory between flights, on what a host gives it
/// ([`MemoryHost`]): every host takes these, and none has its own.
trait MemoryStep: MemoryHost + Sized {
    /// The memory step at an event: `boundary` where it is a flight's
    /// boundary, `bindings` there where no flight holds them. Returns
    /// whether the model unloaded, after terminating every request, and
    /// the timed reading the step leaves. This is the owner's own work,
    /// which serves no request: no launch is charged the time it takes
    /// (`ExecutorDomain::owner_worked`).
    fn observe(&mut self, bindings: Option<&mut StateBindings>, boundary: bool) -> Result<Observed, RequestError> {
        let began = std::time::Instant::now();
        let observed = self.observe_memory(bindings, boundary);
        let elapsed = began.elapsed();
        if boundary {
            self.domain().boundary_owner_worked(elapsed);
        } else {
            self.domain().owner_worked(elapsed);
        }
        observed
    }

    /// The OS is read only at events (design §4.8), never at every run of
    /// the owner: a flight's boundary, the completion of a change of ours
    /// (a measured load priced, a bank resize or a slot release finished),
    /// an OS pressure event, and a reading owed (the load's first, the
    /// worker's timed one, one a change beside deferred). The reading
    /// (`ExecutorDomain::read_memory`) never reads our own change as another
    /// program's, and a real shortage is answered once per reading, in its
    /// order (spec §4.5), each step only where the one before did not meet
    /// it:
    /// 1. cache yields in rank order at once (taken by the reading); each
    ///    holder frees what was taken of it here, and the bank follows its
    ///    target, derived from the ledgers afresh;
    /// 2. new work waits while the bank sits at its floor;
    /// 3. the named sequences are preempted, the lowest value first;
    /// 4. the model unloads, only on a shortage that holds across readings
    ///    spanning the store's lag with no change of ours pending.
    ///
    /// Where no flight holds the bindings, what claims took of the cache is
    /// freed and the bank follows its target at every step: neither reads
    /// the OS.
    fn observe_memory(&mut self, mut bindings: Option<&mut StateBindings>, boundary: bool) -> Result<Observed, RequestError> {
        // A cut of the expert bank a chain's encoding began beside its
        // running steps (`ExecutorDomain::take_running_release`) is a shrink
        // this owner holds as begun: the advance that finishes it reports
        // it as any.
        if let Some(tier) = self.domain().take_running_release() {
            let held = self.domain().held_bytes_of(tier);
            let reading = self.domain().sizing_terms(tier);
            self.begin_resize(tier, BankBegunFor::Shrink, held, reading)?;
        }
        // Own changes that complete here: newly stored costs price the load
        // first, so every decision past it is made on them; the expert
        // bank's and the graph slots' releases advance. The cache and each
        // sequence's state are valued afresh.
        let mut completed = false;
        if let Some(bindings) = bindings.as_deref_mut() {
            // A refusal (the device would not take the tier copy's grid) is a device
            // fault the load ends on, the experts still priced as before.
            if let Some(measures) = self.memory().measures.take() {
                self.domain().measure_load(measures, bindings).map_err(classify_domain_error)?;
                completed = true;
            }
            completed |= self.domain().advance_expert_rehome().map_err(classify_domain_error)?;
            completed |= self.advance_expert_bank()?;
            completed |= self.advance_slot_release();
            let prefix = self.prefix_value();
            self.domain().value_cache(prefix).map_err(classify_domain_error)?;
            self.domain().value_state().map_err(classify_domain_error)?;
        }
        let pressured = self.domain().take_pressure();
        if pressured {
            self.domain().stop_expert_rehome();
        }
        let readings_generation = self.domain().readings_generation();
        let (owed, after_idle) = self.memory().reading.begin_step(pressured, readings_generation);
        let read = match boundary || completed || owed || pressured {
            false => None,
            true => {
                let evictable = self.evictable();
                let reading = self
                    .domain()
                    .read_memory_at_boundary(bindings.as_deref_mut(), after_idle, &evictable)
                    .map_err(classify_domain_error)?;
                match reading {
                    MemoryReading::Read(read) => {
                        let holdings = self.domain().byte_holdings_generation();
                        self.memory().reading.on_read();
                        self.memory().last_read_holdings = Some(holdings);
                        self.memory().last_read_at = Some(Instant::now());
                        Some(read)
                    }
                    // A change off this thread stood beside the sample: its
                    // completion wakes the owner, whose step reads then.
                    MemoryReading::Beside => {
                        self.memory().reading.owe();
                        None
                    }
                }
            }
        };
        if let Some(bindings) = bindings {
            let holdings_before = self.domain().byte_holdings_generation();
            self.evaluate_runtime_drafter_yield(bindings)?;
            self.follow_yields(bindings)?;
            // Re-value caches after `read_memory()` or yield/drafter changes so
            // `follow_cache_targets()` (`reclaim_over_bank_ceiling` and
            // `next_bank_move`) always sees fresh `bank_marginal_*` and `Prefix`
            // valuations matching the post-reading ledger state.
            if read.is_some() || self.domain().byte_holdings_generation() != holdings_before {
                let prefix = self.prefix_value();
                self.domain().value_cache(prefix).map_err(classify_domain_error)?;
            }
            let sizing = [BankTier::Bank, BankTier::Host].map(|tier| self.domain().sizing_terms(tier));
            // `follow_cache_targets` runs only here (in `between_flights`) for
            // external `HostRam` pressure and bank growth targets — never to
            // make room for claims, which reclaim synchronously inside
            // `Ledger::admit_or_reclaim`. Both paths reach the same bank shrink
            // release (`ExpertBank::release_evicted`).
            self.follow_cache_targets(bindings, sizing)?;
            self.sync_drafter_yielded();
        }
        let Some(read) = read else {
            return Ok(Observed { unload: false, reread: Reread::Unread });
        };
        let response = read.response.unwrap_or_default();
        if response.unload {
            self.unload();
            return Ok(Observed { unload: true, reread: Reread::Settled });
        }
        // Each store's relief plan already shed its cache in `read_memory`;
        // a request two stores' plans name is evicted once.
        let preempt: BTreeSet<_> = response.preempt.into_iter().collect();
        let preempted = !preempt.is_empty();
        if preempted {
            let preempt = preempt.into_iter().collect::<Vec<_>>();
            tracing::info!(requests = ?preempt, "a real memory shortage preempts the requests worth least");
            self.preempt(&preempt)?;
        }
        // New work waits while a shortage holds the bank at its floor; the
        // reading that finds none lets it retry.
        let waited = std::mem::replace(&mut self.memory().admission_waits, response.admission_waits);
        if waited && !response.admission_waits {
            self.advance_epoch();
        }
        // The reading changed something where its response moved what we
        // hold (the ledgers' generation past the reading's own), or
        // preempted, or let new work in or held it back.
        let changed = preempted
            || waited != response.admission_waits
            || self.domain().memory_generation() != read.generation;
        let reread = self.standing_reread(read.cost, changed)?;
        Ok(Observed { unload: false, reread })
    }

    /// Derive the idle timed-reread schedule from the current memory standing.
    /// While `admission_waits` holds new work back, the standing is always at
    /// least `Active` even if preemption or cache shedding just relieved the
    /// shortage, because only a subsequent reading clears `admission_waits`
    /// (#660).
    fn standing_reread(&mut self, cost: Duration, changed: bool) -> Result<Reread, RequestError> {
        let standing = if self.memory().admission_waits {
            magnitude_executor::MemoryStanding::Active
        } else {
            self.domain().memory_standing().map_err(classify_domain_error)?
        };
        Ok(match standing {
            magnitude_executor::MemoryStanding::Active => Reread::Stands {
                cost: cost.max(ACTIVE_MIN_REREAD),
                changed,
                ceiling: self
                    .domain()
                    .others_interval()
                    .map(|interval| interval.clamp(ACTIVE_MIN_REREAD, ACTIVE_MAX_REREAD)),
            },
            magnitude_executor::MemoryStanding::Opportunity => Reread::Stands {
                cost: OPPORTUNITY_REREAD,
                changed: false,
                ceiling: Some(OPPORTUNITY_REREAD),
            },
            magnitude_executor::MemoryStanding::Settled => Reread::Settled,
        })
    }

    /// A resize of `tier`'s storage begun for `cause`, `held` the bytes the
    /// process held as it began: held as begun with the reading its target
    /// was derived from and the terms that moved since the store's last.
    fn begin_resize(
        &mut self,
        tier: BankTier,
        cause: BankBegunFor,
        held: u64,
        reading: magnitude_executor::SizingTerms,
    ) -> Result<(), RequestError> {
        let origin = ResizeOrigin::from_previous(
            self.memory().tiers[tier.index()].sized.replace(reading.clone()),
            &reading,
        );
        let begun = BankBegun { held, cause, reading, origin };
        self.memory().bank_begun(tier, begun).map_err(invariant("expert bank"))
    }

    /// Follow the expert bank's derived target
    /// (`ExecutorDomain::follow_cache_targets`): called only from `observe`
    /// (`between_flights`) for external `HostRam` pressure and bank growth
    /// targets, never for claims (which reclaim synchronously through
    /// `Ledger::admit_or_reclaim`); both shrink paths reach the same bank
    /// shrink release (`ExpertBank::release_evicted`). A resize it begins is
    /// held as begun, a growth as one and a shrink as the target's. One
    /// deferred or running is followed again at the next boundary, which
    /// derives afresh.
    fn follow_cache_targets(
        &mut self,
        bindings: &mut StateBindings,
        sizing: [magnitude_executor::SizingTerms; 2],
    ) -> Result<bool, RequestError> {
        self.sync_pinned_prefixes();
        let [before_bank, before_host] =
            [BankTier::Bank, BankTier::Host].map(|tier| self.domain().held_bytes_of(tier));
        let (wake, slot_wake) = (self.completion(), self.completion());
        let followed = self.domain().follow_cache_targets(bindings, wake, slot_wake).map_err(classify_domain_error)?;
        let (tier, cause) = match followed {
            Followed::Grew(BankStep::Begun(tier)) => (tier, BankBegunFor::Growth),
            Followed::Shrank(BankStep::Begun(tier)) => (tier, BankBegunFor::Shrink),
            Followed::Shrank(BankStep::Running | BankStep::Deferred) => return Ok(true),
            Followed::Holds | Followed::Grew(_) | Followed::Shrank(BankStep::AtLimit) => return Ok(false),
        };
        let [bank, host] = sizing;
        let (before, reading) = match tier {
            BankTier::Bank => (before_bank, bank),
            BankTier::Host => (before_host, host),
        };
        self.begin_resize(tier, cause, before, reading)?;
        Ok(cause == BankBegunFor::Shrink)
    }

    /// Free what the ledger took of the load's non-bank cache, as its holders
    /// do: the domain's own kinds at once (`ExecutorDomain::release_yielded`)
    /// and the retained prefixes worth least while their cache is owed
    /// ([`MemoryHost::evict_owed_prefixes`]). The expert bank reclaims
    /// synchronously inside `Ledger::admit_or_reclaim` before any claim is
    /// handed out, never asynchronously on yield; `follow_cache_targets` runs
    /// only in `observe` (`between_flights`) for external `HostRam` pressure
    /// and bank growth.
    fn follow_yields(&mut self, bindings: &mut StateBindings) -> Result<Yielded, RequestError> {
        let (before, started, wake) = (self.domain().held_bytes(), std::time::Instant::now(), self.completion());
        let evicted = self.evict_owed_prefixes();
        let yielded = combine_yielded(evicted, self.domain().release_yielded(bindings, wake).map_err(classify_domain_error)?);
        if let Yielded::Released { released, returned } = yielded {
            tracing::info!(
                micros = started.elapsed().as_micros() as u64,
                held_before = before,
                held_after = self.domain().held_bytes(),
                state_released = released,
                state_returned = returned,
                "memory released: the cache the ledger took"
            );
            self.advance_epoch();
        }
        Ok(yielded)
    }

    /// At a flight boundary, finish the state pool's async release and the
    /// idle graph slots' release off the submitting thread
    /// (`ExecutorDomain::advance_state_pool_release`,
    /// `ExecutorDomain::advance_slot_release`). Either freed memory, so what
    /// waited on memory may retry. Whether one finished.
    fn advance_slot_release(&mut self) -> bool {
        let pool_released = self.domain().advance_state_pool_release();
        let slots = self.domain().advance_slot_release();
        if let Some(released) = slots {
            tracing::info!(
                slots = released.slots,
                released = released.bytes,
                release_micros = released.released.duration_since(released.began).as_micros() as u64,
                held_after = self.domain().held_bytes(),
                "graph slots released"
            );
        }
        if pool_released || slots.is_some() {
            self.advance_epoch();
            true
        } else {
            false
        }
    }

    /// At a flight boundary, advance the expert bank's resize
    /// (`ExecutorDomain::advance_expert_bank`). A finished one is recorded as
    /// a release is (a shrink as memory released, a growth as memory
    /// grown): how long it held this thread, the bank's slots after it,
    /// what the process held when it began and now, and the reading it
    /// began on with the terms of it that moved. A finished shrink freed
    /// memory: what waited on memory may retry. Whether one finished.
    fn advance_expert_bank(&mut self) -> Result<bool, RequestError> {
        let wake = self.completion();
        let Some((finished, held)) = self.domain().advance_expert_bank(wake).map_err(classify_domain_error)? else {
            return Ok(false);
        };
        let tier = self.domain().expert_holding_storage(finished.holding()).map_err(classify_domain_error)?;
        let after = self.domain().held_bytes_of(tier);
        let BankBegun { held: before, cause, reading, origin } = self.memory().tiers[tier.index()]
            .began
            .take()
            .ok_or_else(|| invariant("expert bank")(format!("a {tier:?} resize finished that never began")))?;
        let at_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| invariant("expert bank")(format!("the clock is before the Unix epoch: {error}")))?
            .as_millis() as u64;
        let resized = |from, to| cause.finished(from, to, at_unix_ms).map_err(invariant("expert bank"));
        // A finished resize has held this thread for a measured time, by
        // source: the call that began it, the boundaries' advances while it
        // ran, and the decisions that began nothing meanwhile.
        let micros = (held.total() * 1e6) as u64;
        let begun_micros = (held.begun * 1e6) as u64;
        let (advances, advance_micros) = (held.advances.count, (held.advances.seconds * 1e6) as u64);
        let (decisions, decision_micros) = (held.decisions.count, (held.decisions.seconds * 1e6) as u64);
        // Each step of the resize, in microseconds: those on this thread, and
        // how long before now the others happened, so a decode stall around
        // it is placed on the decode's timeline.
        let now = std::time::Instant::now();
        let before_now = |at: std::time::Instant| now.duration_since(at).as_micros() as u64;
        // The reading the resize began on: its store, its generation (as
        // its `memory read` record states it), how long before now it was
        // taken, its terms, the generation of the reading the store's last
        // resize began on (none for its first, whose term is `load`), the
        // terms that moved between the two, and the one whose change set
        // the target.
        let (before_generation, term, moved) = (origin.before_generation(), origin.term(), origin.moved());
        let read_before = before_now(reading.read_at);
        let (store, figures) = (reading.store, reading.figures);
        let reading = reading.reading;
        match finished {
            BankResized::Shrunk { holding, from, to, released, returned, times } => {
                self.domain().record_expert_resize(holding, resized(from, to)?);
                tracing::info!(
                    micros,
                    begun_micros,
                    advances,
                    advance_micros,
                    decisions,
                    decision_micros,
                    bank_slots = self.domain().expert_bank_slots(),
                    ?holding,
                    from,
                    to,
                    released,
                    returned,
                    held_before = before,
                    held_after = after,
                    store = ?store,
                    reading,
                    before_generation,
                    term,
                    read_before,
                    figures = ?figures,
                    moved = ?moved,
                    deciding_micros = times.decided.duration_since(held.started).as_micros() as u64,
                    queued_micros = times.queued.as_micros() as u64,
                    planned_micros = times.planned.as_micros() as u64,
                    plan_picked_micros = times.trips[0].picked.as_micros() as u64,
                    plan_served_micros = times.trips[0].served.as_micros() as u64,
                    commit_picked_micros = times.trips[1].picked.as_micros() as u64,
                    commit_served_micros = times.trips[1].served.as_micros() as u64,
                    decided_before = before_now(times.decided),
                    prepared_before = before_now(times.prepared),
                    installed_before = before_now(times.installed),
                    released_before = before_now(times.released),
                    "memory released"
                );
                self.advance_epoch();
            }
            // A growth's `prepared` is when its first slot joined and
            // `installed` its last (`ResizeTimes`).
            BankResized::Grown { holding, from, to, grown, refused, times } => {
                self.domain().record_expert_resize(holding, resized(from, to)?);
                tracing::info!(
                    micros,
                    begun_micros,
                    advances,
                    advance_micros,
                    decisions,
                    decision_micros,
                    bank_slots = self.domain().expert_bank_slots(),
                    ?holding,
                    from,
                    to,
                    grown,
                    refused = refused.as_ref().map(ToString::to_string),
                    held_before = before,
                    held_after = after,
                    store = ?store,
                    reading,
                    before_generation,
                    term,
                    read_before,
                    figures = ?figures,
                    moved = ?moved,
                    decided_before = before_now(times.decided),
                    prepared_before = before_now(times.prepared),
                    installed_before = before_now(times.installed),
                    released_before = before_now(times.released),
                    "memory grown"
                )
            }
            // Nothing changed: no resize of the holding is recorded.
            BankResized::Stopped { holding, at, .. } => {
                tracing::info!(?holding, at, store = ?store, reading, term, read_before, figures = ?figures, moved = ?moved, "the expert bank's growth stopped before its first slot")
            }
            // Only a growth needs memory: a shrink's refusal broke the bank,
            // which reports it as an invariant violation instead.
            BankResized::GrowthRefused { holding, at, refusal } => {
                if cause != BankBegunFor::Growth {
                    return Err(invariant("expert bank")(format!("a shrink of {holding:?} reported a refusal: {refusal}")));
                }
                tracing::warn!(?holding, at, %refusal, store = ?store, reading, term, read_before, figures = ?figures, moved = ?moved, "the expert bank's storage refused a growth")
            }
        }
        Ok(true)
    }

    /// The one path a claim short of memory takes, from its `first` try,
    /// trying again by `attempt`: first free the cache the ledger took for
    /// claims already admitted ([`MemoryStep::follow_yields`]); where that
    /// frees nothing, ask the device's ledger for relief that covers what
    /// the claim lacks, taking cache, and where `preempting`, the requests
    /// that can be evicted now (`Ledger::plan_relief`), and carry it out
    /// whole: its cache yields and its requests are evicted
    /// ([`MemoryHost::preempt`]). Where no relief covers it, nothing yields. Each
    /// that freed anything tries again; one that
    /// frees memory only later (a round's end, slots releasing off this
    /// thread, the expert bank's shrink) leaves the claim pending, and the
    /// caller decides from there whether it waits or fails. Pending is
    /// only ever a change under way, whose end advances the epoch.
    fn relieve<T>(
        &mut self,
        bindings: &mut StateBindings,
        first: Result<T, DomainError>,
        preempting: bool,
        attempt: impl FnMut(&mut Self, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
    ) -> Result<Relieved<T>, RequestError> {
        self.relieve_excluding(bindings, first, preempting, |_| &[], attempt)
    }

    /// One capacity-relief pass for `capacity`, shared by [`Self::relieve_excluding`]
    /// and mid-submit capacity recovery in [`Owner::advance`]. Capacity relief
    /// (prefix eviction, ledger reclaim, bank shrink, preemption) is non-steady-state
    /// memory management work and is excluded from the next launch's host/verify turn.
    fn relieve_capacity_step(
        &mut self,
        bindings: &mut StateBindings,
        capacity: &magnitude_executor::CapacityError,
        preempting: bool,
        excluded: impl FnMut(&Self) -> &'static [CacheKind],
        exhausted: &mut BTreeSet<magnitude_executor::memory::ledger::EntryId>,
    ) -> Result<ReliefStep, RequestError> {
        let began = Instant::now();
        let result = self.relieve_capacity_step_inner(bindings, capacity, preempting, excluded, exhausted);
        self.domain().owner_worked(began.elapsed());
        result
    }

    fn relieve_capacity_step_inner(
        &mut self,
        bindings: &mut StateBindings,
        capacity: &magnitude_executor::CapacityError,
        preempting: bool,
        mut excluded: impl FnMut(&Self) -> &'static [CacheKind],
        exhausted: &mut BTreeSet<magnitude_executor::memory::ledger::EntryId>,
    ) -> Result<ReliefStep, RequestError> {
        let mut any_pending = false;
        loop {
            match self.follow_yields(bindings)? {
                Yielded::Released { .. } => return Ok(ReliefStep::Retry),
                Yielded::Pending => return Ok(ReliefStep::Pending),
                Yielded::Nothing => {}
            }
            if matches!(capacity.resource, ResourceKind::StateRows | ResourceKind::RecurrentBanks) {
                // `StateStore` row/bank capacity is not tracked by
                // the byte ledger (`plan_relief_excluding` returns
                // `None`). Evict retained prefixes (including spared
                // conversation checkpoints) directly so idle cached
                // prefixes never refuse a live request for rows or
                // recurrent banks.
                return if self.evict_one_prefix() {
                    self.advance_epoch();
                    Ok(ReliefStep::Retry)
                } else {
                    Ok(ReliefStep::Exhausted)
                };
            }
            let lacks = capacity.lacks();
            debug_assert!(lacks > 0, "CapacityError::lacks must be positive");
            let evictable = self.evictable();
            let excluded_kinds = excluded(self);
            let allow = match preempting {
                true if !excluded_kinds.is_empty() => Relief::CacheAndRequestsExcluding {
                    requests: &evictable,
                    excluded: excluded_kinds,
                },
                true => Relief::CacheAndRequests(&evictable),
                false if !excluded_kinds.is_empty() => Relief::CacheExcluding(excluded_kinds),
                false => Relief::CacheOnly,
            };
            let plan = self.domain().plan_relief_excluding(capacity.resource, lacks, allow, exhausted);
            // Before executing a device-memory relief plan that would detach
            // warm `IdleClass` (`CacheKind::GraphSlots`), evict retained KV
            // `CacheKind::Prefix`, preempt live requests, or exhaust cache,
            // yield any resident runtime-yieldable optional drafter first.
            if matches!(capacity.resource, ResourceKind::DeviceMemory | ResourceKind::RequestState)
                && self.domain().drafter_is_runtime_yieldable()
                && plan.as_ref().is_none_or(|p| p.yields_graph_slots_or_prefix() || !p.preempt().is_empty())
            {
                let freed = self
                    .domain()
                    .yield_drafter_under_pressure(bindings, "capacity relief")
                    .map_err(classify_domain_error)?;
                if freed > 0 {
                    self.sync_drafter_yielded();
                    self.advance_epoch();
                    return Ok(ReliefStep::Retry);
                }
            }
            let Some(plan) = plan else {
                if any_pending {
                    self.memory().reclaim_pending = true;
                    return Ok(ReliefStep::Pending);
                }
                return Ok(ReliefStep::Exhausted);
            };
            self.sync_pinned_prefixes();
            let owed = self.domain().execute_relief(plan);
            any_pending |= owed.pending;
            let newly_exhausted = owed.exhausted.iter().fold(false, |any, &id| exhausted.insert(id) || any);
            if !owed.preempt.is_empty() {
                self.preempt(&owed.preempt)?;
            }
            // Retry when physical memory was freed synchronously
            // (reclaimed cache or preempted requests) or by
            // `follow_yields`. If a backed reclaimer reported `Pending`
            // (busy with a flight/gap), wait via `ReliefStep::Pending`
            // rather than falsely exhausting relief (#620). If only
            // logical/deferred cache was drained from the ledger without
            // freeing physical memory, or a reclaimer reported `AtFloor`,
            // loop to plan relief from the remaining cache tiers (e.g.
            // `CacheKind::Bank`) before giving up.
            match self.follow_yields(bindings)? {
                Yielded::Released { .. } => return Ok(ReliefStep::Retry),
                Yielded::Pending => return Ok(ReliefStep::Pending),
                Yielded::Nothing => match owed.reclaimed > 0 || !owed.preempt.is_empty() {
                    true => return Ok(ReliefStep::Retry),
                    false if owed.yielded > 0 || newly_exhausted => continue,
                    false if any_pending => {
                        self.memory().reclaim_pending = true;
                        return Ok(ReliefStep::Pending);
                    }
                    false => return Ok(ReliefStep::Exhausted),
                },
            }
        }
    }

    fn relieve_excluding<T>(
        &mut self,
        bindings: &mut StateBindings,
        first: Result<T, DomainError>,
        preempting: bool,
        mut excluded: impl FnMut(&Self) -> &'static [CacheKind],
        mut attempt: impl FnMut(&mut Self, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
    ) -> Result<Relieved<T>, RequestError> {
        let mut current = first;
        let mut exhausted: BTreeSet<magnitude_executor::memory::ledger::EntryId> = BTreeSet::new();
        loop {
            let step = match &current {
                Err(DomainError::Capacity(capacity)) => {
                    self.relieve_capacity_step(bindings, capacity, preempting, &mut excluded, &mut exhausted)?
                }
                _ => ReliefStep::Exhausted,
            };
            match step {
                ReliefStep::Retry => current = attempt(self, bindings)?,
                ReliefStep::Pending => return Ok(Relieved { current, pending: true }),
                ReliefStep::Exhausted => return Ok(Relieved { current, pending: false }),
            }
        }
    }
}

impl<H: MemoryHost> MemoryStep for H {}

/// The owner's memory step at an event, `bindings` there where no flight
/// holds them: memory read now, the expert bank's running resize advanced
/// and its derived target followed, and a real shortage answered in order,
/// the model unloaded only where it persists. Whether it unloaded. The one
/// step every host runs: the owner at each of its events, and an instrument
/// that drives the domain below the scheduler at each of its own, each of
/// which is a flight's boundary.
pub fn between_flights<H: MemoryHost>(host: &mut H, bindings: Option<&mut StateBindings>) -> Result<bool, RequestError> {
    let holdings = host.domain().byte_holdings_generation();
    let boundary = host.memory().boundary_read_due(holdings, true);
    host.observe(bindings, boundary).map(|observed| observed.unload)
}

/// The one relief of a claim short of memory, for every host: from its
/// `first` try, retried by `attempt` after each release
/// ([`MemoryStep::relieve`]); where `preempting`, the host's evictable
/// requests may be preempted for it.
pub fn relieve<H: MemoryHost, T>(
    host: &mut H,
    bindings: &mut StateBindings,
    first: Result<T, DomainError>,
    preempting: bool,
    attempt: impl FnMut(&mut H, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
) -> Result<Relieved<T>, RequestError> {
    host.relieve(bindings, first, preempting, attempt)
}

impl<F: ProgramFamily> Service<F> {
    /// Whether `request` waits on memory to become resident: it never was,
    /// and memory is being reclaimed or its last attempt was refused for
    /// memory. Preemption is the only eviction and it counts itself
    /// (`preemption_debt`), so a non-resident request without that debt never
    /// was resident; a preempted one is not refused, mid-prefill included.
    /// Such a request is the one refused once only the model's unload could
    /// make room for it.
    fn waits_on_memory(&self, request: &Request) -> bool {
        request.record.preemption_debt == 0
            && matches!(&request.state, State::Between(_, Stage::NonResident(Some(Wait { on: WaitsOn::Memory, .. }))))
    }

    /// End the waits that have ended in place, then report the requests
    /// selection can start while keeping every record owner-held in
    /// `self.requests`.
    fn selectable_requests(&mut self) -> BTreeSet<RequestId> {
        let epoch = self.epoch;
        let awaiting = self
            .requests
            .iter()
            .filter_map(|(&id, request)| match request.state {
                State::Between(_, Stage::AwaitingPrefix { producer, through }) => {
                    Some((id, producer, through))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        for (id, producer, through) in awaiting {
            let waiter = self.requests[&id].state.generation();
            let cached = self
                .prefix_cache
                .borrow()
                .deepest(PrefixPath::of(waiter), waiter.resume_bound())
                >= through;
            if cached {
                if let State::Between(_, stage) = &mut self.requests.get_mut(&id).unwrap().state {
                    *stage = Stage::NonResident(None);
                }
                continue;
            }
            if self
                .requests
                .get(&producer)
                .is_some_and(|peer| self.is_prefix_producer(waiter, peer, through))
            {
                continue;
            }
            let replacement = self
                .requests
                .iter()
                .find(|(&peer_id, peer)| {
                    peer_id != id && self.is_prefix_producer(waiter, peer, through)
                })
                .map(|(&peer_id, _)| peer_id);
            if let State::Between(_, stage) = &mut self.requests.get_mut(&id).unwrap().state {
                *stage = match replacement {
                    Some(producer) => Stage::AwaitingPrefix { producer, through },
                    None => Stage::NonResident(None),
                };
            }
        }
        let mut selectable = BTreeSet::new();
        for (&id, request) in &mut self.requests {
            match &mut request.state {
                State::Between(_, Stage::NonResident(wait) | Stage::Pending(_, wait))
                | State::Parked(_, _, wait) => {
                    if wait.is_some_and(|wait| epoch.changed_since(wait.at)) {
                        *wait = None;
                    }
                }
                State::Between(_, Stage::Ready | Stage::AwaitingPrefix { .. } | Stage::AwaitingCredit) => {}
            }
            let ready = match &request.state {
                State::Between(generation, Stage::Ready) => {
                    generation.finish_reason().is_none()
                        || owes_reconciliation(&request.record, generation)
                }
                State::Between(_, Stage::NonResident(None) | Stage::Pending(_, None))
                | State::Parked(_, _, None) => true,
                State::Between(
                    _,
                    Stage::NonResident(Some(_))
                    | Stage::Pending(_, Some(_))
                    | Stage::AwaitingPrefix { .. }
                    | Stage::AwaitingCredit,
                )
                | State::Parked(_, _, Some(_)) => false,
            };
            if ready {
                selectable.insert(id);
            }
        }
        selectable
    }

    fn select(&mut self, bindings: &mut StateBindings) -> Result<Selected, Fatal> {
        let selectable = self.selectable_requests();
        let mut holder = self.domain.chain_holder();
        // A holder that is no longer scheduled ended mid-chain: its chain
        // concludes, its state the one its reconciled chunks reached.
        if holder.is_some_and(|holder| !selectable.contains(&holder)) {
            self.domain
                .conclude_chain()
                .map_err(|error| (None, classify_domain_error(error)))?;
            holder = None;
        }
        let operations = selectable
            .iter()
            .map(|&id| {
                let request = &self.requests[&id];
                let record = &request.record;
                let generation = request.state.generation();
                let reconciliation = owes_reconciliation(record, generation);
                let prefill = !reconciliation
                    && (!generation.is_resident()
                        || generation.resident_position() < generation.usage().prompt_tokens);
                ScheduledOperation {
                    identity: id,
                    phase: if prefill { Phase::Prefill } else { Phase::Decode },
                    active: record.service_ns > 0,
                    resident: generation.is_resident(),
                    waiting_since_ns: record.waiting_since,
                    service_ns: record.service_ns,
                    preemption_debt: record.preemption_debt,
                    // Its next chunk claims the chain's queued launch before
                    // any other round could orphan it.
                    holds_chain: holder == Some(id),
                }
            })
            .collect::<Vec<_>>();
        let selection = self
            .scheduler
            .select(&operations, self.now)
            .map_err(|error| (None, invariant("scheduler")(error)))?;
        // Idle, the stores' spare state and idle graph slots stay the
        // ledger's cache: they are freed only as it takes them
        // (`ExecutorDomain::release_yielded`), never apart from it.
        let Some(mut selection) = selection else {
            return Ok(Selected::Empty);
        };
        // A decode launch's forwards chain all or none ([`chained`]): it
        // takes the selected requests alike in this with the first, a
        // chained launch within its rows (`ExecutorDomain::chained_rows`),
        // the budget its queued pass was held to. Any other is left
        // out of the selection, uncharged, so its wait carries it ahead of
        // those the launch serves, and it leads a launch of its own kind.
        let chaining = matches!(selection.phase(), Phase::Decode)
            && selection
                .requests()
                .first()
                .is_some_and(|id| chained(&self.requests[id].state));
        let requests = selection
            .requests()
            .iter()
            .copied()
            .filter(|id| {
                !matches!(selection.phase(), Phase::Decode)
                    || chained(&self.requests[id].state) == chaining
            })
            .collect::<Vec<_>>();
        // Requests take rows from one phase-wide token budget in selection
        // order. Additional ready requests wait for the next round. For
        // prefill, cap the budget to the largest sealed prefill row bucket
        // whose 1-place `prefill_arena` fits in free + reclaimable device
        // room (preserving full `prefill_tokens()` whenever headroom suffices).
        let mut budget = match selection.phase() {
            Phase::Prefill => self
                .domain
                .fitting_prefill_rows(self.scheduler.limits().prefill_tokens()),
            Phase::Decode if chaining => self.domain.chained_rows(),
            Phase::Decode => self.scheduler.limits().decode_tokens,
        };
        // The round's vocabulary work: selected target rows and drafting
        // requests together stay within the selection bound. Every such
        // charge also takes a row from the decode budget, so only a prefill
        // round finishing more prompts than the bound meets it.
        let mut launch = Launch::new(self.scheduler.limits().selection_bound());
        // Guessed rows, where every request decodes in front passes, in the
        // form and as many and as deep as the domain grants (`FrontRows`): a
        // claim of the pass queued behind the last, or one the host builds
        // in the form and to the depth the regime prices least. Such a
        // launch reserves every request before it is priced and builds them
        // after (`Launch::build`), so it prices exactly the requests it
        // builds.
        let mut reserved = Vec::new();
        let mut attempted = 0;
        let drafter_yielded = self.domain.drafter_is_runtime_yielded();
        for id in &requests {
            self.requests[id]
                .state
                .generation()
                .observe_drafter_yielded(drafter_yielded);
        }
        if matches!(selection.phase(), Phase::Decode) {
            let prior = self
                .domain
                .streamed_verify_prior(requests.len())
                .map_err(|error| (None, classify_domain_error(error)))?;
            let partial_bank = self.domain.is_partial_expert_bank();
            let cover_reading = self.domain.expert_cover().is_some_and(|cover| cover.reading);
            let prices = self.domain.launch_prices().cloned();
            for id in &requests {
                let gen = self.requests[id].state.generation();
                // Always propagate live `cover_reading` unconditionally on every
                // decode step, decoupled from `Option<StreamedVerifyPrior>`, so
                // a transient `None` prior on a partial bank (e.g. right after
                // cover completion or a bank resize) can never freeze
                // `cover_reading = true`.
                gen.observe_cover_reading(cover_reading);
                // On a partial expert bank, `streamed_verify_prior()` temporarily
                // returns `None` right after a bank resize until the watcher
                // observes its first post-resize shadow miss. Never wipe proven
                // `target_costs` or `verify_prior` across that transient gap;
                // only clear `verify_prior` when the load is actually resident.
                if prior.is_some() || !partial_bank {
                    gen.observe_streamed_prior(prior.clone());
                }
                gen.observe_launch_prices(prices.clone());
            }
        }
        // Requests whose drafted blocks await verification share the launch
        // that verifies them: its rows go to the proposals most often right,
        // whichever request drafted them.
        let drafted = requests
            .iter()
            .filter_map(|id| Some((*id, self.requests[id].state.generation().draft_outlook()?)))
            .collect::<Vec<_>>();
        let outlooks = drafted
            .iter()
            .map(|(_, outlook)| outlook.clone())
            .collect::<Vec<_>>();
        let shares = magnitude_generation::share_rows(
            &outlooks,
            budget * drafted.len() / requests.len().max(1),
        )
        .map(|shares| {
            drafted
                .iter()
                .map(|(id, _)| *id)
                .zip(shares)
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();
        for &id in &requests {
            // A reserved round holds a row, the fewest it takes, until its
            // launch builds it.
            let remaining_rows = budget.saturating_sub(launch.rows + reserved.len());
            if remaining_rows == 0 {
                break;
            }
            let allowance = if chaining {
                // Built at its exact row and the guessed rows its launch
                // grants it (`FrontRows::grant`), within these.
                remaining_rows
            } else {
                // Share the remaining rows across requests still eligible in
                // this round. A lone request can use the whole budget, while
                // peers get compatible chunks instead of the first request
                // consuming it.
                shares
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| remaining_rows.div_ceil(requests.len() - attempted))
                    .min(remaining_rows)
            };
            attempted += 1;
            let Request { record, state } = self.requests.remove(&id).expect("selected request");
            let candidate = Candidate::from_state(state);
            let was_non_resident = matches!(candidate, Candidate::NonResident(_));
            let launch_empty = launch.rows == 0 && reserved.is_empty();
            // On a fatal error every selected request, started or not, goes
            // back where the owner terminates it with that error: one held
            // here would be dropped without its outcome.
            let reservation = match self.reserve(
                id,
                record,
                candidate,
                allowance,
                remaining_rows,
                launch_empty,
                launch.selections,
                bindings,
            ) {
                Ok(reservation) => reservation,
                Err((_, error)) => {
                    self.return_reserved(reserved);
                    return Err((Some(launch.members), error));
                }
            };
            // Making a long-context prefill request resident allocates its KV
            // state on the device; re-check the largest prefill row bucket
            // that fits in the remaining device room before lowering its chunk.
            if was_non_resident && matches!(selection.phase(), Phase::Prefill) {
                budget = budget.min(self.domain.fitting_prefill_rows(budget));
            }
            let start = match reservation {
                Reservation::Returned(request) => Start::Returned(request),
                Reservation::Composed(member, work) => {
                    assert!(!chaining, "a chaining launch selects only ready requests");
                    Start::Joined(member, work)
                }
                Reservation::Round(round) if chaining => {
                    reserved.push((id, round));
                    continue;
                }
                Reservation::Round(round) => {
                    if matches!(selection.phase(), Phase::Prefill) {
                        let room_rows = budget.saturating_sub(launch.rows);
                        if !launch_empty && room_rows == 0 {
                            Start::Returned(round.into_request())
                        } else {
                            let build_rows = allowance.min(room_rows).max(1);
                            round.build(id, build_rows, FrontGrant::UpTo(0), |publishes| self.domain.publish_behind(id, publishes))
                        }
                    } else {
                        round.build(id, allowance, FrontGrant::UpTo(0), |publishes| self.domain.publish_behind(id, publishes))
                    }
                }
            };
            if let Err(error) = launch.join(id, start, &mut self.requests) {
                return Err((Some(launch.members), error));
            }
        }
        if chaining {
            let passes = reserved.iter().map(|(id, round)| (*id, round.front_guess()));
            let fronts = FrontRows::of(passes, budget, |requests, fronted| self.domain.front_pass(requests, fronted));
            let fronts = match fronts {
                Ok(fronts) => fronts,
                Err(error) => {
                    self.return_reserved(reserved);
                    return Err((None, classify_domain_error(error)));
                }
            };
            let domain = &mut self.domain;
            let built = launch.build(reserved, &fronts, &mut self.requests, |id, publishes| {
                domain.publish_behind(id, publishes)
            });
            if let Err(error) = built {
                return Err((Some(launch.members), error));
            }
        }
        if launch.operations.is_empty() {
            self.scheduler.completed(selection, 0);
            return Ok(Selected::Retry);
        }
        let joined: Vec<RequestId> = requests[..attempted]
            .iter()
            .copied()
            .filter(|id| launch.members.contains_key(id))
            .collect();
        if let Err(error) = selection.retain(&joined) {
            return Err((Some(launch.members), invariant("scheduler")(error)));
        }
        Ok(Selected::Round(Round {
            selection,
            started: self.now,
            members: launch.members,
            groups: group(&self.domain, launch.operations).into_iter().collect(),
        }))
    }

    /// Requests reserved for a launch that then failed go back as they were
    /// selected, ready.
    fn return_reserved(&mut self, reserved: Vec<(RequestId, ReservedRound)>) {
        for (id, round) in reserved {
            self.requests.insert(id, round.into_request());
        }
    }

    /// Reserve a selected request's start: everything that can turn it
    /// back, its work's selection charge, row budget, residency and its round's
    /// ([`ReservedRound::reserve`]), so whatever it reserves joins the
    /// launch.
    #[allow(clippy::too_many_arguments)]
    fn reserve(
        &mut self,
        id: RequestId,
        mut record: Record,
        candidate: Candidate,
        allowance: usize,
        remaining_rows: usize,
        launch_empty: bool,
        selections: usize,
        bindings: &mut StateBindings,
    ) -> Result<Reservation, Fatal> {
        // Work composed before this round joins as it is, or waits. Admit on
        // an empty launch even if composed work exceeds `remaining_rows` so a
        // parked request never starves, while preventing a peer from pushing a
        // non-empty launch past its row budget.
        if candidate.composed().is_some_and(|work| {
            selection_charge(work) > selections
                || (!launch_empty && composed_rows(work) > remaining_rows)
        }) {
            return Ok(Reservation::Returned(Request {
                record,
                state: candidate.into_state(),
            }));
        }
        record.clock.serve(Instant::now());
        let generation = match candidate {
            Candidate::Parked(round, work) => {
                return Ok(Reservation::Composed(
                    Member {
                        record,
                        state: Membership::Started(round),
                    },
                    work.0,
                ));
            }
            Candidate::Pending(generation, work) => {
                return Ok(Reservation::Composed(
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                    work.0,
                ));
            }
            Candidate::Ready(generation) => generation,
            Candidate::NonResident(generation) => {
                let residency = match self.make_resident(id, &mut record, generation, bindings) {
                    Ok(residency) => residency,
                    // No map holds `record` now: it takes the error itself.
                    Err((members, error)) => {
                        if let Some(publication) = record.publication.take() {
                            publication.sender.fail(error.clone());
                        }
                        return Err((members, error));
                    }
                };
                match residency {
                    Residency::Resident(generation, encodes) => match Work::new(encodes) {
                        Some(work) => {
                            return Ok(Reservation::Composed(
                                Member {
                                    record,
                                    state: Membership::Generation(generation),
                                },
                                work.0,
                            ));
                        }
                        None => generation,
                    },
                    Residency::Waiting(generation, wait) => {
                        return Ok(Reservation::Returned(Request {
                            record,
                            state: State::Between(generation, Stage::NonResident(Some(wait))),
                        }));
                    }
                    Residency::Failed(generation) => {
                        return Ok(Reservation::Returned(Request {
                            record,
                            state: State::Between(generation, Stage::Ready),
                        }));
                    }
                }
            }
        };
        Ok(ReservedRound::reserve(record, generation, allowance, selections, &mut self.epoch))
    }

    /// The single transition that makes a request resident: from the deepest
    /// cached prefix of its path below its resume bound, or from fresh state.
    fn make_resident(
        &mut self,
        id: RequestId,
        record: &mut Record,
        mut generation: Generation,
        bindings: &mut StateBindings,
    ) -> Result<Residency, Fatal> {
        let fatal = |error: RequestError| (None, error);
        // A real shortage holds new work back while the bank sits at its
        // floor (`MemoryResponse::admission_waits`).
        if self.memory.admission_waits {
            if self.progressing_state_beside(&BTreeSet::from([id])) {
                record.solo_memory_wait_since = None;
            } else {
                let since = *record.solo_memory_wait_since.get_or_insert(self.now);
                if self.solo_memory_wait_expired(since) {
                    record.solo_memory_wait_since = None;
                    fail_generation(record, &mut generation, memory_pressure_timeout_error());
                    return Ok(Residency::Failed(generation));
                }
            }
            return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Memory }));
        }
        // It reserves the rows it is about to write as it opens: its prompt,
        // or the history it replays, and a launch's rows ahead
        // (`ExecutorDomain::open_state`), so no prompt row waits on memory.
        // Later rows are reserved ahead at its steps' boundaries
        // (`ExecutorDomain::provision`).
        let already_shifted = generation.prompt_end().saturating_sub(generation.prompt().len()) as u64;
        let rows = (generation.resume_bound() as u64).saturating_add(
            record
                .mongrel_kv
                .as_ref()
                .map_or(0, |payload| u64::from(payload.n_tokens).saturating_sub(already_shifted)),
        );
        // Short of memory, it is relieved as any claim is ([`relieve`]),
        // taking cache alone, its prefix looked up afresh at each try, as an
        // eviction may drop it. While another request's chain is under way
        // the open changes no bindings: it waits for the chain's end, a
        // flight boundary.
        let prefix = record.prefix.is_some();
        // Scope `OpeningPrefixGuard` across the entire open + relief loop so
        // `relieve_excluding` (including synchronous `make_prefix_reclaimer`,
        // logical yield drain, and row/bank eviction) NEVER self-evicts the
        // opening request's own matched prefix entry while relieving capacity
        // from other caches (`Bank`, `GraphSlots`, `Spare`, or other prefixes).
        let _opening_guard = OpeningPrefixGuard {
            pinned: std::rc::Rc::clone(&self.pinned_prefixes),
        };
        let mongrel_kv = record.mongrel_kv.clone();
        let allow_mongrel_prefix_reuse = record.allow_mongrel_prefix_reuse;
        let open = |this: &mut Self, bindings: &mut StateBindings| {
                let Some(unchained) = this.domain.unchained(bindings) else {
                    this.pinned_prefixes.borrow_mut().opening = None;
                    return Ok(Ok(None));
                };
                let mut matched = match prefix {
                    true => this
                        .prefix_cache
                        .borrow_mut()
                        .lookup(PrefixPath::of(&generation), generation.resume_bound())
                        .map_err(invariant("prefix cache"))?
                        .map(|hit| {
                            (
                                OpenedPrefix {
                                    id: hit.id(),
                                    position: hit.position(),
                                    method: hit.method().clone(),
                                },
                                std::rc::Rc::clone(hit.state()),
                            )
                        }),
                    false => None,
                };
                // Hydrated MongrelKV requests always inject the verified page atomically.
                // When `pos_offset == 0`, start fresh (never reusing text prefix cache).
                // When `pos_offset > 0`, `[0, pos_offset)` may reuse a standard warmed
                // system-prompt prefix before appending the isolated MongrelKV page
                // (`spec/SECURITY.md` §5).
                let mut inject_payload: Option<&magnitude_state::mongrelkv::VerifiedMongrelKvPayload> =
                    None;
                if let Some(ref payload) = mongrel_kv {
                    if payload.pos_offset > 0 && allow_mongrel_prefix_reuse {
                        let std_path = PrefixPath::new(
                            None,
                            generation.prompt(),
                            generation.generated(),
                            generation.layout(),
                            generation.coordinates(),
                            generation.method_choice(),
                        );
                        matched = this
                            .prefix_cache
                            .borrow_mut()
                            .lookup(std_path, (payload.pos_offset as usize).saturating_add(1))
                            .map_err(invariant("prefix cache"))?
                            .filter(|hit| hit.position() == payload.pos_offset as usize)
                            .map(|hit| {
                                (
                                    OpenedPrefix {
                                        id: hit.id(),
                                        position: hit.position(),
                                        method: hit.method().clone(),
                                    },
                                    std::rc::Rc::clone(hit.state()),
                                )
                            });
                    } else {
                        matched = None;
                    }
                    inject_payload = Some(payload);
                }
                this.sync_pinned_prefixes(None);
                {
                    let mut pinned = this.pinned_prefixes.borrow_mut();
                    pinned.opening = matched.as_ref().map(|(opened, _)| opened.id);
                    if let Some((opened, _)) = matched.as_ref() {
                        pinned.held.insert(opened.id);
                    }
                }
                let from = matched
                    .as_ref()
                    .map(|(opened, state)| (state.as_ref(), opened.position));
                let opened = this.domain.open_state_with_mongrelkv_retention(
                    unchained,
                    id,
                    from,
                    rows,
                    inject_payload,
                    allow_mongrel_prefix_reuse,
                );
                let opened_prefix = matched.map(|(opened, _)| opened);
                Ok(opened.map(|(resident_pos, encodes)| {
                    Some((opened_prefix, resident_pos, inject_payload.is_some(), encodes))
                }))
            };
        let first = open(self, bindings).map_err(fatal)?;
        // Protect the idle drafter only when this request actually uses
        // drafting (not `MethodChoice::Plain`), and protect the idle vision
        // encoder only when the request's current resume position still has
        // uncached/unencoded image spans that require vision encoding.
        // Re-evaluated on each relief iteration because an earlier eviction can
        // drop the prefix cache entry that previously covered an image span.
        let uses_drafter = generation.method_choice() != MethodChoice::Plain;
        let needs_vision = |this: &Self| -> bool {
            let from_state = prefix
                .then(|| {
                    this.prefix_cache
                        .borrow()
                        .peek(PrefixPath::of(&generation), generation.resume_bound())
                        .map(|(entry, position)| (std::rc::Rc::clone(entry.state()), position))
                })
                .flatten();
            let from = from_state
                .as_ref()
                .map(|(state, position)| (state.as_ref(), *position));
            this.domain.request_needs_vision_encode(id, from)
        };
        let mut relieved = self
            .relieve_excluding(
                bindings,
                first,
                false,
                |this| make_resident_excluded(uses_drafter, needs_vision(this)),
                open,
            )
            .map_err(fatal)?;
        // Tight-VRAM / long-context fallback: if protecting the optional idle
        // drafter still left the request short of capacity (with no pending
        // async relief), retry allowing `CacheKind::Drafter` eviction while
        // continuing to protect `CacheKind::Vision` whenever encoding is needed.
        if uses_drafter && !relieved.pending && matches!(relieved.current, Err(DomainError::Capacity(_))) {
            relieved = self
                .relieve_excluding(
                    bindings,
                    relieved.current,
                    false,
                    |this| make_resident_excluded(false, needs_vision(this)),
                    open,
                )
                .map_err(fatal)?;
        }
        generation.observe_drafter_yielded(self.domain.drafter_is_runtime_yielded());
        let (opened_prefix, resident_pos, hydrated_mongrelkv, encodes) = match relieved.current {
            Ok(Some(opened)) => opened,
            Ok(None) => return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Chain })),
            // New work waits for memory a change of ours will free.
            Err(DomainError::Capacity(error))
                if relieved.pending || self.progressing_state_beside(&BTreeSet::from([id])) =>
            {
                if self.progressing_state_beside(&BTreeSet::from([id])) {
                    record.solo_memory_wait_since = None;
                } else {
                    let since = *record.solo_memory_wait_since.get_or_insert(self.now);
                    if self.solo_memory_wait_expired(since) {
                        record.solo_memory_wait_since = None;
                        fail_generation(record, &mut generation, refused_alone(DomainError::Capacity(error)));
                        return Ok(Residency::Failed(generation));
                    }
                }
                return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Memory }));
            }
            Err(error) if is_fatal(&error) => return Err(fatal(classify_domain_error(error))),
            // Nothing of ours can make room: it fails at once.
            Err(error) => {
                fail_generation(record, &mut generation, refused_alone(error));
                return Ok(Residency::Failed(generation));
            }
        };
        let resumed = if hydrated_mongrelkv {
            let shift = record
                .mongrel_kv
                .as_ref()
                .map_or(0, |payload| payload.n_tokens as usize);
            generation.resume_hydrated(resident_pos, shift)
        } else {
            match &opened_prefix {
                Some(prefix) => generation.resume_at(Some((prefix.position, &prefix.method))),
                None => generation.resume_at(None),
            }
        };
        if let Err(error) = resumed {
            return match self.domain.release_state(&[id]) {
                Ok(()) => {
                    fail_generation(record, &mut generation, invariant("residency")(error));
                    Ok(Residency::Failed(generation))
                }
                Err(rollback) => Err(fatal(invariant("residency")(format!(
                    "{error}; executor rollback failed ({rollback})"
                )))),
            };
        }
        // The table rows of the tokens the host knows it will feed, its path
        // from where its state resumes, are prefetched ahead of their steps.
        let position = generation.resident_position();
        let path = generation.remaining_tokens_from(position);
        if let Err(error) = self.domain.prefetch_prompt(id, position, &path) {
            return Err(fatal(invariant("stored table prefetch")(error)));
        }
        if let Some(prefix) = &mut record.prefix {
            prefix.source = opened_prefix.map(|prefix| prefix.id);
        }
        record.solo_memory_wait_since = None;
        // Its host answers it admitted only now: one refused before this
        // never was.
        if let Some(publication) = &record.publication {
            publication.sender.began();
        }
        Ok(Residency::Resident(generation, encodes))
    }

    /// Submit the round's next groups until one is on the device or the
    /// round is exhausted.
    fn advance(&mut self, mut round: Round, mut bindings: StateBindings) -> Result<Pipeline<F>, Fatal> {
        let mut submit_retries = 0usize;
        let mut submit_exhausted: BTreeSet<magnitude_executor::memory::ledger::EntryId> = BTreeSet::new();
        let mut shrink_cap: Option<usize> = None;
        let mut max_group_places: Option<usize> = None;
        loop {
            let Some(group_) = round.groups.pop_front() else {
                let t_fin = self.pre_submit.is_some().then(Instant::now);
                self.finish_round(round)
                    .map_err(|error| (None, error))?;
                if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_fin) {
                    trace.finish_round += t.elapsed();
                }
                return Ok(Pipeline::Idle(bindings));
            };
            // Work of a request that ended while the round ran is dropped.
            let live = group_
                .operations()
                .iter()
                .all(|operation| {
                    round
                        .members
                        .get(&operation.request())
                        .is_some_and(|member| !ended(member.state.generation()))
                });
            if !live {
                let live = group_
                    .into_operations()
                    .into_iter()
                    .filter(|operation| {
                        round
                            .members
                            .get(&operation.request())
                            .is_some_and(|member| !ended(member.state.generation()))
                    })
                    .collect::<Vec<_>>();
                for group_ in group(&self.domain, live).into_iter().rev() {
                    round.groups.push_front(group_);
                }
                continue;
            }
            if group_.lane() != crate::domain::DomainLane::Head {
                let mut chunk_rows = self
                    .domain
                    .fitting_prefill_rows(self.scheduler.limits().prefill_tokens().max(1))
                    .max(1);
                if let Some(cap) = shrink_cap {
                    chunk_rows = chunk_rows.min(cap.max(1));
                }
                let decode_owed = round.selection.contended().then(|| self.scheduler.limits().decode_owed());
                let alone = round.members.len() == 1
                    && !self
                        .requests
                        .values()
                        .any(|other| competes(other, self.status(other)));
                // A chain opens only behind the round's last group: a later one would orphan it.
                let last = round.groups.is_empty();
                let t_plan = self.pre_submit.is_some().then(Instant::now);
                let planned = self.domain.plan_prompt(decode_owed, alone, last, |chunks| {
                    planned_prefill(&round, group_.operations(), chunk_rows, chunks)
                });
                if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_plan) {
                    trace.plan_prompt += t.elapsed();
                }
                if let Err(error) = planned {
                    return Err((Some(round.members), error));
                }
            }
            let t_prov = self.pre_submit.is_some().then(Instant::now);
            let provisioned = self.provision(&mut bindings, &mut round, group_, max_group_places);
            if self.domain.drafter_is_runtime_yielded() {
                self.sync_drafter_yielded_round(&round);
                self.sync_drafter_yielded();
            }
            if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_prov) {
                trace.provision += t.elapsed();
            }
            let group_ = match provisioned {
                Ok(Provisioned::Fits(group_)) => {
                    shrink_cap = None;
                    group_
                }
                Ok(Provisioned::Split(leading, trailing)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    max_group_places = None;
                    round.groups.push_front(trailing);
                    round.groups.push_front(leading);
                    continue;
                }
                Ok(Provisioned::Short(group_, wait)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.park(&mut round, group_, wait);
                    continue;
                }
                Ok(Provisioned::DegradeDrafter(group_, capacity)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.degrade_drafter(&mut round, group_, &capacity);
                    continue;
                }
                Ok(Provisioned::ShrinkPrefill(group_, max_rows)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = Some(max_rows);
                    max_group_places = None;
                    self.shrink_prefill(&mut round, group_, max_rows);
                    continue;
                }
                Ok(Provisioned::Refused(group_, error)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.refuse(&mut round, &group_, error);
                    continue;
                }
                Err(error) => return Err((Some(round.members), error)),
            };
            if group_.lane() == crate::domain::DomainLane::Head {
                if let Some(trace) = self.pre_submit.take() {
                    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                    eprintln!(
                        "flight head pre_submit total_ms={:.3} reconcile_target_ms={:.3} step_boundary_ms={:.3} publish_members_ms={:.3} finish_round_ms={:.3} step_idle_ms={:.3} publish_ready_ms={:.3} select_ms={:.3} plan_prompt_ms={:.3} provision_ms={:.3} drive_exits={}",
                        ms(trace.finish_done.elapsed()),
                        ms(trace.reconcile_target),
                        ms(trace.step_boundary),
                        ms(trace.publish_members),
                        ms(trace.finish_round),
                        ms(trace.step_idle),
                        ms(trace.publish_ready),
                        ms(trace.select),
                        ms(trace.plan_prompt),
                        ms(trace.provision),
                        trace.drive_exits,
                    );
                }
            } else {
                self.pre_submit = None;
            }
            match submit_group(
                &mut self.domain,
                bindings,
                &group_,
                max_group_places,
                self.wakes.completion(),
            ) {
                Ok(flight) => {
                    let mut prefix_uses = Vec::new();
                    let requests = group_
                        .operations()
                        .iter()
                        .map(Operation::request)
                        .collect::<BTreeSet<_>>();
                    for request in requests {
                        let source = round
                            .members
                            .get(&request)
                            .and_then(|member| member.record.prefix.as_ref()?.source);
                        if let Some(source) = source {
                            match self.prefix_cache.borrow_mut().begin_submitted_if_cached(source) {
                                Ok(true) => prefix_uses.push(source),
                                Ok(false) => {}
                                Err(error) => {
                                    return Err((Some(round.members), invariant("prefix cache")(error)));
                                }
                            }
                        }
                    }
                    return Ok(Pipeline::InFlight(
                        round,
                        ActiveGroup {
                            flight,
                            operations: group_.into_operations(),
                            prefix_uses,
                        },
                    ));
                }
                Err(SubmitFailure::Refused(error, returned)) => {
                    bindings = returned;
                    // On a device-memory capacity refusal, yield any resident
                    // runtime-yieldable optional drafter BEFORE stepping down
                    // a wide `IdleClass` or evicting KV prefix cache.
                    if let DomainError::Capacity(ref capacity) = error {
                        if matches!(capacity.resource, ResourceKind::DeviceMemory | ResourceKind::RequestState)
                            && self.domain.drafter_is_runtime_yieldable()
                            && submit_retries < MAX_SUBMIT_CAPACITY_RETRIES
                        {
                            match self
                                .domain
                                .yield_drafter_under_pressure(&mut bindings, "mid-submit capacity")
                            {
                                Ok(freed) if freed > 0 => {
                                    self.sync_drafter_yielded();
                                    self.sync_drafter_yielded_round(&round);
                                    self.advance_epoch();
                                    let _ = self.domain.close_unchained_group();
                                    if group_.lane() == crate::domain::DomainLane::Head
                                        || magnitude_executor::operations_require_head(group_.operations())
                                    {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.degrade_drafter(&mut round, group_, capacity);
                                        continue;
                                    }
                                    submit_retries += 1;
                                    round.groups.push_front(group_);
                                    continue;
                                }
                                Ok(_) => {}
                                Err(err) => {
                                    return Err((Some(round.members), classify_domain_error(err)));
                                }
                            }
                        }
                    }
                    // No chain started: close any unchained `GroupClass` opened
                    // by `provision()` before relief, parking, or refusal so it
                    // never leaks as permanent `CommittedKind::GroupClass`. On a
                    // byte capacity refusal while holding a wide multi-place
                    // class (`places > 1`), step down and release the wide
                    // `IdleClass` immediately so retry stays capped at 1 place
                    // instead of livelocking by re-allocating `places > 1`.
                    let stepped_down = matches!(
                        &error,
                        DomainError::Capacity(capacity)
                            if capacity.resource.measure() == magnitude_executor::ResourceMeasure::Bytes
                    ) && self.domain.step_down_unchained_group().unwrap_or(false);
                    if !stepped_down {
                        let _ = self.domain.close_unchained_group();
                    }
                    match error {
                        DomainError::Input(error) => {
                            submit_retries = 0;
                            submit_exhausted.clear();
                            max_group_places = None;
                            self.refuse(&mut round, &group_, RequestError::Input(error));
                        }
                        DomainError::Capacity(capacity) => {
                            if capacity.resource.measure()
                                == magnitude_executor::ResourceMeasure::Bytes
                            {
                                // Never let a mid-submit byte-capacity retry hold or widen
                                // into a multi-place `GroupClass` (`places > 1`) and consume
                                // the relief just reclaimed for `submit_group`.
                                max_group_places = Some(1);
                            }
                            if stepped_down && submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                submit_retries += 1;
                                tracing::warn!(
                                    resource = ?capacity.resource,
                                    lacks = capacity.lacks(),
                                    retry = submit_retries,
                                    "mid-submit capacity refusal stepped down wide group class to 1 place; retrying submission"
                                );
                                round.groups.push_front(group_);
                                continue;
                            }
                            let optional_head = self.head_optional_shortfall(&group_);
                            let block_unit = self.domain.relief_block_unit(capacity.resource);
                            if submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                let relief_ask =
                                    escalated_submit_capacity(&capacity, submit_retries, block_unit);
                                let step = match self.relieve_capacity_step(
                                    &mut bindings,
                                    &relief_ask,
                                    false,
                                    |this| group_provision_excluded(&this.domain, group_.operations()),
                                    &mut submit_exhausted,
                                ) {
                                    Ok(step) => step,
                                    Err(error) => return Err((Some(round.members), error)),
                                };
                                match step {
                                    ReliefStep::Retry => {
                                        submit_retries += 1;
                                        tracing::warn!(
                                            resource = ?capacity.resource,
                                            lacks = capacity.lacks(),
                                            relief_lacks = relief_ask.lacks(),
                                            retry = submit_retries,
                                            "mid-submit capacity refusal relieved; retrying submission"
                                        );
                                        round.groups.push_front(group_);
                                        continue;
                                    }
                                    ReliefStep::Pending => {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                        continue;
                                    }
                                    ReliefStep::Exhausted => {}
                                }
                            }
                            if optional_head {
                                submit_retries = 0;
                                submit_exhausted.clear();
                                max_group_places = None;
                                self.degrade_drafter(&mut round, group_, &capacity);
                                continue;
                            }
                            // Split a multi-request group before preempting,
                            // parking, or refusing so one tight submission
                            // never kills concurrent peers together and a
                            // smaller batch can fit on its own.
                            let group_ = match group_.split_last() {
                                Ok((leading, trailing)) => {
                                    submit_retries = 0;
                                    submit_exhausted.clear();
                                    max_group_places = None;
                                    round.groups.push_front(trailing);
                                    round.groups.push_front(leading);
                                    continue;
                                }
                                Err(whole) => whole,
                            };
                            // Single-request group still short after cache
                            // relief: withdraw other round members so they
                            // become evictable and attempt request preemption
                            // before parking or refusing.
                            if submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                let relief_ask =
                                    escalated_submit_capacity(&capacity, submit_retries, block_unit);
                                let own = group_
                                    .operations()
                                    .iter()
                                    .map(Operation::request)
                                    .collect::<BTreeSet<_>>();
                                let others = round
                                    .members
                                    .keys()
                                    .copied()
                                    .filter(|id| !own.contains(id))
                                    .collect::<BTreeSet<_>>();
                                if !others.is_empty() {
                                    self.withdraw(&mut round, &others);
                                }
                                let step = match self.relieve_capacity_step(
                                    &mut bindings,
                                    &relief_ask,
                                    true,
                                    |this| group_provision_excluded(&this.domain, group_.operations()),
                                    &mut submit_exhausted,
                                ) {
                                    Ok(step) => step,
                                    Err(error) => return Err((Some(round.members), error)),
                                };
                                match step {
                                    ReliefStep::Retry => {
                                        submit_retries += 1;
                                        tracing::warn!(
                                            resource = ?capacity.resource,
                                            lacks = capacity.lacks(),
                                            relief_lacks = relief_ask.lacks(),
                                            retry = submit_retries,
                                            "mid-submit capacity refusal relieved by preemption; retrying submission"
                                        );
                                        round.groups.push_front(group_);
                                        continue;
                                    }
                                    ReliefStep::Pending => {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                        continue;
                                    }
                                    ReliefStep::Exhausted => {}
                                }
                            }
                            submit_retries = 0;
                            submit_exhausted.clear();
                            max_group_places = None;
                            if self.others_stand(&group_) {
                                self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                continue;
                            }
                            self.refuse(
                                &mut round,
                                &group_,
                                classify_domain_error(DomainError::Capacity(capacity)),
                            );
                        }
                        other => return Err((Some(round.members), classify_domain_error(other))),
                    }
                }
                Err(SubmitFailure::Failed(error)) => {
                    let _ = self.domain.close_unchained_group();
                    return Err((Some(round.members), classify_domain_error(error)));
                }
            }
        }
    }

    /// Provision a group's state and check its reservation. A requirement
    /// and a growth claim are one capacity question: recheck both after each
    /// release. Selection is provisional until every exact requirement is
    /// available: the sequences the device's ledger names for the group's
    /// rows are evicted (the ledger took every cheaper byte, cache worth
    /// least first, before it named them), the cache it took is freed where
    /// the device would not give the memory yet, then the group sheds its
    /// trailing operations, which loses no work. A request's state growing
    /// short takes the round's other members out of the round first, so
    /// they may be preempted for it rather than stand beside it. What is
    /// still short waits for a change of ours that frees memory (a request
    /// standing beside it ending, a named sequence leaving its round, the
    /// cache taken freeing off this thread); where none can come, its
    /// requests fail, a request's state alone past what the load can give
    /// it with [`RequestError::ContextExceedsMemory`].
    /// Whether a capacity shortfall while provisioning or submitting `group_`
    /// is caused by optional speculative drafting (`DomainLane::Head`, or a
    /// target group whose primed/chained operations failed to bind/restore the
    /// optional drafter head) rather than mandatory target or vision work.
    fn head_optional_shortfall(&self, group_: &OperationGroup) -> bool {
        group_.lane() == crate::domain::DomainLane::Head
            || (magnitude_executor::operations_require_head(group_.operations())
                && !self.domain.head_is_bound())
    }

    fn provision(
        &mut self,
        bindings: &mut StateBindings,
        round: &mut Round,
        group_: OperationGroup,
        max_group_places: Option<usize>,
    ) -> Result<Provisioned, RequestError> {
        let short = |current: &Result<(), DomainError>| matches!(current, Err(DomainError::Capacity(_)));
        let mut group_ = group_;
        let mut current = self.fits(bindings, round, &group_, max_group_places);
        // Retained prefixes never make the stores grow past the workload
        // state the plan charges: the group takes the rows and banks of the
        // least recently used ones instead. Once none is left to release,
        // `fits` sets no ceiling.
        if matches!(current, Err(DomainError::StateCeiling { .. })) {
            let held = self.held_entries(Some(&round.members));
            while matches!(current, Err(DomainError::StateCeiling { .. })) {
                let released = self.prefix_cache.borrow_mut().release_unspared(&held);
                current = self.fits(bindings, round, &group_, max_group_places);
                if !released {
                    assert!(
                        !matches!(current, Err(DomainError::StateCeiling { .. })),
                        "invariant violated: StateCeiling returned with no unspared prefix entry left to release"
                    );
                    break;
                }
            }
        }
        // If provisioning runtime-yielded the optional drafter under memory
        // pressure while this group still carries head work, skip cache relief
        // (which would evict `IdleClass`/`Prefix` trying to re-bind the drafter
        // we just yielded) and re-select plain work immediately.
        let group_requires_head = group_.lane() == crate::domain::DomainLane::Head
            || magnitude_executor::operations_require_head(group_.operations());
        if group_requires_head && self.domain.drafter_is_runtime_yielded() {
            if let Err(DomainError::Capacity(capacity)) = current {
                let _ = self.domain.close_unchained_group();
                return Ok(Provisioned::DegradeDrafter(group_, capacity));
            }
        }
        // Optional drafter binding/work relieves cache only — never preempt
        // another live request to restore a speculative accelerator.
        let optional_head = self.head_optional_shortfall(&group_);
        let mut exhausted: BTreeSet<magnitude_executor::memory::ledger::EntryId> = BTreeSet::new();
        let mut pending = false;
        loop {
            if group_requires_head && self.domain.drafter_is_runtime_yielded() {
                break;
            }
            let step = match &current {
                Err(DomainError::Capacity(capacity)) => self.relieve_capacity_step(
                    bindings,
                    capacity,
                    !optional_head,
                    |this| group_provision_excluded(&this.domain, group_.operations()),
                    &mut exhausted,
                )?,
                _ => ReliefStep::Exhausted,
            };
            match step {
                ReliefStep::Retry => {
                    if group_requires_head && self.domain.drafter_is_runtime_yielded() {
                        break;
                    }
                    current = self.fits(bindings, round, &group_, max_group_places);
                }
                ReliefStep::Pending => {
                    pending = true;
                    break;
                }
                ReliefStep::Exhausted => break,
            }
        }
        let optional_head = self.head_optional_shortfall(&group_);
        if optional_head {
            if let Err(DomainError::Capacity(capacity)) = current {
                let _ = self.domain.close_unchained_group();
                if pending {
                    return Ok(Provisioned::Short(group_, Wait { at: self.epoch, on: WaitsOn::Memory }));
                }
                if self.domain.head_is_bound() {
                    group_ = match group_.split_last() {
                        Ok((leading, trailing)) => return Ok(Provisioned::Split(leading, trailing)),
                        Err(whole) => whole,
                    };
                }
                return Ok(Provisioned::DegradeDrafter(group_, capacity));
            }
        }
        // A request's state growing short with nothing else to free: the
        // round's other members stand beside it only until they leave the
        // round. They leave it now, ready, so the relief may preempt them,
        // the lowest value first, and a growth never waits on requests that
        // may themselves be waiting on it.
        let growth = |current: &Result<(), DomainError>| {
            matches!(current, Err(DomainError::Capacity(capacity)) if capacity.resource == ResourceKind::RequestState)
        };
        let own = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        let others = round.members.keys().copied().filter(|id| !own.contains(id)).collect::<BTreeSet<_>>();
        if growth(&current) && !pending && !others.is_empty() {
            self.withdraw(round, &others);
            Relieved { current, pending } = self.relieve_excluding(
                bindings,
                current,
                true,
                |this| group_provision_excluded(&this.domain, group_.operations()),
                |this, bindings| Ok(this.fits(bindings, round, &group_, max_group_places)),
            )?;
        }
        if short(&current) {
            let _ = self.domain.close_unchained_group();
            group_ = match group_.split_last() {
                Ok((leading, trailing)) => return Ok(Provisioned::Split(leading, trailing)),
                Err(whole) => whole,
            };
        }
        if let Err(DomainError::Capacity(capacity)) = &current {
            if !pending && capacity.resource == ResourceKind::DeviceMemory {
                if let Some(smaller) = self
                    .domain
                    .smaller_prefill_rows(group_.operations(), capacity.available)
                {
                    let _ = self.domain.close_unchained_group();
                    return Ok(Provisioned::ShrinkPrefill(group_, smaller));
                }
            }
        }
        match current {
            Ok(()) => Ok(Provisioned::Fits(group_)),
            Err(DomainError::Capacity(_)) if pending || self.others_stand(&group_) => {
                let _ = self.domain.close_unchained_group();
                Ok(Provisioned::Short(group_, Wait { at: self.epoch, on: WaitsOn::Memory }))
            }
            Err(error @ (DomainError::Capacity(_) | DomainError::Input(_))) => {
                let _ = self.domain.close_unchained_group();
                Ok(Provisioned::Refused(group_, refused_alone(error)))
            }
            Err(error) => {
                let _ = self.domain.close_unchained_group();
                Err(classify_domain_error(error))
            }
        }
    }

    /// Whether the group fits now: provision it, then check the reservation
    /// its requirement, derived from the layout it was just provisioned
    /// into, would take. While a retained prefix could be released instead,
    /// state growth stops at the workload state the plan charges.
    fn fits(
        &mut self,
        bindings: &mut StateBindings,
        round: &Round,
        group_: &OperationGroup,
        max_group_places: Option<usize>,
    ) -> Result<(), DomainError> {
        let held = self.held_entries(Some(&round.members));
        self.pinned_prefixes.borrow_mut().held = held.clone();
        let ceiling = {
            let cache = self.prefix_cache.borrow();
            cache
                .holds_unspared(&held)
                .then(|| cache.workload_state_bytes())
        };
        self.domain
            .provision_capped(bindings, group_.operations(), ceiling, max_group_places)?;
        let checked = requirements(&self.domain, group_)
            .and_then(|requirement| self.domain.can_reserve(&requirement).map_err(DomainError::from));
        if checked.is_err() {
            let _ = self.domain.close_unchained_group();
        }
        checked
    }

    /// Gracefully degrade drafting requests in `group_` to target-only
    /// (`Plain`) decoding when binding/restoring the optional drafter head (or
    /// provisioning head work) hits a capacity shortfall. Plain operations
    /// sharing `group_` stay in `round.groups`, while degraded requests keep
    /// their accepted target state and immediately continue target-only
    /// decoding on the next selection without error.
    fn degrade_drafter(
        &mut self,
        round: &mut Round,
        group_: OperationGroup,
        capacity: &magnitude_executor::CapacityError,
    ) {
        let (head_ops, plain_ops): (Vec<_>, Vec<_>) = group_
            .into_operations()
            .into_iter()
            .partition(|op| magnitude_executor::operations_require_head(std::slice::from_ref(op)));
        let degraded: BTreeSet<RequestId> = head_ops.iter().map(Operation::request).collect();
        if degraded.is_empty() {
            return;
        }
        let runtime_yielded = self.domain.drafter_is_runtime_yielded();
        tracing::warn!(
            requests = ?degraded,
            resource = ?capacity.resource,
            required = capacity.required,
            available = capacity.available,
            head_parked = self.domain.head_is_parked(),
            runtime_yielded,
            "insufficient device memory for optional drafter; falling back to target-only decode"
        );
        for &request in &degraded {
            if let Some(Member { record, state }) = round.members.remove(&request) {
                let mut generation = match state {
                    Membership::Generation(generation) => generation,
                    Membership::Started(started) => started.abandon(),
                };
                if runtime_yielded && generation.is_adaptive_draft() {
                    generation.suspend_drafter_for_yield();
                } else {
                    generation.degrade_to_plain();
                }
                self.domain.clear_drafting_flags(request);
                round.members.insert(
                    request,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
        if runtime_yielded {
            self.sync_drafter_yielded_round(round);
            self.sync_drafter_yielded();
        }
        let remaining_groups = std::mem::take(&mut round.groups);
        let mut kept = Vec::new();
        for queued in remaining_groups {
            kept.extend(
                queued
                    .into_operations()
                    .into_iter()
                    .filter(|op| !degraded.contains(&op.request())),
            );
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for plain_group in group(&self.domain, plain_ops).into_iter().rev() {
            round.groups.push_front(plain_group);
        }
        self.epoch.advance();
    }

    /// Rebuild a single-operation prefill group at a smaller sealed row budget
    /// (`max_rows`) after mandatory 1-place `prefill_arena` admission refused
    /// its larger chunk under tight device VRAM.
    fn shrink_prefill(&mut self, round: &mut Round, group_: OperationGroup, max_rows: usize) {
        let [Operation::Forward { request, tokens, .. }] = group_.operations() else {
            return;
        };
        let request = *request;
        let from_rows = tokens.len();
        let Some(Member { record, state }) = round.members.remove(&request) else {
            return;
        };
        let generation = match state {
            Membership::Started(started) => started.abandon(),
            Membership::Generation(generation) => generation,
        };
        tracing::info!(
            request = ?request,
            from_rows,
            to_rows = max_rows,
            "stepping down prefill chunk rows to fit available device prefill arena"
        );
        match generation.start_round(request, max_rows, FrontGrant::UpTo(0)) {
            Ok(RoundStart::Target(started)) => {
                self.domain.publish_behind(request, started.publishes_behind());
                let position = started.generation().resident_position();
                match lower_round(&started, request, position, None) {
                    Ok(operation) => {
                        round.members.insert(
                            request,
                            Member {
                                record,
                                state: Membership::Started(started),
                            },
                        );
                        for rebuilt in group(&self.domain, vec![operation]).into_iter().rev() {
                            round.groups.push_front(rebuilt);
                        }
                    }
                    Err(detail) => {
                        round.members.insert(
                            request,
                            Member {
                                record,
                                state: Membership::Generation(started.fail()),
                            },
                        );
                        Self::fail_member(round, request, invariant("prefill shrink")(detail));
                    }
                }
            }
            Ok(RoundStart::Method(..)) => {
                unreachable!("invariant violated: shrinking a prefill round started a method round");
            }
            Err((generation, detail)) => {
                round.members.insert(
                    request,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
                Self::fail_member(round, request, invariant("prefill shrink")(detail));
            }
        }
    }

    /// Fail every request of a group the domain refused with `error`: what
    /// it held frees as each retires.
    fn refuse(&mut self, round: &mut Round, group_: &OperationGroup, error: RequestError) {
        let requests = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        for request in requests {
            Self::fail_member(round, request, error.clone());
        }
        self.epoch.advance();
    }

    /// Take `requests` out of `round`, preserving any work queued for them in
    /// its later groups (without a memory wait) so a peer that is not evicted
    /// resumes that work on the next round, while one that is evicted drops it
    /// with its state.
    fn withdraw(&mut self, round: &mut Round, requests: &BTreeSet<RequestId>) {
        let mut withdrawn = Vec::new();
        let mut kept = Vec::new();
        for queued in std::mem::take(&mut round.groups) {
            let (theirs, others): (Vec<_>, Vec<_>) = queued
                .into_operations()
                .into_iter()
                .partition(|operation| requests.contains(&operation.request()));
            withdrawn.extend(theirs);
            kept.extend(others);
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for &request in requests {
            let Some(Member { record, state }) = round.members.remove(&request) else { continue };
            let theirs = withdrawn
                .iter()
                .filter(|operation| operation.request() == request)
                .cloned()
                .collect::<Vec<_>>();
            let state = match Work::new(theirs) {
                Some(work) => match state {
                    Membership::Started(started) => State::Parked(started, work, None),
                    Membership::Generation(generation) => {
                        State::Between(generation, Stage::Pending(work, None))
                    }
                },
                None => {
                    let generation = match state {
                        Membership::Started(started) => started.abandon(),
                        Membership::Generation(generation) => generation,
                    };
                    let stage = match generation.is_resident() {
                        true => Stage::Ready,
                        false => Stage::NonResident(None),
                    };
                    State::Between(generation, stage)
                }
            };
            self.requests.insert(request, Request { record, state });
        }
    }

    fn park(&mut self, round: &mut Round, group_: OperationGroup, wait: Wait) {
        let requests = group_
            .operations()
            .iter()
            .map(Operation::request)
            .collect::<BTreeSet<_>>();
        tracing::info!(
            requests = ?requests,
            rows = group_.operations().iter().map(Operation::row_count).sum::<usize>(),
            "a group waits on memory"
        );
        let mut operations = group_.into_operations();
        let groups = std::mem::take(&mut round.groups);
        let mut kept = Vec::new();
        for queued in groups {
            let (theirs, others): (Vec<_>, Vec<_>) = queued
                .into_operations()
                .into_iter()
                .partition(|operation| requests.contains(&operation.request()));
            operations.extend(theirs);
            kept.extend(others);
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for request in requests {
            let Some(Member { record, state }) = round.members.remove(&request) else {
                continue;
            };
            let theirs = operations
                .iter()
                .filter(|operation| operation.request() == request)
                .cloned()
                .collect::<Vec<_>>();
            let work = Work::new(theirs).expect("a parked request has work in the group");
            let state = match state {
                Membership::Started(started) => State::Parked(started, work, Some(wait)),
                Membership::Generation(generation) => {
                    State::Between(generation, Stage::Pending(work, Some(wait)))
                }
            };
            self.requests.insert(request, Request { record, state });
        }
    }

    /// Reconcile the completed group and take back the bindings.
    fn reconcile(
        &mut self,
        mut round: Round,
        active: ActiveGroup<F>,
        deferred_boundary: &mut bool,
    ) -> Result<Pipeline<F>, Fatal> {
        let ActiveGroup {
            flight,
            operations,
            prefix_uses,
        } = active;
        for source in prefix_uses {
            if let Err(error) = self.prefix_cache.borrow_mut().end_submitted(source) {
                return Err((Some(round.members), invariant("prefix cache")(error)));
            }
        }
        let (outcomes, continuation) = match finish(&mut self.domain, flight, closes_prompt(&round, &operations)) {
            Ok(finished) => finished,
            Err(error) => return Err((Some(round.members), classify_domain_error(error))),
        };
        if trace_flights_enabled()
            && matches!(outcomes, FlightOutcomes::Target(_) | FlightOutcomes::Priming(_))
        {
            self.pre_submit = Some(PreSubmitTrace::new(Instant::now()));
        } else {
            self.pre_submit = None;
        }
        let is_head = matches!(outcomes, FlightOutcomes::Head(_));
        let t_reconcile = self.pre_submit.is_some().then(Instant::now);
        let reconciled = match outcomes {
            FlightOutcomes::Target(pending) => self.reconcile_target(&mut round, pending, &operations),
            FlightOutcomes::Head(pending) => self.reconcile_method(&mut round, pending, &operations),
            FlightOutcomes::Vision(item) => self.reconcile_vision(&mut round, item, &operations),
            FlightOutcomes::Priming(_) => Ok(()),
        };
        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_reconcile) {
            trace.reconcile_target += t.elapsed();
        }
        if let Err(error) = reconciled {
            return Err((Some(round.members), error));
        }
        let mut bindings = match continuation {
            magnitude_executor::TargetContinuation::Ready(bindings) => bindings,
            magnitude_executor::TargetContinuation::Priming(priming) => {
                // Detached priming still owns the device; drop pre_submit so
                // trace telemetry starts fresh at `FlightOutcomes::Priming(_)`.
                self.pre_submit = None;
                // Publish the accepted target token while the entry still owns
                // the binding right. Its own completion wakes the event pump;
                // controls remain responsive and no checkpoint can observe a
                // half-resolved pair of numerical lanes.
                self.publish_members(&mut round);
                let mut flight = DomainFlight::Priming(priming);
                flight.completion().notify(self.wakes.completion());
                return Ok(Pipeline::InFlight(round, ActiveGroup {
                    flight, operations: Vec::new(), prefix_uses: Vec::new(),
                }));
            }
        };
        self.epoch.advance();
        // The flight's boundary: run cheap in-memory bookkeeping (and any
        // urgent read from pressure, completed resizes, or owed readings)
        // before launching the next flight, and defer routine OS/driver probes
        // (`boundary_read_due`) until the next flight is in flight on the GPU
        // (or the scheduler parks idle).
        if !self.unloaded {
            let holdings = self.domain().byte_holdings_generation();
            let boundary = self.memory().boundary_read_due(holdings, !is_head);
            let t_step = self.pre_submit.is_some().then(Instant::now);
            if let Err(error) = self.step(Some(&mut bindings), false) {
                return Err((Some(round.members), error));
            }
            self.sync_drafter_yielded_round(&round);
            if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_step) {
                trace.step_boundary += t.elapsed();
            }
            if boundary && self.memory().boundary_read_due(holdings, !is_head) {
                *deferred_boundary = true;
            }
        }
        if self.unloaded {
            // The unload terminated every request outside the round; ensure the
            // round's members end with them, and the round with its flight.
            let error = RequestError::ModelUnloaded { cause: ModelUnloadCause::MemoryPressure };
            self.terminalize_all(error, Some(&mut round.members));
            self.finish_round(round).map_err(|error| (None, error))?;
            return Ok(Pipeline::Idle(bindings));
        }
        let t_pub = self.pre_submit.is_some().then(Instant::now);
        self.publish_members(&mut round);
        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_pub) {
            trace.publish_members += t.elapsed();
        }
        self.advance(round, bindings)
    }

    fn reconcile_target(
        &mut self,
        round: &mut Round,
        pending: Vec<PendingOperationOutcome>,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let expected = operations
            .iter()
            .map(|operation| (operation.request(), operation))
            .collect::<BTreeMap<_, _>>();
        let actual = pending
            .iter()
            .map(PendingOperationOutcome::request)
            .collect::<BTreeSet<_>>();
        if pending.len() != operations.len()
            || actual.len() != pending.len()
            || actual != expected.keys().copied().collect()
        {
            return Err(invariant("service target flight")(
                "executor outcomes do not match submitted request identities".into(),
            ));
        }
        let mut followups = Vec::new();
        let sequences = pending.len();
        let rows = operations.iter().map(Operation::row_count).sum::<usize>();
        for item in pending {
            let request = item.request();
            if !matches!(expected[&request], Operation::Forward { .. }) {
                return Err(invariant("service target flight")(
                    "target flight contains a non-forward operation".into(),
                ));
            }
            let Some(Member { mut record, state }) = round.members.remove(&request) else {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            };
            // The member returns to the round before any fatal error is
            // returned: the owner terminates the round's members with it, and
            // a member held here would be dropped without its outcome.
            let (state, fatal) = match state {
                Membership::Started(mut started) if !ended(started.generation()) => {
                    let dur = item.launch_duration();
                    if rows == sequences && sequences > 0 {
                        if let Some(d) = dur {
                            self.last_plain_step_seconds = Some(d.duration.as_secs_f64());
                        }
                    }
                    started.timed(TimedLaunch::Target, dur, sequences, rows);
                    let output = started.generation().generated().len();
                    match reconcile_forward(started, &mut self.domain, request, item) {
                        Ok((generation, effects)) => {
                            if generation.generated().len() > output {
                                record.clock.accepted(Instant::now());
                            }
                            followups.extend(effects.operations);
                            (Membership::Generation(generation), None)
                        }
                        // Interrupted: the generation runs the round again
                        // (or re-prefills), unfailed.
                        Err((generation, RoundError::Interrupted(_))) => (Membership::Generation(generation), None),
                        Err((mut generation, RoundError::Logical(detail))) => {
                            fail_generation(
                                &mut record,
                                &mut generation,
                                invariant("generation round")(detail),
                            );
                            (Membership::Generation(generation), None)
                        }
                        Err((generation, RoundError::Physical(error))) if is_fatal(&error) => {
                            (Membership::Generation(generation), Some(classify_domain_error(error)))
                        }
                        Err((mut generation, RoundError::Physical(error))) => {
                            fail_generation(
                                &mut record,
                                &mut generation,
                                classify_domain_error(error),
                            );
                            (Membership::Generation(generation), None)
                        }
                    }
                }
                state => {
                    let fatal = self.domain.abort(item).map_err(classify_domain_error).err();
                    (state, fatal)
                }
            };
            round.members.insert(request, Member { record, state });
            if let Some(error) = fatal {
                return Err(error);
            }
        }
        if !followups.is_empty() {
            round
                .groups
                .extend(group(&self.domain, followups));
        }
        Ok(())
    }

    fn reconcile_method(
        &mut self,
        round: &mut Round,
        pending: Vec<PendingOperationOutcome>,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let expected = operations
            .iter()
            .map(|operation| (operation.request(), operation))
            .collect::<BTreeMap<_, _>>();
        let actual = pending
            .iter()
            .map(PendingOperationOutcome::request)
            .collect::<BTreeSet<_>>();
        if pending.len() != operations.len()
            || actual.len() != pending.len()
            || actual != expected.keys().copied().collect()
        {
            return Err(invariant("service method flight")(
                "method outcomes do not match submitted requests".into(),
            ));
        }
        let sequences = pending.len();
        let rows = operations.iter().map(Operation::row_count).sum::<usize>();
        for item in pending {
            let request = item.request();
            let operation = expected[&request];
            let correct = matches!(operation, Operation::Head { .. })
                && matches!(item.outcome(), Outcome::Head { .. });
            let Some(member) = round.members.get_mut(&request) else {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            };
            let Membership::Generation(generation) = &mut member.state else {
                return Err(invariant("service method flight")(
                    "drafter work reached a request with a started target round".into(),
                ));
            };
            if ended(generation) {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            }
            if !correct {
                self.domain.abort(item).map_err(classify_domain_error)?;
                fail_generation(
                    &mut member.record,
                    generation,
                    invariant("service method flight")(
                        "method outcome differs from submitted operation".into(),
                    ),
                );
                continue;
            }
            if let Operation::Head {
                phase, proposals, ..
            } = operation
            {
                if let Some(launch) = head_timed_launch(*phase, proposals.is_empty()) {
                    generation.timed(launch, item.launch_duration(), sequences, rows);
                }
            }
            let transition = match generation.prepare_method_transition(operation, item.outcome()) {
                Ok(transition) => transition,
                Err(detail) => {
                    self.domain.abort(item).map_err(classify_domain_error)?;
                    fail_generation(
                        &mut member.record,
                        generation,
                        invariant("generation method transition")(detail),
                    );
                    continue;
                }
            };
            match self.domain.reconcile(
                item,
                transition.decision(),
            ) {
                Ok(()) => generation.commit_method_transition(transition),
                Err(error) if is_fatal(&error) => return Err(classify_domain_error(error)),
                Err(error) => fail_generation(
                    &mut member.record,
                    generation,
                    classify_domain_error(error),
                ),
            }
        }
        Ok(())
    }

    fn reconcile_vision(
        &mut self,
        round: &mut Round,
        item: PendingOperationOutcome,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let request = item.request();
        let valid = matches!(operations,
            [Operation::Encode { request: expected, .. }] if *expected == request)
            && matches!(item.outcome(), Outcome::Encode { .. });
        if !valid {
            return Err(invariant("service vision flight")(
                "vision outcome differs from submitted request".into(),
            ));
        }
        let Some(member) = round.members.get_mut(&request) else {
            return self.domain.abort(item).map_err(classify_domain_error);
        };
        if ended(member.state.generation()) {
            return self.domain.abort(item).map_err(classify_domain_error);
        }
        match self.domain.reconcile(item, PhysicalDecision::rows(0)) {
            Ok(()) => Ok(()),
            Err(error) if is_fatal(&error) => Err(classify_domain_error(error)),
            Err(error) => {
                Self::fail_member(round, request, classify_domain_error(error));
                Ok(())
            }
        }
    }

    /// Fail a round member with `error`; its started round, if any, ends.
    fn fail_member(round: &mut Round, request: RequestId, error: RequestError) {
        if let Some(Member { mut record, state }) = round.members.remove(&request) {
            let mut generation = state.terminate(false);
            fail_generation(&mut record, &mut generation, error);
            round.members.insert(
                request,
                Member {
                    record,
                    state: Membership::Generation(generation),
                },
            );
        }
    }

    /// The round is exhausted: charge its service and return its members.
    fn finish_round(&mut self, round: Round) -> Result<(), RequestError> {
        let Round {
            selection,
            started,
            members,
            ..
        } = round;
        let elapsed = self.now.saturating_sub(started);
        self.domain.served_round(selection.phase() == Phase::Decode);
        let count = selection.requests().len() as u64;
        let base = elapsed / count;
        let remainder = elapsed % count;
        let mut members = members;
        for (index, request) in selection.requests().iter().enumerate() {
            let share = base + u64::from((index as u64) < remainder);
            let record = match members.get_mut(request) {
                Some(member) => &mut member.record,
                None => match self.requests.get_mut(request) {
                    Some(request) => &mut request.record,
                    None => continue,
                },
            };
            record.service_ns = record.service_ns.saturating_add(share);
            record.waiting_since = self.now;
        }
        self.scheduler.completed(selection, elapsed);
        let ids = members.keys().copied().collect::<Vec<_>>();
        for (id, Member { mut record, state }) in members {
            let generation = match state {
                Membership::Generation(generation) => generation,
                // Every submitted target operation reconciled and every
                // unsubmitted one parked or ended, so a started round left
                // here lost its work: it fails.
                Membership::Started(started) => {
                    let mut generation = started.fail();
                    fail_generation(
                        &mut record,
                        &mut generation,
                        invariant("service round")(
                            "a started round ended without its operation".into(),
                        ),
                    );
                    generation
                }
            };
            let stage = if generation.is_resident() {
                Stage::Ready
            } else {
                Stage::NonResident(None)
            };
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, stage),
                },
            );
        }
        for id in ids {
            if self
                .requests
                .get(&id)
                .is_some_and(|request| request.record.error.is_some())
            {
                self.invalidate_failed_prefixes(id);
                continue;
            }
            self.retain_branch_point(id)?;
            self.retain_prefill_boundary(id)?;
            self.retain_terminal(id)?;
        }
        self.publish_ready()
    }

    /// Evict (or taint while in flight) every prefix cache entry a failed
    /// request resumed from or retained (`source`, `Branch`, `UserBranch`,
    /// `PromptBoundary`), preventing corrupt KV/recurrent state from poisoning
    /// repeat prompts after non-finite sampling or execution failures (#395).
    fn invalidate_failed_prefixes(&mut self, id: RequestId) {
        let Some(prefix) = self
            .requests
            .get_mut(&id)
            .and_then(|request| request.record.prefix.as_mut())
        else {
            return;
        };
        let source = prefix.source.take();
        let retained = std::mem::take(&mut prefix.retained);
        prefix.last_retained = None;
        prefix.branches.clear();
        for entry_id in source.into_iter().chain(retained) {
            self.prefix_cache.borrow_mut().invalidate(entry_id);
        }
    }

    /// A request whose composed work is complete: its record and generation.
    /// Retention must wait for pending method work even after target replay
    /// reaches the accepted boundary.
    fn between(&self, id: RequestId) -> Option<(&Record, &Generation)> {
        let request = self.requests.get(&id)?;
        Some((&request.record, request.state.settled()?))
    }

    /// Retain the request's reconciled state at a planned branch point it
    /// has reached: the recurrent bank and method state there, sharing every
    /// history row before it with the request itself. Points it has passed
    /// (it resumed beyond them) or can no longer reach are dropped.
    fn retain_branch_point(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        let Some(prefix) = record.prefix.as_ref() else {
            return Ok(());
        };
        if prefix.branches.is_empty() {
            return Ok(());
        }
        let resident = generation.resident_position();
        let live = generation.finish_reason().is_none() && generation.is_resident();
        let reached = live && prefix.branches.contains(&resident);
        let is_user_branch = prefix.user_branch == Some(resident);
        let branches = &mut self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().branches;
        if live {
            branches.retain(|&branch| branch > resident);
        } else {
            branches.clear();
        }
        if reached {
            let point = if is_user_branch {
                CachePoint::UserBranch
            } else {
                CachePoint::Branch
            };
            self.cache_prefix(id, point)?;
        }
        Ok(())
    }

    /// Cache the request's reconciled state as the prefix of its path ending
    /// where that state does: a chain it holds concludes first, its state
    /// the one its reconciled chunks reached, and the prefix's position is
    /// read from the state then. The generation's resident position, which
    /// advanced as those chunks reconciled, is the same.
    fn cache_prefix(&mut self, id: RequestId, point: CachePoint) -> Result<(), RequestError> {
        if self.domain.chain_holder() == Some(id) {
            self.domain.conclude_chain().map_err(classify_domain_error)?;
        }
        let state = self
            .domain
            .resume_state(id)
            .map_err(invariant("prefix retention"))?;
        let position = state.position();
        let Some(Request {
            state: State::Between(generation, _),
            ..
        }) = self.requests.get(&id)
        else {
            return Ok(());
        };
        if generation.resident_position() != position {
            return Err(invariant("prefix retention")(
                "cached prefix state differs from its path position".into(),
            ));
        }
        let method = generation
            .method_checkpoint()
            .map_err(invariant("prefix retention"))?;
        let outcome = self
            .prefix_cache
            .borrow_mut()
            .retain(PrefixPath::of(generation), position, point, std::rc::Rc::new(state), method)
            .map_err(invariant("prefix retention"))?;
        if let Some(retained_id) = outcome.id() {
            if let Some(prefix) = self
                .requests
                .get_mut(&id)
                .and_then(|request| request.record.prefix.as_mut())
            {
                prefix.last_retained = Some(retained_id);
                if !prefix.retained.contains(&retained_id) {
                    prefix.retained.push(retained_id);
                }
            }
        }
        if outcome.inserted() {
            let held = self.held_entries(None);
            let domain = &self.domain;
            // The state every holder occupies, the cached prefixes included,
            // read from the stores as each release drops its entry.
            self.prefix_cache
                .borrow_mut()
                .release_beyond_workload(&held, || domain.state_bytes().occupied());
            // On elastic-banked loads (including high-context `512K` rungs whose
            // static `workload_state_bytes` exceeds free headroom beside the
            // bank), settle state and trim unspared older/periodic checkpoints
            // whenever retaining this entry pushed holdings past the bank hold
            // ceiling so retained prefixes never force live experts to SSD.
            if self.domain.expert_residency().is_ok_and(|r| r.is_some()) {
                self.domain.settle_state();
                while self.domain.prefix_exceeds_bank_headroom()
                    && self.prefix_cache.borrow_mut().release_unspared(&held)
                {
                    self.domain.settle_state();
                }
            }
        }
        Ok(())
    }

    /// Retain the request's prompt one row before its end (see
    /// [`prompt_boundary`]): the deepest point a request with the same prompt
    /// can resume from, since it must compute the row it samples from.
    fn retain_prefill_boundary(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        let Some(boundary) = prompt_boundary(record, generation) else {
            return Ok(());
        };
        if ended(generation)
            || generation.resident_position() != boundary
            || !generation.is_resident()
        {
            return Ok(());
        }
        self.cache_prefix(id, CachePoint::PromptBoundary)?;
        self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().prefill_retained = true;
        Ok(())
    }

    /// Cache a finished request's whole path, prompt and reply, or a stopped
    /// one's as far as its state reached: the next turn of a conversation
    /// extends it, and a client that stops a request and sends the
    /// conversation again resumes where it stopped.
    fn retain_terminal(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        if !record
            .prefix
            .as_ref()
            .is_some_and(|prefix| prefix.terminal_retention == TerminalRetention::Pending)
            || !generation.is_resident()
        {
            return Ok(());
        }
        match generation.finish_reason() {
            // A completed request's whole path, once its state is reconciled
            // to it (`owes_reconciliation`).
            Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context) => {
                if generation.resident_position() != generation.reconciled_position() {
                    if generation.pending_reconciliation().is_some() {
                        return Ok(());
                    }
                    return Err(invariant("prefix retention")(
                        "terminal numerical state is not reconciled at the accepted boundary".into(),
                    ));
                }
            }
            // A stopped request's work is the rows its state holds, cached
            // where it reached without computing more, where a request can
            // resume from it (`resumes_from_stop`).
            Some(FinishReason::Cancelled) => {
                let position = generation.resident_position();
                let resumable = generation
                    .method_checkpoint()
                    .is_ok_and(|method| resumes_from_stop(generation.layout(), position, &method));
                if !resumable {
                    return Ok(());
                }
            }
            _ => return Ok(()),
        }
        self.cache_prefix(id, CachePoint::Terminal)?;
        self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().terminal_retention =
            TerminalRetention::Retained;
        Ok(())
    }

    /// Drain round members' accepted output into their reserved permits, so
    /// publication overlaps the next submission.
    fn publish_members(&mut self, round: &mut Round) {
        let mut closed = Vec::new();
        for (&id, member) in round.members.iter_mut() {
            if let Member {
                record,
                state: Membership::Generation(generation),
            } = member
            {
                if Self::drain(record, generation) {
                    closed.push(id);
                }
            }
        }
        // A closed receiver releases its request.
        for id in closed {
            if let Some(Member { mut record, state }) = round.members.remove(&id) {
                let mut generation = state.terminate(true);
                generation.discard_output();
                record.release_publication();
                round.members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
    }

    /// Drain accepted output into reserved permits. Returns whether the
    /// receiver has closed.
    fn drain(record: &mut Record, generation: &mut Generation) -> bool {
        record
            .publication
            .as_mut()
            .is_some_and(|publication| publication.drain(generation))
    }

    /// Publish every request outside the pipeline, and retire the ones with
    /// nothing left for their host.
    fn publish_ready(&mut self) -> Result<(), RequestError> {
        let ids = self.requests.keys().copied().collect::<Vec<_>>();
        for id in ids {
            let request = self.requests.get_mut(&id).expect("listed request");
            let State::Between(generation, _) = &mut request.state else {
                continue;
            };
            if Self::drain(&mut request.record, generation) {
                self.terminate_request(id, true);
            }
            let request = &self.requests[&id];
            let Some(generation) = request.state.settled() else {
                continue;
            };
            let record = &request.record;
            let finished = generation.finish_reason().is_some()
                && record.publication.as_ref().is_none_or(|publication| !publication.has_pending())
                && generation.output_len() == 0
                && !owes_reconciliation(record, generation);
            if !finished {
                continue;
            }
            self.retain_terminal(id)?;
            let request = self.requests.get_mut(&id).expect("listed request");
            let State::Between(generation, _) = &request.state else {
                continue;
            };
            let record = &mut request.record;
            if let Some(publication) = record.publication.take() {
                match generation.finish_reason().expect("terminal generation") {
                    FinishReason::Failed => publication.sender.fail(record.error.clone().unwrap_or_else(|| {
                        RequestError::Invariant(InvariantError {
                            context: "service request",
                            detail: "failed without a classified cause".into(),
                        })
                    })),
                    finish => publication.sender.complete(
                        finish,
                        generation.detailed_usage(),
                        generation.method_identity().to_owned(),
                        record.clock.timings(Instant::now()),
                    ),
                }
            }
            self.retire(id)?;
        }
        Ok(())
    }

    /// Close a terminal request's executor state and forget it.
    fn retire(&mut self, id: RequestId) -> Result<(), RequestError> {
        if let Some(request) = self.requests.get(&id) {
            let gen = request.state.generation();
            if gen.is_adaptive_draft() {
                if let Some(stats) = gen.draft_runtime_stats() {
                    self.last_adaptive_yield_signal = Some(magnitude_executor::DrafterYieldSignal {
                        plain_streak: stats.plain_streak,
                        draft_streak: stats.neural_streak,
                        draft_tps: stats.draft_tps,
                        plain_seconds: stats.plain_seconds,
                    });
                }
            }
            gen.log_draft_summary(id, self.domain.drafter_is_runtime_yielded());
            if request.record.error.is_some() {
                self.invalidate_failed_prefixes(id);
            }
        }
        self.domain.close(id).map_err(invariant("request retirement"))?;
        let request = self.requests.remove(&id).expect("retiring a terminal request");
        request.record.retirement.retire();
        self.epoch.advance();
        Ok(())
    }

    /// Whether `request` can be evicted now: live and resident outside a
    /// round, its state no flight's: between rounds, its pending work
    /// unsubmitted, or its round parked on memory, which eviction discards
    /// for it to replay (`StartedRound::evicted`). A round's members are
    /// out of the map, and a finished request keeps its state until it
    /// retires. Without the parked, two requests each parked on the
    /// other's memory would wait on each other.
    fn can_evict(request: &Request) -> bool {
        let live = |generation: &Generation| generation.is_resident() && generation.finish_reason().is_none();
        match &request.state {
            State::Between(generation, Stage::Ready | Stage::AwaitingCredit | Stage::Pending(..)) => live(generation),
            // Parked on memory: its round's next operation is unsubmitted,
            // so its state is no flight's.
            State::Parked(started, ..) => live(started.generation()),
            State::Between(_, Stage::AwaitingPrefix { .. } | Stage::NonResident(_)) => false,
        }
    }

    /// The one eviction: `sequences`, each evictable now, have their state
    /// released and wait non-resident, a preemption owed.
    fn evict(&mut self, sequences: &[RequestId]) -> Result<(), DomainError> {
        self.domain.release_state(sequences).map_err(release_invariant("preemption"))?;
        self.evicted(sequences)
    }

    fn solo_memory_wait_expired(&self, since: u64) -> bool {
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        self.now.saturating_sub(since) >= timeout_ns
    }

    /// Remaining duration until the earliest unexpired solo `WaitsOn::Memory`
    /// wait times out, if any request is waiting without a progressing peer.
    fn solo_memory_wait_remaining(&self) -> Option<Duration> {
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        self.requests
            .values()
            .filter_map(|request| {
                let since = request.record.solo_memory_wait_since?;
                matches!(
                    request.state.wait(),
                    Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
                )
                .then(|| Duration::from_nanos(timeout_ns.saturating_sub(self.now.saturating_sub(since))))
            })
            .min()
    }

    /// Bound `WaitsOn::Memory` parking when no other progressing request holds
    /// state to free memory:
    /// - If another request is progressing (`progressing_state_beside`), clear
    ///   `solo_memory_wait_since` (legitimate queueing behind active work).
    /// - Otherwise, track `solo_memory_wait_since` from the first solo wait and
    ///   once [`SOLO_MEMORY_WAIT_TIMEOUT`] elapses while the wait still stands
    ///   unexpired, fail the request cleanly with retryable
    ///   [`memory_pressure_timeout_error`] so `publish_ready` delivers HTTP 503
    ///   `insufficient_memory` instead of hanging silently forever (#698).
    fn expire_solo_memory_waits(&mut self) {
        let waiting_ids: Vec<RequestId> = self
            .requests
            .iter()
            .filter_map(|(&id, request)| {
                matches!(
                    request.state.wait(),
                    Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
                )
                .then_some(id)
            })
            .collect();
        let now = self.now;
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        for id in waiting_ids {
            let has_peer = self.progressing_state_beside(&BTreeSet::from([id]));
            let (since, expired) = {
                let Some(request) = self.requests.get_mut(&id) else {
                    continue;
                };
                if has_peer {
                    request.record.solo_memory_wait_since = None;
                    continue;
                }
                let since = *request.record.solo_memory_wait_since.get_or_insert(now);
                (since, now.saturating_sub(since) >= timeout_ns)
            };
            if !expired {
                continue;
            }
            let Request { mut record, state } = self.requests.remove(&id).expect("waiting request");
            record.solo_memory_wait_since = None;
            let mut generation = match state {
                State::Between(generation, _) => generation,
                State::Parked(round, ..) => round.fail(),
            };
            tracing::warn!(
                request = ?id,
                waited_ms = now.saturating_sub(since) / 1_000_000,
                admission_waits = self.memory.admission_waits,
                "solo memory wait timed out without progressing peers; returning retryable insufficient_memory"
            );
            fail_generation(&mut record, &mut generation, memory_pressure_timeout_error());
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::Ready),
                },
            );
        }
    }

    /// An idle owner never holds a request waiting on memory nothing can
    /// free: with no other progressing request holding state, no reading owed
    /// and no change under way (a bank resize begun, graph slots releasing),
    /// no epoch advance can come, so a wait on memory standing then is an
    /// invariant violation, never a silent park.
    fn check_no_unwakeable_wait(&self) {
        let under_way = self.memory.worker_rereading
            || self.memory.tiers.iter().any(|tier| tier.began.is_some())
            || self.domain.releasing_slots();
        if under_way {
            return;
        }
        for (id, request) in &self.requests {
            if let Some(Wait { at, on: WaitsOn::Memory }) = request.state.wait() {
                assert!(
                    self.epoch.changed_since(at)
                        || self.progressing_state_beside(&BTreeSet::from([*id])),
                    "invariant violated: an idle owner holds {id:?} waiting on memory that nothing under way can free"
                );
            }
        }
    }

    /// Whether a request other than `own` holds state on the device's ledger
    /// and is not parked on an unexpired memory wait: one in a flight, in
    /// the current round, or outside it and still able to run, drain, or
    /// retire to advance `self.epoch` and free memory.
    fn progressing_state_beside(&self, own: &BTreeSet<RequestId>) -> bool {
        let mut excluded = own.clone();
        for (&id, request) in &self.requests {
            if matches!(
                request.state.wait(),
                Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
            ) {
                excluded.insert(id);
            }
        }
        self.domain.holds_state_beside(&excluded)
    }

    /// Whether a request outside `group_` holds memory whose release would
    /// let it in: one holding state that is still progressing, between
    /// rounds, in this round or in a flight
    /// ([`Self::progressing_state_beside`]). A claim short beside one waits
    /// for it to end; with none, nothing of ours can free memory for it, and
    /// it fails.
    fn others_stand(&self, group_: &OperationGroup) -> bool {
        let own = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        self.progressing_state_beside(&own)
    }

    /// Mark `set`, whose state was just released, evicted: each waits
    /// non-resident, a preemption owed.
    fn evicted(&mut self, set: &[RequestId]) -> Result<(), DomainError> {
        for &id in set {
            let Request { mut record, state } = self.requests.remove(&id).expect("an evicted request");
            record.preemption_debt = record.preemption_debt.saturating_add(1);
            if let Some(prefix) = record.prefix.as_mut() {
                prefix.last_retained = None;
            }
            // A round parked on memory is discarded with its state: the
            // request replays from its committed history.
            let generation = match state {
                State::Between(mut generation, _) => {
                    generation.evicted().map_err(release_invariant("preemption"))?;
                    generation
                }
                State::Parked(started, ..) => started.evicted().map_err(release_invariant("preemption"))?,
            };
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::NonResident(None)),
                },
            );
        }
        self.epoch.advance();
        Ok(())
    }
}

impl<F: ProgramFamily> MemoryHost for Service<F> {
    type Family = F;

    fn domain(&mut self) -> &mut ExecutorDomain<F> {
        &mut self.domain
    }

    fn memory(&mut self) -> &mut BetweenFlights {
        &mut self.memory
    }

    fn now(&self) -> u64 {
        self.now
    }

    fn completion(&self) -> magnitude_executor::CompletionWake {
        self.wakes.completion()
    }

    fn advance_epoch(&mut self) {
        self.epoch.advance();
    }

    fn unload(&mut self) {
        tracing::error!(requests = self.requests.len(), "unloading the model: a real memory shortage persists with nothing of ours pending");
        self.unloaded = true;
        self.terminalize_all(
            RequestError::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            },
            None,
        );
    }

    fn sync_pinned_prefixes(&self) {
        Service::sync_pinned_prefixes(self, None);
    }

    fn evict_owed_prefixes(&mut self) -> bool {
        let held = self.held_entries(None);
        let opening = self.pinned_prefixes.borrow().opening;
        let mut evicted = false;
        while self.domain.prefix_owed() > 0
            && self.prefix_cache.borrow_mut().evict_one_excluding(&held, opening)
        {
            self.domain.settle_state();
            evicted = true;
        }
        evicted
    }

    fn evict_one_prefix(&mut self) -> bool {
        let held = self.held_entries(None);
        let opening = self.pinned_prefixes.borrow().opening;
        if self.prefix_cache.borrow_mut().evict_one_excluding(&held, opening) {
            self.domain.settle_state();
            true
        } else {
            false
        }
    }

    fn prefix_value(&self) -> Option<magnitude_executor::PrefixValuation> {
        self.prefix_cache.borrow().valuation()
    }

    /// Those that can be evicted now ([`Self::can_evict`]); a chain's
    /// holder between its chunks is kept: its eviction would conclude the
    /// chain (`ExecutorDomain::release_state`), dropping the chunks it has
    /// already launched.
    fn evictable(&self) -> BTreeSet<RequestId> {
        let holder = self.domain.chain_holder();
        self.requests.iter().filter(|(id, request)| Some(**id) != holder && Self::can_evict(request)).map(|(id, _)| *id).collect()
    }

    fn preempt(&mut self, sequences: &[RequestId]) -> Result<(), RequestError> {
        let evictable = self.evictable();
        assert!(sequences.iter().all(|id| evictable.contains(id)), "invariant violated: a relief names a request that cannot be evicted: {sequences:?}");
        self.evict(sequences).map_err(classify_domain_error)
    }

    fn evaluate_runtime_drafter_yield(&mut self, bindings: &mut StateBindings) -> Result<(), RequestError> {
        let plain_step = self.last_plain_step_seconds.take();
        let mut any_adaptive = false;
        let mut external_signal = None;
        for req in self.requests.values() {
            let gen = req.state.generation();
            if gen.is_adaptive_draft() {
                any_adaptive = true;
                if external_signal.is_none() {
                    if let Some(stats) = gen.draft_runtime_stats() {
                        let sig = magnitude_executor::DrafterYieldSignal {
                            plain_streak: stats.plain_streak,
                            draft_streak: stats.neural_streak,
                            draft_tps: stats.draft_tps,
                            plain_seconds: stats.plain_seconds,
                        };
                        self.last_adaptive_yield_signal = Some(sig);
                        external_signal = Some(sig);
                    }
                }
            }
        }
        // At a clean idle boundary (`self.requests.is_empty()`), consume the
        // last adaptive signal captured before request retirement so Trigger A
        // can yield unprofitable drafters without mid-request stalls.
        if external_signal.is_none() && self.requests.is_empty() {
            if let Some(sig) = self.last_adaptive_yield_signal.take() {
                any_adaptive = true;
                external_signal = Some(sig);
            }
        }
        if !any_adaptive && !self.domain.drafter_is_runtime_yielded() {
            return Ok(());
        }
        let yielded = self
            .domain
            .evaluate_drafter_yield(bindings, external_signal, plain_step)
            .map_err(classify_domain_error)?;
        for req in self.requests.values() {
            req.state.generation().observe_drafter_yielded(yielded);
        }
        Ok(())
    }

    fn sync_drafter_yielded(&self) {
        let yielded = self.domain.drafter_is_runtime_yielded();
        for req in self.requests.values() {
            req.state.generation().observe_drafter_yielded(yielded);
        }
    }
}

impl<F: ProgramFamily> Service<F> {
    fn sync_drafter_yielded_round(&self, round: &Round) {
        let yielded = self.domain.drafter_is_runtime_yielded();
        for member in round.members.values() {
            member.state.generation().observe_drafter_yielded(yielded);
        }
    }
}

enum Selected {
    Round(Round),
    /// Selection started no work but changed some request's state.
    Retry,
    Empty,
}

enum Residency {
    Resident(Generation, Vec<Operation>),
    Waiting(Generation, Wait),
    Failed(Generation),
}

/// Outcome of one capacity-relief pass ([`MemoryStep::relieve_capacity_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReliefStep {
    /// Relief freed memory synchronously (or evicted prefixes / emptied cache);
    /// retry the refused operation.
    Retry,
    /// Relief started an asynchronous release (e.g. idle graph slots or fenced
    /// state-pool blocks); wait on memory for completion.
    Pending,
    /// Nothing eligible remains to relieve the deficit.
    Exhausted,
}

/// Bounded retry cap for mid-submit capacity refusals relieved via
/// [`MemoryStep::relieve_capacity_step`] in [`Owner::advance`].
const MAX_SUBMIT_CAPACITY_RETRIES: usize = 5;

/// Minimum byte floor for escalated or unsized mid-submit capacity relief
/// (64 MiB): on multi-heap APUs and discrete GPUs where a single bank/table
/// block is tens of MiB and a cross-heap or driver `ENOMEM` deficit spans
/// hundreds of MiB, chipping away at 1 byte (unsized) or 97–256 KiB cannot
/// clear the deficit within [`MAX_SUBMIT_CAPACITY_RETRIES`].
const MIN_SUBMIT_RELIEF_FLOOR: u64 = 64 << 20;

/// Scale the reclaim ask on mid-submit byte refusals so a driver whose real
/// overcommit or cross-heap deficit is much larger than a single refused
/// allocation (for example a 256 KiB argument chunk, a 256 MiB Vulkan granule,
/// or an unsized `vkQueueSubmit2` `ENOMEM` under a multi-hundred-MiB GTT/WDDM
/// deficit) clears the deficit within [`MAX_SUBMIT_CAPACITY_RETRIES`] instead
/// of chipping away at 1 byte or 97–256 KiB until retries exhaust:
/// - non-byte resources (`StateRows`, `Workspace`, `Output`, `RecurrentBanks`)
///   stay unscaled;
/// - unsized byte refusals (`is_unspecified()`) escalate on ALL retries
///   (`retry >= 0`) from `floor << retry.min(4)` where `floor = block_unit.max(64 MiB)`;
/// - sized byte refusals try the exact deficit on `retry == 0`, then escalate
///   from `lacks.max(floor) << retry.min(4)` on `retry >= 1`.
fn escalated_submit_capacity(
    capacity: &magnitude_executor::CapacityError,
    retry: usize,
    block_unit: u64,
) -> magnitude_executor::CapacityError {
    if capacity.resource.measure() != magnitude_executor::ResourceMeasure::Bytes {
        return capacity.clone();
    }
    let floor = block_unit.max(MIN_SUBMIT_RELIEF_FLOOR);
    let scale = 1u64 << retry.min(4);
    if capacity.is_unspecified() {
        return magnitude_executor::CapacityError::new(
            capacity.resource,
            floor.saturating_mul(scale),
            0,
        );
    }
    if retry == 0 {
        return capacity.clone();
    }
    let base = capacity.lacks().max(floor);
    magnitude_executor::CapacityError::new(
        capacity.resource,
        base.saturating_mul(scale),
        0,
    )
}

/// What relieving a claim short of memory came to ([`relieve`]): its last
/// try, and whether a change of ours under way will free memory for it.
pub struct Relieved<T> {
    pub current: Result<T, DomainError>,
    pub pending: bool,
}

/// Combine prefix eviction with the domain's `release_yielded` outcome:
/// `Yielded::Pending` is preserved unconditionally so an async pool or slot
/// release is never overwritten with `Yielded::Released`.
fn combine_yielded(evicted_prefixes: bool, yielded: Yielded) -> Yielded {
    match (evicted_prefixes, yielded) {
        (true, Yielded::Nothing) => Yielded::Released { released: 0, returned: 0 },
        (_, yielded) => yielded,
    }
}

#[cfg(test)]
mod branch_plan_tests {
    use super::{
        MIN_BRANCH_GAIN, MIN_PREFIX_HIT, awaited_prefix, peer_stop, plan_branch, plan_declared,
    };
    use std::collections::BTreeSet;

    /// Chat requests sharing a system prompt diverge a few rows into the
    /// last user message, fewer than the gain past the peer's declared cache
    /// point at the system prompt's end, so the divergence is never planned
    /// on the peer. The new request still waits for the peer's declared
    /// point instead of prefilling the whole prompt alongside it.
    #[test]
    fn a_request_waits_for_a_peer_stop_just_below_their_divergence() {
        let (declared, shared, prompt) = (14864, 14891, 14908);
        let mut peer = BTreeSet::from([declared, prompt - 6]);
        plan_branch(&mut peer, shared, 0, prompt);
        assert!(!peer.contains(&shared));
        assert_eq!(peer_stop(&peer, shared), Some(declared));
        assert_eq!(awaited_prefix(declared, shared, 0, prompt), Some(declared));
        // The divergence itself, when planned, is awaited as before.
        assert_eq!(awaited_prefix(shared, shared, 0, prompt), Some(shared));
        // Not a stop too far below the divergence, one not worth resuming
        // from (an entry already ends at or near it), or none at all.
        assert_eq!(awaited_prefix(shared - MIN_BRANCH_GAIN, shared, 0, prompt), None);
        assert_eq!(awaited_prefix(declared, shared, declared, prompt), None);
        assert_eq!(awaited_prefix(declared, shared, declared - 1, prompt), None);
        assert_eq!(awaited_prefix(0, shared, 0, prompt), None);
        assert_eq!(peer_stop(&BTreeSet::from([prompt - 6]), shared), None);
    }

    /// cc237 round 2: a conversation that shares the system prompt and the
    /// opening of the user message is cached, but its entry at the system
    /// prompt's end is gone, so nothing on the new requests' path ends below
    /// their divergence (they resume at 0). The cached path still shares
    /// rows up to just past the peer's stop. Those rows are no resume point,
    /// so the new request waits for the peer instead of prefilling the whole
    /// prompt beside it, as all eight requests did.
    #[test]
    fn a_cached_path_without_an_entry_in_the_prefix_never_replaces_the_peer() {
        let (declared, shared, prompt) = (14869, 14894, 14917);
        let cached_path = shared;
        let resumed = 0;
        let deepest = cached_path.max(shared);
        assert_eq!(awaited_prefix(declared, deepest, resumed, prompt), Some(declared));
    }

    /// A short turn of a conversation: it resumes where the previous turn
    /// declared the next one leaves the prompt, and declares the opening of
    /// its last message and where its own next turn leaves the prompt, all
    /// within the gain. Both are planned, so the next turn resumes beyond
    /// this one instead of where this one resumed.
    #[test]
    fn a_short_turn_plans_its_declared_points() {
        let (resumed, prompt) = (459, 490);
        let mut branches = BTreeSet::new();
        for point in [466, 483] {
            assert!(point < resumed + MIN_BRANCH_GAIN);
            plan_declared(&mut branches, point, resumed, prompt);
        }
        assert_eq!(branches, BTreeSet::from([466, 483]));
        // Never at or below the resume point, below a hit, or past the prompt.
        let mut branches = BTreeSet::new();
        for point in [resumed - 1, resumed, prompt] {
            plan_declared(&mut branches, point, resumed, prompt);
        }
        plan_declared(&mut branches, MIN_PREFIX_HIT - 1, 0, prompt);
        assert!(branches.is_empty());
    }

    #[test]
    fn a_branch_point_saves_enough_over_the_resume_point_and_lower_branches() {
        let prompt = 6000;
        let mut branches = BTreeSet::new();
        // Below a hit, at or past the prompt's end, or too near the resume
        // point: not worth a split chunk and a retained state.
        plan_branch(&mut branches, MIN_PREFIX_HIT - 1, 0, prompt);
        plan_branch(&mut branches, prompt, 0, prompt);
        plan_branch(&mut branches, 1000 + MIN_BRANCH_GAIN - 1, 1000, prompt);
        assert!(branches.is_empty());
        // A branch point, then a divergence just beyond it and one far
        // beyond it.
        plan_branch(&mut branches, 5800, 0, prompt);
        plan_branch(&mut branches, 5800 + MIN_BRANCH_GAIN - 1, 0, prompt);
        plan_branch(&mut branches, 5800 + MIN_BRANCH_GAIN, 0, prompt);
        // A shallower point is planned below the deeper ones.
        plan_branch(&mut branches, 3000, 0, prompt);
        assert_eq!(
            branches,
            BTreeSet::from([3000, 5800, 5800 + MIN_BRANCH_GAIN])
        );
    }
}

#[cfg(test)]
mod termination_tests {
    use super::Membership;
    use magnitude_generation::{
        EndOfGeneration, FinishReason, Generation, InputLayout, MethodChoice, Options, RoundStart,
        Sampling, Shaping, StartedRound, TokenId,
    };
    use std::collections::BTreeSet;

    pub(super) fn generation() -> Generation {
        generation_with_limit(8)
    }

    /// A test generation's options: at most `max_tokens`, by `method`.
    pub(super) fn options(max_tokens: usize, method: MethodChoice) -> Options {
        Options {
            max_tokens,
            output_capacity: 4,
            context_limit: 32,
            vocabulary: 100,
            stop_tokens: BTreeSet::from([TokenId(99)]),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Default::default()
            },
            seed: 42,
            forced_quantum: 4,
            method,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        }
    }

    pub(super) fn generation_with_limit(max_tokens: usize) -> Generation {
        let mut generation = Generation::new(
            vec![TokenId(1), TokenId(2)],
            InputLayout::new(2, vec![]).unwrap(),
            options(max_tokens, MethodChoice::Plain),
            None,
        )
        .unwrap();
        generation.resume_at(None).unwrap();
        generation
    }

    fn started() -> StartedRound {
        match generation().start_round(magnitude_generation::RequestId(1), 4, magnitude_executor::FrontGrant::UpTo(0)) {
            Ok(RoundStart::Target(round)) => round,
            _ => panic!("expected a target round"),
        }
    }

    #[test]
    fn a_failed_started_round_finishes_failed_not_cancelled() {
        let failed = Membership::Started(started()).terminate(false);
        assert_eq!(failed.finish_reason(), Some(FinishReason::Failed));
        let cancelled = Membership::Started(started()).terminate(true);
        assert_eq!(cancelled.finish_reason(), Some(FinishReason::Cancelled));
    }

    /// An interrupted round (`RoundError::Interrupted`) is abandoned: its
    /// generation stays unfinished and starts the same round again.
    #[test]
    fn an_abandoned_round_runs_again() {
        let round = started();
        let forward = round.round_forward().clone();
        let generation = round.abandon();
        assert_eq!(generation.finish_reason(), None, "an abandoned round finishes its generation");
        match generation.start_round(magnitude_generation::RequestId(1), 4, magnitude_executor::FrontGrant::UpTo(0)) {
            Ok(RoundStart::Target(again)) => assert_eq!(again.round_forward(), &forward, "the round starts again as it was"),
            _ => panic!("expected the target round again"),
        }
    }

    #[test]
    fn a_failed_waiting_request_finishes_failed() {
        let failed = Membership::Generation(generation()).terminate(false);
        assert_eq!(failed.finish_reason(), Some(FinishReason::Failed));
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;

    /// A lone prefill group queues its next chunk only when nothing outside
    /// the round competes for the device: another live request's work would
    /// orphan the queued chunk, discarding a whole chunk of device work.
    #[test]
    fn only_live_work_outside_the_round_competes_with_a_queued_chunk() {
        let record = || Record {
            prefix: Some(PrefixParticipation::new(BTreeSet::new(), None)),
            ..super::front_rows_tests::record()
        };
        let request = |stage| Request {
            record: record(),
            state: State::Between(super::termination_tests::generation(), stage),
        };
        assert!(competes(&request(Stage::NonResident(None)), Status::Runnable));
        assert!(competes(&request(Stage::Ready), Status::Runnable));
        assert!(!competes(
            &request(Stage::AwaitingPrefix { producer: RequestId(99), through: 1 }),
            Status::Runnable
        ));
        assert!(!competes(
            &request(Stage::Ready),
            Status::Terminal(FinishReason::Length)
        ));
    }

    /// An admitted peer that has not yet become resident still computes the
    /// shared prefix in its first round, so a request admitted right after it
    /// waits for it instead of prefilling the prefix beside it. A peer the
    /// cache resumes at or beyond the prefix never computes it (a
    /// conversation's next turn resuming from its own deeper entry), so no
    /// request waits on it. A peer awaiting a prefix itself never counts, so
    /// two waiters cannot hold each other.
    #[test]
    fn an_admitted_peer_not_yet_resident_computes_its_prefix() {
        let generation = super::termination_tests::generation;
        let admitted = || State::Between(generation(), Stage::NonResident(None));
        assert!(computes_toward(&admitted(), 1, |_| 0));
        assert!(!computes_toward(&admitted(), 1, |_| 1));
        assert!(!computes_toward(&admitted(), 1, |_| 2));
        assert!(!computes_toward(
            &State::Between(generation(), Stage::AwaitingPrefix { producer: RequestId(99), through: 1 }),
            1,
            |_| 0
        ));
        let cancelled = terminated(generation(), true);
        assert!(!computes_toward(&State::Between(cancelled, Stage::NonResident(None)), 1, |_| 0));
    }

    /// The prompt runs from the request's first service to its first
    /// accepted token, the generation from there to its latest: later
    /// service (a round resumed, a recovery) restarts neither.
    #[test]
    fn the_clock_times_the_prompt_to_the_first_token_and_generation_to_the_latest() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut clock = RequestClock::Waiting;
        clock.serve(at(0));
        clock.serve(at(5));
        clock.accepted(at(100));
        clock.serve(at(150));
        clock.accepted(at(160));
        clock.accepted(at(400));
        assert_eq!(
            clock.timings(at(1000)),
            RequestTimings { prompt_ns: 100_000_000, predicted_ns: 300_000_000 }
        );
    }

    /// A request that ends before any output spent its whole service on
    /// its prompt; one never served spent nothing.
    #[test]
    fn a_request_without_output_times_only_its_prompt() {
        let start = Instant::now();
        let mut clock = RequestClock::Waiting;
        assert_eq!(clock.timings(start), RequestTimings::default());
        clock.serve(start);
        assert_eq!(
            clock.timings(start + Duration::from_millis(7)),
            RequestTimings { prompt_ns: 7_000_000, predicted_ns: 0 }
        );
    }

    #[test]
    #[should_panic(expected = "never served")]
    fn output_for_a_request_never_served_is_an_invariant_violation() {
        RequestClock::Waiting.accepted(Instant::now());
    }
}

#[cfg(test)]
mod pending_retention_tests {
    use super::*;
    use magnitude_executor::{DraftForm, FeatureReader, FeatureRows, FeatureSpan};

    struct NoFeatures;
    impl FeatureReader for NoFeatures {
        fn read(&mut self, _: &FeatureSpan) -> Result<FeatureRows, String> {
            panic!("plain logical fixture needs no features")
        }
    }

    fn priming() -> Work {
        let operation = Operation::Head {
            request: RequestId(1),
            phase: HeadPhase::Priming { draft_from: 3 },
            tokens: vec![magnitude_generation::TokenId(3)],
            conditioning: FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
            position: 2,
            proposals: Vec::new(),
            form: DraftForm::Chained,
        };
        operation.validate().unwrap();
        Work::new(vec![operation]).unwrap()
    }

    #[test]
    fn terminal_replay_with_parked_priming_cannot_retain_or_retire() {
        let generation = super::termination_tests::generation_with_limit(1);
        let Ok(RoundStart::Target(round)) = generation.start_round(RequestId(1), 4, FrontGrant::UpTo(0)) else {
            panic!("prompt round")
        };
        let transition = round.prepare_round_transition(RequestId(1), &[magnitude_generation::TokenId(3)], Vec::new(), None, &mut NoFeatures).unwrap();
        let (mut generation, _) = round.commit(transition);
        generation.discard_output();
        assert_eq!(generation.finish_reason(), Some(FinishReason::Length));
        let round = generation.start_reconciliation(4).unwrap_or_else(|(_, e)| panic!("{e}"));
        let work = lower_round(&round, RequestId(1), round.generation().resident_position(), None).unwrap();
        let parked = State::Parked(round, Work::new(vec![work]).unwrap(), Some(Wait { at: AvailabilityEpoch::default(), on: WaitsOn::Memory }));
        assert!(parked.settled().is_none());
        let State::Parked(round, _, _) = parked else { unreachable!() };
        let transition = round.prepare_round_transition(RequestId(1), &[], Vec::new(), None, &mut NoFeatures).unwrap();
        let (generation, _) = round.commit(transition);
        // These are exactly the old publication predicates: all are satisfied
        // before the priming continuation has become eligible to run.
        assert_eq!(generation.finish_reason(), Some(FinishReason::Length));
        assert_eq!(generation.output_len(), 0);
        assert!(generation.pending_reconciliation().is_none());
        assert_eq!(generation.resident_position(), generation.accepted_position());
        let pending = State::Between(generation, Stage::Pending(priming(), Some(Wait { at: AvailabilityEpoch::default(), on: WaitsOn::Memory })));
        assert!(pending.settled().is_none(), "pending priming must block retention and terminal publication");
        let State::Between(generation, _) = pending else { unreachable!() };
        // finish_round returns completed method work as Ready.
        let completed = State::Between(generation, Stage::Ready);
        assert_eq!(completed.settled().unwrap().finish_reason(), Some(FinishReason::Length));
    }

    #[test]
    fn abandoned_pending_work_can_still_finish_cancelled_or_failed() {
        for (cancel, expected) in [(true, FinishReason::Cancelled), (false, FinishReason::Failed)] {
            let pending = State::Between(
                super::termination_tests::generation(),
                Stage::Pending(priming(), Some(Wait { at: AvailabilityEpoch::default(), on: WaitsOn::Memory })),
            );
            assert!(pending.settled().is_none());
            // terminate_request discards composed work
            // and normalize the terminated generation to Ready.
            let terminal = State::Between(pending.terminate(cancel), Stage::Ready);
            assert_eq!(terminal.settled().unwrap().finish_reason(), Some(expected));
        }
    }

    #[test]
    fn head_timed_launch_excludes_priming_phase() {
        assert_eq!(
            head_timed_launch(HeadPhase::Priming { draft_from: 3804 }, true),
            None
        );
        assert_eq!(
            head_timed_launch(HeadPhase::Generation, true),
            Some(TimedLaunch::Entry)
        );
        assert_eq!(
            head_timed_launch(HeadPhase::Generation, false),
            Some(TimedLaunch::Draft)
        );
    }

    #[test]
    fn finished_without_residency_does_not_require_model_work_to_publish() {
        let mut generation = super::termination_tests::generation_with_limit(0);
        generation.evicted().unwrap();
        assert!(!generation.is_resident());
        assert_eq!(generation.finish_reason(), Some(FinishReason::Length));
        let state = State::Between(generation, Stage::NonResident(Some(Wait { at: AvailabilityEpoch::default(), on: WaitsOn::Memory })));
        assert!(state.settled().is_some());
        let State::Between(generation, _) = state else { unreachable!() };
        let state = State::Between(generation, Stage::AwaitingPrefix { producer: RequestId(99), through: 1 });
        assert!(state.settled().is_some());
    }
}

/// The owner over the controlled domain (`magnitude_executor::fixtures`):
/// opens refused for memory, relief's evictions, and request identities
/// across loads.
#[cfg(test)]
mod claim_tests {
    use super::*;
    use crate::PrefillAllowance;
    use crate::publication::Publication;
    use magnitude_executor::fixtures;
    use magnitude_generation::{EndOfGeneration, InputLayout, MethodChoice, Options, Sampling, Shaping, TokenId};

    struct NoWakes;
    impl Wakes for NoWakes {
        fn completion(&self) -> magnitude_executor::CompletionWake {
            magnitude_executor::CompletionWake::new(|| {})
        }
        fn publication(&self, _: RequestId, _: PublicationWake) {}
        fn pressure(&self) -> Box<dyn Fn() + Send + Sync> {
            Box::new(|| {})
        }
    }

    /// Rounds of two rows, as the fixture's launches carry.
    const ROWS: usize = 2;

    fn limits() -> ServiceLimits {
        ServiceLimits {
            prefill: PrefillAllowance::Explicit(ROWS),
            decode_tokens: ROWS,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        }
    }

    /// A fresh generation of four prompt tokens within the fixture's
    /// eight-token context.
    fn fresh(vocabulary: usize) -> Generation {
        fresh_by(vocabulary, MethodChoice::Plain)
    }

    /// [`fresh`], generating by `method`: plain, or MTP by its own method.
    fn fresh_by(vocabulary: usize, method: MethodChoice) -> Generation {
        let factory: Arc<dyn magnitude_generation::Method> = match method {
            MethodChoice::Plain => Arc::new(magnitude_generation::Plain),
            MethodChoice::Mtp { proposals } => Arc::new(magnitude_generation::Mtp::new("fixture", proposals.into()).unwrap()),
            other => unreachable!("the owner's tests generate by no {other:?}"),
        };
        Generation::new_with_method(
            vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
            InputLayout::new(4, vec![]).unwrap(),
            Options {
                max_tokens: 2,
                output_capacity: 4,
                context_limit: 8,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            },
            None,
            factory,
        )
        .unwrap()
    }

    /// Make `id` resident between rounds, as selection does: whether it is
    /// (`Some(true)`) or waits (`Some(false)`); none where it failed.
    fn residency(service: &mut Service<fixtures::TestFamily>, bindings: &mut StateBindings, id: RequestId) -> Option<bool> {
        let Request { mut record, state } = service.requests.remove(&id).expect("an admitted request");
        let State::Between(generation, Stage::NonResident(None)) = state else { panic!("{id:?} is not waiting to be resident") };
let Ok(residency) = service.make_resident(id, &mut record, generation, bindings) else { panic!("{id:?}'s open is fatal") };
        let (state, resident) = match residency {
            Residency::Resident(generation, _) => (State::Between(generation, Stage::Ready), Some(true)),
            Residency::Waiting(generation, _) => (State::Between(generation, Stage::NonResident(None)), Some(false)),
            Residency::Failed(generation) => (State::Between(generation, Stage::NonResident(None)), None),
        };
        service.requests.insert(id, Request { record, state });
        resident
    }

    /// Take every byte the device's ledger would give new work now (its
    /// free room and the cache worth nothing) as a measurement's room.
    fn take_room<F: ProgramFamily>(service: &mut Service<F>) {
        leave_room(service, 0);
    }

    /// Leave `keep` bytes of what the device's ledger would give new work
    /// now, the rest taken as a measurement's room.
    fn leave_room<F: ProgramFamily>(service: &mut Service<F>, keep: u64) {
        const PAST: u64 = u64::MAX / 4;
        service.domain.release_measurement_room();
        let mut room = match service.domain.claim_measurement_room(PAST) {
            Err(magnitude_executor::memory::ledger::Short { over, .. }) => PAST - over,
            other => panic!("a claim past the budget is refused over it, not {other:?}"),
        };
        assert!(room >= keep, "the ledger gives {room} bytes, not {keep}");
        if let Err(magnitude_executor::memory::ledger::Short { over, .. }) =
            service.domain.claim_measurement_room(room - keep)
        {
            // Partially-occupied state-pool blocks (e.g. Vulkan 22 MiB blocks)
            // show `CacheKind::Spare` bytes in the `PAST` probe but report
            // `AtFloor` when synchronously reclaimed; subtract the unvacatable
            // spare so `keep` bytes of genuinely claimable room remain.
            room = room.saturating_sub(over);
            assert!(room >= keep, "the ledger gives {room} claimable bytes, not {keep}");
            service
                .domain
                .claim_measurement_room(room - keep)
                .expect("the claimable room the ledger gives is held");
        }
    }

    /// Item 1 of the request-memory redesign: requests with long prompts and
    /// no `max_tokens` (the chat layer's rest of the context) open holding
    /// their prompts and a launch's rows ahead, not their whole contexts.
    /// Three open in room that holds three such openings, where reserving
    /// each one's whole context would hold no third.
    #[test]
    fn long_prompts_without_max_tokens_open_side_by_side() {
        const CONTEXT: usize = 4096;
        const PROMPT: usize = 1024;
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = CONTEXT as u64;
        let vocabulary = definition.decoder.vocabulary as usize;
        let (domain, bindings) =
            fixtures::fixture_of(definition, fixtures::limits(2, 1, false), None, false, magnitude_executor::platform::DeviceRequest::Automatic);
        let opening = fixtures::reserved_bytes(&domain, fixtures::opening_rows(&domain, PROMPT as u64));
        let whole = fixtures::reserved_bytes(&domain, fixtures::opening_rows(&domain, CONTEXT as u64));
        assert!(2 * whole > 3 * opening, "two whole contexts take more than three openings: {whole} and {opening} bytes");
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let unbounded = || {
            let options = Options {
                max_tokens: CONTEXT - PROMPT + 1,
                output_capacity: 4,
                context_limit: CONTEXT,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(vec![TokenId(1); PROMPT], InputLayout::new(PROMPT, vec![]).unwrap(), options, None).unwrap()
        };
        let ids = (0..3)
            .map(|_| owner.admit(unbounded(), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0).unwrap().0)
            .collect::<Vec<_>>();
        let Owner { service, pipeline: Pipeline::Idle(bindings) } = &mut owner else { panic!("an idle owner") };
        leave_room(service, 3 * opening);
        for id in ids {
            assert_eq!(residency(service, bindings, id), Some(true), "{id:?} opens beside the others");
        }
    }

    /// Admit `count` fresh requests in turn.
    fn admit(owner: &mut Owner<fixtures::TestFamily>, count: usize) -> Vec<RequestId> {
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        (0..count)
            .map(|_| owner.admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0).unwrap().0)
            .collect()
    }

    /// The first request draws the load's request slot; with the room
    /// beside it taken, a second request's open is refused for memory and
    /// waits while the first holds the slot: it holds no state, and no
    /// prefix entry is touched.
    #[test]
    fn an_open_refused_while_the_slot_is_lent_waits_and_touches_no_prefix() {
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            fixtures::tiny_definition(),
            fixtures::limits(2, 1, false),
            fixtures::cpu_device(),
            1,
        );
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let [first, second] = admit(&mut owner, 2)[..] else { unreachable!() };
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        assert_eq!(residency(service, bindings, first), Some(true), "the first draws the slot");
        take_room(service);
        let entries = service.prefix_cache.borrow().len();
        assert_eq!(residency(service, bindings, second), Some(false), "the second waits while the slot is lent");
        assert!(matches!(service.requests[&second].state, State::Between(_, Stage::NonResident(None))), "it holds no state");
        assert_eq!(service.prefix_cache.borrow().len(), entries, "no prefix entry is touched");
    }

    /// Relief carried out for a claim short of memory evicts exactly the
    /// requests its plan names, the latest admitted first and just enough,
    /// never the first.
    #[test]
    fn relief_evicts_exactly_the_requests_its_plan_names() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let ids = admit(&mut owner, 3);
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        for id in &ids {
            assert_eq!(residency(service, bindings, *id), Some(true), "{id:?} opens");
        }
        take_room(service);
        let resource = magnitude_executor::ResourceKind::DeviceMemory;
        let evictable = MemoryHost::evictable(service);
        let mut lo = 0u64;
        let mut hi = 1u64;
        while service.domain.plan_relief(resource, hi, Relief::CacheOnly).is_some() {
            lo = hi;
            hi = hi.checked_mul(2).expect("cache ceiling fits u64");
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if service.domain.plan_relief(resource, mid, Relief::CacheOnly).is_some() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lacks = lo + 1;
        let named = service.domain.plan_relief(resource, lacks, Relief::CacheAndRequests(&evictable)).expect("the plan").preempt().to_vec();
        assert_eq!(named, [ids[2]], "the latest admitted, just enough");
        let short = Err(DomainError::Capacity(magnitude_executor::CapacityError::new(resource, lacks, 0)));
        let relieved = service.relieve(bindings, short, true, |_, _| Ok(Ok(()))).unwrap();
        assert!(relieved.current.is_ok(), "the claim fits once relieved");
        let evicted = |service: &Service<fixtures::TestFamily>, id: RequestId| {
            let request = &service.requests[&id];
            matches!(request.state, State::Between(_, Stage::NonResident(None))) && request.record.preemption_debt == 1
        };
        assert!(evicted(service, ids[2]), "the named request is evicted");
        for id in &ids[..2] {
            assert!(!evicted(service, *id) && service.requests[id].record.preemption_debt == 0, "{id:?} stands");
        }
    }

    /// When a store is already over budget (`Short::over > Short::required`),
    /// `CapacityError::from_short` reports `available == 0` without `u64`
    /// underflow and `MemoryStep::relieve` plans relief for the full `over`
    /// deficit — neither skipping relief (`lacks == 0`) nor partially evicting
    /// for only `required` bytes when `over` cannot be covered.
    #[test]
    fn relief_uses_full_over_budget_shortfall_without_underflow_or_partial_eviction() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let ids = admit(&mut owner, 3);
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        for id in &ids {
            assert_eq!(residency(service, bindings, *id), Some(true), "{id:?} opens");
        }
        let resource = magnitude_executor::ResourceKind::RequestState;
        let evictable = MemoryHost::evictable(service);
        // Find the exact cache-only ceiling so `one_req_need = cache_only + 1`
        // requires evicting `ids[2]`, regardless of any spare pool cache on the
        // host GPU.
        let mut lo = 0u64;
        let mut hi = 1u64;
        while service.domain.plan_relief(resource, hi, Relief::CacheOnly).is_some() {
            lo = hi;
            hi = hi.checked_mul(2).expect("cache ceiling fits u64");
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if service.domain.plan_relief(resource, mid, Relief::CacheOnly).is_some() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let one_req_need = (lo + 1).max(2);
        let plan = service
            .domain
            .plan_relief(resource, one_req_need, Relief::CacheAndRequests(&evictable))
            .expect("evicting a request covers one byte past cache-only");
        assert_eq!(plan.preempt(), [ids[2]], "one_req_need evicts ids[2]");
        let store = plan.store();
        let tiny_required = one_req_need.min(40_960).saturating_sub(1).max(1);
        assert!(one_req_need > tiny_required, "test requires over > required");

        // Case A: `over` exceeds `required` and is coverable by evicting `ids[2]`.
        let coverable = magnitude_executor::memory::ledger::Short::new(
            store.clone(),
            tiny_required,
            one_req_need,
        );
        let cap_a = magnitude_executor::CapacityError::from_short(resource, &coverable);
        assert_eq!(cap_a.available, 0);
        assert_eq!(cap_a.lacks(), one_req_need);
        let relieved = service
            .relieve(bindings, Err(DomainError::Capacity(cap_a)), true, |_, _| Ok(Ok(())))
            .unwrap();
        assert!(relieved.current.is_ok(), "relief runs and succeeds when over is coverable");
        assert!(
            matches!(service.requests[&ids[2]].state, State::Between(_, Stage::NonResident(None)))
                && service.requests[&ids[2]].record.preemption_debt == 1,
            "ids[2] was evicted to cover the full over-budget shortfall"
        );

        // Case B: `over` exceeds everything evictable, even though `tiny_required`
        // alone would be covered by evicting `ids[1]`. Relief must NOT partially
        // evict `ids[1]` for nothing.
        let huge_over = 4_511_149_824u64;
        let uncoverable = magnitude_executor::memory::ledger::Short::new(
            store,
            tiny_required,
            huge_over,
        );
        let cap_b = magnitude_executor::CapacityError::from_short(resource, &uncoverable);
        assert_eq!(cap_b.available, 0);
        assert_eq!(cap_b.lacks(), huge_over);
        let result = service
            .relieve::<()>(bindings, Err(DomainError::Capacity(cap_b)), true, |_, _| {
                panic!("uncoverable over-budget shortfall must not retry")
            })
            .unwrap();
        assert!(!result.pending);
        match result.current {
            Err(DomainError::Capacity(err)) => {
                assert_eq!(err.required, tiny_required);
                assert_eq!(err.available, 0);
                assert_eq!(err.lacks(), huge_over);
            }
            other => panic!("expected CapacityError, got {other:?}"),
        }
        assert_eq!(
            service.requests[&ids[1]].record.preemption_debt, 0,
            "ids[1] must not be partially evicted when full over-budget shortfall cannot be covered"
        );
    }

    #[test]
    fn relieve_evicts_retained_prefix_on_state_rows_and_recurrent_banks_shortage() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;

        // Without any retained prefix, `StateRows` and `RecurrentBanks` return
        // `pending == false` without retrying.
        for resource in [
            magnitude_executor::ResourceKind::StateRows,
            magnitude_executor::ResourceKind::RecurrentBanks,
        ] {
            let cap = magnitude_executor::CapacityError::new(resource, 167_772_160, 159_055_872);
            let result = service
                .relieve::<()>(bindings, Err(DomainError::Capacity(cap)), true, |_, _| {
                    panic!("must not retry {resource:?} when no retained prefix exists")
                })
                .unwrap();
            assert!(!result.pending);
            assert!(matches!(result.current, Err(DomainError::Capacity(err)) if err.resource == resource));
        }
    }

    #[test]
    fn issue_620_refused_alone_distinguishes_structural_context_exceeds_from_live_shortage() {
        let (domain, bindings) = fixtures::fixture(None);
        let owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let store = owner
            .service
            .domain
            .plan_relief(ResourceKind::RequestState, 0, Relief::CacheOnly)
            .expect("0-byte relief plan carries the device store identity")
            .store();

        let structural_short = magnitude_executor::memory::ledger::Short {
            store: store.clone(),
            required: 600_000_000,
            over: 300_000_000,
            scope: Some(magnitude_executor::memory::ledger::RefusalScope::Structural {
                available: 400_000_000,
            }),
        };
        let structural_err = DomainError::Capacity(magnitude_executor::CapacityError::from_short(
            ResourceKind::RequestState,
            &structural_short,
        ));
        assert_eq!(
            refused_alone(structural_err),
            RequestError::ContextExceedsMemory {
                required: 600_000_000,
                available: 400_000_000,
            }
        );

        let live_short = magnitude_executor::memory::ledger::Short {
            store,
            required: 600_000_000,
            over: 40_000_000,
            scope: Some(magnitude_executor::memory::ledger::RefusalScope::Live {
                available: 560_000_000,
            }),
        };
        let live_err = DomainError::Capacity(magnitude_executor::CapacityError::from_short(
            ResourceKind::RequestState,
            &live_short,
        ));
        assert_eq!(
            refused_alone(live_err),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::RequestState),
                required: 600_000_000,
                available: 560_000_000,
            })
        );
    }

    /// A drafting load whose drafter was released with nothing resident
    /// serves a drafting request with every byte of room taken: speculative
    /// drafting is an optional accelerator, so when the drafter's reload hits
    /// a memory shortfall while that request's group provisions, the scheduler
    /// gracefully falls back to target-only (`Plain`) decoding and completes
    /// the request cleanly with zero error. Once room is free again, the next
    /// drafting request reloads the drafter and drafts normally.
    #[test]
    fn a_drafter_reload_refused_for_memory_falls_back_to_target_only_decode() {
        use std::task::{Context, Poll, Waker};
        let (directory, definition, domain, bindings) = fixtures::loaded::drafted("refused-drafter-reload");
        let vocabulary = definition.decoder.vocabulary as usize;
        let mut owner = Some(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());
        // The service clock, a millisecond a run.
        let now = std::cell::Cell::new(0u64);
        // Run the owner until `receiver` ends: its terminal publication.
        let serve = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>, receiver: &mut PublicationReceiver| loop {
            let (ran, _) = owner.take().expect("the owner is between runs").run(now.get()).unwrap_or_else(|error| panic!("the owner stopped: {error}"));
            *owner = Some(ran);
            now.set(now.get() + 1_000_000);
            while let Poll::Ready(publication) = receiver.poll_next(&mut Context::from_waker(Waker::noop())) {
                match publication.expect("a request ends with a terminal publication") {
                    Publication::Output(_) => {}
                    terminal => return terminal,
                }
            }
        };
        let admit = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>, method| {
            owner.as_mut().unwrap().admit(fresh_by(vocabulary, method), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, now.get()).unwrap().1
        };
        let mut plain = admit(&mut owner, MethodChoice::Plain);
        assert!(matches!(serve(&mut owner, &mut plain), Publication::Completed { .. }), "the first request is served");
        {
            let Owner { service, pipeline: Pipeline::Idle(bindings) } = owner.as_mut().unwrap() else { panic!("an idle owner") };
            // With nothing resident, the drafter is released, as the ledger takes it.
            service.domain.release_idle_optional_components(bindings, &[magnitude_executor::OptionalComponent::Drafter]).unwrap();
            assert!(!service.domain.head_is_bound());
            take_room(service);
        }
        let mut drafting = admit(&mut owner, MethodChoice::Mtp { proposals: 2 });
        match serve(&mut owner, &mut drafting) {
            Publication::Completed { usage, .. } => {
                assert_eq!(usage.completion_tokens, 2, "target-only fallback must emit all requested tokens");
                assert_eq!(usage.draft_n, 0, "degraded request must complete via target-only decode");
            }
            other => panic!("drafting request with unavailable drafter must fall back to target-only decode, got {other:?}"),
        }
        assert!(
            !owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter stays unbound while room is exhausted"
        );
        owner.as_mut().unwrap().service.domain.release_measurement_room();
        let mut recovered = admit(&mut owner, MethodChoice::Mtp { proposals: 2 });
        assert!(
            matches!(serve(&mut owner, &mut recovered), Publication::Completed { .. }),
            "subsequent drafting request completes once memory frees"
        );
        assert!(
            owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter reloads once room is free again"
        );
        drop(owner);
        std::fs::remove_dir_all(&directory).expect("the fixture's directory is removed");
    }

    /// BUG-056 end-to-end scheduler regression test: when a deferred-priming
    /// drafting request (matching `DFlash` / `Mtp` with deferred prefill
    /// priming) completes target prefill and then hits a device-memory
    /// capacity shortfall trying to bind/restore the optional drafter head
    /// for its `Operation::Head` priming/drafting launch, `Owner` MUST NOT
    /// abort the active generation — it degrades that request cleanly to
    /// target-only (`Plain`) decode, finishes generating all tokens with zero
    /// error, and binds the drafter cleanly on the next request once memory
    /// frees up.
    #[test]
    fn deferred_priming_head_restore_oom_falls_back_to_target_only_decode_and_recovers() {
        use std::task::{Context, Poll, Waker};
        let (directory, definition, domain, bindings) =
            fixtures::loaded::drafted("bug056-deferred-head-fallback");
        let vocabulary = definition.decoder.vocabulary as usize;
        let mut owner = Some(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());
        let now = std::cell::Cell::new(0u64);
        let serve = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>,
                     receiver: &mut PublicationReceiver| loop {
            let (ran, _) = owner
                .take()
                .expect("the owner is between runs")
                .run(now.get())
                .unwrap_or_else(|error| panic!("the owner stopped: {error}"));
            *owner = Some(ran);
            now.set(now.get() + 1_000_000);
            while let Poll::Ready(publication) =
                receiver.poll_next(&mut Context::from_waker(Waker::noop()))
            {
                match publication.expect("a request ends with a terminal publication") {
                    Publication::Output(_) => {}
                    terminal => return terminal,
                }
            }
        };
        let deferred_drafting = || {
            let factory: Arc<dyn magnitude_generation::Method> = Arc::new(
                magnitude_generation::Mtp::new("fixture", 2)
                    .unwrap()
                    .with_deferred_prefill_priming(4),
            );
            Generation::new_with_method(
                vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
                InputLayout::new(4, vec![]).unwrap(),
                Options {
                    max_tokens: 3,
                    output_capacity: 4,
                    context_limit: 8,
                    vocabulary,
                    stop_tokens: BTreeSet::new(),
                    suppressed_tokens: BTreeSet::new(),
                    sampling: Sampling::Greedy,
                    shaping: Shaping { temperature: 0.0, ..Default::default() },
                    seed: 0,
                    forced_quantum: 0,
                    method: MethodChoice::Mtp { proposals: 2 },
                    end_of_generation: EndOfGeneration::Stop,
                    reasoning_budget: None,
                },
                None,
                factory,
            )
            .unwrap()
        };

        // Release idle drafter and exhaust device room beyond the request slot.
        {
            let Owner { service, pipeline: Pipeline::Idle(bindings) } = owner.as_mut().unwrap() else {
                panic!("an idle owner");
            };
            service
                .domain
                .release_idle_optional_components(bindings, &[magnitude_executor::OptionalComponent::Drafter])
                .unwrap();
            assert!(!service.domain.head_is_bound());
            take_room(service);
        }

        // Prefill completes target-only, then `Operation::Head` priming hits
        // capacity shortfall -> graceful fallback to target-only decode!
        let mut req1 = owner
            .as_mut()
            .unwrap()
            .admit(
                deferred_drafting(),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                4,
                now.get(),
            )
            .unwrap()
            .1;
        match serve(&mut owner, &mut req1) {
            Publication::Completed { usage, .. } => {
                assert_eq!(usage.completion_tokens, 3, "must generate all 3 tokens via target-only fallback");
                assert_eq!(usage.draft_n, 0, "degraded request must not report draft proposals");
            }
            other => panic!("deferred-priming request must survive head-restore OOM via target-only fallback, got {other:?}"),
        }
        assert!(
            !owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter stays unbound while room is exhausted"
        );

        // Once memory frees up, the next deferred-priming request binds the
        // drafter cleanly and completes with drafting enabled.
        owner.as_mut().unwrap().service.domain.release_measurement_room();
        let mut req2 = owner
            .as_mut()
            .unwrap()
            .admit(
                deferred_drafting(),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                now.get(),
            )
            .unwrap()
            .1;
        match serve(&mut owner, &mut req2) {
            Publication::Completed { usage, .. } => {
                assert_eq!(usage.completion_tokens, 3);
            }
            other => panic!("recovered request must complete cleanly, got {other:?}"),
        }
        assert!(
            owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter must rebind cleanly once VRAM frees up"
        );

        drop(owner);
        std::fs::remove_dir_all(&directory).expect("the fixture's directory is removed");
    }

    /// Regression test for the `b91af6965` pressure-yield unresolved-transaction
    /// crash: when an adaptive drafter (`DFlash` / `Mtp`) has already emitted an
    /// unresolved `Operation::Head` transaction (either `RoundStage::Entering`
    /// from deferred prefill priming or `RoundStage::Drafting` from decode) and
    /// `degrade_drafter()` runs while `drafter_is_runtime_yielded()` is true,
    /// stripping the `Operation::Head` without aborting the pending transaction
    /// in `MethodState` previously caused the very next plain decode step to
    /// fail with `cannot observe while a drafter transaction is unresolved`.
    #[test]
    fn runtime_yield_degrade_drafter_aborts_unresolved_priming_and_drafting_transactions() {
        use std::task::{Context, Poll, Waker};
        let (directory, definition, domain, bindings) =
            fixtures::loaded::drafted("runtime-yield-unresolved-tx");
        let vocabulary = definition.decoder.vocabulary as usize;
        let test_limits = ServiceLimits {
            conversations: std::num::NonZeroUsize::new(2).unwrap(),
            ..limits()
        };
        let mut owner = Some(Owner::new(domain, bindings, test_limits, Arc::new(NoWakes)).unwrap());
        let now = std::cell::Cell::new(0u64);
        let step = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>| {
            let (ran, _) = owner
                .take()
                .expect("owner present")
                .run(now.get())
                .unwrap_or_else(|e| panic!("owner stopped: {e}"));
            *owner = Some(ran);
            now.set(now.get() + 1_000_000);
        };
        let make_gen = |prompt: Vec<TokenId>, max_tokens: usize, deferred_cap: Option<usize>| {
            let mut method_builder = magnitude_generation::Mtp::new("fixture-yield", 2).unwrap();
            if let Some(cap) = deferred_cap {
                method_builder = method_builder.with_deferred_prefill_priming(cap);
            }
            let factory: Arc<dyn magnitude_generation::Method> = Arc::new(method_builder.adaptive());
            let prompt_len = prompt.len();
            Generation::new_with_method(
                prompt,
                InputLayout::new(prompt_len, vec![]).unwrap(),
                Options {
                    max_tokens,
                    output_capacity: 6,
                    context_limit: 8,
                    vocabulary,
                    stop_tokens: BTreeSet::new(),
                    suppressed_tokens: BTreeSet::new(),
                    sampling: Sampling::Greedy,
                    shaping: Shaping { temperature: 0.0, ..Default::default() },
                    seed: 0,
                    forced_quantum: 0,
                    method: MethodChoice::Mtp { proposals: 2 },
                    end_of_generation: EndOfGeneration::Stop,
                    reasoning_budget: None,
                },
                None,
                factory,
            )
            .unwrap()
        };

        // Pick a prompt token far from the fixture's greedy output token so
        // suffix PLD lookup does not preempt neural drafting on decode step 1.
        // Run a 1-token plain probe to learn the fixture's greedy output token.
        let (probe_id, mut rx_probe) = owner
            .as_mut()
            .unwrap()
            .admit(
                Generation::new(
                    vec![TokenId(1), TokenId(2)],
                    InputLayout::new(2, vec![]).unwrap(),
                    Options {
                        max_tokens: 1,
                        output_capacity: 4,
                        context_limit: 8,
                        vocabulary,
                        stop_tokens: BTreeSet::new(),
                        suppressed_tokens: BTreeSet::new(),
                        sampling: Sampling::Greedy,
                        shaping: Shaping { temperature: 0.0, ..Default::default() },
                        seed: 0,
                        forced_quantum: 0,
                        method: MethodChoice::Plain,
                        end_of_generation: EndOfGeneration::Stop,
                        reasoning_budget: None,
                    },
                    None,
                )
                .unwrap(),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                now.get(),
            )
            .unwrap();
        let _ = probe_id;
        let mut avoid_token = TokenId(0);
        for _ in 0..64 {
            step(&mut owner);
            let mut done = false;
            while let Poll::Ready(Some(pub_item)) = rx_probe.poll_next(&mut Context::from_waker(Waker::noop())) {
                match pub_item {
                    Publication::Output(tokens) => {
                        if let Some(first) = tokens.first() {
                            avoid_token = first.token;
                        }
                    }
                    Publication::Completed { .. } => {
                        done = true;
                        break;
                    }
                    other => panic!("probe failed: {other:?}"),
                }
            }
            if done {
                break;
            }
        }
        let prompt: Vec<TokenId> = (0..vocabulary as u32)
            .map(TokenId)
            .filter(|&t| t != avoid_token)
            .take(4)
            .collect();
        assert_eq!(prompt.len(), 4);

        // Admit two adaptive requests with credit = 1 so each pauses cleanly
        // in `Stage::AwaitingCredit` right after prefill emits token 1:
        // - `id_enter`: deferred priming (`cap = 1`), so next `start_round`
        //   emits an entry-only `Operation::Head` (`RoundStage::Entering`).
        // - `id_draft`: on-device priming, so next `start_round` emits a
        //   drafting `Operation::Head` (`RoundStage::Drafting`).
        let (id_enter, mut rx_enter) = owner
            .as_mut()
            .unwrap()
            .admit(make_gen(prompt.clone(), 4, Some(1)), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 1, now.get())
            .unwrap();
        let (id_draft, mut rx_draft) = owner
            .as_mut()
            .unwrap()
            .admit(make_gen(prompt, 4, None), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 1, now.get())
            .unwrap();

        for _ in 0..64 {
            step(&mut owner);
            if let Some(Owner { service, pipeline: Pipeline::Idle(_) }) = owner.as_ref() {
                let both_prefilled = [id_enter, id_draft].iter().all(|id| {
                    service
                        .requests
                        .get(id)
                        .is_some_and(|r| r.state.generation().resident_position() == 4)
                });
                if both_prefilled {
                    break;
                }
            }
        }
        for (label, rx) in [("entering-priming", &mut rx_enter), ("drafting-decode", &mut rx_draft)] {
            let poll = rx.poll_next(&mut Context::from_waker(Waker::noop()));
            assert!(
                matches!(poll, Poll::Ready(Some(Publication::Output(_)))),
                "{label}: expected first token output, got {poll:?}"
            );
        }

        // Start each request's next round to put its unresolved `Operation::Head`
        // (`RoundStage::Entering` for `id_enter`, `RoundStage::Drafting` for
        // `id_draft`) into `Stage::Pending`, then runtime-yield the drafter.
        {
            let Owner { service, pipeline: Pipeline::Idle(bindings) } = owner.as_mut().unwrap() else {
                panic!("expected idle owner after prefill");
            };
            for (label, id, expect_empty_proposals) in [
                ("entering-priming", id_enter, true),
                ("drafting-decode", id_draft, false),
            ] {
                let Request { record, state } = service.requests.remove(&id).unwrap();
                let State::Between(gen, _) = state else {
                    panic!("{label}: expected Between state after prefill");
                };
                let (gen, head_ops) = match gen.start_round(id, 4, FrontGrant::UpTo(0)) {
                    Ok(RoundStart::Method(gen, ops)) => (gen, ops),
                    Ok(RoundStart::Target(started)) => panic!(
                        "{label}: expected unresolved Head op, got Target ({:?}, generated={:?})",
                        started.round_forward().kind,
                        started.generation().generated()
                    ),
                    Err((_, e)) => panic!("{label}: start_round failed: {e}"),
                };
                assert_eq!(
                    matches!(&head_ops[0], Operation::Head { proposals, .. } if proposals.is_empty()),
                    expect_empty_proposals,
                    "{label}: unexpected Head op kind: {:?}",
                    head_ops[0]
                );
                let work = Work::new(head_ops).expect("non-empty head ops");
                service.requests.insert(
                    id,
                    Request {
                        record,
                        state: State::Between(gen, Stage::Pending(work, None)),
                    },
                );
            }
            let freed = service
                .domain
                .yield_drafter_under_pressure(bindings, "test pressure yield")
                .unwrap();
            assert!(freed > 0, "fixture drafter must be runtime-yieldable");
            assert!(service.domain.drafter_is_runtime_yielded());
        }

        // Resume serving: `degrade_drafter` strips both `Operation::Head` ops
        // under `runtime_yielded = true` and MUST abort both unresolved
        // transactions so both requests complete all 4 tokens cleanly.
        let mut done_enter = None;
        let mut done_draft = None;
        for _ in 0..256 {
            step(&mut owner);
            let mut drained = false;
            for (slot, rx) in [(&mut done_enter, &mut rx_enter), (&mut done_draft, &mut rx_draft)] {
                while let Poll::Ready(Some(publication)) = rx.poll_next(&mut Context::from_waker(Waker::noop())) {
                    match publication {
                        Publication::Output(_) => drained = true,
                        terminal => {
                            *slot = Some(terminal);
                            break;
                        }
                    }
                }
            }
            if drained {
                if let Some(Owner { service, .. }) = owner.as_mut() {
                    for req in service.requests.values_mut() {
                        if let State::Between(_, stage @ Stage::AwaitingCredit) = &mut req.state {
                            *stage = Stage::Ready;
                        }
                    }
                }
            }
            if done_enter.is_some() && done_draft.is_some() {
                break;
            }
        }
        for (label, terminal) in [("entering-priming", done_enter), ("drafting-decode", done_draft)] {
            match terminal {
                Some(Publication::Completed { usage, .. }) => {
                    assert_eq!(usage.completion_tokens, 4, "{label}: must complete all 4 tokens");
                }
                other => panic!(
                    "{label}: adaptive request degraded under runtime drafter yield must complete cleanly, got {other:?}"
                ),
            }
        }
        drop(owner);
        std::fs::remove_dir_all(&directory).expect("fixture directory removed");
    }

    /// End-to-end scheduler regression for issue #675: when a chaining load
    /// starts a multi-chunk prompt while the optional drafter head is unbound
    /// (for example after runtime drafter yield + idle re-probe), chunk 0
    /// (`prime.tokens` empty -> `!operations_require_head`) must NOT chain
    /// chunk 1 (`!prime.tokens.is_empty()` -> `operations_require_head`) before
    /// the head is bound. Instead, `Owner` finishes chunk 0, binds the drafter
    /// in `provision()` for chunk 1, and completes generation cleanly without
    /// panicking at `family.rs:1228: head was bound before submission`.
    #[test]
    fn issue675_multi_chunk_prompt_with_unbound_drafter_rebinds_before_primed_chunk() {
        use std::task::{Context, Poll, Waker};
        let (directory, definition, domain, bindings) =
            fixtures::loaded::drafted_chaining("issue675-owner-reprobe", 8, 4);
        let vocabulary = definition.decoder.vocabulary as usize;
        // `PrefillAllowance::Explicit(1)` splits a 3-token prompt into 1-token chunks:
        // chunk 0 (`[0..1)`) has `prime.tokens.is_empty()` (`!operations_require_head`),
        // while planned chunks 1..2 (`[1..2)`, `[2..3)`) prime the drafter.
        let mut sched_limits = limits();
        sched_limits.prefill = PrefillAllowance::Explicit(1);
        let mut owner =
            Some(Owner::new(domain, bindings, sched_limits, Arc::new(NoWakes)).unwrap());
        let now = std::cell::Cell::new(0u64);
        let serve = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>,
                     receiver: &mut PublicationReceiver| loop {
            let (ran, _) = owner
                .take()
                .expect("the owner is between runs")
                .run(now.get())
                .unwrap_or_else(|error| panic!("the owner stopped: {error}"));
            *owner = Some(ran);
            now.set(now.get() + 1_000_000);
            while let Poll::Ready(publication) =
                receiver.poll_next(&mut Context::from_waker(Waker::noop()))
            {
                match publication.expect("a request ends with a terminal publication") {
                    Publication::Output(_) => {}
                    terminal => return terminal,
                }
            }
        };
        assert!(
            !owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter starts unbound (matching post-yield idle re-probe state)"
        );
        let generation = fresh_by(vocabulary, MethodChoice::Mtp { proposals: 2 });
        let mut rx = owner
            .as_mut()
            .unwrap()
            .admit(
                generation,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                now.get(),
            )
            .unwrap()
            .1;
        match serve(&mut owner, &mut rx) {
            Publication::Completed { usage, .. } => {
                assert_eq!(usage.completion_tokens, 2);
            }
            other => panic!("multi-chunk prompt with unbound drafter must complete cleanly, got {other:?}"),
        }
        assert!(
            owner.as_ref().unwrap().service.domain.head_is_bound(),
            "drafter must be bound on the first primed chunk"
        );
        drop(owner);
        std::fs::remove_dir_all(&directory).expect("the fixture's directory is removed");
    }

    /// A request stopped part way through its prompt, while it holds a
    /// chain of prompt chunks, keeps the prompt work its rounds reconciled:
    /// its chain concludes there, and that state is cached as its path's
    /// prefix, as a completed request's whole path is, at the position the
    /// state holds; a request sharing the prompt resumes from it.
    #[test]
    fn a_request_stopped_mid_prompt_caches_the_prompt_it_reached() {
        use crate::prefix_cache::{PrefixCacheCapacity, PrefixPath};
        use std::task::{Context, Poll, Waker};
        const PROMPT: usize = 2 * MIN_PREFIX_HIT;
        let (directory, definition, domain, bindings) = fixtures::loaded::chaining("stopped-mid-prompt", 2 * PROMPT as u64, 3);
        let vocabulary = definition.decoder.vocabulary as usize;
        let prompt = || {
            let options = Options {
                max_tokens: 2,
                output_capacity: 4,
                context_limit: 2 * PROMPT,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            let tokens = (0..PROMPT as u32).map(|token| TokenId(1 + token % 7)).collect::<Vec<_>>();
            Generation::new(tokens, InputLayout::new(PROMPT, vec![]).unwrap(), options, None).unwrap()
        };
        let capacity = PrefixCacheCapacity { max_entries: 4, workload_state_bytes: u64::MAX };
        let mut owner = Some(Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap());
        let retain = PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None };
        let (id, mut receiver) = owner.as_mut().unwrap().admit(prompt(), PreparedModelInput::continuation_only(), retain, 4, 0).unwrap();
        let mut now = 0u64;
        let mut run = |owner: &mut Option<Owner<magnitude_executor::NativeFamily>>| {
            let (ran, _) = owner.take().expect("the owner is between runs").run(now).unwrap_or_else(|error| panic!("the owner stopped: {error}"));
            *owner = Some(ran);
            now += 1_000_000;
        };
        // Past the least prefix a lookup resumes from, between chunks of a
        // chain it holds, it is stopped.
        let stoppable = |owner: &Option<Owner<magnitude_executor::NativeFamily>>| {
            let owner = owner.as_ref().unwrap();
            owner.snapshot(id).unwrap().resident_position > MIN_PREFIX_HIT && owner.service.domain.chain_holder() == Some(id)
        };
        while !stoppable(&owner) {
            assert!(owner.as_ref().unwrap().snapshot(id).unwrap().resident_position < PROMPT, "its prompt chains before it ends");
            run(&mut owner);
        }
        let reached = owner.as_ref().unwrap().snapshot(id).unwrap().resident_position;
        assert!(reached < PROMPT, "stopped mid-prompt, at {reached}");
        let retirement = receiver.retirement();
        assert!(retirement.poll(Waker::noop()).is_pending());
        owner.as_mut().unwrap().stop(id);
        let finish = loop {
            run(&mut owner);
            match receiver.poll_next(&mut Context::from_waker(Waker::noop())) {
                Poll::Ready(Some(Publication::Completed { finish, .. })) => break finish,
                Poll::Ready(Some(Publication::Output(_))) | Poll::Pending => {}
                other => panic!("a stopped request completes, not {other:?}"),
            }
        };
        assert_eq!(finish, FinishReason::Cancelled);
        let served = owner.as_mut().unwrap();
        assert!(served.snapshot(id).is_none(), "the stopped request is retired");
        assert!(retirement.poll(Waker::noop()).is_ready());
        let sharing = prompt();
        let mut cache = served.service.prefix_cache.borrow_mut();
        let hit = cache.lookup(PrefixPath::of(&sharing), PROMPT).unwrap().expect("its prompt work is cached");
        assert_eq!(hit.position(), reached, "cached where it reached");
        let cached = hit.state().position();
        assert_eq!(cached, hit.position(), "the cached state holds exactly the prefix it is cached as");
        drop(cache);
        drop(owner);
        std::fs::remove_dir_all(&directory).expect("the fixture's directory is removed");
    }

    /// A request stopped short of the least prefix a lookup resumes from
    /// leaves nothing cached; one stopped at it is cached there.
    #[test]
    fn a_stop_short_of_a_hit_is_not_retained() {
        let layout = InputLayout::new(2 * MIN_PREFIX_HIT, vec![]).unwrap();
        let plain = super::MethodCheckpoint::Plain;
        assert!(!super::resumes_from_stop(&layout, MIN_PREFIX_HIT - 1, &plain));
        assert!(super::resumes_from_stop(&layout, MIN_PREFIX_HIT, &plain));
    }

    /// A request stopped inside an indivisible media span leaves nothing
    /// cached, since no request resumes there; one stopped at the span's
    /// end or inside a causal span is cached where it stopped.
    #[test]
    fn a_stop_inside_an_indivisible_span_is_not_retained() {
        use magnitude_generation::{BoundaryRule, InputSpan};
        let span = |start, end, boundaries| InputSpan {
            start,
            end,
            identity: format!("media-{start}"),
            boundaries,
            language_history: false,
        };
        let (image, causal) = (MIN_PREFIX_HIT + 2..MIN_PREFIX_HIT + 10, MIN_PREFIX_HIT + 12..MIN_PREFIX_HIT + 20);
        let layout = InputLayout::new(
            2 * MIN_PREFIX_HIT,
            vec![span(image.start, image.end, BoundaryRule::Indivisible), span(causal.start, causal.end, BoundaryRule::Causal)],
        )
        .unwrap();
        let plain = super::MethodCheckpoint::Plain;
        assert!(!super::resumes_from_stop(&layout, image.start + 3, &plain), "inside the image");
        assert!(super::resumes_from_stop(&layout, image.end, &plain), "at the image's end");
        assert!(super::resumes_from_stop(&layout, causal.start + 3, &plain), "inside a causal span");
    }

    /// Two loads in one process, each with its own owner, admit in turn:
    /// no two of their requests share an identity, and the identities
    /// order their admissions across both, as the store's shared ledger
    /// keys and orders sequences by them.
    #[test]
    fn two_loads_never_share_a_request_identity() {
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owners = [fixtures::fixture(None), fixtures::fixture(None)]
            .map(|(domain, bindings)| Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());
        let mut admitted = Vec::new();
        for owner in [0, 1, 0, 1] {
            let (id, receiver) = owners[owner]
                .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
                .unwrap();
            admitted.push((id, receiver));
        }
        let ids = admitted.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]), "unique and in admission order across loads: {ids:?}");
    }

    /// Withdrawing a peer that still has a queued MTP head operation in the
    /// round preserves that operation as `Stage::Pending(_, None)` so it stays
    /// evictable if relief needs its slot and otherwise re-enters the next
    /// round unchanged.
    #[test]
    fn withdrawing_a_peer_with_pending_head_work_preserves_and_reselects_it() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let [peer, grower] = admit(&mut owner, 2)[..] else { unreachable!() };
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        assert_eq!(residency(service, bindings, peer), Some(true));
        assert_eq!(residency(service, bindings, grower), Some(true));
        let head_op = Operation::Head {
            request: peer,
            phase: magnitude_executor::HeadPhase::Priming { draft_from: 5 },
            tokens: vec![TokenId(4)],
            conditioning: magnitude_executor::FeatureRows::new(vec![0u8; 4].into(), 1).unwrap().into(),
            position: 3,
            proposals: Vec::new(),
            form: magnitude_executor::DraftForm::Chained,
        };
        head_op.validate().unwrap();
        let Request { record: peer_record, state: State::Between(peer_gen, Stage::Ready) } =
            service.requests.remove(&peer).unwrap()
        else {
            panic!("resident peer");
        };
        let Request { record: grower_record, state: State::Between(grower_gen, Stage::Ready) } =
            service.requests.remove(&grower).unwrap()
        else {
            panic!("resident grower");
        };
        let Ok(RoundStart::Target(grower_round)) = grower_gen.start_round(grower, 2, FrontGrant::UpTo(0)) else {
            panic!("grower target round");
        };
        let grower_op = lower_round(&grower_round, grower, grower_round.generation().resident_position(), None).unwrap();
        let selection = service
            .scheduler
            .select(
                &[
                    ScheduledOperation {
                        identity: peer,
                        phase: Phase::Decode,
                        active: false,
                        resident: true,
                        waiting_since_ns: 0,
                        service_ns: 0,
                        preemption_debt: 0,
                        holds_chain: false,
                    },
                    ScheduledOperation {
                        identity: grower,
                        phase: Phase::Decode,
                        active: false,
                        resident: true,
                        waiting_since_ns: 0,
                        service_ns: 0,
                        preemption_debt: 0,
                        holds_chain: false,
                    },
                ],
                0,
            )
            .unwrap()
            .unwrap();
        let mut round = Round {
            selection,
            started: 0,
            members: BTreeMap::from([
                (peer, Member { record: peer_record, state: Membership::Generation(peer_gen) }),
                (grower, Member { record: grower_record, state: Membership::Started(grower_round) }),
            ]),
            groups: group(&service.domain, vec![grower_op, head_op.clone()]).into_iter().collect(),
        };
        service.withdraw(&mut round, &BTreeSet::from([peer]));
        assert!(!round.members.contains_key(&peer));
        assert!(round.groups.iter().flat_map(|g| g.operations()).all(|op| op.request() == grower));
        assert!(service.evictable().contains(&peer), "withdrawn peer with pending head work stays evictable");
        assert!(matches!(
            &service.requests[&peer].state,
            State::Between(_, Stage::Pending(work, None)) if work.0 == [head_op.clone()]
        ));
        service.scheduler.completed(round.selection, 0);
        let Ok(Selected::Round(next)) = service.select(bindings) else {
            panic!("withdrawn peer is re-selected");
        };
        let ops = next.groups.iter().flat_map(|g| g.operations()).cloned().collect::<Vec<_>>();
        assert_eq!(ops, vec![head_op], "withdrawn pending head op is preserved into the next round");
    }

    /// Failing a post-stop reconciliation round with `WeightRead` abandons
    /// terminal prefix retention without overwriting the accepted `Stop`
    /// completion: the owner publishes one `Completed { finish: Stop }`
    /// outcome, retires the resident slot, and does not retry reconciliation.
    #[test]
    fn failed_post_stop_reconciliation_completes_once_and_retires_slot() {
        use std::task::{Context, Poll, Waker};
        struct NoFeatures;
        impl magnitude_executor::FeatureReader for NoFeatures {
            fn read(&mut self, _: &magnitude_executor::FeatureSpan) -> Result<magnitude_executor::FeatureRows, String> {
                panic!("plain generation reads no features")
            }
        }
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let stop = TokenId((vocabulary - 1) as u32);
        let capacity = PrefixCacheCapacity { max_entries: 4, workload_state_bytes: u64::MAX };
        let mut owner = Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap();
        let options = Options {
            max_tokens: 4,
            output_capacity: 4,
            context_limit: 8,
            vocabulary,
            stop_tokens: BTreeSet::from([stop]),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: Shaping { temperature: 0.0, ..Default::default() },
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Plain,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };
        let generation = Generation::new(vec![TokenId(1), TokenId(2)], InputLayout::new(2, vec![]).unwrap(), options, None).unwrap();
        let (id, mut receiver) = owner
            .admit(generation, PreparedModelInput::continuation_only(), PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None }, 4, 0)
            .unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        assert_eq!(residency(service, bindings, id), Some(true));
        let Request { mut record, state: State::Between(generation, Stage::Ready) } =
            service.requests.remove(&id).unwrap()
        else {
            panic!("resident request");
        };
        record.clock.serve(Instant::now());
        let publication = record.publication.as_mut().unwrap();
        let permits = publication.sender.reserve_outputs(1).unwrap();
        publication.extend_permits(permits);
        let Ok(RoundStart::Target(round)) = generation.start_round(id, 4, FrontGrant::UpTo(0)) else {
            panic!("prompt target round");
        };
        let transition = round.prepare_round_transition(id, &[stop], Vec::new(), None, &mut NoFeatures).unwrap();
        let (generation, _) = round.commit(transition);
        assert_eq!(generation.finish_reason(), Some(FinishReason::Stop));
        assert!(owes_reconciliation(&record, &generation), "post-stop request owes reconciliation");
        service.requests.insert(id, Request { record, state: State::Between(generation, Stage::Ready) });
        service.publish_ready().unwrap();
        assert!(service.requests.contains_key(&id), "blocked on reconciliation before failure");
        let Ok(Selected::Round(mut round)) = service.select(bindings) else {
            panic!("reconciliation round is selected");
        };
        let group_ = round.groups.pop_front().expect("reconciliation group");
        service.refuse(
            &mut round,
            &group_,
            RequestError::WeightRead(magnitude_executor::WeightReadError {
                detail: "simulated weight read failure".into(),
            }),
        );
        service.finish_round(round).unwrap();
        assert!(!service.requests.contains_key(&id), "request retired after abandoned reconciliation");
        assert!(!service.domain.holds_state_beside(&BTreeSet::new()), "resident slot released");
        let mut publications = Vec::new();
        while let Poll::Ready(Some(publication)) = receiver.poll_next(&mut Context::from_waker(Waker::noop())) {
            publications.push(publication);
        }
        let terminals = publications
            .iter()
            .filter(|publication| !matches!(publication, Publication::Output(_)))
            .collect::<Vec<_>>();
        assert_eq!(terminals.len(), 1, "exactly one terminal publication: {publications:?}");
        assert!(
            matches!(terminals[0], Publication::Completed { finish: FinishReason::Stop, .. }),
            "completed with Stop, not Failed: {:?}",
            terminals[0]
        );
        assert!(matches!(
            receiver.poll_next(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(None)
        ));
        assert!(matches!(service.select(bindings), Ok(Selected::Empty)), "no reconciliation retry");
    }

    /// Dropping an `Owner` whose `prefix_cache` holds the sole reference to an
    /// `OwnedTensor`-backed boundary `FeatureRef` (allocated with live ledger
    /// claims) must drop `prefix_cache` while `service.domain` still owns its
    /// ledger scope on this thread; otherwise `OwnedTensor::drop` ->
    /// `ledger::free` -> `Changes::change` panics with `an owner's change begun
    /// off its owner's thread`.
    #[test]
    fn dropping_owner_with_cached_boundary_feature_under_strict_ledger_does_not_panic() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let capacity = PrefixCacheCapacity { max_entries: 4, workload_state_bytes: u64::MAX };
        let mut owner = Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap();
        let generation = fresh(vocabulary);
        let sharing = fresh(vocabulary);
        let (id, _receiver) = owner
            .admit(
                generation,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None },
                4,
                0,
            )
            .unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        assert_eq!(residency(service, bindings, id), Some(true));
        fixtures::strict_claimed_boundary(&mut service.domain, id);
        let state = service.domain.resume_state(id).expect("resume state with claimed boundary");
        service
            .prefix_cache
            .borrow_mut()
            .retain(PrefixPath::of(&sharing), 1, CachePoint::Branch, std::rc::Rc::new(state), MethodCheckpoint::Plain)
            .expect("prefix retained");
        // Close the request so `prefix_cache` holds the sole `Rc<OwnedTensor>`
        // for the claimed boundary `FeatureRef`.
        service.domain.close(id).expect("request closed");
        service.requests.remove(&id);
        drop(owner);
    }

    /// When a waiter's real prefix producer exits while an unrelated prompt
    /// happens to plan a branch at the same offset `through`, the waiter
    /// releases immediately instead of remaining stuck in `AwaitingPrefix`.
    #[test]
    fn waiter_releases_when_real_prefix_producer_exits_despite_unrelated_branch() {
        const THROUGH: usize = MIN_BRANCH_GAIN;
        const PROMPT: usize = THROUGH + 32;
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let (domain, bindings) = fixtures::fixture_of(
            definition,
            fixtures::limits(2, 1, false),
            None,
            false,
            magnitude_executor::platform::DeviceRequest::Automatic,
        );
        let capacity = PrefixCacheCapacity { max_entries: 4, workload_state_bytes: u64::MAX };
        let mut owner = Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap();
        let make_gen = |tokens: Vec<TokenId>| {
            let options = Options {
                max_tokens: 2,
                output_capacity: 4,
                context_limit: 512,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(PROMPT, vec![]).unwrap(), options, None).unwrap()
        };
        let mut producer_tokens = vec![TokenId(1); THROUGH];
        producer_tokens.resize(PROMPT, TokenId(2));
        let mut waiter_tokens = vec![TokenId(1); THROUGH];
        waiter_tokens.resize(PROMPT, TokenId(3));
        let unrelated_tokens = vec![TokenId(4); PROMPT];
        let (producer, _rx_producer) = owner
            .admit(make_gen(producer_tokens), PreparedModelInput::continuation_only(), PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None }, 4, 0)
            .unwrap();
        let (waiter, _rx_waiter) = owner
            .admit(make_gen(waiter_tokens), PreparedModelInput::continuation_only(), PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None }, 4, 0)
            .unwrap();
        assert!(matches!(
            owner.service.requests[&waiter].state,
            State::Between(_, Stage::AwaitingPrefix { producer: p, through }) if p == producer && through == THROUGH
        ));
        let (unrelated, _rx_unrelated) = owner
            .admit(make_gen(unrelated_tokens), PreparedModelInput::continuation_only(), PrefixRetention::Retain { cache_points: vec![THROUGH], user_branch: None, partition: None }, 4, 0)
            .unwrap();
        assert!(owner.service.requests[&unrelated].record.prefix.as_ref().unwrap().branches.contains(&THROUGH));
        owner.cancel(producer);
        owner.service.publish_ready().unwrap();
        assert!(!owner.service.requests.contains_key(&producer));
        let selectable = owner.service.selectable_requests();
        assert!(selectable.contains(&waiter), "waiter releases immediately when its real producer exits");
        assert!(matches!(owner.service.requests[&waiter].state, State::Between(_, Stage::NonResident(None))));
        assert!(selectable.contains(&unrelated));
    }

    /// When a request retains a `PromptBoundary` (or `Branch`) during prefill
    /// and then fails (for example, `sampling distribution is nonfinite`), its
    /// retained and resumed prefix cache entries are invalidated immediately so
    /// repeat requests with the same prompt do not resume from poisoned state.
    #[test]
    fn failed_request_invalidates_retained_and_source_prefix_entries() {
        use crate::prefix_cache::{PrefixCacheCapacity, PrefixPath};
        const PROMPT: usize = MIN_PREFIX_HIT + 8;
        let (directory, definition, domain, bindings) =
            fixtures::loaded::chaining("nonfinite-prefix-invalidation", 2 * PROMPT as u64, 3);
        let vocabulary = definition.decoder.vocabulary as usize;
        let capacity = PrefixCacheCapacity { max_entries: 8, workload_state_bytes: u64::MAX };
        let mut owner = Some(Box::new(
            Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap(),
        ));
        #[inline(never)]
        fn run_step(owner: Box<Owner>, now: u64) -> Box<Owner> {
            let (ran, _) = (*owner).run(now).unwrap();
            Box::new(ran)
        }
        let make_gen = |tokens: Vec<TokenId>| {
            let options = Options {
                max_tokens: 16,
                output_capacity: 1,
                context_limit: 2 * PROMPT,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(PROMPT, vec![]).unwrap(), options, None).unwrap()
        };
        let prompt = vec![TokenId(7); PROMPT];
        // Hold `output_capacity = 1` without draining `_rx1` so `first` retains
        // `PromptBoundary` and stays between rounds in `service.requests`.
        let (first, _rx1) = owner
            .as_mut()
            .unwrap()
            .admit(
                make_gen(prompt.clone()),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None },
                1,
                0,
            )
            .unwrap();
        let mut now = 0u64;
        for _ in 0..64 {
            let ran = run_step(owner.take().unwrap(), now);
            now += 1_000_000;
            owner = Some(ran);
            let cur = owner.as_ref().unwrap();
            if cur.service.prefix_cache.borrow().len() > 0 && cur.service.requests.contains_key(&first) {
                break;
            }
        }
        let owner_ref = owner.as_mut().unwrap();
        assert!(
            owner_ref.service.prefix_cache.borrow().len() >= 1,
            "prefill must retain PromptBoundary before sampling"
        );
        assert!(
            owner_ref.service.requests.contains_key(&first),
            "request remains active while awaiting publication credit"
        );

        // Simulate a non-finite sampling failure on `first` and retire it.
        {
            let request = owner_ref.service.requests.get_mut(&first).expect("request active");
            if let State::Between(generation, _) = &mut request.state {
                fail_generation(
                    &mut request.record,
                    generation,
                    invariant("generation round")("sampling distribution is nonfinite".into()),
                );
            }
        }
        owner_ref.service.retire(first).unwrap();
        assert_eq!(
            owner_ref.service.prefix_cache.borrow().len(),
            0,
            "failed request must evict its tainted PromptBoundary entry"
        );
        let check = make_gen(prompt);
        assert!(
            owner_ref
                .service
                .prefix_cache
                .borrow_mut()
                .lookup(PrefixPath::of(&check), PROMPT)
                .unwrap()
                .is_none(),
            "repeat request must not hit evicted tainted prefix"
        );
        drop(owner);
        std::fs::remove_dir_all(&directory).expect("the fixture's directory is removed");
    }

    /// Two callers send the same prompt at once under different partitions:
    /// neither waits on the other as its prefix producer nor plans a branch
    /// point in the other's prefill. A third request in the first caller's
    /// partition still waits on it, and two unpartitioned requests still
    /// share as before.
    #[test]
    fn partitioned_requests_neither_wait_on_nor_branch_each_other() {
        const THROUGH: usize = MIN_BRANCH_GAIN;
        const PROMPT: usize = THROUGH + 32;
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let (domain, bindings) = fixtures::fixture_of(
            definition,
            fixtures::limits(2, 1, false),
            None,
            false,
            magnitude_executor::platform::DeviceRequest::Automatic,
        );
        let capacity = PrefixCacheCapacity { max_entries: 8, workload_state_bytes: u64::MAX };
        let mut owner = Owner::with_prefix_cache_capacity(domain, bindings, limits(), capacity, Arc::new(NoWakes)).unwrap();
        let make_gen = |question: u32| {
            let options = Options {
                max_tokens: 2,
                output_capacity: 4,
                context_limit: 512,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            let mut tokens = vec![TokenId(1); THROUGH];
            tokens.resize(PROMPT, TokenId(question));
            Generation::new(tokens, InputLayout::new(PROMPT, vec![]).unwrap(), options, None).unwrap()
        };
        let retain = |partition: Option<&str>| PrefixRetention::Retain {
            cache_points: Vec::new(),
            user_branch: None,
            partition: partition.map(str::to_owned),
        };
        let mut receivers = Vec::new();
        let mut admit = |owner: &mut Owner<_>, question, partition| {
            let (id, receiver) = owner
                .admit(make_gen(question), PreparedModelInput::continuation_only(), retain(partition), 4, 0)
                .unwrap();
            receivers.push(receiver);
            id
        };
        let branches = |owner: &Owner<_>, id: RequestId| owner.service.requests[&id].record.prefix.as_ref().unwrap().branches.clone();
        let awaits = |owner: &Owner<_>, id: RequestId| match owner.service.requests[&id].state {
            State::Between(_, Stage::AwaitingPrefix { producer, through }) => Some((producer, through)),
            _ => None,
        };

        let a = admit(&mut owner, 2, Some("salt-a"));
        let b = admit(&mut owner, 3, Some("salt-b"));
        assert_eq!(awaits(&owner, b), None, "another partition never waits on a's prefill");
        assert!(branches(&owner, a).is_empty(), "nor plans a branch point in it");
        assert!(branches(&owner, b).is_empty());
        let unpartitioned = admit(&mut owner, 4, None);
        assert_eq!(awaits(&owner, unpartitioned), None, "an unpartitioned request shares with no partition");
        assert!(branches(&owner, a).is_empty() && branches(&owner, b).is_empty());

        let a_again = admit(&mut owner, 5, Some("salt-a"));
        assert_eq!(awaits(&owner, a_again), Some((a, THROUGH)), "the same partition shares a's prefill");
        assert!(branches(&owner, a).contains(&THROUGH));
        assert!(branches(&owner, b).is_empty(), "b's prefill is untouched");
        let shared = admit(&mut owner, 6, None);
        assert_eq!(awaits(&owner, shared), Some((unpartitioned, THROUGH)), "unpartitioned requests share as before");
    }

    /// When a pre-reservation handoff inside `Service::select` fails, every
    /// selectable request remains owner-held in `self.requests` so
    /// `Owner::run` delivers the real error rather than dropping its
    /// `PublicationSender` (`RequestError::WorkerClosed`).
    #[test]
    fn select_failure_delivers_real_error_to_queued_requests() {
        use std::task::{Context, Poll, Waker};
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let (first, mut rx1) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (_second, mut rx2) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        // A waiting timestamp past `now` causes `scheduler.select` to fail
        // before the reservation loop.
        owner.service.requests.get_mut(&first).unwrap().record.waiting_since = 100;
        let err = owner.run(10).err().expect("select fails with scheduler invariant error");
        assert!(matches!(err, RequestError::Invariant(ref inv) if inv.context == "scheduler"));
        for (label, rx) in [("first", &mut rx1), ("second", &mut rx2)] {
            let Poll::Ready(Some(Publication::Failed(received))) =
                rx.poll_next(&mut Context::from_waker(Waker::noop()))
            else {
                panic!("{label} request did not receive terminal failure");
            };
            assert_eq!(received, err, "{label} request must receive the real error, not WorkerClosed");
        }
    }

    #[test]
    fn progressing_state_beside_excludes_unexpired_memory_waiters() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let (first, _rx1) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (second, _rx2) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        service.memory.reading = ReadingState::Active;
        assert_eq!(residency(service, bindings, first), Some(true));
        assert_eq!(residency(service, bindings, second), Some(true));
        let Request { record, state: State::Between(generation, Stage::Ready) } =
            service.requests.remove(&first).unwrap()
        else {
            panic!("resident first request");
        };
        let Ok(RoundStart::Target(round)) = generation.start_round(first, 4, FrontGrant::UpTo(0)) else {
            panic!("prompt target round");
        };
        let work = lower_round(&round, first, round.generation().resident_position(), None).unwrap();
        service.requests.insert(
            first,
            Request {
                record,
                state: State::Parked(
                    round,
                    Work::new(vec![work]).unwrap(),
                    Some(Wait { at: service.epoch, on: WaitsOn::Memory }),
                ),
            },
        );
        assert!(
            !service.progressing_state_beside(&BTreeSet::from([second])),
            "a peer parked on an unexpired memory wait cannot wake the last progressing request"
        );
        assert!(
            service.progressing_state_beside(&BTreeSet::from([first])),
            "a ready resident peer can still progress and free memory"
        );
        service.check_no_unwakeable_wait();
        service.epoch.advance();
        assert!(
            service.progressing_state_beside(&BTreeSet::from([second])),
            "once the epoch advances, the parked peer's wait has expired and it can retry"
        );
    }

    #[test]
    #[should_panic(expected = "waiting on memory that nothing under way can free")]
    fn check_no_unwakeable_wait_catches_mutual_memory_wait_deadlock() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let (first, _rx1) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (second, _rx2) = owner
            .admit(fresh(vocabulary), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("an idle owner") };
        let service = &mut owner.service;
        service.memory.reading = ReadingState::Active;
        assert_eq!(residency(service, bindings, first), Some(true));
        assert_eq!(residency(service, bindings, second), Some(true));
        for id in [first, second] {
            let Request { record, state: State::Between(generation, Stage::Ready) } =
                service.requests.remove(&id).unwrap()
            else {
                panic!("resident request");
            };
            let Ok(RoundStart::Target(round)) = generation.start_round(id, 4, FrontGrant::UpTo(0)) else {
                panic!("prompt target round");
            };
            let work = lower_round(&round, id, round.generation().resident_position(), None).unwrap();
            service.requests.insert(
                id,
                Request {
                    record,
                    state: State::Parked(
                        round,
                        Work::new(vec![work]).unwrap(),
                        Some(Wait { at: service.epoch, on: WaitsOn::Memory }),
                    ),
                },
            );
        }
        service.check_no_unwakeable_wait();
    }

    /// Regression test for F-046: when a lone resident request extends its
    /// state while its multi-granule state pool block also holds spare slabs
    /// from an earlier turn (`pool.owed() > 0 && !pool.releasing()`), `relieve`
    /// must NOT stop on a spurious `Yielded::Pending` (which previously parked
    /// the lone request on an unwakeable memory wait and panicked in
    /// `check_no_unwakeable_wait`). Instead it retries and reclaims the expert
    /// bank's cache above floor so the group provisions cleanly.
    #[inline(never)]
    fn advance_to_reservation(
        domain: &mut magnitude_executor::ExecutorDomain<magnitude_executor::fixtures::TestFamily>,
        mut bindings: StateBindings,
        request: RequestId,
        target_rows: usize,
    ) -> StateBindings {
        let mut pos = 0usize;
        while pos < target_rows {
            let chunk = (target_rows - pos).min(512);
            let step = Operation::Forward {
                request,
                kind: magnitude_executor::WorkKind::Prefill,
                tokens: vec![TokenId(1); chunk],
                position: pos,
                conditioning: None,
                demand: magnitude_executor::batching::Demand::NONE,
                select: Vec::new(),
                committed: chunk,
                prime: None,
                front: Vec::new(),
                chain: None,
            };
            let reservation = domain.reserve(&mut bindings, std::slice::from_ref(&step)).unwrap();
            let magnitude_executor::ReservedResources::Target(reservation) = reservation.into_resources() else {
                panic!("target reservation");
            };
            let flight = domain
                .submit_target(bindings, &[step], reservation)
                .unwrap_or_else(|err| panic!("submit failed: {}", err.error()));
            let (outcomes, next) = domain.finish_target(flight).unwrap();
            bindings = next;
            for item in outcomes {
                domain.reconcile(item, PhysicalDecision::rows(chunk)).unwrap();
            }
            pos += chunk;
        }
        bindings
    }

    #[inline(never)]
    fn make_gen_for(vocabulary: usize, prompt_len: usize, max_tokens: usize) -> Generation {
        let options = Options {
            max_tokens,
            output_capacity: 4,
            context_limit: 4096,
            vocabulary,
            stop_tokens: BTreeSet::new(),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: Shaping { temperature: 0.0, ..Default::default() },
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Plain,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };
        Generation::new(vec![TokenId(1); prompt_len], InputLayout::new(prompt_len, vec![]).unwrap(), options, None).unwrap()
    }

    #[test]
    fn lone_request_reclaims_expert_bank_when_state_pool_owed_cannot_vacate() {
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            2,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 4, 4);
        let bank_before = domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 4, "expert bank starts with 4 slots above floor");
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        let make_gen = |prompt_len: usize, max_tokens: usize| make_gen_for(vocabulary, prompt_len, max_tokens);

        // Turn 1: open with a 2048-row reservation (backing slabs inside a
        // multi-granule state pool block) and close so those slabs remain as
        // spare granules alongside Turn 2's live slab.
        let now = 0u64;
        {
            let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("idle owner") };
            let turn1 = RequestId::admitted();
            owner
                .service
                .domain
                .install_input(turn1, PreparedModelInput::continuation_only())
                .unwrap();
            let unchained = owner.service.domain.unchained(bindings).expect("unchained");
            owner.service.domain.open_state(unchained, turn1, None, 600).unwrap();
            owner.service.domain.close(turn1).unwrap();
        }

        // Turn 2: lone request opens with a short prompt (pinning the
        // multi-granule block with its live granule alongside Turn 1's spare
        // slabs), then advances its target state right up to its initial
        // reservation boundary so the very next step must extend its
        // reservation past the pool's spare bytes and reclaim the expert bank.
        let (turn2, _rx2) = owner
            .admit(make_gen(4, 3072), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, now)
            .unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };
        assert_eq!(residency(&mut service, &mut bindings, turn2), Some(true));
        let initial_reservation = fixtures::reservation_rows(&service.domain, turn2).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn2, initial_reservation as usize);
        // Exhaust all free room while leaving the expert bank above its floor.
        let _room = fixtures::take_non_bank_room(&service.domain);

        // Provision a 512-row step extending past Turn 2's initial reservation
        // and past the spare slabs held in block 0.
        service.memory.reading = ReadingState::Active;
        let Request { record, state: State::Between(generation, Stage::Ready) } =
            service.requests.remove(&turn2).unwrap()
        else {
            panic!("resident turn2");
        };
        let operation = Operation::Forward {
            request: turn2,
            kind: magnitude_executor::WorkKind::Prefill,
            tokens: vec![TokenId(1); 512],
            position: initial_reservation as usize,
            conditioning: None,
            demand: magnitude_executor::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let mut groups: VecDeque<_> = group(&service.domain, vec![operation]).into_iter().collect();
        let group_ = groups.pop_front().expect("one group");
        let selection = service
            .scheduler
            .select(
                &[ScheduledOperation {
                    identity: turn2,
                    phase: Phase::Decode,
                    active: true,
                    resident: true,
                    waiting_since_ns: now,
                    service_ns: 1,
                    preemption_debt: 0,
                    holds_chain: false,
                }],
                now,
            )
            .unwrap()
            .expect("selection");
        let mut round = Round {
            selection,
            started: now,
            members: BTreeMap::from([(
                turn2,
                Member {
                    record,
                    state: Membership::Generation(generation),
                },
            )]),
            groups,
        };
        let provisioned = service.provision(&mut bindings, &mut round, group_, None).unwrap();
        assert!(
            matches!(provisioned, Provisioned::Fits(_)),
            "lone request must reclaim expert bank and fit rather than parking on memory"
        );
        service.finish_round(round).unwrap();
        service.check_no_unwakeable_wait();
        let extended_reservation = fixtures::reservation_rows(&service.domain, turn2).unwrap();
        assert!(
            extended_reservation > initial_reservation,
            "reservation extended from {initial_reservation} to {extended_reservation}"
        );
        let bank_after = service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "expert bank reclaimed synchronously ({bank_before} -> {bank_after})"
        );
    }

    #[test]
    fn pending_bank_reclaim_while_idle_schedules_reread_without_unwakeable_wait_panic() {
        use magnitude_executor::memory::ledger::{
            CacheKind, CacheReclaimer, Cached, Reclaim, ReclaimError, ReclaimOutcome, ReliefBoundary,
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct TransientBankReclaimer {
            unpinned: Arc<AtomicBool>,
            calls: Arc<AtomicUsize>,
            cached: std::sync::Mutex<Option<Cached>>,
            bytes: u64,
        }

        impl CacheReclaimer for TransientBankReclaimer {
            fn reclaim(&self, _need: u64, boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
                if boundary == ReliefBoundary::InFlight {
                    return Ok(ReclaimOutcome::AtFloor);
                }
                self.calls.fetch_add(1, Ordering::AcqRel);
                if !self.unpinned.load(Ordering::Acquire) {
                    return Ok(ReclaimOutcome::Pending);
                }
                let released = self.cached.lock().unwrap().take();
                Ok(if released.is_some() {
                    ReclaimOutcome::Reclaimed(self.bytes)
                } else {
                    ReclaimOutcome::AtFloor
                })
            }
        }

        #[inline(never)]
        fn build_owner() -> (Box<Owner<magnitude_executor::fixtures::TestFamily>>, usize) {
            let mut definition = fixtures::tiny_definition();
            definition.decoder.context_limit = 4096;
            let vocabulary = definition.decoder.vocabulary as usize;
            let backend = fixtures::bank_backends()
                .into_iter()
                .find(|backend| format!("{backend:?}") == "Cpu")
                .expect("CPU backend available");
            let (domain, bindings) = fixtures::fixture_with_state_block_granules(
                definition,
                fixtures::limits(512, 1, false),
                magnitude_executor::platform::DeviceRequest::Backend(backend),
                2,
            );
            let mut owner = Box::new(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());
            // Settle initial reading state so `reading.is_owed()` is false (true idle).
            owner.service.memory.reading = ReadingState::Active;
            (owner, vocabulary)
        }

        #[inline(never)]
        fn step_owner(
            owner: Box<Owner<magnitude_executor::fixtures::TestFamily>>,
            now: u64,
        ) -> (Box<Owner<magnitude_executor::fixtures::TestFamily>>, Ran) {
            let (next, ran) = (*owner).run(now).expect("owner run succeeds");
            (Box::new(next), ran)
        }

        let (mut owner, vocabulary) = build_owner();
        let ledger = fixtures::device_ledger(&owner.service.domain);
        let bank_bytes = 16 * 1024 * 1024u64;
        let unpinned = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let reclaimer = Arc::new(TransientBankReclaimer {
            unpinned: Arc::clone(&unpinned),
            calls: Arc::clone(&calls),
            cached: std::sync::Mutex::new(None),
            bytes: bank_bytes,
        });
        let cached = ledger
            .cache(CacheKind::Drafter, bank_bytes, Reclaim::Backed(Arc::downgrade(&(Arc::clone(&reclaimer) as Arc<dyn CacheReclaimer>))))
            .expect("cache entry fits");
        *reclaimer.cached.lock().unwrap() = Some(cached);
        let _room = fixtures::take_non_bank_room(&owner.service.domain);

        let (id, _rx) = owner
            .admit(make_gen_for(vocabulary, 512, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (mut owner, ran) = step_owner(owner, 0);
        assert!(
            calls.load(Ordering::Acquire) >= 1,
            "reclaimer must have been invoked during capacity relief"
        );
        assert!(
            matches!(ran.reread, Reread::Stands { .. }),
            "pending bank reclaim while idle must schedule a timed reread wake, got {:?}",
            ran.reread
        );
        assert!(
            owner.service.requests.contains_key(&id),
            "lone request must wait for pending bank reclaim instead of failing with OOM"
        );

        // Once the transient pin clears and the scheduled reread wakes the
        // owner, the request must retry, reclaim the bank cache, and launch.
        unpinned.store(true, Ordering::Release);
        owner.reread();
        let (owner, ran2) = step_owner(owner, 1);
        assert!(
            ran2.in_flight || owner.service.requests.get(&id).is_none_or(|r| !matches!(r.state, State::Between(_, Stage::NonResident(Some(_))))),
            "request must make progress once transient bank pin clears"
        );
    }

    /// When a lone resident request hits a genuine unshrinkable OOM while its
    /// multi-granule state pool block holds spare slabs (`pool.owed() > 0 &&
    /// !pool.releasing()`), `provision` must refuse it cleanly instead of
    /// parking it on an unwakeable memory wait that panics in
    /// `check_no_unwakeable_wait`.
    #[test]
    fn lone_request_fails_cleanly_on_unshrinkable_oom_with_fragmented_state_pool() {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            2,
        );
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        let make_gen = |prompt_len: usize, max_tokens: usize| make_gen_for(vocabulary, prompt_len, max_tokens);

        // Turn 1 populates block 0 with slabs that become spare upon close.
        let now = 0u64;
        {
            let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("idle owner") };
            let turn1 = RequestId::admitted();
            owner
                .service
                .domain
                .install_input(turn1, PreparedModelInput::continuation_only())
                .unwrap();
            let unchained = owner.service.domain.unchained(bindings).expect("unchained");
            owner.service.domain.open_state(unchained, turn1, None, 600).unwrap();
            owner.service.domain.close(turn1).unwrap();
        }

        // Turn 2 opens in block 0 (pinning it), advances to its initial
        // reservation boundary, then all remaining memory is taken with no
        // shrinkable bank cache left.
        let (turn2, _rx2) = owner
            .admit(make_gen(4, 3072), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, now)
            .unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };
        assert_eq!(residency(&mut service, &mut bindings, turn2), Some(true));
        let initial_reservation = fixtures::reservation_rows(&service.domain, turn2).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn2, initial_reservation as usize);
        let _room = fixtures::take_non_bank_room(&service.domain);

        service.memory.reading = ReadingState::Active;
        let Request { record, state: State::Between(generation, Stage::Ready) } =
            service.requests.remove(&turn2).unwrap()
        else {
            panic!("resident turn2");
        };
        let operation = Operation::Forward {
            request: turn2,
            kind: magnitude_executor::WorkKind::Prefill,
            tokens: vec![TokenId(1); 512],
            position: initial_reservation as usize,
            conditioning: None,
            demand: magnitude_executor::batching::Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let mut groups: VecDeque<_> = group(&service.domain, vec![operation]).into_iter().collect();
        let group_ = groups.pop_front().expect("one group");
        let selection = service
            .scheduler
            .select(
                &[ScheduledOperation {
                    identity: turn2,
                    phase: Phase::Decode,
                    active: true,
                    resident: true,
                    waiting_since_ns: now,
                    service_ns: 1,
                    preemption_debt: 0,
                    holds_chain: false,
                }],
                now,
            )
            .unwrap()
            .expect("selection");
        let mut round = Round {
            selection,
            started: now,
            members: BTreeMap::from([(
                turn2,
                Member {
                    record,
                    state: Membership::Generation(generation),
                },
            )]),
            groups,
        };
        let provisioned = service.provision(&mut bindings, &mut round, group_, None).unwrap();
        match provisioned {
            Provisioned::Refused(refused_group, err) => {
                assert!(
                    matches!(err, RequestError::ContextExceedsMemory { .. } | RequestError::Capacity(_)),
                    "expected clean memory refusal, got {err:?}"
                );
                service.refuse(&mut round, &refused_group, err);
            }
            Provisioned::Short(group_, wait) => {
                service.park(&mut round, group_, wait);
                service.finish_round(round).unwrap();
                service.check_no_unwakeable_wait();
                panic!("must not park a lone request on unshrinkable OOM");
            }
            Provisioned::Fits(_)
            | Provisioned::Split(..)
            | Provisioned::DegradeDrafter(..)
            | Provisioned::ShrinkPrefill(..) => {
                panic!("expected refusal on unshrinkable OOM");
            }
        }
        service.finish_round(round).unwrap();
        service.check_no_unwakeable_wait();
        assert!(service.requests.is_empty(), "refused request retired cleanly");
    }

    /// When a pure speculative `Head` boundary runs with unchanged holdings,
    /// `observe_memory(..., boundary = false)` skips redundant OS/driver
    /// `read_memory()` calls and completes in well under 100 µs.
    #[test]
    fn head_boundary_with_unchanged_holdings_skips_redundant_read_memory_and_is_sub_100us() {
        let definition = fixtures::tiny_definition();
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let (mut service, mut bindings) = match owner.pipeline {
            Pipeline::Idle(bindings) => (owner.service, bindings),
            Pipeline::InFlight(..) => panic!("fresh owner must start idle"),
        };
        // Initial boundary reads memory and records `last_read_holdings`.
        let observed = service.observe(Some(&mut bindings), true).unwrap();
        assert!(!observed.unload);
        let readings_after_target = service.domain.readings_generation();
        assert_eq!(service.memory.last_read_holdings, Some(service.domain.byte_holdings_generation()));

        // Pure Head boundary with unchanged holdings (`boundary = false`):
        // skips OS/driver `read_memory()` and completes in < 100 µs.
        let started = std::time::Instant::now();
        for _ in 0..100 {
            let head = service.observe(Some(&mut bindings), false).unwrap();
            assert!(!head.unload);
            assert_eq!(head.reread, Reread::Unread);
        }
        let per_call = started.elapsed() / 100;
        assert_eq!(
            service.domain.readings_generation(),
            readings_after_target,
            "unchanged-holdings Head boundary must not invoke redundant OS/driver read_memory()"
        );
        assert!(
            per_call < std::time::Duration::from_micros(100),
            "observe_memory(boundary = false) took {per_call:?} per call"
        );
    }

    /// During steady-state decode with unchanged `byte_holdings_generation`,
    /// `boundary_read_due` suppresses redundant per-token reads inside
    /// `STEADY_MEMORY_READ_INTERVAL` (250 ms) and triggers a periodic poll once
    /// the interval elapses so external discrete GPU VRAM budget drops (DXGI
    /// LOCAL / VK_EXT_memory_budget) are observed promptly in the shadow of a
    /// flight and shrink the expert bank before Sysmem Fallback or `DeviceRefused`.
    #[test]
    fn steady_state_decode_polls_after_interval_with_unchanged_holdings() {
        let definition = fixtures::tiny_definition();
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        let (mut service, mut bindings) = match owner.pipeline {
            Pipeline::Idle(bindings) => (owner.service, bindings),
            Pipeline::InFlight(..) => panic!("fresh owner must start idle"),
        };

        // Initial read settles holdings and timestamps `last_read_at`.
        let _ = service.observe(Some(&mut bindings), true).unwrap();
        let holdings = service.domain.byte_holdings_generation();
        let read_at = service.memory.last_read_at.expect("last_read_at recorded");
        let readings_before = service.domain.readings_generation();

        // Within `STEADY_MEMORY_READ_INTERVAL` with unchanged holdings: no poll due.
        assert!(
            !service.memory.boundary_read_due_at(
                holdings,
                true,
                read_at + STEADY_MEMORY_READ_INTERVAL - Duration::from_millis(1),
            ),
            "must not poll inside steady-state interval when holdings are unchanged"
        );
        // Once `STEADY_MEMORY_READ_INTERVAL` elapses with unchanged holdings:
        // Target boundaries (`allow_steady = true`) poll; Head boundaries skip.
        let due_at = read_at + STEADY_MEMORY_READ_INTERVAL;
        assert!(
            !service.memory.boundary_read_due_at(holdings, false, due_at),
            "pure Head boundaries never force steady-state poll"
        );
        assert!(
            service.memory.boundary_read_due_at(holdings, true, due_at),
            "Target boundary triggers steady-state VRAM/memory poll once interval elapses"
        );

        // Simulate the interval having elapsed and verify the shadow in-flight
        // poll (`observe(None, true)`) actually reads memory and advances the
        // readings generation without requiring holdings to change.
        service.memory.last_read_at = Some(Instant::now() - STEADY_MEMORY_READ_INTERVAL - Duration::from_millis(10));
        assert!(service.memory.boundary_read_due(holdings, true));
        let shadow = service.observe(None, true).unwrap();
        assert!(!shadow.unload);
        assert_eq!(
            service.domain.readings_generation(),
            readings_before + 1,
            "steady-state periodic poll must invoke read_memory when interval elapses"
        );
        assert!(
            !service.memory.boundary_read_due(holdings, true),
            "next immediate decode token skips redundant poll after reading"
        );
    }

    /// QA Bugs A & B end-to-end scheduler regression test (RTX 3060 Inkling-2-Mini scenario):
    /// - `CacheKind::Bank` starts whole at `128/128` slots (floor `<= 22`).
    /// - `CacheKind::Prefix` holds retained prompt slabs from Turn 1 inside a
    ///   multi-granule `PoolClass::State` block.
    /// - Free room is tightened so Turn 2's growing context requires `> free`.
    /// Asserts:
    /// - `Prefix` eviction + `PoolClass::State` relief leaves
    ///   `pool_releasing(PoolClass::State) == 0` and `estimate.releasing() == 0`
    ///   (zero permanent `shed` leak; repeated attempts do not shrink `Estimate::free()`),
    /// - `CacheKind::Bank` shrinks synchronously from `128` slots, and
    /// - Turn 2's larger context request SUCCEEDS instead of failing with
    ///   `ContextExceedsMemory`.
    #[test]
    fn prefix_relief_never_leaks_shed_and_shrinks_whole_bank_for_growing_context() {
        use magnitude_executor::memory::ledger::{CacheKind, PoolClass};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            2,
        );
        // Whole 128-slot bank (`slots == ceiling == 128`, floor `== 1 <= 22`).
        let (domain, bindings) = fixtures::banked_of(base, backend, 128, 128);
        let bank_before = domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 128, "expert bank must start whole at 128/128 slots");
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };
        // Turn 1: prefill 1024 tokens, retain the prefix in `PrefixCache`, and
        // close Turn 1 so its slabs become `CacheKind::Prefix`.
        let turn1 = RequestId::admitted();
        service
            .domain
            .install_input(turn1, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, turn1, None, 1024).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn1, 1024);
        let resume = service.domain.resume_state(turn1).expect("turn1 resume state");
        service.domain.close(turn1).unwrap();
        let turn1_gen = make_gen_for(vocabulary, 1024, 16);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&turn1_gen),
                1024,
                CachePoint::Terminal,
                std::rc::Rc::new(resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain turn1 prefix");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        assert!(
            ledger.estimate().cache_of(CacheKind::Prefix) > 0,
            "retained turn1 prefix must appear as CacheKind::Prefix"
        );
        assert!(
            ledger.estimate().cache_of(CacheKind::Bank) > 0,
            "128-slot bank must hold evictable CacheKind::Bank above floor"
        );

        // Exhaust free non-bank room so Turn 2's larger growing context (3072
        // tokens) requires evicting `CacheKind::Prefix` AND shrinking
        // `CacheKind::Bank`.
        let _room = fixtures::take_non_bank_room(&service.domain);
        let free_before = ledger.estimate().free();
        assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
        assert_eq!(ledger.pool_releasing(PoolClass::RecurrentState), 0);

        // Turn 2: fresh request with larger growing context (different prompt
        // tokens so it allocates new state rather than resuming Turn 1).
        let mut turn2_tokens = vec![TokenId(2); 2048];
        turn2_tokens[0] = TokenId(9);
        let turn2_gen = Generation::new_with_method(
            turn2_tokens,
            InputLayout::new(2048, vec![]).unwrap(),
            Options {
                max_tokens: 1024,
                output_capacity: 1024,
                context_limit: 4096,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            },
            None,
            Arc::new(magnitude_generation::Plain),
        )
        .unwrap();
        let mut owner = Owner { service, pipeline: Pipeline::Idle(bindings) };
        let (turn2, _rx2) = owner
            .admit(turn2_gen, PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 1)
            .unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };
        assert_eq!(
            residency(&mut service, &mut bindings, turn2),
            Some(true),
            "growing context must succeed by evicting Prefix + shrinking 128-slot Bank (not ContextExceedsMemory)"
        );
        assert_eq!(
            ledger.pool_releasing(PoolClass::HistoryState),
            0,
            "PoolClass::HistoryState releasing must be 0 after make_resident relief (zero shed leak)"
        );
        assert_eq!(
            ledger.pool_releasing(PoolClass::RecurrentState),
            0,
            "PoolClass::RecurrentState releasing must be 0 after make_resident relief (zero shed leak)"
        );
        assert_eq!(
            ledger.estimate().releasing(),
            0,
            "ledger releasing must be 0 after follow_yields"
        );
        let bank_after = service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "whole 128-slot expert bank must shrink synchronously on context growth ({bank_before} -> {bank_after})"
        );

        // Close Turn 2 and verify repeated `follow_yields` / failed opens never
        // leak `shed` or shrink `Estimate::free()` monotonically.
        service.domain.close(turn2).unwrap();
        let _ = service.follow_yields(&mut bindings).unwrap();
        assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
        assert_eq!(ledger.pool_releasing(PoolClass::RecurrentState), 0);
        assert_eq!(ledger.estimate().releasing(), 0);
        assert!(
            ledger.estimate().free() >= free_before,
            "Estimate::free() must not lose headroom permanently ({} < {free_before})",
            ledger.estimate().free()
        );
    }

    /// Regression test for Issue #409:
    /// Under `pressure_cache_reserve = true` (`bank_budget() < budget()`),
    /// retaining a cold `PrefixCache` entry beside a partial expert bank must
    /// NOT cause grow/shrink thrashing: `follow_cache_targets` evicts yielding
    /// prefixes and returns vacated state-pool blocks before bank growth, grows
    /// cleanly inside `bank_budget()`, and holds steady across repeated rounds.
    #[test]
    fn follow_cache_targets_evicts_yielding_prefix_and_converges_without_thrashing() {
        use magnitude_executor::memory::ledger::{CacheKind, PoolClass};
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            2,
        );
        // Partial bank starting at 2/6 slots so growing to 4 slots hits `misses_at(3, 10)`.
        let (domain, bindings) = fixtures::banked_of(base, backend, 6, 2);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        // Turn 1: prefill a short prompt (64 tokens, matching Issue #409's
        // short-prompt ratio), retain the prefix in `PrefixCache`, and close
        // Turn 1 so its slabs become `Reclaim::Deferred` `CacheKind::Prefix`.
        let turn1 = RequestId::admitted();
        service
            .domain
            .install_input(turn1, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, turn1, None, 64).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn1, 64);
        let resume = service.domain.resume_state(turn1).expect("turn1 resume state");
        service.domain.close(turn1).unwrap();
        let turn1_gen = make_gen_for(vocabulary, 64, 16);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&turn1_gen),
                64,
                CachePoint::Terminal,
                std::rc::Rc::new(resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain turn1 prefix");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(prefix_bytes > 0, "precondition: retained prefix appears as CacheKind::Prefix");

        // Feed a discrete `pressure_cache_reserve = true` reading where
        // `bank_budget() < budget()`, then fill `bank_budget()` right up to
        // `committed + bank + prefix` so growing the bank requires evicting
        // `Prefix` (while `budget() - bank_budget()` would have let the old
        // `Ledger::backing` raid the reserve and oscillate!).
        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));

        // Price bank above prefix: misses at depth 1 and depth 3 so both
        // already-held slots (1 -> 2) and growth (2 -> 4) save decode time.
        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_by(10, &[(1, 4), (3, 4)]),
        );
        for _ in 0..50_000 {
            service.domain.served_round(true);
        }
        let row = fixtures::bank_row(&service.domain);
        // Leave `bank_free` just below 2 slots so `free_base < 4` while
        // `bank_free + prefix_bytes >= 2 * row` (evicting Prefix unlocks 4 slots).
        let leave_free = (row * 2).saturating_sub(prefix_bytes.min(row * 2) / 2);
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(leave_free);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(300));

        let prefix_val = service.prefix_value();
        service.domain.value_cache(prefix_val).unwrap();
        let pre_est = ledger.estimate();
        assert!(
            pre_est.prefix_yields_to_bank(),
            "precondition: cold Prefix yields to actively streaming Bank \
             (prefix_bytes={prefix_bytes}, row={row}, bank_free={}, free={}, \
             base_room={}, with_victim_room={}, bank_val={:?}, prefix_val={prefix_val:?}, \
             retained_entry={})",
            pre_est.bank_free(),
            pre_est.free(),
            pre_est.bank_growth_room(0, false, 0),
            pre_est.bank_growth_room(prefix_bytes, false, 0),
            pre_est.bank_value(),
            service.domain.retained_entry_bytes(),
        );

        let sizing = [BankTier::Bank, BankTier::Host].map(|tier| service.domain.sizing_terms(tier));
        // Follow cache targets: yielding Prefix must be evicted first, and bank
        // growth must succeed cleanly inside `bank_budget()`.
        let shrank = service.follow_cache_targets(&mut bindings, sizing).unwrap();
        assert!(!shrank, "must not shrink when cold Prefix yields");
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            0,
            "yielding cold Prefix must be evicted before/during bank growth"
        );
        // Complete any begun growth.
        for _ in 0..16 {
            if let Some((resized, _)) = service
                .domain
                .advance_expert_bank(service.completion())
                .unwrap()
            {
                let _ = resized;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(400));
        let settled_slots = service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            settled_slots >= 2,
            "bank slots must stay >= initial 2 (settled at {settled_slots})"
        );
        let est = ledger.estimate();
        let held_now = est.committed() + est.cache() + est.shed();
        assert!(
            held_now <= est.bank_budget(),
            "held_now ({held_now}) must stay within bank_budget ({}) — never raiding the WDDM reserve",
            est.bank_budget()
        );

        // Repeated value_cache + follow_cache_targets rounds MUST hold steady
        // with ZERO shrinks and ZERO regrows.
        for step in 1..=5u64 {
            fixtures::read_device_with_pressure_reserve(
                &service.domain,
                total,
                start + Duration::from_millis(400 + step * 50),
            );
            let pv = service.prefix_value();
            service.domain.value_cache(pv).unwrap();
            let s = [BankTier::Bank, BankTier::Host].map(|tier| service.domain.sizing_terms(tier));
            let shrunk = service.follow_cache_targets(&mut bindings, s).unwrap();
            assert!(!shrunk, "round {step}: bank must not shrink");
            assert_eq!(
                service.domain.expert_residency().unwrap().unwrap().slots,
                settled_slots,
                "round {step}: bank slots must remain stable at {settled_slots}"
            );
        }

        assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
        assert_eq!(ledger.pool_releasing(PoolClass::RecurrentState), 0);
        drop(filler);
    }

    /// Regression for #632: a deep active conversation with multiple checkpoints
    /// along one path (e.g. `UserBranch` at 1984 tokens + `Terminal` at 2048
    /// tokens, only 64 tokens past its fallback) must NEVER have its shared
    /// `HistoryState` valued by the 64-token leaf delta and bulk-evicted at idle
    /// to speculatively grow the expert bank.
    #[test]
    fn multi_checkpoint_deep_active_prefix_is_not_wiped_by_short_leaf_delta() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            2,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 6, 4);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        // Deep single-conversation turn (1984 tokens -> Turn 2 resumes and
        // extends to 2048 tokens) with both a `UserBranch` checkpoint (1984
        // tokens) and a fresh `Terminal` checkpoint (2048 tokens, only 64
        // tokens past `UserBranch`).
        let turn1 = RequestId::admitted();
        service
            .domain
            .install_input(turn1, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, turn1, None, 1984).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn1, 1984);
        let branch_resume = service.domain.resume_state(turn1).expect("branch resume state");
        service.domain.close(turn1).unwrap();

        let turn2 = RequestId::admitted();
        service
            .domain
            .install_input(turn2, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, turn2, Some(&branch_resume), 2048).unwrap();
        let step = Operation::Forward {
            request: turn2,
            kind: magnitude_executor::WorkKind::Prefill,
            tokens: vec![TokenId(1); 64],
            position: 1984,
            conditioning: None,
            demand: magnitude_executor::batching::Demand::NONE,
            select: Vec::new(),
            committed: 64,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let reservation = service.domain.reserve(&mut bindings, std::slice::from_ref(&step)).unwrap();
        let magnitude_executor::ReservedResources::Target(reservation) = reservation.into_resources() else {
            panic!("target reservation");
        };
        let flight = service
            .domain
            .submit_target(bindings, &[step], reservation)
            .unwrap_or_else(|err| panic!("submit failed: {}", err.error()));
        let (outcomes, next) = service.domain.finish_target(flight).unwrap();
        bindings = next;
        for item in outcomes {
            service.domain.reconcile(item, PhysicalDecision::rows(64)).unwrap();
        }
        let terminal_resume = service.domain.resume_state(turn2).expect("terminal resume state");
        service.domain.close(turn2).unwrap();

        let turn1_gen = make_gen_for(vocabulary, 2048, 16);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&turn1_gen),
                1984,
                CachePoint::UserBranch,
                std::rc::Rc::new(branch_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain branch checkpoint");
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&turn1_gen),
                2048,
                CachePoint::Terminal,
                std::rc::Rc::new(terminal_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain terminal checkpoint");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(prefix_bytes > 0, "precondition: retained prefix appears as CacheKind::Prefix");

        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));

        // Price bank step savings so that a 64-token leaf delta loses to Bank
        // while the full 2048-token conversation path clearly beats Bank.
        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_by(10, &[(1, 4), (4, 4)]),
        );
        let row = fixtures::bank_row(&service.domain);
        let leave_free = (row * 2).saturating_sub(prefix_bytes.min(row * 2) / 2);
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(leave_free);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(300));

        // Calibrate decode steps so 64-token worth (32 tokens) < Bank < 2048-token worth (1024 tokens).
        let single_step_per_byte = {
            service.domain.served_round(true);
            service.domain.value_cache(None).unwrap();
            ledger.estimate().bank_value().seconds_per_byte()
        };
        assert!(single_step_per_byte > 0.0);
        let prefill_tps = service
            .domain
            .serving_prior()
            .unwrap()
            .expect("prior")
            .prefill_tokens_per_s;
        let leaf_val_per_byte = (32.0 / prefill_tps) / (prefix_bytes as f64);
        let full_val_per_byte = (1024.0 / prefill_tps) / (prefix_bytes as f64);
        let target_val_per_byte = (leaf_val_per_byte * full_val_per_byte).sqrt();
        let target_steps = ((target_val_per_byte / single_step_per_byte).ceil() as u64).max(2);
        for _ in 1..target_steps {
            service.domain.served_round(true);
        }

        let pv = service.prefix_value();
        service.domain.value_cache(pv).unwrap();
        let sizing = [BankTier::Bank, BankTier::Host].map(|tier| service.domain.sizing_terms(tier));
        let _ = service.follow_cache_targets(&mut bindings, sizing).unwrap();

        assert!(
            ledger.estimate().cache_of(CacheKind::Prefix) > 0,
            "#632: 2048-token active conversation must NOT be wiped by its 64-token leaf delta \
             (prefix_bytes_before={prefix_bytes}, target_steps={target_steps}, \
              leaf_v={leaf_val_per_byte:.3e}, full_v={full_val_per_byte:.3e})"
        );
        assert!(
            service.prefix_cache.borrow().len() >= 1,
            "#632: active conversation checkpoint must remain in PrefixCache"
        );
        drop(filler);
    }

    /// Regression for #632 (mixed multi-session): when a cold stale session
    /// coexists with a fresh deep active session, Bank reclaim may evict the
    /// cold session but MUST stop as soon as remaining `Prefix` outvalues Bank
    /// instead of bulk-evicting the hot active session in the same loop.
    #[test]
    fn bank_reclaim_evicts_cold_session_prefix_without_wiping_hot_session_prefix() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 6, 4);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        let make_gen_with = |tokens: Vec<TokenId>| {
            let len = tokens.len();
            let options = Options {
                max_tokens: 16,
                output_capacity: 4,
                context_limit: 4096,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(len, vec![]).unwrap(), options, None).unwrap()
        };

        // Cold Session 1: 128 tokens, retained first, then aged across 30 missed lookups.
        let cold_req = RequestId::admitted();
        service
            .domain
            .install_input(cold_req, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, cold_req, None, 128).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, cold_req, 128);
        let cold_resume = service.domain.resume_state(cold_req).expect("cold resume");
        service.domain.close(cold_req).unwrap();
        let cold_tokens: Vec<TokenId> = (0..128).map(|i| TokenId(((i * 3 + 1) % vocabulary) as u32)).collect();
        let cold_gen = make_gen_with(cold_tokens);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&cold_gen),
                128,
                CachePoint::Terminal,
                std::rc::Rc::new(cold_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain cold session");

        // Age Cold Session 1 across 30 missed lookups so its chance decays to 1/32.
        let miss_tokens: Vec<TokenId> = (0..128).map(|i| TokenId(((i * 5 + 2) % vocabulary) as u32)).collect();
        let miss_gen = make_gen_with(miss_tokens);
        for _ in 0..30 {
            let _ = service
                .prefix_cache
                .borrow_mut()
                .lookup(PrefixPath::of(&miss_gen), 128);
        }

        // Hot Session 2: 2048 tokens, freshly retained (chance = 1/2).
        let hot_req = RequestId::admitted();
        service
            .domain
            .install_input(hot_req, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, hot_req, None, 2048).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, hot_req, 2048);
        let hot_resume = service.domain.resume_state(hot_req).expect("hot resume");
        service.domain.close(hot_req).unwrap();
        let hot_tokens: Vec<TokenId> = (0..2048).map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32)).collect();
        let hot_gen = make_gen_with(hot_tokens);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&hot_gen),
                2048,
                CachePoint::Terminal,
                std::rc::Rc::new(hot_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain hot session");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let prefix_bytes_before = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(prefix_bytes_before > 0);

        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));
        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_by(10, &[(1, 4), (4, 4)]),
        );
        let row = fixtures::bank_row(&service.domain);
        let leave_free = (row * 2).saturating_sub(prefix_bytes_before.min(row * 2) / 2);
        let filler_bytes = ledger.estimate().bank_free().saturating_sub(leave_free);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(300));

        // Calibrate decode steps so Bank beats Cold Session 1 (chance 1/32)
        // while Hot Session 2 (2048 tokens, chance 1/2) beats Bank.
        let single_step_per_byte = {
            service.domain.served_round(true);
            service.domain.value_cache(None).unwrap();
            ledger.estimate().bank_value().seconds_per_byte()
        };
        let prefill_tps = service
            .domain
            .serving_prior()
            .unwrap()
            .expect("prior")
            .prefill_tokens_per_s;
        let cold_val_per_byte = ((128.0 / 32.0) / prefill_tps) / (prefix_bytes_before as f64);
        let hot_val_per_byte = ((2048.0 / 2.0) / prefill_tps) / (prefix_bytes_before as f64);
        let target_val_per_byte = (cold_val_per_byte * hot_val_per_byte).sqrt();
        let target_steps = ((target_val_per_byte / single_step_per_byte).ceil() as u64).max(2);
        for _ in 1..target_steps {
            service.domain.served_round(true);
        }

        let pv = service.prefix_value();
        service.domain.value_cache(pv).unwrap();
        let sizing = [BankTier::Bank, BankTier::Host].map(|tier| service.domain.sizing_terms(tier));
        let _ = service.follow_cache_targets(&mut bindings, sizing).unwrap();

        // Cold Session 1 may be evicted, but Hot Session 2 MUST survive!
        assert!(
            service
                .prefix_cache
                .borrow()
                .peek(PrefixPath::of(&hot_gen), 2048)
                .is_some(),
            "#632: Bank reclaim must stop after evicting Cold Session 1 and NEVER wipe Hot Session 2 \
             (remaining_entries={}, prefix_bytes={})",
            service.prefix_cache.borrow().len(),
            ledger.estimate().cache_of(CacheKind::Prefix),
        );
        drop(filler);
    }

    /// Regression test: when opening a request that hits the sole cached prefix
    /// entry under a discrete VRAM pressure reserve (`admission_reserve_ceiling() < budget()`),
    /// `open_state_at` triggers synchronous `CacheKind::Prefix` reclaim while
    /// `from_state: Rc<ResumeState>` is pinned on the stack.
    ///
    /// Previously:
    /// 1. `PrefixCache::evict_one(&held)` fell back to evicting the matched
    ///    prefix hit itself even though `from_state` kept the `Rc` alive (0 bytes
    ///    freed),
    /// 2. `open_state_at` succeeded (`need_reclaim == 0`), and
    /// 3. `make_resident` failed on a TOCTOU re-lookup `prefix_cache.entry(hit)`
    ///    with `internal engine failure: residency: prefix hit is no longer cached`.
    #[test]
    fn make_resident_survives_synchronous_prefix_reclaim_during_open_state_at() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        let make_gen_with = |tokens: Vec<TokenId>| {
            let len = tokens.len();
            let options = Options {
                max_tokens: 16,
                output_capacity: 4,
                context_limit: 4096,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(len, vec![]).unwrap(), options, None).unwrap()
        };

        // 1. Retain one 512-token prefix checkpoint as the sole entry in `prefix_cache`
        //    (spanning multiple KV slabs so an interior fork at 256 still leaves
        //    tail slabs registered under `CacheKind::Prefix` when `open_state_at`
        //    enters `back_reservation`).
        let seed_req = RequestId::admitted();
        service
            .domain
            .install_input(seed_req, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, seed_req, None, 512).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, seed_req, 512);
        let seed_resume = service.domain.resume_state(seed_req).expect("seed resume");
        service.domain.close(seed_req).unwrap();
        let mut seed_tokens: Vec<TokenId> = (0..256)
            .map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32))
            .collect();
        let shared_tokens = seed_tokens.clone();
        seed_tokens.extend((0..256).map(|i| TokenId(((i * 11 + 5) % vocabulary) as u32)));
        let seed_gen = make_gen_with(seed_tokens);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&seed_gen),
                512,
                CachePoint::Terminal,
                std::rc::Rc::new(seed_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain prefix");
        service.domain.settle_state();

        // 2. Open the discrete VRAM pressure reserve band (`bank_hold_ceiling() < budget()`).
        //    Take committed filler up to `bank_hold_ceiling()` (without crossing it, so
        //    `CacheKind::Prefix` stays registered), then drop `total` slightly on the
        //    next device reading (modeling external VRAM / reserve tightening) so
        //    `allocated` sits cleanly inside `(bank_hold_ceiling(), budget())`.
        //    When Turn 3 opens, `open_state_at`'s `device().reserve(...)` sees
        //    `need_reclaim == 0` and `need_reserve > 0` and invokes synchronous
        //    `CacheKind::Prefix` reclaim while `from_state` is pinned on the stack.
        let ledger = fixtures::device_ledger(&service.domain);
        assert!(
            ledger.estimate().cache_of(CacheKind::Prefix) > 0,
            "precondition: retained prefix must register CacheKind::Prefix"
        );
        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));
        let est_before = ledger.estimate();
        assert!(
            est_before.bank_hold_ceiling() < est_before.budget(),
            "precondition: discrete pressure reserve must open bank_hold_ceiling < budget"
        );
        let filler_bytes = est_before
            .bank_hold_ceiling()
            .saturating_sub(est_before.allocated())
            .saturating_sub(64 * (1u64 << 20));
        assert!(filler_bytes > 0, "precondition: filler needed to approach bank_hold_ceiling");
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        let reserve_band = est_before.budget() - est_before.bank_hold_ceiling();
        let tighter_total = total.saturating_sub(reserve_band / 2 + 64 * (1u64 << 20));
        fixtures::read_device_with_pressure_reserve(
            &service.domain,
            tighter_total,
            start + Duration::from_millis(300),
        );

        let est_ready = ledger.estimate();
        assert!(
            est_ready.allocated() > est_ready.bank_hold_ceiling()
                && est_ready.allocated() < est_ready.budget(),
            "precondition: allocated ({}) must sit in (bank_hold_ceiling={}, budget={})",
            est_ready.allocated(),
            est_ready.bank_hold_ceiling(),
            est_ready.budget(),
        );
        assert!(
            est_ready.cache_of(CacheKind::Prefix) > 0,
            "precondition: prefix cache still holds backed slabs before Turn 3 open"
        );

        // 3. Admit a follow-up request sharing the 256-token prefix whose opening
        //    reservation (`rows = 3071`, past the 1-launch `request_slot`) needs
        //    fresh committed room and new state slabs, triggering synchronous
        //    `CacheKind::Prefix` reclaim inside `open_state_at`.
        let mut turn_tokens = shared_tokens;
        turn_tokens.extend((0..2816).map(|i| TokenId(((i * 5 + 1) % vocabulary) as u32)));
        let turn_gen = make_gen_with(turn_tokens);
        let (turn_id, _rx) = service
            .admit(
                turn_gen,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                1,
                0,
                None,
                None,
            )
            .expect("admit follow-up turn");
        let request = service.requests.remove(&turn_id).expect("request admitted");
        let mut record = request.record;
        let State::Between(generation, Stage::NonResident(_)) = request.state else {
            panic!("expected NonResident turn");
        };

        let residency = match service.make_resident(turn_id, &mut record, generation, &mut bindings) {
            Ok(residency) => residency,
            Err((_, err)) => panic!("make_resident failed fatally: {err:?}"),
        };
        match residency {
            Residency::Resident(generation, _) => {
                assert_eq!(
                    generation.resident_position(),
                    256,
                    "follow-up turn must resume from the matched 256-token prefix"
                );
                assert_eq!(
                    service.prefix_cache.borrow().len(),
                    1,
                    "matched prefix hit whose Rc is pinned on the stack during open_state_at must not be evicted for 0 bytes freed"
                );
            }
            Residency::Failed(_) => {
                panic!(
                    "make_resident failed instead of resuming matched prefix: {:?}",
                    record.error
                );
            }
            Residency::Waiting(_, wait) => {
                panic!("make_resident unexpectedly waited: {wait:?}");
            }
        }

        let _ = service.domain.release_state(&[turn_id]);
        drop(filler);
    }

    /// Regression for GitHub Issue #704 (comment #7944158604, Part 2a):
    /// When `open_state_at` returns `Err(DomainError::Capacity)` on the first
    /// `make_resident` attempt and enters `relieve_excluding`, `OpeningPrefixGuard`
    /// MUST stay live across the entire open + relief loop so `relieve_excluding`
    /// NEVER self-evicts the opening request's own matched prefix (even when
    /// `Prefix` is valued below `Bank` so `plan_relief_excluding` visits `Prefix`
    /// first) and instead relieves capacity from `Bank` so the retry resumes
    /// from the intact matched prefix.
    #[test]
    fn make_resident_does_not_self_evict_matched_prefix_during_relieve_excluding() {
        use magnitude_executor::memory::ledger::{CacheKind, Value};
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 8, 8);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        let make_gen_with = |tokens: Vec<TokenId>| {
            let len = tokens.len();
            let options = Options {
                max_tokens: 16,
                output_capacity: 4,
                context_limit: 4096,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(len, vec![]).unwrap(), options, None).unwrap()
        };

        // 1. Retain one 512-token prefix entry as the sole entry in `prefix_cache`.
        let seed_req = RequestId::admitted();
        service
            .domain
            .install_input(seed_req, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, seed_req, None, 512).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, seed_req, 512);
        let seed_resume = service.domain.resume_state(seed_req).expect("seed resume");
        service.domain.close(seed_req).unwrap();
        let seed_tokens: Vec<TokenId> = (0..512)
            .map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32))
            .collect();
        let seed_gen = make_gen_with(seed_tokens.clone());
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&seed_gen),
                512,
                CachePoint::Terminal,
                std::rc::Rc::new(seed_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain prefix");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));

        // 2. Price `Bank` ABOVE `Prefix` (`Prefix` stays at `Value::NONE`) so
        //    `plan_relief_excluding` visits `Prefix` FIRST before `Bank`, AND
        //    tighten the device budget right down to `held_now` (`free == 0`)
        //    without crossing `bank_hold_ceiling` during filler claim, so the
        //    first `open_state_at` for a 3072-token follow-up (needing fresh
        //    delta KV beyond the 512-token matched prefix) returns
        //    `Err(DomainError::Capacity)` and enters `relieve_excluding`.
        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_at(2, 100),
        );
        service.domain.served_round(true);
        service.domain.value_cache(None).unwrap();
        assert!(
            ledger.estimate().bank_value() > Value::NONE,
            "precondition: Bank must outrank unvalued Prefix so relief visits Prefix first"
        );
        let est_before = ledger.estimate();
        let filler_bytes = est_before
            .bank_hold_ceiling()
            .saturating_sub(est_before.allocated())
            .saturating_sub(64 * (1u64 << 20));
        assert!(filler_bytes > 0);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        let est_now = ledger.estimate();
        let tighter_total = est_now.budget().saturating_sub(est_now.free());
        fixtures::read_device_with_pressure_reserve(&service.domain, tighter_total, start + Duration::from_millis(300));
        assert_eq!(ledger.estimate().free(), 0, "precondition: zero free room forces first open_state_at into relieve_excluding");
        assert!(ledger.estimate().cache_of(CacheKind::Prefix) > 0);
        let bank_before = ledger.estimate().cache_of(CacheKind::Bank);
        assert!(bank_before > 0);

        // 3. Admit a 3072-token follow-up sharing the 512-token prefix.
        let mut turn_tokens = seed_tokens;
        turn_tokens.extend((0..2560).map(|i| TokenId(((i * 5 + 1) % vocabulary) as u32)));
        let turn_gen = make_gen_with(turn_tokens);
        let (turn_id, _rx) = service
            .admit(
                turn_gen,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                1,
                0,
                None,
                None,
            )
            .expect("admit follow-up");
        let request = service.requests.remove(&turn_id).expect("request admitted");
        let mut record = request.record;
        let State::Between(generation, Stage::NonResident(_)) = request.state else {
            panic!("expected NonResident turn");
        };

        let residency = match service.make_resident(turn_id, &mut record, generation, &mut bindings) {
            Ok(residency) => residency,
            Err((_, err)) => panic!("make_resident failed fatally: {err:?}"),
        };
        match residency {
            Residency::Resident(generation, _) => {
                assert_eq!(
                    generation.resident_position(),
                    512,
                    "Issue #704: relieve_excluding must NOT self-evict the opening request's own matched prefix"
                );
                assert_eq!(
                    service.prefix_cache.borrow().len(),
                    1,
                    "matched prefix must survive relieve_excluding intact"
                );
                assert!(
                    ledger.estimate().cache_of(CacheKind::Bank) < bank_before,
                    "relieve_excluding must fall through to Bank once protected opening prefix reports AtFloor"
                );
            }
            Residency::Failed(_) => {
                panic!("make_resident failed instead of resuming at 512: {:?}", record.error);
            }
            Residency::Waiting(_, wait) => {
                panic!("make_resident unexpectedly waited instead of resuming at 512: {wait:?}");
            }
        }

        let _ = service.domain.release_state(&[turn_id]);
        drop(filler);
    }

    /// Regression for GitHub Issue #704 (comment #7944158604, Part 2b):
    /// Resuming a large cached prefix (`position` close to `rows`) MUST NOT
    /// double-count the already-resident `0..position` KV slabs in
    /// `open_state_at`'s admission reserve: when remaining free room is smaller
    /// than the cached prefix's own KV bytes (yet large enough for the small
    /// net delta past `position`), `make_resident` must succeed directly
    /// without triggering `DomainError::Capacity`, evicting `Bank`, or
    /// disturbing `PrefixCache`.
    #[test]
    fn make_resident_resuming_large_prefix_does_not_double_count_resident_prefix_slabs() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 4096;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        let make_gen_with = |tokens: Vec<TokenId>| {
            let len = tokens.len();
            let options = Options {
                max_tokens: 16,
                output_capacity: 4,
                context_limit: 4096,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(len, vec![]).unwrap(), options, None).unwrap()
        };

        // 1. Retain a large 2560-token prefix spanning multiple state slabs.
        let seed_req = RequestId::admitted();
        service
            .domain
            .install_input(seed_req, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, seed_req, None, 2560).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, seed_req, 2560);
        let seed_resume = service.domain.resume_state(seed_req).expect("seed resume");
        service.domain.close(seed_req).unwrap();
        let seed_tokens: Vec<TokenId> = (0..2560)
            .map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32))
            .collect();
        let seed_gen = make_gen_with(seed_tokens.clone());
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&seed_gen),
                2560,
                CachePoint::Terminal,
                std::rc::Rc::new(seed_resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain large prefix");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));

        let prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(prefix_bytes > 0, "precondition: large prefix held as CacheKind::Prefix");
        // Size committed filler inside `bank_hold_ceiling` (without disturbing
        // `Prefix`), then tighten `total` so remaining `free` covers the small
        // delta + lookahead past 2560 (`prefix_bytes / 2`) while staying
        // STRICTLY LESS than `prefix_bytes`. With no Bank cache to shrink and
        // `OpeningPrefixGuard` protecting the matched prefix, double-counting
        // `0..2560` would fail `make_resident` with `DomainError::Capacity`!
        let est_before = ledger.estimate();
        let filler_bytes = est_before
            .bank_hold_ceiling()
            .saturating_sub(est_before.allocated())
            .saturating_sub(64 * (1u64 << 20));
        assert!(filler_bytes > 0);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        let leave_free = (prefix_bytes / 2).max(1);
        let est_now = ledger.estimate();
        let tighter_total = est_now
            .budget()
            .saturating_sub(est_now.free())
            .saturating_add(leave_free);
        fixtures::read_device_with_pressure_reserve(&service.domain, tighter_total, start + Duration::from_millis(300));
        let free_before = ledger.estimate().free();
        assert!(
            free_before < prefix_bytes,
            "precondition: free ({free_before}) must be strictly smaller than resident prefix_bytes ({prefix_bytes})"
        );
        assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 0);

        // 2. Open a 2600-token follow-up sharing the full 2560-token prefix.
        let mut turn_tokens = seed_tokens;
        turn_tokens.extend((0..40).map(|i| TokenId(((i * 5 + 1) % vocabulary) as u32)));
        let turn_gen = make_gen_with(turn_tokens);
        let (turn_id, _rx) = service
            .admit(
                turn_gen,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                1,
                0,
                None,
                None,
            )
            .expect("admit follow-up");
        let request = service.requests.remove(&turn_id).expect("request admitted");
        let mut record = request.record;
        let State::Between(generation, Stage::NonResident(_)) = request.state else {
            panic!("expected NonResident turn");
        };

        let residency = match service.make_resident(turn_id, &mut record, generation, &mut bindings) {
            Ok(residency) => residency,
            Err((_, err)) => panic!("make_resident failed fatally: {err:?}"),
        };
        match residency {
            Residency::Resident(generation, _) => {
                assert_eq!(
                    generation.resident_position(),
                    2560,
                    "follow-up must resume from matched 2560-token prefix"
                );
                assert_eq!(
                    service.prefix_cache.borrow().len(),
                    1,
                    "matched prefix must stay cached"
                );
            }
            Residency::Failed(_) => {
                panic!("make_resident failed instead of resuming at 2560: {:?}", record.error);
            }
            Residency::Waiting(_, wait) => {
                panic!("make_resident unexpectedly waited instead of resuming at 2560: {wait:?}");
            }
        }

        let _ = service.domain.release_state(&[turn_id]);
        drop(filler);
    }

    /// Build a small banked CPU owner for mid-submit capacity-refusal tests.
    #[inline(never)]
    fn mid_submit_capacity_owner() -> (Owner<magnitude_executor::fixtures::TestFamily>, usize) {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(64, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 8, 8);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        (owner, vocabulary)
    }

    /// QA Bug C regression test (recovery):
    /// When `submit_group` returns `SubmitFailure::Refused(DomainError::Capacity(_), bindings)`
    /// (for example a mid-submit Vulkan `ARGUMENT_CHUNK_BYTES` `AllocationCapacity`
    /// refusal), `Owner::advance` must relieve cache/bank slots and retry
    /// submission cleanly into `Pipeline::InFlight`.
    #[test]
    fn mid_submit_capacity_refusal_relieves_bank_and_recovers() {
        let (mut owner, vocabulary) = mid_submit_capacity_owner();
        // Use a 128-token prompt with `prefill = 64` so the first chunk is a
        // pure prefill chunk (no output logits required by `TestFamily`).
        let (req1, _rx1) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let bank_before = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 8);
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((1, 262_144, 200_000))));
        let (owner, _) = owner.run(1).expect("mid-submit capacity refusal must not be fatal");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(
            matches!(owner.pipeline, Pipeline::InFlight(..)),
            "mid-submit capacity refusal must relieve and retry into Pipeline::InFlight"
        );
        assert_eq!(
            fixtures::CAPACITY_ATTEMPTS.with(|c| c.get()),
            2,
            "must attempt twice (1 refused + 1 retried success)"
        );
        let bank_after = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "mid-submit capacity refusal must shrink CacheKind::Bank synchronously ({bank_before} -> {bank_after})"
        );
        assert!(owner.snapshot(req1).is_some(), "retried request stays alive");
        assert!(!owner.service.unloaded, "model must not unload on capacity refusal");
    }

    /// Regression for #568: repeated mid-submit byte refusals (such as 256 MiB
    /// Vulkan `granule_block` or host-staging refusals under a multi-GiB WDDM
    /// budget drop) must escalate the reclaim ask (`1x -> 2x -> 4x -> 8x -> 16x`)
    /// so cache relief clears multi-chunk deficits within `MAX_SUBMIT_CAPACITY_RETRIES`.
    #[test]
    fn mid_submit_repeated_capacity_refusal_escalates_relief_and_recovers() {
        use magnitude_executor::CapacityError;
        const MIB: u64 = 1 << 20;
        let block_unit = 64 * MIB;
        // Large byte refusal: exact on retry 0, then 2x..16x.
        let base = CapacityError::new(ResourceKind::DeviceMemory, 256 * MIB, 0);
        assert_eq!(escalated_submit_capacity(&base, 0, block_unit).lacks(), 256 * MIB);
        assert_eq!(escalated_submit_capacity(&base, 1, block_unit).lacks(), 512 * MIB);
        assert_eq!(escalated_submit_capacity(&base, 2, block_unit).lacks(), 1024 * MIB);
        assert_eq!(escalated_submit_capacity(&base, 3, block_unit).lacks(), 2048 * MIB);
        assert_eq!(escalated_submit_capacity(&base, 4, block_unit).lacks(), 4096 * MIB);
        // Small byte refusal (e.g. 99,712 B / 262,144 B argument chunk): exact on retry 0,
        // then floored to `block_unit.max(64 MiB) << retry` on retry >= 1.
        let small = CapacityError::new(ResourceKind::DeviceMemory, 262_144, 162_432);
        assert_eq!(escalated_submit_capacity(&small, 0, block_unit).lacks(), 99_712);
        assert_eq!(escalated_submit_capacity(&small, 1, block_unit).lacks(), 128 * MIB);
        assert_eq!(escalated_submit_capacity(&small, 2, block_unit).lacks(), 256 * MIB);
        assert_eq!(escalated_submit_capacity(&small, 3, block_unit).lacks(), 512 * MIB);
        assert_eq!(escalated_submit_capacity(&small, 4, block_unit).lacks(), 1024 * MIB);
        // Larger store block_unit (128 MiB) raises the escalation floor.
        assert_eq!(escalated_submit_capacity(&small, 1, 128 * MIB).lacks(), 256 * MIB);
        // Unsized byte refusals (`vkQueueSubmit2` / command-buffer OOM) escalate on ALL retries >= 0.
        for kind in [ResourceKind::DeviceMemory, ResourceKind::HostStaging] {
            let unspecified = CapacityError::unspecified(kind);
            assert_eq!(escalated_submit_capacity(&unspecified, 0, block_unit).lacks(), 64 * MIB);
            assert_eq!(escalated_submit_capacity(&unspecified, 1, block_unit).lacks(), 128 * MIB);
            assert_eq!(escalated_submit_capacity(&unspecified, 2, block_unit).lacks(), 256 * MIB);
            assert_eq!(escalated_submit_capacity(&unspecified, 3, block_unit).lacks(), 512 * MIB);
            assert_eq!(escalated_submit_capacity(&unspecified, 4, block_unit).lacks(), 1024 * MIB);
        }
        // Non-byte refusals stay unscaled even when unspecified.
        let rows = CapacityError::new(ResourceKind::StateRows, 64, 0);
        assert_eq!(escalated_submit_capacity(&rows, 3, block_unit), rows);
        let unspecified_rows = CapacityError::unspecified(ResourceKind::StateRows);
        assert_eq!(escalated_submit_capacity(&unspecified_rows, 3, block_unit), unspecified_rows);

        let (mut owner, vocabulary) = mid_submit_capacity_owner();
        let (req, _rx) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let bank_before = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 8);
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        // Refuse twice with a small byte deficit so retry 0 reclaims 1x and
        // retry 1 escalates to 2x before attempt 3 succeeds.
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((2, 262_144, 200_000))));
        let (owner, _) = owner.run(1).expect("escalating mid-submit refusal must recover cleanly");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(
            matches!(owner.pipeline, Pipeline::InFlight(..)),
            "escalated relief must recover into Pipeline::InFlight"
        );
        assert_eq!(
            fixtures::CAPACITY_ATTEMPTS.with(|c| c.get()),
            3,
            "must attempt 3 times (2 refused + 1 retried success)"
        );
        let bank_after = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "escalated mid-submit refusal must shrink CacheKind::Bank ({bank_before} -> {bank_after})"
        );
        assert!(owner.snapshot(req).is_some(), "recovered request stays alive");
    }

    /// QA Bug C regression test (bounded failure):
    /// Persistent mid-submit `AllocationCapacity` refusals must stop within
    /// `MAX_SUBMIT_CAPACITY_RETRIES`, refuse the request non-fatally with
    /// `RequestError::Capacity`, and leave the model loaded.
    #[test]
    fn mid_submit_persistent_capacity_refusal_retries_bounded_and_fails_cleanly() {
        let (mut owner, vocabulary) = mid_submit_capacity_owner();
        let (req2, mut rx2) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((100, 262_144, 200_000))));
        let (owner, _) = owner.run(5).expect("persistent mid-submit capacity refusal must be non-fatal");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        let attempts = fixtures::CAPACITY_ATTEMPTS.with(|c| c.get());
        assert!(
            (2..=MAX_SUBMIT_CAPACITY_RETRIES + 1).contains(&attempts),
            "persistent mid-submit refusal must retry boundedly (2..={}), got {attempts} attempts",
            MAX_SUBMIT_CAPACITY_RETRIES + 1
        );
        assert!(!owner.service.unloaded, "persistent capacity refusal must never unload the model");
        assert!(owner.snapshot(req2).is_none(), "persistently refused request retired cleanly");
        let pub_msg = rx2.poll_next(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        assert!(
            matches!(
                pub_msg,
                std::task::Poll::Ready(Some(Publication::Failed(RequestError::Capacity(_))))
            ),
            "persistently refused request must fail with RequestError::Capacity, got {pub_msg:?}"
        );
    }

    /// Regression for #516: an unsized mid-submit driver refusal (`required == 0,
    /// available == 0`, as emitted by Vulkan `vkQueueSubmit2` OOM / Metal command
    /// buffer OOM) must NOT produce a 0-byte no-op relief plan that kills the
    /// request immediately; it must reclaim cache and retry cleanly.
    #[test]
    fn mid_submit_unsized_zero_byte_driver_refusal_relieves_cache_and_recovers() {
        let (mut owner, vocabulary) = mid_submit_capacity_owner();
        let (req1, _rx1) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let bank_before = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 8);
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((1, 0, 0))));
        let (owner, _) = owner.run(1).expect("unsized mid-submit refusal must not be fatal");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(
            matches!(owner.pipeline, Pipeline::InFlight(..)),
            "unsized mid-submit refusal must relieve cache and retry into Pipeline::InFlight"
        );
        assert_eq!(
            fixtures::CAPACITY_ATTEMPTS.with(|c| c.get()),
            2,
            "must attempt twice (1 unsized refusal + 1 retried success)"
        );
        let bank_after = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "unsized mid-submit refusal must shrink CacheKind::Bank synchronously ({bank_before} -> {bank_after})"
        );
        assert!(owner.snapshot(req1).is_some(), "retried request stays alive");
    }

    /// Regression for #691: when `submit_group` refuses with a byte capacity
    /// shortfall while holding a wide multi-place `GroupClass` (`places > 1`),
    /// `Service::advance` must step down to `max_group_places = Some(1)` and
    /// release the wide `IdleClass` immediately so retries never livelock
    /// re-allocating `places > 1` and consuming their own relief.
    #[test]
    fn mid_submit_wide_group_class_steps_down_to_one_place_on_capacity_refusal() {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(64, 4, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 8, 8);
        assert!(
            domain.prompt_group_places().get() > 1,
            "fixture must open wide multi-place prompt groups"
        );
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        let (req, _rx) = owner
            .admit(
                // 320 tokens = 5 chunks of 64 so a 4-place chain covers pure prefill chunks
                // without pulling the final logits-demanding chunk into TestFamily.
                make_gen_for(vocabulary, 320, 4),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let bank_before = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert_eq!(bank_before, 8);
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        // Refuse twice: attempt 1 holds wide `places > 1` and steps down to 1 place;
        // attempt 2 holds `places == 1` and shrinks bank without re-widening;
        // attempt 3 submits cleanly at `places == 1`.
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((2, 262_144, 0))));
        let (owner, _) = owner
            .run(1)
            .expect("mid-submit refusal on wide group class must step down and recover");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(
            matches!(owner.pipeline, Pipeline::InFlight(..)),
            "step-down + relief must recover into Pipeline::InFlight"
        );
        assert_eq!(
            fixtures::CAPACITY_ATTEMPTS.with(|c| c.get()),
            3,
            "must attempt 3 times (wide step-down + 1-place bank relief + retry success)"
        );
        assert_eq!(
            owner.service.domain.group_places().get(),
            1,
            "retry after wide mid-submit capacity refusal must stay capped at 1 place"
        );
        let bank_after = owner.service.domain.expert_residency().unwrap().unwrap().slots;
        assert!(
            bank_after < bank_before,
            "second refusal at places=1 must relieve bank cleanly ({bank_before} -> {bank_after})"
        );
        assert!(owner.snapshot(req).is_some(), "recovered request stays alive");
    }

    /// Regression for #516: when a multi-request concurrent group hits a
    /// mid-submit capacity refusal after cache is exhausted, `Owner::advance`
    /// must split the group rather than failing every peer together; if a
    /// smaller single-request batch fits, both peers survive and run cleanly.
    #[test]
    fn mid_submit_concurrent_group_capacity_refusal_splits_instead_of_killing_all_peers() {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let limits_dom = magnitude_executor::ResourceLimits {
            max_launch_rows: 128,
            max_prefill_rows: 128,
            max_launch_slots: 4,
            max_selected_rows: 4,
            ..fixtures::limits(64, 1, false)
        };
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            limits_dom,
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        // No reclaimable bank cache above floor (`slots == floor == 1`) so cache
        // relief is immediately exhausted and splitting must kick in.
        let (domain, bindings) = fixtures::banked_of(base, backend, 1, 1);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::new(4).unwrap(),
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        let (req1, mut rx1) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (req2, mut rx2) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        // Refuse ONLY the combined 2-request group once (simulating an unsized
        // driver OOM on the combined batch), then allow the split single-request
        // submission to succeed.
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((1, 0, 0))));
        let (owner, _) = owner.run(1).expect("concurrent mid-submit refusal must not be fatal");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(
            matches!(owner.pipeline, Pipeline::InFlight(..)),
            "splitting a 2-request group after mid-submit refusal must submit the leading peer"
        );
        assert!(owner.snapshot(req1).is_some(), "req1 must survive split");
        assert!(owner.snapshot(req2).is_some(), "req2 must survive split");
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(
            !matches!(rx1.poll_next(&mut cx), std::task::Poll::Ready(Some(Publication::Failed(_)))),
            "req1 must not fail"
        );
        assert!(
            !matches!(rx2.poll_next(&mut cx), std::task::Poll::Ready(Some(Publication::Failed(_)))),
            "req2 must not fail"
        );
    }

    /// Regression for #516: when two concurrent requests BOTH hit persistent
    /// mid-submit capacity refusals after cache is exhausted, `Owner::advance`
    /// must split and park cleanly without deadlocking (`check_no_unwakeable_wait`)
    /// and without leaving either request stuck; once one retires and advances
    /// the epoch, the parked peer wakes and either progresses or fails cleanly.
    #[test]
    fn mid_submit_persistent_concurrent_refusal_never_deadlocks_and_terminates_cleanly() {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 512;
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let limits_dom = magnitude_executor::ResourceLimits {
            max_launch_rows: 128,
            max_prefill_rows: 128,
            max_launch_slots: 4,
            max_selected_rows: 4,
            ..fixtures::limits(64, 1, false)
        };
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            limits_dom,
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 1, 1);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::new(4).unwrap(),
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(NoWakes)).unwrap();
        let (req1, mut rx1) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (req2, mut rx2) = owner
            .admit(make_gen_for(vocabulary, 128, 4), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        fixtures::CAPACITY_ATTEMPTS.with(|c| c.set(0));
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(Some((100, 0, 0))));
        let (owner, _) = owner
            .run(10)
            .expect("persistent concurrent mid-submit refusal must be non-fatal and deadlock-free");
        fixtures::CAPACITY_REFUSALS.with(|c| c.set(None));
        assert!(!owner.service.unloaded, "model must stay loaded");
        assert!(owner.snapshot(req1).is_none(), "req1 must retire cleanly");
        assert!(owner.snapshot(req2).is_none(), "req2 must retire cleanly");
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        for (name, rx) in [("req1", &mut rx1), ("req2", &mut rx2)] {
            let pub_msg = rx.poll_next(&mut cx);
            match pub_msg {
                std::task::Poll::Ready(Some(Publication::Failed(err @ RequestError::Capacity(_)))) => {
                    let text = err.to_string();
                    assert!(!text.contains("0 bytes"), "{name} must never format 0 bytes: {text}");
                }
                other => panic!("{name} expected clean Capacity failure, got {other:?}"),
            }
        }
    }

    #[inline(never)]
    fn setup_parked_full_budget_owner() -> (Box<Owner<fixtures::TestFamily>>, usize) {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 2048;
        let vocabulary = definition.decoder.vocabulary as usize;
        let domain_limits = magnitude_executor::ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 4,
            max_selected_rows: 4,
            max_drafting_slots: 4,
            ..fixtures::limits(512, 1, false)
        };
        let (domain, bindings) = fixtures::fixture_of(
            definition,
            domain_limits,
            None,
            false,
            magnitude_executor::platform::DeviceRequest::Automatic,
        );
        let service_limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 4,
            ..limits()
        };
        let owner = Box::new(Owner::new(domain, bindings, service_limits, Arc::new(NoWakes)).unwrap());
        (owner, vocabulary)
    }

    #[inline(never)]
    fn run_owner_to(
        owner: Box<Owner<fixtures::TestFamily>>,
        at_ns: u64,
        context: &str,
    ) -> Box<Owner<fixtures::TestFamily>> {
        let (owner, _) = (*owner)
            .run(at_ns)
            .unwrap_or_else(|e| panic!("{context} failed: {e}"));
        Box::new(owner)
    }

    #[inline(never)]
    fn run_parked_full_budget_case(peer_chunk_rows: usize) {
        let (mut owner, vocabulary) = setup_parked_full_budget_owner();
        let make_gen = |prompt_len: usize| {
            let prompt: Vec<TokenId> = (0..prompt_len)
                .map(|i| TokenId((i % vocabulary) as u32))
                .collect();
            let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
            Generation::new_with_method(
                prompt,
                layout,
                Options {
                    max_tokens: 1,
                    output_capacity: 4,
                    context_limit: 2048,
                    vocabulary,
                    stop_tokens: BTreeSet::new(),
                    suppressed_tokens: BTreeSet::new(),
                    sampling: Sampling::Greedy,
                    shaping: Shaping {
                        temperature: 0.0,
                        ..Default::default()
                    },
                    seed: 1,
                    forced_quantum: 0,
                    method: MethodChoice::Plain,
                    end_of_generation: EndOfGeneration::Stop,
                    reasoning_budget: None,
                },
                None,
                Arc::new(magnitude_generation::Plain),
            )
            .unwrap()
        };
        // Use 1024-token prompts so both chunks are pure non-closing prefill
        // chunks (no output logits required by `TestFamily`). Admit `peer`
        // first so it is selected ahead of `parked`.
        let (peer, mut peer_rx) = owner
            .admit(make_gen(1024), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let (parked, mut parked_rx) = owner
            .admit(make_gen(1024), PreparedModelInput::continuation_only(), PrefixRetention::Transient, 4, 0)
            .unwrap();
        let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("idle owner") };
        let service = &mut owner.service;
        assert_eq!(residency(service, bindings, peer), Some(true));
        assert_eq!(residency(service, bindings, parked), Some(true));
        // Mark both requests as active mid-prefill (`service_ns = 1`), matching
        // two concurrent prefill streams: Round 1 picks `peer` (id=1) first,
        // returning `parked` (512 > remaining); after Round 1, `peer` has more
        // service time than `parked`, so Round 2 picks `parked` first and runs
        // its 512-row chunk cleanly.
        service.requests.get_mut(&peer).unwrap().record.service_ns = 1;
        service.requests.get_mut(&parked).unwrap().record.service_ns = 1;
        // For `peer_chunk_rows == 1`, pre-compose a 1-row prompt-boundary
        // chunk for `peer` so `1 + 512 = 513` is tested; for `256`, leave
        // `peer` Ready so `Service::select` gives it `512 / 2 = 256` rows
        // (`256 + 512 = 768`).
        if peer_chunk_rows == 1 {
            let Request { record, state: State::Between(generation, Stage::Ready) } =
                service.requests.remove(&peer).unwrap()
            else {
                panic!("resident peer request");
            };
            let Ok(RoundStart::Target(round)) = generation.start_round(peer, 1, FrontGrant::UpTo(0)) else {
                panic!("1-row prefill round");
            };
            let work = lower_round(&round, peer, round.generation().resident_position(), None).unwrap();
            assert_eq!(work.row_count(), 1);
            service.requests.insert(
                peer,
                Request {
                    record,
                    state: State::Parked(round, Work::new(vec![work]).unwrap(), None),
                },
            );
        }
        let Request { record, state: State::Between(generation, Stage::Ready) } =
            service.requests.remove(&parked).unwrap()
        else {
            panic!("resident parked request");
        };
        let Ok(RoundStart::Target(round)) = generation.start_round(parked, 512, FrontGrant::UpTo(0)) else {
            panic!("512-row prefill round");
        };
        let work = lower_round(&round, parked, round.generation().resident_position(), None).unwrap();
        assert_eq!(work.row_count(), 512);
        service.requests.insert(
            parked,
            Request {
                record,
                state: State::Parked(round, Work::new(vec![work]).unwrap(), None),
            },
        );

        // Round 1 runs `peer` alone (returning `parked` so launch stays <= 512);
        // Round 2 runs `parked`'s 512-row chunk cleanly without `RowsTooLarge`.
        let owner = run_owner_to(owner, 10, &format!("peer_chunk_rows={peer_chunk_rows} round 1"));
        assert!(
            matches!(owner.service.requests.get(&parked).map(|r| &r.state), Some(State::Parked(..))),
            "peer_chunk_rows={peer_chunk_rows}: parked 512-row forward must wait during round 1"
        );
        let owner = run_owner_to(owner, 20, &format!("peer_chunk_rows={peer_chunk_rows} round 2"));
        let owner = run_owner_to(owner, 30, &format!("peer_chunk_rows={peer_chunk_rows} round 3"));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for (name, rx) in [("peer", &mut peer_rx), ("parked", &mut parked_rx)] {
            if let std::task::Poll::Ready(Some(Publication::Failed(err))) = rx.poll_next(&mut cx) {
                panic!("peer_chunk_rows={peer_chunk_rows} {name} failed: {err}");
            }
        }
        assert!(
            owner.snapshot(peer).unwrap().resident_position >= peer_chunk_rows,
            "peer_chunk_rows={peer_chunk_rows}: peer must advance"
        );
        assert!(
            owner.snapshot(parked).unwrap().resident_position >= 512,
            "peer_chunk_rows={peer_chunk_rows}: parked 512-row forward must complete in next round"
        );
    }

    /// Regression test for Issue #497: a parked full-budget (512-row) `Forward`
    /// behind a 1-row (`1 + 512 = 513`) or 256-row (`256 + 512 = 768`) peer
    /// must wait for the next round instead of joining the non-empty launch and
    /// failing `LaunchClass::covering` with `RowsTooLarge`.
    #[test]
    fn parked_full_budget_forward_waits_for_next_round_instead_of_exceeding_launch_rows() {
        for peer_chunk_rows in [1usize, 256usize] {
            run_parked_full_budget_case(peer_chunk_rows);
        }
    }

    #[inline(never)]
    fn setup_tight_prefill_owner(per_row: u64) -> (Box<Owner<fixtures::TestFamily>>, usize) {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 1024;
        let vocabulary = definition.decoder.vocabulary as usize;
        let (domain, bindings) = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            fixtures::cpu_device(),
            1,
        );
        let service_limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Box::new(Owner::new(domain, bindings, service_limits, Arc::new(NoWakes)).unwrap());
        assert_eq!(owner.service.scheduler.limits().prefill_tokens(), 512);
        owner
            .service
            .domain
            .with_family_mut(|f| f.prefill_arena_bytes_per_row = per_row);
        (owner, vocabulary)
    }

    /// Issue #556 (Root Cause #6, proactive): when a long prompt's KV cache
    /// leaves less device headroom than the full `prefill_tokens()` elastic
    /// `prefill_arena` requires, `Service::select` steps down prefill chunk
    /// rows to a fitting sealed bucket instead of refusing the request.
    #[test]
    fn prefill_steps_down_chunk_rows_when_elastic_arena_exceeds_device_headroom() {
        // 256 KiB/row -> 512 rows = 128 MiB, 64 rows = 16 MiB, <= VERIFY_ROWS = 0.
        let per_row: u64 = 256 * 1024;
        let keep_free: u64 = 24 * 1024 * 1024;
        let (mut owner, vocabulary) = setup_tight_prefill_owner(per_row);

        let ledger = fixtures::device_ledger(&owner.service.domain);
        let take = ledger.estimate().free().saturating_sub(keep_free);
        let _hold = ledger
            .change(|keeping| {
                ledger.claim_units(
                    &keeping.claims(),
                    magnitude_executor::memory::ledger::CommittedKind::Scratch,
                    std::num::NonZeroU64::MIN,
                    take,
                )
            })
            .0;
        assert!(
            ledger.estimate().free() < 512 * per_row,
            "precondition: full 512-row prefill arena must exceed device free room"
        );

        let prompt_len = 300usize;
        let (id, mut rx) = owner
            .admit(
                make_gen_for(vocabulary, prompt_len, 2),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                prompt_len,
                0,
            )
            .unwrap();

        let owner = run_owner_to(owner, 10, "stepped-down prefill round 1 submit");
        let owner = run_owner_to(owner, 20, "stepped-down prefill round 1 finish");
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        if let std::task::Poll::Ready(Some(Publication::Failed(err))) = rx.poll_next(&mut cx) {
            panic!("tight-headroom prefill must step down chunk rows, not fail with {err}");
        }
        assert_eq!(
            owner.snapshot(id).unwrap().resident_position,
            64,
            "first tight-headroom prefill round must step down from 512 to 64 rows"
        );
        let owner = run_owner_to(owner, 30, "stepped-down prefill round 2 finish");
        if let std::task::Poll::Ready(Some(Publication::Failed(err))) = rx.poll_next(&mut cx) {
            panic!("second tight-headroom prefill round must not fail with {err}");
        }
        assert_eq!(
            owner.snapshot(id).unwrap().resident_position,
            128,
            "two tight-headroom prefill rounds must advance 64 + 64 = 128 rows"
        );
    }

    /// Issue #556 (Root Cause #6, reactive): even when a wider prefill chunk
    /// was already composed (e.g. parked or optimistic proactive estimate),
    /// `Service::provision` returns `Provisioned::ShrinkPrefill` on device
    /// memory refusal and executes the shrunk chunk cleanly without failing.
    #[test]
    fn prefill_provision_shrinks_oversized_chunk_when_elastic_arena_exceeds_device_headroom() {
        let per_row: u64 = 256 * 1024;
        let keep_free: u64 = 24 * 1024 * 1024;
        let prompt_len = 300usize;
        let (mut owner, vocabulary) = setup_tight_prefill_owner(per_row);
        let (id2, mut rx2) = owner
            .admit(
                make_gen_for(vocabulary, prompt_len, 2),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                prompt_len,
                0,
            )
            .unwrap();
        {
            let Pipeline::Idle(bindings) = &mut owner.pipeline else { panic!("idle owner") };
            assert_eq!(residency(&mut owner.service, bindings, id2), Some(true));
        }
        let Request { record, state: State::Between(generation, Stage::Ready) } =
            owner.service.requests.remove(&id2).unwrap()
        else {
            panic!("resident request ready");
        };
        let Ok(RoundStart::Target(round)) = generation.start_round(id2, 160, FrontGrant::UpTo(0)) else {
            panic!("160-row prefill round");
        };
        let work = lower_round(&round, id2, round.generation().resident_position(), None).unwrap();
        assert_eq!(work.row_count(), 160);
        owner.service.requests.insert(
            id2,
            Request {
                record,
                state: State::Parked(round, Work::new(vec![work]).unwrap(), None),
            },
        );
        let ledger2 = fixtures::device_ledger(&owner.service.domain);
        let take2 = ledger2.estimate().free().saturating_sub(keep_free);
        let _hold2 = ledger2
            .change(|keeping| {
                ledger2.claim_units(
                    &keeping.claims(),
                    magnitude_executor::memory::ledger::CommittedKind::Scratch,
                    std::num::NonZeroU64::MIN,
                    take2,
                )
            })
            .0;
        let owner = run_owner_to(owner, 10, "reactive ShrinkPrefill submit");
        let owner = run_owner_to(owner, 20, "reactive ShrinkPrefill finish");
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        if let std::task::Poll::Ready(Some(Publication::Failed(err))) = rx2.poll_next(&mut cx) {
            panic!("reactive ShrinkPrefill must step down oversized prefill chunk, not fail with {err}");
        }
        assert_eq!(
            owner.snapshot(id2).unwrap().resident_position,
            64,
            "reactive ShrinkPrefill must step 160-row parked chunk down to 64 rows"
        );
    }

    /// Regression test for #660: when an in-flight shadow memory reading sets
    /// `admission_waits = true` (disarming the worker timer because
    /// `ran(in_flight = true)` returned `Reread::Settled`), and the flight
    /// completes within `STEADY_MEMORY_READ_INTERVAL` so the boundary skips
    /// re-reading, an incoming Request 3 parked on `admission_waits` MUST
    /// re-arm a timed `Reread::Stands` wake instead of returning
    /// `Reread::Unread` into a disarmed worker (which hung Request 3 forever).
    #[test]
    fn issue_660_inflight_admission_wait_rearms_reread_on_idle_transition() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();

        // Reproduce the exact post-Request-2 state from #660:
        // - shadow read during `InFlight` saw FloorShort -> `admission_waits = true`,
        //   `last_read_at = now`, `last_read_holdings = current`.
        // - `ran(in_flight = true, false)` cleared `worker_rereading = false`.
        // - Request 2 finished < 250ms later, leaving `reading = Active`.
        owner.service.memory.admission_waits = true;
        owner.service.memory.reading = ReadingState::Active;
        owner.service.memory.worker_rereading = false;
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        owner.service.memory.last_read_holdings =
            Some(owner.service.domain.byte_holdings_generation());

        // Request 3 arrives < 250ms later.
        let (req3, _rx3) = owner
            .admit(
                fresh(vocabulary),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let (mut owner, ran) = owner.run(0).expect("owner run succeeds");
        assert!(
            !ran.in_flight,
            "Request 3 waits while admission_waits stands"
        );
        assert!(
            matches!(ran.reread, Reread::Stands { .. }),
            "idle owner with admission_waits=true and disarmed worker MUST arm Reread::Stands, got {:?}",
            ran.reread
        );
        assert!(owner.service.memory.worker_rereading);
        assert!(owner.service.requests.contains_key(&req3));

        // When the armed reread timer fires, `observe_memory` clears
        // `admission_waits` and Request 3 immediately makes progress.
        owner.reread();
        assert!(!owner.service.memory.worker_rereading);
        let (owner, ran2) = owner.run(1).expect("owner run after reread succeeds");
        assert!(
            !owner.service.memory.admission_waits,
            "reread must clear admission_waits once shortage is gone"
        );
        assert!(
            ran2.in_flight || !owner.service.requests.contains_key(&req3),
            "Request 3 must launch or complete after reread clears admission_waits"
        );
    }

    #[inline(never)]
    fn run_boxed_owner(
        owner: Box<Owner<fixtures::TestFamily>>,
        at_ns: u64,
        context: &str,
    ) -> (Box<Owner<fixtures::TestFamily>>, Ran) {
        let (owner, ran) = (*owner)
            .run(at_ns)
            .unwrap_or_else(|e| panic!("{context} failed: {e}"));
        (Box::new(owner), ran)
    }

    /// Regression for #698 (Bug C — transient recovery):
    /// A solo request parked on `WaitsOn::Memory` under `admission_waits` must
    /// wait cleanly through a transient 2 s pressure blip (with its reread timer
    /// bounded to `<= ACTIVE_MAX_REREAD`) and launch transparently once a reread
    /// clears `admission_waits`.
    #[test]
    fn issue_698_transient_admission_wait_recovers_before_solo_timeout() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Box::new(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());

        owner.service.memory.admission_waits = true;
        owner.service.memory.reading = ReadingState::Active;
        owner.service.memory.worker_rereading = false;
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        owner.service.memory.last_read_holdings =
            Some(owner.service.domain.byte_holdings_generation());

        let (req, mut rx) = owner
            .admit(
                fresh(vocabulary),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let (mut owner, ran0) = run_boxed_owner(owner, 0, "initial run");
        assert!(!ran0.in_flight, "request waits while admission_waits stands");
        assert_eq!(
            owner.snapshot(req).expect("request present").status,
            Status::MemoryBlocked
        );
        assert_eq!(
            owner.service.requests[&req].record.solo_memory_wait_since,
            Some(0)
        );
        assert!(
            matches!(
                ran0.reread,
                Reread::Stands { ceiling: Some(ceiling), .. } if ceiling <= ACTIVE_MAX_REREAD
            ),
            "solo memory waiter must bound reread ceiling to <= ACTIVE_MAX_REREAD, got {:?}",
            ran0.reread
        );

        // At +2 s (well below SOLO_MEMORY_WAIT_TIMEOUT), request remains parked.
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        let (mut owner, ran1) = run_boxed_owner(owner, 2_000_000_000, "run at +2s");
        assert!(!ran1.in_flight);
        assert_eq!(
            owner.snapshot(req).expect("request still present at +2s").status,
            Status::MemoryBlocked
        );

        // Transient pressure clears at +2.5 s -> request recovers and runs cleanly.
        owner.reread();
        let (owner, ran2) = run_boxed_owner(owner, 2_500_000_000, "run after recovery");
        assert!(!owner.service.memory.admission_waits);
        assert!(
            ran2.in_flight || !owner.service.requests.contains_key(&req),
            "request must launch or complete once admission_waits clears"
        );
        let pub_msg = rx.poll_next(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        assert!(
            !matches!(pub_msg, std::task::Poll::Ready(Some(Publication::Failed(_)))),
            "recovered request must not fail, got {pub_msg:?}"
        );
    }

    /// Regression for #698 (Bug C — bounded timeout refusal):
    /// A solo request parked on `WaitsOn::Memory` under persistent
    /// `admission_waits` with no other progressing request must NOT hang
    /// silently forever: once `SOLO_MEMORY_WAIT_TIMEOUT` elapses, it fails
    /// cleanly with retryable `RequestError::Capacity` (HTTP 503
    /// `insufficient_memory`) while leaving the model loaded.
    #[test]
    fn issue_698_persistent_solo_admission_wait_times_out_with_retryable_capacity_error() {
        let (domain, bindings) = fixtures::fixture(None);
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Box::new(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());

        owner.service.memory.admission_waits = true;
        owner.service.memory.reading = ReadingState::Active;
        owner.service.memory.worker_rereading = false;
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        owner.service.memory.last_read_holdings =
            Some(owner.service.domain.byte_holdings_generation());

        let (req, mut rx) = owner
            .admit(
                fresh(vocabulary),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let (mut owner, _) = run_boxed_owner(owner, 0, "initial run");
        assert_eq!(
            owner.snapshot(req).expect("request waiting at t=0").status,
            Status::MemoryBlocked
        );

        // Just before the 10 s deadline (+9 s): still waiting.
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        let (mut owner, _) = run_boxed_owner(owner, 9_000_000_000, "run at +9s");
        assert_eq!(
            owner.snapshot(req).expect("request still waiting at +9s").status,
            Status::MemoryBlocked
        );

        // At the 10 s deadline with persistent `admission_waits`: fails cleanly
        // with retryable `RequestError::Capacity` and retires without unloading.
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap();
        owner.service.memory.last_read_at = Some(std::time::Instant::now());
        let (owner, ran_timeout) = run_boxed_owner(owner, timeout_ns, "timeout run");
        assert!(!ran_timeout.unload && !owner.service.unloaded, "timeout must not unload the model");
        assert!(owner.snapshot(req).is_none(), "timed-out request must be retired cleanly");
        let pub_msg = rx.poll_next(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        assert!(
            matches!(
                pub_msg,
                std::task::Poll::Ready(Some(Publication::Failed(RequestError::Capacity(
                    ServiceCapacityError {
                        resource: CapacityResource::Execution(ResourceKind::RequestState),
                        required: 0,
                        available: 0,
                    }
                ))))
            ),
            "persistent solo memory wait timeout must fail with retryable RequestState capacity error, got {pub_msg:?}"
        );
    }

    /// Regression for GitHub Issue #982 (Bug B):
    /// When `MemoryHost::unload()` fires while a flight is `Pipeline::InFlight`:
    /// 1. `Service::drive` must immediately terminalize `round.members` with
    ///    `RequestError::ModelUnloaded { cause: ModelUnloadCause::MemoryPressure }`
    ///    so their `PublicationSender`s fail immediately (never hanging
    ///    `Session::progress()` during `Draining` or on `DRAIN_TIMEOUT`).
    /// 2. `Service::unloaded` must stay latched `true` (never cleared back to
    ///    `false`), so when the in-flight GPU work later finishes during
    ///    `Draining`, `reconcile` aborts the outcomes, finishes the round,
    ///    retires the request, and returns `in_flight: false` without ever
    ///    launching another flight.
    #[inline(never)]
    fn issue_982_spawn_in_flight(
        control: fixtures::PendingControl,
    ) -> (
        Box<Owner<fixtures::TestFamily>>,
        RequestId,
        crate::publication::PublicationReceiver,
    ) {
        let (domain, bindings) = fixtures::fixture(Some(control));
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let mut owner = Box::new(Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap());

        let (req, rx) = owner
            .admit(
                fresh(vocabulary),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let (owner, ran0) = (*owner).run(1).expect("initial submit succeeds");
        assert!(ran0.in_flight && !ran0.unload);
        assert!(matches!(owner.pipeline, Pipeline::InFlight(..)));
        (Box::new(owner), req, rx)
    }

    #[inline(never)]
    fn issue_982_step_owner(
        owner: Box<Owner<fixtures::TestFamily>>,
        now: u64,
    ) -> (Box<Owner<fixtures::TestFamily>>, Ran) {
        let (owner, ran) = (*owner).run(now).expect("owner.run succeeds");
        (Box::new(owner), ran)
    }

    #[test]
    fn issue_982_in_flight_memory_pressure_unload_terminalizes_round_members_immediately() {
        let control = fixtures::PendingControl::default();
        let (mut owner, req, mut rx) = issue_982_spawn_in_flight(control.clone());

        // Simulate `MemoryHost::unload()` firing while the flight is in-flight
        // (its `self.terminalize_all(..., None)` skips `round.members`!).
        owner.service.unload();
        assert!(owner.service.unloaded);

        // Next `owner.run` while the GPU flight is STILL pending must:
        // - terminalize `round.members` immediately,
        // - keep `owner.service.unloaded` latched `true`, and
        // - report `Ran { in_flight: true, unload: true, .. }`.
        let (owner, ran1) = issue_982_step_owner(owner, 2);
        assert!(ran1.in_flight, "flight is still pending on device");
        assert!(ran1.unload, "must signal unload=true to ExecutionOwner");
        assert!(owner.service.unloaded, "unloaded latch must stay true across drain");

        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let first = rx.poll_next(&mut cx);
        assert!(
            matches!(
                first,
                std::task::Poll::Ready(Some(Publication::Failed(RequestError::ModelUnloaded {
                    cause: ModelUnloadCause::MemoryPressure,
                })))
            ),
            "in-flight member's receiver must fail immediately with ModelUnloaded(MemoryPressure), got {first:?}"
        );
        assert!(
            matches!(rx.poll_next(&mut cx), std::task::Poll::Ready(None)),
            "in-flight member's publication stream must close immediately (no leaked PublicationSender)"
        );

        // Once the in-flight GPU work finishes during `Draining`, the next
        // `owner.run` reconciles/aborts cleanly to `Pipeline::Idle` without
        // launching another flight or clearing `unloaded`.
        control.resolve(Ok(()));
        let (owner, ran2) = issue_982_step_owner(owner, 3);
        assert!(!ran2.in_flight, "drain must complete to Idle without launching a new flight");
        assert!(ran2.unload, "unloaded latch stays true");
        assert!(owner.service.unloaded);
        assert!(matches!(owner.pipeline, Pipeline::Idle(..)));
        assert!(owner.snapshot(req).is_none(), "drained request must be retired");
    }

    /// Sibling deadlock #2 for #660: even when `domain.memory_standing()` reads
    /// `Settled`, `standing_reread` / `ran(false, false)` MUST NOT return
    /// `Reread::Settled` while `admission_waits == true` (only a subsequent
    /// reading clears `admission_waits`).
    #[test]
    fn issue_660_settled_standing_while_admission_waits_still_arms_reread() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        owner.service.memory.admission_waits = true;
        owner.service.memory.reading = ReadingState::Active;
        owner.service.memory.worker_rereading = false;
        owner.service.reread = Reread::Settled;

        let ran = owner.service.ran(false, false).expect("ran succeeds");
        assert!(
            matches!(ran.reread, Reread::Stands { .. }),
            "Reread::Settled must be upgraded to Reread::Stands while admission_waits=true, got {:?}",
            ran.reread
        );
        assert!(owner.service.memory.worker_rereading);
    }

    /// Sibling deadlock #4 for #660: when `Owner::reread()` consumes a fired
    /// timer (`worker_rereading = false`, `reading = Owed`) and `observe_memory`
    /// defers (`Reread::Unread`, e.g. `MemoryReading::Beside`), `ran(false, false)`
    /// MUST re-arm a short retry (`Reread::Stands`) so `worker.rs` never parks
    /// permanently in `Rereading::Fired`.
    #[test]
    fn issue_660_reread_event_with_deferred_reading_rearms_short_retry() {
        let (domain, bindings) = fixtures::fixture(None);
        let mut owner = Owner::new(domain, bindings, limits(), Arc::new(NoWakes)).unwrap();
        owner.service.memory.worker_rereading = true;
        owner.reread();
        assert!(!owner.service.memory.worker_rereading);
        assert!(owner.service.memory.reading.is_owed());

        // Simulate `MemoryReading::Beside` leaving `self.reread = Reread::Unread`.
        owner.service.reread = Reread::Unread;
        let ran = owner.service.ran(false, false).expect("ran succeeds");
        assert!(
            matches!(ran.reread, Reread::Stands { ceiling: Some(_), .. }),
            "owed reading left Unread after reread() must arm short retry, got {:?}",
            ran.reread
        );
        assert!(owner.service.memory.worker_rereading);
    }

    /// Regression test for #532: `Service::plan_branches` plans chunk-aligned
    /// periodic interior checkpoints ONLY when retained states are endpoint-only
    /// (e.g. non-Plain drafter methods or recurrent/sliding-window stores), and
    /// skips them for pure causal `Plain` models that already fork arbitrarily.
    #[test]
    fn issue_532_periodic_checkpoints_planned_only_for_endpoint_only_paths() {
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 8192;
        let vocabulary = definition.decoder.vocabulary as usize;
        let (domain, bindings) = fixtures::fixture_of(
            definition,
            fixtures::limits(512, 1, false),
            None,
            false,
            magnitude_executor::platform::DeviceRequest::Automatic,
        );
        let svc_limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::with_prefix_cache_capacity(
            domain,
            bindings,
            svc_limits,
            PrefixCacheCapacity {
                max_entries: 16,
                workload_state_bytes: u64::MAX,
            },
            Arc::new(NoWakes),
        )
        .unwrap();
        assert!(
            owner.service.domain.supports_unbounded_interior_fork(),
            "tiny causal KV fixture supports unbounded interior fork"
        );

        let prompt_len = 5000usize;
        let prompt: Vec<TokenId> = (0..prompt_len).map(|i| TokenId((i % vocabulary) as u32)).collect();
        let layout = InputLayout::new(prompt_len, vec![]).unwrap();
        let coordinates = magnitude_generation::PromptCoordinates::linear(prompt_len).unwrap();

        let plain_path = PrefixPath::new(
            None,
            &prompt,
            &[],
            &layout,
            &coordinates,
            MethodChoice::Plain,
        );
        let plain_plan = owner.service.plan_branches(plain_path, prompt_len - 1, &[], None);
        assert!(
            plain_plan.branches.is_empty(),
            "pure causal Plain prompt must not plan periodic interior checkpoints, got {:?}",
            plain_plan.branches
        );

        let dflash_path = PrefixPath::new(
            None,
            &prompt,
            &[],
            &layout,
            &coordinates,
            MethodChoice::DFlash { proposals: 4 },
        );
        let dflash_plan = owner.service.plan_branches(dflash_path, prompt_len - 1, &[], None);
        assert_eq!(
            dflash_plan.branches,
            BTreeSet::from([2048, 4096]),
            "endpoint-only DFlash prompt must plan pass-aligned periodic interior checkpoints"
        );
    }

    /// Regression test for FIX-2 (#532): periodic interior checkpoints must align
    /// to the domain's prompt-group pass width (`chunk_rows * prompt_group_places`)
    /// so streamed MoE passes (`pass=8` -> 4096, `pass=16` -> 8192) are never split,
    /// while dynamically returning to responsive `2048`-token checkpoints once an
    /// elastic bank becomes wholly resident (`all_whole_published == true`).
    #[test]
    fn issue_532_streamed_moe_pass_alignment_and_adaptive_bank_transition() {
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|b| format!("{b:?}") == "Cpu")
            .expect("CPU backend available");

        let make_owner = |chain_capacity: usize, context_limit: u64, banked: bool| {
            let mut definition = fixtures::tiny_definition();
            definition.decoder.context_limit = context_limit;
            let base = fixtures::fixture_of(
                definition,
                fixtures::limits(512, chain_capacity, false),
                None,
                false,
                magnitude_executor::platform::DeviceRequest::Backend(backend),
            );
            let (domain, bindings) = if banked {
                fixtures::banked_of(base, backend, 8, 4)
            } else {
                base
            };
            let svc_limits = ServiceLimits {
                prefill: PrefillAllowance::Explicit(512),
                decode_tokens: 16,
                decode_share: 0.5,
                locality_seconds: 1.0,
                conversations: std::num::NonZeroUsize::MIN,
            };
            Owner::with_prefix_cache_capacity(
                domain,
                bindings,
                svc_limits,
                PrefixCacheCapacity {
                    max_entries: 32,
                    workload_state_bytes: u64::MAX,
                },
                Arc::new(NoWakes),
            )
            .unwrap()
        };

        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let make_prompt = |len: usize| {
            let prompt: Vec<TokenId> = (0..len).map(|i| TokenId((i % vocabulary) as u32)).collect();
            let layout = InputLayout::new(len, vec![]).unwrap();
            let coordinates = magnitude_generation::PromptCoordinates::linear(len).unwrap();
            (prompt, layout, coordinates)
        };

        // 1. Streamed MoE pass=8 (8 * 512 = 4096): 20K prompt checkpoints at exact
        //    pass boundaries {4096, 8192, 12288, 16384}.
        let mut owner_p8 = make_owner(8, 32_768, true);
        assert_eq!(owner_p8.service.domain.prompt_group_places().get(), 8);
        let (p20k, l20k, c20k) = make_prompt(20_000);
        let path_20k = PrefixPath::new(
            None,
            &p20k,
            &[],
            &l20k,
            &c20k,
            MethodChoice::DFlash { proposals: 4 },
        );
        let plan_20k = owner_p8.service.plan_branches(path_20k, p20k.len() - 1, &[], None);
        assert_eq!(
            plan_20k.branches,
            BTreeSet::from([4096, 8192, 12288, 16384]),
            "pass=8 streamed MoE must align periodic checkpoints to 4096-token passes"
        );

        // Once the elastic bank finishes growing whole (`all_whole_published`),
        // `prompt_group_places` drops to 1 (`RunStage::Resident`) and the SAME
        // owner immediately switches to responsive 2048-token checkpoints.
        fixtures::set_bank_all_whole(&owner_p8.service.domain, true);
        assert_eq!(owner_p8.service.domain.prompt_group_places().get(), 1);
        let (p5k, l5k, c5k) = make_prompt(5000);
        let path_5k = PrefixPath::new(
            None,
            &p5k,
            &[],
            &l5k,
            &c5k,
            MethodChoice::DFlash { proposals: 4 },
        );
        let plan_whole = owner_p8.service.plan_branches(path_5k, p5k.len() - 1, &[], None);
        assert_eq!(
            plan_whole.branches,
            BTreeSet::from([2048, 4096]),
            "elastic bank grown whole must return to responsive 2048-token checkpoints"
        );

        // 2. Streamed MoE pass=16 (16 * 512 = 8192):
        //    - 6.7K prompt fits in ONE pass -> zero interior checkpoints.
        //    - 27K prompt checkpoints at exact pass boundaries {8192, 16384, 24576}.
        let mut owner_p16 = make_owner(16, 32_768, true);
        assert_eq!(owner_p16.service.domain.prompt_group_places().get(), 16);
        let (p6k7, l6k7, c6k7) = make_prompt(6700);
        let path_6k7 = PrefixPath::new(
            None,
            &p6k7,
            &[],
            &l6k7,
            &c6k7,
            MethodChoice::DFlash { proposals: 4 },
        );
        let plan_6k7 = owner_p16.service.plan_branches(path_6k7, p6k7.len() - 1, &[], None);
        assert!(
            plan_6k7.branches.is_empty(),
            "6.7K prompt under pass=16 (8192 tok) must not plan interior checkpoints, got {:?}",
            plan_6k7.branches
        );

        let (p27k, l27k, c27k) = make_prompt(27_000);
        let path_27k = PrefixPath::new(
            None,
            &p27k,
            &[],
            &l27k,
            &c27k,
            MethodChoice::DFlash { proposals: 4 },
        );
        let plan_27k = owner_p16.service.plan_branches(path_27k, p27k.len() - 1, &[], None);
        assert_eq!(
            plan_27k.branches,
            BTreeSet::from([8192, 16384, 24576]),
            "27K prompt under pass=16 must align periodic checkpoints to 8192-token passes"
        );
    }

    /// End-to-end scheduler regression test for FIX-2 (#532): on an endpoint-only
    /// (sliding-window) banked model with `pass=8` (8 * 512 = 4096 tok/pass),
    /// running a 20K-token prompt with periodic checkpoints enabled opens the
    /// EXACT same number of prompt groups as a no-checkpoint baseline (zero split
    /// passes), retains checkpoints at `{4096, 8192}`, and lets a Turn-2 edited
    /// prompt resume at `8192`.
    #[test]
    fn issue_532_periodic_checkpoints_never_split_streamed_prompt_groups_and_reuse_turn2() {
        use magnitude_family_contracts::{HistoryRows, Operator, RowProducer, TokenDomain};

        #[inline(never)]
        fn make_window_owner() -> Box<Owner<fixtures::TestFamily>> {
            let backend = fixtures::bank_backends()
                .into_iter()
                .find(|b| format!("{b:?}") == "Cpu")
                .expect("CPU backend available");
            let mut definition = fixtures::tiny_definition();
            definition.decoder.context_limit = 24_576;
            for block in &mut definition.decoder.blocks {
                for sublayer in &mut block.sublayers {
                    if let Operator::Attention(attn) = &mut sublayer.op {
                        for src in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(proj)) = &mut src.rows {
                                proj.domain = TokenDomain::Window { tokens: 256 };
                            }
                        }
                    }
                }
            }
            let base = fixtures::fixture_of(
                definition,
                fixtures::limits(512, 8, false),
                None,
                false,
                magnitude_executor::platform::DeviceRequest::Backend(backend),
            );
            let (domain, bindings) = fixtures::banked_of(base, backend, 8, 4);
            let svc_limits = ServiceLimits {
                prefill: PrefillAllowance::Explicit(512),
                decode_tokens: 16,
                decode_share: 0.5,
                locality_seconds: 1.0,
                conversations: std::num::NonZeroUsize::MIN,
            };
            Box::new(
                Owner::with_prefix_cache_capacity(
                    domain,
                    bindings,
                    svc_limits,
                    PrefixCacheCapacity {
                        max_entries: 16,
                        workload_state_bytes: u64::MAX,
                    },
                    Arc::new(NoWakes),
                )
                .unwrap(),
            )
        }

        #[inline(never)]
        fn make_gen(tokens: Vec<TokenId>, vocabulary: usize) -> Generation {
            let len = tokens.len();
            let options = Options {
                max_tokens: 1,
                output_capacity: 4,
                context_limit: 24_576,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Default::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(tokens, InputLayout::new(len, vec![]).unwrap(), options, None).unwrap()
        }

        #[inline(never)]
        fn step_owner(owner: Box<Owner<fixtures::TestFamily>>, tick: u64) -> Box<Owner<fixtures::TestFamily>> {
            let (next, _ran) = (*owner).run(tick).expect("owner run succeeds");
            Box::new(next)
        }

        #[inline(never)]
        fn drive_prefill_to(
            mut owner: Box<Owner<fixtures::TestFamily>>,
            id: RequestId,
            target_pos: usize,
        ) -> Box<Owner<fixtures::TestFamily>> {
            for tick in 0..10_000u64 {
                if owner
                    .snapshot(id)
                    .is_some_and(|s| s.resident_position >= target_pos)
                {
                    break;
                }
                owner = step_owner(owner, tick);
            }
            assert_eq!(
                owner.snapshot(id).expect("request live").resident_position,
                target_pos,
                "prefill must reach target position {target_pos}"
            );
            owner
        }

        #[inline(never)]
        fn run_baseline(prompt: &[TokenId], vocabulary: usize, stop_at: usize) -> u64 {
            let mut baseline = make_window_owner();
            assert!(!baseline.service.domain.supports_unbounded_interior_fork());
            assert_eq!(baseline.service.domain.prompt_group_places().get(), 8);
            let (base_id, _rx_base) = baseline
                .admit(
                    make_gen(prompt.to_vec(), vocabulary),
                    PreparedModelInput::continuation_only(),
                    PrefixRetention::Transient,
                    4,
                    0,
                )
                .unwrap();
            let baseline = drive_prefill_to(baseline, base_id, stop_at);
            baseline.service.domain.served_prompt_groups()
        }

        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        // 20,000 tokens at pass=8 (4096 tok/pass): driving prefill to 12,288
        // completes 3 full 4096-token passes (`0..4096`, `4096..8192`,
        // `8192..12288`) and opens the 4th (`12288..16384`) without reaching the
        // prompt's final sampling row.
        let prompt_len = 20_000usize;
        let stop_at = 12_288usize;
        let prompt1: Vec<TokenId> = (0..prompt_len)
            .map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32))
            .collect();

        let baseline_groups = run_baseline(&prompt1, vocabulary, stop_at);
        assert!(
            baseline_groups >= 3,
            "12,288 reconciled tokens at pass=8 (4096 tok) must open at least 3 prompt groups, got {baseline_groups}"
        );

        // Retained with pass-aligned periodic checkpoints: must open the EXACT
        // same number of prompt groups as the no-checkpoint baseline.
        let mut retained = make_window_owner();
        let (id1, _rx1) = retained
            .admit(
                make_gen(prompt1.clone(), vocabulary),
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                4,
                0,
            )
            .unwrap();
        assert_eq!(
            retained.service.requests[&id1]
                .record
                .prefix
                .as_ref()
                .unwrap()
                .branches,
            BTreeSet::from([4096, 8192, 12_288, 16_384]),
            "20,000-token prompt at pass=8 must plan periodic checkpoints at 4096, 8192, 12288, 16384"
        );
        let mut retained = drive_prefill_to(retained, id1, stop_at);
        let retained_groups = retained.service.domain.served_prompt_groups();
        assert_eq!(
            retained_groups, baseline_groups,
            "pass-aligned periodic checkpoints must not split streamed prompt groups (baseline={baseline_groups}, retained={retained_groups})"
        );
        retained.stop(id1);
        retained = step_owner(retained, 10_001);
        retained = step_owner(retained, 10_002);

        // Verify pass-boundary checkpoints {4096, 8192} were retained and a
        // Turn-2 prompt sharing the first 9,000 tokens resumes directly at 8192.
        let mut prompt2 = prompt1;
        for tok in &mut prompt2[9000..] {
            *tok = TokenId((tok.0 + 1) % vocabulary as u32);
        }
        let gen2 = make_gen(prompt2, vocabulary);
        assert!(
            retained
                .service
                .prefix_cache
                .borrow()
                .holds(PrefixPath::of(&gen2), 4096),
            "pass-boundary checkpoint at 4096 must be cached"
        );
        assert!(
            retained
                .service
                .prefix_cache
                .borrow()
                .holds(PrefixPath::of(&gen2), 8192),
            "pass-boundary checkpoint at 8192 must be cached"
        );
        let (id2, _rx2) = retained
            .admit(
                gen2,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                4,
                10_003,
            )
            .unwrap();
        let retained = step_owner(retained, 10_004);
        let snap2 = retained.snapshot(id2).expect("Turn 2 live");
        assert!(
            snap2.resident_position >= 8192,
            "Turn-2 edit past 8192 must resume from the pass-aligned periodic checkpoint at 8192"
        );
        assert_eq!(
            snap2.cached_tokens, 8192,
            "Turn-2 edit past 8192 must report exactly 8192 cached tokens"
        );
    }

    /// Regression for Track 2 (Root Cause 1 + 3):
    /// When a `whole` (`RunStage::Resident`) bank holds an unhit Turn-1 prefix
    /// and a memory budget drop arrives, `observe_memory` MUST re-value caches
    /// after `read_memory()` (and never rely on stale `Some(Value::NONE)`) so
    /// `follow_cache_targets()` evicts the unhit `Prefix` BEFORE dropping a
    /// single live `Experts` slot.
    #[test]
    fn observe_memory_revalues_after_read_memory_and_evicts_cold_prefix_before_resident_bank() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 131_072; // 128K context
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, false),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        // Whole resident bank (`4/4` slots).
        let (domain, bindings) = fixtures::banked_of(base, backend, 4, 4);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        // Turn 1: prefill 256 tokens, retain an unhit Terminal prefix, close Turn 1.
        let turn1 = RequestId::admitted();
        service
            .domain
            .install_input(turn1, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = service.domain.unchained(&mut bindings).expect("unchained");
        service.domain.open_state(unchained, turn1, None, 256).unwrap();
        bindings = advance_to_reservation(&mut service.domain, bindings, turn1, 256);
        let resume = service.domain.resume_state(turn1).expect("turn1 resume state");
        service.domain.close(turn1).unwrap();
        let turn1_gen = make_gen_for(vocabulary, 256, 16);
        service
            .prefix_cache
            .borrow_mut()
            .retain(
                PrefixPath::of(&turn1_gen),
                256,
                CachePoint::Terminal,
                std::rc::Rc::new(resume),
                MethodCheckpoint::Plain,
            )
            .expect("retain turn1 prefix");
        service.domain.settle_state();

        let ledger = fixtures::device_ledger(&service.domain);
        let prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(prefix_bytes > 0, "precondition: Turn-1 prefix cached");

        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));

        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_by(10, &[(1, 4), (2, 4)]),
        );
        for _ in 0..100 {
            service.domain.served_round(true);
        }

        // First valuation while healthy (plenty of room).
        let pv = service.prefix_value();
        service.domain.value_cache(pv).unwrap();
        assert!(
            ledger.estimate().prefix_yields_to_bank(),
            "whole-resident 128K bank must outvalue unhit Turn-1 prefix"
        );

        // Now push holdings past `bank_budget()` by adding committed filler
        // right up to `bank_budget() - prefix_bytes / 2` so `held_now > bank_budget()`.
        let filler_bytes = ledger
            .estimate()
            .bank_free()
            .saturating_add(prefix_bytes / 2);
        let filler = fixtures::take_committed_pageable(&service.domain, filler_bytes);
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(300));

        // Call `observe_memory` (which runs `value_cache` + `read_memory` + re-`value_cache` + `follow_cache_targets`):
        // cold Turn-1 prefix MUST be evicted while whole-resident Bank keeps all 4/4 slots.
        let observed = service.observe_memory(Some(&mut bindings), true).unwrap();
        assert!(!observed.unload);
        assert_eq!(
            service.domain.expert_residency().unwrap().unwrap().slots,
            4,
            "whole-resident ExpertBank must retain all 4/4 slots when unhit Prefix covers the over-ceiling deficit"
        );
        assert_eq!(
            ledger.estimate().cache_of(CacheKind::Prefix),
            0,
            "unhit Turn-1 Prefix must be evicted before touching live RunStage::Resident Experts"
        );
        drop(filler);
    }

    /// Regression for Track 2 + FIX-5 (`8d6466b7c`) + `#660` (`eefb42a`):
    /// Both `follow_cache_targets()` (`reclaim_over_bank_ceiling`) AND
    /// synchronous `GroupClass` `Prefix` reclaim (`admit_units` via
    /// `provision()` / `open_group()`) must:
    /// 1. Conclude any pending speculative `Queue::Successor` first so
    ///    `queue_pinned` clears and synchronous `Prefix` reclaim succeeds
    ///    instead of returning `Pending` and falling through into `Bank`;
    /// 2. Respect `OpeningPrefixGuard` (`PinnedPrefixes::opening`) so an
    ///    actively-opening prefix is never evicted while unpinned cold
    ///    prefixes reclaim cleanly;
    /// 3. Leave live `RunStage::Resident` `ExpertBank` slots untouched.
    #[test]
    fn group_class_prefix_reclaim_concludes_queued_successor_and_respects_opening_prefix_guard() {
        use magnitude_executor::memory::ledger::CacheKind;
        use std::time::{Duration, Instant};

        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 131_072; // 128K context
        let vocabulary = definition.decoder.vocabulary as usize;
        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|backend| format!("{backend:?}") == "Cpu")
            .expect("CPU backend available");
        // `chain_capacity = 1, lookahead = true` so 1-row prefills queue
        // `Queue::Successor` via `Behind::NextChunk` and >VERIFY_ROWS prefills
        // claim `GroupClass` via `admit_units`.
        let base = fixtures::fixture_with_state_block_granules(
            definition,
            fixtures::limits(512, 1, true),
            magnitude_executor::platform::DeviceRequest::Backend(backend),
            1,
        );
        let (domain, bindings) = fixtures::banked_of(base, backend, 4, 4);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity = PrefixCacheCapacity {
            max_entries: 4,
            workload_state_bytes: u64::MAX,
        };
        let owner = Owner::with_prefix_cache_capacity(domain, bindings, limits, capacity, Arc::new(NoWakes)).unwrap();
        let Owner { mut service, pipeline: Pipeline::Idle(mut bindings) } = owner else {
            panic!("idle owner");
        };

        let make_prompt_gen = |seed: u32, len: usize| {
            let tokens: Vec<TokenId> = (0..len)
                .map(|i| TokenId(((i as u32 + seed * 31) % vocabulary as u32).max(1)))
                .collect();
            let layout = InputLayout::new(tokens.len(), vec![]).unwrap();
            let options = Options {
                max_tokens: 16,
                output_capacity: 4,
                context_limit: 131_072,
                vocabulary,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Default::default() },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            let mut gen = Generation::new(tokens, layout, options, None).unwrap();
            gen.resume_at(None).unwrap();
            gen
        };
        let retain_prefix = |service: &mut Service<fixtures::TestFamily>,
                             mut bindings: StateBindings,
                             seed: u32,
                             len: usize|
         -> (Generation, u64, StateBindings) {
            let req = RequestId::admitted();
            service
                .domain
                .install_input(req, PreparedModelInput::continuation_only())
                .unwrap();
            let unchained = service.domain.unchained(&mut bindings).expect("unchained");
            service.domain.open_state(unchained, req, None, len as u64).unwrap();
            bindings = advance_to_reservation(&mut service.domain, bindings, req, len);
            let resume = service.domain.resume_state(req).expect("resume state");
            service.domain.close(req).unwrap();
            let gen = make_prompt_gen(seed, len);
            let outcome = service
                .prefix_cache
                .borrow_mut()
                .retain(
                    PrefixPath::of(&gen),
                    len,
                    CachePoint::Terminal,
                    std::rc::Rc::new(resume),
                    MethodCheckpoint::Plain,
                )
                .expect("retain prefix");
            service.domain.settle_state();
            (gen, outcome.id().expect("retained entry id"), bindings)
        };
        let prefill_step_rows = |request: RequestId, position: usize, rows: usize| Operation::Forward {
            request,
            kind: magnitude_executor::WorkKind::Prefill,
            tokens: vec![TokenId(1); rows],
            position,
            conditioning: None,
            demand: magnitude_executor::batching::Demand::NONE,
            select: Vec::new(),
            committed: rows,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let queue_successor_at = |domain: &mut magnitude_executor::ExecutorDomain<fixtures::TestFamily>,
                                  mut bindings: StateBindings,
                                  request: RequestId,
                                  pos: usize|
         -> StateBindings {
            let cur = prefill_step_rows(request, pos, 1);
            let next_step = prefill_step_rows(request, pos + 1, 1);
            domain
                .plan_prompt::<std::convert::Infallible>(None, true, true, |_| Ok(vec![next_step]))
                .unwrap();
            let reservation = domain.reserve(&mut bindings, std::slice::from_ref(&cur)).unwrap();
            let magnitude_executor::ReservedResources::Target(reservation) = reservation.into_resources() else {
                panic!("target reservation");
            };
            let flight = domain
                .submit_target(bindings, &[cur], reservation)
                .unwrap_or_else(|err| panic!("submit failed: {}", err.error()));
            let (outcomes, next_bindings) = domain.finish_target(flight).unwrap();
            for item in outcomes {
                domain.reconcile(item, PhysicalDecision::rows(1)).unwrap();
            }
            next_bindings
        };

        // Retain two distinct unhit prefixes: `cold_gen` (unpinned) and
        // `opening_gen` (actively opening, protected by `OpeningPrefixGuard`).
        let (cold_gen, _cold_id, bindings) = retain_prefix(&mut service, bindings, 1, 256);
        let (opening_gen, opening_id, mut bindings) = retain_prefix(&mut service, bindings, 2, 256);
        let ledger = fixtures::device_ledger(&service.domain);
        let two_prefix_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        assert!(two_prefix_bytes > 0, "precondition: two prefix entries cached");

        // Pin `opening_id` with `OpeningPrefixGuard` (`#660` / `eefb42a`).
        let _opening_guard = {
            let mut pinned = service.pinned_prefixes.borrow_mut();
            pinned.held.insert(opening_id);
            pinned.opening = Some(opening_id);
            OpeningPrefixGuard {
                pinned: std::rc::Rc::clone(&service.pinned_prefixes),
            }
        };

        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(100));
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(200));
        fixtures::price_growth(
            &mut service.domain,
            &mut bindings,
            fixtures::misses_by(10, &[(1, 4), (2, 4)]),
        );
        for _ in 0..100 {
            service.domain.served_round(true);
        }
        let pv = service.prefix_value();
        service.domain.value_cache(pv).unwrap();
        assert!(ledger.estimate().prefix_yields_to_bank());

        // Open a live request and queue a speculative `Queue::Successor` (pinning `queue_pinned`).
        let active_req = RequestId::admitted();
        service
            .domain
            .install_input(active_req, PreparedModelInput::continuation_only())
            .unwrap();
        {
            let unchained = service.domain.unchained(&mut bindings).expect("unchained");
            service.domain.open_state(unchained, active_req, None, 16).unwrap();
        }
        bindings = queue_successor_at(&mut service.domain, bindings, active_req, 0);

        // Part A: `observe_memory` -> `reclaim_over_bank_ceiling` with pending
        // `Queue::Successor` + `OpeningPrefixGuard`: drop external device budget
        // (via `read_device_with_pressure_reserve`, avoiding a `CommittedKind::Load`
        // claim while `Queue::Successor` is live) so `held_now` exceeds
        // `bank_hold_ceiling()` by `non_prefix_non_bank + two_prefix_bytes / 4`.
        // Must conclude successor, evict unpinned `cold_gen`, SPARE `opening_gen`,
        // and keep all 4/4 bank slots!
        let est_before_part_a = ledger.estimate();
        let non_prefix_non_bank_a = est_before_part_a
            .cache()
            .saturating_sub(est_before_part_a.cache_of(CacheKind::Bank))
            .saturating_sub(est_before_part_a.cache_of(CacheKind::Prefix));
        let target_over_a = non_prefix_non_bank_a.saturating_add(two_prefix_bytes / 4);
        let mut cur_total = total;
        for step in 0..8u64 {
            let est = ledger.estimate();
            let held = est.budget().saturating_sub(est.free());
            let ceil = est.bank_hold_ceiling();
            let over = held.saturating_sub(ceil);
            if over >= target_over_a && over <= target_over_a.saturating_add(two_prefix_bytes / 4) {
                break;
            }
            if over < target_over_a {
                cur_total = cur_total.saturating_sub(
                    ceil.saturating_sub(held).saturating_add(target_over_a - over),
                );
            } else {
                cur_total = cur_total.saturating_add(over - target_over_a);
            }
            fixtures::read_device_with_pressure_reserve(
                &service.domain,
                cur_total,
                start + Duration::from_millis(300 + step * 10),
            );
        }
        assert_eq!(
            service.domain.expert_residency().unwrap().unwrap().slots,
            4,
            "precondition Part A: whole-resident ExpertBank has 4/4 slots before observe_memory"
        );
        let observed = service.observe_memory(Some(&mut bindings), true).unwrap();
        assert!(!observed.unload);
        assert!(
            !service.prefix_cache.borrow().holds(PrefixPath::of(&cold_gen), 256),
            "reclaim_over_bank_ceiling must conclude Queue::Successor and evict unpinned cold Prefix"
        );
        assert!(
            service.prefix_cache.borrow().holds(PrefixPath::of(&opening_gen), 256),
            "OpeningPrefixGuard must spare actively-opening Prefix during reclaim_over_bank_ceiling"
        );
        assert_eq!(
            service.domain.expert_residency().unwrap().unwrap().slots,
            4,
            "live RunStage::Resident ExpertBank must keep all 4/4 slots"
        );
        fixtures::read_device_with_pressure_reserve(&service.domain, total, start + Duration::from_millis(500));

        // Part B: Synchronous `GroupClass` `Prefix` reclaim (`admit_units`)
        // alongside a pending `Queue::Successor` + `OpeningPrefixGuard`:
        let opening_bytes = ledger.estimate().cache_of(CacheKind::Prefix);
        let (cold_gen2, _cold_id2, mut bindings) = retain_prefix(&mut service, bindings, 3, 1024);
        let cold_gen2_bytes = ledger
            .estimate()
            .cache_of(CacheKind::Prefix)
            .saturating_sub(opening_bytes);
        assert!(cold_gen2_bytes > 0, "precondition: cold_gen2 cached");
        let pv = service.prefix_value();
        service.domain.value_cache(pv).unwrap();
        assert!(ledger.estimate().prefix_yields_to_bank());

        // Open a prefill request whose mandatory 1-place `GroupClass` arena
        // (`cold_gen2_bytes / 2` plus base `group_demand(1)`) exceeds
        // `bank_free` (`<= cold_gen2_bytes / 4`) so `admit_units` must reclaim
        // `cold_gen2`, while `bank_free + cold_gen2_bytes` covers the full
        // group demand without touching `ExpertBank`.
        let prefill_req = RequestId::admitted();
        service
            .domain
            .install_input(prefill_req, PreparedModelInput::continuation_only())
            .unwrap();
        {
            let unchained = service.domain.unchained(&mut bindings).expect("unchained");
            service.domain.open_state(unchained, prefill_req, None, 64).unwrap();
        }
        // Drain any non-prefix/non-bank caches (`Spare`/`GraphSlots`/`Table`)
        // so `GroupClass` `admit_units` must reclaim `cold_gen2` directly from
        // `CacheKind::Prefix` (rather than reusing a warm `IdleClass`).
        ledger.reclaim_kinds(
            u64::MAX,
            magnitude_executor::memory::ledger::ReliefBoundary::Idle,
            |ck| !matches!(ck, CacheKind::Bank | CacheKind::Prefix),
        );
        // Queue a live `Queue::Successor` on `active_req` right before
        // `provision()` -> `open_group()` -> `admit_units`!
        bindings = queue_successor_at(&mut service.domain, bindings, active_req, 1);

        let arena_bytes = cold_gen2_bytes / 2;
        let target_bank_free = cold_gen2_bytes / 4;
        service
            .domain
            .with_family_mut(|f| f.prefill_arena_bytes = arena_bytes);
        let mut tight_total = total;
        for step in 0..8u64 {
            let est = ledger.estimate();
            let bank_free = est.bank_free();
            if bank_free <= target_bank_free {
                break;
            }
            tight_total = tight_total.saturating_sub(bank_free.saturating_sub(target_bank_free));
            fixtures::read_device_with_pressure_reserve(
                &service.domain,
                tight_total,
                start + Duration::from_millis(600 + step * 10),
            );
        }
        assert_eq!(
            service.domain.expert_residency().unwrap().unwrap().slots,
            4,
            "precondition Part B: whole-resident ExpertBank has 4/4 slots before provision"
        );
        let _ = service
            .domain
            .provision(&mut bindings, &[prefill_step_rows(prefill_req, 0, 32)], None);

        assert!(
            !service.prefix_cache.borrow().holds(PrefixPath::of(&cold_gen2), 1024),
            "GroupClass admit_units must conclude Queue::Successor and evict unpinned cold Prefix before Bank"
        );
        assert!(
            service.prefix_cache.borrow().holds(PrefixPath::of(&opening_gen), 256),
            "OpeningPrefixGuard must spare actively-opening Prefix during GroupClass admit_units reclaim"
        );
        assert_eq!(
            service.domain.expert_residency().unwrap().unwrap().slots,
            4,
            "live RunStage::Resident ExpertBank must stay at 4/4 slots after GroupClass Prefix reclaim"
        );
        drop(_opening_guard);
        let _ = service.domain.close(prefill_req);
        let _ = service.domain.close(active_req);
    }

    /// Regression for Track 2 + FIX-2 (`09e8a0b4d`, `#532`):
    /// On a partial streamed MoE (`!whole`, e.g. `180B` / `DeepSeek`), sitting
    /// at or slightly above `bank_hold_ceiling()` MUST NOT suppress `#532`
    /// pass-aligned periodic interior checkpoints in `plan_branches()`.
    #[test]
    fn streamed_moe_preserves_issue_532_periodic_checkpoints_when_over_bank_ceiling() {
        use std::time::{Duration, Instant};

        let backend = fixtures::bank_backends()
            .into_iter()
            .find(|b| format!("{b:?}") == "Cpu")
            .expect("CPU backend available");
        use magnitude_family_contracts::{HistoryRows, Operator, RowProducer, TokenDomain};
        let mut definition = fixtures::tiny_definition();
        definition.decoder.context_limit = 65_536;
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let Operator::Attention(attn) = &mut sublayer.op {
                    for src in &mut attn.history {
                        if let HistoryRows::Own(RowProducer::Projected(proj)) = &mut src.rows {
                            proj.domain = TokenDomain::Window { tokens: 256 };
                        }
                    }
                }
            }
        }
        let base = fixtures::fixture_of(
            definition.clone(),
            fixtures::limits(512, 8, false),
            None,
            false,
            magnitude_executor::platform::DeviceRequest::Backend(backend),
        );
        // Partial streamed bank (`4/8` slots, `!whole`).
        let (domain, bindings) = fixtures::banked_of(base, backend, 8, 4);
        let limits = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::with_prefix_cache_capacity(
            domain,
            bindings,
            limits,
            PrefixCacheCapacity {
                max_entries: 8,
                workload_state_bytes: u64::MAX,
            },
            Arc::new(NoWakes),
        )
        .unwrap();

        let total = 8 * (1u64 << 30);
        let start = Instant::now();
        fixtures::read_device_with_pressure_reserve(
            &owner.service.domain,
            total,
            start + Duration::from_millis(100),
        );
        fixtures::read_device_with_pressure_reserve(
            &owner.service.domain,
            total,
            start + Duration::from_millis(200),
        );
        let ledger = fixtures::device_ledger(&owner.service.domain);
        // Push `held_now` above `bank_hold_ceiling()` on this partial streamed bank.
        let filler = fixtures::take_committed_pageable(
            &owner.service.domain,
            ledger.estimate().bank_free().saturating_add(1 << 20),
        );
        fixtures::read_device_with_pressure_reserve(
            &owner.service.domain,
            total,
            start + Duration::from_millis(300),
        );
        assert!(
            !owner.service.domain.resident_bank_exceeds_headroom(),
            "partial streamed MoE (!whole) must never report resident_bank_exceeds_headroom"
        );

        let vocabulary = definition.decoder.vocabulary as usize;
        let prompt: Vec<TokenId> = (0..20_000usize)
            .map(|i| TokenId(((i * 7 + 3) % vocabulary) as u32))
            .collect();
        let layout = InputLayout::new(prompt.len(), vec![]).unwrap();
        let options = Options {
            max_tokens: 16,
            output_capacity: 4,
            context_limit: 65_536,
            vocabulary,
            stop_tokens: BTreeSet::new(),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: Shaping { temperature: 0.0, ..Default::default() },
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Plain,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };
        let gen = Generation::new(prompt, layout, options, None).unwrap();
        let (id, _rx) = owner
            .admit(
                gen,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Retain {
                    cache_points: Vec::new(),
                    user_branch: None,
                    partition: None,
                },
                4,
                0,
            )
            .unwrap();
        assert_eq!(
            owner.service.requests[&id]
                .record
                .prefix
                .as_ref()
                .unwrap()
                .branches,
            BTreeSet::from([4096, 8192, 12_288, 16_384]),
            "streamed MoE over bank_hold_ceiling must still plan pass-aligned #532 periodic checkpoints"
        );
        drop(filler);
    }
}

#[cfg(test)]
mod front_rows_tests {
    use super::*;
    use magnitude_executor::{FeatureReader, FeatureRef, FeatureRows, FeatureSpan, Guess, GuessKind, ResourceDomainId};
    use magnitude_generation::{RoundStart, StartedRound, TokenId};

    struct NoFeatures;
    impl FeatureReader for NoFeatures {
        fn read(&mut self, _: &FeatureSpan) -> Result<FeatureRows, String> {
            panic!("a front-decoding head reads no feature on the host")
        }
    }

    /// The features a chained step returns, which the head entered on the
    /// device behind it: none is read.
    fn features() -> FeatureRef {
        FeatureRef::logical(ResourceDomainId::new("front-rows").unwrap(), 2, 4).unwrap()
    }

    /// An MTP generation on a load that fronts of request `id` decoding
    /// within `context_limit` tokens: its prompt closed, its first token
    /// selected and no guess standing.
    fn decoding(id: RequestId, context_limit: usize) -> Generation {
        let options = magnitude_generation::Options {
            context_limit,
            output_capacity: 32,
            ..super::termination_tests::options(32, magnitude_generation::MethodChoice::Mtp { proposals: 2 })
        };
        let layout = magnitude_generation::InputLayout::new(2, vec![]).unwrap();
        let method = Arc::new(magnitude_generation::Mtp::new("fixture", 2).unwrap().fronting().unwrap());
        let mut generation = Generation::new_with_method(vec![TokenId(1), TokenId(2)], layout, options, None, method).unwrap();
        generation.resume_at(None).unwrap();
        commit(id, started(id, generation, 4, FrontGrant::UpTo(0)), &[TokenId(3)], Vec::new())
    }

    fn started(id: RequestId, generation: Generation, allowance: usize, grant: FrontGrant) -> StartedRound {
        match generation.start_round(id, allowance, grant) {
            Ok(RoundStart::Target(round)) => round,
            _ => panic!("expected a target round"),
        }
    }

    /// `round` committed with `samples`, its exact row's selection, and
    /// `chain`, the head launch behind it's.
    fn commit(id: RequestId, round: StartedRound, samples: &[TokenId], chain: Vec<Guess>) -> Generation {
        let transition = round.prepare_round_transition(id, samples, chain, Some(features()), &mut NoFeatures).unwrap();
        round.commit(transition).0
    }

    fn guess(token: u32, kind: GuessKind) -> Guess {
        Guess { token: TokenId(token), kind }
    }

    /// [`decoding`], then a first pass, of no guess, selecting 4, behind
    /// which the head guessed 5: its next pass pairs on that guess, where
    /// its rows fit the context.
    fn guessing(id: RequestId, context_limit: usize) -> Generation {
        let first = started(id, decoding(id, context_limit), 4, FrontGrant::UpTo(1));
        assert_eq!(first.round_forward().tokens, [TokenId(3)], "a first pass holds no guess");
        commit(id, first, &[TokenId(4)], vec![guess(5, GuessKind::Head)])
    }

    /// The domain's grant up to `depth` of a pass the host builds, with
    /// every launch paying: as many of the requests that could front, first
    /// first, as 8 rows hold beside every exact row.
    fn granted(requests: &[RequestId], fronted: &[RequestId], depth: usize) -> Result<FrontPass, ()> {
        let count = magnitude_executor::fronted_requests(magnitude_executor::CHAINED_ROWS, requests.len(), depth).min(fronted.len());
        Ok(FrontPass::Built { form: BuiltForm::Front, depths: fronted[..count].iter().map(|&id| (id, depth)).collect() })
    }

    /// The domain's grant up to depth 1 ([`granted`]).
    fn pairs(requests: &[RequestId], fronted: &[RequestId]) -> Result<FrontPass, ()> {
        granted(requests, fronted, 1)
    }

    /// A request's record, its prefix uncached and no stream attached.
    pub(super) fn record() -> Record {
        Record {
            waiting_since: 0, solo_memory_wait_since: None, service_ns: 0, clock: RequestClock::Waiting, error: None, preemption_debt: 0,
            prefix: None,
            mongrel_kv: None,
            allow_mongrel_prefix_reuse: false,
            retirement: PublicationQueue::bounded(1, |_| {}).unwrap().1.retirement(),
            publication: None,
        }
    }

    /// Reserve `selected`, with `records`, as a launch of `rows` rows that
    /// may pair does, in selection order: each within the rows no round
    /// reserved before it holds. The rounds reserved; any other request is
    /// turned back.
    fn reserve_with(selected: Vec<(RequestId, Generation, Record)>, rows: usize) -> (Vec<(RequestId, ReservedRound)>, BTreeMap<RequestId, Request>) {
        let mut epoch = AvailabilityEpoch::default();
        let (mut reserved, mut returned) = (Vec::new(), BTreeMap::new());
        for (id, generation, record) in selected {
            match ReservedRound::reserve(record, generation, rows - reserved.len(), 1, &mut epoch) {
                Reservation::Round(round) => reserved.push((id, round)),
                Reservation::Returned(request) => {
                    returned.insert(id, request);
                }
                Reservation::Composed(..) => panic!("a ready request reserves a round"),
            }
        }
        (reserved, returned)
    }

    /// [`reserve_with`] `selected`, each with its own [`record`], every one
    /// reserved.
    fn reserve(selected: Vec<(RequestId, Generation)>, rows: usize) -> Vec<(RequestId, ReservedRound)> {
        let (reserved, returned) = reserve_with(selected.into_iter().map(|(id, generation)| (id, generation, record())).collect(), rows);
        assert!(returned.is_empty(), "every request reserves its round");
        reserved
    }

    /// [`FrontRows::of`] the `reserved` rounds within a budget of `rows`
    /// rows, `counted` taking what its pricing was asked.
    fn fronts_counted(reserved: &[(RequestId, ReservedRound)], rows: usize, counted: &mut Option<(usize, usize)>) -> FrontRows {
        FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), rows, |requests, fronted| {
            *counted = Some((requests.len(), fronted.len()));
            pairs(requests, fronted)
        })
        .unwrap()
    }

    /// [`FrontRows::of`] the `reserved` rounds within a budget of `rows` rows.
    fn fronts_within(reserved: &[(RequestId, ReservedRound)], rows: usize) -> FrontRows {
        fronts_counted(reserved, rows, &mut None)
    }

    /// Whether `fronts` grants no request a guessed row.
    fn grants_none(fronts: &FrontRows) -> bool {
        matches!(fronts, FrontRows::Built { granted, .. } if granted.is_empty())
    }

    /// A launch's committed generations, and each request's rows and
    /// whether it ran a front row ([`launch`]).
    type Launched = (Vec<(RequestId, Generation)>, BTreeMap<RequestId, (usize, bool)>);

    /// One launch of the `reserved` rounds, `fronts` its front rows, built
    /// as the scheduler builds it ([`Launch::build`]), each chaining
    /// its forward, and committed with its guess right: a pass that ran a
    /// front row keeps a chained guess, and one that ran none gets the
    /// head's. The requests that ran a front row, and the rows each took.
    fn launch(reserved: Vec<(RequestId, ReservedRound)>, fronts: &FrontRows) -> Launched {
        let mut built = Launch::new(usize::MAX);
        let mut returned = BTreeMap::new();
        built.build(reserved, fronts, &mut returned, |_, _| {}).unwrap();
        assert!(returned.is_empty(), "every reserved round is built");
        let after = |token: TokenId| TokenId(token.0 + 1);
        let mut ran = BTreeMap::new();
        let mut outcomes = BTreeMap::new();
        for operation in &built.operations {
            let Operation::Forward { request, tokens, front, .. } = operation else {
                panic!("a decode round is a forward");
            };
            assert!(operation.chain().is_some(), "every forward of the launch chains");
            let front = !front.is_empty();
            // A pair's exact row selects its guess, and the head's chain
            // continues it; one row selects the token after its own.
            let outcome = match (tokens.as_slice(), front) {
                (&[_, guess], true) => (guess, vec![Guess { token: after(guess), kind: GuessKind::Chained }]),
                (&[pending], _) => (after(pending), vec![Guess { token: after(after(pending)), kind: GuessKind::Head }]),
                other => panic!("a decode round of {other:?}"),
            };
            ran.insert(*request, (operation.row_count(), front));
            outcomes.insert(*request, outcome);
        }
        assert_eq!(built.rows, ran.values().map(|&(rows, _)| rows).sum::<usize>());
        let next = built
            .members
            .into_iter()
            .map(|(id, member)| {
                let Membership::Started(round) = member.state else {
                    panic!("a decode round starts");
                };
                let (sample, chain) = outcomes.remove(&id).unwrap();
                (id, commit(id, round, &[sample], chain))
            })
            .collect();
        (next, ran)
    }

    /// `requests` requests from 1, decoding with guesses standing.
    fn guessing_all(requests: u64) -> Vec<(RequestId, Generation)> {
        (1..=requests).map(|id| (RequestId(id), guessing(RequestId(id), 32))).collect()
    }

    /// N requests decoding with guesses standing in a launch pairing
    /// min(N, 8 - N) of them: those pair, two rows each, and the rest decode
    /// one row, each held to it although allowed more, so the launch holds
    /// the rows its pairing counted.
    #[test]
    fn requests_pair_only_as_their_launch_counted() {
        for requests in [2u64, 4, 5, 7] {
            let reserved = reserve(guessing_all(requests), 64);
            let fronts = fronts_within(&reserved, 64);
            let (_, ran) = launch(reserved, &fronts);
            let left = magnitude_executor::fronted_requests(magnitude_executor::CHAINED_ROWS, requests as usize, 1);
            let paired = ran.values().filter(|&&(rows, front)| (rows, front) == (2, true)).count();
            let rows = ran.values().map(|&(rows, _)| rows).sum::<usize>();
            assert_eq!((paired, rows), (left, requests as usize + left), "{requests} requests: {ran:?}");
        }
    }

    /// N = 5 to 7 requests, selected in a rotating order over several
    /// launches from decode's start: the same min(N, 8 - N) requests hold
    /// front rows in every launch, the lowest first as none had a guess,
    /// and from the second launch on each continues its chain of guesses
    /// before the others' head guesses; none of them loses its front row to
    /// another request selected before it.
    #[test]
    fn requests_keep_their_front_rows_across_launches() {
        for requests in 5u64..=7 {
            let left = magnitude_executor::fronted_requests(magnitude_executor::CHAINED_ROWS, requests as usize, 1);
            let mut generations = (1..=requests).map(|id| (RequestId(id), decoding(RequestId(id), 32))).collect::<BTreeMap<_, _>>();
            for turn in 0..4 {
                let mut order = generations.keys().copied().collect::<Vec<_>>();
                let rotation = turn % order.len();
                order.rotate_left(rotation);
                let selected = order.iter().map(|id| (*id, generations.remove(id).unwrap())).collect::<Vec<_>>();
                let reserved = reserve(selected, 64);
                let fronts = fronts_within(&reserved, 64);
                assert_eq!(grants_none(&fronts), turn == 0, "only the first launch holds no guess");
                let (next, ran) = launch(reserved, &fronts);
                generations.extend(next);
                if turn == 0 {
                    continue;
                }
                let fronted = ran.iter().filter(|(_, &(_, front))| front).map(|(id, _)| id.0).collect::<Vec<_>>();
                assert_eq!(fronted, (1..=left as u64).collect::<Vec<_>>(), "{requests} requests, launch {turn}: {ran:?}");
                assert!(fronted.iter().all(|&id| ran[&RequestId(id)].0 == 2), "{requests} requests, launch {turn}: every front row pairs: {ran:?}");
            }
        }
    }

    /// A request whose two-row pass would not fit its context, so it would
    /// decode in one row, is counted as no pair: its launch is priced for
    /// the others alone, and it is granted no front row.
    #[test]
    fn a_request_falling_back_to_one_row_counts_as_no_pair() {
        let short = guessing(RequestId(3), 4);
        assert_eq!(short.front_guess(), None, "its pair's two rows pass its context");
        let selected = vec![(RequestId(1), guessing(RequestId(1), 32)), (RequestId(2), guessing(RequestId(2), 32)), (RequestId(3), short)];
        let reserved = reserve(selected, 64);
        let mut counted = None;
        let fronts = fronts_counted(&reserved, 64, &mut counted);
        assert_eq!(counted, Some((3, 2)), "three requests, two of which could pair");
        let (_, ran) = launch(reserved, &fronts);
        assert_eq!(ran[&RequestId(3)], (1, false));
        assert_eq!((ran[&RequestId(1)], ran[&RequestId(2)]), ((2, true), (2, true)));
    }

    /// A request its launch turns back, its publication full, is neither
    /// priced nor granted a front row: the launch is priced for the requests
    /// it reserved, and builds each pair it priced. Priced before the
    /// reservation turned it back, the launch would have counted three
    /// requests and granted it a pair it never builds.
    #[test]
    fn a_request_turned_back_is_neither_priced_nor_granted_a_front_row() {
        let (sender, _receiver) = PublicationQueue::bounded(1, |_| {}).unwrap();
        let _held = sender.reserve_outputs(1).unwrap();
        let full = Record { publication: Some(ActivePublication::new(sender, 4)), ..record() };
        let selected = vec![
            (RequestId(1), guessing(RequestId(1), 32), record()),
            (RequestId(2), guessing(RequestId(2), 32), full),
            (RequestId(3), guessing(RequestId(3), 32), record()),
        ];
        let (reserved, returned) = reserve_with(selected, 64);
        assert!(matches!(returned[&RequestId(2)].state, State::Between(_, Stage::AwaitingCredit)), "its publication is full");
        assert_eq!(returned.len(), 1);
        let mut counted = None;
        let fronts = fronts_counted(&reserved, 64, &mut counted);
        assert_eq!(counted, Some((2, 2)), "the two requests reserved, both of which could pair");
        let (_, ran) = launch(reserved, &fronts);
        assert_eq!(ran, BTreeMap::from([(RequestId(1), (2, true)), (RequestId(3), (2, true))]));
    }

    /// A request whose receiver is closed is turned back by its reservation
    /// too, so it is neither priced nor granted a front row.
    #[test]
    fn a_request_with_a_closed_receiver_is_neither_priced_nor_granted_a_front_row() {
        let (sender, receiver) = PublicationQueue::bounded(1, |_| {}).unwrap();
        drop(receiver);
        let closed = Record { publication: Some(ActivePublication::new(sender, 4)), ..record() };
        let selected = vec![
            (RequestId(1), guessing(RequestId(1), 32), record()),
            (RequestId(2), guessing(RequestId(2), 32), closed),
            (RequestId(3), guessing(RequestId(3), 32), record()),
        ];
        let (reserved, _) = reserve_with(selected, 64);
        let mut counted = None;
        let fronts = fronts_counted(&reserved, 64, &mut counted);
        assert_eq!(counted, Some((2, 2)), "the two requests reserved, both of which could pair");
        let (_, ran) = launch(reserved, &fronts);
        assert_eq!(ran, BTreeMap::from([(RequestId(1), (2, true)), (RequestId(3), (2, true))]));
    }

    /// A decode row budget short of a row a request and a front row a pair
    /// pairs only as many as it holds past a row a request, and each of
    /// them pairs: no pair is granted that falls back to one row. A budget
    /// of a row a request pairs none.
    #[test]
    fn a_short_decode_budget_pairs_only_what_it_holds() {
        assert!(grants_none(&fronts_within(&reserve(guessing_all(4), 4), 4)), "a row a request leaves no front row room");
        let reserved = reserve(guessing_all(4), 5);
        let fronts = fronts_within(&reserved, 5);
        let (_, ran) = launch(reserved, &fronts);
        let fronted = ran.iter().filter(|(_, &(_, front))| front).map(|(id, &taken)| (id.0, taken)).collect::<Vec<_>>();
        assert_eq!(fronted, [(1, (2, true))], "{ran:?}");
        assert_eq!(ran.values().map(|&(rows, _)| rows).sum::<usize>(), 5);
    }

    /// A request whose chain of guesses runs keeps its front row before a
    /// lower request that holds none: with room for one pair, the higher
    /// request holding a guess is granted it, and pairs.
    #[test]
    fn a_standing_guess_is_granted_before_a_lower_request() {
        let reserved = reserve(vec![(RequestId(1), decoding(RequestId(1), 32)), (RequestId(2), guessing(RequestId(2), 32))], 3);
        let fronts = fronts_within(&reserved, 3);
        let (_, ran) = launch(reserved, &fronts);
        assert_eq!((ran[&RequestId(1)], ran[&RequestId(2)]), ((1, false), (2, true)), "{ran:?}");
    }

    /// A request granted the regime's depth runs as many front rows as its
    /// chain holds within the budget, and a budget short of the depth
    /// grants as deep as it holds: one sequence of a chain of two runs
    /// three rows up to a depth of 7, and is granted 6 of a budget of 7.
    #[test]
    fn a_granted_depth_runs_the_chains_rows_within_the_budget() {
        let id = RequestId(1);
        let round = started(id, decoding(id, 32), 4, FrontGrant::UpTo(0));
        let generation = commit(id, round, &[TokenId(4)], vec![guess(5, GuessKind::Chained), guess(6, GuessKind::Head)]);
        let deep = |requests: &[RequestId], fronted: &[RequestId]| granted(requests, fronted, 7);
        let reserved = reserve(vec![(id, generation)], 8);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 8, deep).unwrap();
        assert_eq!(fronts.grant(id), (FrontGrant::UpTo(7), 8));
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let rows = built.operations.iter().map(|operation| (operation.row_count(), operation.front_rows())).collect::<Vec<_>>();
        assert_eq!(rows, [(3, 2)], "its chain's two front rows");
        assert!(grants_none(&FrontRows::of([(id, None::<GuessKind>)].into_iter(), 7, deep).unwrap()), "no chain, no grant");
        let short = reserve(vec![(id, guessing(id, 32))], 8);
        let short = FrontRows::of(short.iter().map(|(id, round)| (*id, round.front_guess())), 7, deep).unwrap();
        assert_eq!(short.grant(id), (FrontGrant::UpTo(6), 7), "a budget short of the depth");
    }

    /// A launch of the requests of the pass queued behind the last one
    /// builds that pass's depths exactly, each request its own
    /// (`ExecutorDomain::front_pass`): one queued shallower than its chain runs
    /// no deeper, one queued deeper runs idle rows past its chain, one
    /// queued with no front row runs one row, whatever its chain, and one
    /// holding no guess runs its queued depth all idle, so the launch claims
    /// the queued pass rather than orphan it.
    #[test]
    fn a_launch_of_the_queued_pass_builds_each_requests_queued_depth() {
        let chained = |id: RequestId, chain: &[u32]| {
            let round = started(id, decoding(id, 32), 4, FrontGrant::UpTo(0));
            commit(id, round, &[TokenId(4)], chain.iter().map(|&token| guess(token, GuessKind::Chained)).collect())
        };
        let (single, shallower, deeper, unguessed) = (RequestId(1), RequestId(2), RequestId(3), RequestId(4));
        let reserved = reserve(
            vec![(single, chained(single, &[5, 6, 7])), (shallower, chained(shallower, &[5, 6, 7])), (deeper, chained(deeper, &[5])), (unguessed, chained(unguessed, &[]))],
            64,
        );
        let queued = |requests: &[RequestId], fronted: &[RequestId]| {
            assert_eq!((requests, fronted), (&[single, shallower, deeper, unguessed][..], &[single, shallower, deeper][..]), "every request of a guess could front");
            Ok::<_, ()>(FrontPass::Claim(BTreeMap::from([(single, 0), (shallower, 1), (deeper, 2), (unguessed, 1)])))
        };
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 64, queued).unwrap();
        assert_eq!(fronts.grant(single), (FrontGrant::Exactly(0), 1));
        assert_eq!((fronts.grant(shallower), fronts.grant(deeper)), ((FrontGrant::Exactly(1), 2), (FrontGrant::Exactly(2), 3)));
        assert_eq!(fronts.grant(unguessed), (FrontGrant::Exactly(1), 2), "a request of no guess takes its queued depth");
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let rows = built.operations.iter().map(|operation| (operation.request(), operation.row_count(), operation.front_rows())).collect::<Vec<_>>();
        assert_eq!(rows, [(single, 1, 0), (shallower, 2, 1), (deeper, 3, 2), (unguessed, 2, 1)], "each request's queued depth");
    }

    /// A claim of the queued pass runs that pass's rows, however unevenly
    /// they fall among its requests: queued at depths 3, 0 and 0 within the
    /// launch's 6 rows, the first runs its four rows and the others one
    /// each.
    #[test]
    fn a_claim_runs_the_queued_rows() {
        let ids = [RequestId(1), RequestId(2), RequestId(3)];
        let reserved = reserve(ids.iter().map(|&id| (id, guessing(id, 32))).collect(), 6);
        let queued = |_: &[RequestId], _: &[RequestId]| {
            Ok::<_, ()>(FrontPass::Claim(BTreeMap::from([(ids[0], 3), (ids[1], 0), (ids[2], 0)])))
        };
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 6, queued).unwrap();
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let rows = built.operations.iter().map(|operation| (operation.request(), operation.row_count(), operation.front_rows())).collect::<Vec<_>>();
        assert_eq!(rows, [(ids[0], 4, 3), (ids[1], 1, 0), (ids[2], 1, 0)], "the queued pass's rows");
    }

    /// Reads every feature row as zeros: a verify pass's accepted pairs
    /// cross to the host.
    struct Zeros;
    impl FeatureReader for Zeros {
        fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
            FeatureRows::new(vec![0u8; 4 * span.count].into(), span.count).map_err(|error| error.to_string())
        }
    }

    /// A launch the regime prices in verify rows builds every request's
    /// pass in that form, so none of its forwards chains: a request granted
    /// rows verifies its chain's guesses, and one granted none verifies its
    /// exact row alone. A request whose verify pass left its accepted pairs
    /// trailing the head runs guessed rows on the head's guesses, its round
    /// first the head transaction entering them and drafting as deep as its
    /// grant.
    #[test]
    fn a_verify_launch_builds_every_pass_unchained() {
        let verifying = |requests: &[RequestId], fronted: &[RequestId]| {
            let count = magnitude_executor::fronted_requests(magnitude_executor::CHAINED_ROWS, requests.len(), 2).min(fronted.len());
            Ok::<_, ()>(FrontPass::Built { form: BuiltForm::Verify, depths: fronted[..count].iter().map(|&id| (id, 2)).collect() })
        };
        let chained = |id: RequestId, chain: &[u32]| {
            let round = started(id, decoding(id, 32), 4, FrontGrant::UpTo(0));
            commit(id, round, &[TokenId(4)], chain.iter().map(|&token| guess(token, GuessKind::Chained)).collect())
        };
        let (deep, unguessed) = (RequestId(1), RequestId(2));
        let reserved = reserve(vec![(deep, chained(deep, &[5, 6])), (unguessed, chained(unguessed, &[]))], 64);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 64, verifying).unwrap();
        assert_eq!((fronts.grant(deep), fronts.grant(unguessed)), ((FrontGrant::Verify(2), 3), (FrontGrant::Verify(0), 1)));
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let rows = built
            .operations
            .iter()
            .map(|operation| (operation.request(), operation.row_count(), operation.acceptable_rows(), operation.chain().is_some()))
            .collect::<Vec<_>>();
        assert_eq!(rows, [(deep, 3, 2, false), (unguessed, 1, 0, false)], "no forward of the launch chains");
        // Its first guess stood and its second fell: the pairs of 5 and 9
        // trail the head.
        let Membership::Started(round) = built.members.remove(&deep).unwrap().state else {
            panic!("a decode round starts");
        };
        let transition = round.prepare_round_transition(deep, &[TokenId(5), TokenId(9), TokenId(11)], Vec::new(), Some(features()), &mut Zeros).unwrap();
        let generation = round.commit(transition).0;
        assert_eq!(generation.generated(), [TokenId(3), TokenId(4), TokenId(5), TokenId(9)]);
        assert_eq!(generation.front_guess(), Some(GuessKind::Head), "it drafts its chain first");
        let reserved = reserve(vec![(deep, generation)], 64);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 64, verifying).unwrap();
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let [Operation::Head { tokens, proposals, .. }] = built.operations.as_slice() else {
            panic!("the head transaction: {:?}", built.operations);
        };
        assert_eq!((tokens.clone(), proposals.len()), (vec![TokenId(5), TokenId(9)], 2));
    }

    /// [`decoding`], then a first pass committed with `chain` standing.
    fn with_chain(id: RequestId, chain: &[u32]) -> Generation {
        let round = started(id, decoding(id, 32), 4, FrontGrant::UpTo(0));
        commit(id, round, &[TokenId(4)], chain.iter().map(|&token| guess(token, GuessKind::Chained)).collect())
    }

    /// The domain's grant of a pass the host builds in verify rows, every
    /// request that could front at depth 2.
    fn verifying_all(_: &[RequestId], fronted: &[RequestId]) -> Result<FrontPass, ()> {
        Ok(FrontPass::Built { form: BuiltForm::Verify, depths: fronted.iter().map(|&id| (id, 2)).collect() })
    }

    /// A launch the regime prices in verify rows builds every pass in that
    /// form even where its rows hold no guessed row: two requests of chains
    /// within two rows each verify their exact row alone, and neither
    /// forward chains a head behind it, as a front pass would.
    #[test]
    fn a_verify_launch_granting_no_guessed_row_builds_verify_passes() {
        let ids = [RequestId(1), RequestId(2)];
        let reserved = reserve(ids.iter().map(|&id| (id, with_chain(id, &[5, 6]))).collect(), 2);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 2, verifying_all).unwrap();
        assert!(grants_none(&fronts), "a row a request leaves no guessed row room");
        assert_eq!((fronts.grant(ids[0]), fronts.grant(ids[1])), ((FrontGrant::Verify(0), 1), (FrontGrant::Verify(0), 1)));
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let rows = built
            .operations
            .iter()
            .map(|operation| (operation.request(), operation.row_count(), operation.chain().is_some()))
            .collect::<Vec<_>>();
        assert_eq!(rows, [(ids[0], 1, false), (ids[1], 1, false)], "verify passes, none chained");
    }

    /// Every round a launch reserved is built, whatever rows the rounds
    /// built before it took: a request whose verify pass left two pairs
    /// trailing its head enters both, a row past the one its grant counted,
    /// and the request after it within the launch's two rows still decodes
    /// its exact row rather than fail for want of a row.
    #[test]
    fn every_reserved_round_is_built_past_an_earlier_rounds_rows() {
        let (trailing, other) = (RequestId(1), RequestId(2));
        let reserved = reserve(vec![(trailing, with_chain(trailing, &[5, 6]))], 64);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 64, verifying_all).unwrap();
        let mut built = Launch::new(usize::MAX);
        built.build(reserved, &fronts, &mut BTreeMap::new(), |_, _| {}).unwrap();
        let Membership::Started(round) = built.members.remove(&trailing).unwrap().state else {
            panic!("a decode round starts");
        };
        // Its first guess stood and its second fell: the pairs of 5 and 9
        // trail the head.
        let transition = round.prepare_round_transition(trailing, &[TokenId(5), TokenId(9), TokenId(11)], Vec::new(), Some(features()), &mut Zeros).unwrap();
        let generation = round.commit(transition).0;
        let reserved = reserve(vec![(trailing, generation), (other, with_chain(other, &[]))], 2);
        let fronts = FrontRows::of(reserved.iter().map(|(id, round)| (*id, round.front_guess())), 2, verifying_all).unwrap();
        let mut built = Launch::new(usize::MAX);
        let mut returned = BTreeMap::new();
        built.build(reserved, &fronts, &mut returned, |_, _| {}).unwrap();
        assert!(returned.is_empty(), "no round is left out: {:?}", returned.keys().collect::<Vec<_>>());
        let rows = built.operations.iter().map(|operation| (operation.request(), operation.row_count())).collect::<Vec<_>>();
        assert_eq!(rows, [(trailing, 2), (other, 1)], "the head enters both pairs, and the other request its exact row");
    }

    /// A launch's forwards chain all or none: only a request decoding in
    /// front passes whose next round is a decode chains. A plain request's
    /// decode, a drafting request's, or a fronting request's prompt chunk
    /// does not, so its rows are never held beside chained ones.
    #[test]
    fn only_a_front_pass_chains() {
        assert!(chained(&State::Between(guessing(RequestId(1), 32), Stage::Ready)), "a front-decoding request's decode");
        let layout = || magnitude_generation::InputLayout::new(2, vec![]).unwrap();
        let mut plain = Generation::new(vec![TokenId(1), TokenId(2)], layout(), super::termination_tests::options(8, magnitude_generation::MethodChoice::Plain), None).unwrap();
        plain.resume_at(None).unwrap();
        let plain = commit(RequestId(2), started(RequestId(2), plain, 4, FrontGrant::UpTo(0)), &[TokenId(3)], Vec::new());
        assert!(!chained(&State::Between(plain, Stage::Ready)), "a plain request's decode");
        let options = || super::termination_tests::options(8, magnitude_generation::MethodChoice::Mtp { proposals: 2 });
        let drafting = Generation::new_with_method(vec![TokenId(1), TokenId(2)], layout(), options(), None, Arc::new(magnitude_generation::Mtp::new("fixture", 2).unwrap())).unwrap();
        assert!(!drafting.chains(), "a drafting request");
        let fronting = Arc::new(magnitude_generation::Mtp::new("fixture", 2).unwrap().fronting().unwrap());
        let mut prompting = Generation::new_with_method(vec![TokenId(1), TokenId(2)], layout(), options(), None, fronting).unwrap();
        prompting.resume_at(None).unwrap();
        assert!(!chained(&State::Between(prompting, Stage::Ready)), "a front-decoding request's prompt chunk");
    }

    #[test]
    fn follow_yields_preserves_pending_when_prefixes_evicted() {
        assert_eq!(super::combine_yielded(true, Yielded::Pending), Yielded::Pending);
        assert_eq!(super::combine_yielded(false, Yielded::Pending), Yielded::Pending);
        assert_eq!(
            super::combine_yielded(true, Yielded::Nothing),
            Yielded::Released { released: 0, returned: 0 }
        );
        assert_eq!(super::combine_yielded(false, Yielded::Nothing), Yielded::Nothing);
        assert_eq!(
            super::combine_yielded(true, Yielded::Released { released: 128, returned: 64 }),
            Yielded::Released { released: 128, returned: 64 }
        );
    }

    #[test]
    fn reserve_clamps_allowance_to_publication_queue_capacity() {
        let (sender, _receiver) = PublicationQueue::bounded(1, |_| {}).unwrap();
        let record = Record {
            publication: Some(ActivePublication::new(sender, 1)),
            ..record()
        };
        let generation = guessing(RequestId(1), 32);
        assert!(
            generation.publication_bound(4).unwrap() > 1,
            "unclamped allowance would require more slots than queue capacity"
        );
        let mut epoch = AvailabilityEpoch::default();
        match ReservedRound::reserve(record, generation, 4, 1, &mut epoch) {
            Reservation::Round(reserved) => {
                assert_eq!(reserved.allowance, 1);
                assert_eq!(reserved.record.publication.as_ref().unwrap().permits.len(), 1);
            }
            Reservation::Returned(_) => panic!("must clamp allowance instead of stalling in AwaitingCredit"),
            Reservation::Composed(..) => panic!("unexpected composed work"),
        }
    }

    /// Regression test for Issue #370 (Root Cause 5 — Error Classification):
    /// a Seismic `AllocationCapacity` refusal during submission must surface as
    /// `SubmitError::Capacity` -> `DomainError::Capacity` -> non-fatal
    /// `RequestError::Capacity(Execution(DeviceMemory))` and NEVER as
    /// `DeviceError` / fatal model unload.
    #[test]
    fn allocation_capacity_submit_error_is_non_fatal_capacity_not_device_lost() {
        let submit_err = magnitude_executor::SubmitError::Capacity(
            magnitude_executor::CapacityError::new(
                magnitude_executor::ResourceKind::DeviceMemory,
                40_370_176,
                34_000_000,
            ),
        );
        assert!(
            !submit_err.is_device_lost(),
            "AllocationCapacity must never classify as DeviceLost"
        );
        assert!(
            matches!(
                submit_err,
                magnitude_executor::SubmitError::Capacity(ref c)
                    if c.resource == magnitude_executor::ResourceKind::DeviceMemory
                        && c.required == 40_370_176
                        && c.available == 34_000_000
            ),
            "expected SubmitError::Capacity(DeviceMemory), got {submit_err:?}"
        );

        let domain_err = magnitude_executor::DomainError::from(submit_err.clone());
        assert!(
            !super::is_fatal(&domain_err),
            "DomainError::Capacity must NOT be fatal (must not unload the model)"
        );
        assert!(
            !super::is_fatal(&magnitude_executor::DomainError::Submit(submit_err)),
            "DomainError::Submit(SubmitError::Capacity) must NOT be fatal"
        );

        let classified = super::classify_domain_error(domain_err);
        assert!(
            matches!(
                classified,
                crate::publication::RequestError::Capacity(ref c)
                    if c.resource
                        == crate::publication::CapacityResource::Execution(
                            magnitude_executor::ResourceKind::DeviceMemory
                        )
                        && c.required == 40_370_176
                        && c.available == 34_000_000
            ),
            "AllocationCapacity must classify as RequestError::Capacity, got {classified:?}"
        );
    }

    #[test]
    fn make_resident_excluded_protects_only_used_drafter_and_uncached_vision() {
        use magnitude_executor::memory::ledger::CacheKind;

        // Plain request with no vision encode protects neither Drafter nor Vision.
        assert_eq!(super::make_resident_excluded(false, false), &[]);
        // Plain request with uncached image span protects Vision only (Drafter evictable).
        assert_eq!(super::make_resident_excluded(false, true), &[CacheKind::Vision]);
        // Drafting request with cached/no image spans protects Drafter only (Vision evictable).
        assert_eq!(super::make_resident_excluded(true, false), &[CacheKind::Drafter]);
        // Drafting request with uncached image span protects both Drafter and Vision.
        assert_eq!(
            super::make_resident_excluded(true, true),
            &[CacheKind::Drafter, CacheKind::Vision]
        );
    }
}

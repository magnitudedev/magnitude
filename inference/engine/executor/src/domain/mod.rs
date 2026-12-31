//! The physical execution domain owns accepted sequence state and the native
//! programs bound to its one attested device. A completed result remains a
//! proposal until its owner supplies an exact reconciliation decision.

use crate::batching::{
    Demand, Draw, DrawKind, Row, RowHistory, Select, Shaping as RowShaping, Slot,
    ValidatedTargetBatch,
};
use crate::platform::DomainReading;
use crate::programs::{Chain, ProgramSubmission};
use crate::programs::graph::readout;
use crate::{
    AllocatedResources, AttestedPrograms, CapacityError, Completion, ComponentLoader, ExecutionPlan,
    FeatureReader, FeatureRef, FeatureRows, FeatureSpan, Guess, HeadConditioning,
    HeadLaunchInputs, HeadState, ImageRef, NativeGraphOutputLease, NativeGraphWorkspaceLease, Operation,
    Outcome, PoolClass, Priming, RequestId, ResidentHead, ResidentVision,
    ResourceDomain, ResourceDomainId, ResourceKind, RowResult, SelectSpec, Selected, SlotGuess,
    StateLaunchInputs, StateWork, TargetHostSlot, TargetLaunchInputs, TargetSlot, TargetTokens,
    TokenId, ValidatedHeadLaunch, ValidatedStateLaunch, ValidatedTargetLaunch,
    ValidatedVisionLaunch, VisionLaunchInputs, WorkKind,
};
use magnitude_family_contracts::{ModelDefinition, PreparedModelInput};
use magnitude_state::{
    OwnedAdvanceResolution, OwnedChainAdvance, OwnedStateAdvance, OwnedSuccessorAdvance,
    OwnedTailRelocation, RowDemand, SequenceState, StateCheckpoint, StateStore, StoreBindings,
    TentativeAdvance,
};
use seismic::Tensor;
pub(crate) mod draft;
mod family;
mod features;
pub(crate) mod head;
mod reader;
mod serving_heap;
pub use serving_heap::{DrafterYieldSignal, Followed, FrontRegime, PrefixValuation, StreamedVerifyPrior, TwoRowPricing, Yielded};
pub(crate) mod in_flight;
mod input;
mod ownership;
mod queue;
pub use queue::Unchained;
mod reconcile;
mod state;
pub(crate) use state::reclaim_host_for_aperture;
pub(crate) use state::claimed_through;
pub use state::request_slot_bytes;
mod target;
mod vision;

#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
#[cfg(test)]
mod domain_tests;

pub use family::{
    BankHolding, BankResize, BankResized, BankStep, ElasticBank, ExpertResidency, GrowthMode,
    HostResidency, NativeFamily, ProgramFamily, ResizeTimes, RunningBegun, RunningPressure,
    TableResidency, OptionalComponent, TrafficHold, Trip,
};
pub use reader::{DeviceReader, LoadRoom, MachineReading, StatusReading};
pub use in_flight::{
    HeadFlight, PrimingCompletionFlight, TargetContinuation, TargetFlight, VisionFlight,
};
use in_flight::{
    DueFront, FrontFlight, FrontHead, FrontJoins, HeldFront, PrimingContinuation, PrimingFlight,
    SecuredFrontSlot, Source, TargetWork, decode_selected,
};
pub use ownership::OpenRequirements;
pub use state::{LoadCharge, StateBytes, StoreAllocation, StoreStateBytes};
#[cfg(any(test, feature = "fixtures"))]
pub use state::{SlotRelease, StateShrink, StateYield};
pub use target::TargetHostTiming;
pub(crate) use target::{
    AppendedRuns, accepted_history, advance_blocks, cached_causal_domain, indexer_history,
};

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    time::{Duration, Instant},
};

/// The logical owner chooses this only after inspecting every completed row:
/// the rows it accepts, and how the pass's guessed rows fared, which the
/// expert bank's reads ahead follow (`ElasticBank::decided`).
#[derive(Debug, PartialEq, Eq)]
pub struct PhysicalDecision {
    pub accepted_rows: usize,
    pub ahead: crate::AheadVerdict,
}

impl PhysicalDecision {
    /// A decision accepting `accepted_rows` of work that guessed nothing.
    pub fn rows(accepted_rows: usize) -> Self {
        Self { accepted_rows, ahead: crate::AheadVerdict::default() }
    }
}

#[derive(Clone, Debug)]
pub enum DomainError {
    /// A store's ledger refused the claim (`memory::ledger::Short`): it
    /// waits for a change of the process's that frees memory, or fails
    /// where none can come.
    Capacity(crate::CapacityError),
    Input(String),
    State(magnitude_state::Error),
    Submit(crate::SubmitError),
    Device(crate::DeviceError),
    Invariant(crate::InvariantError),
    /// One sequence's weights (table rows or experts) could not be read:
    /// that sequence fails, and execution continues.
    WeightRead(crate::WeightReadError),
    /// The state growth a group needs would take the stores' committed
    /// state (`committed` with `growth` more) past the ceiling its caller
    /// set; nothing grew. The caller releases retained state and retries.
    StateCeiling {
        committed: u64,
        growth: u64,
        ceiling: u64,
    },
}

impl DomainError {
    pub(crate) fn invariant(detail: impl Into<String>) -> Self {
        Self::Invariant(crate::InvariantError {
            context: "executor domain",
            detail: detail.into(),
        })
    }

    /// A request's reservation on the device's ledger refused as `short`,
    /// as it opens or grows: a deficit of the memory its state draws on
    /// ([`ResourceKind::RequestState`]).
    pub(crate) fn request_short(short: crate::memory::ledger::Short) -> Self {
        Self::Capacity(CapacityError::from_short(ResourceKind::RequestState, &short))
    }

    /// A claim on `ledgers` refused as `short`: a deficit of that store's
    /// memory.
    pub(crate) fn short(short: crate::memory::ledger::Short, ledgers: &crate::memory::ledger::DeviceLedgers) -> Self {
        let resource = match short.store == ledgers.device().store() {
            true => ResourceKind::DeviceMemory,
            false => ResourceKind::HostStaging,
        };
        Self::Capacity(CapacityError::from_short(resource, &short))
    }

    /// Classify a `seismic::ExecutionError` capacity or allocation refusal into
    /// a typed [`CapacityError`] targeting the store that refused it:
    /// [`ResourceKind::HostStaging`] when a split-store device's driver
    /// reported [`seismic::RefusalReading::Host`] or a non-device-local shared
    /// heap reserve refusal ([`seismic::RefusalReading::HeapReserve`]), else
    /// [`ResourceKind::DeviceMemory`].
    pub(crate) fn execution_capacity_refusal(
        execution: &seismic::ExecutionError,
        split_host: bool,
        device_bytes: u64,
        host_bytes: u64,
    ) -> Option<crate::CapacityError> {
        let is_host = split_host
            && matches!(
                execution,
                seismic::ExecutionError::DeviceRefused {
                    reading: seismic::RefusalReading::Host
                        | seismic::RefusalReading::HeapReserve { .. },
                    ..
                }
            );
        let resource = if is_host {
            ResourceKind::HostStaging
        } else {
            ResourceKind::DeviceMemory
        };
        let fallback = if is_host { host_bytes } else { device_bytes };
        if let Some((required, available)) = execution.capacity_refusal() {
            let required = if fallback > 0 { fallback.max(required) } else { required };
            return Some(CapacityError::new(resource, required, available));
        }
        if matches!(execution, seismic::ExecutionError::AllocationFailed(_)) {
            return Some(if fallback > 0 {
                CapacityError::new(resource, fallback, 0)
            } else {
                CapacityError::unspecified(resource)
            });
        }
        None
    }

    /// Classify a [`seismic::TensorError`] into a typed [`DomainError`],
    /// preserving capacity refusals as [`Self::Capacity`] and device loss as
    /// [`Self::Device`] instead of erasing them to [`Self::Invariant`].
    /// `split_host` distinguishes discrete GPUs with a separate host-staging
    /// store (`true`) from unified-memory devices (`false`) where every
    /// refusal belongs to [`ResourceKind::DeviceMemory`].
    pub(crate) fn from_tensor_for(
        context: &str,
        error: seismic::TensorError,
        split_host: bool,
    ) -> Self {
        match error {
            seismic::TensorError::Execution(execution) => {
                if let Some(capacity) = Self::execution_capacity_refusal(&execution, split_host, 0, 0) {
                    return Self::Capacity(capacity);
                }
                match execution {
                    seismic::ExecutionError::DeviceLost(reason) => {
                        Self::Device(crate::DeviceError::Lost(reason))
                    }
                    other => Self::invariant(format!("{context}: {other}")),
                }
            }
            other => Self::invariant(format!("{context}: {other}")),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_tensor(context: &str, error: seismic::TensorError) -> Self {
        Self::from_tensor_for(context, error, true)
    }
}

impl std::fmt::Display for DomainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Capacity(error) => error.fmt(f),
            Self::Input(message) => f.write_str(message),
            Self::State(error) => error.fmt(f),
            Self::Submit(error) => error.fmt(f),
            Self::Device(error) => error.fmt(f),
            Self::Invariant(error) => error.fmt(f),
            Self::WeightRead(error) => error.fmt(f),
            Self::StateCeiling {
                committed,
                growth,
                ceiling,
            } => write!(
                f,
                "state growth of {growth} bytes beside {committed} committed exceeds the {ceiling}-byte state ceiling"
            ),
        }
    }
}

impl std::error::Error for DomainError {}
impl From<String> for DomainError {
    fn from(message: String) -> Self {
        Self::Input(message)
    }
}
impl From<&str> for DomainError {
    fn from(message: &str) -> Self {
        Self::Input(message.into())
    }
}
impl From<crate::CapacityError> for DomainError {
    fn from(error: crate::CapacityError) -> Self {
        Self::Capacity(error)
    }
}
impl From<crate::SubmitError> for DomainError {
    fn from(error: crate::SubmitError) -> Self {
        match error {
            crate::SubmitError::Capacity(capacity) => Self::Capacity(capacity),
            crate::SubmitError::Device(device) => Self::Device(device),
            crate::SubmitError::Invariant(invariant) => Self::Invariant(invariant),
        }
    }
}
impl From<magnitude_state::Error> for DomainError {
    fn from(error: magnitude_state::Error) -> Self {
        let refusal = match &error {
            magnitude_state::Error::Tensor(seismic::TensorError::Execution(execution)) => execution.capacity_refusal(),
            _ => None,
        };
        if let Some((required, available)) = refusal {
            return Self::Capacity(crate::CapacityError::new(crate::ResourceKind::DeviceMemory, required, available));
        }
        match error {
            magnitude_state::Error::Tensor(seismic::TensorError::Execution(
                seismic::ExecutionError::AllocationFailed(_),
            )) => Self::Capacity(crate::CapacityError::unspecified(
                crate::ResourceKind::DeviceMemory,
            )),
            magnitude_state::Error::Capacity {
                required,
                available_bytes,
            } => Self::Capacity(crate::CapacityError::new(
                crate::ResourceKind::StateRows,
                required,
                available_bytes,
            )),
            magnitude_state::Error::BanksExhausted { .. } => Self::Capacity(crate::CapacityError::new(
                crate::ResourceKind::RecurrentBanks,
                1,
                0,
            )),
            other => Self::State(other),
        }
    }
}

/// The right to change the stores' slab bindings: growth, residency, shrink,
/// compaction, tail relocation and idle release. The domain hands out exactly
/// one with itself; it is never cloned. Submitting a group moves it into the
/// flight and finishing the flight returns it, so no binding changes while
/// work is on the device.
pub struct StateBindings {
    target: StoreBindings,
    head: Option<StoreBindings>,
}

impl StateBindings {
    /// The binding right of the target store, or of the head store.
    fn store(&mut self, head: bool) -> &mut StoreBindings {
        match head {
            true => self.head.as_mut().expect("invariant violated: head state binding without a head store"),
            false => &mut self.target,
        }
    }
}

/// A group that did not become a flight.
pub enum SubmitFailure {
    /// Refused before anything reached the device; accepted state is
    /// unchanged and the bindings return.
    Refused(DomainError, StateBindings),
    /// The device or a domain invariant failed. The bindings are gone, so no
    /// binding can change again.
    Failed(DomainError),
}

impl SubmitFailure {
    pub fn error(&self) -> &DomainError {
        match self {
            Self::Refused(error, _) | Self::Failed(error) => error,
        }
    }
}

/// Why a submission produced no flight, before the bindings are attached.
enum Unsubmitted {
    Refused(DomainError),
    Failed(DomainError),
}

/// The advance of `operation`'s rows from `state`, the `lane`'s, whose
/// capacity its reservation already established: its committed rows, then
/// its acceptable rows, then its front rows, which are never accepted.
fn begin_rows(state: SequenceState, operation: &Operation, lane: &str) -> OwnedStateAdvance {
    OwnedStateAdvance::begin_rows(state, operation.committed_rows(), operation.acceptable_rows(), operation.front_rows())
        .unwrap_or_else(|(_, error)| panic!("invariant violated: {lane} state capacity changed after availability check: {error}"))
}

impl Unsubmitted {
    fn with(self, bindings: StateBindings) -> SubmitFailure {
        match self {
            Self::Refused(error) => SubmitFailure::Refused(error, bindings),
            Self::Failed(error) => SubmitFailure::Failed(error),
        }
    }
}

/// Whether `store`'s free pages hold `demands` without growth: in every
/// stored domain, the page-rounded rows the advances append beyond their last
/// pages.
fn holds(store: &StateStore, demands: &[RowDemand]) -> Result<(), CapacityError> {
    for domain in store.history_domains() {
        let required = demands
            .iter()
            .filter(|demand| demand.domain == domain)
            .map(|demand| demand.rows)
            .sum::<usize>();
        let available = store.free_rows(domain);
        if available < required {
            return Err(CapacityError::new(
                ResourceKind::StateRows,
                required as u64,
                available as u64,
            ));
        }
    }
    Ok(())
}

/// One request's immutable numerical result and its still-owned physical
/// transaction. Cloning the view never clones the transaction.
pub struct PendingOperationOutcome {
    request: RequestId,
    outcome: Outcome,
    payload: PendingPayload,
    rows: usize,
    committed_rows: usize,
    kind: WorkKind,
    physical_duration: Duration,
    /// Whether its duration is its launches' alone ([`LaunchEpoch`]): no
    /// graph was recorded, nor any expert bank resize ran or cover read
    /// began or ended, within it; and whether the bank's cover read beside
    /// it.
    timed: Timed,
}

/// The physical transaction state an outcome owns until it is reconciled or
/// aborted, algebraic by operation lane so cross-lane combinations have no
/// representation.
enum PendingPayload {
    Target {
        advance: Advance,
        head: TargetHeadAdvances,
        /// Of a pass that ran rows ahead in an expert bank's step, that step:
        /// the interest ledger awaits the pass's verdict by it, told as it is
        /// reconciled (`ElasticBank::decided`), or its discard, as it is
        /// aborted (`ElasticBank::discarded`).
        awaited: Option<crate::experts::Step>,
    },
    Head {
        /// `None` only for a head that keeps no history and reads target state.
        advance: Option<OwnedStateAdvance>,
    },
    Encode {
        image: ImageRef,
    },
}

/// The head advances a target outcome owns until it is reconciled or aborted.
enum TargetHeadAdvances {
    None,
    /// A prompt chunk's drafter entry, committed whole with the chunk.
    Primed(OwnedStateAdvance),
    /// A decode pass's front head advance (`crate::two_row`) over the
    /// request's accepted head state, committing its one committed entry row
    /// with the forward's accepted row and its scratch rows never.
    Front(OwnedStateAdvance),
    /// A prompt's closing chunk: its drafter entry, followed by its front
    /// head advance (`OwnedSuccessorAdvance`), which attaches to the head
    /// state once the drafter entry commits.
    PrimedAndFront {
        primed: OwnedStateAdvance,
        front: OwnedSuccessorAdvance,
    },
}

impl TargetHeadAdvances {
    /// Whether this target outcome currently owns the request's accepted head
    /// state (either via a primed drafter entry or a decode front head advance).
    fn owns_head_state(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// What a launch's duration is its own across: the graphs recorded on the
/// device, by any load (a recording is paid on the host within the
/// duration), read from the device's own count at each submission and
/// finish, the expert bank's resizes begun (a resize holds the thread at
/// the boundaries it runs across, and a growth's new slots or a shrink's
/// evictions change what the launch misses), and its cover's reads
/// (`ElasticBank::cover`). A launch is timed only where the epoch at its
/// finish is the one at its submission, none while a resize runs, and the
/// flight itself paid no one-time cold preparation
/// (`ProgramFamily::target_cold_prep`): cold prep or a resize changes no
/// launch cost the draft width is chosen by, while `physical_duration`
/// stays intact for TTFT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LaunchEpoch {
    graphs: u64,
    resizes: u64,
    /// None without an elastic bank.
    cover: Option<ExpertCover>,
}

/// Whether a launch's duration was its own ([`LaunchEpoch`]), and whether
/// the expert bank's cover read beside it then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Timed {
    Untimed,
    Settled,
    Covering,
}

/// A launch's duration where it was its own ([`LaunchEpoch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchDuration {
    pub duration: Duration,
    /// Whether the expert bank's cover read beside the launch: its misses
    /// shared the drive with the cover's reads and found what the cover had
    /// not yet landed, not what the bank settles to, so its duration prices
    /// the load only until the cover reads nothing.
    pub covering: bool,
}

impl LaunchDuration {
    /// `duration`, measured with no cover read beside it.
    pub fn settled(duration: Duration) -> Self {
        Self { duration, covering: false }
    }
}

/// The rows an outcome owns until it is reconciled or aborted.
enum Advance {
    /// Its step's, published as it reconciles.
    Step(OwnedStateAdvance),
    /// A prompt group's first chunk, of flight `flight`, the rest of its
    /// chain queued behind it: reconciled, it opens that chain, which holds
    /// its rows.
    Opens { flight: u64, first: OwnedStateAdvance },
    /// A chunk of a chain, of flight `flight`, with the chain's state it
    /// carries (`queue::Joined::Out`): reconciled, it joins it, and the
    /// chain returns to its queue or, concluded meanwhile, its holder.
    Chained {
        flight: u64,
        joined: OwnedChainAdvance,
        chunk: magnitude_state::OwnedChainedAdvance,
    },
}

impl PendingOperationOutcome {
    pub fn request(&self) -> RequestId {
        self.request
    }
    pub fn outcome(&self) -> &Outcome {
        &self.outcome
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn kind(&self) -> WorkKind {
        self.kind
    }
    pub fn physical_duration(&self) -> Duration {
        self.physical_duration
    }
    /// What the launches took, where the duration is theirs alone
    /// ([`LaunchEpoch`]).
    pub fn launch_duration(&self) -> Option<LaunchDuration> {
        let covering = match self.timed {
            Timed::Untimed => return None,
            Timed::Settled => false,
            Timed::Covering => true,
        };
        Some(LaunchDuration { duration: self.physical_duration, covering })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationLane {
    Target,
    Head,
    Vision,
}

impl ReservationLane {
    /// The lane `operation` runs on.
    fn of(operation: &Operation) -> Self {
        match operation {
            Operation::Forward { .. } => Self::Target,
            Operation::Head { .. } => Self::Head,
            Operation::Encode { .. } => Self::Vision,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainRequirements {
    lane: ReservationLane,
    pool: PoolClass,
    /// Each advance's page demand in its store (see
    /// `SequenceState::demands`): rows a history appends in place need none.
    state_demand: Vec<RowDemand>,
    successor_banks: usize,
    /// The head launches behind a target group: its prompt chunk's drafter
    /// entry, and the front head launch behind its chained forwards
    /// (`crate::two_row`). Each takes a head graph's workspace and output.
    head_launches: usize,
    /// Their head page demand, and one successor bank per advance: the
    /// drafter entry's, and each chained forward's head advance (one
    /// committed entry row and a scratch row per front row, following the
    /// drafter entry where its chunk primes one).
    head_demand: Vec<RowDemand>,
    head_banks: usize,
    /// The logits rows a target launch projects (`projected_rows`): the
    /// readout slot class it takes.
    projected: usize,
    /// The operations claim the front queued step: nothing is reserved.
    claim: bool,
}

impl DomainRequirements {
    pub fn lane(&self) -> ReservationLane {
        self.lane
    }
    pub fn pool(&self) -> PoolClass {
        self.pool
    }
    pub fn successor_banks(&self) -> usize {
        self.successor_banks
    }
}

/// Capacity reserved for one operation group. The caller keeps the
/// operations and submits them with these resources.
pub struct DomainReservation {
    requirements: DomainRequirements,
    resources: ReservedResources,
}

/// The logits rows a target launch of `operations` projects: a forward's
/// rows that demand logits (decode and verification rows carry the demand,
/// a prompt chunk's only its final row), else the rows it selects. Its
/// readout slot is of the class that holds them
/// (`AllocatedResources::target_readout_graph`).
pub(super) fn projected_rows(operations: &[Operation]) -> usize {
    operations
        .iter()
        .map(|operation| match operation {
            Operation::Forward {
                kind,
                tokens,
                demand,
                ..
            } => match demand.contains(Demand::LOGITS) {
                true => match kind {
                    WorkKind::Decode | WorkKind::Verify => tokens.len(),
                    WorkKind::Prefill | WorkKind::Replay => 1,
                },
                false => operation.selected_rows(),
            },
            Operation::Head { .. } | Operation::Encode { .. } => 0,
        })
        .sum()
}

/// The selections of a chained forward's entry rows in its front head
/// launch, one per row it selects, in row order: the head's prediction of
/// the token after that row's selection, drawn as the request draws that
/// token, one position later. A grammar's mask names the row's own
/// position, never the next: the head selects unmasked.
pub(super) fn front_selects(operation: &Operation) -> Vec<SelectSpec> {
    (0..operation.row_count())
        .filter_map(|row| operation.selection_for_row(row))
        .map(|spec| SelectSpec { position: spec.position + 1, mask: None, ..spec.clone() })
        .collect()
}

/// The patch rows of the class a vision reservation encodes in.
fn image_patch_rows(pool: PoolClass) -> Result<u64, CapacityError> {
    match pool {
        PoolClass::Vision { patch_rows } => Ok(patch_rows as u64),
        _ => Err(CapacityError::new(ResourceKind::Output, 1, 0)),
    }
}

pub enum ReservedResources {
    Target(TargetGraphReservation),
    Head(
        NativeGraphWorkspaceLease,
        NativeGraphOutputLease,
        HeadReservation,
    ),
    Vision(NativeGraphWorkspaceLease, NativeGraphOutputLease),
}

/// The numerical state a head reservation moves into its flight, one entry
/// per operation.
pub enum HeadReservation {
    /// Advances of the head's own store.
    Advances(Vec<OwnedStateAdvance>),
    /// For a head that keeps no history: each request's accepted target
    /// state. The flight reads its history and returns it unchanged at
    /// physical completion; while it is held the request has no other target
    /// work, checkpoint or close, exactly as for an in-flight advance.
    TargetReads(Vec<SequenceState>),
}

/// Complete target capacity is owned before launch construction. Decoder
/// graphs include checked recurrent state copies; readout has its own lease.
pub enum TargetGraphReservation {
    Launch(TargetLaunchReservation),
    /// The operations claim the front queued step's slots, in operation
    /// order.
    Claim(Vec<usize>),
}

pub struct TargetLaunchReservation {
    boundary: Option<FeatureRef>,
    advances: Vec<OwnedStateAdvance>,
    graph_workspace: NativeGraphWorkspaceLease,
    graph_output: NativeGraphOutputLease,
    /// The spare output slot of the chain the launch heads
    /// (`TargetProgram::submit`).
    spare_output: NativeGraphOutputLease,
    readout_workspace: NativeGraphWorkspaceLease,
    readout_output: NativeGraphOutputLease,
    priming: Option<PrimingReservation>,
    /// The front head launch behind the group's chained forwards.
    front: Option<HeldFront>,
}

/// A lone prompt chunk's drafter entry: its head advance and draft launch
/// leases.
pub struct PrimingReservation {
    advance: OwnedStateAdvance,
    graph_workspace: NativeGraphWorkspaceLease,
    graph_output: NativeGraphOutputLease,
}

impl DomainReservation {
    pub fn requirements(&self) -> &DomainRequirements {
        &self.requirements
    }
    pub fn into_resources(self) -> ReservedResources {
        self.resources
    }
}

/// A request's prepared input and lifecycle state, owned from admission
/// ([`ExecutorDomain::install_input`]) until [`ExecutorDomain::close`].
/// Residency (numerical state, reservation, token history, boundary, encoded
/// image features, and round flags) comes and goes within that lifetime via
/// [`RequestResidency`]; a dormant request holds none of it by construction.
pub(super) struct RequestEntry {
    pub(super) input: PreparedModelInput,
    pub(super) images: BTreeMap<String, ImageRef>,
    /// Set if a step could not read its weights: every later outcome fails
    /// (`Outcome::WeightReadFailed`) until the request closes.
    pub(super) poisoned: Option<crate::WeightReadError>,
    pub(super) residency: RequestResidency,
}

pub(super) enum RequestResidency {
    Dormant,
    Resident(ResidentRequest),
}

/// All state that exists strictly while a request is resident in this domain.
/// Eviction (`release_state`) transitions `residency` to `Dormant`, dropping
/// all of this atomically.
pub(super) struct ResidentRequest {
    /// The request's state reservation on the device's ledger, reserved as
    /// it opens (`open_state`), extended ahead of its steps and its rows
    /// drawn within it as it advances (`provision`), and dropped as it
    /// closes or is evicted.
    pub(super) claim: crate::memory::ledger::Reservation,
    /// Accepted target sequence state; `None` while a target advance, target
    /// read, or chain holds it.
    pub(super) target: Option<SequenceState>,
    /// Accepted head sequence state; `None` while a head/priming/front
    /// advance holds it, or when this domain has no head store.
    pub(super) head: Option<SequenceState>,
    /// The tokens of the resident sequence.
    pub(super) tokens: input::TokenHistory,
    /// Boundary feature of the last reconciled target forward.
    pub(super) boundary: Option<FeatureRef>,
    /// Cumulative graph-replay counts when this request opened residency.
    pub(super) graph_replays_at_open: seismic::GraphReplays,
    /// Cumulative host wall time spent recording graphs when this request opened.
    pub(super) graph_record_seconds_at_open: f64,
    /// Number of `IdleClass` rebuilds recorded before this request opened.
    pub(super) idle_class_rebuilds_at_open: u64,
    /// Encoded image features for this residency, keyed by image identity.
    pub(super) image_features: BTreeMap<String, FeatureRef>,
    /// Next target launch is this round's verification: its drafter proposed
    /// since its last target launch, or that launch is a verify pass. That
    /// launch queues no decode behind it (`queue::continuations`).
    pub(super) verifying: bool,
    /// Next round prepares to draft from a separate draft's fused taps: its
    /// next target launch's decode continuation publishes its feature
    /// (`queue::continuations`, `ExecutorDomain::publish_behind`).
    pub(super) publishing: bool,
    /// Logical token-position shift introduced by an injected MongrelKV page
    /// (`0` on standard requests). Continuation prompt tokens `entry.input.tokens()`
    /// map to logical positions `[hydrated_shift, hydrated_shift + input.len())`.
    pub(super) hydrated_shift: usize,
}

impl RequestEntry {
    pub(super) fn resident(&self) -> Option<&ResidentRequest> {
        match &self.residency {
            RequestResidency::Resident(resident) => Some(resident),
            RequestResidency::Dormant => None,
        }
    }

    pub(super) fn resident_mut(&mut self) -> Option<&mut ResidentRequest> {
        match &mut self.residency {
            RequestResidency::Resident(resident) => Some(resident),
            RequestResidency::Dormant => None,
        }
    }

    /// Whether this resident request still has at least one image span ahead of
    /// its current position whose features are not yet encoded in
    /// `image_features`. Once all images ahead of `position` are encoded (or on
    /// text-only / dormant requests), `vision_component` is no longer needed.
    pub(super) fn has_pending_encodes(&self) -> bool {
        let Some(resident) = self.resident() else {
            return false;
        };
        if self.images.is_empty() {
            return false;
        }
        let position = resident
            .target
            .as_ref()
            .map_or(resident.tokens.len(), |state| state.position());
        let spans = self.input.layout().spans();
        self.images.keys().any(|identity| {
            spans
                .iter()
                .any(|span| span.identity == *identity && position < span.end)
                && !resident.image_features.contains_key(identity)
        })
    }
}

/// Host-RAM parking policy when evicting an optional component (`Drafter` or
/// `Vision`) to free device VRAM for another phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParkPolicy {
    /// On discrete GPUs, park to host RAM via `host.claim_units` (reclaiming
    /// host cache or dropping a parked vision component if needed); fall back
    /// to unloading on unified stores, unparkable weights, or host refusal.
    PreferPark,
    /// On discrete GPUs, park to host RAM only if strictly free host RAM holds
    /// the weights (never evicting `HostTier` expert cache); otherwise unload.
    ParkIfFreeHost,
}

/// Shared synchronous reclaimer for an idle optional component (`Drafter` or
/// `Vision`), invoked by both its `LocalReclaimer` on the ledger and
/// `reclaim_taken_optional` after an `InFlight` logical yield.
///
/// Enforces `Device -> Host` lock order by construction:
/// - `for_device = true`: may park `Device -> Host` on discrete GPUs (releasing
///   all borrows on `slot` before claiming host RAM), falling back to unload.
/// - `for_device = false`: host-store reclaim unloads directly without ever
///   touching the device ledger.
/// Owner-registered synchronous prefix evictor callback invoked by
/// `PrefixReclaimer` during admission and idle relief.
type PrefixEvictor = Rc<dyn Fn() -> bool>;
type PrefixValuer = Rc<dyn Fn() -> Option<PrefixValuation>>;

#[allow(clippy::too_many_arguments)]
fn reclaim_idle_optional<F: ProgramFamily, T: Clone>(
    family: &F,
    resources: &AllocatedResources,
    served: &RefCell<serving_heap::Served>,
    slot: &RefCell<serving_heap::OptionalSlotInner<T>>,
    opposing_vision: Option<&RefCell<serving_heap::OptionalSlotInner<ResidentVision>>>,
    component: OptionalComponent,
    policy: ParkPolicy,
    for_device: bool,
) -> Result<crate::memory::ledger::ReclaimOutcome, crate::memory::ledger::ReclaimError> {
    let ledgers = resources.ledgers();
    let store = if for_device {
        ledgers.device().store()
    } else {
        ledgers.host().store()
    };
    let (freed, own_bytes) = {
        let inner = slot.borrow();
        let serving_heap::OptionalSlotState::Idle { cache } = &inner.state else {
            return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
        };
        let freed = cache.bytes_in(&store);
        let own = inner.loader.as_deref().and_then(|l| l.own_bytes().ok()).unwrap_or(0);
        (freed, own)
    };
    let vision_slots_freed = if component == OptionalComponent::Vision {
        resources
            .vision_graph()
            .map_or(0, |pool| pool.idle_bytes_in(&store))
    } else {
        0
    };
    let separate_host = ledgers.host().store() != ledgers.device().store();
    if for_device && separate_host {
        if let Some(unit) = std::num::NonZeroU64::new(own_bytes) {
            let can_try_park = match policy {
                ParkPolicy::PreferPark => {
                    if component == OptionalComponent::Drafter
                        && opposing_vision.is_some_and(|v| {
                            matches!(v.borrow().state, serving_heap::OptionalSlotState::Parked { .. })
                        })
                        && ledgers.host().estimate().free() < own_bytes
                    {
                        if let Some(v) = opposing_vision {
                            v.borrow_mut().unload();
                        }
                    }
                    true
                }
                ParkPolicy::ParkIfFreeHost => ledgers.host().estimate().free() >= own_bytes,
            };
            if can_try_park {
                let changes = ledgers.changes().clone();
                let parked = changes.change(|keeping| {
                    let claiming = keeping.claims();
                    let (host_claim, units) = ledgers.host().claim_units(
                        &claiming,
                        crate::memory::ledger::CommittedKind::Component,
                        unit,
                        1,
                    );
                    if units != 1 {
                        return false;
                    }
                    let began = std::time::Instant::now();
                    family.unbind_optional(component);
                    match slot.borrow_mut().park_to_host(Some(host_claim), serving_heap::ParkReason::Prefill) {
                        Ok(Some(bytes)) => {
                            if component == OptionalComponent::Vision {
                                resources.release_idle_vision_slots_now();
                            }
                            tracing::info!(
                                ?component,
                                bytes,
                                park_ms = began.elapsed().as_secs_f64() * 1000.0,
                                "parked idle optional component to host RAM during synchronous reclaim"
                            );
                            true
                        }
                        Ok(None) => false,
                        Err(error) => {
                            tracing::warn!(
                                ?component,
                                %error,
                                "failed to park idle optional component to host RAM; falling back to unload"
                            );
                            false
                        }
                    }
                });
                if parked {
                    let total_freed = freed.saturating_add(vision_slots_freed);
                    return Ok(if total_freed > 0 {
                        crate::memory::ledger::ReclaimOutcome::Reclaimed(total_freed)
                    } else {
                        crate::memory::ledger::ReclaimOutcome::AtFloor
                    });
                }
            }
        }
    }
    // Unload whole (unified store, host-side reclaim, tight host RAM, or unparkable weights).
    match component {
        OptionalComponent::Drafter => served.borrow_mut().drafter = 0,
        OptionalComponent::Vision => served.borrow_mut().vision = 0,
    }
    let changes = ledgers.changes().clone();
    changes.change(|_| {
        family.unbind_optional(component);
        let cache = slot.borrow_mut().take_idle();
        slot.borrow_mut().unload();
        if component == OptionalComponent::Vision {
            resources.release_idle_vision_slots_now();
        }
        drop(cache);
    });
    let total_freed = freed.saturating_add(vision_slots_freed);
    Ok(if total_freed > 0 {
        crate::memory::ledger::ReclaimOutcome::Reclaimed(total_freed)
    } else {
        crate::memory::ledger::ReclaimOutcome::AtFloor
    })
}

impl ResidentRequest {
    pub(super) fn put_target(&mut self, state: SequenceState) {
        assert!(
            self.target.replace(state).is_none(),
            "invariant violated: target state already has an owner"
        );
    }

    pub(super) fn put_head(&mut self, state: SequenceState) {
        assert!(
            self.head.replace(state).is_none(),
            "invariant violated: head state already has an owner"
        );
    }

    pub(super) fn lane(&self, head: bool) -> Option<&SequenceState> {
        if head { self.head.as_ref() } else { self.target.as_ref() }
    }

    pub(super) fn lane_mut(&mut self, head: bool) -> &mut Option<SequenceState> {
        if head { &mut self.head } else { &mut self.target }
    }

    /// The rows this request's reservation holds past its target position.
    pub(super) fn unwritten_rows(&self) -> usize {
        let position = self.target.as_ref().map_or(0, SequenceState::position) as u64;
        usize::try_from(self.claim.rows().saturating_sub(position))
            .expect("invariant violated: a reservation's rows exceed the host's")
    }
}

/// Everything needed to make a request resident at a position without
/// recomputing the rows before it: both numerical sequence lanes and the
/// features of the media spans that straddle the position. It holds no
/// request's input: which path it represents is the prefix cache's record.
pub struct ResumeState {
    target: StateCheckpoint,
    head: Option<StateCheckpoint>,
    features: BTreeMap<String, FeatureRef>,
    boundary: Option<FeatureRef>,
    /// The sequence's tokens before its position.
    tokens: Rc<[crate::TokenId]>,
}

impl ResumeState {
    pub fn position(&self) -> usize {
        self.target.position()
    }

    /// The target store's checkpoint of the sequence.
    pub fn target(&self) -> &magnitude_state::StateCheckpoint {
        &self.target
    }

    /// Deepest row `<= bound` at which this state can be forked.
    /// Endpoint matches (`bound >= self.position()`) always succeed; interior
    /// forks (`bound < self.position()`) require a plain target-only state
    /// (no drafter head state, no boundary feature) whose target checkpoint is
    /// interior-forkable at `bound` (pure causal KV / retained window, no
    /// recurrent banks).
    pub fn forkable_at(&self, bound: usize) -> Option<usize> {
        let end = self.position();
        if bound >= end {
            return Some(end);
        }
        if bound == 0 || self.head.is_some() || self.boundary.is_some() {
            return None;
        }
        self.target.can_fork_interior_at(bound).then_some(bound)
    }
}

/// How urgently the domain's memory state asks for timed re-reads when idle
/// between flights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryStanding {
    /// No active shortage/wait/step and every bank holding is saturated.
    Settled,
    /// Calm state where at least one bank holding sits below saturation and can
    /// opportunistically reclaim room if another app releases RAM.
    Opportunity,
    /// Active shortage, refused claim waiting, or open growth step.
    Active,
}

/// Key for isolated pure-GQA MongrelKV prefix slabs retained inside
/// [`ExecutorDomain`] across requests. Cryptographically isolated by
/// `isolation_salt` (`mongrelkv:<sha256>` binding tenant + page + policy),
/// explicit placement `(pos_offset, n_tokens, captured_token_origin)`, and
/// `SHA-256` of any warmed `[0..pos_offset)` system-prompt prefix tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct IsolatedMongrelPrefixKey {
    pub(super) isolation_salt: String,
    pub(super) pos_offset: u32,
    pub(super) n_tokens: u32,
    pub(super) captured_token_origin: u32,
    pub(super) prefix_tokens_sha256: [u8; 32],
}

/// Bounded true-LRU cache of isolated pure-GQA MongrelKV [`StateCheckpoint`]s
/// (zero-copy slab reuse on repeated requests for the same verified page).
/// Participates in `StateSlabs` (`CacheKind::Prefix`) and synchronous
/// `make_prefix_reclaimer` eviction under memory pressure.
pub(super) struct IsolatedMongrelPrefixCache {
    max_entries: usize,
    entries: std::collections::VecDeque<(IsolatedMongrelPrefixKey, magnitude_state::StateCheckpoint)>,
}

impl IsolatedMongrelPrefixCache {
    const DEFAULT_MAX_ENTRIES: usize = 8;

    fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: std::collections::VecDeque::new(),
        }
    }

    pub(super) fn peek_position(&self, key: &IsolatedMongrelPrefixKey) -> Option<usize> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, cp)| cp.position())
    }

    pub(super) fn fork(&mut self, key: &IsolatedMongrelPrefixKey) -> Option<SequenceState> {
        let idx = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(idx)?;
        let forked = entry.1.fork();
        self.entries.push_back(entry);
        Some(forked)
    }

    pub(super) fn insert(
        &mut self,
        key: IsolatedMongrelPrefixKey,
        checkpoint: magnitude_state::StateCheckpoint,
    ) {
        if let Some(idx) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(idx);
        }
        self.entries.push_back((key, checkpoint));
        while self.entries.len() > self.max_entries {
            self.entries.pop_front();
        }
    }

    pub(super) fn evict_oldest(&mut self) -> bool {
        self.entries.pop_front().is_some()
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Single-owner memoized [`magnitude_cost_model::DecodePrice`] step evaluator:
/// keyed on `(measures_generation, bank_slots, live_steps)` so repeated
/// counterfactual evaluations across [`ExecutorDomain::value_cache`],
/// [`ExecutorDomain::serving_prior`], [`ExecutorDomain::expert_benefit`], and
/// [`ExecutorDomain::evaluate_drafter_yield`] (including `step_idle` right
/// after `step_boundary`) reuse one `DecodePrice` and memoized `HeldSlots`
/// step times without re-running `StreamedLayers::step_seconds`.
struct DecodePriceCache {
    measures_generation: u64,
    bank_slots: u64,
    live_steps: u64,
    price: Option<magnitude_cost_model::DecodePrice>,
    steps: Vec<(magnitude_cost_model::HeldSlots, f64)>,
}

impl DecodePriceCache {
    fn is_fresh(&self, measures_generation: u64, bank_slots: u64, live_steps: u64) -> bool {
        if self.measures_generation != measures_generation || self.bank_slots != bank_slots {
            return false;
        }
        if live_steps < self.live_steps {
            return false;
        }
        if self.live_steps < 16 {
            return live_steps == self.live_steps;
        }
        let stride = (self.live_steps / 8).clamp(1, 16);
        live_steps.saturating_sub(self.live_steps) < stride
    }
}

/// Initial and maximum backoff intervals for retrying bank growth after an
/// allocator refusal (`DeviceRefused`). Allows per-process budget APIs such as
/// WDDM `VK_EXT_memory_budget` (whose reported ceiling stays flat when an
/// external process exits) to recover smoothly via periodic single probes
/// without sawtoothing during active contention.
const INITIAL_REFUSAL_BACKOFF: std::time::Duration = std::time::Duration::from_secs(4);
const MAX_REFUSAL_BACKOFF: std::time::Duration = std::time::Duration::from_secs(16);

/// Half-life for decaying an observed `grow_expert_bank` setup pause so a
/// transient contention stall cannot permanently block partial regrowth once
/// contention subsides.
const GROW_PAUSE_HALF_LIFE_SECONDS: f64 = 10.0;

/// Non-bank memory currently held in a store (`held_now` minus bank slots,
/// bank tables, and records-pool spare granules). Invariant across the bank's
/// own shrinks and asynchronous pool block returns, so only genuine non-bank
/// releases (finished requests, evicted `Prefix` / `GraphSlots`) lower it.
fn non_bank_held(est: &crate::memory::ledger::Estimate) -> u64 {
    let bank_owned = est
        .cache_of(crate::memory::ledger::CacheKind::Bank)
        .saturating_add(est.cache_of(crate::memory::ledger::CacheKind::Table))
        .saturating_add(est.bank_spare());
    est.held_now().saturating_sub(bank_owned)
}

/// Snapshot of a store's ledger figures when a bank growth on that tier was
/// refused by the allocator (`BankResized::GrowthRefused` or partial
/// `BankResized::Grown { refused: Some(_), .. }`). Suppresses retrying growth
/// on that tier until non-bank memory is released (`non_bank_held` falls by at
/// least one block unit), `budget` genuinely rises above the high-water refusal
/// budget, actionable yielding `IdleClass` (`GraphSlots`) eviction can make
/// room, or the exponential probe backoff (`4s -> 8s -> 16s`) elapses.
#[derive(Clone, Copy, Debug)]
struct GrowthRefusal {
    non_bank_held: u64,
    budget: u64,
    ceiling_slots: u64,
    /// Whether retired `IdleClass` (`CacheKind::GraphSlots`) in this tier's
    /// store was already yielding to `Bank` when the refusal occurred. Only a
    /// `false -> true` valuation flip reopens the latch; an unchanged
    /// `true -> true` state stays latched to prevent a 70 ms per-token retry
    /// spin when `IdleClass` cannot satisfy the refused allocation.
    idle_class_yielded: bool,
    at: Instant,
    backoff: std::time::Duration,
}

impl GrowthRefusal {
    fn record(
        prev: Option<Self>,
        est: &crate::memory::ledger::Estimate,
        tier: crate::planning::BankTier,
        slots: u64,
        idle_bytes_in_store: u64,
        now: Instant,
    ) -> Self {
        let budget = match tier {
            crate::planning::BankTier::Host => est.pinned_budget(),
            crate::planning::BankTier::Bank => est.bank_budget(),
        };
        let backoff = prev.map_or(INITIAL_REFUSAL_BACKOFF, |p| {
            p.backoff.saturating_mul(2).min(MAX_REFUSAL_BACKOFF)
        });
        let prev_budget = prev.map_or(0, |p| p.budget);
        let ceiling_slots = prev.map_or(slots, |p| p.ceiling_slots.max(slots));
        let idle_class_yielded = idle_bytes_in_store > 0
            && est.cache_of(crate::memory::ledger::CacheKind::GraphSlots) > 0
            && est.graph_slots_yield_to_bank();
        Self {
            non_bank_held: non_bank_held(est),
            budget: budget.max(prev_budget),
            ceiling_slots,
            idle_class_yielded,
            at: now,
            backoff,
        }
    }

    /// Update the standing refusal watermark after a shrink or a partial growth
    /// that stopped at or below `ceiling_slots` (proving the refused cliff has
    /// not yet been crossed). Keeps `ceiling_slots` intact and preserves or
    /// escalates backoff so a bank shrink + WDDM budget snap-back cannot
    /// sawtooth back into the refused cliff.
    fn note_shrink(
        &mut self,
        est: &crate::memory::ledger::Estimate,
        tier: crate::planning::BankTier,
    ) {
        let budget = match tier {
            crate::planning::BankTier::Host => est.pinned_budget(),
            crate::planning::BankTier::Bank => est.bank_budget(),
        };
        self.budget = self.budget.max(budget);
    }

    fn note_partial_below_ceiling(
        &mut self,
        est: &crate::memory::ledger::Estimate,
        tier: crate::planning::BankTier,
        idle_bytes_in_store: u64,
        now: Instant,
    ) {
        let budget = match tier {
            crate::planning::BankTier::Host => est.pinned_budget(),
            crate::planning::BankTier::Bank => est.bank_budget(),
        };
        self.non_bank_held = non_bank_held(est);
        self.budget = self.budget.max(budget);
        self.idle_class_yielded = idle_bytes_in_store > 0
            && est.cache_of(crate::memory::ledger::CacheKind::GraphSlots) > 0
            && est.graph_slots_yield_to_bank();
        self.at = now;
        self.backoff = self.backoff.saturating_mul(2).min(MAX_REFUSAL_BACKOFF);
    }
}

fn effective_grow_pause_seconds(pause: Option<(f64, Instant)>, now: Instant) -> f64 {
    let Some((seconds, at)) = pause else {
        return 0.0;
    };
    if seconds <= 0.0 {
        return 0.0;
    }
    let age = now.saturating_duration_since(at).as_secs_f64();
    let decayed = seconds * 0.5_f64.powf(age / GROW_PAUSE_HALF_LIFE_SECONDS);
    if decayed < 1e-4 { 0.0 } else { decayed }
}
/// Native executor with no erased stage or executor type parameters. The
/// accepted map is vacant while that request's advance is in flight.
pub struct ExecutorDomain<F: ProgramFamily = NativeFamily> {
    execution: Rc<ExecutionPlan>,
    definition: Rc<ModelDefinition>,
    resources: Rc<AllocatedResources>,
    /// The arena's committed claim, taken as the domain is made and held
    /// for the load: its graph scratch and the target graphs' bound
    /// constants, with groups of one place. A group's places beyond it are
    /// its own class's ([`Self::open_group`]).
    arena: crate::memory::ledger::ArenaClaim,
    /// What the load allocated as it started that no holding names (its
    /// weights, tables, state and programs' storage): held for the load.
    _recorded: Vec<crate::memory::ledger::Claim>,
    /// Every open request's single-owner entry: prepared input, poison status,
    /// and (when resident) its ledger reservation, accepted target/head
    /// sequence states, token history, boundary, encoded image features, and
    /// round flags.
    requests: BTreeMap<RequestId, RequestEntry>,
    /// The priming boundary of the group provisioned last
    /// ([`Self::provision`]), which reserving it takes ([`Self::reserve`]).
    boundary: Option<FeatureRef>,
    /// The load's request slot: one request's opening reservation
    /// ([`request_slot_bytes`]), held for the domain's life. Reservations
    /// draw on it first (`memory::ledger::Ledger::reserve`).
    request_slot: crate::memory::ledger::Claim,
    /// The state slabs and the holdings over them on the device's ledger.
    state_slabs: state::StateSlabs,
    /// Watch for an asynchronous release in the state granule pool
    /// (`seismic::Pool::releasing()`): set to `Some(done)` whenever
    /// [`Self::release_yielded`] returns [`Yielded::Pending`] for the state
    /// pool, with `done` stored `true` by the pool's `wake_on_release`
    /// callback right before it wakes the owner. Consumed at the next
    /// [`Self::advance_state_pool_release`] or [`Self::release_yielded`].
    state_pool_release: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    domain: ResourceDomain,
    /// The device's memory reading, carried over from the load's startup.
    memory: RefCell<DeviceReader>,
    target_store: Rc<StateStore>,
    head_store: Option<Rc<StateStore>>,
    family: Rc<F>,
    /// Optional drafter head component lifecycle (absent, unloaded, bound,
    /// idle cache, or kept during open).
    head_component: serving_heap::OptionalSlot<ResidentHead>,
    /// Runtime drafter memory yield state (Trigger A sustained plain decode &
    /// Trigger B memory-rent counterfactual).
    drafter_yield: serving_heap::RuntimeDrafterYield,
    /// Optional vision encoder component lifecycle.
    vision_component: serving_heap::OptionalSlot<ResidentVision>,
    /// The latest reading's answer ([`MemoryProbe::answer`]): each store's
    /// generation at it, and the response the owner owes.
    answered: RefCell<Answered>,
    /// The steps queued behind the last flight: the rest of a chain, with
    /// the chain under way, or one successor, with their drafter primings
    /// (`queue`). They are the only work that holds bindings between
    /// flights, so every binding change resolves them first.
    queue: queue::Queue<F>,
    /// Whether `queue` currently holds queued steps whose launch bindings pin
    /// `StateStore` slab extents (checked by synchronous state reclaimers).
    queue_pinned: Rc<std::cell::Cell<bool>>,
    /// Owner-registered synchronous prefix evictor invoked by `PrefixReclaimer`
    /// during admission and idle relief (returns `true` if one unpinned prefix
    /// entry was evicted and its checkpoint dropped).
    prefix_evictor: Rc<RefCell<Option<PrefixEvictor>>>,
    /// Owner-registered synchronous prefix valuer queried after each eviction
    /// inside `make_prefix_reclaimer` so `ReliefBoundary::BankIdle` reclaim
    /// stops immediately once remaining retained prefixes outvalue `Bank`.
    prefix_valuer: Rc<RefCell<Option<PrefixValuer>>>,
    /// When the last target selection was read to the host.
    selection_read: Option<Instant>,
    target_timing: Option<TargetHostTiming>,
    /// Log each finished target step's host timing (read once at start).
    trace_host_steps: bool,
    /// The owner's planned successors of the group it submits next: the
    /// operations known to follow it before it finishes (a prompt's next
    /// prefill chunks). Consumed by that group's provisioning and the steps
    /// queued behind it (`behind`).
    planned: Vec<Operation>,
    /// What the load served since it opened, which its cache holdings are
    /// valued over (`ExecutorDomain::value_cache`).
    served: Rc<RefCell<serving_heap::Served>>,
    /// The service's measurement job's committed claim beside the model
    /// (`ExecutorDomain::claim_measurement_room`).
    measurement_claim: Option<state::MeasurementClaim>,
    /// The places and committed claims of the prompt-group class held
    /// beyond one place ([`Self::group_places`]), from the group's open to
    /// its close ([`Self::open_group`], [`Self::close_group`]): its
    /// device-side bytes on the device's ledger and its host bytes on host
    /// RAM's. None while groups hold one place.
    group_class: Option<state::GroupClass>,
    /// A closed group's class's bytes, the idle graph slots its pools hold
    /// beyond one place until they release them: cache
    /// (`memory::ledger::CacheKind::GraphSlots`), turned from its claims as
    /// it closed ([`Self::close_group`]): handed to the slots' release as
    /// it begins, and freed with them as it ends
    /// (`AllocatedResources::release_idle_slots`), or let go as a group's
    /// class takes the slots again ([`Self::open_group`]). What claims took
    /// of it in process releases until then ([`state::IdleClass::taken`]).
    idle_class: state::IdleClass,
    /// Set by `GraphSlotsReclaimer` when `IdleClass` (`CacheKind::GraphSlots`)
    /// should yield to a pending bank growth or claim but a pipelined flight
    /// prevented `self.quiet()`; cleared once `IdleClass` releases or becomes
    /// empty.
    wants_idle_class_gap: Rc<std::cell::Cell<bool>>,
    /// Device `(committed, budget)` watermark recorded when [`Self::provision`]
    /// steps a multi-place `GroupClass` (`places > 1`) down to `1` after a
    /// `provision_after_open` capacity refusal. While device committed bytes
    /// stay `>= wm_committed` and device budget stays `<= wm_budget`,
    /// `open_group_capped` caps `places` at `1` so subsequent chunks reuse the
    /// warm 1-place `IdleClass` instead of detaching it to retry an unfeasible
    /// multi-place upgrade.
    multi_place_stepdown_at: Option<(u64, u64)>,
    #[cfg(test)]
    test_parks_drafter_for_prefill: bool,

    /// Identity of the next target flight.
    next_flight: u64,
    host_turn: Option<in_flight::HostTurn>,
    /// The host's turns after verify passes, whose mean the regime prices a
    /// verify pass by ([`in_flight::VerifyTurns`]).
    verify_turns: in_flight::VerifyTurns,
    /// What the load is priced on once its warm-up ended
    /// ([`Self::measure_load`]); none before, so a warm-up's steps are not
    /// counted.
    measures: Option<LoadMeasures>,
    /// Incremented on every [`Self::measure_load`] call so cached derivations
    /// (`streamed_layers`, `decode_price_cache`) invalidate by construction.
    measures_generation: u64,
    /// Cached [`magnitude_cost_model::StreamedLayers`] built once per
    /// [`Self::measure_load`] instead of reconstructing `MissModel` on every
    /// flight boundary.
    streamed_layers: Option<magnitude_cost_model::StreamedLayers>,
    /// Lazily derived and cached MongrelKV [`HydrationTargetContract`] for this
    /// loaded decoder so hydrated opens do not re-derive `ModelStateLayout`.
    hydration_contract: RefCell<Option<Result<magnitude_state::mongrelkv::HydrationTargetContract, String>>>,
    /// Bounded true-LRU cache of isolated pure-GQA MongrelKV prefix slabs
    /// (`StateCheckpoint`s keyed by `(isolation_salt, pos_offset, n_tokens,
    /// captured_token_origin, prefix_tokens_sha256)`). Evicted synchronously by
    /// `make_prefix_reclaimer` under VRAM pressure and cleared on `Drop`.
    mongrel_prefix_slabs: Rc<RefCell<IsolatedMongrelPrefixCache>>,
    /// Single-owner memoized [`magnitude_cost_model::DecodePrice`] step cache
    /// shared across cache valuation, priors, and drafter-yield counterfactuals.
    decode_price_cache: RefCell<Option<DecodePriceCache>>,
    /// What expert bank resizes held the submitting thread.
    resize_held: ResizeHeld,
    /// A bank shrink began and its step, the next decode launch, has not
    /// launched: where decode graphs are recorded ahead (CUDA's), that
    /// launch records no graph, as every one it replays was recorded and
    /// kept as its slots were made; elsewhere it records its graphs at
    /// first use, as any new shape's.
    shrink_step: bool,
    /// Per-tier latch set when a bank growth is refused by the allocator
    /// (`BankResized::GrowthRefused` or `Grown { refused: Some(_), .. }`),
    /// preventing repeated failing allocation calls until memory is released or
    /// `free`/`budget` genuinely increases by at least one block unit.
    growth_refused: [Option<GrowthRefusal>; crate::planning::BankTier::COUNT],
    /// Observed one-time wall-time pause (seconds) and timestamp of the most
    /// recent clean (unrefused) bank growth per tier, decayed with age and used
    /// to amortize partial-grow admission against the ledger's `CacheKind::Bank`
    /// `Value::seconds_per_byte`.
    last_grow_pause: [Option<(f64, Instant)>; crate::planning::BankTier::COUNT],
    /// Setup pause measured when an in-flight bank growth began (`BankStep::Begun`),
    /// committed to `last_grow_pause` only when the growth finishes without
    /// allocator refusal (`BankResized::Grown { refused: None, .. }`).
    pending_grow_seconds: [Option<f64>; crate::planning::BankTier::COUNT],
    /// A cut of the expert bank begun beside a running chain, until the
    /// owner takes it ([`Self::take_running_release`]): the storage it
    /// resizes.
    running_release: Option<crate::planning::BankTier>,
    /// The thread it is made on owns its memory for its life: an owner's
    /// change of the scope begun on another panics.
    _owner: crate::memory::ledger::Owner,
    /// The domain's teardown, one change from its drop until this, its
    /// last field, drops: every free and record its fields make dropping is
    /// part of it.
    teardown: crate::memory::ledger::OpenChange,
}

/// A gap between flights the domain saw: no step of the expert bank runs
/// (`ElasticBank::in_gap`), so a group's places may be handed to it
/// (`ProgramFamily::hold_group`). Only the domain makes one
/// ([`ExecutorDomain::quiet`]); steps begin only on its thread, so one it
/// holds stays true until it begins a step.
#[derive(Clone, Copy, Debug)]
pub struct Quiet(());

impl<F: ProgramFamily> Drop for ExecutorDomain<F> {
    /// The queued steps are the one device work the domain owns: each is
    /// waited for and dropped before any field, so its waits on a streamed
    /// load's host are answered by a watcher that still serves (the
    /// family's bank, whose watcher answers nothing once it stops, drops
    /// with the fields). A queued step that faulted is nobody's outcome:
    /// the device is past it either way.
    fn drop(&mut self) {
        self.idle_class.revoke_reclaimers();
        self.head_component.revoke_reclaimers();
        self.vision_component.revoke_reclaimers();
        self.state_slabs.revoke_reclaimers();
        self.prefix_evictor.borrow_mut().take();
        self.prefix_valuer.borrow_mut().take();
        self.teardown = crate::memory::ledger::OpenChange::begin(self.resources.ledgers().changes());
        match self.conclude_chain() {
            Ok(()) => {}
            Err(DomainError::Device(error)) => {
                tracing::warn!("a queued step the dropped load never claimed faulted: {error}");
            }
            Err(error) => panic!("a queued step the dropped load never claimed: {error}"),
        }
        self.mongrel_prefix_slabs.borrow_mut().clear();
        self.target_store.invalidate_mongrelkv_device_cache();
    }
}

/// What every load prices its memory's decisions on
/// ([`ExecutorDomain::measure_load`]).
pub struct LoadMeasures {
    /// The load's costs on its executor's: every load waits for the
    /// executor's required figures before it serves, so they are never
    /// pending here; unavailable, and why, where nothing keeps them (a load
    /// without a kernel cache), when nothing the load would grow is worth
    /// anything known.
    pub costs: Result<LoadCosts, String>,
    /// A banked load's measures of its experts; none of a load without a
    /// bank, and only of one with.
    pub experts: Option<ExpertMeasures>,
}

/// What a load's own decisions are priced on of its executor's costs.
pub struct LoadCosts {
    /// The price of every launch of the load
    /// ([`magnitude_cost_model::LaunchPrices`]): what the load's workload
    /// prior is priced on (`ExecutorDomain::serving_prior`), a bank's growth
    /// and the drafter's worth, and the drafting controller's prices.
    pub prices: magnitude_cost_model::LaunchPrices,
}

impl LoadCosts {
    /// The costs of a load of `definition` planned as `planned`, as
    /// `resident` before any bank, on `costs`: its launch prices
    /// (`assessment::launch_prices`). The one derivation every load is
    /// priced by.
    pub fn of(
        definition: &magnitude_family_contracts::ModelDefinition,
        resident: &crate::ExecutionPlanDraft,
        planned: &crate::ExecutionPlanDraft,
        costs: &crate::assessment::ExecutorCosts,
    ) -> Result<Self, crate::assessment::AssessmentError> {
        Ok(Self { prices: crate::assessment::launch_prices(definition, resident, planned, costs)? })
    }
}

/// What every streamed load prices its experts' decisions on, each input in
/// its state (`assessment::Priced`): a decision whose input is pending runs
/// its policy that needs no cost until the measurement job stores it and the
/// load prices again ([`ExecutorDomain::measure_load`]). Its decode is
/// priced on the generic miss model beside what the load's own decode read
/// ([`ExecutorDomain::decode_price`]).
pub struct ExpertMeasures {
    /// Each streamed layer's lines on this executor, the host's the bank
    /// holds and the GPU's its kernels' costs price
    /// (`assessment::expert_lines`): the decode is priced along them,
    /// and the route's policy words are written from them. Until measured,
    /// every miss is served on the GPU's path, and the experts' slots target
    /// their ceiling (`ElasticBank::targets`).
    pub lines: crate::assessment::Priced<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>,
    /// The model store's read line the decode's file misses take, the
    /// measurement job's (`assessment::StreamedFigures`), which also prices
    /// a stored table's records.
    pub read: crate::assessment::Priced<magnitude_cost_model::ReadLine>,
    /// What a routed pass over each streamed layer's experts costs on this
    /// executor, which prices a prompt group's compute by its size and the
    /// passes its launches merge (`Stages::merge_sets`): until measured, a
    /// group merges by its reads alone.
    pub pass: crate::assessment::Priced<magnitude_cost_model::ExpertPass>,
    /// What a host tier's copy costs (`assessment::TierCopyCosts`): the
    /// blocks it takes over the link, the link's rate, and the device time
    /// it takes from work beside it; none without a host tier. Until
    /// measured, a copy takes a list's whole grid and a promotion's copy is
    /// priced at nothing.
    pub tier_copy: crate::assessment::Priced<Option<crate::assessment::TierCopyCosts>>,
    /// Each bank group's convert line in a decode barrier
    /// (`assessment::ConvertCosts`), none beside a host tier: until
    /// measured, the host lands every miss.
    pub convert: crate::assessment::Priced<Option<std::sync::Arc<[magnitude_cost_model::RecordLine]>>>,
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Each streamed layer's lines as the bank's load measured them
    /// (`ElasticBank::lines`); `None` of a load without a bank.
    pub fn expert_bank_lines(&self) -> Option<std::sync::Arc<[crate::assessment::BankLines]>> {
        self.family.expert_bank().map(ElasticBank::lines)
    }

    /// What the load's graphs cost serving so far: graphs recorded and
    /// replays that updated a graph's parameters to the storage they ran on,
    /// of its own plans beside other loads on the device
    /// (`seismic::NativeGraphFamily::graph_replays`).
    pub fn graph_replays(&self) -> seismic::GraphReplays {
        self.family.graph_replays()
    }

    /// [`Self::graph_replays`] by family.
    pub fn family_graph_replays(&self) -> Vec<(&'static str, seismic::GraphReplays)> {
        self.family.family_graph_replays()
    }

    /// The expert bank's cover ([`ExpertCover`]) as now, which its
    /// residency carries too (`ExpertResidency::cover`); none without an
    /// elastic bank. It moves as the bank's watcher reads, with no holding
    /// moving: the census publishes it on its own change.
    pub fn expert_cover(&self) -> Option<ExpertCover> {
        self.family.expert_bank().map(|bank| bank.cover())
    }

    /// Wait until the expert bank's cover reads nothing
    /// (`ElasticBank::wait_covered`); at once without a bank.
    pub fn wait_expert_cover(&self) -> Result<(), DomainError> {
        self.family.expert_bank().map_or(Ok(()), |bank| bank.wait_covered())
    }

    /// The expert bank's resizes so far ([`ExpertResizes`]).
    pub fn expert_resizes(&self) -> ExpertResizes {
        let held = &self.resize_held;
        ExpertResizes { begun: held.begun, running: held.runs(), advances: held.advances }
    }

    /// The expert bank's targets now ([`ExpertTargets`]); none without a
    /// bank.
    pub fn expert_targets(&self) -> Result<Option<ExpertTargets>, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            return Ok(None);
        };
        let targets = self.derived_targets(bank)?;
        let of = |holding: BankHolding| {
            targets.iter().find(|target| target.holding == holding).map(|target| target.target)
        };
        let slots = of(BankHolding::Experts).expect("invariant violated: an expert bank without its experts' target");
        Ok(Some(ExpertTargets { slots, host: of(BankHolding::Host) }))
    }

    /// `read` of each of `bank`'s holdings beside its derived target, at
    /// the ledgers' room now (`experts::derived::derive_with_device_reserve`):
    /// the one derivation the bank follows (`Self::next_bank_move`) and the
    /// domain reports ([`Self::derived_targets`]). Reserves any parked
    /// drafter's device bytes out of `grow_room` so the elastic bank does not
    /// blindly expand into a temporarily parked drafter's VRAM footprint.
    fn derive_bank<R>(
        &self,
        bank: &dyn ElasticBank,
        read: impl FnOnce(&[(&crate::experts::derived::HoldingTarget<'_>, u64)]) -> R,
    ) -> Result<R, DomainError> {
        let mut holdings = bank.targets()?;
        let pending_idle_class = if self.wants_idle_class_gap.get() {
            let dev_est = self.resources.ledgers().of(crate::planning::BankTier::Bank).estimate();
            if dev_est.graph_slots_yield_to_bank() {
                self.idle_class
                    .bytes()
                    .min(dev_est.cache_of(crate::memory::ledger::CacheKind::GraphSlots))
            } else {
                0
            }
        } else {
            0
        };
        attach_bank_physical_headroom(
            self.resources.ledgers(),
            bank,
            self.domain.device().device_local_headroom(),
            pending_idle_class,
            &mut holdings,
        );
        let reserve = self.head_component.parked_bytes();
        Ok(read(&crate::experts::derived::derive_with_device_reserve(
            self.resources.ledgers(),
            &holdings,
            reserve,
        )))
    }

    /// Each of `bank`'s holdings beside its derived target, as the bank
    /// follows it ([`Self::derive_bank`]).
    fn derived_targets(
        &self,
        bank: &dyn ElasticBank,
    ) -> Result<Vec<crate::experts::derived::DerivedTarget>, DomainError> {
        derived_targets_for(
            self.resources.ledgers(),
            bank,
            self.domain.device().device_local_headroom(),
            self.head_component.parked_bytes(),
        )
    }

    /// The device's graph budget (`seismic::Device::graph_budget`) and what
    /// it costs in memory: what the families' live slots hold recorded.
    pub fn graph_budget(&self) -> (seismic::GraphCensus, seismic::GraphBytes) {
        let device = self.domain.device();
        let budget = device.graph_budget();
        let bytes = device.graph_cost().bytes(budget).expect("a device's graph budget's memory fits u64");
        (budget, bytes)
    }

    /// The load's expert bank, as planned; `None` of a load whose experts
    /// are held whole.
    pub fn expert_bank_plan(&self) -> Option<&crate::ExpertBankPlan> {
        self.execution.load().expert_bank()
    }

    /// The storage `holding` of the load's expert bank lies in, which its
    /// resizes are of (`ElasticBank::holding_storage`).
    pub fn expert_holding_storage(&self, holding: BankHolding) -> Result<crate::planning::BankTier, DomainError> {
        self.family
            .expert_bank()
            .unwrap_or_else(|| panic!("invariant violated: {holding:?} of a load without an expert bank"))
            .holding_storage(holding)
    }

    /// What the load's weight cap bounds, by the owner of each byte
    /// (`ModelLoadPlan::weight_owners`).
    pub fn weight_owners(&self) -> Result<Vec<(&'static str, u64)>, String> {
        self.execution.load().weight_owners()
    }

    /// From now on, price the load by `measures`, and measure what its
    /// decode does of its experts by them, in place of what it was priced
    /// by before: its warm-up has ended, or the executor's stored costs have
    /// changed since. Between flights (the bindings prove none is on the
    /// device), so every step is recorded and priced by the measures it ran
    /// under, and the bank's device-side pricing changes under no step in
    /// flight. Its one fallible part, the tier copy's grid, is written
    /// before anything is priced: a refusal is the caller's error and
    /// changes nothing. Measures of experts a load without a bank holds, or
    /// none of a bank's, are an invariant violation.
    ///
    /// The load's serving rates start at the prior the first measures with
    /// a step price (`serving_rates`): a load priced while its costs were
    /// pending takes no room for what they would price, and takes it once
    /// it is priced again on them.
    pub fn measure_load(
        &mut self,
        measures: LoadMeasures,
        _between_flights: &mut StateBindings,
    ) -> Result<(), DomainError> {
        match (&measures.experts, self.family.expert_bank()) {
            (None, None) => {}
            (Some(experts), Some(bank)) => {
                tracing::info!(
                    read = experts.read.why().as_deref().unwrap_or("measured"),
                    lines = experts.lines.why().as_deref().unwrap_or("measured"),
                    pass = experts.pass.why().as_deref().unwrap_or("measured"),
                    tier_copy = experts.tier_copy.why().as_deref().unwrap_or("measured"),
                    convert = experts.convert.why().as_deref().unwrap_or("measured"),
                    "the experts are priced"
                );
                if let Some(Some(costs)) = experts.tier_copy.measured() {
                    bank.tier_copy(costs)?;
                }
                let prices = measures.costs.as_ref().ok().map(|costs| costs.prices.clone());
                bank.price(experts.lines.measured().cloned(), experts.pass.measured().cloned(), prices);
                if let Some(Some(lines)) = experts.convert.measured() {
                    bank.device_convert(lines);
                }
            }
            (None, Some(_)) => panic!("invariant violated: a banked load priced without its experts' measures"),
            (Some(_), None) => panic!("invariant violated: expert measures of a load without a bank"),
        }
        tracing::info!(costs = measures.costs.as_ref().err().map_or("measured", String::as_str), "the load is priced");
        self.streamed_layers = match (measures.experts.as_ref().and_then(|e| e.lines.measured()), self.family.expert_bank()) {
            (Some(lines), Some(bank)) => Some(bank.streamed_layers(lines.clone())),
            _ => None,
        };
        self.measures_generation += 1;
        self.invalidate_decode_price_cache();
        self.measures = Some(measures);
        Ok(())
    }

    /// The load's costs; none before [`Self::measure_load`], or where
    /// nothing keeps them.
    fn load_costs(&self) -> Option<&LoadCosts> {
        self.measures.as_ref().and_then(|measures| measures.costs.as_ref().ok())
    }

    /// The price of every launch of the load, the one snapshot every price
    /// of it reads; none before [`Self::measure_load`], or where nothing
    /// keeps its costs.
    pub fn launch_prices(&self) -> Option<&magnitude_cost_model::LaunchPrices> {
        self.load_costs().map(|costs| &costs.prices)
    }

    /// The measures of the load's experts; none before
    /// [`Self::measure_load`], or without a bank.
    fn expert_measures(&self) -> Option<&ExpertMeasures> {
        self.measures.as_ref().and_then(|measures| measures.experts.as_ref())
    }

    /// The device the domain charges.
    #[cfg(test)]
    pub(crate) fn device(&self) -> &seismic::Device {
        self.domain.device()
    }

    /// The arena's committed claim beside its terms: the claim's bytes,
    /// what its allocations charged and the target graphs' bound constants
    /// held now.
    #[cfg(test)]
    pub(crate) fn arena_terms(&self) -> (u64, u64, u64) {
        let constants = self.family.target_constant_bytes().expect("the target's constants fit u64");
        (self.arena.bytes(), self.arena.allocated(), constants)
    }

    /// The landings the device has converted.
    #[cfg(test)]
    pub(crate) fn device_landed(&self) -> u64 {
        self.family.expert_bank().map_or(0, |bank| bank.device_landed())
    }

    /// The decode steps begun while the bank was whole, which ran its
    /// resident forms.
    #[cfg(test)]
    pub(crate) fn resident_decodes(&self) -> u64 {
        self.family.expert_bank().map_or(0, |bank| bank.resident_decodes())
    }

    /// Each streamed layer's lines in their state; none before
    /// [`Self::measure_load`].
    pub fn expert_lines(&self) -> Option<&crate::assessment::Priced<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>> {
        self.expert_measures().map(|measures| &measures.lines)
    }

    /// The load's decode step as its experts' decisions price it now
    /// ([`magnitude_cost_model::DecodePrice`]): its variant's routing
    /// calibrated by the decode it counted, at that decode's mean rows and
    /// context, on the step of those rows there in each form; before it
    /// counted a step, the generic model's routing alone, at one row at the
    /// start of its context (`DecodePrice::prior`), so every decision is
    /// priced from the load's first boundary. None before its lines, read
    /// line and step are measured.
    pub(super) fn invalidate_decode_price_cache(&self) {
        *self.decode_price_cache.borrow_mut() = None;
    }

    /// Ensure [`Self::decode_price_cache`] matches `(measures_generation,
    /// bank.slots())` and a fresh `bank.live_steps()` snapshot, refreshing
    /// `DecodePrice` at most once per regime/cadence.
    ///
    /// Structural changes (`measures_generation`, `bank.slots()`) and the first
    /// 16 counted steps always refresh immediately. Beyond 16 steps,
    /// `LiveDecode` is a cumulative running mean whose shift per step is
    /// `< 1 / live_steps`, so refreshing every `(cached / 8).clamp(1, 16)`
    /// steps eliminates multi-millisecond per-token `StreamedLayers`
    /// re-simulation on every decode boundary while keeping `Value::recompute`
    /// exact on live `bank_uses` and ledger room every step.
    fn ensure_decode_price_cache(&self) -> Result<bool, DomainError> {
        let Some(bank) = self.family.expert_bank() else {
            return Ok(false);
        };
        let key = (self.measures_generation, bank.slots(), bank.live_steps());
        let needs_refresh = self
            .decode_price_cache
            .borrow()
            .as_ref()
            .is_none_or(|c| !c.is_fresh(key.0, key.1, key.2));
        if needs_refresh {
            let price = self.decode_price()?;
            *self.decode_price_cache.borrow_mut() = Some(DecodePriceCache {
                measures_generation: key.0,
                bank_slots: key.1,
                live_steps: key.2,
                price,
                steps: Vec::new(),
            });
        }
        Ok(self
            .decode_price_cache
            .borrow()
            .as_ref()
            .is_some_and(|c| c.price.is_some()))
    }

    /// Memoized `DecodePrice::step(held).total_seconds` keyed on
    /// `(measures_generation, bank.slots(), bank.live_steps())`.
    /// Returns `Ok(None)` when `decode_price()` is unavailable (no bank or
    /// unmeasured load).
    pub(super) fn decode_step_seconds(
        &self,
        held: &magnitude_cost_model::HeldSlots,
    ) -> Result<Option<f64>, DomainError> {
        if !self.ensure_decode_price_cache()? {
            return Ok(None);
        }
        let mut guard = self.decode_price_cache.borrow_mut();
        let cache = guard.as_mut().expect("populated above");
        let price = cache.price.as_ref().expect("checked above");
        if let Some((_, seconds)) = cache.steps.iter().find(|(k, _)| k == held) {
            return Ok(Some(*seconds));
        }
        let seconds = price.step(held).total_seconds;
        cache.steps.push((held.clone(), seconds));
        Ok(Some(seconds))
    }

    /// Memoized `DecodePrice::depth()` keyed on the same cache as
    /// [`Self::decode_step_seconds`], returning `Ok(None)` when unpriced.
    pub(super) fn decode_price_depth(&self) -> Result<Option<u32>, DomainError> {
        if !self.ensure_decode_price_cache()? {
            return Ok(None);
        }
        Ok(self
            .decode_price_cache
            .borrow()
            .as_ref()
            .and_then(|c| c.price.as_ref())
            .map(magnitude_cost_model::DecodePrice::depth))
    }

    pub(crate) fn decode_price(&self) -> Result<Option<magnitude_cost_model::DecodePrice>, DomainError> {
        let (Some(measures), Some(bank)) = (self.measures.as_ref(), self.family.expert_bank()) else {
            return Ok(None);
        };
        let Some(experts) = measures.experts.as_ref() else {
            return Ok(None);
        };
        let measured = (experts.lines.measured(), experts.read.measured(), measures.costs.as_ref().ok().map(|costs| &costs.prices));
        let (Some(lines), Some(&read), Some(prices)) = measured else {
            return Ok(None);
        };
        let step = |rows: u32, depth: u32| {
            prices.launch(rows, depth).map_err(|error| DomainError::invariant(format!("the decode step: {error}")))
        };
        let layers = match &self.streamed_layers {
            Some(cached) => cached.clone(),
            None => bank.streamed_layers(lines.clone()),
        };
        Ok(Some(match bank.live() {
            Some(live) => {
                let live_rows = live.rows.round().max(1.0) as u32;
                let mut compute = step(live_rows, live.depth)?;
                if let Some(plan) = self.expert_bank_plan() {
                    if !bank.all_whole_published() && !plan.whole_at(bank.slots()) {
                        if let Some(measured) = bank.measured() {
                            if let Some(terms) = measured.terms_for(measured.verifying, measured.depth) {
                                let measured_rows = (1 + measured.depth) as u32;
                                // Calibrate `compute.streamed` with the actual measured streamed
                                // compute wall time (excluding miss I/O), scaled by the analytical
                                // ratio when mixed verify/plain passes shift `live_rows` relative
                                // to `measured_rows`, capturing real streamed/self-gated overhead
                                // without double-counting misses or altering `compute.resident`.
                                if terms.compute.is_finite() {
                                    let measured_prior = if measured_rows == live_rows {
                                        compute.streamed
                                    } else {
                                        step(measured_rows, live.depth)?.streamed
                                    };
                                    if measured_prior > 0.0 && terms.compute > measured_prior {
                                        compute.streamed *= terms.compute / measured_prior;
                                    }
                                }
                            }
                        }
                    }
                }
                magnitude_cost_model::DecodePrice::new(layers, live, read, compute)
            }
            None => magnitude_cost_model::DecodePrice::prior(layers, 1., read, step(1, 0)?),
        }))
    }

    /// What a routed pass over each streamed layer's experts costs, in its
    /// state; none before [`Self::measure_load`], or without a bank.
    pub fn expert_pass(&self) -> Option<&crate::assessment::Priced<magnitude_cost_model::ExpertPass>> {
        self.expert_measures().map(|measures| &measures.pass)
    }

    /// A gap between flights ([`Quiet`]): none while a step of the expert
    /// bank runs; always without a bank.
    fn quiet(&self) -> Option<Quiet> {
        self.family.expert_bank().is_none_or(|bank| bank.in_gap()).then_some(Quiet(()))
    }

    /// The epoch a launch submitted now is timed across ([`LaunchEpoch`]);
    /// none while an expert bank resize runs.
    fn launch_epoch(&self) -> Option<LaunchEpoch> {
        (!self.resize_held.runs()).then(|| LaunchEpoch {
            graphs: self.domain.device().graph_replays().recorded,
            resizes: self.resize_held.begun,
            cover: self.expert_cover(),
        })
    }

    /// Whether a launch submitted at `epoch` finishing now was timed alone,
    /// and whether the bank's cover read beside it.
    fn timed(&self, epoch: Option<LaunchEpoch>) -> Timed {
        match epoch {
            Some(epoch) if self.launch_epoch() == Some(epoch) => match epoch.cover {
                Some(ExpertCover { reading: true, .. }) => Timed::Covering,
                _ => Timed::Settled,
            },
            _ => Timed::Untimed,
        }
    }
}

/// Whether a completed step of `work` has its decode counted by a load
/// measuring its experts by `experts`: not before
/// [`ExecutorDomain::measure_load`], only a banked load's, and only generation's (a prompt's
/// rows, even in the decode form, are no decode step its decisions price).
fn recording(experts: Option<&ExpertMeasures>, work: crate::operation::LaunchWork) -> Option<crate::experts::Recording> {
    experts.filter(|_| work == crate::operation::LaunchWork::Generation).map(|_| crate::experts::Recording)
}

/// The expert bank's resizes: how many began so far, whether one runs now,
/// and the flight boundaries that advanced a running one so far. A reading
/// equal across a span with none running at either end saw no resize in
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertResizes {
    pub begun: u64,
    pub running: bool,
    pub advances: u64,
}

impl ExpertResizes {
    /// Whether one resize ran from this reading through `after` and a
    /// flight boundary advanced it between them: none began between them
    /// and one runs at both ends. A resize ends only by its advances, so
    /// one advanced across a span is on its way to its end, though the
    /// slots it changes change only as it installs or joins them.
    pub fn advanced_to(self, after: Self) -> bool {
        self.running && after.running && self.begun == after.begun && after.advances > self.advances
    }
}

/// The slots the expert bank's experts and its host tier (none without
/// one) follow now: each holding's derived target, at the decode's price
/// and its store's room (`experts::derived::derive`). The bank resizes
/// toward them, so a bank whose targets move may turn back on a resize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertTargets {
    pub slots: u64,
    pub host: Option<u64>,
}

/// The expert bank's cover (a host tier with a record for every expert,
/// read in behind every step's reads): how many times its reads began so
/// far, counting the bank's open, and whether they run now. A reading
/// equal across a span with none running at either end saw no cover read
/// in it. A bank with no tier that covers its experts reads none once its
/// first turn publishes so.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExpertCover {
    pub begun: u64,
    pub reading: bool,
}

impl ExpertCover {
    /// The cover after `changes` starts and ends of its reads, reading as
    /// the bank opens.
    pub(crate) fn after(changes: u64) -> Self {
        Self { begun: changes / 2 + 1, reading: changes % 2 == 0 }
    }
}

/// What reads memory for the domain: the device's reader and ledgers, and
/// whether a bank resize runs. None of the program family's, which each
/// reading is handed its expert bank from: a chain's encoding reads memory
/// through it while it holds the family ([`ExecutorDomain::submit_chain`]).
struct MemoryProbe<'d> {
    memory: &'d RefCell<DeviceReader>,
    ledgers: &'d crate::memory::ledger::DeviceLedgers,
    answered: &'d RefCell<Answered>,
    resizing: bool,
}

/// The stores `ledgers` reach, each once: the device's own, and host RAM's
/// where it is a store apart.
fn stores(ledgers: &crate::memory::ledger::DeviceLedgers) -> impl Iterator<Item = &crate::memory::ledger::Ledger> {
    let (device, host) = (ledgers.device(), ledgers.host());
    std::iter::once(device).chain((host.store() != device.store()).then_some(host))
}

/// What the latest reading's answer left ([`MemoryProbe::answer`]): each
/// store's generation at it, before its response moved the ledger (what a
/// resize begun on it names, [`ExecutorDomain::sizing_terms`]), and the
/// response the owner has yet to carry out, every store's merged, cache
/// yielding already taken.
#[derive(Default)]
struct Answered {
    generations: Vec<(seismic::StoreIdentity, u64)>,
    owed: Option<MemoryResponse>,
}

/// One store's answer to its reading ([`MemoryProbe::answer`]).
struct StoreAnswer<'d> {
    ledger: &'d crate::memory::ledger::Ledger,
    generation: u64,
    shortage: Option<crate::memory::shortage::Shortage>,
    /// What its shortage's relief left the owner: the cache it shed, which
    /// each holder frees at the next boundary, and the requests to preempt.
    owed: crate::memory::ledger::Owed,
}

/// Attach single-owner live physical reserve headroom/excess onto the first
/// `BankTier::Bank` holding in `holdings` (excluding any `pending_idle_class`
/// already waiting for a quiet gap to detach).
fn attach_bank_physical_headroom(
    ledgers: &crate::memory::ledger::DeviceLedgers,
    bank: &dyn ElasticBank,
    live_device_local: Option<seismic::DeviceLocalHeadroom>,
    pending_idle_class: u64,
    holdings: &mut [crate::experts::derived::HoldingTarget<'_>],
) {
    let bank_est = ledgers.of(crate::planning::BankTier::Bank).estimate();
    let Some(mut room) = crate::experts::derived::bank_physical_headroom(
        &bank_est,
        bank.records_releasing(crate::planning::BankTier::Bank),
        live_device_local,
    ) else {
        return;
    };
    if pending_idle_class > 0 {
        room.excess = room.excess.saturating_sub(pending_idle_class);
    }
    if let Some(target) = holdings
        .iter_mut()
        .find(|target| target.tier == crate::planning::BankTier::Bank && target.device_headroom.is_none())
    {
        target.device_headroom = Some(room);
    }
}

/// Each of `bank`'s holdings beside its derived target, as the bank follows
/// it (`experts::derived::derive_with_device_reserve`).
fn derived_targets_for(
    ledgers: &crate::memory::ledger::DeviceLedgers,
    bank: &dyn ElasticBank,
    live_device_local: Option<seismic::DeviceLocalHeadroom>,
    device_growth_reserve: u64,
) -> Result<Vec<crate::experts::derived::DerivedTarget>, DomainError> {
    let mut holdings = bank.targets()?;
    attach_bank_physical_headroom(ledgers, bank, live_device_local, 0, &mut holdings);
    Ok(crate::experts::derived::derive_with_device_reserve(ledgers, &holdings, device_growth_reserve)
        .iter()
        .map(|(target, slots)| crate::experts::derived::DerivedTarget {
            holding: target.holding,
            store: ledgers.of(target.tier).store(),
            held: target.at,
            target: *slots,
            block: target.shape.block_bytes(),
        })
        .collect())
}

/// Whether `operations` require the optional drafter head to be bound on the
/// device (either a `Head` lane launch or a `Target` forward that primes or
/// chains into the head on-device).
pub fn operations_require_head(operations: &[Operation]) -> bool {
    operations.iter().any(|operation| match operation {
        Operation::Head { .. } => true,
        Operation::Forward { prime: Some(prime), .. } if !prime.tokens.is_empty() => true,
        Operation::Forward { chain: Some(_), .. } => true,
        _ => false,
    })
}

impl<'d> MemoryProbe<'d> {
    /// The domain's probe, of its parts apart from the program family.
    fn of(memory: &'d RefCell<DeviceReader>, ledgers: &'d crate::memory::ledger::DeviceLedgers, answered: &'d RefCell<Answered>, held: &ResizeHeld) -> Self {
        Self { memory, ledgers, answered, resizing: held.runs() }
    }

    /// The one answer to a reading (design §3.3): each store's real
    /// shortage at it judged once (`memory::ledger::Ledger::shortage`), its
    /// relief plan carried out whole at once (`Ledger::execute`: its cache
    /// yields, each holder freeing it at the next boundary), and the rest
    /// of every store's response, its preemptions among it, merged into
    /// what the owner
    /// owes, which it carries out in order at its next reading
    /// ([`ExecutorDomain::read_memory`]). Each store's generation at the
    /// reading is kept for the resizes begun on it. Whichever event read,
    /// a flight boundary or a pressure event beside a running chain, this
    /// is the one consumer of the shortage's answer. Its plans preempt none
    /// but `evictable`, the requests the owner can evict now, so the owner
    /// carries out every plan it is owed.
    fn answer(
        &self,
        evictable: &std::collections::BTreeSet<RequestId>,
        boundary: crate::memory::ledger::ReliefBoundary,
        targets: impl FnOnce() -> Vec<crate::experts::derived::DerivedTarget>,
    ) -> Vec<StoreAnswer<'d>> {
        let traced = tracing::enabled!(target: MEMORY_TRACE, tracing::Level::DEBUG);
        let answers = stores(self.ledgers)
            .map(|ledger| {
                // The reading's generation, before its response moves the
                // ledger: what a resize that follows its target names.
                let generation = ledger.generation();
                let mut shortage = ledger.shortage(evictable);
                // Carry out every relief plan's cache yields at `boundary`:
                // synchronously at `Idle`, or logically at `InFlight` so the
                // owner thread never blocks on `BankReclaimer::reclaim` while
                // a flight is active; any requests named are in `evictable`
                // and are preempted by the owner on return.
                let owed = match shortage.as_mut().and_then(|shortage| shortage.response.relief.take()) {
                    Some(plan) => ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, boundary)),
                    None => crate::memory::ledger::Owed::default(),
                };
                StoreAnswer { ledger, generation, shortage, owed }
            })
            .collect::<Vec<_>>();
        let mut answered = self.answered.borrow_mut();
        answered.generations = answers.iter().map(|answer| (answer.ledger.store(), answer.generation)).collect();
        for StoreAnswer { ledger, generation, shortage, owed: relieved } in &answers {
            let Some(shortage) = shortage else { continue };
            tracing::info!(
                store = ?ledger.store(),
                generation,
                cause = ?shortage.cause,
                yielded = relieved.yielded,
                admission_waits = shortage.response.admission_waits,
                preempt = relieved.preempt.len(),
                unload = shortage.response.unload,
                "a real memory shortage"
            );
            let owed = answered.owed.get_or_insert_with(MemoryResponse::default);
            owed.admission_waits |= shortage.response.admission_waits;
            owed.preempt.extend(relieved.preempt.iter().copied());
            owed.unload |= shortage.response.unload;
        }
        drop(answered);
        if traced {
            // Derive bank targets after synchronous relief has executed so
            // `bank_slots` and `bank_target` match the post-relief estimate.
            let targets = targets();
            for StoreAnswer { ledger, generation, shortage, owed } in &answers {
                let estimate = ledger.estimate();
                let held = |holding| targets.iter().find(|target| target.holding == holding && target.store == ledger.store());
                let (experts, host) = (held(BankHolding::Experts), held(BankHolding::Host));
                tracing::debug!(
                    target: MEMORY_TRACE,
                    store = ?ledger.store(),
                    generation,
                    budget = estimate.budget(),
                    supply = estimate.supply(),
                    committed = estimate.committed(),
                    cache = estimate.cache(),
                    bank_cache = estimate.cache_of(crate::memory::ledger::CacheKind::Bank),
                    other_cache = estimate.cache() - estimate.cache_of(crate::memory::ledger::CacheKind::Bank),
                    // Zero where no weight cap bounds the store.
                    cap = estimate.cap().unwrap_or(0),
                    free = estimate.free(),
                    others = estimate.others(),
                    nonresident = estimate.nonresident(),
                    unobserved_resident = estimate.unobserved_resident(),
                    unobserved_readings = estimate.unobserved_readings(),
                    accounting_violations = estimate.accounting_violations(),
                    pressure_lost = ledger.pressure_lost(),
                    unwired_shortfall = estimate.unwired_shortfall(),
                    unwired_readings = estimate.unwired_readings(),
                    // Zero where no wired ceiling bounds the store.
                    wired_limit = estimate.wired_limit().unwrap_or(0),
                    wire_count = estimate.wire_count().unwrap_or(0),
                    allocated = estimate.allocated(),
                    guarantee = estimate.guarantee(),
                    pending = estimate.pending(),
                    short = shortage.is_some(),
                    yielded = owed.yielded,
                    bank_slots = experts.map_or(0, |target| target.held),
                    bank_target = experts.map_or(0, |target| target.target),
                    // The least the bank shrinks by; zero where no bank holds
                    // experts in the store.
                    bank_block = experts.map_or(0, |target| target.block),
                    host_slots = host.map_or(0, |target| target.held),
                    host_target = host.map_or(0, |target| target.target),
                    "memory read"
                );
            }
        }
        answers
    }

    /// [`ExecutorDomain::observe_memory`], beside `bank`. Returns empty domain
    /// readings if the driver's memory query fails transiently (matching
    /// `ShardedMeshExecutor::observe_memory`).
    fn observe(&self, bank: Option<&dyn ElasticBank>) -> Vec<DomainReading> {
        let _rises = bank.map(|bank| bank.hold_rises());
        match self.memory.borrow_mut().refresh_reconciled(self.ledgers.host()) {
            Ok(readings) => readings,
            Err(error) => {
                tracing::warn!(
                    device = %self.memory.borrow().device().info().selector(),
                    error = %error,
                    "memory observation failed transiently; returning empty domain readings"
                );
                Vec::new()
            }
        }
    }

    /// The device's ledgers read from a sample taken now, beside `bank`
    /// (`DeviceReader::read_at_event_after`): whether one stood, and so was read.
    fn read(&self, bank: Option<&dyn ElasticBank>, after_idle: bool) -> bool {
        let _rises = bank.map(|bank| bank.hold_rises());
        self.memory.borrow().read_at_event_after(self.ledgers, after_idle).is_some()
    }

    /// What the expert bank's store yields between a chain's submissions
    /// (`ExpertBank::release_running`): where an OS pressure event came
    /// since the last reading (`DeviceReader::pressured`), the ledgers read
    /// now and the reading answered ([`Self::answer`]), and the bank's
    /// share of the cache the answer yielded. Cache of every kind yields in
    /// rank order; only the bank's can be cut beside the chain, and only its
    /// share is: what the shortage took of the other kinds their holders
    /// free at the next boundary (`ExecutorDomain::release_yielded`), so
    /// nothing is released twice, and the rest of the response is owed to
    /// the owner's next reading. Each submission is an own change the next
    /// boundary reads; between them only another program's pressure is
    /// news. None while a bank resize runs (its advance is a boundary's, and
    /// the bank begins no cut beside it), with no pressure event since,
    /// where a change beside the sample deferred the reading (the pressure
    /// stays owed to the next), or where the answer took none of the bank's
    /// cache.
    fn running_pressure(
        &self,
        bank: &dyn ElasticBank,
    ) -> Option<RunningPressure> {
        let reader = self.memory.borrow();
        if self.resizing || !reader.pressured() {
            return None;
        }
        drop(reader);
        if !self.read(Some(bank), false) {
            self.memory.borrow().repress();
            return None;
        }
        let tier = bank.holding_storage(BankHolding::Experts).expect("an expert bank holds its experts");
        let ledger = self.ledgers.of(tier);
        let bank_cache = || ledger.estimate().cache_of(crate::memory::ledger::CacheKind::Bank);
        let before = bank_cache();
        // Beside a running chain the owner evicts nothing: the answer's
        // relief preempts no request and records logical yields so
        // `release_running` shrinks beside the chain without blocking on
        // active steps.
        drop(self.answer(
            &std::collections::BTreeSet::new(),
            crate::memory::ledger::ReliefBoundary::InFlight,
            || derived_targets_for(self.ledgers, bank, None, 0).unwrap_or_default(),
        ));
        match before - bank_cache() {
            0 => None,
            bytes => Some(RunningPressure { bytes }),
        }
    }
}

/// A reading of memory at an owner's event ([`ExecutorDomain::read_memory`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryReading {
    /// A change of ours off the owner's thread stood beside the sample
    /// (`memory::ledger::Sample::try_now`): nothing was read nor answered.
    /// Its completion wakes the owner, whose step reads then.
    Beside,
    Read(MemoryRead),
}

/// A reading taken and answered: what reading took, the ledgers'
/// generation right after it (`ExecutorDomain::memory_generation`), before
/// any response, and the response left for the owner, none where no store
/// is short anew.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRead {
    pub cost: Duration,
    pub generation: u64,
    pub response: Option<MemoryResponse>,
}

/// The reading a store's bank target is derived from
/// ([`ExecutorDomain::sizing_terms`]): its store, its generation as its
/// `memory read` record states it (none before the owner answered a
/// reading of the store), its instant on the owner's clock, and its
/// figures as the estimate stands now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SizingTerms {
    pub store: seismic::StoreIdentity,
    pub reading: Option<u64>,
    pub read_at: Instant,
    pub figures: SizingFigures,
}

/// The figures of a store's estimate its bank target is derived from
/// (`memory::ledger::Estimate::target`):
/// `floor + (budget − committed − other cache − guarantee) / slot`, the
/// budget `min(grant, held + supply)` within the boundary `cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizingFigures {
    pub budget: u64,
    pub supply: i64,
    pub others: u64,
    pub committed: u64,
    pub other_cache: u64,
    pub guarantee: u64,
    pub cap: Option<u64>,
}

/// One term of [`SizingFigures`] that moved between two readings, from
/// and to, named as the `memory read` record names its field
/// ([`Self::field`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizingTerm {
    Budget { from: u64, to: u64 },
    Supply { from: i64, to: i64 },
    Others { from: u64, to: u64 },
    Committed { from: u64, to: u64 },
    OtherCache { from: u64, to: u64 },
    Guarantee { from: u64, to: u64 },
    Cap { from: Option<u64>, to: Option<u64> },
}

impl SizingTerm {
    /// The field of the `memory read` record it is.
    pub fn field(&self) -> &'static str {
        match self {
            Self::Budget { .. } => "budget",
            Self::Supply { .. } => "supply",
            Self::Others { .. } => "others",
            Self::Committed { .. } => "committed",
            Self::OtherCache { .. } => "other_cache",
            Self::Guarantee { .. } => "guarantee",
            Self::Cap { .. } => "cap",
        }
    }
}

impl SizingTerms {
    /// The term whose change since `before` set the target these give
    /// (`floor + (budget − committed − other cache − guarantee) / slot`,
    /// within the boundary): of the target's own terms, the one that
    /// moved most, named by what moved it, supply or others within the
    /// budget; the boundary
    /// where only it moved. None where no term moved: the target moved
    /// with the bank's own price, not with memory.
    pub fn term(&self, before: &Self) -> Option<&'static str> {
        let moved = self.moved(before);
        let has = |field: &str| moved.iter().any(|term| term.field() == field);
        let delta = |from: u64, to: u64| from.abs_diff(to);
        let (from, to) = (before.figures, self.figures);
        let largest = [
            ("budget", delta(from.budget, to.budget)),
            ("committed", delta(from.committed, to.committed)),
            ("other_cache", delta(from.other_cache, to.other_cache)),
            ("guarantee", delta(from.guarantee, to.guarantee)),
        ]
        .into_iter()
        .filter(|(_, by)| *by > 0)
        .max_by_key(|(_, by)| *by)
        .map(|(field, _)| field);
        Some(match largest {
            Some("budget") if has("supply") => "supply",
            Some("budget") if has("others") => "others",
            Some(field) => field,
            None if has("cap") => "cap",
            None => return None,
        })
    }

    /// The terms that moved from `before` to these: what traces a resize
    /// begun on these to the event that moved them.
    pub fn moved(&self, before: &Self) -> Vec<SizingTerm> {
        let (from, to) = (before.figures, self.figures);
        let budget = (from.budget != to.budget).then_some(SizingTerm::Budget { from: from.budget, to: to.budget });
        let supply = (from.supply != to.supply).then_some(SizingTerm::Supply { from: from.supply, to: to.supply });
        let terms = [
            (from.others, to.others, SizingTerm::Others { from: from.others, to: to.others }),
            (from.committed, to.committed, SizingTerm::Committed { from: from.committed, to: to.committed }),
            (from.other_cache, to.other_cache, SizingTerm::OtherCache { from: from.other_cache, to: to.other_cache }),
            (from.guarantee, to.guarantee, SizingTerm::Guarantee { from: from.guarantee, to: to.guarantee }),
        ];
        let mut moved = budget.into_iter().chain(supply).chain(terms.into_iter().filter(|(from, to, _)| from != to).map(|(.., term)| term)).collect::<Vec<_>>();
        if from.cap != to.cap {
            moved.push(SizingTerm::Cap { from: from.cap, to: to.cap });
        }
        moved
    }
}

/// The ordered response to the real shortages of a load's stores
/// (`memory::shortage`), with the first step, cache yielding, already
/// taken ([`ExecutorDomain::read_memory`]): what the owner carries out of
/// the rest, in order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryResponse {
    /// New work waits once cache is exhausted: no relief covers the shortage,
    /// requests must be preempted, or a floor/rise shortfall exhausts all cache.
    pub admission_waits: bool,
    /// Requests named for preemption by relief plans already executed in
    /// [`ExecutorDomain::read_memory`], lowest value first; each is in
    /// `evictable` so the owner evicts them now.
    pub preempt: Vec<RequestId>,
    /// A floor shortfall persists with nothing to give and nothing of ours
    /// pending: the model unloads.
    pub unload: bool,
}

/// The time expert bank resizes held the submitting thread at flight
/// boundaries: each store's running resize's so far (none while none of it
/// runs), and each holding's last finished one's in all, which is what its
/// growth step costs the decode (none before one of it finished).
#[derive(Default)]
struct ResizeHeld {
    running: [Option<ThreadHeld>; crate::planning::BankTier::COUNT],
    last: std::collections::HashMap<BankHolding, f64>,
    /// The resizes begun.
    begun: u64,
    /// The flight boundaries' advances of the bank while a resize ran
    /// ([`ExpertResizes::advances`]).
    advances: u64,
}

/// What one resize held the submitting thread, by source: the call that
/// began it, each flight boundary's advance of the bank while it ran, and
/// each decision taken while it ran that began nothing (a shrink found its
/// store resizing, deferred or at its floor), each with its count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreadHeld {
    /// When the call that began it started: `ResizeTimes::decided` less
    /// this is what deciding it held the thread, before the bank was asked.
    pub started: Instant,
    /// Seconds the call that began it held the thread.
    pub begun: f64,
    /// Seconds and count of the boundaries' advances while it ran, the one
    /// that finished it among them.
    pub advances: HeldBy,
    /// Seconds and count of the decisions that began nothing while it ran.
    pub decisions: HeldBy,
}

/// Seconds a source held the thread over `count` calls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeldBy {
    /// The calls.
    pub count: u64,
    /// The seconds they held the thread in all.
    pub seconds: f64,
}

impl HeldBy {
    fn add(&mut self, seconds: f64) {
        self.count += 1;
        self.seconds += seconds;
    }
}

impl ThreadHeld {
    /// The seconds it held the thread in all.
    pub fn total(&self) -> f64 {
        self.begun + self.advances.seconds + self.decisions.seconds
    }
}

/// What held the thread beside a running resize ([`ResizeHeld::hold`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeldSource {
    Advance,
    Decision,
}

impl ResizeHeld {
    /// A resize of `tier` storage began, holding the thread since `started`.
    fn begin(&mut self, tier: crate::planning::BankTier, started: Instant) {
        self.begin_held(tier, started, started.elapsed());
    }

    /// A resize of `tier` storage began, its call starting at `started` and
    /// holding the thread `held`: a cut begun beside a running chain, whose
    /// asking held it only that while the chain was encoded.
    fn begin_held(&mut self, tier: crate::planning::BankTier, started: Instant, held: Duration) {
        assert!(self.running[tier.index()].is_none(), "a {tier:?} resize began beside a running one");
        let (advances, decisions) = Default::default();
        self.running[tier.index()] = Some(ThreadHeld { started, begun: held.as_secs_f64(), advances, decisions });
        self.begun += 1;
    }

    /// Each running resize held the thread since `started` by `source`: the
    /// boundary's work is every running one's.
    fn hold(&mut self, started: Instant, source: HeldSource) {
        let held = started.elapsed().as_secs_f64();
        if source == HeldSource::Advance && self.runs() {
            self.advances += 1;
        }
        for running in self.running.iter_mut().flatten() {
            match source {
                HeldSource::Advance => running.advances.add(held),
                HeldSource::Decision => running.decisions.add(held),
            }
        }
    }

    /// The running resize of `tier` storage, of `holding`, finished at an
    /// advance holding the thread since `started`: what it held the thread.
    fn finish(&mut self, started: Instant, tier: crate::planning::BankTier, holding: BankHolding) -> ThreadHeld {
        self.hold(started, HeldSource::Advance);
        let held = self.running[tier.index()].take().expect("a finished resize began");
        self.last.insert(holding, held.total());
        held
    }

    /// Whether a resize runs.
    fn runs(&self) -> bool {
        self.running.iter().any(Option::is_some)
    }

    /// Whether a resize of `tier` storage runs.
    fn runs_in(&self, tier: crate::planning::BankTier) -> bool {
        self.running[tier.index()].is_some()
    }
}

/// The target each memory reading of the owner is traced to: what an
/// instrument samples a load's charge against its room from.
pub const MEMORY_TRACE: &str = "magnitude_memory_reading";

impl ExecutorDomain<NativeFamily> {
    /// What steps cost each streamed routed layer so far (requests, misses,
    /// missed bytes, time parked and reading), and what the last step
    /// completed cost; `None` of a load whose experts are held whole.
    pub fn expert_costs(&self) -> Option<crate::experts::ExpertCosts> {
        self.family.expert_costs()
    }

    /// What streamed layer `layer`'s CPU site answered of step `step`
    /// (`Compute::answered`).
    #[cfg(test)]
    pub(crate) fn site_answered(&self, layer: usize, step: u64) -> Option<crate::experts::Answered> {
        self.family.site_answered(layer, step)
    }

    /// The experts each streamed routed layer holds now; `None` of a load
    /// whose experts are held whole.
    pub fn experts_held(&self) -> Option<Vec<Vec<usize>>> {
        self.family.experts_held()
    }

    /// What a load recording its routes (`ModelPolicy::record_routes`)
    /// recorded since last taken: every decode-form step's choices and
    /// selection keys at each streamed layer, and its front rows' verdicts;
    /// `None` of a load that records none.
    pub fn take_routes(&self) -> Option<crate::experts::RecordedRoutes> {
        self.family.take_routes()
    }

    /// Each expert group's records a prompt group holds claimed and its
    /// decode capacity, as residency last published them; `None` of a load
    /// whose experts are held whole.
    pub fn expert_lend(&self) -> Option<Vec<crate::experts::GroupLend>> {
        self.family.expert_lend()
    }

    /// The domain over the load's native family. Its holdings of what the
    /// load allocated as it started (`recorded`, and `constants`, the
    /// target's binding constants it binds now, claimed as
    /// [`crate::memory::ledger::CommittedKind::Arena`]) are carved from that
    /// record; a store short of what it commits beyond it refuses it as
    /// [`DomainError::Capacity`], a state the load matches.
    pub fn new(
        execution: Rc<ExecutionPlan>,
        definition: Rc<ModelDefinition>,
        memory: DeviceReader,
        programs: Rc<AttestedPrograms>,
        resources: AllocatedResources,
        head_loader: Option<ComponentLoader<ResidentHead>>,
        vision_loader: Option<ComponentLoader<ResidentVision>>,
        resident: crate::ResidentTarget,
        target_state: StoreBindings,
        head_state: Option<StoreBindings>,
        mut recorded: crate::memory::ledger::Recorded,
        mut constants: crate::memory::ledger::Held,
        request_slot: crate::memory::ledger::Claim,
    ) -> Result<(Box<Self>, StateBindings), DomainError> {
        // A model's drafter (its draft head or separate draft) is enabled
        // only when its method drafts.
        if (head_loader.is_some() && definition.head.is_none() && definition.draft.is_none())
            || vision_loader.is_some() != definition.vision.is_some()
        {
            panic!("invariant violated: component loaders differ from enabled model components");
        }
        // A draft head reading the target's history keeps no state arena.
        let keeps_history = definition.draft.is_some()
            || definition
                .head
                .as_ref()
                .is_some_and(|head| head.history == magnitude_family_contracts::HeadHistory::Own);
        if head_state.is_some() != (head_loader.is_some() && keeps_history) {
            panic!("invariant violated: head state arena differs from enabled head component");
        }
        // The family binds the target's constants, the arena's: one change
        // with their record.
        let device = resident.embedding.tensor().device();
        device
            .ensure_command_buffer_capacity(execution.command_buffer_capacity())
            .map_err(|error| DomainError::Device(crate::DeviceError::Execution(error.to_string())))?;
        let family = constants.allocate(&device, |charges| {
            NativeFamily::new(
                charges,
                programs,
                resident,
                definition.decoder.clone(),
                resources.arena_bytes(),
                resources.ledgers(),
                &mut recorded,
            )
        })?;
        let runtime_scratch = family
            .target_runtime_scratch_bytes()
            .map_err(DomainError::Input)?;
        let device_store = resources.ledgers().device().store();
        recorded.record_with_reserve(constants, &device_store, runtime_scratch);
        Self::with_family(
            execution,
            definition,
            resources,
            memory,
            target_state,
            head_state,
            head_loader,
            vision_loader,
            family,
            recorded,
            request_slot,
        )
    }
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// Whether retained checkpoints from this domain's target store support
    /// zero-copy interior forking at arbitrary positions without dedicated
    /// interior checkpoints (true only for pure causal KV models without
    /// recurrent state or sliding-window domains).
    pub fn supports_unbounded_interior_fork(&self) -> bool {
        self.target_store.supports_unbounded_interior_fork()
    }

    /// The target launches graphs were sealed for: the launch row bound and
    /// the target store's span limit.
    fn target_class_limits(&self) -> crate::batching::ClassLimits {
        let limits = self.execution.policy().limits();
        crate::batching::ClassLimits {
            rows: limits.max_launch_rows,
            segments: self.target_store.max_span_limit(),
            slots: limits.max_launch_slots,
        }
    }

    /// The head (drafter) launches graphs were sealed for: the launch row
    /// bound and the span limit of the store its rows read (the head's own,
    /// or the target's for a head that keeps none).
    /// A load runs drafter launches only with a drafter, whose rows lie in
    /// one of those stores.
    fn head_class_limits(&self) -> crate::batching::ClassLimits {
        let store = match &self.head_store {
            Some(store) => store,
            None if self.head_reads_target() => &self.target_store,
            None => panic!("invariant violated: a drafter launch on a load without a drafter"),
        };
        let limits = self.execution.policy().limits();
        crate::batching::ClassLimits {
            rows: limits.max_launch_rows,
            segments: store.max_span_limit(),
            slots: limits.max_launch_slots,
        }
    }

    /// Whether its decode passes run front rows, each entering the MTP head
    /// behind it (`ModelLoadPlan::fronts`): a load whose experts stream and
    /// whose drafter is an embedded head of its own history.
    pub fn fronts(&self) -> bool {
        self.execution.load().chains_front()
    }

    /// Whether the settled plan expects to park the drafter's resident weights
    /// in host RAM during single-stream target prefill so wide prompt groups
    /// fit in device VRAM.
    pub fn parks_drafter_for_prefill(&self) -> bool {
        #[cfg(test)]
        if self.test_parks_drafter_for_prefill {
            return true;
        }
        self.execution.load().parks_drafter_for_prefill()
    }

    /// Finite sliding-window bound of the attached drafter head
    /// (`StateResourcePlan::head_window`), e.g. `Some(128)` for DSpark.
    pub fn head_window(&self) -> Option<usize> {
        self.execution.resources().head_window()
    }

    /// Whether the optional drafter head is currently bound on the device.
    pub fn head_is_bound(&self) -> bool {
        self.family.head_is_bound()
    }

    /// Whether the optional drafter head's weights are currently parked in
    /// host RAM (ready for fast restore without disk re-import).
    pub fn head_is_parked(&self) -> bool {
        self.head_component.is_parked()
    }

    /// Device VRAM bytes reserved for a currently parked drafter head (`0`
    /// when not parked).
    pub fn parked_drafter_bytes(&self) -> u64 {
        self.head_component.parked_bytes()
    }

    /// Whether the loaded target graph carries host-supplied front-row guesses
    /// (`routed_step`, `kept_guesses`), including banked separate drafters
    /// (DSpark / DFlash) as well as embedded fronting heads.
    pub fn fronts_target(&self) -> bool {
        self.execution.load().fronts_target()
    }

    /// The most rows a launch of chained decode passes holds
    /// (`crate::ResourceLimits::chained_rows`): the row budget of every
    /// such launch, the owner's and the pass queued behind the last alike.
    pub fn chained_rows(&self) -> usize {
        self.execution.policy().limits().chained_rows()
    }

    /// Whether the prepared separate draft streams any routed layer through the
    /// expert bank (`DraftProgramPlan::has_bank` / `ModelLoadPlan::draft_has_bank`).
    pub fn draft_has_bank(&self) -> bool {
        self.execution
            .programs()
            .draft()
            .map_or_else(|| self.execution.load().draft_has_bank(), crate::DraftProgramPlan::has_bank)
    }

    /// Whether the prepared embedded causal head streams any routed layer
    /// through the expert bank (`HeadProgramPlan::has_bank` /
    /// `ModelLoadPlan::head_has_bank`).
    pub fn head_has_bank(&self) -> bool {
        self.execution
            .programs()
            .head()
            .map_or_else(|| self.execution.load().head_has_bank(), crate::HeadProgramPlan::has_bank)
    }

    /// Whether the load's drafter is a head that keeps no history and reads
    /// each request's accepted target history instead (`HeadHistory::Target`).
    pub(super) fn head_reads_target(&self) -> bool {
        self.head_store.is_none()
            && self
                .definition
                .head
                .as_ref()
                .is_some_and(|head| head.history == magnitude_family_contracts::HeadHistory::Target)
    }

    /// The head's own resident weights: the imports its loader brought into
    /// the residency cache it inherits from the target, as imported
    /// (`ComponentLoader::own_bytes`), none of the target's it found there.
    /// None without a head.
    pub(super) fn head_weight_bytes(&self) -> Result<u64, String> {
        Ok(self.head_component.own_bytes()?)
    }

    pub(super) fn resident(&self, request: RequestId) -> Option<&ResidentRequest> {
        self.requests.get(&request).and_then(RequestEntry::resident)
    }

    pub(super) fn resident_mut(&mut self, request: RequestId) -> Option<&mut ResidentRequest> {
        self.requests.get_mut(&request).and_then(RequestEntry::resident_mut)
    }

    pub(super) fn resident_requests(&self) -> impl Iterator<Item = (RequestId, &ResidentRequest)> {
        self.requests
            .iter()
            .filter_map(|(&id, entry)| entry.resident().map(|resident| (id, resident)))
    }

    pub(super) fn target_state(&self, request: RequestId) -> Option<&SequenceState> {
        self.resident(request).and_then(|resident| resident.target.as_ref())
    }

    pub(super) fn head_state(&self, request: RequestId) -> Option<&SequenceState> {
        self.resident(request).and_then(|resident| resident.head.as_ref())
    }

    pub(super) fn take_target_state(&mut self, request: RequestId) -> Option<SequenceState> {
        self.resident_mut(request).and_then(|resident| resident.target.take())
    }

    pub(super) fn take_head_state(&mut self, request: RequestId) -> Option<SequenceState> {
        self.resident_mut(request).and_then(|resident| resident.head.take())
    }

    pub(super) fn put_target_state(&mut self, request: RequestId, state: SequenceState) {
        self.resident_mut(request)
            .expect("invariant violated: returning target state to a non-resident request")
            .put_target(state);
    }

    pub(super) fn put_head_state(&mut self, request: RequestId, state: SequenceState) {
        self.resident_mut(request)
            .expect("invariant violated: returning head state to a non-resident request")
            .put_head(state);
    }

    /// A reading at an event (a flight boundary, an own change, an OS
    /// pressure event, a reading owed): the device's ledgers read a sample
    /// taken now, and each store's shortage judged on it
    /// (`memory::ledger::Ledger::shortage`), once per reading: a shortage
    /// already answered is not answered again. The first step of each
    /// store's response is taken at once: its cache yields in rank order
    /// (`Ledger::execute`, the relief plan carried out whole), which each holder frees at this boundary.
    /// What is left of the response, every store's in one, is returned for
    /// the owner to carry out in order; none where no store is short anew.
    /// Where a change off the owner's thread stood beside the sample,
    /// nothing is read and nothing answered ([`MemoryReading::Beside`]).
    /// The response preempts none but `evictable`, the requests the owner
    /// can evict now.
    /// Each store's reading is traced as one `memory read` event at
    /// [`MEMORY_TRACE`], of the one estimate the judgment reads, and each
    /// bank holding in the store with what it holds and its derived target
    /// (`experts::derived::derive`, as the bank follows it).
    /// Like [`Self::read_memory`], taking `bindings` when between flights
    /// (`ReliefBoundary::Idle`): before answering a device memory shortage
    /// that would detach `IdleClass` (`CacheKind::GraphSlots`), evict retained
    /// `CacheKind::Prefix`, or preempt requests, yields any resident
    /// runtime-yieldable optional drafter first.
    pub fn read_memory_at_boundary(
        &mut self,
        bindings: Option<&mut StateBindings>,
        after_idle: bool,
        evictable: &std::collections::BTreeSet<RequestId>,
    ) -> Result<MemoryReading, DomainError> {
        let boundary = if bindings.is_some() {
            crate::memory::ledger::ReliefBoundary::Idle
        } else {
            crate::memory::ledger::ReliefBoundary::InFlight
        };
        let began = Instant::now();
        {
            let probe = self.memory_probe();
            if !probe.read(self.family.expert_bank(), after_idle) {
                tracing::debug!(target: MEMORY_TRACE, "memory read deferred: a change of ours stood beside the sample");
                return Ok(MemoryReading::Beside);
            }
        }
        if let Some(bindings) = bindings {
            if self.drafter_is_runtime_yieldable()
                && self
                    .resources
                    .ledgers()
                    .device()
                    .shortage_would_evict_graph_slots_or_prefix(evictable)
            {
                // Under OS memory pressure (`Cause::Pressure`), shrink elastic
                // `CacheKind::Bank` slots above `floor` FIRST before yielding
                // an active drafter, so pressure dips covered by elastic bank
                // slots never kill a 2-3x drafter or evict `GraphSlots`/`Prefix`.
                let _ = self.reclaim_elastic_bank_before_drafter_yield(
                    serving_heap::BankReclaimNeed::PressureShortage,
                    crate::memory::ledger::ReliefBoundary::Idle,
                )?;
                if self
                    .resources
                    .ledgers()
                    .device()
                    .shortage_would_evict_graph_slots_or_prefix(evictable)
                {
                    let _ = self.yield_drafter_under_pressure(bindings, "memory shortage")?;
                }
            }
        }
        let cost = began.elapsed();
        let generation = self.memory_generation();
        let mut target_error = None;
        let probe = self.memory_probe();
        drop(probe.answer(evictable, boundary, || match self.family.expert_bank() {
            Some(bank) => match self.derived_targets(bank) {
                Ok(targets) => targets,
                Err(error) => {
                    target_error = Some(error);
                    Vec::new()
                }
            },
            None => Vec::new(),
        }));
        if let Some(error) = target_error {
            return Err(error);
        }
        let response = self.answered.borrow_mut().owed.take();
        Ok(MemoryReading::Read(MemoryRead { cost, generation, response }))
    }

    /// Read memory at an owner's event (`after_idle` after an idle gap) and
    /// answer any real shortage at `boundary`.
    pub fn read_memory(
        &self,
        after_idle: bool,
        evictable: &std::collections::BTreeSet<RequestId>,
        boundary: crate::memory::ledger::ReliefBoundary,
    ) -> Result<MemoryReading, DomainError> {
        let began = Instant::now();
        let probe = self.memory_probe();
        if !probe.read(self.family.expert_bank(), after_idle) {
            tracing::debug!(target: MEMORY_TRACE, "memory read deferred: a change of ours stood beside the sample");
            return Ok(MemoryReading::Beside);
        }
        let cost = began.elapsed();
        let generation = self.memory_generation();
        let mut target_error = None;
        drop(probe.answer(evictable, boundary, || match self.family.expert_bank() {
            Some(bank) => match self.derived_targets(bank) {
                Ok(targets) => targets,
                Err(error) => {
                    target_error = Some(error);
                    Vec::new()
                }
            },
            None => Vec::new(),
        }));
        if let Some(error) = target_error {
            return Err(error);
        }
        let response = self.answered.borrow_mut().owed.take();
        Ok(MemoryReading::Read(MemoryRead { cost, generation, response }))
    }

    /// The load's stores, each once ([`stores`]).
    fn stores(&self) -> impl Iterator<Item = &crate::memory::ledger::Ledger> {
        stores(self.resources.ledgers())
    }

    /// The load's ledgers' generation: the sum of its stores'
    /// (`memory::ledger::Ledger::generation`), which moves on every change
    /// and reading of either and on nothing else.
    pub fn memory_generation(&self) -> u64 {
        self.stores().map(crate::memory::ledger::Ledger::generation).sum()
    }

    /// The generation of what the load's ledgers hold: the sum of its
    /// stores' (`memory::ledger::Ledger::holdings_generation`), which moves
    /// on every change of what either holds and never on a reading.
    pub fn holdings_generation(&self) -> u64 {
        self.stores().map(crate::memory::ledger::Ledger::holdings_generation).sum()
    }

    /// The generation of what the load's ledgers physically hold (bytes and
    /// attached child grants): moves on allocations, frees, and grants, never
    /// on ranking-only `value()` updates.
    pub fn byte_holdings_generation(&self) -> u64 {
        self.stores().map(crate::memory::ledger::Ledger::byte_holdings_generation).sum()
    }

    /// How urgently the domain's ledgers and bank ask for timed re-reads when idle:
    /// `Active` on an active shortage/wait/step, `Opportunity` when calm but a bank
    /// holding is short of saturation or holds elastic slots above floor on a
    /// discrete GPU (which has no OS push pressure notification for external VRAM
    /// contention), `Settled` otherwise.
    pub fn memory_standing(&self) -> Result<MemoryStanding, DomainError> {
        if self.stores().any(|ledger| {
            matches!(
                ledger.standing(),
                Some(
                    crate::memory::ledger::Standing::Shortage(_)
                        | crate::memory::ledger::Standing::Wait
                        | crate::memory::ledger::Standing::Step
                )
            )
        }) {
            return Ok(MemoryStanding::Active);
        }
        let Some(bank) = self.family.expert_bank() else {
            return Ok(MemoryStanding::Settled);
        };
        let ledgers = self.resources.ledgers();
        let poll = self.derive_bank(bank, |derived| {
            derived.iter().any(|(target, _)| {
                target.at < target.shape.saturation_slots()
                    || (target.at > target.shape.floor_slots()
                        && ledgers.of(target.tier).store() != seismic::StoreIdentity::HostRam)
            })
        })?;
        Ok(match poll {
            true => MemoryStanding::Opportunity,
            false => MemoryStanding::Settled,
        })
    }

    /// The sum of readings folded into the load's stores so far: unchanged
    /// across an idle sleep iff nothing read any of its stores while asleep.
    pub fn readings_generation(&self) -> u64 {
        self.stores().map(crate::memory::ledger::Ledger::readings).sum()
    }

    /// The shortest interval between two readings across which another
    /// program's memory was seen to move, over the load's stores
    /// (`memory::ledger::Ledger::others_interval`); none until one was.
    pub fn others_interval(&self) -> Option<Duration> {
        self.stores().filter_map(crate::memory::ledger::Ledger::others_interval).min()
    }

    /// Whether an OS pressure event came since this was last asked
    /// (`DeviceReader::pressured`).
    pub fn take_pressure(&self) -> bool {
        self.memory.borrow().pressured()
    }

    /// The reading `tier`'s store's bank target is derived from now: the
    /// latest reading's instant and its estimate's terms, the bank's own
    /// cache apart from the rest.
    pub fn sizing_terms(&self, tier: crate::planning::BankTier) -> SizingTerms {
        let ledger = self.resources.ledgers().of(tier);
        let estimate = ledger.estimate();
        let bank = estimate.cache_of(crate::memory::ledger::CacheKind::Bank);
        let store = ledger.store();
        let reading = self.answered.borrow().generations.iter().find(|(read, _)| *read == store).map(|(_, generation)| *generation);
        SizingTerms {
            store,
            reading,
            read_at: estimate.at().at(),
            figures: SizingFigures {
                budget: estimate.budget(),
                supply: estimate.supply(),
                others: estimate.others(),
                committed: estimate.committed(),
                other_cache: estimate.cache() - bank,
                guarantee: estimate.guarantee(),
                cap: estimate.cap(),
            },
        }
    }

    /// The device store's ledger estimate now (`Ledger::estimate`): what the
    /// load holds committed, what evictable cache it holds, and what
    /// unallocated room remains.
    pub fn device_estimate(&self) -> crate::memory::ledger::Estimate {
        self.resources.ledgers().device().estimate()
    }

    /// What the process holds in the device's store now, by its ledger
    /// (`Estimate::allocated`): what a release or growth is recorded
    /// beside.
    pub fn held_bytes(&self) -> u64 {
        self.device_estimate().allocated()
    }

    /// What the process holds in `tier`'s store now, by its ledger
    /// (`Estimate::allocated`): what a resize of `tier` is recorded beside.
    pub fn held_bytes_of(&self, tier: crate::planning::BankTier) -> u64 {
        self.resources.ledgers().of(tier).estimate().allocated()
    }

    /// Observe every domain the device uses from a reading taken now: the
    /// worker's report of them.
    pub fn observe_memory(&self) -> Vec<DomainReading> {
        self.memory_probe().observe(self.family.expert_bank())
    }

    /// What reads memory for the domain ([`MemoryProbe`]).
    fn memory_probe(&self) -> MemoryProbe<'_> {
        MemoryProbe::of(&self.memory, self.resources.ledgers(), &self.answered, &self.resize_held)
    }

    /// Watch the OS's memory pressure events for the domain's life
    /// (`DeviceReader::watch_pressure`): each wakes the owner through
    /// `wake`, whose run reads memory, and a chain's encoding reads it
    /// between submissions ([`MemoryProbe::running_pressure`]).
    pub fn watch_pressure(&self, wake: impl Fn() + Send + Sync + 'static) {
        self.memory.borrow_mut().watch_pressure(self.resources.ledgers().host(), wake);
    }

    /// Submit a chain of target launches and its spare output slot
    /// (`ProgramFamily::submit_target`). Its encoding reads memory between
    /// its submissions ([`MemoryProbe::running_pressure`]), so memory
    /// another program takes while a long chain runs is answered by a cut
    /// of the expert bank's one store beside it
    /// (`ExpertBank::release_running`), not at the chain's end; a cut it
    /// began is a resize begun ([`Self::note_running_cut`]).
    fn submit_chain(
        &mut self,
        chain: Chain<crate::ValidatedTargetLaunch>,
        spare: crate::TargetGraphOutputLease,
    ) -> Result<Chain<F::TargetSubmission>, crate::programs::ChainRefusal> {
        // The family is lent to the chain, so the probe borrows the rest.
        let probe = MemoryProbe::of(&self.memory, self.resources.ledgers(), &self.answered, &self.resize_held);
        let submitted = self.family.submit_target(chain, spare, &|bank| probe.running_pressure(bank));
        self.note_running_cut();
        submitted
    }

    /// Take a cut of the expert bank begun beside a running chain since
    /// (`ElasticBank::running_begun`): a resize of the experts' storage
    /// begun, which held the submitting thread what its asking did, and
    /// which the owner takes ([`Self::take_running_release`]) before the
    /// advance that finishes it. None begins while another resize runs:
    /// the probe that begins one reads no memory then.
    fn note_running_cut(&mut self) {
        let Some(bank) = self.family.expert_bank() else {
            return;
        };
        let Some(RunningBegun { decided, held }) = bank.running_begun() else {
            return;
        };
        let tier = bank.holding_storage(BankHolding::Experts).expect("an expert bank holds its experts");
        self.resize_held.begin_held(tier, decided, held);
        assert!(self.running_release.replace(tier).is_none(), "the owner takes a running cut before the next begins");
    }

    /// The cut of the expert bank begun beside a running chain since the
    /// owner last asked, taken: the storage it resizes. The owner holds it
    /// as a shrink it began, which a later advance finishes
    /// ([`Self::advance_expert_bank`]).
    pub fn take_running_release(&mut self) -> Option<crate::planning::BankTier> {
        self.running_release.take()
    }

    /// Refuse a launch whose vocabulary work the load did not plan: more
    /// selected target rows or drafting requests than the selection bound,
    /// logits a served load does not export, more exported rows than a
    /// diagnostic load exports, or shaping in a launch whose logits are
    /// exported (shaping rewrites the logits in place).
    fn admit_selection(
        &self,
        lane: ReservationLane,
        operations: &[Operation],
    ) -> Result<(), DomainError> {
        let limits = self.execution.policy().limits();
        match lane {
            ReservationLane::Target => {
                let forwards = operations.iter().filter_map(|operation| match operation {
                    Operation::Forward {
                        kind,
                        tokens,
                        demand,
                        select,
                        front,
                        ..
                    } => Some((kind, tokens, demand, select.iter().chain(front.iter().map(|front| &front.select)))),
                    Operation::Head { .. } | Operation::Encode { .. } => None,
                });
                let selected = operations.iter().map(Operation::selected_rows).sum::<usize>();
                if selected > limits.max_selected_rows {
                    return Err(DomainError::Input(format!(
                        "launch selects {selected} rows; the selection bound is {}",
                        limits.max_selected_rows
                    )));
                }
                if !readout::exports_logits(limits) {
                    if forwards
                        .clone()
                        .any(|(_, _, demand, _)| demand.contains(Demand::LOGITS))
                    {
                        return Err(DomainError::Input(
                            "launch demands logits from a load that exports none".into(),
                        ));
                    }
                    return Ok(());
                }
                let projected = projected_rows(operations);
                for (_, _, _, select) in forwards {
                    for spec in select {
                        let params = target::select_row(spec)
                            .shaping
                            .params()
                            .map_err(|error| DomainError::Input(error.to_string()))?;
                        if readout::shapes(&params) {
                            return Err(DomainError::Input(
                                "a load that exports logits selects unshaped".into(),
                            ));
                        }
                    }
                }
                if projected > limits.exported_logits_rows {
                    return Err(DomainError::Input(format!(
                        "launch projects {projected} logits rows; the load exports {}",
                        limits.exported_logits_rows
                    )));
                }
            }
            ReservationLane::Head => {
                let drafting = operations
                    .iter()
                    .filter(|operation| {
                        matches!(operation, Operation::Head { proposals, .. } if !proposals.is_empty())
                    })
                    .count();
                if drafting > limits.max_drafting_slots {
                    return Err(DomainError::Input(format!(
                        "launch drafts for {drafting} requests; the selection bound is {}",
                        limits.max_drafting_slots
                    )));
                }
            }
            ReservationLane::Vision => {}
        }
        Ok(())
    }

    pub fn requirements(&self, operations: &[Operation]) -> Result<DomainRequirements, DomainError> {
        if let Some(class) = self.claim_class(operations) {
            return Ok(DomainRequirements {
                lane: ReservationLane::Target,
                pool: PoolClass::Target(class),
                state_demand: Vec::new(),
                successor_banks: 0,
                head_launches: 0,
                head_demand: Vec::new(),
                head_banks: 0,
                projected: projected_rows(operations),
                claim: true,
            });
        }
        let first = operations
            .first()
            .expect("invariant violated: an empty group is reserved");
        let lane = ReservationLane::of(first);
        if operations.iter().any(|operation| {
            !matches!(
                (lane, operation),
                (ReservationLane::Target, Operation::Forward { .. })
                    | (ReservationLane::Head, Operation::Head { .. })
                    | (ReservationLane::Vision, Operation::Encode { .. })
            )
        }) {
            panic!("invariant violated: a reserved group crosses numerical lanes");
        }
        let mut head_launches = 0usize;
        let mut head_demand = Vec::new();
        let mut head_banks = 0usize;
        if let Some(index) = (0..operations.len()).find(|&index| !self.shares_launch(&operations[..index], &operations[index])) {
            return Err(DomainError::Input(format!(
                "operation {index} of a launch may not share it (`ExecutorDomain::shares_launch`)"
            )));
        }
        // A step whose forwards chain (all of them, `Self::shares_launch`)
        // runs one front head launch behind it.
        if first.chain().is_some() {
            if !self.fronts() {
                return Err(DomainError::Input("a chained forward on a load that does not front".into()));
            }
            head_launches += 1;
        }
        for operation in operations {
            if let (Operation::Forward { request, kind: WorkKind::Decode, .. }, Some(chain)) = (operation, operation.chain()) {
                let state = self
                    .head_state(*request)
                    .ok_or_else(|| DomainError::Input("a chained forward's head is not idle".into()))?;
                if state.position() != chain.position {
                    return Err(DomainError::Input("chain entry position differs from accepted head state".into()));
                }
                head_demand.extend(state.demands(operation.entry_rows()));
                head_banks += 1;
            }
            if let Operation::Forward {
                request,
                tokens,
                prime: Some(prime),
                ..
            } = operation
            {
                if self.head_reads_target() {
                    panic!("invariant violated: a head reading target history keeps no history to prime");
                }
                let resident = self.resident(*request).ok_or_else(|| {
                    DomainError::Input("a primed prompt chunk's drafter is not idle".into())
                })?;
                let state = resident.head.as_ref().ok_or_else(|| {
                    DomainError::Input("a primed prompt chunk's drafter is not idle".into())
                })?;
                if state.position() != prime.position {
                    return Err(DomainError::Input(
                        "drafter entry position differs from accepted drafter state".into(),
                    ));
                }
                // An entry pairing its chunk's first token across the
                // chunk's boundary reads the boundary feature of the accepted
                // target prefix (`Priming::pairs_previous`); one entering
                // only pairs inside the chunk reads none, whatever the
                // prefix holds: the first chunk, or one resumed past rows a
                // pass's entry already paired.
                if prime.pairs_previous(tokens.len()) && resident.boundary.is_none() {
                    return Err(DomainError::Input(
                        "a drafter entry pairs across its chunk's boundary with no boundary feature".into(),
                    ));
                }
                // The closing chunk's front head launch enters its row right
                // past the drafter entry's.
                if operation.chain().is_some_and(|chain| chain.position != prime.position + prime.tokens.len()) {
                    return Err(DomainError::Input(
                        "chain entry position differs from the end of the drafter entry".into(),
                    ));
                }
                head_demand.extend(state.demands(prime.tokens.len() + operation.entry_rows()));
                head_banks += usize::from(!prime.tokens.is_empty()) + usize::from(operation.chain().is_some());
                head_launches += usize::from(!prime.tokens.is_empty());
            }
        }
        // A head that keeps no history reads each request's accepted target
        // state, which its flight holds unchanged: it reserves no rows or
        // banks.
        let reads_target = lane == ReservationLane::Head && self.head_reads_target();
        let (pool, state_demand, successor_banks) = match lane {
            ReservationLane::Target | ReservationLane::Head => {
                let mut rows = 0usize;
                let mut state_demand = Vec::new();
                let mut segments = 1usize;
                let mut demand = Demand::NONE;
                let mut seen = BTreeSet::new();
                for operation in operations {
                    operation.validate().map_err(|error| error.to_string())?;
                    if let Operation::Head {
                        form: crate::DraftForm::Block,
                        proposals,
                        ..
                    } = operation
                    {
                        if !proposals.is_empty()
                            && !self
                                .execution
                                .policy()
                                .method()
                                .block_widths()
                                .iter()
                                .any(|width| usize::from(*width) == proposals.len())
                        {
                            return Err(DomainError::Input(
                                "draft width was not prepared by this load".into(),
                            ));
                        }
                    }
                    if !seen.insert(operation.request()) {
                        return Err(DomainError::Input("reservation repeats a request".into()));
                    }
                    rows = rows
                        .checked_add(operation.row_count())
                        .expect("invariant violated: a reserved group's rows overflow");
                    demand |= operation.demand();
                    let state = match lane {
                        ReservationLane::Target => self.target_state(operation.request()),
                        ReservationLane::Head if reads_target => {
                            self.target_state(operation.request())
                        }
                        ReservationLane::Head => self.head_state(operation.request()),
                        _ => unreachable!(),
                    }
                    .ok_or_else(|| DomainError::Input("reservation request is not idle".into()))?;
                    if reads_target
                        && !matches!(
                            operation,
                            Operation::Head {
                                phase: crate::HeadPhase::Generation,
                                tokens,
                                proposals,
                                form: crate::DraftForm::Chained,
                                ..
                            } if tokens.len() == 1 && !proposals.is_empty()
                        )
                    {
                        panic!("invariant violated: a head reading target history drafts proposals from one anchor row");
                    }
                    let position = match operation {
                        Operation::Forward { position, .. } | Operation::Head { position, .. } => {
                            *position
                        }
                        _ => unreachable!(),
                    };
                    if state.position() != position {
                        return Err(DomainError::Input(
                            "reservation position differs from accepted state".into(),
                        ));
                    }
                    if !reads_target {
                        state_demand.extend(state.demands(operation.row_count()));
                    }
                    // Speculative target rows are recorded on the recurrent
                    // tape, which holds the planned draft rows.
                    if lane == ReservationLane::Target
                        && operation.acceptable_rows() > self.execution.policy().method().draft_rows()
                    {
                        return Err(DomainError::Input(
                            "speculative target rows exceed the planned draft rows".into(),
                        ));
                    }
                    match operation {
                        Operation::Forward {
                            tokens,
                            conditioning,
                            ..
                        } if conditioning.as_ref().is_some_and(|lease| {
                            lease.domain() != self.domain.id()
                                || lease.allocation().rows() != tokens.len()
                        }) =>
                        {
                            return Err(DomainError::Input(
                                "target conditioning differs from physical rows or resource domain"
                                    .into(),
                            ));
                        }
                        Operation::Head { conditioning, .. } => match conditioning {
                            crate::HeadFeatures::Host(rows)
                                if rows.row_bytes() != self.head_conditioning_bytes() =>
                            {
                                return Err(DomainError::Input(
                                    "head conditioning rows differ from the activation width".into(),
                                ));
                            }
                            crate::HeadFeatures::Device { features, rows }
                                if features.domain() != self.domain.id()
                                    || *rows == 0
                                    || *rows > features.rows() =>
                            {
                                return Err(DomainError::Input(
                                    "head device conditioning differs from resource domain or row count"
                                        .into(),
                                ));
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                    segments = segments.max(if lane == ReservationLane::Target {
                        target::reserved_segments(
                            &self.target_store,
                            |domain| state.domain_span_count(domain),
                            operation.row_count(),
                        )
                    } else {
                        state.span_count()
                    });
                }
                self.admit_selection(lane, operations)?;
                let class_limits = if lane == ReservationLane::Target {
                    self.target_class_limits()
                } else {
                    self.head_class_limits()
                };
                let class = crate::LaunchClass::covering(rows, segments, demand, class_limits)
                    .map_err(|error| error.to_string())?;
                (
                    if lane == ReservationLane::Target {
                        PoolClass::Target(class)
                    } else {
                        PoolClass::Head(class)
                    },
                    state_demand,
                    if reads_target { 0 } else { operations.len() },
                )
            }
            ReservationLane::Vision => {
                let [Operation::Encode { image, .. }] = operations else {
                    return Err(DomainError::Input(
                        "vision reservation must contain one image".into(),
                    ));
                };
                let entry = self.requests.get(&first.request()).ok_or_else(|| {
                    DomainError::Input("vision request has no admitted input".into())
                })?;
                let (identity, _) = entry
                    .images
                    .iter()
                    .find(|(_, candidate)| *candidate == image)
                    .ok_or_else(|| {
                        DomainError::Input("image is not part of admitted input".into())
                    })?;
                let resident = entry.resident().ok_or_else(|| {
                    DomainError::Input("vision request is not resident".into())
                })?;
                if resident.image_features.contains_key(identity) {
                    return Err(DomainError::Input("image is already encoded".into()));
                }
                (
                    PoolClass::Vision {
                        patch_rows: self
                            .image_class(image.grid(), image.patches())
                            .map_err(DomainError::Input)?,
                    },
                    Vec::new(),
                    0,
                )
            }
        };
        Ok(DomainRequirements {
            lane,
            pool,
            state_demand,
            successor_banks,
            head_launches,
            head_demand,
            head_banks,
            projected: projected_rows(operations),
            claim: false,
        })
    }

    pub fn can_reserve(&self, requirements: &DomainRequirements) -> Result<(), CapacityError> {
        if requirements.claim {
            return Ok(());
        }
        let available = |workspace: Option<usize>, output: Option<usize>| {
            if workspace.unwrap_or(0) == 0 {
                return Err(CapacityError::new(ResourceKind::Workspace, 1, 0));
            }
            if output.is_some_and(|count| count == 0) {
                return Err(CapacityError::new(ResourceKind::Output, 1, 0));
            }
            Ok(())
        };
        match requirements.lane {
            ReservationLane::Target => {
                let graph = self.resources.target_graph();
                if graph.available_workspace() == 0 || graph.available_output() < 2 {
                    return Err(CapacityError::new(
                        if graph.available_workspace() == 0 {
                            ResourceKind::Workspace
                        } else {
                            ResourceKind::Output
                        },
                        if graph.available_workspace() == 0 { 1 } else { 2 },
                        if graph.available_workspace() == 0 {
                            0
                        } else {
                            graph.available_output() as u64
                        },
                    ));
                }
                let readout = self.resources.target_readout_graph(requirements.projected);
                available(
                    Some(readout.available_workspace()),
                    Some(readout.available_output()),
                )?;
            }
            ReservationLane::Head => {
                let graph = self
                    .resources
                    .head_graph()
                    .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))?;
                available(
                    Some(graph.available_workspace()),
                    Some(graph.available_output()),
                )?;
            }
            ReservationLane::Vision => {
                let graph = self
                    .resources
                    .vision_graph()
                    .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))?;
                let class = image_patch_rows(requirements.pool)?;
                available(
                    Some(graph.available_workspace(class)),
                    Some(graph.available_output(class)),
                )?;
            }
        }
        if requirements.head_launches != 0 {
            let launches = requirements.head_launches;
            let graph = self
                .resources
                .head_graph()
                .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, launches as u64, 0))?;
            for (resource, available) in [
                (ResourceKind::Workspace, graph.available_workspace()),
                (ResourceKind::Output, graph.available_output()),
            ] {
                if available < launches {
                    return Err(CapacityError::new(resource, launches as u64, available as u64));
                }
            }
            let store = self.head_store.as_ref().ok_or_else(|| {
                CapacityError::new(
                    ResourceKind::StateRows,
                    requirements
                        .head_demand
                        .iter()
                        .map(|demand| demand.rows as u64)
                        .sum(),
                    0,
                )
            })?;
            holds(store, &requirements.head_demand)?;
            if store.available_banks() < requirements.head_banks {
                return Err(CapacityError::new(
                    ResourceKind::RecurrentBanks,
                    requirements.head_banks as u64,
                    store.available_banks() as u64,
                ));
            }
        }
        let store = if requirements.lane == ReservationLane::Head {
            self.head_store.as_ref()
        } else {
            Some(&self.target_store)
        };
        // A head reading target history reserved no rows or banks.
        let reads_target = requirements.lane == ReservationLane::Head && self.head_reads_target();
        if requirements.lane != ReservationLane::Vision && !reads_target {
            let store = store.expect("head requirements require a head store");
            holds(store, &requirements.state_demand)?;
            let banks = store.available_banks();
            if banks < requirements.successor_banks {
                return Err(CapacityError::new(
                    ResourceKind::RecurrentBanks,
                    requirements.successor_banks as u64,
                    banks as u64,
                ));
            }
        }
        Ok(())
    }

    /// Import and bind the drafter head during startup (Phase B1b, after
    /// target import has released its upload window and before serving grows
    /// KV history). Idempotent once bound.
    pub fn bind_head(&mut self) -> Result<(), DomainError> {
        self.bind_component(ReservationLane::Head)
    }

    /// Take a settled post-startup reading (`after_idle = true`) so one-time
    /// uncharged `open_target_bank` / driver / graph host RSS is absorbed into
    /// `others` without poisoning `guarantee` (`read.rise`) before startup
    /// component binding (`bind_head`).
    pub fn settle_startup_memory(&self) {
        self.memory.borrow().settled_read_after(self.resources.ledgers(), true);
    }

    /// Seal the load phase (`BankPhase::Loading` -> `BankPhase::Serving`),
    /// permitting elastic expert-bank growth (`settle_bank_after_startup`,
    /// `begin_host_backing`, and serving-time `follow_cache_targets`) once all
    /// mandatory load allocations, component binding, pricing, and warm-up
    /// have completed.
    pub fn seal_load(&self, seal: crate::experts::LoadComplete) {
        self.family.seal_load(seal);
    }

    /// Take a settled post-startup `HostRam` reading (`after_idle = true`) and
    /// begin background backing of the linked host tier, clamped to live pinned
    /// host room.
    ///
    /// Called after all mandatory startup allocations, pricing (`measure_load`),
    /// and `warm_up` have completed so background host-tier backing never races
    /// with or starves them, and so the host tier clamps against settled
    /// post-warmup host and device non-local headroom (including transient
    /// `head_upload_peak_bytes` staging freed after [`Self::bind_head`]).
    /// Idempotent and a no-op when no host tier is planned.
    pub fn begin_host_backing(&self) -> Result<(), DomainError> {
        if !self.family.has_planned_host_tier() {
            return Ok(());
        }
        // Take a settled post-startup reading (`after_idle = true`) before
        // starting host-tier backing so one-time uncharged load/driver/graph
        // host RSS is absorbed into `others` and `pinned_budget()` without
        // poisoning `guarantee` (`read.rise`), and the host-tier target is
        // clamped to live host room.
        self.memory.borrow().settled_read_after(self.resources.ledgers(), true);
        self.family.begin_host_backing(self.resources.ledgers())
    }

    /// Evict an optional component (`Drafter` or `Vision`) from device VRAM to
    /// make room for another mutually-exclusive phase (`Vision`, `Head`, or
    /// `IdleClass`). Depending on `policy` and whether host RAM is a separate
    /// store, reversibly parks `Whole` weights to host RAM or unloads them
    /// atomically. Returns `Ok(true)` if device VRAM was freed, `Ok(false)` if
    /// the component was neither `Bound` nor `Idle`.
    pub(super) fn evict_optional_component(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
        component: OptionalComponent,
        policy: ParkPolicy,
    ) -> Result<bool, DomainError> {
        self.evict_optional_component_with_reason(
            claiming,
            component,
            policy,
            serving_heap::ParkReason::Prefill,
        )
    }

    pub(super) fn evict_optional_component_with_reason(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
        component: OptionalComponent,
        policy: ParkPolicy,
        reason: serving_heap::ParkReason,
    ) -> Result<bool, DomainError> {
        let is_active = match component {
            OptionalComponent::Drafter => self.head_component.is_bound_or_idle(),
            OptionalComponent::Vision => self.vision_component.is_bound_or_idle(),
        };
        if !is_active {
            return Ok(false);
        }
        let separate_host = {
            let ledgers = self.resources.ledgers();
            ledgers.host().store() != ledgers.device().store()
        };
        if separate_host {
            let own_bytes = match component {
                OptionalComponent::Drafter => self.head_component.own_bytes()?,
                OptionalComponent::Vision => self.vision_component.own_bytes()?,
            };
            if let Some(unit) = std::num::NonZeroU64::new(own_bytes) {
                let can_try_park = match policy {
                    ParkPolicy::PreferPark => {
                        if component == OptionalComponent::Drafter
                            && self.vision_component.is_parked()
                            && self.resources.ledgers().host().estimate().free() < own_bytes
                        {
                            // Reclaim host RAM from parked vision before parking the
                            // hotter drafter head so host budget stays bounded by one
                            // parked component.
                            self.vision_component.unload();
                        }
                        true
                    }
                    ParkPolicy::ParkIfFreeHost => {
                        self.resources.ledgers().host().estimate().free() >= own_bytes
                    }
                };
                if can_try_park {
                    let (host_claim, units) = self.resources.ledgers().host().claim_units(
                        claiming,
                        crate::memory::ledger::CommittedKind::Component,
                        unit,
                        1,
                    );
                    if units == 1 {
                        let began = std::time::Instant::now();
                        self.family.unbind_optional(component);
                        let parked = match component {
                            OptionalComponent::Drafter => {
                                self.head_component.park_to_host(Some(host_claim), reason)
                            }
                            OptionalComponent::Vision => {
                                self.vision_component.park_to_host(Some(host_claim), reason)
                            }
                        };
                        match parked {
                            Ok(Some(bytes)) => {
                                if component == OptionalComponent::Vision {
                                    self.resources.release_idle_vision_slots_now();
                                }
                                tracing::info!(
                                    ?component,
                                    bytes,
                                    park_ms = began.elapsed().as_secs_f64() * 1000.0,
                                    "parked optional component to host RAM for phase switch"
                                );
                                return Ok(true);
                            }
                            Ok(None) => {
                                // Unparkable (e.g. streamed weights); fall through to unload.
                            }
                            Err(error) => {
                                tracing::warn!(
                                    ?component,
                                    %error,
                                    "failed to park optional component to host RAM; falling back to unload"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Fallback (unified memory, tight host RAM, or unparkable weights):
        // unbind and unload completely to free device VRAM immediately.
        let idle = match component {
            OptionalComponent::Drafter => self.head_component.take_idle_if(|_| true),
            OptionalComponent::Vision => self.vision_component.take_idle_if(|_| true),
        };
        self.unload_component(component, idle);
        tracing::info!(?component, "unloaded optional component to free VRAM for phase switch");
        Ok(true)
    }

    /// Promote an `OptionalSlotState::Idle` component back to committed
    /// `Bound` before provisioning proceeds, so subsequent ledger claims
    /// (`open_group`, state growth, output provisioning) cannot synchronously
    /// reclaim and unbind the component required by the current operation.
    /// If the idle cache was already taken or its runtime-scratch reserve
    /// cannot be restored, unloads it cleanly so `bind_component_with_group`
    /// re-imports/re-binds it on the normal path.
    fn activate_idle_component(&mut self, lane: ReservationLane) {
        enum IdleAction {
            None,
            UnloadCached(Vec<crate::memory::ledger::Cached>),
            UnloadClaims(Vec<crate::memory::ledger::Claim>),
        }
        let component = match lane {
            ReservationLane::Head if self.head_component.has_idle_cache() => {
                OptionalComponent::Drafter
            }
            ReservationLane::Vision if self.vision_component.has_idle_cache() => {
                OptionalComponent::Vision
            }
            _ => return,
        };
        let changes = self.resources.ledgers().changes().clone();
        let action = changes.change(|keeping| match component {
            OptionalComponent::Drafter => {
                if let Some(taken) = self.head_component.keep(&keeping) {
                    IdleAction::UnloadCached(taken)
                } else if let Some(failed) = self.head_component.restore_reserves(&keeping.claims())
                {
                    IdleAction::UnloadClaims(failed)
                } else {
                    self.head_component.activate();
                    IdleAction::None
                }
            }
            OptionalComponent::Vision => {
                if let Some(taken) = self.vision_component.keep(&keeping) {
                    IdleAction::UnloadCached(taken)
                } else if let Some(failed) =
                    self.vision_component.restore_reserves(&keeping.claims())
                {
                    IdleAction::UnloadClaims(failed)
                } else {
                    self.vision_component.activate();
                    IdleAction::None
                }
            }
        });
        match action {
            IdleAction::None => {}
            IdleAction::UnloadCached(taken) => self.unload_component(component, taken),
            IdleAction::UnloadClaims(failed) => self.unload_component(component, failed),
        }
    }

    /// Import and bind the optional component `lane` needs when it is
    /// unbound, each allocation under its claim (`Self::claim_growth`), in
    /// one change that keeps nothing: the import's resident weights held by
    /// its loader for the import's life, its upload peak only while it
    /// runs, and its graph constants for its binding's life. If device VRAM
    /// refuses while the opposing optional component (`Drafter` XOR `Vision`)
    /// is resident and idle for this lane, evicts (parks or unloads) the
    /// opposing component and retries once. If binding fails after a fresh
    /// import, the loader is unloaded so weight bytes are never leaked on the
    /// ledger.
    fn bind_component(&mut self, lane: ReservationLane) -> Result<(), DomainError> {
        self.bind_component_with_group(lane, true)
    }

    fn bind_component_preserving_group(&mut self, lane: ReservationLane) -> Result<(), DomainError> {
        self.bind_component_with_group(lane, false)
    }

    fn bind_component_with_group(
        &mut self,
        lane: ReservationLane,
        close_group: bool,
    ) -> Result<(), DomainError> {
        self.activate_idle_component(lane);
        let needs_bind = match lane {
            ReservationLane::Head => !self.family.head_is_bound(),
            ReservationLane::Vision => !self.family.vision_is_bound(),
            ReservationLane::Target => false,
        };
        if !needs_bind {
            if lane == ReservationLane::Head {
                self.drafter_yield.clear_restore_bank_reclaim();
            }
            return Ok(());
        }
        // Binding or restoring an optional component (host-RAM H2D copy, disk
        // import, or opposing-component eviction) is one-time lifecycle work,
        // never steady-state per-round host overhead: interrupt any open
        // host/verify turn up front so even a refused bind attempt followed by
        // plain-decode fallback never charges bind/import latency into the next
        // launch's `draft_ms`, `verify_ms`, `plain_ms`, or `O(k)`.
        self.host_idle();
        // Close any still-open prompt group into `IdleClass` (`CacheKind::GraphSlots`)
        // and idle any unused optional components so the ledger reclaims them
        // strictly in `Value` order if device VRAM is actually tight, instead
        // of unconditionally dropping warm `IdleClass` buffers when free VRAM
        // already covers the component import/restore.
        if close_group && self.group_class.is_some() {
            self.close_group()?;
        }
        self.idle_optional();
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|keeping| {
            let claiming = &keeping.claims();
            match self.try_bind_component(claiming, lane) {
                Ok(()) => Ok(()),
                Err(DomainError::Capacity(capacity))
                    if capacity.resource == ResourceKind::DeviceMemory =>
                {
                    // Phase-switch parking of an *actively bound* drafter head
                    // when encoding images (an idle drafter or idle vision
                    // encoder is already reclaimed synchronously by the ledger).
                    if lane == ReservationLane::Vision
                        && self.head_component.is_bound()
                        && self.evict_optional_component(
                            claiming,
                            OptionalComponent::Drafter,
                            ParkPolicy::PreferPark,
                        )?
                    {
                        return self.try_bind_component(claiming, lane);
                    }
                    Err(DomainError::Capacity(capacity))
                }
                Err(error) => Err(error),
            }
        })
    }

    fn try_bind_component(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
        lane: ReservationLane,
    ) -> Result<(), DomainError> {
        let device = self.domain.device().clone();
        match lane {
            ReservationLane::Head if !self.family.head_is_bound() => {
                if let Some((parked, park_reason)) = self.head_component.take_parked() {
                    let restore_began = std::time::Instant::now();
                    let bytes = parked.total_bytes();
                    let available_room = Some(
                        self.memory
                            .borrow()
                            .settled_read_after(self.resources.ledgers(), false)
                            .room_after(self.resources.ledgers())
                            .device
                            .room()
                            .saturating_sub(bytes),
                    );
                    let constants = crate::planning::device_claim_bytes_for_allocations(
                        device.backend(),
                        self.head_component
                            .loader()
                            .ok_or_else(|| DomainError::Input("head component is disabled".into()))?
                            .binding_constant_allocations()
                            .map_err(DomainError::Input)?,
                        available_room,
                    )
                    .map_err(DomainError::Input)?;
                    let head_demand = self
                        .family
                        .bound_head_demand(self.group_places().get())
                        .map_or(0, |demand| demand.device);
                    self.reclaim_bank_growth_for_drafter_restore(
                        bytes
                            .saturating_add(constants)
                            .saturating_add(head_demand),
                    );
                    // Claim both weights and binding constants before consuming
                    // `parked` so a capacity refusal leaves `parked` intact for
                    // retry after opposing-component eviction or bank relief.
                    let (weights, mut binding) = match (|| -> Result<_, DomainError> {
                        let weights = self.claim_growth(
                            claiming,
                            crate::memory::ledger::CommittedKind::Component,
                            crate::memory::ClaimDemand { device: bytes, ..Default::default() },
                        )?;
                        let binding = self.claim_growth(
                            claiming,
                            crate::memory::ledger::CommittedKind::Component,
                            crate::memory::ClaimDemand { device: constants, ..Default::default() },
                        )?;
                        Ok((weights, binding))
                    })() {
                        Ok(claims) => claims,
                        Err(error) => {
                            self.head_component.put_parked(parked, park_reason);
                            return Err(error);
                        }
                    };
                    let loader = self
                        .head_component
                        .loader()
                        .expect("parked head component holds a loader");
                    let resident = match loader.restore_from_parked(weights, parked) {
                        Ok(resident) => resident,
                        Err((error, parked)) => {
                            let domain_error = self.import_error(&error);
                            let retried = if matches!(
                                &domain_error,
                                DomainError::Capacity(c) if c.resource == ResourceKind::DeviceMemory
                            ) && self.resources.ledgers().device().reclaim(
                                bytes,
                                crate::memory::ledger::ReliefBoundary::Idle,
                            ) > 0
                            {
                                match self.claim_growth(
                                    claiming,
                                    crate::memory::ledger::CommittedKind::Component,
                                    crate::memory::ClaimDemand { device: bytes, ..Default::default() },
                                ) {
                                    Ok(weights) => {
                                        let loader = self
                                            .head_component
                                            .loader()
                                            .expect("parked head component holds a loader");
                                        match loader.restore_from_parked(weights, parked) {
                                            Ok(resident) => Ok(resident),
                                            Err((retry_err, parked)) => {
                                                self.head_component.put_parked(parked, park_reason);
                                                Err(self.import_error(&retry_err))
                                            }
                                        }
                                    }
                                    Err(claim_err) => {
                                        self.head_component.put_parked(parked, park_reason);
                                        Err(claim_err)
                                    }
                                }
                            } else {
                                self.head_component.put_parked(parked, park_reason);
                                Err(domain_error)
                            };
                            retried?
                        }
                    };
                    let bound = (|| -> Result<(), DomainError> {
                        binding.allocate(&device, |charges| self.family.bind_head(charges, resident, &self.definition))?;
                        let mut binding_claims = binding.into_claims();
                        let head_scratch = self.family.head_runtime_scratch_bytes();
                        let device_store = self.resources.ledgers().device().store();
                        for claim in &mut binding_claims {
                            let reserve = if claim.store() == device_store {
                                head_scratch
                            } else {
                                0
                            };
                            claim.fit_allocated_with_reserve(reserve);
                        }
                        self.head_component.mark_bound(binding_claims);
                        self.hold_bound_head(claiming)
                    })();
                    if bound.is_err() {
                        self.head_component.unload();
                    } else {
                        self.drafter_yield.clear_restore_bank_reclaim();
                        tracing::info!(
                            bytes,
                            restore_ms = restore_began.elapsed().as_secs_f64() * 1000.0,
                            "restored parked drafter head from host RAM"
                        );
                    }
                    return bound;
                }
                let head_weight_demand = self
                    .execution
                    .load()
                    .head_weight_demand()
                    .map_err(DomainError::Input)?;
                let head_device_weights = self.resources.ledgers().placed(&device, head_weight_demand).0;
                let head_upload_peak = self.execution.load().head_upload_peak_bytes();
                let available_room = Some(
                    self.memory
                        .borrow()
                        .settled_read_after(self.resources.ledgers(), false)
                        .room_after(self.resources.ledgers())
                        .device
                        .room()
                        .saturating_sub(head_device_weights),
                );
                let constants = {
                    let loader = self
                        .head_component
                        .loader()
                        .ok_or_else(|| DomainError::Input("head component is disabled".into()))?;
                    crate::planning::device_claim_bytes_for_allocations(
                        device.backend(),
                        loader.binding_constant_allocations().map_err(DomainError::Input)?,
                        available_room,
                    )
                    .map_err(DomainError::Input)?
                };
                let head_demand = self
                    .family
                    .bound_head_demand(self.group_places().get())
                    .map_or(0, |demand| demand.device);
                self.reclaim_bank_growth_for_drafter_restore(
                    head_device_weights
                        .saturating_add(head_upload_peak)
                        .saturating_add(constants)
                        .saturating_add(head_demand),
                );
                let loader = self
                    .head_component
                    .loader()
                    .ok_or_else(|| DomainError::Input("head component is disabled".into()))?;
                let import_started = std::time::Instant::now();
                let (resident, fresh) = self.import_component(
                    claiming,
                    loader,
                    head_weight_demand,
                    head_upload_peak,
                )?;
                let bound = (|| -> Result<(), DomainError> {
                    let mut binding = self.claim_growth(
                        claiming,
                        crate::memory::ledger::CommittedKind::Component,
                        crate::memory::ClaimDemand { device: constants, ..Default::default() },
                    )?;
                    binding.allocate(&device, |charges| self.family.bind_head(charges, resident, &self.definition))?;
                    let mut binding_claims = binding.into_claims();
                    let head_scratch = self.family.head_runtime_scratch_bytes();
                    let device_store = self.resources.ledgers().device().store();
                    for claim in &mut binding_claims {
                        let reserve = if claim.store() == device_store {
                            head_scratch
                        } else {
                            0
                        };
                        claim.fit_allocated_with_reserve(reserve);
                    }
                    self.head_component.mark_bound(binding_claims);
                    self.hold_bound_head(claiming)
                })();
                if bound.is_err() && fresh {
                    self.head_component.unload();
                } else if bound.is_ok() {
                    self.drafter_yield.clear_restore_bank_reclaim();
                    if fresh {
                        self.served.borrow_mut().drafter_import_seconds = import_started.elapsed().as_secs_f64();
                    }
                }
                bound
            }
            ReservationLane::Vision if !self.family.vision_is_bound() => {
                if let Some((parked, park_reason)) = self.vision_component.take_parked() {
                    let restore_began = std::time::Instant::now();
                    let bytes = parked.total_bytes();
                    let available_room = Some(
                        self.memory
                            .borrow()
                            .settled_read_after(self.resources.ledgers(), false)
                            .room_after(self.resources.ledgers())
                            .device
                            .room()
                            .saturating_sub(bytes),
                    );
                    let constants = crate::planning::device_claim_bytes_for_allocations(
                        device.backend(),
                        self.vision_component
                            .loader()
                            .ok_or_else(|| DomainError::Input("vision component is disabled".into()))?
                            .binding_constant_allocations()
                            .map_err(DomainError::Input)?,
                        available_room,
                    )
                    .map_err(DomainError::Input)?;
                    let (weights, mut binding) = match (|| -> Result<_, DomainError> {
                        let weights = self.claim_growth(
                            claiming,
                            crate::memory::ledger::CommittedKind::Component,
                            crate::memory::ClaimDemand { device: bytes, ..Default::default() },
                        )?;
                        let binding = self.claim_growth(
                            claiming,
                            crate::memory::ledger::CommittedKind::Component,
                            crate::memory::ClaimDemand { device: constants, ..Default::default() },
                        )?;
                        Ok((weights, binding))
                    })() {
                        Ok(claims) => claims,
                        Err(error) => {
                            self.vision_component.put_parked(parked, park_reason);
                            return Err(error);
                        }
                    };
                    let loader = self
                        .vision_component
                        .loader()
                        .expect("parked vision component holds a loader");
                    let resident = match loader.restore_from_parked(weights, parked) {
                        Ok(resident) => resident,
                        Err((error, parked)) => {
                            let domain_error = self.import_error(&error);
                            let retried = if matches!(
                                &domain_error,
                                DomainError::Capacity(c) if c.resource == ResourceKind::DeviceMemory
                            ) && self.resources.ledgers().device().reclaim(
                                bytes,
                                crate::memory::ledger::ReliefBoundary::Idle,
                            ) > 0
                            {
                                match self.claim_growth(
                                    claiming,
                                    crate::memory::ledger::CommittedKind::Component,
                                    crate::memory::ClaimDemand { device: bytes, ..Default::default() },
                                ) {
                                    Ok(weights) => {
                                        let loader = self
                                            .vision_component
                                            .loader()
                                            .expect("parked vision component holds a loader");
                                        match loader.restore_from_parked(weights, parked) {
                                            Ok(resident) => Ok(resident),
                                            Err((retry_err, parked)) => {
                                                self.vision_component.put_parked(parked, park_reason);
                                                Err(self.import_error(&retry_err))
                                            }
                                        }
                                    }
                                    Err(claim_err) => {
                                        self.vision_component.put_parked(parked, park_reason);
                                        Err(claim_err)
                                    }
                                }
                            } else {
                                self.vision_component.put_parked(parked, park_reason);
                                Err(domain_error)
                            };
                            retried?
                        }
                    };
                    let bound = (|| -> Result<(), DomainError> {
                        binding.allocate(&device, |charges| self.family.bind_vision(charges, resident, &self.definition))?;
                        let mut binding_claims = binding.into_claims();
                        binding_claims
                            .iter_mut()
                            .for_each(crate::memory::ledger::Claim::fit_allocated);
                        self.vision_component.mark_bound(binding_claims);
                        Ok(())
                    })();
                    if bound.is_err() {
                        self.vision_component.unload();
                    } else {
                        tracing::info!(
                            bytes,
                            restore_ms = restore_began.elapsed().as_secs_f64() * 1000.0,
                            "restored parked vision component from host RAM"
                        );
                    }
                    return bound;
                }
                let vision_weight_demand = self
                    .execution
                    .load()
                    .vision_weight_demand()
                    .map_err(DomainError::Input)?;
                let vision_device_weights = self.resources.ledgers().placed(&device, vision_weight_demand).0;
                let loader = self
                    .vision_component
                    .loader()
                    .ok_or_else(|| DomainError::Input("vision component is disabled".into()))?;
                let available_room = Some(
                    self.memory
                        .borrow()
                        .settled_read_after(self.resources.ledgers(), false)
                        .room_after(self.resources.ledgers())
                        .device
                        .room()
                        .saturating_sub(vision_device_weights),
                );
                let constants = crate::planning::device_claim_bytes_for_allocations(
                    device.backend(),
                    loader.binding_constant_allocations().map_err(DomainError::Input)?,
                    available_room,
                )
                .map_err(DomainError::Input)?;
                let import_started = std::time::Instant::now();
                let (resident, fresh) = self.import_component(
                    claiming,
                    loader,
                    vision_weight_demand,
                    self.execution.load().vision_upload_peak_bytes(),
                )?;
                let bound = (|| -> Result<(), DomainError> {
                    let mut binding = self.claim_growth(
                        claiming,
                        crate::memory::ledger::CommittedKind::Component,
                        crate::memory::ClaimDemand { device: constants, ..Default::default() },
                    )?;
                    binding.allocate(&device, |charges| self.family.bind_vision(charges, resident, &self.definition))?;
                    let mut binding_claims = binding.into_claims();
                    binding_claims
                        .iter_mut()
                        .for_each(crate::memory::ledger::Claim::fit_allocated);
                    self.vision_component.mark_bound(binding_claims);
                    Ok(())
                })();
                if bound.is_err() && fresh {
                    self.vision_component.unload();
                } else if bound.is_ok() && fresh {
                    self.served.borrow_mut().vision_import_seconds = import_started.elapsed().as_secs_f64();
                }
                bound
            }
            _ => Ok(()),
        }
    }

    /// `loader`'s component, imported where it is not yet: its `resident`
    /// demand claimed across each store its weights lie in for the import's
    /// life, kept by the loader, and its upload `peak` (staged through host
    /// RAM where that is a store apart) claimed only while the import runs,
    /// each in `claiming`. Returns `(resident, fresh)` where `fresh` is true
    /// if this call imported it.
    fn import_component<T: Clone>(
        &self,
        claiming: &crate::memory::ledger::Claiming,
        loader: &ComponentLoader<T>,
        resident: crate::memory::ClaimDemand,
        peak: u64,
    ) -> Result<(T, bool), DomainError> {
        match loader.resident() {
            Some(resident) => Ok((resident, false)),
            None => {
                use crate::memory::{ClaimDemand, ledger::CommittedKind};
                let weights = self.claim_growth(claiming, CommittedKind::Component, resident)?;
                let upload = self.claim_growth(claiming, CommittedKind::Upload, ClaimDemand { device: peak, staged: peak, ..Default::default() })?;
                loader
                    .import(weights, upload)
                    .map(|imported| (imported, true))
                    .map_err(|error| self.import_error(&error))
            }
        }
    }

    /// Map a component import failure to its [`DomainError`] class, preserving
    /// capacity, device, and invariant failures instead of flattening them to
    /// [`DomainError::Input`].
    fn import_error(&self, error: &crate::ResidencyError) -> DomainError {
        use crate::{AllocationError, DeviceError, ResidencyError, SubmitError, WeightImportError};
        let ledgers = self.resources.ledgers();
        let device = self.domain.device();
        match error {
            ResidencyError::Import(WeightImportError::Refused { contract, required, available, .. }) => {
                let store = ledgers.of_contract(device, *contract).store();
                DomainError::Capacity(CapacityError::new(
                    match store == ledgers.device().store() {
                        true => ResourceKind::DeviceMemory,
                        false => ResourceKind::HostStaging,
                    },
                    *required,
                    *available,
                ))
            }
            ResidencyError::Import(WeightImportError::Allocation(
                AllocationError::Tensor(error)
                | AllocationError::Workflow(seismic::WorkflowError::TensorView(error)),
            )) => match error {
                seismic::TensorError::Execution(execution) => {
                    if let Some(capacity) = DomainError::execution_capacity_refusal(
                        execution,
                        ledgers.has_separate_host(),
                        0,
                        0,
                    ) {
                        DomainError::Capacity(capacity)
                    } else {
                        DomainError::Device(DeviceError::Execution(format!("component import: {error}")))
                    }
                }
                other => DomainError::Device(DeviceError::Execution(format!("component import: {other}"))),
            },
            ResidencyError::Import(WeightImportError::Submit(SubmitError::Capacity(capacity))) => {
                DomainError::Capacity(
                    capacity.clone().normalize_resource(ledgers.has_separate_host()),
                )
            }
            ResidencyError::Import(WeightImportError::Submit(SubmitError::Device(error)))
            | ResidencyError::Import(WeightImportError::Completion(error)) => {
                DomainError::Device(error.clone())
            }
            ResidencyError::Import(WeightImportError::Device(message)) => {
                DomainError::Device(DeviceError::Execution(message.clone()))
            }
            ResidencyError::Import(WeightImportError::Submit(SubmitError::Invariant(error)))
            | ResidencyError::Import(WeightImportError::Invariant(error))
            | ResidencyError::Import(WeightImportError::Allocation(AllocationError::Plan(error))) => {
                DomainError::Invariant(error.clone())
            }
            other => DomainError::Input(other.to_string()),
        }
    }

    /// Reserve capacity for one group: the front queued step's slots when
    /// the group claims it, otherwise its provisioned state, advances and
    /// launch leases.
    ///
    /// It allocates nothing of its own: every allocation the group needs is
    /// provisioning's ([`Self::provision`]), so after the group was
    /// provisioned, provisioning it again here grows nothing and no memory
    /// refusal reaches a reservation.
    pub fn reserve(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
    ) -> Result<DomainReservation, DomainError> {
        self.reserve_capped(bindings, operations, None)
    }

    /// Like [`Self::reserve`], passing `max_places` into [`Self::provision_capped`]
    /// so a mid-submit byte-capacity retry capped to 1 place never re-opens a
    /// wide multi-place `GroupClass` inside `reserve`.
    pub fn reserve_capped(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        max_places: Option<usize>,
    ) -> Result<DomainReservation, DomainError> {
        let requirements = self.requirements(operations)?;
        if requirements.claim {
            let slots = self.claim_slots(operations).expect("invariant violated: a claimable group lost its queued step");
            return Ok(DomainReservation {
                requirements,
                resources: ReservedResources::Target(TargetGraphReservation::Claim(slots)),
            });
        }
        // The owner applied any state ceiling when it provisioned the group.
        self.provision_capped(bindings, operations, None, max_places)?;
        // Provisioning may relocate a shared tail into a fresh page. Recompute
        // row demand against that layout: the next append can now fit in place.
        let requirements = self.requirements(operations)?;
        self.can_reserve(&requirements)
            .map_err(DomainError::Capacity)?;
        let reads_target = requirements.lane == ReservationLane::Head && self.head_reads_target();
        // Each lease and state was found available above: one missing now
        // is a broken invariant, which would drop what was taken before it.
        let invariant = |detail: &str, error: CapacityError| -> ! {
            panic!("invariant violated: {detail} changed after availability check: {error}")
        };
        let boundary = self.boundary.take();
        let resources = match requirements.lane {
            ReservationLane::Target => {
                let graph = self.resources.target_graph();
                let graph_workspace = graph
                    .acquire_workspace()
                    .unwrap_or_else(|error| invariant("target graph workspace", error));
                let output = || {
                    graph
                        .acquire_output()
                        .unwrap_or_else(|error| invariant("target graph output", error))
                };
                let (graph_output, spare_output) = (output(), output());
                let readout = self.resources.target_readout_graph(requirements.projected);
                let readout_workspace = readout
                    .acquire_workspace()
                    .unwrap_or_else(|error| invariant("target readout workspace", error));
                let readout_output = readout
                    .acquire_output()
                    .unwrap_or_else(|error| invariant("target readout output", error));
                ReservedResources::Target(TargetGraphReservation::Launch(TargetLaunchReservation {
                    advances: Vec::with_capacity(operations.len()),
                    graph_workspace,
                    graph_output,
                    spare_output,
                    readout_workspace,
                    readout_output,
                    priming: None,
                    front: None,
                    boundary,
                }))
            }
            ReservationLane::Head => {
                let graph = self.resources.head_graph().expect("checked head graph");
                ReservedResources::Head(
                    graph
                        .acquire_workspace()
                        .unwrap_or_else(|error| invariant("head graph workspace", error)),
                    graph
                        .acquire_output()
                        .unwrap_or_else(|error| invariant("head graph output", error)),
                    if reads_target {
                        HeadReservation::TargetReads(Vec::with_capacity(operations.len()))
                    } else {
                        HeadReservation::Advances(Vec::with_capacity(operations.len()))
                    },
                )
            }
            ReservationLane::Vision => {
                let graph = self.resources.vision_graph().expect("checked vision graph");
                let class = image_patch_rows(requirements.pool).map_err(DomainError::Capacity)?;
                ReservedResources::Vision(
                    graph
                        .acquire_workspace(class)
                        .unwrap_or_else(|error| invariant("vision graph workspace", error)),
                    graph
                        .acquire_output(class)
                        .unwrap_or_else(|error| invariant("vision graph output", error)),
                )
            }
        };
        let mut resources = resources;
        match &mut resources {
            ReservedResources::Target(TargetGraphReservation::Launch(
                TargetLaunchReservation {
                    advances, priming, front, ..
                },
            )) => {
                if let [
                    Operation::Forward {
                        request,
                        prime: Some(prime),
                        ..
                    },
                ] = operations
                {
                    if !prime.tokens.is_empty() {
                        let graph = self.resources.head_graph().expect("checked head graph");
                        let graph_workspace = graph
                            .acquire_workspace()
                            .unwrap_or_else(|error| invariant("drafter entry workspace", error));
                        let graph_output = graph
                            .acquire_output()
                            .unwrap_or_else(|error| invariant("drafter entry output", error));
                        let state = self
                            .take_head_state(*request)
                            .expect("reservation preflight established drafter ownership");
                        let rows = prime.tokens.len();
                        match OwnedStateAdvance::begin(state, rows) {
                            Ok(advance) => {
                                *priming = Some(PrimingReservation {
                                    advance,
                                    graph_workspace,
                                    graph_output,
                                })
                            }
                            Err((_, error)) => panic!("invariant violated: drafter state capacity changed after availability check: {error}"),
                        }
                    }
                }
                for operation in operations {
                    let request = operation.request();
                    let state = self
                        .take_target_state(request)
                        .expect("reservation preflight established target ownership");
                    advances.push(begin_rows(state, operation, "target"));
                }
                if operations.iter().any(|operation| operation.chain().is_some()) {
                    match self.reserve_front(operations, priming.as_ref()) {
                        Ok(head) => *front = Some(head),
                        Err(error) => {
                            for (operation, advance) in operations.iter().zip(advances.drain(..)) {
                                self.put_target_state(operation.request(), advance.abort());
                            }
                            if let (Some(priming), [operation]) = (priming.take(), operations) {
                                self.put_head_state(operation.request(), priming.advance.abort());
                            }
                            return Err(error);
                        }
                    }
                }
            }
            ReservedResources::Head(_, _, HeadReservation::TargetReads(states)) => {
                for operation in operations {
                    states.push(
                        self.take_target_state(operation.request())
                            .expect("reservation preflight established target ownership"),
                    );
                }
            }
            ReservedResources::Head(_, _, HeadReservation::Advances(advances)) => {
                for operation in operations {
                    let request = operation.request();
                    let state = self
                        .take_head_state(request)
                        .expect("reservation preflight established head ownership");
                    advances.push(begin_rows(state, operation, "head"));
                }
            }
            _ => {}
        }
        Ok(DomainReservation {
            requirements,
            resources,
        })
    }
    /// The front head launch behind the chained forwards `operations`,
    /// secured as they are reserved, and its launch leases: of the prompt's
    /// closing chunk entering rows by its drafter entry `priming`, its one
    /// head advance following that entry; otherwise, per forward, its head
    /// advance of one committed entry row and a scratch row per front row
    /// over the request's accepted head state, taken out of `head`.
    /// Reservation checked what it takes, so a refusal is a broken
    /// invariant, and returns every state it took.
    fn reserve_front(
        &mut self,
        operations: &[Operation],
        priming: Option<&PrimingReservation>,
    ) -> Result<HeldFront, DomainError> {
        let graph = self.resources.head_graph().expect("checked head graph");
        let changed = |detail: &str, error: String| {
            DomainError::invariant(format!("{detail} changed after availability check: {error}"))
        };
        let graph_workspace = graph
            .acquire_workspace()
            .map_err(|error| changed("front head workspace", error.to_string()))?;
        let graph_output = graph
            .acquire_output()
            .map_err(|error| changed("front head output", error.to_string()))?;
        if let Some(priming) = priming {
            let [operation] = operations else {
                return Err(DomainError::invariant("a drafter entry primes a launch of more than its prompt chunk"));
            };
            let advance = priming
                .advance
                .successor(1)
                .map_err(|error| changed("head state capacity", error.to_string()))?;
            let slots = vec![SecuredFrontSlot { request: operation.request(), advance, selects: front_selects(operation) }];
            return Ok(HeldFront::Entry(FrontHead { slots, graph_workspace, graph_output }));
        }
        let mut head = FrontHead { slots: Vec::with_capacity(operations.len()), graph_workspace, graph_output };
        for operation in operations {
            let request = operation.request();
            // Take-out: the request's accepted head state, returned by its
            // outcome's reconcile or abort (`TargetHeadAdvances::Front`), or
            // here on refusal (`HeldFront::release`).
            let state = self
                .take_head_state(request)
                .expect("reservation preflight established head ownership");
            match OwnedStateAdvance::begin_rows(state, 1, 0, operation.front_rows()) {
                Ok(advance) => head.slots.push(SecuredFrontSlot { request, advance, selects: front_selects(operation) }),
                Err((state, error)) => {
                    self.put_head_state(request, state);
                    HeldFront::Accepted(head).release(&mut self.requests);
                    return Err(changed("head state capacity", error.to_string()));
                }
            }
        }
        Ok(HeldFront::Accepted(head))
    }

    /// The domain over `family`, and the one [`StateBindings`] of its stores.
    /// Boxed from its making: a domain is twelve kilobytes, which every
    /// frame that moves one on to its owner would otherwise hold.
    pub fn with_family(
        execution: Rc<ExecutionPlan>,
        definition: Rc<ModelDefinition>,
        resources: AllocatedResources,
        memory: DeviceReader,
        target_state: StoreBindings,
        head_state: Option<StoreBindings>,
        head_loader: Option<ComponentLoader<ResidentHead>>,
        vision_loader: Option<ComponentLoader<ResidentVision>>,
        family: F,
        mut recorded: crate::memory::ledger::Recorded,
        request_slot: crate::memory::ledger::Claim,
    ) -> Result<(Box<Self>, StateBindings), DomainError> {
        assert_eq!(
            request_slot.kind(),
            crate::memory::ledger::CommittedKind::RequestSlot,
            "invariant violated: a domain's request slot is a {:?} claim",
            request_slot.kind()
        );
        if let Some(head) = &head_state {
            assert_eq!(
                (head.pool().granule(), head.pool().block_bytes()),
                (target_state.pool().granule(), target_state.pool().block_bytes()),
                "invariant violated: head and target state stores do not share one state pool"
            );
        }
        let owner = resources.ledgers().changes().own();
        // The load's last allocation is behind it, and the OS has since
        // refilled the free pages its allocations took from the file cache:
        // the arena's claim, the first serving claims and the bank's first
        // target are judged by a reading taken now, not by the one the
        // load's last claim was made on. Where a change of ours off this
        // thread stands beside it, they are judged by the last reading with
        // every claim since counted; the owner's first step owes a reading
        // and takes it.
        // When a host tier is planned, `ExecutorDomain::begin_host_backing`
        // takes the settled post-startup reading and starts background backing
        // once all mandatory startup allocations (including `bind_head`) have
        // completed.
        if !family.has_planned_host_tier() && memory.read_at_event_after(resources.ledgers(), true).is_none() {
            tracing::debug!(target: MEMORY_TRACE, "the domain's opening memory read deferred: a change of ours stood beside the sample");
        }
        // The arena: the load's graph scratch and the target graphs' bound
        // constants (the floor's group buffers and the held pass's, among
        // them) as their allocations charged them, with groups of one
        // place; a group's class beyond it is claimed as the group opens
        // (`Self::open_group`).
        let arena = recorded.claim_arena(resources.ledgers().device());
        let id = resources.domain().clone();
        let resources = Rc::new(resources);
        let family = Rc::new(family);
        let served = Rc::new(RefCell::new(serving_heap::Served::default()));
        let wants_idle_class_gap = Rc::new(std::cell::Cell::new(false));
        let queue_pinned = Rc::new(std::cell::Cell::new(false));
        let prefix_evictor: Rc<RefCell<Option<PrefixEvictor>>> = Rc::new(RefCell::new(None));
        let prefix_valuer: Rc<RefCell<Option<PrefixValuer>>> = Rc::new(RefCell::new(None));
        let target_store = Rc::clone(&target_state);
        let head_store = head_state.as_ref().map(|state| Rc::clone(state));
        let mut domain = Box::new(Self {
            execution,
            definition,
            resources,
            arena,
            _recorded: recorded.into_claims(),
            requests: BTreeMap::new(),
            boundary: None,
            request_slot,
            state_slabs: state::StateSlabs::default(),
            state_pool_release: None,
            domain: ResourceDomain::new(id, memory.device().clone()),
            memory: RefCell::new(memory),
            target_store,
            head_store,
            family,
            head_component: serving_heap::OptionalSlot::from_loader(head_loader),
            drafter_yield: serving_heap::RuntimeDrafterYield::default(),
            vision_component: serving_heap::OptionalSlot::from_loader(vision_loader),
            queue: queue::Queue::Empty,
            queue_pinned,
            prefix_evictor,
            prefix_valuer,
            selection_read: None,
            target_timing: None,
            trace_host_steps: std::env::var_os("MAGNITUDE_TRACE_HOST_STEP").is_some(),
            planned: Vec::new(),
            served,
            measurement_claim: None,
            group_class: None,
            idle_class: state::IdleClass::default(),
            wants_idle_class_gap,
            multi_place_stepdown_at: None,
            #[cfg(test)]
            test_parks_drafter_for_prefill: false,
            answered: RefCell::default(),
            next_flight: 0,
            host_turn: None,
            verify_turns: in_flight::VerifyTurns::default(),
            measures: None,
            measures_generation: 0,
            streamed_layers: None,
            hydration_contract: RefCell::new(None),
            mongrel_prefix_slabs: Rc::new(RefCell::new(IsolatedMongrelPrefixCache::new(
                IsolatedMongrelPrefixCache::DEFAULT_MAX_ENTRIES,
            ))),
            decode_price_cache: RefCell::new(None),
            resize_held: ResizeHeld::default(),
            shrink_step: false,
            growth_refused: [None; crate::planning::BankTier::COUNT],
            last_grow_pause: [None; crate::planning::BankTier::COUNT],
            pending_grow_seconds: [None; crate::planning::BankTier::COUNT],
            running_release: None,
            _owner: owner,
            teardown: Default::default(),
        });
        domain.attach_reclaimers();
        if (domain.fronts()
            || domain.fronts_target()
            || domain.execution.policy().method().draft_rows() > 0)
            && domain.is_partial_expert_bank()
        {
            if let Some(bank) = domain.family.expert_bank() {
                bank.enable_shadows();
            }
        }
        let bindings = StateBindings {
            target: target_state,
            head: head_state,
        };
        Ok((domain, bindings))
    }

    /// Wire uniform synchronous `LocalReclaimer`s for all owner-thread caches
    /// using strictly `Weak` references (zero reference cycles; revoked before
    /// teardown in `Drop`).
    fn attach_reclaimers(&mut self) {
        let device_store = self.resources.ledgers().device().store();
        let make_gs_reclaimer = |for_device: bool| {
            let fam = Rc::downgrade(&self.family);
            let res = Rc::downgrade(&self.resources);
            let srv = Rc::downgrade(&self.served);
            let gap = Rc::downgrade(&self.wants_idle_class_gap);
            let ic = self.idle_class.weak();
            crate::memory::ledger::LocalReclaimer::new(move |_need, boundary| {
                if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let (Some(fam), Some(res), Some(srv), Some(gap), Some(ic)) =
                    (fam.upgrade(), res.upgrade(), srv.upgrade(), gap.upgrade(), ic.upgrade())
                else {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                };
                if res.releasing_slots() {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let store = if for_device {
                    res.ledgers().device().store()
                } else {
                    res.ledgers().host().store()
                };
                let (has_ic, has_places, ic_freed) = {
                    let inner = ic.borrow();
                    (
                        !inner.cached.is_empty() || inner.places.is_some(),
                        inner.places.is_some(),
                        inner.detached_bytes_in(&store),
                    )
                };
                let vision_has_idle = res
                    .vision_graph()
                    .is_some_and(crate::VisionGraphPool::has_idle_slots);
                let vision_freed = res
                    .vision_graph()
                    .map_or(0, |pool| pool.idle_bytes_in(&store));
                if !has_ic && !vision_has_idle {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                }
                if has_ic && !fam.expert_bank().is_none_or(|bank| bank.in_gap()) {
                    if vision_has_idle && vision_freed > 0 {
                        res.release_idle_vision_slots_now();
                        return Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(vision_freed));
                    }
                    gap.set(true);
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                gap.set(false);
                let retired = if has_places {
                    ExecutorDomain::detach_idle_class_group(&*fam, &res, &ic.borrow(), &srv, Quiet(()))
                        .map_err(|error| crate::memory::ledger::ReclaimError::Invariant(error.to_string()))?
                } else {
                    None
                };
                let cache = ic.borrow_mut().release();
                res.release_idle_slots_now(cache, retired);
                let freed = ic_freed.saturating_add(vision_freed);
                Ok(if freed > 0 {
                    crate::memory::ledger::ReclaimOutcome::Reclaimed(freed)
                } else {
                    crate::memory::ledger::ReclaimOutcome::AtFloor
                })
            })
        };
        self.idle_class
            .attach_reclaimers(device_store.clone(), make_gs_reclaimer(true), make_gs_reclaimer(false));

        let make_drafter_reclaimer = |for_device: bool| {
            let fam = Rc::downgrade(&self.family);
            let res = Rc::downgrade(&self.resources);
            let srv = Rc::downgrade(&self.served);
            let head = self.head_component.weak();
            let vision = self.vision_component.weak();
            crate::memory::ledger::LocalReclaimer::new(move |_need, boundary| {
                if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let (Some(fam), Some(res), Some(srv), Some(head)) =
                    (fam.upgrade(), res.upgrade(), srv.upgrade(), head.upgrade())
                else {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                };
                let vision = vision.upgrade();
                reclaim_idle_optional(
                    &*fam,
                    &res,
                    &srv,
                    &head,
                    vision.as_deref(),
                    OptionalComponent::Drafter,
                    ParkPolicy::PreferPark,
                    for_device,
                )
            })
        };
        self.head_component.attach_reclaimers(
            &device_store,
            make_drafter_reclaimer(true),
            make_drafter_reclaimer(false),
        );

        let make_vision_reclaimer = |for_device: bool| {
            let fam = Rc::downgrade(&self.family);
            let res = Rc::downgrade(&self.resources);
            let srv = Rc::downgrade(&self.served);
            let vision = self.vision_component.weak();
            crate::memory::ledger::LocalReclaimer::new(move |_need, boundary| {
                if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let (Some(fam), Some(res), Some(srv), Some(vision)) =
                    (fam.upgrade(), res.upgrade(), srv.upgrade(), vision.upgrade())
                else {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                };
                reclaim_idle_optional(
                    &*fam,
                    &res,
                    &srv,
                    &vision,
                    None,
                    OptionalComponent::Vision,
                    ParkPolicy::ParkIfFreeHost,
                    for_device,
                )
            })
        };
        self.vision_component.attach_reclaimers(
            &device_store,
            make_vision_reclaimer(true),
            make_vision_reclaimer(false),
        );

        // Single owner for shrinking empty state slabs and synchronously
        // returning freed physical blocks across BOTH `HistoryState` and
        // `RecurrentState` pools. `shrink_by_pool` releases empty slabs from
        // both pools at once on hybrid models, so returning only one pool would
        // orphan the other pool's freed granules in `Holding::Pool`. Uses
        // `StateSlabsInner::protected_steps` so live requests' reserved and
        // provisioning slabs are never unbacked during synchronous reclaim.
        let shrink_and_return_state_pools = |res: &AllocatedResources,
                                             target: &magnitude_state::StateStore,
                                             head: Option<&magnitude_state::StateStore>,
                                             slabs: &RefCell<state::StateSlabsInner>,
                                             kind: crate::memory::ledger::CacheKind,
                                             primary_class: crate::memory::ledger::PoolClass,
                                             need: u64|
         -> Result<(u64, bool), crate::memory::ledger::ReclaimError> {
            use crate::memory::ledger::PoolClass;
            let history_pool = target.pool().clone();
            let recurrent_pool = target.recurrent_pool().cloned();
            let changes = res.ledgers().changes().clone();
            let (target_next, head_next) = {
                let s = slabs.borrow();
                (s.protected_steps(false), s.protected_steps(true))
            };
            let returned = changes.change(|_| -> Result<u64, crate::memory::ledger::ReclaimError> {
                let mut rel = target
                    .shrink_by_pool(&target_next)
                    .map_err(|error| crate::memory::ledger::ReclaimError::Invariant(error.to_string()))?;
                if let Some(head) = head {
                    let h = head
                        .shrink_by_pool(&head_next)
                        .map_err(|error| crate::memory::ledger::ReclaimError::Invariant(error.to_string()))?;
                    rel.history += h.history;
                    rel.recurrent += h.recurrent;
                }
                {
                    let mut inner = slabs.borrow_mut();
                    inner.shrink_cache(PoolClass::HistoryState, kind, rel.history);
                    inner.shrink_cache(PoolClass::RecurrentState, kind, rel.recurrent);
                }
                let mut total = 0u64;
                if primary_class == PoolClass::HistoryState || rel.history > 0 {
                    let h_need = if primary_class == PoolClass::HistoryState {
                        need.max(rel.history)
                    } else {
                        rel.history
                    };
                    total = total.saturating_add(
                        history_pool
                            .return_freed_sync(h_need)
                            .map_err(|error| crate::memory::ledger::ReclaimError::Invariant(error.to_string()))?,
                    );
                }
                if let Some(r_pool) = &recurrent_pool {
                    if primary_class == PoolClass::RecurrentState || rel.recurrent > 0 {
                        let r_need = if primary_class == PoolClass::RecurrentState {
                            need.saturating_sub(total).max(rel.recurrent)
                        } else {
                            rel.recurrent
                        };
                        total = total.saturating_add(
                            r_pool
                                .return_freed_sync(r_need)
                                .map_err(|error| crate::memory::ledger::ReclaimError::Invariant(error.to_string()))?,
                        );
                    }
                }
                Ok(total)
            })?;
            let releasing = history_pool.releasing() || recurrent_pool.as_ref().is_some_and(seismic::Pool::releasing);
            Ok((returned, releasing))
        };

        let make_spare_reclaimer = |class: crate::memory::ledger::PoolClass| {
            let fam = Rc::downgrade(&self.family);
            let res = Rc::downgrade(&self.resources);
            let target = Rc::downgrade(&self.target_store);
            let head = self.head_store.as_ref().map(Rc::downgrade);
            let slabs = self.state_slabs.weak();
            let pinned = Rc::downgrade(&self.queue_pinned);
            crate::memory::ledger::LocalReclaimer::new(move |need, boundary| {
                if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let (Some(fam), Some(res), Some(target), Some(slabs), Some(pinned)) = (
                    fam.upgrade(),
                    res.upgrade(),
                    target.upgrade(),
                    slabs.upgrade(),
                    pinned.upgrade(),
                ) else {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                };
                if pinned.get() || !fam.expert_bank().is_none_or(|bank| bank.in_gap()) {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                if class == crate::memory::ledger::PoolClass::RecurrentState && target.recurrent_pool().is_none() {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                }
                let head = head.as_ref().and_then(std::rc::Weak::upgrade);
                let (returned, releasing) = shrink_and_return_state_pools(
                    &res,
                    &target,
                    head.as_deref(),
                    &slabs,
                    crate::memory::ledger::CacheKind::Spare,
                    class,
                    need,
                )?;
                if returned > 0 {
                    Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(returned))
                } else if releasing {
                    Ok(crate::memory::ledger::ReclaimOutcome::Pending)
                } else {
                    Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
                }
            })
        };

        let history_row_bytes_per_token = serving_heap::history_bytes_per_token(self.execution.resources());
        let retained_entry_bytes = self.retained_entry_bytes();
        let make_prefix_reclaimer = |class: crate::memory::ledger::PoolClass| {
            let fam = Rc::downgrade(&self.family);
            let res = Rc::downgrade(&self.resources);
            let target = Rc::downgrade(&self.target_store);
            let head = self.head_store.as_ref().map(Rc::downgrade);
            let slabs = self.state_slabs.weak();
            let pinned = Rc::downgrade(&self.queue_pinned);
            let evictor = Rc::downgrade(&self.prefix_evictor);
            let mongrel_slabs = Rc::downgrade(&self.mongrel_prefix_slabs);
            let valuer = Rc::downgrade(&self.prefix_valuer);
            let srv = Rc::downgrade(&self.served);
            crate::memory::ledger::LocalReclaimer::new(move |need, boundary| {
                if boundary == crate::memory::ledger::ReliefBoundary::InFlight {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let (Some(fam), Some(res), Some(target), Some(slabs), Some(pinned), Some(evictor), Some(mongrel_slabs)) = (
                    fam.upgrade(),
                    res.upgrade(),
                    target.upgrade(),
                    slabs.upgrade(),
                    pinned.upgrade(),
                    evictor.upgrade(),
                    mongrel_slabs.upgrade(),
                ) else {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                };
                if pinned.get() || !fam.expert_bank().is_none_or(|bank| bank.in_gap()) {
                    return Ok(crate::memory::ledger::ReclaimOutcome::Pending);
                }
                let evict_one = evictor.borrow().clone();
                if evict_one.is_none() && mongrel_slabs.borrow().is_empty() {
                    if target.mongrelkv_device_cache_stats().device_cache_entries > 0 {
                        target.invalidate_mongrelkv_device_cache();
                    }
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                }
                if class == crate::memory::ledger::PoolClass::RecurrentState && target.recurrent_pool().is_none() {
                    return Ok(crate::memory::ledger::ReclaimOutcome::AtFloor);
                }
                if target.mongrelkv_device_cache_stats().device_cache_entries > 0 {
                    target.invalidate_mongrelkv_device_cache();
                }
                let head = head.as_ref().and_then(std::rc::Weak::upgrade);
                let valuer_fn = valuer.upgrade().and_then(|v| v.borrow().clone());
                let srv_rc = srv.upgrade();
                let bank_gated = boundary == crate::memory::ledger::ReliefBoundary::BankIdle;
                let mut total_returned = 0u64;
                let mut any_releasing = false;
                let mut evicted = 0u64;
                let mut remaining_entries: Option<usize> = None;
                while total_returned < need {
                    if bank_gated && !res.ledgers().device().pool_prefix_yields_to_bank(class) {
                        break;
                    }
                    let evicted_standard = evict_one.as_ref().is_some_and(|f| (f)());
                    let evicted_any = if evicted_standard {
                        true
                    } else {
                        mongrel_slabs.borrow_mut().evict_oldest()
                    };
                    if !evicted_any {
                        break;
                    }
                    evicted += 1;
                    let (returned, releasing) = shrink_and_return_state_pools(
                        &res,
                        &target,
                        head.as_deref(),
                        &slabs,
                        crate::memory::ledger::CacheKind::Prefix,
                        class,
                        need.saturating_sub(total_returned),
                    )?;
                    total_returned = total_returned.saturating_add(returned);
                    any_releasing |= releasing;
                    if let Some(ref valuer_fn) = valuer_fn {
                        let valuation = (valuer_fn)();
                        remaining_entries = Some(valuation.map_or(0, |v| v.entries));
                        let seconds_per_token = srv_rc
                            .as_ref()
                            .and_then(|s| s.borrow().effective_prefill_seconds_per_token());
                        serving_heap::apply_prefix_valuation(
                            &slabs.borrow(),
                            valuation,
                            seconds_per_token,
                            history_row_bytes_per_token,
                            retained_entry_bytes,
                        );
                    }
                }
                if evicted > 0 {
                    let device = res.ledgers().device();
                    let bank_spb = device.estimate().bank_value().seconds_per_byte();
                    let bank_marginal_prefix_spb = device
                        .bank_marginal_prefix_value()
                        .map(|v| v.seconds_per_byte());
                    tracing::info!(
                        ?boundary,
                        pool_class = ?class,
                        need,
                        evicted,
                        returned = total_returned,
                        ?remaining_entries,
                        bank_spb,
                        ?bank_marginal_prefix_spb,
                        "prefix cache evicted during synchronous reclaim"
                    );
                }
                if total_returned > 0 {
                    Ok(crate::memory::ledger::ReclaimOutcome::Reclaimed(total_returned))
                } else if any_releasing {
                    Ok(crate::memory::ledger::ReclaimOutcome::Pending)
                } else {
                    Ok(crate::memory::ledger::ReclaimOutcome::AtFloor)
                }
            })
        };

        self.state_slabs.attach_reclaimers(
            [
                make_spare_reclaimer(crate::memory::ledger::PoolClass::HistoryState),
                make_spare_reclaimer(crate::memory::ledger::PoolClass::RecurrentState),
            ],
            [
                make_prefix_reclaimer(crate::memory::ledger::PoolClass::HistoryState),
                make_prefix_reclaimer(crate::memory::ledger::PoolClass::RecurrentState),
            ],
        );
    }

    #[cfg(any(test, feature = "fixtures"))]
    fn detach_reclaimers(&mut self) {
        self.idle_class.detach_reclaimers();
        self.head_component.detach_reclaimers();
        self.vision_component.detach_reclaimers();
        self.state_slabs.detach_reclaimers();
    }

    /// Register the scheduler's synchronous prefix evictor callback, invoked
    /// by `PrefixReclaimer` on the owner thread during admission and idle
    /// relief to evict one lowest-value unpinned prefix entry at a time.
    pub fn register_prefix_evictor(&self, evictor: Rc<dyn Fn() -> bool>) {
        *self.prefix_evictor.borrow_mut() = Some(evictor);
    }

    /// Register the scheduler's live prefix-valuation callback, invoked after
    /// each eviction inside `make_prefix_reclaimer` so `ReliefBoundary::BankIdle`
    /// reclaim re-values remaining entries immediately and stops as soon as
    /// remaining retained prefixes outvalue `CacheKind::Bank`.
    pub fn register_prefix_valuer(&self, valuer: Rc<dyn Fn() -> Option<PrefixValuation>>) {
        *self.prefix_valuer.borrow_mut() = Some(valuer);
    }

    /// Warm up MongrelKV runtime resources (DMA transfer queue and cached
    /// decoder `HydrationTargetContract`) during model load so the first
    /// hydrated request avoids cold-start queue/contract initialization.
    /// Allocates zero device VRAM and is safe to call on every load.
    pub fn warmup_mongrelkv(&self) {
        self.target_store.warmup_mongrelkv();
        let mut cache = self.hydration_contract.borrow_mut();
        if cache.is_none() {
            let derived = magnitude_state::ModelStateLayout::derive(
                &self.definition.decoder,
                &[],
                magnitude_state::KvCodec::Dense,
                0,
            )
            .and_then(|l| {
                magnitude_state::mongrelkv::HydrationTargetContract::from_decoder(
                    &self.definition.decoder,
                    &l,
                )
                .map_err(|e| e.to_string())
            });
            *cache = Some(derived);
        }
    }

    /// Drop all isolated MongrelKV prefix slabs and device hydrated caches,
    /// settling state slab accounting immediately.
    pub fn invalidate_mongrelkv_caches(&mut self) {
        self.mongrel_prefix_slabs.borrow_mut().clear();
        self.target_store.invalidate_mongrelkv_device_cache();
        self.settle_state_slabs();
    }

    /// Number of isolated pure-GQA MongrelKV prefix slabs currently retained.
    pub fn isolated_mongrel_prefix_slab_count(&self) -> usize {
        self.mongrel_prefix_slabs.borrow().len()
    }

    #[cfg(test)]
    pub(super) fn set_test_ledgers(&mut self, ledgers: crate::memory::ledger::DeviceLedgers) {
        self.detach_reclaimers();
        Rc::get_mut(&mut self.resources)
            .expect("test domain holds unique resources")
            .set_test_ledgers(ledgers);
        self.attach_reclaimers();
    }

    #[cfg(test)]
    pub(super) fn set_test_prefill_idle_class_bytes(&mut self, bytes: u64) {
        Rc::get_mut(&mut self.execution)
            .expect("test domain holds unique execution plan")
            .set_test_prefill_idle_class_bytes(bytes);
    }

    #[cfg(test)]
    pub(super) fn set_test_parks_drafter_for_prefill(&mut self, enabled: bool) {
        self.test_parks_drafter_for_prefill = enabled;
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn with_family_mut<R>(&mut self, f: impl FnOnce(&mut F) -> R) -> R {
        self.detach_reclaimers();
        let out = f(Rc::get_mut(&mut self.family).expect("test domain holds unique family"));
        self.attach_reclaimers();
        out
    }

    pub(super) fn sync_queue_pinned(&self) {
        self.queue_pinned.set(!matches!(self.queue, queue::Queue::Empty));
    }

    pub fn resource_identity(&self) -> &ResourceDomainId {
        self.domain.id()
    }
    pub fn execution_path(&self) -> crate::ExecutionPath {
        self.execution.policy().path()
    }
    /// The drafting method this domain actually prepared (may be narrower than
    /// the requested manifest method after a tight-memory `decode_rows` step-down).
    pub fn execution_method(&self) -> crate::PlannedMethod {
        self.execution.policy().method()
    }
    /// The resource limits this domain actually prepared (may carry a promoted
    /// `max_launch_rows` when VRAM headroom permits larger prefill passes).
    pub fn execution_limits(&self) -> crate::ResourceLimits {
        self.execution.policy().limits()
    }
    /// The backend of the device this domain executes on.
    pub fn execution_backend(&self) -> seismic::BackendName {
        self.execution.device().backend()
    }
    pub fn resources(&self) -> &ResourceDomain {
        &self.domain
    }

    /// Pre-claimed [`crate::memory::ledger::CommittedKind::Measurement`] room
    /// for an in-process measurement run on this domain's device beside it
    /// ([`crate::memory::ledger::DeviceLedgers::claim_measurement`]):
    /// synchronously reclaims backed cache (including bank slots above floor)
    /// before admitting, so subsequent probe allocations never fail against a
    /// full-VRAM expert bank.
    pub fn claim_measurement(
        &self,
        demand: crate::memory::ClaimDemand,
    ) -> Result<crate::memory::ledger::MeasurementCharges, crate::memory::ledger::Short> {
        self.resources.ledgers().claim_measurement(self.domain.device(), demand)
    }

    /// Whether `operation` may join `launch`, the operations of one launch
    /// so far (none: whether it may launch at all): the one owner of which
    /// operations share a launch, which [`Self::requirements`] holds every
    /// launch to. A launch runs one executable, its operations alike in
    /// commitment, draft shape and draft form, one operation a request, within
    /// the load's row, slot, selection, logit-export, chained-row and prepared
    /// drafter graph-class bounds. An image's encoding and a primed prompt
    /// chunk (whose drafter entry reads the chunk's own features) launch alone.
    /// A step whose forwards chain runs one front head launch behind it, whose
    /// entry rows are the forwards' selected rows (`Operation::entry_rows`,
    /// `HeadPasses::Front`): every forward chains or none, within a chained
    /// launch's rows ([`Self::chained_rows`]).
    pub fn shares_launch(&self, launch: &[Operation], operation: &Operation) -> bool {
        let limits = self.execution.policy().limits();
        let chained_rows = launch
            .iter()
            .chain([operation])
            .map(Operation::entry_rows)
            .sum::<usize>();
        if chained_rows > self.chained_rows() {
            return false;
        }
        if let Some(first) = launch.first() {
            let alone = |operation: &Operation| {
                matches!(
                    operation,
                    Operation::Encode { .. } | Operation::Forward { prime: Some(_), .. }
                )
            };
            if first.executable() != operation.executable()
                || first.commitment() != operation.commitment()
                || first.draft_shape() != operation.draft_shape()
                || alone(first)
                || alone(operation)
                || launch.iter().any(|item| item.request() == operation.request())
                || first.chain().is_some() != operation.chain().is_some()
            {
                return false;
            }
        }
        let max_rows = limits.max_launch_rows.min(magnitude_batching::MAX_CLASS_ROWS);
        match operation.executable() {
            crate::ExecutableKind::Target => {
                let slots = launch.len() + 1;
                if slots > limits.max_launch_slots {
                    return false;
                }
                let total_rows = launch
                    .iter()
                    .chain([operation])
                    .map(Operation::row_count)
                    .sum::<usize>();
                if total_rows == 0 || total_rows > max_rows {
                    return false;
                }
                let selected = launch
                    .iter()
                    .chain([operation])
                    .map(Operation::selected_rows)
                    .sum::<usize>();
                if selected > limits.max_selected_rows {
                    return false;
                }
                if readout::exports_logits(limits) {
                    let projected = launch
                        .iter()
                        .chain([operation])
                        .map(|op| projected_rows(std::slice::from_ref(op)))
                        .sum::<usize>();
                    if projected > limits.exported_logits_rows {
                        return false;
                    }
                }
                true
            }
            crate::ExecutableKind::Head => self.head_launch_admitted(launch, operation, limits, max_rows),
            crate::ExecutableKind::Encoder => true,
        }
    }

    /// Single-owner launch admissibility for `Operation::Head`, delegating to
    /// the prepared drafter program's graph-class predicate so grouped head
    /// launches always name a prepared graph class and fit `limits`.
    fn head_launch_admitted(
        &self,
        launch: &[Operation],
        operation: &Operation,
        limits: crate::ResourceLimits,
        max_rows: usize,
    ) -> bool {
        let actual_slots = launch.len() + 1;
        if actual_slots > limits.max_launch_slots {
            return false;
        }
        let Operation::Head { form: op_form, .. } = operation else {
            return false;
        };
        let mut total_rows = 0usize;
        let mut entry_tokens = 0usize;
        let mut steps = 0usize;
        let mut all_single_anchor_drafting = true;
        for item in launch.iter().chain([operation]) {
            let Operation::Head {
                tokens,
                proposals,
                form,
                ..
            } = item
            else {
                return false;
            };
            if form != op_form {
                return false;
            }
            let Some(next_total) = total_rows.checked_add(item.row_count()) else {
                return false;
            };
            total_rows = next_total;
            let Some(next_entry) = entry_tokens.checked_add(tokens.len()) else {
                return false;
            };
            entry_tokens = next_entry;
            steps = steps.max(proposals.len());
            if tokens.len() != 1 || proposals.is_empty() {
                all_single_anchor_drafting = false;
            }
        }
        if total_rows == 0 || total_rows > max_rows || entry_tokens == 0 {
            return false;
        }
        let method = self.execution.policy().method();
        let max_proposals = method.draft_rows();
        if self.head_reads_target() {
            return *op_form == crate::DraftForm::Chained
                && all_single_anchor_drafting
                && crate::programs::native_shared_head::shared_head_admits_launch(
                    limits,
                    max_proposals,
                    actual_slots,
                    steps,
                );
        }
        if let Some(draft) = self.definition.draft.as_ref() {
            if *op_form != crate::DraftForm::Block {
                return false;
            }
            if steps > 0 && !method.block_widths().iter().any(|&width| usize::from(width) == steps) {
                return false;
            }
            return crate::programs::native_draft::draft_admits_launch(
                limits,
                max_proposals,
                draft,
                self.draft_has_bank(),
                actual_slots,
                entry_tokens,
                steps,
            );
        }
        if *op_form != crate::DraftForm::Chained {
            return false;
        }
        crate::programs::native_head::head_admits_launch(
            limits,
            max_proposals,
            self.head_has_bank(),
            actual_slots,
            entry_tokens,
            steps,
        )
    }

    /// Host timing of the most recently finished target step.
    pub fn target_timing(&self) -> Option<TargetHostTiming> {
        self.target_timing
    }
}

#[cfg(test)]
mod domain_error_tests {
    use super::{DomainError, ResourceKind};

    #[test]
    fn from_tensor_preserves_capacity_and_device_loss_errors() {
        let device_oom = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 12,
            reading: seismic::RefusalReading::DeviceFree {
                free: 0,
                total: 8 << 30,
            },
        });
        assert!(matches!(
            DomainError::from_tensor("a list grid's blocks", device_oom),
            DomainError::Capacity(cap)
                if cap.resource == ResourceKind::DeviceMemory && cap.required == 12 && cap.available == 0
        ));

        let host_oom = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 4 << 20,
            reading: seismic::RefusalReading::Host,
        });
        assert!(matches!(
            DomainError::from_tensor("a list grid's blocks", host_oom),
            DomainError::Capacity(cap)
                if cap.resource == ResourceKind::HostStaging && cap.required == (4 << 20)
        ));

        let alloc_failed = seismic::TensorError::Execution(seismic::ExecutionError::AllocationFailed(
            "out of memory".into(),
        ));
        assert!(matches!(
            DomainError::from_tensor("a list grid's blocks", alloc_failed),
            DomainError::Capacity(cap) if cap.resource == ResourceKind::DeviceMemory
        ));

        let lost = seismic::TensorError::Execution(seismic::ExecutionError::DeviceLost(
            "CUDA device lost".into(),
        ));
        assert!(matches!(
            DomainError::from_tensor("a list grid's blocks", lost),
            DomainError::Device(crate::DeviceError::Lost(_))
        ));

        let submission = seismic::TensorError::Execution(seismic::ExecutionError::SubmissionFailed(
            "invalid argument".into(),
        ));
        let invariant = DomainError::from_tensor("a list grid's blocks", submission);
        assert!(matches!(invariant, DomainError::Invariant(_)));
        assert!(
            invariant.to_string().contains("a list grid's blocks"),
            "non-capacity error should preserve context: {invariant}"
        );
    }

    #[test]
    fn unified_memory_normalizes_heap_reserve_submit_refusals_to_device_memory() {
        let heap_reserve = seismic::ExecutionError::DeviceRefused {
            required: 256 << 20,
            reading: seismic::RefusalReading::HeapReserve {
                heap: 0,
                budget: 35 << 30,
                usage: (35 << 30) - (512 << 20),
                reserve: 512 << 20,
            },
        };
        let crate::SubmitError::Capacity(cap) = crate::SubmitError::from_execution(heap_reserve.clone()) else {
            panic!("expected capacity error");
        };
        assert_eq!(cap.resource, ResourceKind::HostStaging);
        // Discrete GPU (`split_host = true`) preserves `HostStaging`.
        assert_eq!(cap.clone().normalize_resource(true).resource, ResourceKind::HostStaging);
        // Unified memory (`split_host = false`) normalizes to `DeviceMemory`
        // so scheduler relief & prefill downscaling engage instead of reporting
        // a phantom separate host-staging deficit.
        let unified = cap.normalize_resource(false);
        assert_eq!(unified.resource, ResourceKind::DeviceMemory);
        assert_eq!(unified.lacks(), 256 << 20);

        let tensor_err = seismic::TensorError::Execution(heap_reserve);
        assert!(matches!(
            DomainError::from_tensor_for("a list grid's blocks", tensor_err, false),
            DomainError::Capacity(c) if c.resource == ResourceKind::DeviceMemory && c.lacks() == (256 << 20)
        ));
    }
}

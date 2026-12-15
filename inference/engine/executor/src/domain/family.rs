//! The worker binds one program family before constructing its numerical domain.
//! Every lane keeps its concrete submission type through completion and finish.

use crate::programs::decoder::{DecoderProgram, PrefillCoverageQuery, TargetSubmission};
use crate::programs::{
    Chain, CompletedHeadWork, CompletedStateWork, CompletedTargetWork, CompletedVisionWork,
    HeadProgram, ProgramSubmission, StateProgram, SubmittedHead, SubmittedTarget,
    TargetProgram, VisionProgram,
};
use crate::{
    AttestedPrograms, ResidentHead, ResidentTarget, ResidentVision, SubmitError,
    ValidatedHeadLaunch, ValidatedStateLaunch, ValidatedTargetLaunch, ValidatedVisionLaunch,
};
use magnitude_family_contracts::{Decoder, ModelDefinition};
use std::rc::Rc;

/// A hold of an expert bank's own traffic (`ElasticBank::hold_traffic`):
/// it stands while it lives and releases as it drops, by whichever exit,
/// so a holder that panics leaves no hold behind. Holds are counted: each
/// holder releases only its own.
#[must_use = "a hold stands only while it lives"]
pub struct TrafficHold(Option<Box<dyn FnOnce() + Send>>);

impl TrafficHold {
    /// A hold `release` ends.
    pub(crate) fn new(release: impl FnOnce() + Send + 'static) -> Self {
        Self(Some(Box::new(release)))
    }
}

impl Drop for TrafficHold {
    fn drop(&mut self) {
        if let Some(release) = self.0.take() {
            release();
        }
    }
}

/// A load's elastic expert bank: the one owner of the memory its
/// experts and the stored tables it holds take, each holding sized by its
/// derived target (`ExecutorDomain::follow_cache_targets`). It shrinks toward its floor and
/// grows toward every expert one slot at a time, and each table a record at a
/// time. An expert resize's storage is prepared off the submitting thread,
/// installed at a later flight boundary and its surplus released after the
/// flight that last reached it ([`Self::advance`]), so no flight waits on
/// it; a table's resize is the host's directory change and its records'
/// recommit, done when asked and reported by the next advance. One resize
/// runs at a time.
pub trait ElasticBank {
    /// The slots each layer commits now: what its directory serves from.
    fn slots(&self) -> u64;

    /// Whether every routed layer of the bank currently holds every expert in
    /// home layout with `POLICY_WHOLE = 1` published (so prompt groups have
    /// zero streaming misses to amortize and decode runs `RunStage::Resident`).
    fn all_whole_published(&self) -> bool {
        false
    }

    /// Starve the bank's host for `duration` from now: its pulse does not
    /// beat and no answer is written meanwhile, so a step's waits that spin
    /// then end before their answers (a test's). Whether it has a host to
    /// starve: a bank with no waits has none.
    #[cfg(test)]
    fn starve(&self, _duration: std::time::Duration) -> bool {
        false
    }

    /// Hold every rise of the bank's charge off the domain's thread until
    /// the guard drops: the domain holds it across one observation of
    /// memory (`ExecutorDomain::observe_memory`), which then is of one state
    /// (a release off the thread only ever lowers the charge).
    fn hold_rises(&self) -> std::sync::MutexGuard<'_, ()>;

    /// Each streamed layer's host lines as the bank's load measured them
    /// (its CPU pool's and landing lines): what the load's misses are priced
    /// along, with the GPU's.
    fn lines(&self) -> std::sync::Arc<[crate::assessment::BankLines]>;

    /// Each streamed layer's lines from now on, the GPU's priced, or none
    /// where the executor's costs do not price them: what the route's
    /// policy words are written from (`ExpertLines::policy`); its routed
    /// pass's price; and the load's launch prices, which its front gates
    /// price their values by, none where nothing keeps the load's costs.
    fn price(&self, lines: Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>, pass: Option<magnitude_cost_model::ExpertPass>, prices: Option<magnitude_cost_model::LaunchPrices>);
    /// Request `request`'s pass of step `step`, which ran rows ahead, was
    /// decided: its guessed rows fared as `verdict` says (none, where it
    /// judged none), which its reads ahead follow (a wrong guess's rows'
    /// reads that have not begun cancel).
    fn decided(&self, step: crate::experts::Step, request: crate::operation::RequestId, verdict: &crate::AheadVerdict);
    /// Request `request`'s pass of step `step`, which ran rows ahead, was
    /// discarded (a queued pass orphaned, an outcome aborted): no verdict
    /// will judge it, and the names it published are wanted by none.
    fn discarded(&self, step: crate::experts::Step, request: crate::operation::RequestId);
    /// Request `request` closed: nothing it named is wanted any more.
    fn closed(&self, request: crate::operation::RequestId);
    /// An MTP head draft launched after a verify step completed: the drive is
    /// idle for `estimated_seconds` until the next verify step begins.
    fn draft_window(&self, estimated_seconds: f64);
    /// Drafted tokens for `request`'s upcoming burst, feeding token-conditioned
    /// cross-burst foresight (`Source::Token`) in `NameLedger`.
    fn draft_tokens(&self, request: crate::operation::RequestId, tokens: &[crate::operation::TokenId]);
    /// A tier copy costs `costs` from now on: the blocks it takes, and
    /// the price a promotion's copy is weighed at.
    fn tier_copy(&self, costs: &crate::assessment::TierCopyCosts) -> Result<(), super::DomainError>;
    /// End its growths (the experts', the host tier's and its backing at
    /// open) at their next slot: a measurement's claim beside the load
    /// stops them, as its hold would leave their slots waiting on the
    /// resize thread, and every shrink the claim asks behind them.
    fn stop_growths(&self);
    /// End any running host-tier growth at its next slot (or immediately if
    /// sleeping in the idle debounce), leaving device-bank growths untouched:
    /// called when a request arrives so a host-tier regrowth started during an
    /// idle gap does not sleep across active serving and hold
    /// `resize_held.runs()`.
    fn stop_host_growth(&self);
    /// Hold the bank's own traffic (its promotions' copies, its reads
    /// ahead and their landings) until the returned hold drops: what a
    /// measurement beside the load holds.
    fn hold_traffic(&self) -> TrafficHold;
    /// Whether its traffic is held and none of it still runs.
    fn traffic_quiet(&self) -> bool;
    /// Wait until its traffic, held, is quiet; why serving ended, if it
    /// ends first, or that the load stops.
    fn wait_traffic_quiet(&self) -> Result<(), super::DomainError>;
    /// Each bank group's device convert takes its `lines` from now on.
    fn device_convert(&self, lines: &[magnitude_cost_model::RecordLine]);
    /// The landings the device has converted.
    #[cfg(test)]
    fn device_landed(&self) -> u64;
    /// The decode steps begun while the bank was whole, which ran the
    /// resident forms (`ExpertBank::begin`).
    #[cfg(test)]
    fn resident_decodes(&self) -> u64;

    /// Begin a shrink of `holding` toward `to` (its slots, host slots or
    /// table records), its derived target
    /// (`ExecutorDomain::follow_cache_targets`), at a flight
    /// boundary: one
    /// resize. Unless a resize of its store runs or it is at `to`,
    /// `between_flights` first brings the device past every begun step (no
    /// step may run while the watcher plans; one still running defers the
    /// shrink, [`BankStep::Deferred`]), then the shrink's evictions are
    /// published, its moves carried on the device in a submission of its
    /// own, its plan committed without waiting for the moves (the device
    /// runs every later flight after them), and its smaller storage prepared
    /// off this thread. `wake` is completed once the preparation ends. One
    /// resize reaches `to`, unless a cut of the records the host lands into
    /// falls below a record in flight, which stays in place: the cut stops
    /// above it, and a later follow takes the rest.
    fn shrink(
        &self,
        holding: BankHolding,
        to: u64,
        between_flights: &mut dyn FnMut() -> Result<(), super::DomainError>,
        wake: crate::CompletionWake,
    ) -> Result<BankStep, super::DomainError>;

    /// Once a flight completed: the device failure of a shrink's moves
    /// submitted before it, which it read, so it fails with them; nothing
    /// read from a record the moves did not write is ever taken.
    fn carried(&self) -> Result<(), super::DomainError>;

    /// Each holding as its derived target reads it
    /// (`experts::derived::HoldingTarget`), in the order its store's room
    /// is shared: between its floor and its ceiling. The domain derives their
    /// targets from its ledgers (`experts::derived::derive`).
    fn targets(&self) -> Result<Vec<crate::experts::derived::HoldingTarget<'_>>, super::DomainError>;

    /// The experts' slots a shrink releasing `bytes` reaches: the shallowest
    /// size that does, down to the floor; none at the floor. A test's way
    /// to ask a shrink of a size.
    #[cfg(test)]
    fn released_to(&self, bytes: u64) -> Result<Option<u64>, super::DomainError>;

    /// What the load's counted decode read and ran so far, which its decode
    /// is priced on; none before it counted a step.
    fn live(&self) -> Option<magnitude_cost_model::LiveDecode>;

    /// The number of counted decode steps reflected in [`Self::live`]: lock-free
    /// change check so callers can skip cloning [`magnitude_cost_model::LiveDecode`]
    /// when no new decode step has been folded in.
    fn live_steps(&self) -> u64;

    /// The host tier's committed slots now (0 without a host tier): O(1) read
    /// avoiding a full [`Self::residency`] traversal.
    fn host_slots(&self) -> u64;

    /// What the decode's passes measured, which the regime bit is decided
    /// on (`TwoRowPricing::regime`); none before a pass is timed.
    fn measured(&self) -> Option<crate::experts::Measured>;

    /// The bank-wide turnover's current epoch (`experts::horizon::Times::bank_epoch`):
    /// what the domain's own live rates (the host's turns after verify passes)
    /// roll on.
    fn bank_epoch(&self) -> u64;

    /// The physical tier/residency regime epoch (`experts::horizon::Times::regime_epoch`):
    /// learned prices keyed to an older regime are inapplicable by construction.
    fn regime_epoch(&self) -> u64;
    /// Structural service-path regime epoch (advances only on discontinuous
    /// `ResidencyState` or partial <-> whole transitions, never on smooth
    /// partial-residency slot growth/shrink).
    fn structural_regime_epoch(&self) -> u64 {
        0
    }

    /// Seal load completion, transitioning the bank from `BankPhase::Loading`
    /// to `BankPhase::Serving` so elastic growth and host-tier backing become
    /// legal.
    fn seal_load(&self, _seal: crate::experts::LoadComplete) {}

    /// The bank's streamed layers, each priced by its `lines`, which its
    /// decode is priced on.
    fn streamed_layers(&self, lines: std::sync::Arc<[magnitude_cost_model::ExpertLines]>) -> magnitude_cost_model::StreamedLayers;

    /// Begin one growth of `holding` to `to`, its derived target
    /// (`ExecutorDomain::follow_cache_targets`), at a flight boundary, unless a
    /// resize runs, its cache taken from its store's ledger in `ledgers` first (none there, nothing
    /// begins: [`BankStep::Deferred`]): expert slots' and host slots' storage is backed off this thread
    /// a slot at a time, each slot joining the bank as soon as it is backed,
    /// beside running steps, `wake` completed once the growth ends; table
    /// records' are backed now.
    fn grow(&self, ledgers: &crate::memory::ledger::DeviceLedgers, holding: BankHolding, to: u64, wake: crate::CompletionWake) -> Result<BankStep, super::DomainError>;

    /// The storage `holding` lies in, which its resizes are of: each store
    /// resizes on its own ([`BankStep::Begun`]).
    fn holding_storage(&self, holding: BankHolding) -> Result<crate::planning::BankTier, super::DomainError>;

    /// At a flight boundary: install a running shrink's prepared storage and
    /// begin its release off this thread, `wake` completed once that ends;
    /// or take back the released shrink; or take a growth its resize thread
    /// ended. The resize finished here, if one did.
    fn advance(&self, wake: crate::CompletionWake) -> Result<Option<BankResized>, super::DomainError>;

    /// The cut of the expert bank a chain's encoding began beside its
    /// running steps since this was last asked (`ExpertBank::release_running`),
    /// taken: a resize begun off the domain's decisions, which a later
    /// advance finishes as any shrink.
    fn running_begun(&self) -> Option<RunningBegun>;

    /// Value the bank's cache, its slots above the floor
    /// (`memory::ledger::Cached::value`): the order the ledger takes cache
    /// in (`ExecutorDomain::value_cache`).
    fn value(&self, value: crate::memory::ledger::Value);

    /// Whether no step runs: a gap between flights, where a shrink may ask
    /// the watcher. Steps begin and end on the owner's thread, so a gap it
    /// sees holds until it begins one.
    fn in_gap(&self) -> bool;

    /// Whether the bank waits for a gap between flights: residency staged
    /// policy words, written only where no step runs, at the next step's
    /// begin (`Shared::stage_policy`), or full groups awaiting idle-boundary
    /// home rehoming/filling (`Self::settle_homes`). No step is queued behind
    /// another meanwhile, so a pipeline of queued steps breaks for it.
    fn wants_gap(&self) -> bool;

    /// At a quiet step boundary (`in_gap()`), rehome displaced experts to
    /// `home(stack) + expert` and fill missing experts for any full group,
    /// publishing `POLICY_WHOLE = 1`. When `allow_disk_fill` is `false`
    /// (during active request decode), groups requiring synchronous disk reads
    /// are deferred so decode never stalls on SSD I/O. Returns `Ok(true)` if
    /// any group moved.
    fn settle_homes(
        &self,
        _ledgers: &crate::memory::ledger::DeviceLedgers,
        _allow_disk_fill: bool,
    ) -> Result<bool, super::DomainError> {
        Ok(false)
    }

    /// Whether any records pool backing `tier` currently has an asynchronous
    /// block release in flight.
    fn records_releasing(&self, _tier: crate::planning::BankTier) -> bool {
        false
    }

    /// Where the load's routed experts are now ([`ExpertResidency`]), each
    /// holding with its last finished resize ([`Self::record_resize`]).
    fn residency(&self) -> Result<ExpertResidency, super::DomainError>;

    /// Record `resize`, a resize of `holding` its advance reported finished,
    /// as that holding's last: kept with the holding, which the bank owns.
    fn record_resize(&self, holding: BankHolding, resize: BankResize);

    /// The cover's reads as its residency last published them
    /// ([`super::ExpertCover`]).
    fn cover(&self) -> super::ExpertCover;

    /// Wait until the cover reads nothing, as its residency publishes it.
    fn wait_covered(&self) -> Result<(), super::DomainError>;
}

/// Where a load's routed experts are now: the slots its directory serves
/// from, between its floor and ceiling, each a record of every streamed
/// layer; Seismic's charge of those records in each store; whether its
/// cover reads; and what the slots it does not commit leave on disk.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExpertResidency {
    /// `E`: the widest routed layer's experts, which `slots` reach to hold
    /// every expert.
    pub experts: std::num::NonZeroU64,
    pub slots: u64,
    pub floor: u64,
    pub ceiling: u64,
    /// The records' charge in each store holding them, host RAM last.
    pub stores: Vec<(seismic::StoreIdentity, u64)>,
    /// The host tier, where the load has one (a discrete device's,
    /// `ExpertBankPlan::host`); none on unified memory.
    pub host: Option<HostResidency>,
    /// The cover's reads ([`super::ExpertCover`]), as its residency last
    /// published them.
    pub cover: super::ExpertCover,
    /// The experts of every layer in no slot and not in the host tier, as
    /// the model file stores them.
    pub disk_bytes: u64,
    /// The stored tables the bank holds beside its experts.
    pub tables: Vec<TableResidency>,
    /// The experts' slots' last finished resize; none before one.
    pub last_resize: Option<BankResize>,
}

/// Where a stored table the bank holds is now: the records its slots use,
/// between its floor and ceiling, and Seismic's charge of them.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TableResidency {
    pub records: u64,
    pub floor: u64,
    pub ceiling: std::num::NonZeroU64,
    pub bytes: u64,
    /// The table's records' last finished resize; none before one.
    pub last_resize: Option<BankResize>,
}

/// Where a host tier is now: its host slots (each a record of every
/// streamed layer beside the staging floor), up to its ceiling, and
/// Seismic's charge of its records in host RAM.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostResidency {
    pub slots: u64,
    pub ceiling: u64,
    pub bytes: u64,
    /// Whether initial background backing (`ExpertBank::begin_host_backing`)
    /// is still running on the host tier's resize thread.
    pub backing: bool,
    /// The host slots' last finished resize; none before one.
    pub last_resize: Option<BankResize>,
}

/// A finished resize of one of the expert bank's holdings, in its units (the
/// experts' slots, a table's records, the host tier's host slots), at
/// `at_unix_ms` (milliseconds since the Unix epoch): shrunk by `by` to `to`
/// because its derived target fell below what it held
/// (`ExecutorDomain::follow_cache_targets`), or the guarantee was short beside
/// a running chain, or grown by `by` from `from` because memory stayed free
/// and the step paid. Each changes its size by at least one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BankResize {
    Shrank { to: u64, by: std::num::NonZeroU64, at_unix_ms: u64 },
    Grew { from: u64, by: std::num::NonZeroU64, at_unix_ms: u64 },
}

/// What a chain's encoding finds memory short of between its submissions
/// (`ExecutorDomain::submit_chain`'s probe): the bytes of the bank's cache
/// the ledger took for a real shortage an OS pressure event showed
/// (`memory::ledger::Ledger::execute`), which the bank cuts beside the
/// running chain.
#[derive(Clone, Copy, Debug)]
pub struct RunningPressure {
    pub bytes: u64,
}

/// A cut of the expert bank begun beside a running chain
/// ([`ElasticBank::running_begun`]): when it was decided, and how long
/// beginning it held the submitting thread.
#[derive(Clone, Copy, Debug)]
pub struct RunningBegun {
    pub decided: std::time::Instant,
    pub held: std::time::Duration,
}

/// A component a load binds beside its target that serving may release
/// while no request is resident, and loads again at its next use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OptionalComponent {
    /// The head that drafts.
    Drafter,
    /// The projector that encodes images.
    Vision,
}

impl OptionalComponent {
    pub const ALL: [Self; 2] = [Self::Drafter, Self::Vision];
}

/// What asking an elastic bank for a resize came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankStep {
    /// The resize runs in the holdings of this storage; [`ElasticBank::advance`]
    /// finishes it. Each store resizes on its own, so a resize of one never
    /// waits on the other's.
    Begun(crate::planning::BankTier),
    /// Another resize of the store this one is of runs: this one waits for it.
    Running,
    /// No gap to resize in now: a chain under way holds the queue (a
    /// shrink, which would orphan it), a step still runs once the queue is
    /// drained, so there is no gap to ask the watcher in, or every cut of
    /// the records the host lands into falls below a record in flight,
    /// which it keeps in place: nothing began, and the next boundary
    /// decides again.
    Deferred,
    /// The bank is at its floor (a shrink) or holds every expert (a growth).
    AtLimit,
}

/// A finished resize of one holding: its size before it (`from`) and after
/// it (`to`), in its units (the experts' slots, a table's records), and
/// Seismic's measured change of its charge, or why the storage refused it.
/// A shrink `released` the bytes of its records' granules, of which its
/// pool `returned` bytes to the OS: blocks out of the pool or emptied for
/// it, each released as the device work that still reaches it, or the
/// copies out of it, complete (`seismic::Pool::return_freed`). The ledger
/// shows each as it is released, never with the shrink's record.
#[derive(Debug)]
pub enum BankResized {
    Shrunk { holding: BankHolding, from: u64, to: u64, released: u64, returned: u64, times: ResizeTimes },
    /// Grown by at least one joined slot, to the slots its joined slots
    /// reached (`refused` the storage's refusal of the next slot, where one
    /// cut it short of its target).
    Grown { holding: BankHolding, from: u64, to: u64, grown: u64, refused: Option<seismic::TensorError>, times: ResizeTimes },
    /// A growth stopped before its first slot joined: `preempted` is `true`
    /// when stopped explicitly via `Growing::stop` (shrink, reclaim, drop, or
    /// request arrival preemption) and `false` when stopped by a live headroom
    /// refusal (`can_allocate`). The holding serves `at`, as before it.
    Stopped { holding: BankHolding, at: u64, preempted: bool },
    /// Seismic refused a growth's storage before its first slot (the
    /// device's memory): the holding keeps its storage and serves `at`. Only
    /// a growth is refused: a shrink needs no memory, and its storage's
    /// refusal breaks the bank instead.
    GrowthRefused { holding: BankHolding, at: u64, refusal: seismic::TensorError },
}

impl BankResized {
    /// The holding the resize was of.
    pub fn holding(&self) -> BankHolding {
        match *self {
            Self::Shrunk { holding, .. }
            | Self::Grown { holding, .. }
            | Self::Stopped { holding, .. }
            | Self::GrowthRefused { holding, .. } => holding,
        }
    }
}

/// What an elastic bank's owner resizes: its experts' slots, the records
/// of the stored table `ExpertResidency::tables[table]` describes, or the
/// host tier's host slots; the storage each lies in is its plan's
/// (`ExpertBankPlan::holding_storage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum BankHolding {
    Experts,
    Table { table: usize },
    Host,
}

/// When a finished resize's steps ran: what a decode stall around it is
/// attributed to, and the latency from its decision to its effect.
#[derive(Clone, Copy, Debug)]
pub struct ResizeTimes {
    /// The bank was asked for the resize.
    pub decided: std::time::Instant,
    /// A shrink's wait for the steps queued on the device, and its
    /// watcher's plan and commit, all on the submitting thread; zero for a
    /// growth.
    pub queued: std::time::Duration,
    pub planned: std::time::Duration,
    /// Of `planned`, each of a shrink's two asks of the watcher (its plan,
    /// then its commit): the time until the watcher took it up, and the
    /// watcher's serving of it.
    pub trips: [Trip; 2],
    /// A shrink's storage was prepared off the submitting thread; a
    /// growth's first slot joined.
    pub prepared: std::time::Instant,
    /// A shrink's prepared storage was installed between flights; a
    /// growth's last slot joined.
    pub installed: std::time::Instant,
    /// The surplus storage was released: the resize took effect.
    pub released: std::time::Instant,
}

/// An ask's trip through the expert watcher, as the submitting thread waits
/// it out: until the watcher took it up, and its serving.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trip {
    pub picked: std::time::Duration,
    pub served: std::time::Duration,
}

pub trait ProgramFamily: 'static {
    type TargetSubmission: ProgramSubmission<CompletedWork = CompletedTargetWork>
        + SubmittedTarget
        + 'static;
    type HeadSubmission: ProgramSubmission<CompletedWork = CompletedHeadWork>
        + SubmittedHead
        + 'static;
    type VisionSubmission: ProgramSubmission<CompletedWork = CompletedVisionWork> + 'static;
    type StateSubmission: ProgramSubmission<CompletedWork = CompletedStateWork> + 'static;

    fn bind_head(
        &self,
        charges: &seismic::Charges,
        resident: ResidentHead,
        definition: &ModelDefinition,
    ) -> Result<(), String>;
    fn bind_vision(
        &self,
        charges: &seismic::Charges,
        resident: ResidentVision,
        definition: &ModelDefinition,
    ) -> Result<(), String>;
    fn head_is_bound(&self) -> bool;
    fn vision_is_bound(&self) -> bool;
    fn state_is_bound(&self) -> bool;
    /// Unbind `component`: released while idle, or its class's storage
    /// was refused.
    fn unbind_optional(&self, component: OptionalComponent);
    /// Replay counters are device-scoped. Two programs sharing a device
    /// must not each attribute its counters to their own launches.
    fn family_graph_replays(&self) -> Vec<(&'static str, seismic::GraphReplays)>;

    /// Whether the target's decode graphs are recorded ahead of their first
    /// use (CUDA's only), so that a bank shrink's step records none:
    /// elsewhere a graph is recorded at its shape's first use, that step's
    /// included. A family with no native graphs records none.
    fn records_decode_ahead(&self) -> bool {
        false
    }

    /// Whether the family's expert bank has a linked host tier with planned
    /// load-time slots awaiting post-domain backing ([`Self::begin_host_backing`]).
    fn has_planned_host_tier(&self) -> bool {
        false
    }

    /// Seal load completion on the family's expert bank (transitioning
    /// `BankPhase::Loading -> BankPhase::Serving`) after all mandatory
    /// load-time allocations, uploads, `bind_head`, `measure_load`, and
    /// `warm_up` have finished.
    fn seal_load(&self, _seal: crate::experts::LoadComplete) {}

    /// Start background backing of the linked host tier after domain
    /// allocation and its fresh post-domain `HostRam` reading, clamped to
    /// what live `HostRam` admits.
    fn begin_host_backing(&self, _ledgers: &crate::memory::ledger::DeviceLedgers) -> Result<(), super::DomainError> {
        Ok(())
    }

    /// What the load's graphs cost serving so far, of every family
    /// ([`Self::family_graph_replays`]).
    fn graph_replays(&self) -> seismic::GraphReplays {
        self.family_graph_replays().into_iter().fold(seismic::GraphReplays::default(), |counts, (_, family)| counts.plus(family))
    }

    /// Physical target tensors held by the bound family. Test families with
    /// no resident model have no target charge.
    fn target_weight_bytes(&self) -> Result<u64, &'static str> {
        Ok(0)
    }

    fn prepared_program_bytes(&self) -> u64 {
        0
    }

    fn target_constant_bytes(&self) -> Result<u64, &'static str> {
        Ok(0)
    }

    fn optional_constant_bytes(&self) -> Result<u64, &'static str> {
        Ok(0)
    }

    /// The storage the buffers of a prompt group of `places` places demand
    /// beside the floor's (`hold_group`).
    fn group_demand(&self, _places: usize) -> Result<crate::memory::ClaimDemand, String> {
        Ok(Default::default())
    }

    /// Row-bucketed variant of [`Self::group_demand`]: sizes any 1-place
    /// elastic prefill arena to `max_rows` when `places == 1` and
    /// `max_rows > VERIFY_ROWS`.
    fn group_demand_for(
        &self,
        places: usize,
        _max_rows: Option<u64>,
    ) -> Result<crate::memory::ClaimDemand, String> {
        self.group_demand(places)
    }

    /// Elastic prefill arena bytes required for `(places, max_rows)`, or `0`
    /// when the family allocates no upfront `hold_group` prefill arena.
    fn prefill_arena_bytes_for(&self, _places: usize, _max_rows: Option<u64>) -> u64 {
        0
    }

    /// Whether `family` currently holds a live, physically backed prefill
    /// allocation matching the exact target key geometry in `query` (rows
    /// bucket, segments, demand, selection mode, mask, and overlays).
    ///
    /// Strictly separate from [`Self::prefill_arena_bytes_for`], which computes
    /// an upper-bound sizing estimate. Families whose prefill row-class scratch
    /// is lazily bound and evicted inside the target program (`NativeFamily`)
    /// override this to query live resident row-class bindings directly,
    /// treating [`PrefillCoverageQuery::Unproved`] as unproved (`false`)
    /// whenever `arena > 0` so callers never phantom-reuse across unbound,
    /// evicted, or segment/demand-mismatched geometries.
    fn live_prefill_arena_covers(
        &self,
        _places: usize,
        _query: PrefillCoverageQuery,
    ) -> bool {
        true
    }

    /// Hold a prompt group of `places` places' buffers in place of any held
    /// now; the floor's, of one place, are always held. The caller holds a
    /// heap claim for `group_demand`; a failure keeps the buffers held
    /// before. Only in a gap between flights (`quiet`): the expert bank
    /// takes a group's places only while none of its steps runs.
    fn hold_group(
        &self,
        _charges: &seismic::Charges,
        _places: std::num::NonZeroUsize,
        _quiet: super::Quiet,
    ) -> Result<(), crate::resources::AllocationError> {
        Ok(())
    }

    /// Row-bucketed variant of [`Self::hold_group`].
    fn hold_group_for(
        &self,
        charges: &seismic::Charges,
        places: std::num::NonZeroUsize,
        _max_rows: Option<u64>,
        quiet: super::Quiet,
    ) -> Result<(), crate::resources::AllocationError> {
        self.hold_group(charges, places, quiet)
    }

    /// Detach a group's buffers synchronously,
    /// returning any retired backing to drop on the `Releases` worker: only
    /// between flights, as [`Self::hold_group`]. Allocates nothing.
    fn release_group(&self, _quiet: super::Quiet) -> Result<Option<Box<dyn FnOnce() + Send>>, String> {
        Ok(None)
    }

    /// The storage a head bound while a class of `places` places is held
    /// demands for that class beside its floor's: its own streamed tables'
    /// stagings (`hold_bound_head`).
    fn bound_head_demand(&self, _places: usize) -> Result<crate::memory::ClaimDemand, String> {
        Ok(Default::default())
    }

    /// Hold the bound head's storage for a class of `places` places, under a
    /// heap claim for `bound_head_demand`.
    fn hold_bound_head(&self, _charges: &seismic::Charges, _places: usize) -> Result<(), crate::resources::AllocationError> {
        Ok(())
    }

    /// The load's elastic expert bank; none for a load whose experts are
    /// held whole.
    fn expert_bank(&self) -> Option<&dyn ElasticBank>;

    /// The load's stored tables by the target block whose n-gram input
    /// reads each (`ResidentRoles::stored_blocks`). Test families hold none.
    fn stored_tables(
        &self,
    ) -> Result<std::collections::BTreeMap<usize, std::sync::Arc<crate::stored_table::StoredTable>>, String> {
        Ok(Default::default())
    }

    fn bound_constant_bytes(&self) -> Result<u64, &'static str> {
        self.target_constant_bytes()?
            .checked_add(self.optional_constant_bytes()?)
            .ok_or("bound graph constant charge overflows")
    }

    /// Whether a prompt chunk of `rows` rows may run in a chain of several
    /// launches (`ExecutorDomain::behind`).
    fn chains(&self, rows: usize) -> bool;

    /// The chunks a prompt group runs while decode waits, at most
    /// `capacity` (`ExecutorDomain::group_size`).
    fn waiting_group(&self, capacity: usize) -> usize;

    /// Submit a chain of target launches
    /// (`TargetProgram::submit`), its encoding reading memory between its
    /// submissions by `pressure`, handed the family's expert bank
    /// (`ExpertBank::release_running`).
    fn submit_target(
        &self,
        chain: Chain<ValidatedTargetLaunch>,
        pressure: &dyn Fn(&dyn ElasticBank) -> Option<RunningPressure>,
    ) -> Result<Chain<Self::TargetSubmission>, crate::programs::ChainRefusal<Self::TargetSubmission>>;
    /// Whether `submission` paid one-time cold preparation (lazy bound-family
    /// creation, Metal/Vulkan PSO compile, or waiting on a concurrent cold
    /// build), disqualifying its wall-clock duration from launch-cost timing
    /// while preserving `physical_duration` for TTFT.
    fn target_cold_prep(&self, submission: &Self::TargetSubmission) -> bool {
        submission.output().cold_prep()
    }
    fn submit_head(
        &self,
        launch: ValidatedHeadLaunch,
    ) -> Result<Self::HeadSubmission, (SubmitError, ValidatedHeadLaunch)>;
    fn submit_vision(
        &self,
        launch: ValidatedVisionLaunch,
    ) -> Result<Self::VisionSubmission, (SubmitError, ValidatedVisionLaunch)>;
    fn submit_state(
        &self,
        launch: ValidatedStateLaunch,
    ) -> Result<Self::StateSubmission, (SubmitError, ValidatedStateLaunch)>;

    /// Hot-reload `(row_class, demand)` in place on the family's single-owner
    /// [`crate::programs::DecoderProgram`] generation registry, preserving
    /// resident state and keeping any in-flight pinned steps alive until
    /// drained. Returns `None` for families without a target program.
    fn hot_reload_row_class(
        &self,
        _row_class: crate::programs::RowClass,
        _demand: crate::Demand,
    ) -> Option<
        Result<
            crate::programs::decoder::PublishReceipt,
            crate::programs::decoder::TargetReloadError,
        >,
    > {
        None
    }
}

pub struct NativeFamily {
    programs: Rc<AttestedPrograms>,
    resident: ResidentTarget,
    target: std::cell::RefCell<Box<DecoderProgram>>,
    state: std::cell::RefCell<crate::programs::native_state::NativeStateProgram>,
    head: std::cell::RefCell<Option<crate::programs::native_drafter::NativeDrafterProgram>>,
    /// The streamed tables the bound head holds of its own, beside the
    /// target's: their stagings follow the class held as the target's do,
    /// held for the class held when it binds by `hold_bound_head`.
    head_tables: std::cell::RefCell<Vec<std::sync::Arc<crate::device_table::DeviceTable>>>,
    vision: std::cell::RefCell<Option<crate::programs::native_vision::NativeVisionProgram>>,
    /// The load's expert bank and its moves' kernels; none of a load whose
    /// experts are held whole.
    bank: Option<crate::experts::ServedBank>,
}

impl NativeFamily {
    /// What steps cost each streamed routed layer so far, and the last step
    /// completed; `None` of a load whose experts are held whole.
    pub fn expert_costs(&self) -> Option<crate::experts::ExpertCosts> {
        self.resident.bank.as_ref().map(|bank| bank.costs())
    }

    /// What streamed layer `layer`'s CPU site answered of step `step`
    /// (`Compute::answered`).
    #[cfg(test)]
    pub(crate) fn site_answered(&self, layer: usize, step: u64) -> Option<crate::experts::Answered> {
        self.resident.bank.as_ref()?.site_answered(layer, step)
    }

    /// The experts each streamed routed layer holds; `None` of a load whose
    /// experts are held whole.
    pub fn experts_held(&self) -> Option<Vec<Vec<usize>>> {
        self.resident.bank.as_ref().map(|bank| bank.held())
    }

    /// Each expert group's lend and decode capacity; `None` of a load
    /// whose experts are held whole.
    pub fn expert_lend(&self) -> Option<Vec<crate::experts::GroupLend>> {
        self.resident.bank.as_ref().map(|bank| bank.lend())
    }

    /// What a load recording its routes recorded since last taken; `None`
    /// of a load that records none.
    pub fn take_routes(&self) -> Option<crate::experts::RecordedRoutes> {
        self.resident.bank.as_ref().and_then(|bank| bank.take_routes())
    }

    /// The family of `resident`, its bank's memory carved from what the
    /// load recorded allocating as it started (`ServedBank::new`).
    pub(crate) fn new(
        charges: &seismic::Charges,
        programs: Rc<AttestedPrograms>,
        resident: ResidentTarget,
        geometry: Decoder,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        recorded: &mut crate::memory::ledger::Recorded,
    ) -> Result<Self, super::DomainError> {
        let invariant = |detail: String| super::DomainError::invariant(detail);
        let target = programs
            .bind_target(charges, ledgers, &resident, geometry)
            .map_err(|error| invariant(error.to_string()))?;
        let state = programs.bind_state(&charges.device());
        let bank = resident
            .bank
            .clone()
            .map(|bank| {
                // The stored tables the bank's plan holds, as the target imported them.
                let tables = bank
                    .plan()
                    .tables
                    .iter()
                    .map(|plan| {
                        let table = resident
                            .sublayers
                            .stored_tables()
                            .find_map(|(role, table)| (role == plan.role).then(|| table.clone()))
                            .unwrap_or_else(|| panic!("invariant violated: the bank's table {:?} was not imported", plan.role));
                        crate::experts::HeldTable { plan: plan.clone(), table, last_resize: std::sync::Mutex::new(None) }
                    })
                    .collect::<Vec<_>>();
                crate::experts::ServedBank::new(bank, tables, ledgers, recorded)
            })
            .transpose()?;
        Ok(Self {
            programs,
            resident,
            target: std::cell::RefCell::new(target),
            state: std::cell::RefCell::new(state),
            head: std::cell::RefCell::new(None),
            head_tables: std::cell::RefCell::new(Vec::new()),
            vision: std::cell::RefCell::new(None),
            bank,
        })
    }

    /// Every streamed table a lane's launches name rows of, each once: the
    /// target's and the bound head's own.
    fn device_tables(&self) -> Vec<std::sync::Arc<crate::device_table::DeviceTable>> {
        let mut tables: Vec<std::sync::Arc<crate::device_table::DeviceTable>> = Vec::new();
        self.resident.visit_weights(|weight| {
            if let Some(table) = weight.table().device() {
                tables.push(table.clone());
            }
        });
        tables.extend(self.head_tables.borrow().iter().cloned());
        let mut unique = Vec::with_capacity(tables.len());
        for table in tables {
            if !unique.iter().any(|held| std::sync::Arc::ptr_eq(held, &table)) {
                unique.push(table);
            }
        }
        unique
    }
}

/// A group's `places`, never none: the floor's one at least.
fn places_of(places: usize) -> Result<std::num::NonZeroU64, String> {
    u64::try_from(places)
        .ok()
        .and_then(std::num::NonZeroU64::new)
        .ok_or_else(|| format!("a group of {places} places"))
}

impl ProgramFamily for NativeFamily {
    type TargetSubmission = TargetSubmission;
    type HeadSubmission =
        <crate::programs::native_drafter::NativeDrafterProgram as HeadProgram>::Submission;
    type VisionSubmission =
        <crate::programs::native_vision::NativeVisionProgram as VisionProgram>::Submission;
    type StateSubmission =
        <crate::programs::native_state::NativeStateProgram as StateProgram>::Submission;

    fn bind_head(
        &self,
        charges: &seismic::Charges,
        resident: ResidentHead,
        definition: &ModelDefinition,
    ) -> Result<(), String> {
        if self.head.borrow().is_none() {
            let binding_constants = self
                .programs
                .drafter_graphs()
                .ok_or("head graph family was not prepared")?
                .binding_constant_bytes()?;
            // Its own streamed table, not the target's, which the class's
            // claim already holds for every lane.
            let mut target = Vec::new();
            self.resident.visit_weights(|weight| target.extend(weight.table().device().cloned()));
            let table = resident
                .embedding
                .table()
                .device()
                .filter(|table| !target.iter().any(|held| std::sync::Arc::ptr_eq(held, table)))
                .cloned();
            let head = self
                .programs
                .bind_head(charges, resident, self.resident.bank.clone(), definition)
                .map_err(|error| error.to_string())?;
            if head.constant_bytes()? != binding_constants {
                return Err("bound head graph constants differ from the claimed charge".into());
            }
            // Held at the floor, as charged with the head's weights; a class
            // held beyond it is held under its claim (`hold_bound_head`).
            self.head_tables.borrow_mut().extend(table);
            *self.head.borrow_mut() = Some(head);
        }
        Ok(())
    }
    fn bind_vision(
        &self,
        charges: &seismic::Charges,
        resident: ResidentVision,
        definition: &ModelDefinition,
    ) -> Result<(), String> {
        if self.vision.borrow().is_none() {
            let binding_constants = self
                .programs
                .vision_graphs()
                .ok_or("vision graph family was not prepared")?
                .binding_constant_bytes()?;
            let vision = self
                .programs
                .bind_vision(charges, resident, definition)
                .map_err(|error| error.to_string())?;
            if vision.constant_bytes()? != binding_constants {
                return Err("bound vision graph constants differ from the claimed charge".into());
            }
            *self.vision.borrow_mut() = Some(vision);
        }
        Ok(())
    }
    fn head_is_bound(&self) -> bool {
        self.head.borrow().is_some()
    }
    fn family_graph_replays(&self) -> Vec<(&'static str, seismic::GraphReplays)> {
        vec![("device", self.target.borrow().device().graph_replays())]
    }
    fn has_planned_host_tier(&self) -> bool {
        self.bank.as_ref().is_some_and(crate::experts::ServedBank::has_planned_host_tier)
    }
    fn seal_load(&self, seal: crate::experts::LoadComplete) {
        if let Some(bank) = &self.bank {
            bank.seal_load(seal);
        }
    }
    fn begin_host_backing(&self, ledgers: &crate::memory::ledger::DeviceLedgers) -> Result<(), super::DomainError> {
        match &self.bank {
            Some(bank) => bank.begin_host_backing(ledgers),
            None => Ok(()),
        }
    }
    fn vision_is_bound(&self) -> bool {
        self.vision.borrow().is_some()
    }
    fn state_is_bound(&self) -> bool {
        true
    }

    fn bound_head_demand(&self, places: usize) -> Result<crate::memory::ClaimDemand, String> {
        let device = self.head_tables.borrow().iter().try_fold(0u64, |bytes, table| {
            let grown = table.staging_bytes(places)?.saturating_sub(table.staging_bytes(1)?);
            bytes.checked_add(grown).ok_or_else(|| "a head's stagings overflow".to_owned())
        })?;
        Ok(crate::memory::ClaimDemand { device, ..Default::default() })
    }

    fn hold_bound_head(&self, charges: &seismic::Charges, places: usize) -> Result<(), crate::resources::AllocationError> {
        let tables = self.head_tables.borrow();
        let staged = tables
            .iter()
            .map(|table| table.prepare_places(charges, places))
            .collect::<Result<Vec<_>, _>>()
            .map_err(crate::resources::AllocationError::Tensor)?;
        for (table, prepared) in tables.iter().zip(staged) {
            table.install_places(prepared);
        }
        Ok(())
    }

    fn unbind_optional(&self, component: OptionalComponent) {
        match component {
            OptionalComponent::Drafter => {
                *self.head.borrow_mut() = None;
                self.head_tables.borrow_mut().clear();
            }
            OptionalComponent::Vision => *self.vision.borrow_mut() = None,
        }
    }

    fn target_weight_bytes(&self) -> Result<u64, &'static str> {
        self.resident.storage_bytes()
    }

    fn prepared_program_bytes(&self) -> u64 {
        self.programs.device_storage_bytes()
    }

    fn expert_bank(&self) -> Option<&dyn ElasticBank> {
        self.bank.as_ref().map(|bank| bank as &dyn ElasticBank)
    }

    fn stored_tables(
        &self,
    ) -> Result<std::collections::BTreeMap<usize, std::sync::Arc<crate::stored_table::StoredTable>>, String> {
        self.resident.sublayers.stored_blocks()
    }

    fn target_constant_bytes(&self) -> Result<u64, &'static str> {
        DecoderProgram::binding_constants_allocations(self.target.borrow().geometry())
            .map_err(|_| "decoder constant allocation size overflows")?
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or("decoder constants overflow")
    }

    /// Bank words, streamed table stagings, and decoder prefill scratch delta
    /// above `VERIFY_ROWS`.
    fn group_demand(&self, places: usize) -> Result<crate::memory::ClaimDemand, String> {
        self.group_demand_for(places, None)
    }

    fn group_demand_for(
        &self,
        places: usize,
        max_rows: Option<u64>,
    ) -> Result<crate::memory::ClaimDemand, String> {
        let bank = match &self.resident.bank {
            Some(bank) if places > 1 => bank.placed_demand(places_of(places)?)?,
            _ => Default::default(),
        };
        let stagings = self.device_tables().iter().try_fold(0u64, |bytes, table| {
            let grown = table.staging_bytes(places)?.saturating_sub(table.staging_bytes(1)?);
            bytes.checked_add(grown).ok_or_else(|| "a group's stagings overflow".to_owned())
        })?;
        let prefill = self.target.borrow().prefill_demand_for(places, max_rows);
        bank.checked_plus(crate::memory::ClaimDemand { device: stagings, ..Default::default() })
            .and_then(|demand| demand.checked_plus(prefill))
            .ok_or_else(|| "a group's demand overflows".to_owned())
    }

    fn prefill_arena_bytes_for(&self, places: usize, max_rows: Option<u64>) -> u64 {
        self.target.borrow().prefill_arena_bytes_for(places, max_rows)
    }

    fn live_prefill_arena_covers(
        &self,
        places: usize,
        query: PrefillCoverageQuery,
    ) -> bool {
        self.target
            .borrow()
            .live_prefill_arena_covers(places, query)
    }

    /// Allocate every staging before publishing the new bank and table places.
    fn hold_group(
        &self,
        charges: &seismic::Charges,
        places: std::num::NonZeroUsize,
        _quiet: super::Quiet,
    ) -> Result<(), crate::resources::AllocationError> {
        let invariant = |detail: String| {
            crate::resources::AllocationError::Plan(crate::error::InvariantError { context: "a group's places", detail })
        };
        let placed = if places.get() > 1 {
            match &self.resident.bank {
                Some(bank) => Some((bank, bank.place(charges, places_of(places.get()).map_err(invariant)?)?)),
                None => None,
            }
        } else {
            None
        };
        let tables = self.device_tables();
        let staged = if places.get() > 1 {
            tables
                .iter()
                .map(|table| table.prepare_places(charges, places.get()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(crate::resources::AllocationError::Tensor)?
        } else {
            Vec::new()
        };
        if let Some((bank, placed)) = placed {
            if let Err(detail) = bank.hold_places(placed) {
                return Err(invariant(detail));
            }
        }
        if places.get() > 1 {
            for (table, prepared) in tables.iter().zip(staged) {
                table.install_places(prepared);
            }
        }
        Ok(())
    }

    fn release_group(&self, _quiet: super::Quiet) -> Result<Option<Box<dyn FnOnce() + Send>>, String> {
        let mut table_retired = Vec::new();
        for table in self.device_tables() {
            table_retired.extend(table.take_places());
        }
        let bank_retired = if let Some(bank) = &self.resident.bank {
            let prev = bank.take_places(crate::experts::Places::floor())?;
            (!prev.is_empty()).then_some(prev)
        } else {
            None
        };
        let target_retired = self
            .target
            .borrow_mut()
            .detach_rows(|rows| rows > crate::programs::decoder::bind::VERIFY_MAX_ROWS);
        if table_retired.is_empty() && bank_retired.is_none() && target_retired.is_none() {
            return Ok(None);
        }
        Ok(Some(Box::new(move || {
            drop(table_retired);
            drop(bank_retired);
            if let Some(release) = target_retired {
                release();
            }
        })))
    }

    fn optional_constant_bytes(&self) -> Result<u64, &'static str> {
        let head = self
            .head
            .borrow()
            .as_ref()
            .map(|head| head.constant_bytes())
            .transpose()?
            .unwrap_or(0);
        let vision = self
            .vision
            .borrow()
            .as_ref()
            .map(|vision| vision.constant_bytes())
            .transpose()?
            .unwrap_or(0);
        head.checked_add(vision)
            .ok_or("optional graph constant charge overflows")
    }

    /// Every launch runs in a chain as it runs alone, except a streamed
    /// load's bank-served ones: their fills interleaved layer-major would
    /// place experts of several steps at once. A streamed load's chain of
    /// scratch-served chunks is one prompt group, as a load's chain of
    /// prompt chunks is (`ExecutorDomain::behind`).
    fn chains(&self, rows: usize) -> bool {
        self.resident.bank.is_none()
            || !crate::operators::routed::decodes(rows as u64)
    }

    /// The size rule (`ExpertBank::group_size`): enough chunks that their
    /// compute hides their cold experts' reads. A load without a bank reads
    /// none, so its rule is its floor, one chunk.
    fn waiting_group(&self, capacity: usize) -> usize {
        match &self.resident.bank {
            Some(bank) => bank.group_size(capacity),
            None => 1,
        }
    }

    fn submit_target(
        &self,
        chain: Chain<ValidatedTargetLaunch>,
        pressure: &dyn Fn(&dyn ElasticBank) -> Option<RunningPressure>,
    ) -> Result<Chain<Self::TargetSubmission>, crate::programs::ChainRefusal<Self::TargetSubmission>> {
        let bank = self.bank.as_ref().map(|bank| bank as &dyn ElasticBank);
        self.target.borrow_mut().submit(chain, &|| bank.and_then(pressure))
    }
    fn submit_head(
        &self,
        launch: ValidatedHeadLaunch,
    ) -> Result<Self::HeadSubmission, (SubmitError, ValidatedHeadLaunch)> {
        self.head
            .borrow_mut()
            .as_mut()
            .expect("head was bound before submission")
            .submit(launch)
    }
    fn submit_vision(
        &self,
        launch: ValidatedVisionLaunch,
    ) -> Result<Self::VisionSubmission, (SubmitError, ValidatedVisionLaunch)> {
        self.vision
            .borrow_mut()
            .as_mut()
            .expect("vision was bound before submission")
            .submit(launch)
    }
    fn submit_state(
        &self,
        launch: ValidatedStateLaunch,
    ) -> Result<Self::StateSubmission, (SubmitError, ValidatedStateLaunch)> {
        self.state.borrow_mut().submit(launch)
    }
    fn hot_reload_row_class(
        &self,
        row_class: crate::programs::RowClass,
        demand: crate::Demand,
    ) -> Option<
        Result<
            crate::programs::decoder::PublishReceipt,
            crate::programs::decoder::TargetReloadError,
        >,
    > {
        Some(self.target.borrow_mut().hot_reload_row_class(row_class, demand, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::fixtures::loaded::{Banked, fixture, limits, load};
    use seismic::{BackendName, Devices};

    #[test]
    fn native_family_prefill_arena_steps_down_and_release_group_evicts_prefill_rows() {
        use crate::domain::{PreparedModelInput, ReservedResources};
        use crate::{Operation, PhysicalDecision, RequestId, TokenId, WorkKind};

        let catalog = Devices::discover(&[]).expect("discover devices");
        let backend = BackendName::Cpu;
        let (_dir, definition, package) = fixture("native_family_prefill_arena");
        let lim = limits(512, false, 1, 1);
        let (mut domain, mut bindings, _, _) = load(
            &catalog,
            &definition,
            &package,
            backend,
            lim,
            Banked::Whole,
        );
        let verify_rows = magnitude_kernels::entries::constants::VERIFY_ROWS;

        // 1. Decode/verify floor (`<= VERIFY_ROWS`) requires 0 extra prefill arena.
        assert_eq!(domain.family.prefill_arena_bytes_for(0, Some(512)), 0);
        assert_eq!(domain.family.prefill_arena_bytes_for(1, Some(1)), 0);
        assert_eq!(domain.family.prefill_arena_bytes_for(1, Some(verify_rows)), 0);

        // 2. Prefill buckets above `VERIFY_ROWS` have strictly positive, monotone
        //    `target_plan_storage` deltas and feed `group_demand_for`.
        let arena_32 = domain.family.prefill_arena_bytes_for(1, Some(32));
        let arena_64 = domain.family.prefill_arena_bytes_for(1, Some(64));
        let arena_512 = domain.family.prefill_arena_bytes_for(1, Some(512));
        assert!(arena_32 > 0, "32-row prefill bucket must report positive arena delta");
        assert!(arena_64 >= arena_32, "64-row bucket ({arena_64}) must be >= 32-row ({arena_32})");
        assert!(arena_512 > arena_32, "512-row bucket ({arena_512}) must exceed 32-row ({arena_32})");
        assert_eq!(
            domain.family.prefill_arena_bytes_for(1, None),
            arena_512,
            "unbounded 1-place prefill must report worst-case max_launch_rows delta"
        );
        assert_eq!(
            domain.family.prefill_arena_bytes_for(2, Some(32)),
            arena_512,
            "multi-place group must cover worst-case prefill delta"
        );
        let demand_512 = domain.family.group_demand_for(1, Some(512)).unwrap();
        assert!(
            demand_512.device >= arena_512,
            "group_demand_for(1, Some(512)).device ({}) must cover prefill_arena_bytes_for ({arena_512})",
            demand_512.device
        );

        // 3. `fitting_prefill_rows_for_room` steps down on tight VRAM and floors at `VERIFY_ROWS`.
        let device = domain.domain.device();
        let ledgers = domain.resources.ledgers();
        let device_need = |rows: u64| {
            let d = domain.family.group_demand_for(1, Some(rows)).unwrap();
            ledgers.placed(device, d).0
        };
        let need_32 = device_need(32);
        let need_64 = device_need(64);
        let need_512 = device_need(512);
        assert!(need_512 > need_64 && need_64 >= need_32 && need_32 > 0);
        assert_eq!(domain.fitting_prefill_rows_for_room(512, need_512, false), 512);
        let stepped = domain.fitting_prefill_rows_for_room(512, need_64, false);
        assert!(
            stepped >= 64 && stepped < 512,
            "tight room ({need_64} < {need_512}) must step down below 512 (got {stepped})"
        );
        assert_eq!(
            domain.fitting_prefill_rows_for_room(512, need_32 - 1, false),
            verify_rows as usize,
            "room below 32-row bucket must floor cleanly at VERIFY_ROWS"
        );

        // 4. Cold 1-place open -> close -> reopen under VRAM pressure must NOT
        //    phantom-reuse an unbound prefill arena without ledger admission.
        let request = RequestId(77);
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .unwrap();
        assert!(domain.open_served(&mut bindings, request, None).unwrap().is_empty());
        let prefill_op = Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1); 32],
            position: 0,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: 32,
            prime: None,
        };
        assert!(
            !domain.family.live_prefill_arena_covers(
                1,
                PrefillCoverageQuery::plain(Some(32), Some(crate::Demand::NONE), Some(1)),
            ),
            "cold NativeFamily must report live_prefill_arena_covers == false before bind"
        );
        domain.open_group(&mut bindings, std::slice::from_ref(&prefill_op)).unwrap();
        domain.close_group().unwrap();
        // Exhaust free device room on the real ledger so any attempt to re-admit
        // must fail unless phantom reuse erroneously bypassed admission.
        let ledger = domain.resources.ledgers().device().clone();
        let pressure_pin = ledger.change(|keeping| {
            ledger
                .claim_units(
                    &keeping.claims(),
                    crate::memory::ledger::CommittedKind::Scratch,
                    std::num::NonZeroU64::MIN,
                    u64::MAX,
                )
                .0
        });
        assert!(
            matches!(
                domain.open_group(&mut bindings, std::slice::from_ref(&prefill_op)),
                Err(crate::domain::DomainError::Capacity(_))
            ),
            "cold 1-place open->close->reopen under pressure must refuse instead of phantom-reusing"
        );
        drop(pressure_pin);

        // 5. Execute a real 32-row prefill step and 1-row decode step through
        //    `ExecutorDomain<NativeFamily>`, verify live reuse under pressure
        //    for matching `(rows, demand)`, verify NO phantom reuse for a
        //    mismatched demand, and verify `release_group` detaches cached
        //    prefill row classes (causing reopen under pressure to refuse).
        let run_op = |domain: &mut crate::domain::ExecutorDomain<NativeFamily>,
                      mut bindings: crate::StateBindings,
                      op: Operation,
                      rows: usize| {
            let ops = vec![op];
            let resources = domain.reserve(&mut bindings, &ops).unwrap().into_resources();
            let ReservedResources::Target(reservation) = resources else {
                panic!("target operation produced another reservation lane");
            };
            let flight = domain
                .submit_target(bindings, &ops, reservation)
                .unwrap_or_else(|failure| panic!("target submission failed: {}", failure.error()));
            let (mut pending, bindings) = domain.finish_target(flight).unwrap();
            domain
                .reconcile(pending.pop().unwrap(), PhysicalDecision::rows(rows))
                .unwrap();
            bindings
        };
        let bindings = run_op(&mut domain, bindings, prefill_op.clone(), 32);
        let decode_op = Operation::Forward {
            request,
            kind: WorkKind::Decode,
            tokens: vec![TokenId(2)],
            position: 32,
            conditioning: None,
            demand: crate::batching::Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: 1,
            prime: None,
        };
        let mut bindings = run_op(&mut domain, bindings, decode_op, 1);

        assert!(domain.family.target.borrow().has_row_count(1));
        assert!(domain.family.target.borrow().has_row_count(32));
        assert!(domain.family.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(crate::Demand::NONE), Some(1)),
        ));
        assert!(!domain.family.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(crate::Demand::NONE), Some(2)),
        ));
        assert!(!domain.family.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(crate::Demand::NONE), None),
        ));
        assert!(!domain.family.live_prefill_arena_covers(
            1,
            PrefillCoverageQuery::plain(Some(32), Some(crate::Demand::LOGITS), Some(1)),
        ));

        let quiet = domain.quiet().expect("idle domain is quiet");
        let release = ProgramFamily::release_group(&*domain.family, quiet)
            .expect("release_group succeeds")
            .expect("release_group must retire cached 32-row prefill class");
        assert!(
            !domain.family.target.borrow().has_row_count(32),
            "prefill row class must be evicted by release_group"
        );
        assert!(
            domain.family.target.borrow().has_row_count(1),
            "decode row class must survive release_group"
        );
        release();
        // Post-eviction reopen under VRAM pressure must refuse (no phantom reuse).
        let pressure_pin = ledger.change(|keeping| {
            ledger
                .claim_units(
                    &keeping.claims(),
                    crate::memory::ledger::CommittedKind::Scratch,
                    std::num::NonZeroU64::MIN,
                    u64::MAX,
                )
                .0
        });
        assert!(
            matches!(
                domain.open_group(&mut bindings, std::slice::from_ref(&prefill_op)),
                Err(crate::domain::DomainError::Capacity(_))
            ),
            "post-eviction reopen under pressure must refuse instead of phantom-reusing"
        );
        drop(pressure_pin);
        let quiet_after = domain.quiet().expect("idle domain stays quiet");
        assert!(
            ProgramFamily::release_group(&*domain.family, quiet_after)
                .unwrap()
                .is_none(),
            "subsequent release_group with no cached prefill rows must return None"
        );
    }
}

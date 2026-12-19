//! The worker's thread-confined execution owner over the family-neutral
//! scheduler. Only the closed scheduler command vocabulary reaches it.

use crate::error::UnloadCause;
use crate::execution::{LoadPricing, load_measures};
use crate::census::AllocationCensus;
use magnitude_executor::{
    ConditioningOverlay, ExpertCover, FeatureReader, FeatureRef, FeatureRows, FeatureSpan,
    Operation, ProgramFamily, RequestId, ResourceDomainId, ResourceKind, Sampling, SelectSpec,
    ShardedMeshExecutor, TokenId,
};
use magnitude_generation::{
    FinishReason, FrontGrant, Generation, Method, MethodCheckpoint, MethodChoice, MethodEffects,
    OutputToken, PrefixReuse, PreparedGenerationTransition, RoundStart, StartedRound,
};
use magnitude_scheduler::{
    owner::{AdmissionError, Owner, Ran, Status},
    prefix_cache::{CachePoint, PrefixCache, PrefixCacheCapacity, PrefixPath, PrefixRetention},
    protocol::{
        AdmitRequest, RequestSnapshot, RoomAnswer, RoomGrant, RoomRefusal, WorkerCommand,
        WorkerReply,
    },
    publication::{
        CapacityResource, ModelUnloadCause, PublicationQueue, PublicationSender, PublishError,
        RequestError, RequestTimings, ServiceCapacityError,
    },
    serving::ServingCensus,
    worker::{Driven, Event, Reread, Wakes},
    ServiceLimits,
};
use magnitude_state::MeshSequenceState;
#[path = "head_prefix.rs"]
mod head_prefix;
use head_prefix::Checkpoint as MeshCheckpoint;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::{Duration, Instant};

/// Upper bound on waiting for an in-flight step to retire during graceful
/// worker drain (`Event::Close` or memory-pressure unload). Strictly below
/// `controller::GRACEFUL_EXIT` (2 s) so a worker whose flight stalls on
/// shutdown still announces `Unloaded` cleanly instead of timing out as
/// `worker_unresponsive` and getting `SIGKILL`ed.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(1500);

/// Flush every durable effect of the load before `WorkerMessage::Unloaded` is
/// announced: both thread-local executor durability (`magnitude_executor::settle`)
/// and compiled program cache writes (`seismic::ProgramStore::user().settle()`).
/// Once `Unloaded` hits IPC, only `_exit` remains.
fn settle_durable_effects() {
    magnitude_executor::settle::settle();
    seismic::ProgramStore::user().settle();
}

#[derive(Default)]
enum WatchState {
    #[default]
    Empty,
    Waiting(Waker),
    Ready(AllocationCensus),
}

/// The census the owner counted last and the session has not sent yet:
/// published by the owner as its count changes after a run, taken by the
/// session, which sends it to the host. Pushed on change, never sampled.
#[derive(Default)]
pub(crate) struct CensusWatch {
    state: Mutex<WatchState>,
}

impl CensusWatch {
    fn publish(&self, counted: AllocationCensus) {
        let prev = std::mem::replace(&mut *self.state.lock().unwrap(), WatchState::Ready(counted));
        if let WatchState::Waiting(waker) = prev {
            waker.wake();
        }
    }

    /// The census counted since the last take; otherwise `waker` is woken
    /// once one is.
    pub(crate) fn take(&self, waker: &Waker) -> Option<AllocationCensus> {
        let mut state = self.state.lock().unwrap();
        match std::mem::replace(&mut *state, WatchState::Empty) {
            WatchState::Ready(counted) => Some(counted),
            WatchState::Empty | WatchState::Waiting(_) => {
                *state = WatchState::Waiting(waker.clone());
                None
            }
        }
    }
}

/// The execution lifecycle. Every transition moves the owner by value.
enum Execution<F: ProgramFamily> {
    Serving(Owner<F>),
    /// Every request has been terminated with the cause; the in-flight group
    /// finishes, then `Stopped`.
    Draining(Owner<F>, UnloadCause, Instant),
    Stopped {
        cause: UnloadCause,
        /// The owner whose execution stopped, what it owed settled: it drops
        /// after the stop is announced, so a worker process's end, which needs
        /// none of its teardown, can answer first and cut that teardown short.
        ended: Option<Owner<F>>,
    },
}

/// The census last counted and the `Owner::census_key` it was counted at:
/// nothing it counts changes while the key stands, and readings never move it.
struct CountedCensus {
    key: (u64, Option<ExpertCover>),
    census: AllocationCensus,
}

pub(crate) struct ExecutionOwner<F: ProgramFamily> {
    execution: Execution<F>,
    method: Arc<dyn Method>,
    /// What prices the load, which prices it again, measuring nothing,
    /// once the service stores new measurement records.
    pricing: LoadPricing,
    /// Where the census goes as it changes, and what it was last.
    census: Arc<CensusWatch>,
    last_census: Option<CountedCensus>,
}

impl<F: ProgramFamily> ExecutionOwner<F> {
    pub fn new(owner: Owner<F>, method: Arc<dyn Method>, pricing: LoadPricing, census: Arc<CensusWatch>) -> Self {
        Self {
            execution: Execution::Serving(owner),
            method,
            pricing,
            census,
            last_census: None,
        }
    }

    /// Publish `owner`'s census where its count changed since the last,
    /// counted only once what the ledgers hold, or the expert bank's cover,
    /// moved since then (`Owner::census_key`).
    fn count(&mut self, owner: &Owner<F>) -> Result<(), String> {
        let key = owner.census_key();
        if self.last_census.as_ref().is_some_and(|last| last.key == key) {
            return Ok(());
        }
        let census = AllocationCensus { stores: owner.store_allocations(), serving: owner.serving_census()? };
        if self.last_census.as_ref().map(|last| &last.census) != Some(&census) {
            self.census.publish(census.clone());
        }
        self.last_census = Some(CountedCensus { key, census });
        Ok(())
    }

    /// Move the execution out for a transition. The placeholder is truthful:
    /// a transition that panics has stopped execution.
    fn take(&mut self) -> Execution<F> {
        std::mem::replace(
            &mut self.execution,
            Execution::Stopped {
                cause: UnloadCause::Internal {
                    reason: "execution transition interrupted".into(),
                },
                ended: None,
            },
        )
    }
}

/// The admission refusal of an execution that is draining or stopped.
fn unloaded(cause: &UnloadCause) -> AdmissionError {
    match cause {
        UnloadCause::MemoryPressure => AdmissionError::ModelUnloaded {
            cause: ModelUnloadCause::MemoryPressure,
        },
        UnloadCause::Shutdown | UnloadCause::DeviceLost { .. } | UnloadCause::Internal { .. } => {
            AdmissionError::Refused(RequestError::WorkerClosed)
        }
    }
}

impl<F: ProgramFamily> Driven for ExecutionOwner<F> {
    type Stopped = UnloadCause;

    fn command(&mut self, command: WorkerCommand, now: u64) -> Result<WorkerReply, String> {
        match command {
            WorkerCommand::Admit(AdmitRequest {
                seed,
                input,
                retention,
                output_capacity,
            }) => match &mut self.execution {
                Execution::Serving(owner) => {
                    let generation = seed.into_generation(self.method.clone())?;
                    Ok(
                        match owner.admit(generation, input, retention, output_capacity, now) {
                            Ok((request, receiver)) => WorkerReply::Admitted { request, receiver },
                            Err(error) => WorkerReply::AdmissionRefused(error),
                        },
                    )
                }
                Execution::Draining(_, cause, _) | Execution::Stopped { cause, .. } => {
                    Ok(WorkerReply::AdmissionRefused(unloaded(cause)))
                }
            },
            WorkerCommand::Stop { request } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) =
                    &mut self.execution
                {
                    owner.stop(request);
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => Ok(WorkerReply::Status(match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => {
                    owner.snapshot(request)
                }
                Execution::Stopped { .. } => None,
            })),
            WorkerCommand::Observe => match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.observe(),
                Execution::Stopped { cause, .. } => Err(format!("execution stopped: {cause}")),
            },
            WorkerCommand::ClaimMeasurementRoom { bytes } => Ok(WorkerReply::MeasurementRoom(match &mut self.execution {
                Execution::Serving(owner) => owner.claim_measurement_room(bytes),
                // An ending model holds no claim; its end answers the host.
                Execution::Draining(..) | Execution::Stopped { .. } => RoomGrant::released(),
            })),
            WorkerCommand::AttachMeasurementProcess { process } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) = &mut self.execution {
                    owner.attach_measurement_process(process);
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Reprice => {
                match &mut self.execution {
                    // The costs the load planned on, found pending again, end it.
                    Execution::Serving(owner) => owner.measure_load(load_measures(&self.pricing)?),
                    // An ending model has nothing left to price.
                    Execution::Draining(..) | Execution::Stopped { .. } => {}
                }
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _: u64) {
        match event {
            // The owner reconciles its flight when it next runs.
            Event::Completion => {}
            Event::Publication(request, wake) => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => {
                    owner.publication_wake(request, wake)
                }
                Execution::Stopped { .. } => {}
            },
            Event::ReleaseMeasurementRoom => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) = &mut self.execution {
                    owner.release_measurement_room();
                }
            }
            Event::Cancel(request) => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.cancel(request),
                Execution::Stopped { .. } => {}
            },
            // The owner reads memory when it next runs: the reader marks the
            // pressure event it was woken for.
            Event::MemoryPressure => {}
            // The worker's timed reading is due: the owner reads memory when
            // it next runs.
            Event::Reread => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.reread(),
                Execution::Stopped { .. } => {}
            },
            Event::Close => {
                self.execution = match self.take() {
                    Execution::Serving(mut owner) => {
                        owner.terminate_all(RequestError::WorkerClosed);
                        Execution::Draining(owner, UnloadCause::Shutdown, Instant::now())
                    }
                    draining @ Execution::Draining(..) => draining,
                    stopped @ Execution::Stopped { .. } => stopped,
                }
            }
        }
    }

    fn run(&mut self, now: u64) -> Result<Reread, UnloadCause> {
        loop {
            match self.take() {
                Execution::Serving(owner) => match owner.run(now) {
                    Ok((owner, Ran { unload: true, .. })) => {
                        self.execution = Execution::Draining(owner, UnloadCause::MemoryPressure, Instant::now())
                    }
                    Ok((owner, Ran { reread, .. })) => match self.count(&owner) {
                        Ok(()) => {
                            self.execution = Execution::Serving(owner);
                            return Ok(reread);
                        }
                        Err(reason) => {
                            self.execution = Execution::Stopped {
                                cause: UnloadCause::Internal { reason },
                                ended: Some(owner),
                            }
                        }
                    },
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        }
                    }
                },
                Execution::Draining(owner, cause, started) => match owner.run(now) {
                    Ok((owner, Ran { in_flight: false, .. })) => {
                        self.execution = Execution::Stopped { cause, ended: Some(owner) }
                    }
                    // A draining owner waits for its flight up to
                    // `DRAIN_TIMEOUT` (< controller `GRACEFUL_EXIT`), keeping
                    // `ended: Some(owner)` on timeout so `Stopped` announces
                    // `Unloaded` immediately before dropping `owner`.
                    Ok((owner, Ran { .. })) => {
                        let elapsed = started.elapsed();
                        if elapsed >= DRAIN_TIMEOUT {
                            tracing::warn!(
                                elapsed_ms = elapsed.as_millis() as u64,
                                %cause,
                                "worker drain timed out with in-flight work; stopping cleanly"
                            );
                            self.execution = Execution::Stopped { cause, ended: Some(owner) };
                        } else {
                            let remaining = DRAIN_TIMEOUT.saturating_sub(elapsed);
                            self.execution = Execution::Draining(owner, cause, started);
                            return Ok(Reread::After(remaining.min(Duration::from_millis(50))));
                        }
                    }
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        }
                    }
                },
                Execution::Stopped { cause, ended } => {
                    // Before the stop is announced, every durable effect of
                    // the load is made (`magnitude_executor::settle` and
                    // `seismic::ProgramStore::user().settle()`).
                    settle_durable_effects();
                    self.execution = Execution::Stopped { cause: cause.clone(), ended };
                    return Err(cause);
                }
            }
        }
    }
}

struct HostFeatureReader<'a> {
    rows: Option<&'a FeatureRows>,
    boundary: Option<FeatureRef>,
}

impl<'a> HostFeatureReader<'a> {
    fn empty() -> Self {
        Self {
            rows: None,
            boundary: None,
        }
    }

    fn new(rows: Option<&'a FeatureRows>, boundary: Option<FeatureRef>) -> Self {
        Self { rows, boundary }
    }
}

/// Construct the logical `FeatureRef` and its independently owned single-row
/// boundary `FeatureRef` (representing the chunk's final row) for host-staged
/// sharded features, as required by MTP priming (`mtp.rs`).
fn sharded_feature_ref(
    domain: ResourceDomainId,
    feats: &FeatureRows,
) -> Result<(FeatureRef, FeatureRef), magnitude_executor::ResourceError> {
    let boundary = FeatureRef::logical(domain.clone(), 1, feats.row_bytes())?;
    let features = FeatureRef::logical(domain, feats.rows(), feats.row_bytes())?
        .with_boundary(boundary.clone())?;
    Ok((features, boundary))
}

impl FeatureReader for HostFeatureReader<'_> {
    fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
        let rows = self
            .rows
            .ok_or_else(|| "sharded step produced no draft features".to_owned())?;
        if self.boundary.as_ref().is_some_and(|b| b == &span.features) {
            if span.start != 0 || span.count != 1 {
                return Err(format!(
                    "boundary feature span out of bounds: start={} count={}",
                    span.start, span.count
                ));
            }
            return rows.slice(rows.rows() - 1, 1).map_err(|e| e.to_string());
        }
        rows.slice(span.start, span.count)
            .map_err(|e| e.to_string())
    }
}

const MAX_SHARDED_PRESSURE_RECLAIMS: usize = 8;

/// Attempt one step of VRAM/state pressure relief for a sharded worker
/// operation (`step_tokens`, `step_verify`, `step_drafter`, `encode_vision`):
///
/// 1. Evict one idle unheld `prefix_cache` entry and synchronously shrink
///    empty state pool blocks back to the device driver.
/// 2. Otherwise invoke `executor.reclaim_under_pressure()` (evicting idle
///    non-decode row classes, pipelined banks, empty state pools, and
///    streamed expert bank slots). Continues across consecutive calls while
///    `reclaim_under_pressure()` returns `> 0` bytes, and always permits the
///    first pressure-reclaim retry even when `reclaim_under_pressure()`
///    returns `0` (e.g. non-bank executors or transient driver blips).
///
/// Returns `true` iff the caller should retry the failed operation.
fn try_relieve_sharded_pressure<E: ShardedExecutorOps>(
    executor: &mut E,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    active: &VecDeque<Box<ShardedRequest>>,
    req_held_ids: &BTreeSet<u64>,
    rank0_only: bool,
    pressure_reclaims: &mut usize,
) -> bool {
    let mut held = ShardedExecutionOwner::<E>::held_entries_with(prefix_cache, active, None);
    held.extend(req_held_ids.iter().copied());
    if prefix_cache.evict_one(&held) {
        executor.reclaim_state_pools();
        return true;
    }
    if *pressure_reclaims < MAX_SHARDED_PRESSURE_RECLAIMS {
        let reclaimed = if rank0_only {
            executor.reclaim_rank0_under_pressure()
        } else {
            executor.reclaim_under_pressure()
        };
        let first_attempt = *pressure_reclaims == 0;
        *pressure_reclaims += 1;
        return reclaimed > 0 || first_attempt;
    }
    false
}

/// Execute a batch of `Operation::Head` drafter transactions on rank 0 against
/// `head_seq` and reconcile each outcome into `generation`, retrying with
/// prefix-cache eviction and progressive VRAM reclaim on recoverable
/// allocation refusals (e.g. `provision sharded drafter head state`).
#[allow(clippy::too_many_arguments)]
fn run_sharded_head_operations<E: ShardedExecutorOps>(
    executor: &mut E,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    active: &VecDeque<Box<ShardedRequest>>,
    req_held_ids: &BTreeSet<u64>,
    request_id: RequestId,
    head_seq_slot: &mut Option<magnitude_state::SequenceState>,
    generation: &mut Generation,
    operations: Vec<Operation>,
) -> Result<(), String> {
    for op in operations {
        let mut cur_head_seq = head_seq_slot
            .take()
            .ok_or_else(|| "sharded drafter operation requires active head sequence".to_owned())?;
        let mut pressure_reclaims = 0usize;
        let (next_head_seq, outcome) = loop {
            match executor.step_drafter(cur_head_seq, &op) {
                Ok(ok) => break ok,
                Err((Some(seq_back), err)) => {
                    if !executor.is_quarantined()
                        && is_sharded_state_pressure_error(&err)
                        && try_relieve_sharded_pressure(
                            executor,
                            prefix_cache,
                            active,
                            req_held_ids,
                            true,
                            &mut pressure_reclaims,
                        )
                    {
                        cur_head_seq = seq_back;
                        continue;
                    }
                    *head_seq_slot = Some(seq_back);
                    return Err(err);
                }
                Err((None, err)) => {
                    *head_seq_slot = None;
                    return Err(err);
                }
            }
        };
        let transition = match generation.prepare_method_transition(&op, &outcome) {
            Ok(t) => t,
            Err(err) => {
                *head_seq_slot = Some(next_head_seq);
                return Err(err);
            }
        };
        generation.commit_method_transition(transition);
        *head_seq_slot = Some(next_head_seq);
        notify_head_tokens(executor, request_id, &outcome);
    }
    Ok(())
}

fn notify_head_tokens<E: ShardedExecutorOps>(executor: &E, id: RequestId, outcome: &magnitude_executor::Outcome) {
    if let magnitude_executor::Outcome::Head { proposals, .. } = outcome {
        let drafted: Vec<TokenId> = proposals.iter().filter_map(|sel| match sel {
            magnitude_executor::Selected::Token(tok) => Some(*tok),
            _ => None,
        }).collect();
        if !drafted.is_empty() {
            executor.notify_draft_tokens(id, &drafted);
        }
    }
}

/// Group by the actual controller grant. Multiple operations may depend on
/// earlier head entries in the same request, so keep their serial ordering.
fn mesh_head_width(request: RequestId, position: usize, ops: &[Operation]) -> Option<usize> {
    match ops {
        [Operation::Head {
            request: id,
            phase: magnitude_executor::HeadPhase::Generation,
            form: magnitude_executor::DraftForm::Chained,
            conditioning: magnitude_executor::HeadFeatures::Host(_),
            position: pos, proposals, ..
        }] if *id == request && *pos == position && !proposals.is_empty() => Some(proposals.len()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlushOutcome {
    Drained,
    Full,
    Closed,
}

/// Per-request unpublished output buffer that guarantees zero dropped tokens
/// on `PublishError::Full` and forbids completing a request while any output
/// chunk remains unpublished.
#[derive(Default)]
struct ShardedOutputBuffer {
    pending: VecDeque<Vec<OutputToken>>,
    pending_finish: Option<(FinishReason, RequestTimings)>,
}

impl ShardedOutputBuffer {
    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn has_pending_finish(&self) -> bool {
        self.pending_finish.is_some()
    }

    fn push_output(&mut self, tokens: Vec<OutputToken>) {
        if !tokens.is_empty() {
            self.pending.push_back(tokens);
        }
    }

    fn set_finish(&mut self, finish: FinishReason, timings: RequestTimings) {
        self.pending_finish = Some((finish, timings));
    }

    fn flush(&mut self, sender: &mut PublicationSender) -> FlushOutcome {
        while let Some(chunk) = self.pending.pop_front() {
            match sender.try_output(chunk) {
                Ok(()) => {}
                Err((PublishError::Full, chunk)) => {
                    self.pending.push_front(chunk);
                    return FlushOutcome::Full;
                }
                Err((PublishError::ExceedsCapacity, chunk)) => {
                    // Split oversized chunk into single-token publishes so even
                    // a capacity-1 queue delivers every token without dropping.
                    if chunk.len() > 1 {
                        for tok in chunk.into_iter().rev() {
                            self.pending.push_front(vec![tok]);
                        }
                        continue;
                    }
                    self.pending.push_front(chunk);
                    return FlushOutcome::Full;
                }
                Err((PublishError::ReceiverClosed, _)) => {
                    self.pending.clear();
                    return FlushOutcome::Closed;
                }
            }
        }
        FlushOutcome::Drained
    }

    /// Take the deferred completion ONLY when every pending token chunk has
    /// been published to `sender`.
    fn take_ready_finish(&mut self) -> Option<(FinishReason, RequestTimings)> {
        if self.pending.is_empty() {
            self.pending_finish.take()
        } else {
            None
        }
    }
}

#[path = "mesh_policy.rs"]
mod mesh_policy;
#[path = "mesh_depth.rs"]
mod mesh_depth;

/// Owned by a single call to try_mesh_decode. Only a successfully committed
/// five-slot head may fill it. A rejected batch, split, serial retry, stale
/// target or declined proposal must use the original pre-draft grants.
struct K3Wave {
    ids: [RequestId; 5],
    target_rows: usize,
    deferred_routes: bool,
    confidence: [Option<[f32; 3]>; 5],
}

impl K3Wave {
    fn can_open<'a>(mut lanes: impl ExactSizeIterator<Item = &'a Generation>) -> bool {
        lanes.len() == 5 && lanes.all(|g| !g.is_adaptive_draft() && g.can_start_fresh_host_draft(4))
    }

    fn valid_anchor(round: &StartedRound) -> bool {
        let f = round.round_forward();
        f.kind == magnitude_executor::WorkKind::Decode
            && f.tokens.len() == 1 && f.selects.len() == 1 && f.committed == 1
            && f.demand.computes_features()
            && f.prime.is_none() && f.front.is_empty() && f.chain.is_none()
    }

    /// Only after all five full K3 heads reconciled, before starting any
    /// other target. An allowance of one asks the fixed drafter to offer an
    /// empty prefix. Keep ordinary grants on refusal. A future method which
    /// asks for more work must have that work drained by the owner.
    fn try_anchor(
        id: RequestId,
        slot: &mut Option<Generation>,
    ) -> Result<Option<StartedRound>, Vec<Operation>> {
        let Some(g) = slot.as_ref() else { return Ok(None) };
        if g.is_adaptive_draft()
            || g.method_choice() != (magnitude_generation::MethodChoice::Mtp { proposals: 3 })
            || g.can_start_fresh_host_draft(4)
            || g.publication_bound(4) != Ok(4)
            || g.publication_bound(1) != Ok(1)
        {
            return Ok(None);
        }
        let generation = slot.take().expect("checked generation");
        match generation.start_round(id, 1, FrontGrant::Plain) {
            Ok(RoundStart::Target(round)) if Self::valid_anchor(&round) => Ok(Some(round)),
            Ok(RoundStart::Target(round)) => {
                *slot = Some(round.abandon());
                Ok(None)
            }
            Ok(RoundStart::Method(generation, ops)) => {
                *slot = Some(generation);
                Err(ops)
            }
            Err((generation, _)) => {
                *slot = Some(generation);
                Ok(None)
            }
        }
    }

    // Route predictions are optional. Never patch a head result, a sealed
    // verification or a request history just to improve a prefetch estimate.
    fn routes_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_HINT_PREFIX")
            .is_some_and(|v| v == "1"))
    }

    fn publish_prefixes<'a>(
        &self,
        rows: impl Iterator<Item = (RequestId, &'a [TokenId])>,
        mut publish: impl FnMut(RequestId, &[TokenId]),
    ) -> usize {
        if !self.deferred_routes {
            return 0;
        }
        let mut sent = 0;
        for (&expected, (id, row)) in self.ids.iter().zip(rows) {
            // There is exactly one anchor in an independent decode lane.
            // The actual verified prefix may be shorter than the grant.
            if id == expected && (2..=4).contains(&row.len()) {
                publish(id, &row[1..]);
                sent += row.len() - 1;
            }
        }
        sent
    }

    fn capture(&mut self, slot: usize, id: RequestId, outcome: &magnitude_executor::Outcome) {
        use magnitude_executor::{Outcome, Selected};
        if self.ids.get(slot) != Some(&id) {
            return;
        }
        self.confidence[slot] = match outcome {
            Outcome::Head { proposals, confidence: Some(p) }
                if proposals.len() == 3 && proposals.iter().all(|s| matches!(s, Selected::Token(_))) =>
            {
                p.as_slice().try_into().ok()
            }
            _ => None,
        };
    }
}

struct ShardedRequest {
    id: RequestId,
    depth_history: mesh_depth::History,
    // Owned by StartedRound while this request participates in a target step.
    generation: Option<Generation>,
    input: magnitude_family_contracts::PreparedModelInput,
    encoded_vision: HashMap<String, Arc<Vec<u8>>>,
    seq: Option<MeshSequenceState>,
    /// Rank-0 drafter sequence state (dropped BEFORE `ShardedExecutionOwner::executor`).
    head_seq: Option<magnitude_state::SequenceState>,
    sender: PublicationSender,
    retirement: Option<magnitude_scheduler::publication::Retirement>,
    output: ShardedOutputBuffer,
    started_at: Instant,
    first_token_at: Option<Instant>,
    retain: bool,
    source: Option<u64>,
    // Only MTP may be parked, and only until the agreed numerical boundary.
    follow: Option<head_prefix::Follow>,
    last_head_checkpoint: std::cell::Cell<Option<u64>>,
    branches: Vec<usize>,
    user_branch: Option<usize>,
    prompt_boundary_retained: bool,
}

impl ShardedRequest {
    fn generation(&self) -> &Generation {
        self.generation.as_ref().expect("request outside a target step")
    }

    fn can_batch_decode(&self) -> bool {
        self.head_seq.is_none()
            && self.generation().method_choice() == magnitude_generation::MethodChoice::Plain
            && self.ready_for_mesh_target()
    }

    fn can_batch_mtp(&self) -> bool {
        self.head_seq.is_some()
            && (!self.retain || head_prefix::enabled())
            && matches!(self.generation().method_choice(), magnitude_generation::MethodChoice::Mtp { .. })
            && self.ready_for_mesh_target()
            && !self.generation().chains()
    }

    fn ready_for_mesh_target(&self) -> bool {
        let generation = self.generation();
        self.seq.as_ref().is_some_and(|seq| {
            seq.rank_count() == 2 && seq.position() == generation.resident_position()
        })
            && generation.finish_reason().is_none()
            && generation.resident_position() >= generation.prompt().len()
            && !generation.generated().is_empty()
            && self.input.layout().spans().is_empty()
            && self.output.is_empty()
            && !self.output.has_pending_finish()
            && self.sender.receiver_open()
    }
}

type MeshBatchResult = Result<
    (
        Vec<magnitude_executor::mesh::sharded::MeshVerifyAdvance>,
        magnitude_executor::MeshVerifyOutput,
    ),
    (Vec<MeshSequenceState>, String),
>;

/// Reserve one anchor and one possible proposal for every selected request.
/// Spend spare capacity one ladder rung at a time. Rotation breaks ties
/// without reordering the queue. The controller can still decline a
/// proposal or shorten the pass. Never trim an already drafted chain.
fn mesh_mtp_budgets(
    bank_rows: usize,
    decode_tokens: usize,
    head_proposals: usize,
    request_proposals: &[usize],
    round: u64,
    history: Option<&[&mesh_depth::History]>,
    fair_depth: bool,
) -> Option<Vec<usize>> {
    let capacity = bank_rows.min(decode_tokens).min(16);
    let n = request_proposals.len();
    if !(2..=5).contains(&n) || 2 * n > capacity
        || head_proposals == 0 || request_proposals.contains(&0)
        || history.is_some_and(|h| h.len() != n)
    {
        return None;
    }
    // Derive the ladder from the prepared head, before applying each
    // request's cap. draft_ladder(2) would invent a K=2 rung for a head
    // prepared for K in [1, 3, 7, 15].
    let mut grants = vec![2; n];
    let mut spare = capacity - 2 * n;
    let first = (round % n as u64) as usize;
    let fair_mean = history.filter(|_| fair_depth && n == 5)
        .map(|h| h.iter().map(|lane| lane.recent()).sum::<u32>() / 5);
    let mut previous = 1;
    for proposals in magnitude_executor::draft_ladder(head_proposals) {
        if proposals <= previous {
            continue;
        }
        if proposals >= capacity || proposals - previous > spare {
            break;
        }
        let rows = 1 + proposals;
        let mut order: [usize; 5] = std::array::from_fn(|offset| (first + offset) % n);
        if let Some(h) = history {
            // Stable sort retains the rotating tie break for cold requests.
            order[..n].sort_by_key(|&i| std::cmp::Reverse(h[i].priority(previous, proposals, fair_mean)));
        }
        for &i in &order[..n] {
            if proposals > request_proposals[i] || rows <= grants[i] {
                continue;
            }
            let extra = rows - grants[i];
            if extra <= spare {
                grants[i] = rows;
                spare -= extra;
            }
        }
        if spare == 0 {
            break;
        }
        previous = proposals;
    }
    Some(grants)
}

struct DecodeLane {
    index: usize,
    sequence_id: u64,
    allowance: usize,
    round: StartedRound,
    coords: Vec<[i32; 3]>,
}

impl DecodeLane {
    fn start(req: &mut ShardedRequest, index: usize, allowance: usize) -> Option<Self> {
        let seq = req.seq.as_ref()?;
        let pos = seq.position();
        let sequence_id = seq.request_id();
        let coords = coordinates_for(&req.input, pos, 1).ok()?;
        let generation = req.generation.take()?;
        let round = match generation.start_round(req.id, allowance, FrontGrant::Plain) {
            Ok(RoundStart::Target(round)) => round,
            Ok(RoundStart::Method(generation, _)) | Err((generation, _)) => {
                req.generation = Some(generation);
                return None;
            }
        };
        let forward = round.round_forward();
        // Forced runs, replay, speculative verification and feature consumers
        // need their original scheduler and cannot be folded into a plain row.
        if forward.kind != magnitude_executor::WorkKind::Decode
            || forward.tokens.len() != 1
            || forward.committed != 1
            || forward.selects.len() != 1
            || forward.demand.computes_features()
            || forward.prime.is_some()
            || !forward.front.is_empty()
            || forward.chain.is_some()
        {
            req.generation = Some(round.abandon());
            return None;
        }
        Some(Self { index, sequence_id, allowance, round, coords })
    }

    fn width(&self) -> usize {
        self.round.round_forward().tokens.len()
    }
}

struct ShardedPrefixPlan {
    seq: MeshSequenceState,
    head: Option<magnitude_state::SequenceState>,
    retain: bool,
    source: Option<u64>,
    branches: Vec<usize>,
    user_branch: Option<usize>,
    prompt_boundary_retained: bool,
}

/// Returns `true` when an error from `ShardedMeshExecutor` indicates VRAM or
/// KV/bank state capacity pressure that can be relieved by evicting idle
/// entries from `prefix_cache` and/or invoking `reclaim_under_pressure()`.
fn is_sharded_state_pressure_error(err: &str) -> bool {
    magnitude_executor::mesh::sharded::streamed_reclaim_need_for_error(err).is_some()
        || err.contains("mesh KV provision:")
        || err.contains("mesh tail relocation provision:")
        || err.contains("recurrent banks have live claims")
        || err.contains("state capacity requires")
        || err.contains("slab")
        || err.contains("exhausted")
        || err.contains("allocate sharded")
}

/// Map an unrecovered sharded execution error to the typed scheduler
/// [`RequestError`] variant so VRAM / state capacity exhaustion surfaces as a
/// retryable 503 (`InsufficientMemory` / `Overloaded`) rather than a client
/// `400 invalid_request_error`.
fn classify_sharded_request_error(err: String) -> RequestError {
    if is_sharded_state_pressure_error(&err) {
        let required =
            magnitude_executor::mesh::sharded::extract_refused_allocation_bytes(&err).unwrap_or(0);
        RequestError::Capacity(ServiceCapacityError {
            resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
            required,
            available: 0,
        })
    } else {
        RequestError::Input(err)
    }
}

/// Apply `retention` to `generation`, look up any reusable `MeshCheckpoint`
/// in `prefix_cache`, and either fork from the hit or create a fresh sequence.
///
/// On KV/bank state exhaustion during fresh sequence creation or cache-hit
/// `fork_at`, evicts idle `prefix_cache` entries (respecting `held`) and
/// retries before failing admission.
fn admit_sharded_prefix(
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &mut Generation,
    retention: PrefixRetention,
    pass_tokens: usize,
    held: impl Fn(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    mut create_fresh: impl FnMut() -> Result<MeshSequenceState, String>,
) -> Result<ShardedPrefixPlan, String> {
    let (reuse, mut cache_points, user_branch) = match retention {
        PrefixRetention::Transient => (PrefixReuse::Transient, Vec::new(), None),
        PrefixRetention::Retain {
            cache_points,
            user_branch,
            partition,
        } => (
            PrefixReuse::Reusable {
                partition: partition.map(Arc::from),
            },
            cache_points,
            user_branch,
        ),
    };
    let retain = matches!(reuse, PrefixReuse::Reusable { .. });
    if let Some(point) = user_branch {
        if !cache_points.contains(&point) {
            cache_points.push(point);
        }
    }
    generation.set_prefix_reuse(reuse)?;
    let path = PrefixPath::of(generation);
    if cache_points
        .iter()
        .any(|&point| point >= generation.prompt().len() || !path.exact_boundary(point))
    {
        return Err("a cache point must be an exact boundary inside the prompt".into());
    }

    let mut create_fresh_with_eviction = |cache: &mut PrefixCache<MeshCheckpoint>| -> Result<MeshSequenceState, String> {
        loop {
            match create_fresh() {
                Ok(seq) => return Ok(seq),
                Err(err) => {
                    let held_set = held(cache);
                    if cache.evict_one(&held_set) {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    };

    let mut head = None;
    let (seq, source, resumed_pos) = if retain {
        let first = prefix_cache.lookup(path, generation.resume_bound())?.map(|hit| {
            let hit_id = hit.id();
            let hit_pos = hit.position();
            let restored = hit.state().restore(hit_pos, hit.method(), generation);
            (hit_id, hit_pos, restored)
        });
        let mut candidate = first;
        loop {
            let Some((id, pos, restored)) = candidate.take() else {
                generation.resume_at(None)?;
                break (create_fresh_with_eviction(prefix_cache)?, None, 0);
            };
            match restored {
                Ok((seq, restored_head)) => {
                    head = restored_head;
                    break (seq, Some(id), pos);
                }
                Err(err) if is_sharded_state_pressure_error(&err) => {
                    let held_set = held(prefix_cache);
                    if prefix_cache.evict_one_excluding(&held_set, Some(id)) {
                        // Reacquire after eviction without charging another lookup.
                        candidate = prefix_cache
                            .peek(PrefixPath::of(generation), generation.resume_bound())
                            .map(|(entry, pos)| {
                                let result = entry.state().restore(pos, entry.method(), generation);
                                (entry.id(), pos, result)
                            });
                    } else if !prefix_cache.evict_one(&held_set) {
                        return Err(err);
                    }
                }
                Err(err) if matches!(generation.method_choice(), MethodChoice::Mtp { .. }) => {
                    // No physical lease or logical generation was committed.
                    prefix_cache.invalidate(id);
                    tracing::warn!(action = "invalidated", rows = pos, error = %err, "mesh-head-prefix");
                }
                Err(err) => return Err(err),
            }
        }
    } else {
        generation.resume_at(None)?;
        (create_fresh_with_eviction(prefix_cache)?, None, 0)
    };

    let prompt_boundary = generation.prompt().len().saturating_sub(1);
    if retain {
        let mut planned: BTreeSet<usize> = cache_points
            .into_iter()
            .filter(|&point| point > resumed_pos && point < prompt_boundary)
            .collect();
        let path = PrefixPath::of(generation);
        let endpoint_only =
            !seq.supports_unbounded_interior_fork() || path.method() != MethodChoice::Plain;
        if endpoint_only && prefix_cache.max_entries() > 0 {
            let stride = magnitude_scheduler::prefix_cache::periodic_checkpoint_stride(pass_tokens);
            magnitude_scheduler::prefix_cache::plan_periodic_checkpoints(
                &mut planned,
                path,
                resumed_pos,
                stride,
                |point| prefix_cache.holds(path, point),
            );
        }
        cache_points = planned.into_iter().collect();
    } else {
        cache_points.clear();
    }

    Ok(ShardedPrefixPlan {
        seq,
        head,
        retain,
        source,
        branches: cache_points,
        user_branch,
        prompt_boundary_retained: resumed_pos >= prompt_boundary,
    })
}

/// The grouped expert path for wider target graphs requires tensor parallel
/// ranks. Layer stages use the bounded graph even for plain prompt chunks.
/// A zero MTP row count means independent MTP batches are unavailable.
fn mesh_stage_target_cap(staged_mtp_rows: Option<usize>) -> usize {
    match staged_mtp_rows {
        None => usize::MAX,
        Some(0) => 16,
        Some(rows) => rows.min(16),
    }
}

/// Compute the round token allowance for `generation`:
/// - During steady-state decode (`resident >= prompt_len`), grants
///   `max_decode_tokens.max(1)` (matching the single-device scheduler's
///   `Phase::Decode => limits().decode_tokens`) so speculative / fixed-budget
///   draft methods receive positive proposal limits after prefill.
/// - During prefill (`resident < prompt_len`), clamps prefill chunks to
///   `max_prefill_tokens.max(1)` and to the next planned branch point or
///   `prompt.len() - 1` (`CachePoint::PromptBoundary`) when `retain` is enabled.
fn clamped_sharded_round_allowance(
    generation: &Generation,
    retain: bool,
    branches: &[usize],
    prompt_boundary_retained: bool,
    min_prefix_hit: usize,
    max_prefill_tokens: usize,
    max_decode_tokens: usize,
) -> usize {
    let resident = generation.resident_position();
    let prompt_len = generation.prompt().len();
    if resident >= prompt_len {
        return max_decode_tokens.max(1);
    }
    let mut allowance = max_prefill_tokens.max(1);
    if retain {
        let next_branch = branches.iter().copied().find(|&b| b > resident);
        let prompt_boundary = prompt_len.checked_sub(1).filter(|&b| {
            !prompt_boundary_retained
                && b > resident
                && b >= min_prefix_hit
                && generation.layout().boundary(b)
        });
        if let Some(stop) = [next_branch, prompt_boundary].into_iter().flatten().min() {
            allowance = allowance.min(stop - resident);
        }
    }
    allowance.max(1)
}

/// Retain `seq.checkpoint()` in `prefix_cache` at `point` if eligible, and
/// release unspared entries beyond the workload state budget on insertion.
fn retain_sharded_checkpoint(
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &Generation,
    seq: &MeshSequenceState,
    point: CachePoint,
    held: impl FnOnce(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    occupied_bytes: impl Fn() -> u64,
) -> Result<usize, String> {
    let position = seq.position();
    if position != generation.resident_position() {
        return Err("cached mesh prefix state differs from its generation position".into());
    }
    let path = PrefixPath::of(generation);
    if position < prefix_cache.thresholds().min_prefix_hit || !path.exact_boundary(position) {
        return Ok(0);
    }
    let outcome = prefix_cache.retain(
        path,
        position,
        point,
        MeshCheckpoint::plain(seq.checkpoint()),
        MethodCheckpoint::Plain,
    )?;
    let evicted = if outcome.inserted() {
        let held_set = held(prefix_cache);
        prefix_cache.release_beyond_workload(&held_set, occupied_bytes)
    } else {
        0
    };
    Ok(evicted)
}

/// Release physical sequence state and signal request retirement to the
/// worker session (idempotent if already retired).
fn retire_request(
    seq: &mut Option<MeshSequenceState>,
    head_seq: &mut Option<magnitude_state::SequenceState>,
    retirement: &mut Option<magnitude_scheduler::publication::Retirement>,
) {
    drop(head_seq.take());
    drop(seq.take());
    if let Some(retirement) = retirement.take() {
        retirement.retire();
    }
}

/// Compute the exact `[i32; 3]` coordinates for `count` rows starting at
/// `start_pos` via `PreparedModelInput::coordinates_at`.
fn coordinates_for(
    input: &magnitude_family_contracts::PreparedModelInput,
    start_pos: usize,
    count: usize,
) -> Result<Vec<[i32; 3]>, String> {
    input
        .coordinates_at(start_pos, count)
        .map_err(|e| format!("prepared input coordinates: {e}"))
}

/// Order-preserving `u32` key for finite `f32` matching `shape_rows` bit for bit
/// (`-0.0` and `+0.0` share one key).
#[inline]
fn finite_ordered_key(value: f32) -> u32 {
    let bits = (value + 0.0_f32).to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[inline]
fn mass_from_weight(weight: f32) -> u64 {
    if weight >= 1.0 {
        1 << 32
    } else {
        (weight * 4_294_967_296.0) as u64
    }
}

#[inline]
fn mass_from_diff(diff: f32) -> u64 {
    if diff < -25.0 {
        return 0;
    }
    mass_from_weight(diff.exp())
}

#[inline]
fn top_p_target(top_p: f32, total: u64) -> u64 {
    if !(top_p > 0.0) || total == 0 {
        return 0;
    }
    let bits = top_p.to_bits();
    let biased = bits >> 23;
    let (m, shift) = if biased == 0 {
        (u128::from(bits & 0x7f_ffff), 149i32)
    } else {
        (u128::from((bits & 0x7f_ffff) | 0x80_0000), 150 - biased as i32)
    };
    let product = m * u128::from(total);
    if shift <= 0 {
        return (product << -shift) as u64;
    }
    if shift >= 128 {
        return 1;
    }
    let quotient = product >> shift;
    let remainder = product & ((1u128 << shift) - 1) != 0;
    (quotient + u128::from(remainder)) as u64
}

/// Philox4x32-10 Gumbel perturbation matching `sample_rows` bit for bit.
#[inline]
fn gumbel_score(value: f32, token: u32, draw: &[u32; 6]) -> f32 {
    let mut counter = [token, draw[3], draw[4], draw[5]];
    let mut key = [draw[1], draw[2]];
    for _ in 0..10 {
        let p0 = u64::from(3_528_531_795u32) * u64::from(counter[0]);
        let p1 = u64::from(3_449_720_151u32) * u64::from(counter[2]);
        counter = [
            (p1 >> 32) as u32 ^ counter[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ counter[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(2_654_435_769);
        key[1] = key[1].wrapping_add(3_144_134_277);
    }
    let uniform = ((counter[0] >> 9) as f32 + 0.5) * 0.000_000_119_209_289_550_781_25;
    value - (-uniform.ln()).ln()
}

/// Strict upper bound on `gumbel_score(v, token, draw) - v`:
/// max `uniform` is `(8_388_607.5) * 2^-23 = 1 - 2^-24`, for which
/// `-(-uniform.ln()).ln() = 16.635532 < 16.65`. Any token with
/// `v + MAX_GUMBEL_NOISE < best_score` is guaranteed to lose without
/// evaluating Philox4x32-10 or `ln`.
const MAX_GUMBEL_NOISE: f32 = 16.65;

/// Select one token from full `logits` using the exact same shaping
/// (`shape_rows`) and Philox4x32-10 Gumbel-max categorical/greedy selection
/// (`sample_rows`) as ordinary single-device `ExecutionOwner`.
pub(crate) fn select_token_from_spec(
    logits: &[f32],
    spec: &SelectSpec,
) -> Result<TokenId, String> {
    select_token_from_spec_owned(logits.to_vec(), spec)
}

/// Owned-buffer counterpart of [`select_token_from_spec`] avoiding an extra
/// full-vocab `Vec<f32>` clone on the sharded decode hot path.
pub(crate) fn select_token_from_spec_owned(
    mut values: Vec<f32>,
    spec: &SelectSpec,
) -> Result<TokenId, String> {
    if values.is_empty() {
        return Err("selection received empty logits".into());
    }
    let shaping = spec.shaping.validate().map_err(str::to_owned)?;
    let vocab = values.len();

    // 1. Apply history penalties to raw logits before temperature/cuts.
    if shaping.uses_history() {
        if let Some(history) = spec.history.as_deref() {
            let mut recent: Vec<usize> = history
                .iter()
                .filter_map(|&t| (t >= 0 && (t as usize) < vocab).then_some(t as usize))
                .collect();
            recent.sort_unstable();
            let mut i = 0;
            while i < recent.len() {
                let token = recent[i];
                let count = recent[i..].iter().take_while(|&&other| other == token).count();
                let v = &mut values[token];
                *v = if *v < 0.0 {
                    *v * shaping.repetition_penalty
                } else {
                    *v / shaping.repetition_penalty
                };
                *v = *v - shaping.presence_penalty - shaping.frequency_penalty * count as f32;
                i += count;
            }
        }
    }

    // 2. Apply temperature and optional mask, tracking maximum & non-finite status.
    let mask = spec.mask.as_deref();
    let tempered = shaping.temperature != 0.0;
    let inv_temp = if tempered { 1.0 / shaping.temperature } else { 1.0 };
    let mut maximum = f32::NEG_INFINITY;
    let mut max_token = u32::MAX;
    let mut nonfinite = false;
    for (token, slot) in values.iter_mut().enumerate() {
        let mut v = *slot;
        if tempered {
            // Preserve exact IEEE division semantics (`v / temperature`, not
            // multiply by reciprocal) for bit-exact parity with `shape_rows`.
            v = if inv_temp == 1.0 {
                v
            } else {
                v / shaping.temperature
            };
        }
        if !(v < f32::INFINITY) {
            nonfinite = true;
        } else if let Some(m) = mask {
            let word = token / 32;
            let bit = token % 32;
            if word >= m.len() || ((m[word] >> bit) & 1) == 0 {
                v = f32::NEG_INFINITY;
            }
        }
        *slot = v;
        if v > maximum || (max_token == u32::MAX && v.is_finite()) {
            maximum = v;
            max_token = token as u32;
        }
    }
    if nonfinite {
        return Err("selection logits contain NaN or +inf".into());
    }
    if maximum == f32::NEG_INFINITY {
        return Err("selection has no competing finite token".into());
    }

    let draw = [
        match spec.sampling {
            Sampling::Greedy => 0u32,
            Sampling::Categorical => 1u32,
        },
        spec.seed as u32,
        (spec.seed >> 32) as u32,
        spec.position as u32,
        ((spec.position as u64) >> 32) as u32,
        spec.domain,
    ];
    let noisy = matches!(spec.sampling, Sampling::Categorical);

    // 3. Apply top-k, min-p, and fixed-point top-p cuts matching `shape_rows`,
    //    and sample directly over surviving candidates (100% bit-exact).
    let has_top_k = shaping.top_k > 0;
    let has_min_p = shaping.min_p > 0.0;
    let has_top_p = shaping.top_p < 1.0;

    if tempered && (has_top_k || has_min_p || has_top_p) {
        let need = shaping.top_k as usize;
        let threshold = if has_top_k && need <= vocab {
            if need <= 1024 && need < vocab {
                let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<u32>> =
                    std::collections::BinaryHeap::with_capacity(need + 1);
                for &v in &values {
                    let key = finite_ordered_key(v);
                    if heap.len() < need {
                        heap.push(std::cmp::Reverse(key));
                    } else if key > heap.peek().expect("non-empty heap").0 {
                        heap.pop();
                        heap.push(std::cmp::Reverse(key));
                    }
                }
                heap.peek().expect("non-empty heap").0
            } else {
                let mut keys: Vec<u32> = values.iter().map(|&v| finite_ordered_key(v)).collect();
                let (_, kth, _) = keys.select_nth_unstable_by(need - 1, |a, b| b.cmp(a));
                *kth
            }
        } else {
            0
        };
        // Fast lower bound for `diff.exp() < shaping.min_p`: skip `exp()`
        // whenever `diff` is safely below `ln(min_p)`; check exact `exp()`
        // near the boundary for bit-exact parity.
        let min_p_ln_lo = if has_min_p {
            shaping.min_p.ln() - 1e-3
        } else {
            f32::NEG_INFINITY
        };

        if has_top_p {
            // Because `maximum` is finite and passes `top_k >= 1` and
            // `min_p <= 1.0`, `total >= (1 << 32)` and `1 <= target <= total`.
            // Every token with `mass_from_diff(diff) == 0` (including all
            // `diff < -25.0` and `-inf`) sits strictly after every positive-mass
            // token in descending key order where `before == total >= target`,
            // so it can never survive `top_p < 1.0`. Skipping zero-mass tokens
            // shrinks `order` from `V` (e.g. 248K) to typically ~50-500 entries.
            let mut order: Vec<u64> = Vec::with_capacity(256);
            let mut total = 0u64;
            for (token, &v) in values.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let diff = v - maximum;
                if diff < -25.0 {
                    continue;
                }
                let key = finite_ordered_key(v);
                if key < threshold {
                    continue;
                }
                if has_min_p && (diff < min_p_ln_lo || diff.exp() < shaping.min_p) {
                    continue;
                }
                let mass = mass_from_diff(diff);
                if mass == 0 {
                    continue;
                }
                order.push((u64::from(!key) << 32) | token as u64);
                total += mass;
            }
            let target = top_p_target(shaping.top_p, total);
            order.sort_unstable();
            let mut before = 0u64;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_token = u32::MAX;
            for entry in order {
                if before >= target {
                    break;
                }
                let tok = (entry & 0xffff_ffff) as u32;
                let v = values[tok as usize];
                before += mass_from_diff(v - maximum);
                let score = if noisy { gumbel_score(v, tok, &draw) } else { v };
                if best_token == u32::MAX
                    || score > best_score
                    || (score == best_score && tok < best_token)
                {
                    best_score = score;
                    best_token = tok;
                }
            }
            if best_token == u32::MAX {
                return Err("selection produced no finite token".into());
            }
            return Ok(TokenId(best_token));
        }

        // `!has_top_p && (has_top_k || has_min_p)`: `max_token` always survives
        // `top_k >= 1` and `min_p <= 1.0`. Seed with `max_token` to prune
        // `gumbel_score` via `MAX_GUMBEL_NOISE`.
        if !noisy {
            return Ok(TokenId(max_token));
        }
        let mut best_token = max_token;
        let mut best_score = gumbel_score(maximum, max_token, &draw);
        for (token, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let tok = token as u32;
            if tok == max_token || v + MAX_GUMBEL_NOISE < best_score {
                continue;
            }
            if has_top_k && finite_ordered_key(v) < threshold {
                continue;
            }
            if has_min_p {
                let diff = v - maximum;
                if diff < min_p_ln_lo || diff.exp() < shaping.min_p {
                    continue;
                }
            }
            let score = gumbel_score(v, tok, &draw);
            if score > best_score || (score == best_score && tok < best_token) {
                best_score = score;
                best_token = tok;
            }
        }
        return Ok(TokenId(best_token));
    }

    // 4. Unfiltered Greedy or Categorical selection.
    if !noisy {
        return Ok(TokenId(max_token));
    }
    let mut best_token = max_token;
    let mut best_score = gumbel_score(maximum, max_token, &draw);
    for (token, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let tok = token as u32;
        if tok == max_token || v + MAX_GUMBEL_NOISE < best_score {
            continue;
        }
        let score = gumbel_score(v, tok, &draw);
        if score > best_score || (score == best_score && tok < best_token) {
            best_score = score;
            best_token = tok;
        }
    }
    Ok(TokenId(best_token))
}

/// Execution surface driven by [`ShardedExecutionOwner`]. Implemented on
/// [`ShardedMeshExecutor`] and thin test wrappers simulating executor faults.
pub(crate) trait ShardedExecutorOps {
    fn uses_layer_stages(&self) -> bool {
        false
    }

    // Executors without independent per-row state keep the single-request path.
    fn decode_batch_capacity(&self) -> usize {
        1
    }
    fn mtp_batch_rows(&self) -> usize {
        0
    }
    fn step_mtp_batch(
        &mut self,
        sequences: Vec<MeshSequenceState>,
        _tokens: &[i32],
        _coords: &[[i32; 3]],
        _widths: &[usize],
        _selects: &[&SelectSpec],
    ) -> MeshBatchResult {
        Err((sequences, "independent mesh MTP rows unavailable".into()))
    }
    fn step_decode_batch(
        &mut self,
        sequences: Vec<MeshSequenceState>,
        _tokens: &[i32],
        _coords: &[[i32; 3]],
        _selects: &[&SelectSpec],
        _launch_work: magnitude_executor::LaunchWork,
    ) -> MeshBatchResult {
        Err((sequences, "independent mesh decode rows unavailable".into()))
    }
    fn is_quarantined(&self) -> bool;
    fn hidden(&self) -> u64;
    fn supports_vision(&self) -> bool;
    fn encode_vision(
        &mut self,
        prepared: &magnitude_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String>;
    fn supports_drafter(&self) -> bool;
    fn drafter_domain_id(&self) -> Option<ResourceDomainId>;
    fn mesh_state_occupied_bytes(&self) -> u64;
    fn reclaim_state_pools(&mut self) -> u64;
    fn reclaim_under_pressure(&mut self) -> u64;
    fn reclaim_rank0_under_pressure(&mut self) -> u64 {
        self.reclaim_under_pressure()
    }
    fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation>;
    fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading>;
    fn group_places(&self) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::MIN
    }
    fn group_places_for(&self, _decode_waiting: bool) -> std::num::NonZeroUsize {
        self.group_places()
    }
    fn group_capacity(&self) -> std::num::NonZeroUsize {
        self.group_places()
    }
    fn poll_streamed_banks(
        &mut self,
        _make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
    ) -> magnitude_executor::MemoryStanding {
        magnitude_executor::MemoryStanding::Settled
    }
    fn apply_rank_measures(
        &self,
        _rank: usize,
        _measures: &magnitude_executor::LoadMeasures,
    ) -> Result<(), String> {
        Ok(())
    }
    fn notify_draft_window(&self, _estimated_seconds: f64) {}
    fn notify_draft_tokens(
        &self,
        _request: magnitude_executor::RequestId,
        _tokens: &[magnitude_executor::TokenId],
    ) {
    }
    fn create_sequence(&mut self) -> Result<MeshSequenceState, String>;
    fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String>;
    fn step_drafter_batch(
        &mut self,
        _heads: Vec<magnitude_state::SequenceState>,
        _operations: &[&Operation],
    ) -> Result<Vec<(magnitude_state::SequenceState, magnitude_executor::Outcome)>, String> {
        Err("fused mesh MTP head unavailable".into())
    }
    fn step_drafter(
        &mut self,
        head_seq: magnitude_state::SequenceState,
        operation: &Operation,
    ) -> Result<
        (magnitude_state::SequenceState, magnitude_executor::Outcome),
        (Option<magnitude_state::SequenceState>, String),
    >;
    fn reconcile_head_sequence(
        &self,
        head_seq: magnitude_state::SequenceState,
        target_position: usize,
    ) -> Result<magnitude_state::SequenceState, String>;
    #[allow(clippy::too_many_arguments)]
    fn step_verify_with_conditioning(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        collect_full_logits: bool,
        capture_features: bool,
        launch_work: magnitude_executor::LaunchWork,
    ) -> Result<
        (
            magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            magnitude_executor::MeshVerifyOutput,
        ),
        (MeshSequenceState, String),
    >;
    fn commit_verify(
        &mut self,
        advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, String>;
    fn abort_verify(
        &mut self,
        advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
    ) -> MeshSequenceState;
    fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: magnitude_executor::LaunchWork,
    ) -> Result<
        (MeshSequenceState, magnitude_executor::MeshStepOutput),
        (MeshSequenceState, String),
    >;
}

impl ShardedExecutorOps for ShardedMeshExecutor {
    fn uses_layer_stages(&self) -> bool {
        ShardedMeshExecutor::uses_layer_stages(self)
    }

    fn mtp_batch_rows(&self) -> usize {
        ShardedMeshExecutor::mtp_batch_rows(self)
    }

    fn step_mtp_batch(
        &mut self,
        sequences: Vec<MeshSequenceState>,
        tokens: &[i32],
        coords: &[[i32; 3]],
        widths: &[usize],
        selects: &[&SelectSpec],
    ) -> MeshBatchResult {
        ShardedMeshExecutor::step_selected_batch(self, sequences, tokens, coords, widths, selects, true)
    }

    fn decode_batch_capacity(&self) -> usize {
        ShardedMeshExecutor::decode_batch_capacity(self)
    }

    fn step_decode_batch(
        &mut self,
        sequences: Vec<MeshSequenceState>,
        tokens: &[i32],
        coords: &[[i32; 3]],
        selects: &[&SelectSpec],
        launch_work: magnitude_executor::LaunchWork,
    ) -> MeshBatchResult {
        if !matches!(launch_work, magnitude_executor::LaunchWork::Generation) {
            return Err((sequences, "invalid mesh decode work kind".into()));
        }
        let widths = vec![1; sequences.len()];
        ShardedMeshExecutor::step_selected_batch(
            self, sequences, tokens, coords, &widths, selects, false,
        )
    }

    fn is_quarantined(&self) -> bool {
        ShardedMeshExecutor::is_quarantined(self)
    }

    fn hidden(&self) -> u64 {
        ShardedMeshExecutor::hidden(self)
    }

    fn supports_vision(&self) -> bool {
        ShardedMeshExecutor::supports_vision(self)
    }

    fn encode_vision(
        &mut self,
        prepared: &magnitude_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String> {
        ShardedMeshExecutor::encode_vision(self, prepared)
    }

    fn supports_drafter(&self) -> bool {
        ShardedMeshExecutor::supports_drafter(self)
    }

    fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
        ShardedMeshExecutor::drafter_domain_id(self)
    }

    fn mesh_state_occupied_bytes(&self) -> u64 {
        ShardedMeshExecutor::mesh_state_occupied_bytes(self)
    }
    fn reclaim_state_pools(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_state_pools(self)
    }
    fn reclaim_under_pressure(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_under_pressure(self)
    }
    fn reclaim_rank0_under_pressure(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_rank0_under_pressure(self)
    }

    fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> {
        ShardedMeshExecutor::store_allocations(self)
    }

    fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> {
        ShardedMeshExecutor::observe_memory(self)
    }

    fn group_places(&self) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_places(self)
    }

    fn group_places_for(&self, decode_waiting: bool) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_places_for(self, decode_waiting)
    }

    fn group_capacity(&self) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_capacity(self)
    }

    fn poll_streamed_banks(
        &mut self,
        make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
    ) -> magnitude_executor::MemoryStanding {
        ShardedMeshExecutor::poll_streamed_banks(self, make_wake)
    }

    fn apply_rank_measures(
        &self,
        rank: usize,
        measures: &magnitude_executor::LoadMeasures,
    ) -> Result<(), String> {
        ShardedMeshExecutor::apply_rank_measures(self, rank, measures)
    }

    fn notify_draft_window(&self, estimated_seconds: f64) {
        ShardedMeshExecutor::notify_draft_window(self, estimated_seconds)
    }

    fn notify_draft_tokens(
        &self,
        request: magnitude_executor::RequestId,
        tokens: &[magnitude_executor::TokenId],
    ) {
        ShardedMeshExecutor::notify_draft_tokens(self, request, tokens)
    }

    fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
        ShardedMeshExecutor::create_sequence(self)
    }

    fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
        ShardedMeshExecutor::create_head_sequence(self)
    }

    fn step_drafter(
        &mut self,
        head_seq: magnitude_state::SequenceState,
        operation: &Operation,
    ) -> Result<
        (magnitude_state::SequenceState, magnitude_executor::Outcome),
        (Option<magnitude_state::SequenceState>, String),
    > {
        ShardedMeshExecutor::step_drafter(self, head_seq, operation)
    }

    fn step_drafter_batch(
        &mut self,
        heads: Vec<magnitude_state::SequenceState>,
        operations: &[&Operation],
    ) -> Result<Vec<(magnitude_state::SequenceState, magnitude_executor::Outcome)>, String> {
        ShardedMeshExecutor::step_drafter_batch(self, heads, operations)
    }

    fn reconcile_head_sequence(
        &self,
        head_seq: magnitude_state::SequenceState,
        target_position: usize,
    ) -> Result<magnitude_state::SequenceState, String> {
        ShardedMeshExecutor::reconcile_head_sequence(self, head_seq, target_position)
    }

    fn step_verify_with_conditioning(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        collect_full_logits: bool,
        capture_features: bool,
        launch_work: magnitude_executor::LaunchWork,
    ) -> Result<
        (
            magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            magnitude_executor::MeshVerifyOutput,
        ),
        (MeshSequenceState, String),
    > {
        ShardedMeshExecutor::step_verify_with_conditioning(
            self,
            seq,
            tokens,
            coords,
            conditioning,
            committed,
            acceptable,
            out_rows,
            collect_full_logits,
            capture_features,
            launch_work,
        )
    }

    fn commit_verify(
        &mut self,
        advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, String> {
        ShardedMeshExecutor::commit_verify(self, advance, accepted)
    }

    fn abort_verify(
        &mut self,
        advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
    ) -> MeshSequenceState {
        ShardedMeshExecutor::abort_verify(self, advance)
    }

    fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: magnitude_executor::LaunchWork,
    ) -> Result<
        (MeshSequenceState, magnitude_executor::MeshStepOutput),
        (MeshSequenceState, String),
    > {
        ShardedMeshExecutor::step_tokens_with_work_recoverable(
            self,
            seq,
            tokens,
            coords,
            conditioning,
            collect_full_logits,
            launch_work,
        )
    }
}

/// Thread-confined multi-GPU serving owner implementing [`Driven`] over a
/// [`ShardedMeshExecutor`] (`P >= 2`), supporting interleaved multi-sequence
/// prefill and decode through the ordinary worker protocol.
pub(crate) struct ShardedExecutionOwner<E: ShardedExecutorOps = ShardedMeshExecutor> {
    /// Active requests holding live `MeshSequenceState`s. Declared BEFORE
    /// `executor` so live states drop before `ManuallyDrop<MeshStateStore>`.
    active: VecDeque<Box<ShardedRequest>>,
    /// Retained `MeshCheckpoint` prefix cache. MUST be declared BEFORE
    /// `executor` so Rust drops all checkpoints before `ShardedMeshExecutor`
    /// drops its `ManuallyDrop<MeshStateStore>`.
    prefix_cache: PrefixCache<MeshCheckpoint>,
    head_budget: head_prefix::Budget,
    executor: Option<Box<E>>,
    method: Arc<dyn Method>,
    service: ServiceLimits,
    wakes: Arc<dyn Wakes>,
    next_request_id: u64,
    measurement_room_claim: Option<u64>,
    stopped: Option<UnloadCause>,
    /// Wall-clock time of the last per-rank streamed bank memory poll.
    last_bank_poll: Option<Instant>,
    /// Whether a per-rank streamed bank poll is owed on the next `run()`
    /// (startup, timed `Event::Reread`, OS pressure, or waking from idle).
    bank_poll_owed: bool,
    /// Standing returned by the latest per-rank streamed bank poll.
    bank_standing: magnitude_executor::MemoryStanding,
    /// Per-rank pricing handles for `WorkerCommand::Reprice` on streamed ranks.
    pricings: Vec<Option<crate::execution::LoadPricing>>,
    /// EMA of rank-0 head/drafter round duration (seconds) so streamed banks
    /// across all ranks open idle `DraftWindow` carryover during drafting.
    mean_head_round_s: Option<f64>,
    // Read the opt-in once when the worker is built. A rejected launch falls
    // back to the normal round in the same run, without delaying the queue.
    batch_decode: bool,
    batch_mtp: bool,
    dynamic_depth: bool,
    fair_depth: bool,
    five_rows: mesh_depth::FiveRows,
    confident_k3: Option<mesh_depth::K3Stats>,
    fused_head: bool,
    fused_head_launches: u64,
    fused_head_slots: u64,
    fused_head_elapsed: Duration,
    fused_head_retries: u64,
    batch_launches: u64,
    batch_backoff: usize,
}

fn sharded_request_timings(req: &ShardedRequest) -> RequestTimings {
    let now = Instant::now();
    let prompt_ns = req
        .first_token_at
        .unwrap_or(now)
        .saturating_duration_since(req.started_at)
        .as_nanos() as u64;
    let predicted_ns = req
        .first_token_at
        .map(|t| now.saturating_duration_since(t).as_nanos() as u64)
        .unwrap_or(0);
    RequestTimings {
        prompt_ns,
        predicted_ns,
    }
}

impl<E: ShardedExecutorOps> ShardedExecutionOwner<E> {
    pub fn new(
        executor: Box<E>,
        method: Arc<dyn Method>,
        service: ServiceLimits,
        wakes: Arc<dyn Wakes>,
        target_kv_budget_bytes: u64,
        retention_entries: usize,
    ) -> Self {
        Self {
            active: VecDeque::new(),
            prefix_cache: PrefixCache::new(PrefixCacheCapacity {
                max_entries: retention_entries,
                workload_state_bytes: target_kv_budget_bytes,
            }),
            head_budget: head_prefix::Budget::default(),
            executor: Some(executor),
            method,
            service,
            wakes,
            next_request_id: 1,
            measurement_room_claim: None,
            stopped: None,
            last_bank_poll: None,
            bank_poll_owed: true,
            bank_standing: magnitude_executor::MemoryStanding::Settled,
            pricings: Vec::new(),
            mean_head_round_s: None,
            batch_decode: std::env::var("MAGNITUDE_MESH_BATCH").as_deref() == Ok("1"),
            batch_mtp: std::env::var("MAGNITUDE_MESH_MTP").as_deref() == Ok("1"),
            dynamic_depth: std::env::var("MAGNITUDE_MESH_DYNAMIC_DEPTH").as_deref() == Ok("1"),
            fair_depth: std::env::var("MAGNITUDE_MESH_FAIR_DEPTH").as_deref() == Ok("1"),
            five_rows: mesh_depth::FiveRows::new(std::env::var("MAGNITUDE_MESH_FIVE_ROWS").ok().as_deref()),
            confident_k3: None,
            fused_head: std::env::var("MAGNITUDE_MESH_FUSED_HEAD").as_deref() == Ok("1"),
            fused_head_launches: 0,
            fused_head_slots: 0,
            fused_head_elapsed: Duration::ZERO,
            fused_head_retries: 0,
            batch_launches: 0,
            batch_backoff: 0,
        }
    }

    /// Only the loader knows that the *actual* fixed budget is 3/3.
    /// The method's reported proposal limit alone is just a capacity.
    pub(super) fn with_confident_k3(mut self, fixed_k3_active: bool) -> Self {
        let enabled = fixed_k3_active
            && std::env::var("MAGNITUDE_MESH_CONFIDENT_K3").as_deref() == Ok("1")
            && self.batch_mtp && self.fused_head && !self.five_rows.adaptive()
            && self.method.capability() == (magnitude_generation::MethodChoice::Mtp { proposals: 3 })
            && self.method.proposals() == 3 && self.method.max_verify_proposals() == 3
            && !self.method.is_adaptive_draft() && !self.method.decodes_two_rows()
            && self.executor.as_deref().is_some_and(|e| e.uses_layer_stages() && e.supports_drafter());
        self.confident_k3 = enabled.then(|| {
            let mut stats = mesh_depth::K3Stats::new(
                std::env::var("MAGNITUDE_MESH_K3_WIDE").as_deref() == Ok("1"),
                std::env::var("MAGNITUDE_MESH_K3_BALANCE").as_deref() == Ok("1"),
            );
            stats.zero = std::env::var("MAGNITUDE_MESH_K3_ZERO").as_deref() == Ok("1");
            stats.enable_comparison(
                &self.five_rows,
                std::env::var("MAGNITUDE_MESH_K3_ADAPT").as_deref() == Ok("1"),
                std::env::var("MAGNITUDE_MESH_PACKED_16").as_deref() == Ok("1"),
            );
            stats
        });
        self
    }

    /// Attach per-rank [`crate::execution::LoadPricing`] handles so
    /// `WorkerCommand::Reprice` refreshes streamed expert banks when new
    /// hardware measurements are stored.
    pub(crate) fn with_pricings(
        mut self,
        pricings: Vec<Option<crate::execution::LoadPricing>>,
    ) -> Self {
        self.pricings = pricings;
        self
    }

    /// Convert the latest per-rank streamed-bank [`MemoryStanding`] into the
    /// worker's timed [`Reread`] schedule (matching single-GPU `Owner::observe_memory`).
    fn bank_reread(&self) -> Reread {
        const ACTIVE_COST: std::time::Duration = std::time::Duration::from_millis(50);
        const ACTIVE_CEILING: std::time::Duration = std::time::Duration::from_millis(250);
        const OPPORTUNITY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
        match self.bank_standing {
            magnitude_executor::MemoryStanding::Active => Reread::Stands {
                cost: ACTIVE_COST,
                changed: true,
                ceiling: Some(ACTIVE_CEILING),
            },
            magnitude_executor::MemoryStanding::Opportunity => Reread::Stands {
                cost: OPPORTUNITY_INTERVAL,
                changed: false,
                ceiling: Some(OPPORTUNITY_INTERVAL),
            },
            magnitude_executor::MemoryStanding::Settled => Reread::Settled,
        }
    }

    /// Poll live per-rank device & shared `HostRam` memory and follow each
    /// rank's derived shrink/growth target when owed or on the standing-matched
    /// polling interval (`Active`: 250 ms, `Opportunity`: 2 s, `Settled`: only
    /// on startup or explicit `Event::Reread` / `Event::MemoryPressure`).
    fn maybe_poll_streamed_banks(&mut self) {
        const ACTIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
        const OPPORTUNITY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
        let due = self.bank_poll_owed
            || match self.bank_standing {
                magnitude_executor::MemoryStanding::Active => self
                    .last_bank_poll
                    .is_none_or(|at| at.elapsed() >= ACTIVE_INTERVAL),
                magnitude_executor::MemoryStanding::Opportunity => self
                    .last_bank_poll
                    .is_none_or(|at| at.elapsed() >= OPPORTUNITY_INTERVAL),
                magnitude_executor::MemoryStanding::Settled => self.last_bank_poll.is_none(),
            };
        if !due {
            return;
        }
        let wakes = Arc::clone(&self.wakes);
        if let Some(executor) = self.executor.as_mut() {
            self.bank_standing = executor.poll_streamed_banks(&|| wakes.completion());
        }
        self.last_bank_poll = Some(Instant::now());
        self.bank_poll_owed = false;
    }

    fn held_entries_with(
        prefix_cache: &PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        current: Option<&ShardedRequest>,
    ) -> BTreeSet<u64> {
        active
            .iter()
            .map(Box::as_ref)
            .chain(current)
            .filter(|req| req.retain)
            .flat_map(|req| {
                // A fused head retry can own this or another lane's
                // Generation. Its retained claims remain protected.
                match (&req.generation, &req.seq) {
                    (Some(g), Some(_)) => prefix_cache.held(
                        req.source, PrefixPath::of(g), g.resident_position(),
                    ).collect::<Vec<_>>(),
                    _ => req.source.into_iter().chain(req.last_head_checkpoint.get()).collect(),
                }
            })
            .collect()
    }

    fn current_holds(&self, req: &ShardedRequest) -> BTreeSet<u64> {
        if !req.retain {
            BTreeSet::new()
        } else if req.head_seq.is_some() {
            // Avoid scanning long cached keys for every 16-row prompt step.
            req.source.into_iter().chain(req.last_head_checkpoint.get()).collect()
        } else {
            self.prefix_cache.held(req.source, PrefixPath::of(req.generation()),
                req.generation().resident_position()).collect()
        }
    }

    fn retain_request_checkpoint(&mut self, req: &ShardedRequest, point: CachePoint) {
        if !req.retain {
            return;
        }
        let Some(seq) = req.seq.as_ref() else {
            return;
        };
        let Some(executor) = self.executor.as_mut() else {
            return;
        };
        let active = &self.active;
        let evicted = if executor.supports_drafter() {
            if !head_prefix::enabled() { return; }
            match head_prefix::retain(
                &mut self.prefix_cache, &self.head_budget, req, point,
                |cache| Self::held_entries_with(cache, active, Some(req)),
                || executor.mesh_state_occupied_bytes(),
            ) {
                Ok(n) => n,
                Err(err) => {
                    tracing::warn!(action = "skip", request = req.id.0, error = %err, "mesh-head-prefix");
                    0
                }
            }
        } else {
            let occupied = || executor.mesh_state_occupied_bytes();
            retain_sharded_checkpoint(
                &mut self.prefix_cache,
                req.generation(),
                seq,
                point,
                |cache| Self::held_entries_with(cache, active, Some(req)),
                occupied,
            )
            .unwrap_or(0)
        };
        if evicted > 0 {
            executor.reclaim_state_pools();
        }
    }

    fn flush_all_pending(&mut self) {
        let count = self.active.len();
        for _ in 0..count {
            let Some(mut req) = self.active.pop_front() else {
                break;
            };
            if !req.output.is_empty() {
                match req.output.flush(&mut req.sender) {
                    FlushOutcome::Closed => {
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                        continue;
                    }
                    FlushOutcome::Full | FlushOutcome::Drained => {}
                }
            }
            if let Some((finish, timings)) = req.output.take_ready_finish() {
                let generation = req.generation.as_ref().expect("ready to finish");
                req.sender.complete(
                    finish,
                    generation.detailed_usage(),
                    generation.method_identity().to_owned(),
                    timings,
                );
                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                continue;
            }
            self.active.push_back(req);
        }
    }

    fn has_runnable_request(&self) -> bool {
        self.active
            .iter()
            .any(|r| r.output.is_empty() && !r.output.has_pending_finish())
    }

    fn is_executor_quarantined(&self) -> bool {
        self.executor.as_deref().is_some_and(E::is_quarantined)
    }

    /// Permanently stop the sharded owner after executor quarantine, settling
    /// the failed request and every other active request with `DeviceError::Lost`.
    fn quarantine_unload(
        &mut self,
        failed_req: Option<Box<ShardedRequest>>,
        reason: String,
    ) -> UnloadCause {
        let cause = UnloadCause::DeviceLost {
            reason: reason.clone(),
        };
        let req_err = RequestError::Device(magnitude_executor::DeviceError::Lost(reason));
        self.measurement_room_claim = None;
        if let Some(mut req) = failed_req {
            req.sender.fail(req_err.clone());
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        }
        while let Some(mut req) = self.active.pop_front() {
            req.sender.fail(req_err.clone());
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        }
        self.prefix_cache.evict_all();
        // Drop the sharded executor handle AFTER every active sequence state
        // and prefix cache checkpoint is gone so `ManuallyDrop<MeshStateStore>`
        // releases cleanly without live state references.
        drop(self.executor.take());
        self.stopped = Some(cause.clone());
        self.wakes.completion().complete();
        settle_durable_effects();
        cause
    }

    /// Fail `req` unless the executor is quarantined, in which case escalate to
    /// terminal worker unload so every outstanding request is settled and new
    /// admission stays closed.
    fn fail_active_request(
        &mut self,
        mut req: Box<ShardedRequest>,
        err: String,
    ) -> Result<Reread, UnloadCause> {
        if self.is_executor_quarantined() {
            return Err(self.quarantine_unload(Some(req), err));
        }
        req.sender.fail(classify_sharded_request_error(err));
        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        if self.active.is_empty() && self.prefix_cache.len() == 0 {
            if let Some(executor) = self.executor.as_mut() {
                executor.reclaim_state_pools();
            }
        }
        if self.has_runnable_request() {
            self.wakes.completion().complete();
            return Ok(Reread::Settled);
        }
        self.maybe_poll_streamed_banks();
        Ok(self.bank_reread())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_sharded_verify_step(
        executor: &mut E,
        prefix_cache: &mut PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        req_id: RequestId,
        started: StartedRound,
        seq: MeshSequenceState,
        tokens_i32: &[i32],
        row_coords: &[[i32; 3]],
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed_rows: usize,
        acceptable_rows: usize,
        out_rows: usize,
        needs_selection: bool,
        needs_logits: bool,
        capture_features: bool,
        selects: &[SelectSpec],
        launch_work: magnitude_executor::LaunchWork,
        req_held_ids: &BTreeSet<u64>,
    ) -> Result<(MeshSequenceState, Generation, MethodEffects), (Generation, String)> {
        let verify_res = {
            let mut cur_seq = seq;
            let mut pressure_reclaims = 0usize;
            loop {
                match executor.step_verify_with_conditioning(
                    cur_seq,
                    tokens_i32,
                    Some(row_coords),
                    conditioning,
                    committed_rows,
                    acceptable_rows,
                    out_rows,
                    needs_logits,
                    capture_features,
                    launch_work,
                ) {
                    Ok(ok) => break Ok(ok),
                    Err((seq_back, err)) => {
                        if !executor.is_quarantined()
                            && is_sharded_state_pressure_error(&err)
                            && try_relieve_sharded_pressure(
                                executor,
                                prefix_cache,
                                active,
                                req_held_ids,
                                false,
                                &mut pressure_reclaims,
                            )
                        {
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let (advance, verify_out) = match verify_res {
            Ok(ok) => ok,
            Err((seq_back, err)) => {
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let samples_res: Result<Vec<TokenId>, String> = if needs_selection {
            selects
                .iter()
                .enumerate()
                .map(|(i, spec)| {
                    let row_idx = if out_rows == 1 { 0 } else { i };
                    if let Some(logits_rows) = verify_out.full_logits.as_deref() {
                        select_token_from_spec(&logits_rows[row_idx], spec)
                    } else {
                        Ok(TokenId(verify_out.argmax_tokens[row_idx]))
                    }
                })
                .collect()
        } else {
            Ok(Vec::new())
        };
        let samples = match samples_res {
            Ok(s) => s,
            Err(err) => {
                let seq_back = executor.abort_verify(advance);
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let (feature_ref, boundary_ref) = match verify_out.features.as_ref() {
            Some(feats) => {
                let domain = executor.drafter_domain_id().unwrap_or_else(|| {
                    ResourceDomainId::new("sharded-rank-0").expect("valid domain id")
                });
                match sharded_feature_ref(domain, feats) {
                    Ok((r, boundary)) => (Some(r), Some(boundary)),
                    Err(err) => {
                        let seq_back = executor.abort_verify(advance);
                        drop(seq_back);
                        return Err((started.abandon(), err.to_string()));
                    }
                }
            }
            None => (None, None),
        };
        let mut reader = HostFeatureReader::new(verify_out.features.as_ref(), boundary_ref);
        let transition = match started.prepare_round_transition(
            req_id,
            &samples,
            Vec::new(),
            feature_ref,
            &mut reader,
        ) {
            Ok(t) => t,
            Err(err) => {
                let seq_back = executor.abort_verify(advance);
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };
        let accepted_rows = transition.decision().accepted_rows;
        let seq_after = match executor.commit_verify(advance, accepted_rows) {
            Ok(s) => s,
            Err(err) => return Err((started.abandon(), err)),
        };
        let (generation, effects) = started.commit(transition);
        Ok((seq_after, generation, effects))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_sharded_plain_step(
        executor: &mut E,
        prefix_cache: &mut PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        req_id: RequestId,
        started: StartedRound,
        seq: MeshSequenceState,
        tokens_i32: &[i32],
        row_coords: &[[i32; 3]],
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        needs_selection: bool,
        needs_logits: bool,
        select_spec: Option<&SelectSpec>,
        launch_work: magnitude_executor::LaunchWork,
        req_held_ids: &BTreeSet<u64>,
    ) -> Result<(MeshSequenceState, Generation, MethodEffects), (Generation, String)> {
        let step_res = {
            let mut cur_seq = seq;
            let mut pressure_reclaims = 0usize;
            loop {
                match executor.step_tokens_with_work_recoverable(
                    cur_seq,
                    tokens_i32,
                    Some(row_coords),
                    conditioning,
                    needs_logits,
                    launch_work,
                ) {
                    Ok(ok) => break Ok(ok),
                    Err((seq_back, err)) => {
                        if !executor.is_quarantined()
                            && is_sharded_state_pressure_error(&err)
                            && try_relieve_sharded_pressure(
                                executor,
                                prefix_cache,
                                active,
                                req_held_ids,
                                false,
                                &mut pressure_reclaims,
                            )
                        {
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let (seq_after, step_out) = match step_res {
            Ok(ok) => ok,
            Err((seq_back, err)) => {
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let samples = if needs_selection {
            let chosen = if let (Some(logits), Some(spec)) =
                (step_out.full_logits, select_spec)
            {
                match select_token_from_spec_owned(logits, spec) {
                    Ok(tok) => tok,
                    Err(err) => return Err((started.abandon(), err)),
                }
            } else {
                TokenId(step_out.argmax_token)
            };
            vec![chosen]
        } else {
            Vec::new()
        };

        let mut reader = HostFeatureReader::empty();
        let transition = match started.prepare_round_transition(
            req_id,
            &samples,
            Vec::new(),
            None,
            &mut reader,
        ) {
            Ok(t) => t,
            Err(err) => return Err((started.abandon(), err)),
        };
        let (generation, effects) = started.commit(transition);
        Ok((seq_after, generation, effects))
    }

    /// The oldest runnable request always gets its turn. Never wait to fill
    /// the batch. A skipped prefill or unbatchable decode keeps its queue
    /// position while all rows that made progress rotate to the back.
    fn plan_mesh_decode(&self, first: usize, capacity: usize) -> Vec<usize> {
        if capacity < 2 || !self.active[first].can_batch_decode() {
            return Vec::new();
        }
        self.active
            .iter()
            .enumerate()
            .skip(first)
            .filter_map(|(i, req)| req.can_batch_decode().then_some(i))
            .take(capacity.min(5))
            .collect()
    }

    fn prepare_mesh_transitions(
        active: &VecDeque<Box<ShardedRequest>>,
        lanes: &[DecodeLane],
        mut output: magnitude_executor::MeshVerifyOutput,
        domain: Option<ResourceDomainId>,
    ) -> Result<Vec<PreparedGenerationTransition>, String> {
        let total: usize = lanes.iter().map(DecodeLane::width).sum();
        if output.argmax_tokens.len() != total
            || output.full_logits.as_ref().is_some_and(|rows| rows.len() != total)
            || output.features.as_ref().is_some_and(|rows| rows.rows() != total)
        {
            return Err("mesh target returned an inconsistent number of logit or feature rows".into());
        }
        let mut transitions = Vec::with_capacity(lanes.len());
        let mut offset = 0;
        for lane in lanes {
            let forward = lane.round.round_forward();
            let mut samples = Vec::with_capacity(lane.width());
            for (within, spec) in forward.selects.iter().enumerate() {
                let row = offset + within;
                let winner = output.argmax_tokens[row];
                let token = if spec.is_raw_greedy() {
                    TokenId(winner)
                } else {
                    let logits = output.full_logits.as_mut().ok_or("missing mesh decode logits")?;
                    if logits[row].is_empty() && spec.accepts_mesh_winner(winner) {
                        TokenId(winner)
                    } else {
                        select_token_from_spec_owned(std::mem::take(&mut logits[row]), spec)?
                    }
                };
                samples.push(token);
            }
            // Each MTP head reads only its own target rows. The boundary must
            // point to this lane's last row, never the end of the global batch.
            let (features, reference, boundary) = if forward.demand.computes_features() {
                let rows = output.features.as_ref().ok_or("missing mesh MTP features")?
                    .slice(offset, lane.width()).map_err(|e| e.to_string())?;
                let device = domain.clone().unwrap_or_else(|| {
                    ResourceDomainId::new("sharded-rank-0").expect("valid domain id")
                });
                let (reference, boundary) = sharded_feature_ref(device, &rows)
                    .map_err(|e| e.to_string())?;
                (Some(rows), Some(reference), Some(boundary))
            } else {
                (None, None, None)
            };
            let mut reader = HostFeatureReader::new(features.as_ref(), boundary);
            let transition = lane.round.prepare_round_transition(
                active[lane.index].id,
                &samples,
                Vec::new(),
                reference,
                &mut reader,
            )?;
            if !(1..=lane.width()).contains(&transition.decision().accepted_rows) {
                return Err("mesh target accepted outside its lane's tentative rows".into());
            }
            offset += lane.width();
            transitions.push(transition);
        }
        Ok(transitions)
    }

    /// Keep the original requests in the queue until every physical advance
    /// has committed. Frozen checkpoints protect against a partial commit
    /// without making the common path relocate live sibling KV tails.
    #[inline(never)]
    fn execute_mesh_decode(
        &mut self,
        lanes: &[DecodeLane],
        mtp: bool,
    ) -> Result<Vec<PreparedGenerationTransition>, String> {
        let executor = self.executor.as_deref_mut().ok_or("mesh executor closed")?;
        let mut sequences = Vec::with_capacity(lanes.len());
        let mut checkpoints = Vec::with_capacity(lanes.len());
        let widths: Vec<_> = lanes.iter().map(DecodeLane::width).collect();
        let total: usize = widths.iter().sum();
        let mut tokens = Vec::with_capacity(total);
        let mut coords = Vec::with_capacity(total);
        for lane in lanes {
            let seq = self.active[lane.index].seq.take().expect("active decode sequence");
            checkpoints.push(seq.checkpoint());
            sequences.push(seq);
            tokens.extend(lane.round.round_forward().tokens.iter().map(|t| t.0 as i32));
            coords.extend_from_slice(&lane.coords);
        }
        let selects: Vec<_> = lanes.iter()
            .flat_map(|lane| lane.round.round_forward().selects.iter())
            .collect();
        let result = if mtp {
            executor.step_mtp_batch(sequences, &tokens, &coords, &widths, &selects)
        } else {
            executor.step_decode_batch(
                sequences, &tokens, &coords, &selects, magnitude_executor::LaunchWork::Generation,
            )
        };
        let (advances, output) = match result {
            Ok(ok) => ok,
            Err((sequences, err)) => {
                // Never zip a short or reordered result into the live queue.
                if sequences.len() == lanes.len()
                    && sequences.iter().zip(&checkpoints).zip(lanes).all(|((seq, original), lane)| {
                        seq.position() == original.position() && seq.request_id() == lane.sequence_id
                    })
                {
                    for (lane, seq) in lanes.iter().zip(sequences) {
                        self.active[lane.index].seq = Some(seq);
                    }
                } else {
                    drop(sequences);
                    for (lane, original) in lanes.iter().zip(&checkpoints) {
                        self.active[lane.index].seq = Some(original.fork());
                    }
                }
                return Err(err);
            }
        };
        if advances.len() != lanes.len() {
            for advance in advances {
                drop(executor.abort_verify(advance));
            }
            for (lane, original) in lanes.iter().zip(&checkpoints) {
                self.active[lane.index].seq = Some(original.fork());
            }
            return Err("mesh decode returned an inconsistent number of advances".into());
        }
        let domain = if mtp { executor.drafter_domain_id() } else { None };
        let transitions = match Self::prepare_mesh_transitions(&self.active, lanes, output, domain) {
            Ok(transitions) => transitions,
            Err(err) => {
                for (lane, advance) in lanes.iter().zip(advances) {
                    self.active[lane.index].seq = Some(executor.abort_verify(advance));
                }
                return Err(err);
            }
        };
        let mut pending = advances.into_iter();
        for (i, lane) in lanes.iter().enumerate() {
            let advance = pending.next().expect("checked one advance per lane");
            let accepted = transitions[i].decision().accepted_rows;
            match executor.commit_verify(advance, accepted) {
                Ok(seq) if seq.position() == checkpoints[i].position() + accepted
                    && seq.request_id() == lane.sequence_id => {
                    self.active[lane.index].seq = Some(seq);
                }
                failed => {
                    for (remaining, advance) in lanes[i + 1..].iter().zip(pending) {
                        self.active[remaining.index].seq = Some(executor.abort_verify(advance));
                    }
                    for (prior, original) in lanes[..=i].iter().zip(&checkpoints) {
                        self.active[prior.index].seq = Some(original.fork());
                    }
                    return Err(failed.err().unwrap_or_else(|| "mesh decode row identity or position mismatch".into()));
                }
            }
        }
        Ok(transitions)
    }

    /// A frozen checkpoint keeps the original rows but does not compete for
    /// the live sequence's partially filled page. Two live forks would block
    /// each other's tails. Restore only after all tentative states have died.
    #[inline(never)]
    fn commit_mesh_heads(
        &mut self,
        work: &[(usize, Vec<Operation>)],
        group: &[(usize, usize)], // (work index, controller-granted K)
        mut wave: Option<&mut K3Wave>,
    ) -> Result<(), String> {
        let executor = self.executor.as_deref_mut().ok_or("mesh executor closed")?;
        let ops: Vec<_> = group.iter().map(|&(i, _)| &work[i].1[0]).collect();
        let started = Instant::now();
        let mut heads = Vec::with_capacity(group.len());
        let mut originals = Vec::with_capacity(group.len());
        for &(i, _) in group {
            let head = self.active[work[i].0].head_seq.take().expect("eligible MTP head");
            originals.push((head.checkpoint(), head.expected_end()));
            heads.push(head);
        }
        if let Some(seconds) = self.mean_head_round_s.filter(|&s| s > 0.0) {
            executor.notify_draft_window(seconds);
        }
        let result = (|| -> Result<(), String> {
            let results = executor.step_drafter_batch(heads, &ops)?;
            if results.len() != group.len() || executor.is_quarantined() {
                return Err("invalid MTP head completion".into());
            }
            // No generation may publish its result until every member has a
            // valid transition. The rest of the commit is infallible.
            let mut transitions = Vec::with_capacity(group.len());
            for (slot, (head, outcome)) in results.iter().enumerate() {
                let (i, width) = group[slot];
                let req = &self.active[work[i].0];
                let (original, _) = &originals[slot];
                let op = ops[slot];
                if !head.belongs_to(original.store())
                    || original.position().checked_add(op.committed_rows()) != Some(head.position())
                    || !matches!(outcome, magnitude_executor::Outcome::Head { proposals, .. }
                        if proposals.len() == width)
                {
                    return Err("MTP head result store, position or width mismatch".into());
                }
                let transition = req.generation().prepare_method_transition(op, outcome)?;
                if transition.request() != req.id || transition.decision().accepted_rows != op.committed_rows() {
                    return Err("MTP head request or commit mismatch".into());
                }
                transitions.push(transition);
            }
            for ((&(i, _), (head, outcome)), transition) in group.iter().zip(results).zip(transitions) {
                let req = &mut self.active[work[i].0];
                req.generation.as_mut().expect("live MTP generation").commit_method_transition(transition);
                req.head_seq = Some(head);
                if let Some(wave) = wave.as_deref_mut() {
                    wave.capture(i, req.id, &outcome);
                    // Only the complete admitted 5 x K3 transaction has a
                    // wave. Split/serial retries never defer their hints.
                    if K3Wave::routes_enabled() {
                        wave.deferred_routes = true;
                        continue;
                    }
                }
                notify_head_tokens(executor, req.id, &outcome);
            }
            Ok(())
        })();
        if let Err(err) = result {
            for (&(i, _), (original, expected_end)) in group.iter().zip(originals) {
                let mut restored = original.fork();
                restored.anticipate(expected_end).expect("original head context unchanged");
                self.active[work[i].0].head_seq = Some(restored);
            }
            self.fused_head_retries += 1;
            if self.fused_head_retries.is_power_of_two() {
                tracing::warn!(slots = group.len(), retries = self.fused_head_retries, error = %err,
                    "mesh MTP head group rolled back");
            }
            return Err(err);
        }
        let elapsed = started.elapsed();
        self.mean_head_round_s = Some(self.mean_head_round_s
            .map_or(elapsed.as_secs_f64(), |prev| 0.75 * prev + 0.25 * elapsed.as_secs_f64()));
        self.fused_head_launches += 1;
        self.fused_head_slots += group.len() as u64;
        self.fused_head_elapsed += elapsed;
        if self.fused_head_launches <= 3 || self.fused_head_launches % 64 == 0 {
            let widths: Vec<_> = group.iter().map(|&(_, k)| k).collect();
            tracing::info!(slots = group.len(), widths = ?widths, launches = self.fused_head_launches,
                total_slots = self.fused_head_slots, retries = self.fused_head_retries,
                head_ms = elapsed.as_secs_f64() * 1e3,
                total_head_ms = self.fused_head_elapsed.as_secs_f64() * 1e3,
                "mesh MTP head batch committed");
        }
        Ok(())
    }

    /// Prefer one padded graph. Only an admission refusal can split a group,
    /// first by K and then by lane count for plans with fewer head slots.
    /// Every successful subgroup clears its own work immediately. Singleton
    /// and recoverably failed groups retain their operations for serial retry.
    fn dispatch_mesh_heads(
        &mut self,
        work: &mut [(usize, Vec<Operation>)],
        group: &[(usize, usize)],
        wave: Option<&mut K3Wave>,
    ) -> Result<(), (usize, String)> {
        if group.len() < 2 {
            return Ok(());
        }
        match self.commit_mesh_heads(work, group, wave) {
            Ok(()) => {
                for &(i, _) in group {
                    work[i].1.clear();
                }
            }
            Err(err) if self.is_executor_quarantined() => return Err((work[group[0].0].0, err)),
            Err(err) if group.len() > 2 && err.starts_with("MTP head class not admitted") => {
                let widths: BTreeSet<_> = group.iter().map(|&(_, k)| k).collect();
                if widths.len() > 1 {
                    for k in widths {
                        let bucket: Vec<_> = group.iter().copied().filter(|&(_, n)| n == k).collect();
                        self.dispatch_mesh_heads(work, &bucket, None)?;
                    }
                } else {
                    let (left, right) = group.split_at(group.len().div_ceil(2));
                    self.dispatch_mesh_heads(work, left, None)?;
                    self.dispatch_mesh_heads(work, right, None)?;
                }
            }
            Err(_) => {}
        }
        Ok(())
    }

    /// Preserve the original single-lane pressure handling and bank hints
    /// both for ungroupable operations and for a rejected group.
    fn run_mesh_single_head(&mut self, index: usize, operations: Vec<Operation>) -> Result<(), String> {
        let executor = self.executor.as_deref_mut().ok_or("mesh executor closed")?;
        if let Some(seconds) = self.mean_head_round_s.filter(|&s| s > 0.0) {
            executor.notify_draft_window(seconds);
        }
        let started = Instant::now();
        let req = &mut self.active[index];
        let id = req.id;
        let mut generation = req.generation.take().expect("open MTP method");
        let mut head = req.head_seq.take();
        let result = run_sharded_head_operations(
            executor, &mut self.prefix_cache, &self.active, &BTreeSet::new(),
            id, &mut head, &mut generation, operations,
        );
        self.active[index].head_seq = head;
        self.active[index].generation = Some(generation);
        result?;
        let elapsed = started.elapsed().as_secs_f64();
        self.mean_head_round_s = Some(self.mean_head_round_s
            .map_or(elapsed, |prev| 0.75 * prev + 0.25 * elapsed));
        Ok(())
    }

    /// Consume exactly one controller decision per lane. Preserve targets that
    /// already need no draft. Drain every open Method before returning, even
    /// when another lane has failed and will be retired by the caller.
    #[inline(never)]
    fn prepare_mesh_head_wave(
        &mut self,
        indices: &[usize],
        grants: &[usize],
        wave: Option<&mut K3Wave>,
    ) -> Result<HashMap<usize, StartedRound>, Vec<(usize, String)>> {
        let mut targets = HashMap::with_capacity(indices.len());
        let mut work = Vec::with_capacity(indices.len());
        let mut eligible = Vec::with_capacity(indices.len());
        let mut errors = Vec::new();
        for (&index, &allowance) in indices.iter().zip(grants) {
            let req = &mut self.active[index];
            let generation = req.generation.take().expect("live MTP generation");
            // The first decision requests a complete K3 head. Its original
            // operation, outcome and committed entry rows stay intact.
            let allowance = if wave.is_some() { 4 } else { allowance };
            match generation.start_round(req.id, allowance, FrontGrant::Plain) {
                Ok(RoundStart::Target(round)) => {
                    targets.insert(index, round);
                }
                Ok(RoundStart::Method(generation, ops)) => {
                    req.generation = Some(generation);
                    if let Some(k) = req.head_seq.as_ref()
                        .and_then(|seq| mesh_head_width(req.id, seq.position(), &ops))
                    {
                        eligible.push((work.len(), k));
                    }
                    work.push((index, ops));
                }
                Err((generation, err)) => {
                    req.generation = Some(generation);
                    errors.push((index, err));
                    break;
                }
            }
        }
        let wave = wave.filter(|_| targets.is_empty() && eligible.len() == 5
            && eligible.iter().all(|&(_, k)| k == 3));
        if let Err(error) = self.dispatch_mesh_heads(&mut work, &eligible, wave) {
            errors.push(error);
        }
        for (index, operations) in work {
            if self.is_executor_quarantined() {
                break;
            }
            if operations.is_empty() {
                continue;
            }
            if let Err(err) = self.run_mesh_single_head(index, operations) {
                errors.push((index, err));
            }
        }
        if errors.is_empty() {
            Ok(targets)
        } else {
            for (index, round) in targets {
                self.active[index].generation = Some(round.abandon());
            }
            Err(errors)
        }
    }

    /// Hold a started target for joint verification. A fused wave has already
    /// consumed the first of the two bounded controller decisions.
    #[inline(never)]
    fn start_mesh_mtp_lane(
        &mut self,
        index: usize,
        row_budget: usize,
        mut prepared: Option<StartedRound>,
    ) -> Result<Option<DecodeLane>, String> {
        let req = &self.active[index];
        let id = req.id;
        let Some(seq) = req.seq.as_ref() else {
            if let Some(round) = prepared {
                self.active[index].generation = Some(round.abandon());
            }
            return Err("missing MTP target sequence".into());
        };
        let pos = seq.position();
        let sequence_id = seq.request_id();
        // Clamp before proposing. Trimming a started verification would
        // invalidate the drafter's acceptance accounting and grammar state.
        let allowance = if self.fused_head {
            // Already clamped by mesh_mtp_budgets before starting the wave.
            row_budget
        } else {
            row_budget.min(self.service.decode_tokens)
                .min(1 + req.generation().method_choice().proposals())
        };
        // A one-row lane must already own a checked, selecting target.
        // A fresh controller decision still requires an anchor and K1.
        if allowance < 2 && !(allowance == 1 && self.fused_head
            && self.confident_k3.as_ref().is_some_and(|stats| stats.zero)
            && prepared.as_ref().is_some_and(K3Wave::valid_anchor))
        {
            if let Some(round) = prepared {
                self.active[index].generation = Some(round.abandon());
            }
            return Ok(None);
        }
        // The normal path is one head call followed by one target round.
        // Bound deferred head priming here so other requests keep their turns.
        let attempts = if self.fused_head { 1 } else { 2 };
        for _ in 0..attempts {
            let start = if let Some(round) = prepared.take() {
                Ok(RoundStart::Target(round))
            } else {
                let generation = self.active[index].generation.take().expect("live MTP generation");
                generation.start_round(id, allowance, FrontGrant::Plain)
            };
            match start {
                Ok(RoundStart::Method(generation, operations)) => {
                    self.active[index].generation = Some(generation);
                    self.run_mesh_single_head(index, operations)?;
                }
                Ok(RoundStart::Target(round)) => {
                    let forward = round.round_forward();
                    let width = forward.tokens.len();
                    let eligible = matches!(
                        forward.kind,
                        magnitude_executor::WorkKind::Decode | magnitude_executor::WorkKind::Verify
                    ) && (1..=allowance).contains(&width)
                        && forward.committed == 1
                        && forward.selects.len() == width
                        && forward.prime.is_none()
                        && forward.front.is_empty()
                        && forward.chain.is_none();
                    if !eligible {
                        self.active[index].generation = Some(round.abandon());
                        return Ok(None);
                    }
                    let coords = match coordinates_for(&self.active[index].input, pos, width) {
                        Ok(coords) => coords,
                        Err(err) => {
                            self.active[index].generation = Some(round.abandon());
                            return Err(err);
                        }
                    };
                    return Ok(Some(DecodeLane { index, sequence_id, allowance, round, coords }));
                }
                Err((generation, err)) => {
                    self.active[index].generation = Some(generation);
                    return Err(err);
                }
            }
        }
        Ok(None)
    }

    #[inline(never)]
    fn try_mesh_decode(&mut self, first: usize) -> Result<Option<Reread>, UnloadCause> {
        if self.batch_backoff > 0 {
            self.batch_backoff -= 1;
            return Ok(None);
        }
        let Some(executor) = self.executor.as_deref() else {
            return Ok(None);
        };
        let mtp = executor.supports_drafter();
        let mut k3_wave = None;
        let (indices, mut budgets) = if mtp {
            if !self.batch_mtp || !self.active[first].can_batch_mtp() {
                return Ok(None);
            }
            let bank_rows = executor.mtp_batch_rows();
            let capacity = bank_rows.min(self.service.decode_tokens).min(16);
            let indices: Vec<_> = self.active.iter().enumerate().skip(first)
                .filter_map(|(index, req)| req.can_batch_mtp().then_some(index))
                .take((capacity / 2).min(5))
                .collect();
            let caps: Vec<_> = indices.iter().map(|&index| {
                self.active[index].generation().method_choice().proposals()
            }).collect();
            // Choose only after admission. A five-lane cap must not change
            // how many requests enter this wave, or limit smaller batches.
            let budget = if indices.len() == 5 {
                let ids = std::array::from_fn(|i| self.active[indices[i]].id.0);
                self.five_rows.budget(capacity, ids)
            } else {
                capacity
            };
            // Check both the physical target budget and all five request
            // horizons before asking for wider heads. publication_bound is
            // only a preflight: a forced run or an abandoned target can
            // still go directly to RoundStart::Target below.
            let target_rows = self.confident_k3.as_ref()
                .and_then(|stats| self.five_rows.k3_rows(budget, stats.wide));
            let budget = if let Some(rows) = target_rows.filter(|_| {
                caps == [3; 5] && K3Wave::can_open(indices.iter().map(|&i| self.active[i].generation()))
            }) {
                k3_wave = Some(K3Wave {
                    ids: std::array::from_fn(|i| self.active[indices[i]].id),
                    target_rows: rows,
                    confidence: [None; 5], deferred_routes: false,
                });
                rows
            } else {
                budget
            };
            let fair = self.fair_depth && indices.len() == 5;
            let history = (self.dynamic_depth || fair).then(|| {
                indices.iter().map(|&i| &self.active[i].depth_history).collect::<Vec<_>>()
            });
            let Some(grants) = mesh_mtp_budgets(
                bank_rows, budget, self.method.proposals(),
                &caps, self.batch_launches, history.as_deref(), fair,
            ) else {
                return Ok(None);
            };
            (indices, Some(grants))
        } else {
            (self.plan_mesh_decode(first, executor.decode_batch_capacity()), None)
        };
        if indices.len() < 2 || indices.first().copied() != Some(first) {
            return Ok(None);
        }
        let mut lanes: Vec<DecodeLane> = Vec::with_capacity(indices.len());
        let prepared_at = Instant::now();
        let mut prepared = HashMap::new();
        let mut k3_plan = None;
        let mut k3_shape = None;
        if let Some(grants) = budgets.as_mut().filter(|_| self.fused_head) {
            match self.prepare_mesh_head_wave(&indices, grants, k3_wave.as_mut()) {
                Ok(targets) => prepared = targets,
                Err(mut errors) => {
                    errors.sort_unstable_by_key(|e| e.0);
                    let mut reread = Reread::Settled;
                    for (index, err) in errors.into_iter().rev() {
                        let req = self.active.remove(index).expect("failed MTP method lane");
                        reread = self.fail_active_request(req, err)?;
                    }
                    return Ok(Some(reread));
                }
            }
            if let Some(wave) = &k3_wave {
                if prepared.is_empty() {
                    let history = std::array::from_fn(|i| &self.active[indices[i]].depth_history);
                    let recent = self.confident_k3.as_ref()
                        .and_then(|stats| stats.balance_input(wave.ids.map(|id| id.0)));
                    k3_plan = mesh_depth::plan_k3(
                        wave.confidence, history, self.batch_launches, wave.target_rows, recent,
                    );
                }
                if let Some(plan) = &mut k3_plan {
                    // No target has started and every draft is reconciled.
                    // Stage and validate the donor first. Only a sealed
                    // anchor can release its row to the slowest request.
                    let offer = self.confident_k3.as_ref().and_then(|stats| {
                        stats.zero_candidate(
                            plan, wave.ids.map(|id| id.0),
                            std::array::from_fn(|i| &self.active[indices[i]].depth_history),
                            self.batch_launches,
                        )
                    });
                    if let Some(offer) = offer {
                        let index = indices[offer.from];
                        let req = &mut self.active[index];
                        if req.id == wave.ids[offer.from] && req.seq.as_ref().is_some_and(|seq| {
                            seq.position() == req.generation().resident_position()
                                && coordinates_for(&req.input, seq.position(), 1).is_ok()
                        }) {
                            match K3Wave::try_anchor(req.id, &mut req.generation) {
                                Ok(Some(round)) => {
                                    prepared.insert(index, round);
                                    plan.move_to_anchor(offer);
                                }
                                Ok(None) => {}
                                Err(ops) => {
                                    if let Err(err) = self.run_mesh_single_head(index, ops) {
                                        let failed = self.active.remove(index).expect("failed method lane");
                                        return self.fail_active_request(failed, err).map(Some);
                                    }
                                }
                            }
                        }
                    }
                    // Keep the original head, admission and fallback budgets.
                    // Only shorten unstarted, unprotected target prefixes.
                    k3_shape = self.confident_k3.as_ref().and_then(|stats| {
                        stats.shape_target(
                            plan, wave.ids.map(|id| id.0), wave.target_rows, self.batch_launches,
                        )
                    });
                    grants.copy_from_slice(&plan.grants);
                } else {
                    let stats = self.confident_k3.as_mut().expect("enabled K3 wave");
                    stats.fallbacks += 1;
                    if stats.fallbacks.is_power_of_two() {
                        tracing::info!(fallbacks = stats.fallbacks, prepared = prepared.len(),
                            complete_heads = wave.confidence.iter().flatten().count(),
                            "mesh MTP confident K3 unavailable");
                    }
                    // Reuse ordinary ladder grants only if every sealed
                    // target fits intact. Otherwise unwind all targets and
                    // let the ordinary single-lane path make progress.
                    if indices.iter().zip(grants.iter()).any(|(i, &grant)| {
                        prepared.get(i).is_some_and(|r| r.round_forward().tokens.len() > grant)
                    }) {
                        for (idx, round) in prepared {
                            self.active[idx].generation = Some(round.abandon());
                        }
                        // Never restart 5 x K3 on four pending target rows.
                        // Preserve every sealed round for the regular worker.
                        self.batch_backoff = self.active.len();
                        tracing::warn!(backoff = self.batch_backoff,
                            "mesh MTP oversized retry draining");
                        return Ok(None);
                    }
                }
            }
        }
        for (slot, index) in indices.into_iter().enumerate() {
            let next = if let Some(grants) = &budgets {
                match self.start_mesh_mtp_lane(index, grants[slot], prepared.remove(&index)) {
                    Ok(lane) => lane,
                    Err(err) => {
                        for lane in lanes {
                            self.active[lane.index].generation = Some(lane.round.abandon());
                        }
                        for (idx, round) in prepared {
                            self.active[idx].generation = Some(round.abandon());
                        }
                        let failed = self.active.remove(index).expect("preparing MTP lane");
                        return self.fail_active_request(failed, err).map(Some);
                    }
                }
            } else {
                DecodeLane::start(&mut self.active[index], index, self.service.decode_tokens.max(1))
            };
            match next {
                Some(lane) => lanes.push(lane),
                None if index == first => {
                    for (idx, round) in prepared {
                        self.active[idx].generation = Some(round.abandon());
                    }
                    return Ok(None);
                }
                None => {}
            }
        }
        if lanes.len() < 2 {
            for lane in lanes {
                self.active[lane.index].generation = Some(lane.round.abandon());
            }
            return Ok(None);
        }
        let count = lanes.len();
        if let (Some(wave), Some(target)) = (&k3_wave, self.executor.as_deref()) {
            if wave.deferred_routes && count == 5 {
                let rows = lanes.iter().map(|lane| (
                    self.active[lane.index].id,
                    lane.round.round_forward().tokens.as_slice(),
                ));
                let sent = wave.publish_prefixes(rows, |id, prefix| target.notify_draft_tokens(id, prefix));
                if self.batch_launches < 3 || self.batch_launches % 64 == 0 {
                    tracing::info!(generated = 15, sent, pending_launch = self.batch_launches + 1,
                        "mesh MTP bounded route hints");
                }
            }
        }
        let launch_at = Instant::now();
        let transitions = match self.execute_mesh_decode(&lanes, mtp) {
            Ok(transitions) => transitions,
            Err(err) => {
                for lane in lanes {
                    self.active[lane.index].generation = Some(lane.round.abandon());
                }
                if self.is_executor_quarantined() {
                    return Err(self.quarantine_unload(None, err));
                }
                // Avoid retry storms on resource pressure. Run the oldest
                // request now, including its normal reclaim/retry policy.
                self.batch_backoff = self.active.len();
                tracing::warn!(lanes = count, mtp = mtp, error = %err, "mesh decode rolled back to single rows");
                return Ok(None);
            }
        };
        self.batch_launches += 1;
        let fair = mtp && count == 5 && (self.fair_depth || k3_plan.is_some());
        if mtp && (self.batch_launches <= 3 || self.batch_launches % 64 == 0) {
            let widths: Vec<_> = lanes.iter().map(DecodeLane::width).collect();
            let accepted: Vec<_> = transitions.iter().map(|t| t.decision().accepted_rows).collect();
            tracing::info!(
                lanes = count, rows = widths.iter().sum::<usize>(),
                widths = ?widths, accepted_rows = ?accepted, launches = self.batch_launches,
                prepare_ms = launch_at.duration_since(prepared_at).as_secs_f64() * 1e3,
                verify_and_commit_ms = launch_at.elapsed().as_secs_f64() * 1e3,
                "mesh MTP target batch committed"
            );
            if self.dynamic_depth || fair {
                let ids: Vec<_> = lanes.iter().map(|l| self.active[l.index].id.0).collect();
                let grants: Vec<_> = lanes.iter().map(|l| l.allowance).collect();
                let prior: Vec<_> = lanes.iter()
                    .map(|l| self.active[l.index].depth_history.snapshot()).collect();
                tracing::info!(launches = self.batch_launches, request_ids = ?ids,
                    granted_rows = ?grants, prior_survival_1024_and_k3_wait = ?prior,
                    "mesh MTP dynamic depth");
                if fair {
                    let returns: Vec<_> = lanes.iter()
                        .map(|l| self.active[l.index].depth_history.fair_snapshot()).collect();
                    tracing::info!(launches = self.batch_launches, request_ids = ?ids,
                        prior_delivered_and_recent_1024 = ?returns, "mesh MTP fair depth");
                }
            }
        } else if !mtp && self.batch_launches.is_power_of_two() {
            tracing::info!(rows = count, launches = self.batch_launches, "mesh decode batch committed");
        }
        // Finish and publish only after every generation is back in its
        // request. Prefix retention and stream backpressure see the full queue.
        let five_sample = (mtp && count == 5 && self.five_rows.adaptive()).then(|| {
            let rows = lanes.iter().map(DecodeLane::width).sum::<usize>();
            let accepted = std::array::from_fn(|i| {
                (self.active[lanes[i].index].id.0, transitions[i].decision().accepted_rows)
            });
            (rows, accepted)
        });
        let mut k3_rows = [(0, 0); 5];
        let mut completed = Vec::with_capacity(count);
        for (lane, transition) in lanes.into_iter().zip(transitions) {
            let width = lane.width();
            let accepted = transition.decision().accepted_rows;
            let (generation, effects) = lane.round.commit(transition);
            let req = &mut self.active[lane.index];
            req.generation = Some(generation);
            if self.confident_k3.is_some() && count == 5 {
                k3_rows[completed.len()] = (width, accepted);
            }
            if mtp && (self.dynamic_depth || fair) {
                // Unverified K3 tails (including a stop-shortened prefix)
                // are neither rejections nor completed probes.
                let grant = if k3_wave.is_some() { width } else { lane.allowance };
                req.depth_history.commit(grant, width, accepted);
                if fair {
                    req.depth_history.commit_fair(grant, accepted);
                }
            }
            completed.push((lane.index, effects));
        }
        if let (Some(plan), Some(stats)) = (&k3_plan, &mut self.confident_k3) {
            if count == 5 {
                stats.record(plan, k3_rows, prepared_at.elapsed());
                if stats.rounds <= 3 || stats.rounds % 64 == 0 {
                    tracing::info!(launches = self.batch_launches, rounds = stats.rounds,
                        fallbacks = stats.fallbacks, probes = stats.probes,
                        grant = ?plan.grants, prefix_1024 = ?plan.prefix_1024,
                        transfer_slots = ?plan.transfer, zero_slots = ?plan.zero,
                        width_accepted = ?k3_rows, verified_by_depth = ?stats.verified,
                        accepted_by_depth = ?stats.accepted,
                        accepted_per_wave = 5.0 + stats.accepted.iter().sum::<u64>() as f64 / stats.rounds as f64,
                        mean_compute_ms = stats.elapsed.as_secs_f64() * 1e3 / stats.rounds as f64,
                        "mesh MTP confident K3 committed");
                }
            }
        }
        if let Some(stats) = &mut self.confident_k3 {
            if mtp && count == 5 {
                let ids = std::array::from_fn(|i| self.active[completed[i].0].id.0);
                if k3_shape.as_ref().is_some_and(|shape| shape.ids != ids) {
                    k3_shape = None;
                }
                if let Some(report) = stats.observe_five(ids, k3_rows, k3_plan.as_ref(), prepared_at) {
                    tracing::info!(launches = self.batch_launches, cohort_rounds = report.rounds,
                        samples = report.samples, request_ids = ?report.ids,
                        accepted_by_request = ?report.accepted, target_rows_by_request = ?report.widths,
                        rows16 = report.rows16, rows16_total = stats.rows16_total,
                        k3_waves = report.controlled, k3_rows16 = report.controlled16,
                        balance = stats.balance, transfers = report.transfers,
                        zero = stats.zero, zero_moves = report.zero_moves,
                        zero_verified = report.zero_verified, zero_accepted = report.zero_accepted,
                        wall_ms = report.elapsed.as_secs_f64() * 1e3,
                        "mesh MTP five-lane rolling commits");
                }
            } else {
                k3_shape = None;
                stats.interrupt();
            }
        }
        let mut reread = Reread::Settled;
        for (removed, (index, effects)) in completed.into_iter().enumerate() {
            let req = self.active.remove(index - removed).expect("queued mesh decode");
            reread = self.finish_sharded_round(req, effects)?;
        }
        if let Some(stats) = &mut self.confident_k3 {
            stats.observe_shape(k3_shape, k3_rows, prepared_at);
        }
        if let Some((rows, accepted)) = five_sample {
            if let Some((slowest_14, slowest_16, selected_rows)) =
                self.five_rows.observe(rows, accepted, prepared_at.elapsed())
            {
                tracing::info!(slowest_14, slowest_16, selected_rows, launches = self.batch_launches,
                    "mesh MTP five-lane slowest accepted tokens per second");
            }
        }
        Ok(Some(reread))
    }

    /// Requests arriving together all miss the ordinary prefix cache at
    /// admission. Share each completed numerical boundary with eligible peers
    /// before the scheduler gives those peers another prefill turn.
    fn publish_mesh_prefill(&mut self, req: &ShardedRequest) {
        if req.head_seq.is_some() && req.retain && head_prefix::enabled() {
            head_prefix::publish(req, &mut self.active);
            return;
        }
        if !self.batch_decode || !req.retain || req.head_seq.is_some() || self.active.is_empty() {
            return;
        }
        let Some(source) = req.seq.as_ref() else { return; };
        let pos = source.position();
        if source.rank_count() != 2 || pos != req.generation().resident_position()
            || pos >= req.generation().prompt().len()
            || pos < self.prefix_cache.thresholds().min_prefix_hit
            || self.executor.as_ref().is_none_or(|e| e.supports_drafter())
        {
            return;
        }
        let mut checkpoint = None;
        for other in self.active.iter_mut().take(4) {
            if !other.retain || other.head_seq.is_some() || !other.sender.receiver_open()
                || !other.output.is_empty() || other.output.has_pending_finish()
                // Do not consume a peer's own requested retention event.
                || other.branches.iter().any(|&point| point <= pos)
                || (pos + 1 == other.generation().prompt().len()
                    && (!req.prompt_boundary_retained || pos + 1 != req.generation().prompt().len()))
            {
                continue;
            }
            let Some(old) = other.seq.as_ref() else { continue; };
            let Some(g) = other.generation.as_mut() else { continue; };
            let before = old.position();
            if before != g.resident_position() || before >= pos
                || !g.adopt_mesh_prefix(req.generation())
            {
                continue;
            }
            // fork() keeps the numerical pages immutable and assigns a new
            // independent route lease. No data or logits cross the host bus.
            other.seq = Some(checkpoint.get_or_insert_with(|| source.checkpoint()).fork());
            other.source = None;
            other.prompt_boundary_retained = pos + 1 == g.prompt().len();
            tracing::debug!(rows = pos - before, "mesh prefill shared with waiting request");
        }
    }

    #[inline(never)]
    fn finish_sharded_round(
        &mut self,
        mut req: Box<ShardedRequest>,
        effects: MethodEffects,
    ) -> Result<Reread, UnloadCause> {
        let req_held_ids = (!effects.operations.is_empty()).then(|| self.current_holds(&req));
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        if let Some(req_held_ids) = req_held_ids {
            if let Some(est_s) = self.mean_head_round_s.filter(|&s| s > 0.0) {
                executor.notify_draft_window(est_s);
            }
            let head_started = Instant::now();
            let head_res = run_sharded_head_operations(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                &req_held_ids,
                req.id,
                &mut req.head_seq,
                req.generation.as_mut().expect("completed round"),
                effects.operations,
            );
            let elapsed_s = head_started.elapsed().as_secs_f64();
            if elapsed_s > 0.0 {
                self.mean_head_round_s = Some(match self.mean_head_round_s {
                    Some(prev) => 0.75 * prev + 0.25 * elapsed_s,
                    None => elapsed_s,
                });
            }
            if let Err(err) = head_res {
                return self.fail_active_request(req, err);
            }
        }
        if let Some(hs) = req.head_seq.take() {
            match executor.reconcile_head_sequence(hs, req.generation().resident_position()) {
                Ok(reconciled) => req.head_seq = Some(reconciled),
                Err(err) => {
                    return self.fail_active_request(req, err);
                }
            }
        }

        if req.retain && req.generation().finish_reason().is_none() {
            let resident = req.generation().resident_position();
            let hit_branch = req.branches.contains(&resident);
            req.branches.retain(|&b| b > resident);
            let peer = head_prefix::branch(&req, &self.active, resident);
            if hit_branch || peer.is_some() {
                let point = if req.user_branch == Some(resident) || peer == Some(CachePoint::UserBranch) {
                    CachePoint::UserBranch
                } else {
                    CachePoint::Branch
                };
                self.retain_request_checkpoint(&req, point);
            }
            if !req.prompt_boundary_retained
                && req.generation().prompt().len().checked_sub(1) == Some(resident)
            {
                if peer.is_none() {
                    self.retain_request_checkpoint(&req, CachePoint::PromptBoundary);
                }
                req.prompt_boundary_retained = true;
            }
        }

        self.publish_mesh_prefill(&req);
        let generation = req.generation.as_mut().expect("completed round");
        if generation.output_len() > 0 {
            if req.first_token_at.is_none() {
                req.first_token_at = Some(Instant::now());
            }
            if let Ok(out_tokens) = generation.take(generation.output_len()) {
                req.output.push_output(out_tokens);
            }
        }

        let flush_status = req.output.flush(&mut req.sender);
        if flush_status == FlushOutcome::Closed {
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
                return Ok(Reread::Settled);
            }
            self.maybe_poll_streamed_banks();
            return Ok(self.bank_reread());
        }

        if let Some(finish) = req.generation().finish_reason() {
            let timings = sharded_request_timings(&req);
            // Retain terminal prefix checkpoint BEFORE dropping `req.seq`.
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            drop(req.head_seq.take());
            drop(req.seq.take());
            req.output.set_finish(finish, timings);
            if let Some((ready_finish, ready_timings)) = req.output.take_ready_finish() {
                let generation = req.generation.as_ref().expect("ready to finish");
                req.sender.complete(
                    ready_finish,
                    generation.detailed_usage(),
                    generation.method_identity().to_owned(),
                    ready_timings,
                );
                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                if self.active.is_empty() && self.prefix_cache.len() == 0 {
                    if let Some(executor) = self.executor.as_mut() {
                        executor.reclaim_state_pools();
                    }
                }
            } else {
                // Output queue is still full: keep request active until every
                // buffered token is delivered, NEVER dropping tokens or
                // completing early.
                self.active.push_back(req);
            }
        } else {
            self.active.push_back(req);
        }

        if self.has_runnable_request() {
            self.wakes.completion().complete();
            return Ok(Reread::Settled);
        }
        self.maybe_poll_streamed_banks();
        Ok(self.bank_reread())
    }
}

impl<E: ShardedExecutorOps> Driven for ShardedExecutionOwner<E> {
    type Stopped = UnloadCause;

    fn command(&mut self, command: WorkerCommand, _now: u64) -> Result<WorkerReply, String> {
        match command {
            WorkerCommand::Admit(AdmitRequest {
                seed,
                input,
                retention,
                output_capacity,
            }) => {
                if let Some(cause) = &self.stopped {
                    return Ok(WorkerReply::AdmissionRefused(unloaded(cause)));
                }
                if self.is_executor_quarantined() {
                    let cause = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                    return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                }
                if (!input.tokens().is_empty()
                    && (input.tokens() != seed.prompt()
                        || input.layout() != seed.layout()
                        || input.prompt_coordinates() != *seed.coordinates()))
                    || (input.tokens().is_empty() && !seed.layout().spans().is_empty())
                {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "prepared input does not match generation prompt, layout, or coordinates"
                                .into(),
                        ),
                    )));
                }
                let (supports_vision, supports_drafter) = {
                    let Some(executor) = self.executor.as_ref() else {
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::WorkerClosed,
                        )));
                    };
                    (executor.supports_vision(), executor.supports_drafter())
                };
                let has_vision =
                    !input.vision().is_empty() || !input.layout().spans().is_empty();
                if has_vision && !supports_vision {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "sharded multi-GPU worker has no vision encoder loaded for multimodal input"
                                .into(),
                        ),
                    )));
                }
                let mut generation = seed.into_generation(self.method.clone())?;
                // A target-only checkpoint cannot restore a drafter. Opt in
                // only for text MTP with a matching head and method history.
                let use_head_prefix = supports_drafter && !has_vision && head_prefix::enabled()
                    && head_prefix::long_text(generation.prompt().len())
                    && matches!(generation.method_choice(), magnitude_generation::MethodChoice::Mtp { .. })
                    && self.prefix_cache.max_entries() != 0;
                let effective_retention = if supports_drafter && !use_head_prefix {
                    PrefixRetention::Transient
                } else {
                    retention
                };
                let plan_res = {
                    let Some(executor) = self.executor.as_mut() else {
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::WorkerClosed,
                        )));
                    };
                    let active = &self.active;
                    let pass_tokens = self
                        .service
                        .prefill_tokens()
                        .max(1)
                        .saturating_mul(executor.group_places().get());
                    admit_sharded_prefix(
                        &mut self.prefix_cache,
                        &mut generation,
                        effective_retention,
                        pass_tokens,
                        |cache| Self::held_entries_with(cache, active, None),
                        || executor.create_sequence(),
                    )
                };
                let mut plan = match plan_res {
                    Ok(plan) => plan,
                    Err(err) => {
                        if self.is_executor_quarantined() {
                            let cause = self.quarantine_unload(None, err);
                            return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                        }
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::Input(err),
                        )));
                    }
                };
                let head_seq = if let Some(restored) = plan.head.take() {
                    Some(restored)
                } else if supports_drafter {
                    let executor = self.executor.as_mut().expect("executor checked present");
                    let head_res = loop {
                        match executor.create_head_sequence() {
                            Err(err) if use_head_prefix && !executor.is_quarantined()
                                && is_sharded_state_pressure_error(&err) => {
                                let held = Self::held_entries_with(&self.prefix_cache, &self.active, None);
                                if !self.prefix_cache.evict_one(&held) { break Err(err); }
                                executor.reclaim_state_pools();
                            }
                            result => break result,
                        }
                    };
                    match head_res {
                        Ok(hs) => Some(hs),
                        Err(err) => {
                            drop(plan.seq);
                            if self.is_executor_quarantined() {
                                let cause = self.quarantine_unload(None, err);
                                return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                            }
                            return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                                RequestError::Input(err),
                            )));
                        }
                    }
                } else {
                    None
                };
                let request = RequestId(self.next_request_id);
                self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
                let wake_sink = Arc::clone(&self.wakes);
                let (sender, receiver) = PublicationQueue::bounded(
                    output_capacity.max(1),
                    move |wake| wake_sink.publication(request, wake),
                )
                .map_err(|e| e.to_string())?;
                let retirement = receiver.retirement();
                sender.began();
                if self.active.is_empty()
                    && self
                        .last_bank_poll
                        .is_none_or(|at| at.elapsed() >= std::time::Duration::from_millis(250))
                {
                    self.bank_poll_owed = true;
                }
                let mut new_request = Box::new(ShardedRequest {
                    id: request,
                    depth_history: mesh_depth::History::default(),
                    generation: Some(generation),
                    input,
                    encoded_vision: HashMap::new(),
                    seq: Some(plan.seq),
                    head_seq,
                    sender,
                    retirement: Some(retirement),
                    output: ShardedOutputBuffer::default(),
                    started_at: Instant::now(),
                    first_token_at: None,
                    retain: plan.retain,
                    source: plan.source,
                    follow: None,
                    last_head_checkpoint: std::cell::Cell::new(None),
                    branches: plan.branches,
                    user_branch: plan.user_branch,
                    prompt_boundary_retained: plan.prompt_boundary_retained,
                });
                if use_head_prefix && plan.retain {
                    head_prefix::admit(&mut new_request, &self.active, head_prefix::minimum_shared(self.prefix_cache.thresholds().min_prefix_hit));
                }
                self.active.push_back(new_request);
                self.wakes.completion().complete();
                Ok(WorkerReply::Admitted { request, receiver })
            }
            WorkerCommand::Stop { request } => {
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    if let Some(mut req) = self.active.remove(pos) {
                        let timings = sharded_request_timings(&req);
                        // Retain terminal checkpoint BEFORE dropping `seq`.
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        drop(req.head_seq.take());
                        drop(req.seq.take());
                        match req.output.flush(&mut req.sender) {
                            FlushOutcome::Closed => {
                                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                            }
                            FlushOutcome::Full => {
                                let finish = req
                                    .generation()
                                    .finish_reason()
                                    .unwrap_or(FinishReason::Cancelled);
                                req.output.set_finish(finish, timings);
                                self.active.push_back(req);
                            }
                            FlushOutcome::Drained => {
                                let (finish, ready_timings) = req
                                    .output
                                    .take_ready_finish()
                                    .unwrap_or_else(|| {
                                        (
                                            req.generation()
                                                .finish_reason()
                                                .unwrap_or(FinishReason::Cancelled),
                                            timings,
                                        )
                                    });
                                let generation = req.generation.as_ref().expect("ready to finish");
                                req.sender.complete(
                                    finish,
                                    generation.detailed_usage(),
                                    generation.method_identity().to_owned(),
                                    ready_timings,
                                );
                                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                            }
                        }
                    }
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => {
                let snap = self.active.iter().find(|r| r.id == request).map(|r| {
                    let status = if !r.output.is_empty() || r.output.has_pending_finish() {
                        Status::OutputBlocked
                    } else if let Some(finish) = r.generation().finish_reason() {
                        Status::Terminal(finish)
                    } else {
                        Status::Runnable
                    };
                    RequestSnapshot {
                        status,
                        prompt_tokens: r.generation().prompt().len(),
                        cached_tokens: r.generation().detailed_usage().cached_tokens,
                        resident_position: r.generation().resident_position(),
                        output_tokens: r.generation().output_len(),
                    }
                });
                Ok(WorkerReply::Status(snap))
            }
            WorkerCommand::Observe => {
                if let Some(cause) = &self.stopped {
                    return Err(format!("execution stopped: {cause}"));
                }
                if self.is_executor_quarantined() {
                    let cause = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                    return Err(format!("execution stopped: {cause}"));
                }
                let Some(executor) = self.executor.as_ref() else {
                    return Err("execution stopped".into());
                };
                Ok(WorkerReply::Observed {
                    stores: executor.store_allocations(),
                    readings: executor.observe_memory(),
                    serving: ServingCensus {
                        group_places: executor.group_places(),
                        group_capacity: executor.group_capacity().max(self.service.conversations),
                        experts: None,
                    },
                })
            }
            WorkerCommand::ClaimMeasurementRoom { bytes } => {
                if self.is_executor_quarantined() && self.stopped.is_none() {
                    let _ = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                }
                if self.stopped.is_some() {
                    self.measurement_room_claim = None;
                    return Ok(WorkerReply::MeasurementRoom(RoomGrant::released()));
                }
                // Sharded multi-GPU serving holds committed VRAM across P ranks
                // with no elastic expert bank to shrink. Only a zero-byte claim
                // succeeds (tracked and released on ReleaseMeasurementRoom/Close);
                // any positive claim is explicitly refused rather than silently
                // granting or leaking room.
                if bytes == 0 {
                    self.measurement_room_claim = Some(0);
                    Ok(WorkerReply::MeasurementRoom(RoomGrant::answered(
                        RoomAnswer::Made,
                    )))
                } else {
                    self.measurement_room_claim = None;
                    Ok(WorkerReply::MeasurementRoom(RoomGrant::answered(
                        RoomAnswer::Refused(RoomRefusal::Short { bytes }),
                    )))
                }
            }
            WorkerCommand::AttachMeasurementProcess { .. } => Ok(WorkerReply::Acknowledged),
            WorkerCommand::Reprice => {
                if let Some(executor) = self.executor.as_ref() {
                    for (rank, pricing) in self.pricings.iter().enumerate() {
                        let Some(pricing) = pricing.as_ref() else {
                            continue;
                        };
                        match crate::execution::load_measures(pricing) {
                            Ok(measures) => {
                                if let Err(err) = executor.apply_rank_measures(rank, &measures) {
                                    tracing::warn!(
                                        rank,
                                        error = %err,
                                        "sharded rank bank reprice application failed"
                                    );
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    rank,
                                    error = %err,
                                    "sharded rank bank reprice load_measures failed"
                                );
                            }
                        }
                    }
                }
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _now: u64) {
        match event {
            Event::Completion => {}
            Event::Reread => {
                self.bank_poll_owed = true;
            }
            Event::MemoryPressure => {
                self.bank_poll_owed = true;
                let held = Self::held_entries_with(&self.prefix_cache, &self.active, None);
                if held.is_empty() {
                    self.prefix_cache.evict_all();
                } else {
                    while self.prefix_cache.release_unspared(&held) {}
                    while self.prefix_cache.len() > held.len()
                        && self.prefix_cache.evict_one(&held)
                    {}
                }
                if let Some(executor) = self.executor.as_mut() {
                    executor.reclaim_under_pressure();
                }
            }
            Event::ReleaseMeasurementRoom => {
                self.measurement_room_claim = None;
            }
            Event::Publication(request, wake) => {
                let mut wake_needed = false;
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    match wake.kind() {
                        magnitude_scheduler::publication::PublicationWakeKind::Cancelled => {
                            if self.active[pos].sender.process_cancelled(wake) {
                                if let Some(mut removed) = self.active.remove(pos) {
                                    self.retain_request_checkpoint(&removed, CachePoint::Terminal);
                                    retire_request(&mut removed.seq, &mut removed.head_seq, &mut removed.retirement);
                                }
                            }
                        }
                        magnitude_scheduler::publication::PublicationWakeKind::OutputCredit => {
                            if self.active[pos].sender.process_output_credit(wake) {
                                // Consumer drained capacity and cleared the credit
                                // gate so future full->non-full drains will send fresh
                                // wakes: retry flushing buffered tokens and resume.
                                wake_needed = true;
                            }
                        }
                    }
                }
                if wake_needed {
                    self.wakes.completion().complete();
                }
            }
            Event::Cancel(request) => {
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    if let Some(mut req) = self.active.remove(pos) {
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                    }
                }
            }
            Event::Close => {
                self.measurement_room_claim = None;
                while let Some(mut req) = self.active.pop_front() {
                    req.sender.fail(RequestError::WorkerClosed);
                    retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                }
                self.prefix_cache.evict_all();
                if self.stopped.is_none() {
                    self.stopped = Some(UnloadCause::Shutdown);
                }
            }
        }
    }

    fn run(&mut self, _now: u64) -> Result<Reread, UnloadCause> {
        if let Some(cause) = &self.stopped {
            settle_durable_effects();
            return Err(cause.clone());
        }
        if self.is_executor_quarantined() {
            return Err(self.quarantine_unload(
                None,
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            ));
        }
        // First retry publishing any buffered tokens and complete any finished
        // requests whose output buffer is now completely drained.
        self.flush_all_pending();
        // Poll per-rank streamed expert banks on startup, timed `Event::Reread`,
        // OS pressure, waking from idle, or every 250 ms between serving rounds.
        self.maybe_poll_streamed_banks();

        // Pick the next active request whose output queue has room (not blocked
        // on unpublished tokens or pending completion).
        let Some(runnable_pos) = self
            .active
            .iter()
            .position(|r| r.output.is_empty() && !r.output.has_pending_finish()
                && !head_prefix::waiting(r, &self.active))
        else {
            if let Some(stats) = &mut self.confident_k3 {
                stats.interrupt_comparison();
            }
            return Ok(self.bank_reread());
        };
        if self.batch_decode && self.active.len() > 1 {
            let before = self.batch_launches;
            if let Some(reread) = self.try_mesh_decode(runnable_pos)? {
                // A request can fail during preparation and return early
                // without taking the usual single-request fallback below.
                if self.batch_launches == before {
                    if let Some(stats) = &mut self.confident_k3 {
                        stats.interrupt_comparison();
                    }
                }
                return Ok(reread);
            }
        }
        // A single-lane turn breaks a common five-lane measurement window.
        if let Some(stats) = &mut self.confident_k3 {
            stats.interrupt();
        }
        let mut req = self.active.remove(runnable_pos).expect("runnable request");
        // A dead, cancelled or no-longer-compatible leader cannot stall us.
        req.follow = None;
        if !req.sender.receiver_open() {
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
                return Ok(Reread::Settled);
            }
            self.maybe_poll_streamed_banks();
            return Ok(self.bank_reread());
        }
        let decode_waiting = self.active.iter().any(|r| {
            r.output.is_empty()
                && !r.output.has_pending_finish()
                && r.generation
                    .as_ref()
                    .is_some_and(|g| g.resident_position() >= g.prompt().len())
        });
        let prefill_places = self
            .executor
            .as_ref()
            .map(|ex| ex.group_places_for(decode_waiting).get())
            .unwrap_or(1);
        let allowance = clamped_sharded_round_allowance(
            req.generation(),
            req.retain,
            &req.branches,
            req.prompt_boundary_retained,
            self.prefix_cache.thresholds().min_prefix_hit,
            self.service.prefill_tokens().saturating_mul(prefill_places),
            self.service.decode_tokens,
        );
        // The mixed-load policy is experimental. A lower stall score alone
        // does not justify trading away cold TTFT for all callers.
        let allowance = if self.batch_decode && req.head_seq.is_none()
            && req.input.layout().spans().is_empty()
            && req.generation().resident_position() < req.generation().prompt().len()
            && std::env::var("MAGNITUDE_MESH_MIXED_POLICY").as_deref() == Ok("65")
        {
            let g = req.generation();
            let pending = self.active.iter().filter(|r| r.can_batch_decode()).count();
            let remaining = g.prompt().len() - g.resident_position();
            mesh_policy::mesh_prompt_cap(remaining, allowance, pending)
        } else { allowance };
        let allowance = head_prefix::cap(&req, &self.active, allowance);
        let req_held_ids = self.current_holds(&req);
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        // Apply to every single-request path, including fallback after a
        // rejected batch. The batched MTP path already caps all lanes jointly.
        let target_cap = mesh_stage_target_cap(
            executor.uses_layer_stages().then(|| executor.mtp_batch_rows()),
        );
        let allowance = allowance.min(target_cap);
        let started = match req
            .generation
            .take()
            .expect("active request outside a target step")
            .start_round(req.id, allowance, FrontGrant::Plain)
        {
            Ok(RoundStart::Target(started)) => started,
            Ok(RoundStart::Method(mut generation, operations)) => {
                if let Some(est_s) = self.mean_head_round_s.filter(|&s| s > 0.0) {
                    executor.notify_draft_window(est_s);
                }
                let head_started = Instant::now();
                let head_res = run_sharded_head_operations(
                    &mut **executor,
                    &mut self.prefix_cache,
                    &self.active,
                    &req_held_ids,
                    req.id,
                    &mut req.head_seq,
                    &mut generation,
                    operations,
                );
                let elapsed_s = head_started.elapsed().as_secs_f64();
                if elapsed_s > 0.0 {
                    self.mean_head_round_s = Some(match self.mean_head_round_s {
                        Some(prev) => 0.75 * prev + 0.25 * elapsed_s,
                        None => elapsed_s,
                    });
                }
                req.generation = Some(generation);
                if let Err(err) = head_res {
                    return self.fail_active_request(req, err);
                }
                self.active.push_back(req);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                    return Ok(Reread::Settled);
                }
                return Ok(self.bank_reread());
            }
            Err((generation, err)) => {
                req.generation = Some(generation);
                return self.fail_active_request(req, err);
            }
        };

        let forward = started.round_forward();
        if forward.tokens.len() > target_cap {
            req.generation = Some(started.abandon());
            return self.fail_active_request(
                req,
                format!("mesh staged target exceeds {target_cap}-row graph capacity"),
            );
        }
        if forward.prime.is_some() {
            req.generation = Some(started.abandon());
            return self.fail_active_request(
                req,
                "sharded execution requires deferred prefill priming; inline device priming is unsupported"
                    .into(),
            );
        }
        let tokens_i32: Vec<i32> = forward.tokens.iter().map(|t| t.0 as i32).collect();
        let committed_rows = forward.committed;
        let acceptable_rows = tokens_i32.len().saturating_sub(committed_rows);
        let capture_features = forward.demand.computes_features();
        let selects = forward.selects.clone();
        let needs_selection = !selects.is_empty();
        let needs_logits = selects.iter().any(|s| !s.is_raw_greedy());
        let out_rows = if selects.len() > 1 {
            tokens_i32.len()
        } else {
            1
        };
        let use_verify_path = acceptable_rows > 0 || capture_features || out_rows > 1;

        let seq = req.seq.take().expect("active request holds MeshSequenceState");
        let seq_pos = seq.position();
        let chunk_end = seq_pos + tokens_i32.len();
        let row_coords = match coordinates_for(&req.input, seq_pos, tokens_i32.len()) {
            Ok(coords) => coords,
            Err(err) => {
                drop(seq);
                req.generation = Some(started.abandon());
                return self.fail_active_request(req, err);
            }
        };
        // Encode any vision image whose span overlaps `[seq_pos .. chunk_end)`
        // once on rank 0 and build host-staged `ConditioningOverlay` slices for
        // broadcast to all P ranks.
        let mut vision_err: Option<String> = None;
        for span in req.input.layout().spans() {
            if span.start < chunk_end
                && span.end > seq_pos
                && !req.encoded_vision.contains_key(&span.identity)
            {
                let Some(prepared) = req.input.vision().get(&span.identity) else {
                    vision_err = Some(format!(
                        "missing prepared vision input for span identity '{}'",
                        span.identity
                    ));
                    break;
                };
                let mut pressure_reclaims = 0usize;
                let encode_res = loop {
                    match executor.encode_vision(prepared) {
                        Ok(bytes) => break Ok(bytes),
                        Err(err) => {
                            if !executor.is_quarantined()
                                && is_sharded_state_pressure_error(&err)
                                && try_relieve_sharded_pressure(
                                    &mut **executor,
                                    &mut self.prefix_cache,
                                    &self.active,
                                    &req_held_ids,
                                    true,
                                    &mut pressure_reclaims,
                                )
                            {
                                continue;
                            }
                            break Err(err);
                        }
                    }
                };
                match encode_res {
                    Ok(bytes) => {
                        req.encoded_vision
                            .insert(span.identity.clone(), Arc::new(bytes));
                    }
                    Err(err) => {
                        vision_err = Some(err);
                        break;
                    }
                }
            }
        }
        let mut overlays: Vec<ConditioningOverlay<'_>> = Vec::new();
        if vision_err.is_none() {
            let row_bytes = (executor.hidden() as usize) * 4;
            for span in req.input.layout().spans() {
                if span.start < chunk_end && span.end > seq_pos {
                    let ov_start = span.start.max(seq_pos);
                    let ov_end = span.end.min(chunk_end);
                    let span_offset = ov_start - span.start;
                    let span_rows = ov_end - ov_start;
                    let full_bytes = req
                        .encoded_vision
                        .get(&span.identity)
                        .expect("overlapping vision span encoded above");
                    let byte_start = span_offset * row_bytes;
                    let byte_end = (span_offset + span_rows) * row_bytes;
                    if byte_end > full_bytes.len() {
                        vision_err = Some(format!(
                            "encoded vision features for '{}' ({} bytes) shorter than span slice [{byte_start}..{byte_end})",
                            span.identity,
                            full_bytes.len()
                        ));
                        break;
                    }
                    overlays.push(ConditioningOverlay {
                        row_start: ov_start - seq_pos,
                        row_end: ov_end - seq_pos,
                        f32_bytes: &full_bytes[byte_start..byte_end],
                    });
                }
            }
        }
        if let Some(err) = vision_err {
            drop(seq);
            req.generation = Some(started.abandon());
            return self.fail_active_request(req, err);
        }
        let conditioning = (!overlays.is_empty()).then_some(overlays.as_slice());
        let launch_work = magnitude_executor::LaunchWork::of([forward.kind]);
        let req_id = req.id;
        let step_result = if use_verify_path {
            Self::execute_sharded_verify_step(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                req_id,
                started,
                seq,
                &tokens_i32,
                &row_coords,
                conditioning,
                committed_rows,
                acceptable_rows,
                out_rows,
                needs_selection,
                needs_logits,
                capture_features,
                &selects,
                launch_work,
                &req_held_ids,
            )
        } else {
            Self::execute_sharded_plain_step(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                req_id,
                started,
                seq,
                &tokens_i32,
                &row_coords,
                conditioning,
                needs_selection,
                needs_logits,
                selects.first(),
                launch_work,
                &req_held_ids,
            )
        };
        drop(overlays);
        let (seq_after, generation, effects) = match step_result {
            Ok(ok) => ok,
            Err((generation, err)) => {
                req.generation = Some(generation);
                return self.fail_active_request(req, err);
            }
        };
        if seq_after.position() >= req.input.tokens().len() {
            req.encoded_vision.clear();
        }
        req.seq = Some(seq_after);
        req.generation = Some(generation);
        self.finish_sharded_round(req, effects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::{fixtures, CompletionWake, KernelCache, RequestId};
    use magnitude_generation::Plain;
    use magnitude_executor::BankResize;
    use magnitude_scheduler::{publication::PublicationWake, worker::Wakes, ServiceLimits};
    use seismic::measure::Attempt;

    #[test]
    fn mesh_r17_k3_anchor_preserves_target_selection_retry_stop_and_512_budget() {
        use magnitude_executor::{Outcome, Selected};
        use magnitude_generation::{EndOfGeneration, InputLayout, MethodChoice, Mtp, Options,
            ReasoningBudget, Shaping};
        let id = RequestId(17);
        let start = |g: Generation| match g.start_round(id, 4, FrontGrant::Plain) {
            Ok(round) => round,
            Err((_, err)) => panic!("start failed: {err}"),
        };
        let commit = |round: StartedRound, token: TokenId| {
            let features = FeatureRows::new(vec![0u8; 4].into(), 1).unwrap();
            let domain = ResourceDomainId::new("test-zero").unwrap();
            let (reference, boundary) = sharded_feature_ref(domain, &features).unwrap();
            let mut reader = HostFeatureReader::new(Some(&features), Some(boundary));
            let tr = round.prepare_round_transition(id, &[token], Vec::new(), Some(reference), &mut reader).unwrap();
            assert_eq!(tr.decision().accepted_rows, 1);
            let (mut g, effects) = round.commit(tr);
            assert!(effects.operations.is_empty());
            let _ = g.take(1).unwrap();
            g
        };
        let options = Options {
            vocabulary: 256, max_tokens: 530, context_limit: 1024, output_capacity: 8,
            sampling: Sampling::Greedy,
            shaping: Shaping { temperature: 0.0, ..Shaping::default() },
            suppressed_tokens: BTreeSet::new(), stop_tokens: BTreeSet::from([TokenId(99)]),
            seed: 0, forced_quantum: 0, method: MethodChoice::Mtp { proposals: 3 },
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: Some(ReasoningBudget {
                tokens: 512, start: vec![TokenId(199)], end: vec![TokenId(200)], open: true,
            }),
        };
        let mut g = Generation::new_with_method(
            vec![TokenId(1)], InputLayout::new(1, vec![]).unwrap(), options, None,
            Arc::new(Mtp::new("test-zero", 3).unwrap().with_deferred_prefill_priming(16)),
        ).unwrap();
        g.resume_at(None).unwrap();
        let RoundStart::Target(prompt) = start(g) else { panic!("expected prefill") };
        let mut g = commit(prompt, TokenId(10));
        for n in 1..=513 {
            assert!(g.can_start_fresh_host_draft(4));
            let mut slot = Some(g);
            assert!(matches!(K3Wave::try_anchor(id, &mut slot), Ok(None)));
            let RoundStart::Method(mut pending, ops) = start(slot.take().unwrap()) else {
                panic!("expected head")
            };
            assert_eq!(mesh_head_width(id, n - 1, &ops), Some(3));
            let outcome = Outcome::Head {
                proposals: vec![Selected::Token(TokenId(if n == 512 { 200 } else { 11 })); 3],
                confidence: Some(vec![0.1; 3]),
            };
            let tr = pending.prepare_method_transition(&ops[0], &outcome).unwrap();
            pending.commit_method_transition(tr);
            slot = Some(pending);
            let Ok(Some(mut anchor)) = K3Wave::try_anchor(id, &mut slot) else {
                panic!("expected a selecting anchor")
            };
            assert!(slot.is_none());
            if n == 1 {
                let RoundStart::Target(retry) = start(anchor.abandon()) else {
                    panic!("expected anchor retry")
                };
                anchor = retry;
            }
            assert!(K3Wave::valid_anchor(&anchor));
            let token = match n {
                512 => {
                    let spec = &anchor.round_forward().selects[0];
                    assert!(!spec.accepts_mesh_winner(11));
                    assert!(spec.accepts_mesh_winner(200));
                    TokenId(200)
                }
                513 => TokenId(99),
                _ => TokenId(11),
            };
            g = commit(anchor, token);
            assert_eq!(g.detailed_usage().draft_n, 0);
            assert_eq!(g.detailed_usage().draft_n_accepted, 0);
            assert_eq!(g.finish_reason().is_some(), n == 513);
        }
        assert_eq!(g.generated()[512], TokenId(200));
        assert_eq!(g.generated()[513], TokenId(99));
    }

    #[test]
    fn mesh_r15_k3_wide_route_hints_use_only_real_target_prefixes() {
        let ids = [1, 2, 3, 4, 5].map(RequestId);
        let wave = K3Wave {
            ids, target_rows: 16, deferred_routes: true,
            confidence: [Some([1.0, 0.9, 0.8]); 5],
        };
        let h = [mesh_depth::History::default(); 5];
        let plan = mesh_depth::plan_k3(wave.confidence, h.each_ref(), 0, wave.target_rows, None).unwrap();
        assert_eq!(plan.grants, [4, 3, 3, 3, 3]);
        let tokens = [100, 101, 102, 103].map(TokenId);
        let rows = |widths: [usize; 5]| ids.into_iter().zip(widths.map(|w| &tokens[..w]));
        let mut hints = Vec::new();
        let sent = wave.publish_prefixes(rows(plan.grants), |id, t| hints.push((id, t.to_vec())));
        assert_eq!(sent, 11);
        assert_eq!(hints[0], (ids[0], tokens[1..4].to_vec()));
        assert_eq!(hints[4], (ids[4], tokens[1..3].to_vec()));
        // A stop-shortened round has no speculative tail on the last lane.
        hints.clear();
        let sent = wave.publish_prefixes(rows([4, 3, 3, 3, 1]), |id, t| hints.push((id, t.to_vec())));
        assert_eq!(sent, 9);
        assert_eq!(hints.len(), 4);
        assert!(hints.iter().all(|(id, _)| *id != ids[4]));
    }

    #[test]
    fn mesh_r14_prefetch_uses_the_actual_prefix_and_ignores_anchors() {
        let mut wave = K3Wave {
            ids: [1, 2, 3, 4, 5].map(RequestId),
            target_rows: 14,
            confidence: [None; 5], deferred_routes: true,
        };
        let tokens = [7, 8, 9, 10, 11].map(TokenId);
        let inputs = [1, 2, 3, 4, 5].map(RequestId);
        let rows = |widths: [usize; 5]| inputs.into_iter().zip(widths.map(|w| &tokens[..w]));
        let mut observed = Vec::new();
        let sent = wave.publish_prefixes(rows([4, 3, 2, 3, 2]), |id, v| observed.push((id, v.to_vec())));
        assert_eq!(sent, 9);
        assert_eq!(observed.len(), 5);
        assert_eq!(observed[0], (inputs[0], tokens[1..4].to_vec()));
        assert_eq!(observed[4], (inputs[4], vec![TokenId(8)]));
        wave.ids[2] = RequestId(99);
        assert_eq!(wave.publish_prefixes(rows([0, 1, 4, 5, 1]), |_, _| panic!()), 0);
        wave.deferred_routes = false;
        assert_eq!(wave.publish_prefixes(rows([4; 5]), |_, _| panic!()), 0);
    }

    #[test]
    fn mesh_r13_k3_confidence_is_local_to_one_complete_head_wave() {
        use magnitude_executor::{Outcome, Selected};
        let mut wave = K3Wave {
            ids: [1, 2, 3, 4, 5].map(RequestId),
            target_rows: 14,
            confidence: [None; 5], deferred_routes: false,
        };
        let sample = |second, confidence| Outcome::Head {
            proposals: vec![Selected::Token(TokenId(1)), second, Selected::Token(TokenId(3))],
            confidence,
        };
        let token = Selected::Token(TokenId(2));
        let good = sample(token, Some(vec![0.9, 0.8, 0.7]));
        wave.capture(0, RequestId(5), &good);
        wave.capture(1, RequestId(2), &sample(Selected::Declined, Some(vec![1.0; 3])));
        wave.capture(2, RequestId(3), &sample(Selected::Empty, Some(vec![1.0; 3])));
        wave.capture(3, RequestId(4), &sample(token, None));
        wave.capture(4, RequestId(5), &sample(token, Some(vec![1.0; 2])));
        assert_eq!(wave.confidence, [None; 5]);
        wave.capture(4, RequestId(5), &good);
        assert_eq!(wave.confidence[4], Some([0.9, 0.8, 0.7]));
        let h = [mesh_depth::History::default(); 5];
        assert!(mesh_depth::confident_k3(wave.confidence, h.each_ref(), 0).is_none());
    }

    #[test]
    fn mesh_r13_k3_full_head_verifies_only_the_granted_prefix_after_retry() {
        use magnitude_executor::{Outcome, Selected};
        use magnitude_generation::{EndOfGeneration, InputLayout, MethodChoice, Mtp, Options, Shaping};
        let id = RequestId(9);
        let start = |g: Generation, allowance| match g.start_round(id, allowance, FrontGrant::Plain) {
            Ok(round) => round,
            Err((_, err)) => panic!("start round failed: {err}"),
        };
        let commit = |round: StartedRound, selected: &[TokenId]| {
            let n = round.round_forward().tokens.len();
            let features = FeatureRows::new(vec![0u8; 4 * n].into(), n).unwrap();
            let domain = ResourceDomainId::new("test-k3").unwrap();
            let (reference, boundary) = sharded_feature_ref(domain, &features).unwrap();
            let mut reader = HostFeatureReader::new(Some(&features), Some(boundary));
            let transition = round.prepare_round_transition(
                id, selected, Vec::new(), Some(reference), &mut reader,
            ).unwrap();
            let (g, effects) = round.commit(transition);
            assert!(effects.operations.is_empty());
            g
        };
        for grant in 2..=4 {
            let options = Options {
                vocabulary: 256, max_tokens: 16, context_limit: 64, output_capacity: 16,
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Shaping::default() },
                suppressed_tokens: BTreeSet::new(), stop_tokens: BTreeSet::new(),
                seed: 0, forced_quantum: 0, method: MethodChoice::Mtp { proposals: 3 },
                end_of_generation: EndOfGeneration::Stop, reasoning_budget: None,
            };
            let mut g = Generation::new_with_method(
                vec![TokenId(1)], InputLayout::new(1, vec![]).unwrap(), options, None,
                Arc::new(Mtp::new("test-k3", 3).unwrap().with_deferred_prefill_priming(16)),
            ).unwrap();
            g.resume_at(None).unwrap();
            let RoundStart::Target(prompt) = start(g, 4) else { panic!("expected prefill") };
            let g = commit(prompt, &[TokenId(10)]);
            assert_eq!(g.publication_bound(4), Ok(4));
            assert!(g.can_start_fresh_host_draft(4));
            let RoundStart::Method(mut g, ops) = start(g, 4) else { panic!("expected K3 draft") };
            assert_eq!(mesh_head_width(id, 0, &ops), Some(3));
            let outcome = Outcome::Head {
                proposals: [11, 12, 13].map(|i| Selected::Token(TokenId(i))).to_vec(),
                confidence: Some(vec![0.9, 0.8, 0.7]),
            };
            let tr = g.prepare_method_transition(&ops[0], &outcome).unwrap();
            g.commit_method_transition(tr);
            assert!(!g.can_start_fresh_host_draft(4));
            let RoundStart::Target(round) = start(g, grant) else { panic!("expected target") };
            let expected = [10, 11, 12, 13].map(TokenId);
            assert_eq!(round.round_forward().tokens.as_slice(), &expected[..grant]);
            let g = round.abandon();
            assert!(g.publication_bound(4) == Ok(4));
            assert!(!g.can_start_fresh_host_draft(4));
            assert_eq!(g.detailed_usage().draft_n, 0);
            let RoundStart::Target(retry) = start(g, 4) else { panic!("expected sealed retry") };
            assert_eq!(retry.round_forward().tokens.as_slice(), &expected[..grant]);
            let mut selected = expected[1..grant].to_vec();
            selected.push(TokenId(42));
            let g = commit(retry, &selected);
            let usage = g.detailed_usage();
            assert_eq!((usage.draft_n, usage.draft_n_accepted), (grant - 1, grant - 1));
            assert!(g.can_start_fresh_host_draft(4));
            let RoundStart::Method(_, next) = start(g, 4) else { panic!("expected next K3 draft") };
            let [Operation::Head { tokens, position, .. }] = next.as_slice() else { panic!("expected head") };
            assert_eq!(*position, 1);
            assert_eq!(*tokens, selected);
        }
    }

    #[test]
    fn mesh_r14_mixed_pending_heads_use_the_narrow_wave_then_resume_joint_k3() {
        use magnitude_executor::{Outcome, Selected};
        use magnitude_generation::{EndOfGeneration, InputLayout, MethodChoice, Mtp, Options, Shaping};
        let id = RequestId(9);
        let start = |g: Generation, allowance| match g.start_round(id, allowance, FrontGrant::Plain) {
            Ok(round) => round,
            Err((_, err)) => panic!("start round failed: {err}"),
        };
        let commit = |round: StartedRound, selected: &[TokenId]| {
            let n = round.round_forward().tokens.len();
            let features = FeatureRows::new(vec![0u8; 4 * n].into(), n).unwrap();
            let domain = ResourceDomainId::new("test-k3").unwrap();
            let (reference, boundary) = sharded_feature_ref(domain, &features).unwrap();
            let mut reader = HostFeatureReader::new(Some(&features), Some(boundary));
            let transition = round.prepare_round_transition(
                id, selected, Vec::new(), Some(reference), &mut reader,
            ).unwrap();
            let (g, effects) = round.commit(transition);
            assert!(effects.operations.is_empty());
            g
        };
        let fresh = || {
            let options = Options {
                vocabulary: 256, max_tokens: 16, context_limit: 64, output_capacity: 16,
                sampling: Sampling::Greedy,
                shaping: Shaping { temperature: 0.0, ..Shaping::default() },
                suppressed_tokens: BTreeSet::new(), stop_tokens: BTreeSet::new(),
                seed: 0, forced_quantum: 0, method: MethodChoice::Mtp { proposals: 3 },
                end_of_generation: EndOfGeneration::Stop, reasoning_budget: None,
            };
            let mut g = Generation::new_with_method(
                vec![TokenId(1)], InputLayout::new(1, vec![]).unwrap(), options, None,
                Arc::new(Mtp::new("test-k3", 3).unwrap().with_deferred_prefill_priming(16)),
            ).unwrap();
            g.resume_at(None).unwrap();
            let RoundStart::Target(prompt) = start(g, 4) else { panic!("expected prefill") };
            commit(prompt, &[TokenId(10)])
        };
        let pending = || {
            let RoundStart::Method(mut g, ops) = start(fresh(), 4) else { panic!("expected K3 draft") };
            assert_eq!(mesh_head_width(id, 0, &ops), Some(3));
            let outcome = Outcome::Head {
                proposals: [11, 12, 13].map(|i| Selected::Token(TokenId(i))).to_vec(),
                confidence: Some(vec![0.9, 0.8, 0.7]),
            };
            let tr = g.prepare_method_transition(&ops[0], &outcome).unwrap();
            g.commit_method_transition(tr);
            assert!(!g.can_start_fresh_host_draft(4));
            let RoundStart::Target(target) = start(g, 4) else { panic!("expected prepared target") };
            target.abandon()
        };
        for keep in 0..5 {
            let lanes: [Generation; 5] = std::array::from_fn(|i| if i == keep { fresh() } else { pending() });
            assert!(lanes.iter().all(|g| g.publication_bound(4) == Ok(4)));
            assert!(!K3Wave::can_open(lanes.iter()));
            let grants = [4, 4, 2, 2, 2];
            let mut recovered = Vec::new();
            for (g, width) in lanes.into_iter().zip(grants) {
                let target = match start(g, width) {
                    RoundStart::Target(r) => r,
                    RoundStart::Method(mut g, ops) => {
                        let outcome = Outcome::Head {
                            proposals: (1..width).map(|i| Selected::Token(TokenId(10+i as u32))).collect(),
                            confidence: Some(vec![0.8; width-1]),
                        };
                        let transition = g.prepare_method_transition(&ops[0], &outcome).unwrap();
                        g.commit_method_transition(transition);
                        let RoundStart::Target(r) = start(g, width) else { panic!("narrow draft stalled") };
                        r
                    }
                };
                let n = target.round_forward().tokens.len();
                assert_eq!(n, width);
                let mut selected = target.round_forward().tokens[1..].to_vec();
                selected.push(TokenId(72));
                recovered.push(commit(target, &selected));
            }
            assert!(K3Wave::can_open(recovered.iter()));
        }
    }

    #[test]
    fn mesh_r3_winner_certificate_matches_dense_sampler() {
        // Tie at ids 1 and 33 covers a mask word boundary. Exercise both
        // penalties and masks, including cases where the fast path must fail.
        let mut logits = vec![-3.0; 35];
        logits[1] = 4.0;
        logits[33] = 4.0;
        for mask in [None, Some([2u32, 0]), Some([0, 2]), Some([2, 2])] {
            for seen in [1i32, 2, 33] {
                for penalty in [0.5f32, 1.0, 1.2] {
                    let mut spec = SelectSpec {
                        sampling: Sampling::Greedy, seed: 0, position: 1, domain: 0,
                        mask: mask.map(std::sync::Arc::<[u32]>::from),
                        shaping: magnitude_executor::Shaping {
                            temperature: 0.0, repetition_penalty: penalty,
                            ..Default::default()
                        },
                        history: Some(std::sync::Arc::from([seen, -1])),
                    };
                    let expected = select_token_from_spec(&logits, &spec).unwrap();
                    let valid = mask.is_none_or(|m| m[0] & 2 != 0)
                        && penalty >= 1.0 && (penalty == 1.0 || seen != 1);
                    assert_eq!(spec.accepts_mesh_winner(1), valid);
                    if valid { assert_eq!(expected, TokenId(1)); }
                    spec.shaping.presence_penalty = -0.1;
                    assert!(!spec.accepts_mesh_winner(1));
                    spec.shaping = magnitude_executor::Shaping::default();
                    spec.sampling = Sampling::Categorical;
                    assert!(!spec.accepts_mesh_winner(1));
                }
            }
        }
    }

    #[test]
    fn mesh_r5_stage_cap_covers_prefill_verify_and_single_request_fallback() {
        // No staging keeps the ordinary TP allowances, including wide prefill.
        assert_eq!(512.min(mesh_stage_target_cap(None)), 512);
        // A missing MTP batch path still permits a 16-row staged prefill.
        assert_eq!(512.min(mesh_stage_target_cap(Some(0))), 16);
        assert_eq!(32.min(mesh_stage_target_cap(Some(64))), 16);
        assert_eq!(32.min(mesh_stage_target_cap(Some(9))), 9);
        assert_eq!(7.min(mesh_stage_target_cap(Some(9))), 7);
        assert_eq!(32.min(mesh_stage_target_cap(Some(1))), 1);
    }

    #[test]
    fn mesh_r3_mtp_rotates_ladder_upgrades_without_reordering() {
        let mut totals = [0; 5];
        for round in 0..5 {
            let grants = mesh_mtp_budgets(16, 32, 15, &[15; 5], round, None, false).unwrap();
            let mut expected = vec![4, 4, 4, 2, 2];
            expected.rotate_right(round as usize);
            assert_eq!(grants, expected);
            for (total, rows) in totals.iter_mut().zip(grants) {
                *total += rows;
            }
        }
        assert_eq!(totals, [16; 5]);
    }

    #[test]
    fn mesh_r3_mtp_obeys_head_request_service_and_bank_limits() {
        let caps = [1, 15, 15, 15, 15];
        assert_eq!(mesh_mtp_budgets(16, 12, 15, &caps, 0, None, false).unwrap(), [2, 4, 2, 2, 2]);
        assert_eq!(mesh_mtp_budgets(12, 32, 2, &[2; 5], 0, None, false).unwrap(), [3, 3, 2, 2, 2]);
        assert_eq!(mesh_mtp_budgets(32, 32, 15, &[15; 2], 0, None, false).unwrap(), [8, 8]);
        assert!(mesh_mtp_budgets(9, 32, 15, &caps, 0, None, false).is_none());
        assert!(mesh_mtp_budgets(16, 32, 15, &[15; 6], 0, None, false).is_none());
    }

    /// The owner's wakes, which a test that runs it itself needs none of.
    struct Unwoken;

    impl Wakes for Unwoken {
        fn completion(&self) -> CompletionWake {
            CompletionWake::new(|| {})
        }

        fn publication(&self, _: RequestId, _: PublicationWake) {}

        fn pressure(&self) -> Box<dyn Fn() + Send + Sync> {
            Box::new(|| {})
        }
    }

    /// The bank's slots and its last resize, as an observation reads them.
    fn slots<F: ProgramFamily>(execution: &mut ExecutionOwner<F>) -> (u64, Option<BankResize>) {
        let Ok(WorkerReply::Observed { serving, .. }) = execution.command(WorkerCommand::Observe, 0) else {
            panic!("an observation of a serving owner")
        };
        let experts = serving.experts.expect("a banked load");
        (experts.slots, experts.last_resize)
    }

    /// Run the owner at `events` events (each a flight boundary or an
    /// arrival, which reads memory), from `now`; the clock after.
    fn observe<F: ProgramFamily>(execution: &mut ExecutionOwner<F>, mut now: u64, events: usize) -> u64 {
        for _ in 0..events {
            execution.run(now).unwrap();
            now += 1;
        }
        now
    }

    /// Store the read line of the volume `cache` lies on as the
    /// measurement job measures it: on a device of `backend`'s of its own,
    /// opened outside any ledger as the job's process opens its own, and
    /// charged to its tallies.
    fn store_read_line(backend: seismic::BackendName, cache: &std::path::Path) {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let (device, _) = seismic::testing::open_backend_tallied(&catalog, backend, Default::default()).unwrap();
        let mut measurer =
            seismic::Measurer::new(magnitude_executor::SEARCH_SETTINGS.error_rate, magnitude_executor::MIN_SAMPLE_SECONDS);
        magnitude_executor::assessment::requests::measure(
            &mut measurer,
            &seismic::Charges::tally(&device),
            &KernelCache::measurement_records(cache),
            &magnitude_executor::assessment::Outstanding {
                standing: vec![magnitude_executor::assessment::PointRequest::Storage { directory: cache.to_owned() }],
                loads: Vec::new(),
            },
            magnitude_executor::assessment::requests::JobDeadlines::new(std::time::Instant::now(), std::time::Duration::from_secs(60)),
            &mut |_| Attempt::Proceed,
            &mut |_, _| {},
        )
        .unwrap();
    }

    /// A live load priced on its executor's costs, which every load waits
    /// for, before the job stored the read line its streamed decode is
    /// priced along: its bank is cache, and grows into free memory to its
    /// ceiling before its decode is priced (`ElasticBank::targets`). Once
    /// the measurement job stores the read line and the host asks it to
    /// reprice, the execution owner prices the load again from what is
    /// stored, and the bank shrinks to where its decode's misses stop
    /// falling. On Metal, which every macOS host has: a device that does
    /// not open fails the test.
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "the required figures alone give the costs where the bank moves natively (Metal)")]
    fn a_live_load_grows_its_bank_unpriced_and_reprices_on_newly_stored_figures() {
        let backend = seismic::BackendName::Metal;
        let (mut domain, bindings) = fixtures::banked(backend, 4, 2);
        // Every step's reads lie 2 deep: a bank of 3 of the 4 rows hits them.
        let decode = fixtures::misses_at(2, 100);
        fixtures::count_decode(&mut domain, decode);
        // The pricing: the streamed fixture model planned on this device,
        // its bank and resident plan, its costs kept in a cache that holds
        // the executor's required figures, as a load's has once it plans.
        let cache = tempfile::tempdir().unwrap();
        let (pricing, device) = LoadPricing::fixture(magnitude_executor::platform::DeviceRequest::Backend(backend), true, Some(cache.path().to_owned()));
        crate::execution::store_fixed_costs(device.topology(), device.info(), cache.path());
        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(2),
            decode_tokens: 2,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = Owner::new(domain, bindings, limits, Arc::new(Unwoken)).unwrap();
        // Priced as the load is once its warm-up ends: the costs, no read line.
        owner.measure_load(load_measures(&pricing).unwrap());
        let mut execution = ExecutionOwner::new(owner, Arc::new(Plain), pricing, Arc::default());
        // Memory stays free across the events: the bank grows to its 4
        // rows, its decode unpriced.
        let now = observe(&mut execution, 0, 100);
        let (grown, resize) = slots(&mut execution);
        assert_eq!(grown, 4, "the unpriced bank grew to its ceiling");
        assert!(matches!(resize, Some(BankResize::Grew { from: 2, .. })), "{resize:?}");
        // The measurement job stores the store's read line.
        store_read_line(backend, cache.path());
        assert!(matches!(execution.command(WorkerCommand::Reprice, now), Ok(WorkerReply::Acknowledged)));
        observe(&mut execution, now, 100);
        let (repriced, resize) = slots(&mut execution);
        assert_eq!(repriced, 3, "the repriced bank shrank to where its misses stop falling");
        assert!(matches!(resize, Some(BankResize::Shrank { to: 3, .. })), "{resize:?}");
    }

    /// A load without a bank chains its prompt as a base load does, priced
    /// from the executor's costs as stored (`execution::store_fixed_costs`), through the
    /// path a load's worker prices it (`load_measures`): its prompt group
    /// takes its chunks' places, the plan's chain.
    #[test]
    fn a_dense_load_chains_its_prompt_priced_from_stored_costs() {
        use magnitude_executor::platform::DeviceRequest;
        let (mut domain, mut bindings) = fixtures::chained(DeviceRequest::Automatic);
        let cache = tempfile::tempdir().unwrap();
        let (pricing, device) = LoadPricing::fixture(DeviceRequest::Automatic, false, Some(cache.path().to_owned()));
        crate::execution::store_fixed_costs(device.topology(), device.info(), cache.path());
        let measures = load_measures(&pricing).unwrap();
        assert!(measures.experts.is_none(), "a load without a bank prices no experts");
        domain.measure_load(measures, &mut bindings).unwrap();
        assert_eq!(fixtures::group_places_opened((domain, bindings)), 3, "the group holds its chunks' places");
    }

    #[test]
    fn sharded_categorical_sampling_matches_ordinary_philox_gumbel_and_shaping() {
        use magnitude_executor::Shaping;

        // Reference Philox4x32-10 Gumbel-max matching `sample_rows` bit-for-bit.
        fn reference_sample(logits: &[f32], mask: &[u32], seed: u64, pos: usize) -> u32 {
            let draw = [
                1u32,
                seed as u32,
                (seed >> 32) as u32,
                pos as u32,
                ((pos as u64) >> 32) as u32,
                0u32,
            ];
            let mut best = f32::NEG_INFINITY;
            let mut best_tok = u32::MAX;
            for (tok, &val) in logits.iter().enumerate() {
                if ((mask[tok / 32] >> (tok % 32)) & 1) == 0 {
                    continue;
                }
                let score = gumbel_score(val, tok as u32, &draw);
                if best_tok == u32::MAX
                    || score > best
                    || (score == best && (tok as u32) < best_tok)
                {
                    best = score;
                    best_tok = tok as u32;
                }
            }
            best_tok
        }

        let logits: Vec<f32> = (0..64).map(|i| ((i * 7) % 13) as f32 * 0.25 - 1.5).collect();
        let mask_words: Vec<u32> = vec![0xAAAA_5555, 0xF0F0_0F0F];
        let mut distinct_tokens = std::collections::BTreeSet::new();

        for (seed, pos) in [
            (42u64, 0usize),
            (42u64, 1usize),
            (9999u64, 5usize),
            (0xDEAD_BEEF_CAFE_BABEu64, 17usize),
        ] {
            let spec = SelectSpec {
                sampling: Sampling::Categorical,
                seed,
                position: pos,
                domain: 0,
                mask: Some(Arc::from(mask_words.as_slice())),
                shaping: Shaping::default(),
                history: None,
            };
            let sharded_tok = select_token_from_spec(&logits, &spec).unwrap();
            let expected_tok = reference_sample(&logits, &mask_words, seed, pos);
            assert_eq!(
                sharded_tok.0, expected_tok,
                "seeded Categorical mismatch for seed={seed} pos={pos}"
            );
            // Must respect mask bit.
            let bit = (mask_words[sharded_tok.0 as usize / 32] >> (sharded_tok.0 as usize % 32)) & 1;
            assert_eq!(bit, 1, "selected token {} violates mask", sharded_tok.0);
            distinct_tokens.insert(sharded_tok.0);
        }
        assert!(
            distinct_tokens.len() > 1,
            "seeded Categorical sampling must vary across seeds/positions, not collapse to argmax"
        );

        // Verify top-k = 1 with a unique maximum collapses Categorical to the
        // sole surviving max token.
        let mut unique_logits = logits.clone();
        unique_logits[11] = 10.0;
        let top1_spec = SelectSpec {
            sampling: Sampling::Categorical,
            seed: 12345,
            position: 0,
            domain: 0,
            mask: None,
            shaping: Shaping {
                top_k: 1,
                ..Shaping::default()
            },
            history: None,
        };
        let greedy_spec = SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: 0,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        };
        assert_eq!(
            select_token_from_spec(&unique_logits, &top1_spec).unwrap(),
            select_token_from_spec(&unique_logits, &greedy_spec).unwrap(),
            "top_k = 1 must select the exact greedy argmax token"
        );
    }

    #[test]
    fn sharded_output_buffer_delivers_all_tokens_on_capacity_one_slow_consumer_without_dropping() {
        use magnitude_generation::{DetailedUsage, OutputToken};
        use magnitude_scheduler::publication::Publication;

        let wakes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wakes_clone = Arc::clone(&wakes);
        let (mut sender, mut receiver) = PublicationQueue::bounded(1, move |_| {
            wakes_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        })
        .unwrap();
        sender.began();

        let mut buf = ShardedOutputBuffer::default();
        // Produce 4 token chunks plus a finish before the slow consumer reads.
        for i in 0..4u32 {
            buf.push_output(vec![OutputToken {
                index: i as usize,
                token: TokenId(100 + i),
            }]);
        }
        buf.set_finish(FinishReason::Length, RequestTimings::default());

        // First flush fills the capacity-1 queue with token 0 and buffers 1..4.
        assert_eq!(buf.flush(&mut sender), FlushOutcome::Full);
        assert!(
            buf.take_ready_finish().is_none(),
            "request must NOT complete while unpublished tokens remain buffered"
        );

        // Slow consumer drains one event at a time; each drain frees 1 slot so
        // the next flush publishes the next token with ZERO drops.
        let mut received_tokens = Vec::new();
        let mut completed = false;
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(&waker);
        for _ in 0..16 {
            while let std::task::Poll::Ready(Some(pub_ev)) = receiver.poll_next(&mut cx) {
                match pub_ev {
                    Publication::Output(toks) => {
                        received_tokens.extend(toks.into_iter().map(|t| t.token.0));
                    }
                    Publication::Completed { finish, .. } => {
                        assert_eq!(finish, FinishReason::Length);
                        completed = true;
                    }
                    Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                }
            }
            if completed {
                break;
            }
            if !buf.is_empty() {
                let _ = buf.flush(&mut sender);
            }
            if let Some((finish, timings)) = buf.take_ready_finish() {
                sender.complete(
                    finish,
                    DetailedUsage {
                        prompt_tokens: 0,
                        completion_tokens: 4,
                        cached_tokens: 0,
                        draft_n: 0,
                        draft_n_accepted: 0,
                    },
                    "plain".into(),
                    timings,
                );
                // Re-drain receiver for the final Output + terminal Completed event.
                while let std::task::Poll::Ready(Some(pub_ev)) = receiver.poll_next(&mut cx) {
                    match pub_ev {
                        Publication::Output(toks) => {
                            received_tokens.extend(toks.into_iter().map(|t| t.token.0));
                        }
                        Publication::Completed { finish, .. } => {
                            assert_eq!(finish, FinishReason::Length);
                            completed = true;
                        }
                        Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                    }
                }
                break;
            }
        }
        assert!(completed, "request must complete once all buffered tokens are delivered");
        assert_eq!(
            received_tokens,
            vec![100, 101, 102, 103],
            "capacity-1 slow consumer must receive every token in order with zero drops"
        );
    }

    /// Audit #1 (`m4pedr`): Verify `process_output_credit` clears the credit
    /// gate across MULTIPLE full/drain cycles on a capacity-1 `PublicationQueue`
    /// (without any unrelated wakes), AND verify `Retirement::retire()` wakes
    /// `receiver.retirement()` on BOTH normal completion and cancellation.
    #[test]
    fn sharded_publication_credit_and_retirement_across_multiple_capacity_one_cycles() {
        use magnitude_generation::{DetailedUsage, OutputToken};
        use magnitude_scheduler::publication::{Publication, PublicationWake};
        use std::sync::Mutex;
        use std::task::{Context, Poll, Waker};

        // 1. Success path: 4 tokens through a capacity-1 queue, relying ONLY on
        //    output-credit wakes processed via `process_output_credit`.
        let wakes: Arc<Mutex<Vec<PublicationWake>>> = Arc::new(Mutex::new(Vec::new()));
        let wakes_sink = Arc::clone(&wakes);
        let (mut sender, mut receiver) = PublicationQueue::bounded(1, move |wake| {
            wakes_sink.lock().unwrap().push(wake);
        })
        .unwrap();
        let retirement = receiver.retirement();
        let session_retirement = receiver.retirement();
        sender.began();

        let waker = Waker::noop();
        let mut cx = Context::from_waker(&waker);
        assert!(
            matches!(session_retirement.poll(&waker), Poll::Pending),
            "retirement must stay pending while request is active"
        );

        let mut buf = ShardedOutputBuffer::default();
        for i in 0..4u32 {
            buf.push_output(vec![OutputToken {
                index: i as usize,
                token: TokenId(200 + i),
            }]);
        }
        buf.set_finish(FinishReason::Length, RequestTimings::default());
        assert_eq!(buf.flush(&mut sender), FlushOutcome::Full);

        let mut received = Vec::new();
        for cycle in 0..4 {
            // Consumer drains exactly 1 token -> must emit a fresh OutputCredit wake
            // on EVERY cycle (only possible if `process_output_credit` cleared the
            // previous cycle's credit gate!).
            match receiver.poll_next(&mut cx) {
                Poll::Ready(Some(Publication::Output(toks))) => {
                    received.extend(toks.into_iter().map(|t| t.token.0));
                }
                other => panic!("cycle {cycle}: expected Output, got {other:?}"),
            }
            let mut emitted: Vec<PublicationWake> = std::mem::take(&mut *wakes.lock().unwrap());
            assert_eq!(
                emitted.len(),
                1,
                "cycle {cycle}: draining a full capacity-1 queue must emit exactly 1 credit wake"
            );
            assert!(
                sender.process_output_credit(emitted.pop().unwrap()),
                "cycle {cycle}: process_output_credit must accept and clear credit gate"
            );
            let _ = buf.flush(&mut sender);
        }
        let (finish, timings) = buf
            .take_ready_finish()
            .expect("finish ready after all 4 tokens drained");
        sender.complete(
            finish,
            DetailedUsage {
                prompt_tokens: 0,
                completion_tokens: 4,
                cached_tokens: 0,
                draft_n: 0,
                draft_n_accepted: 0,
            },
            "plain".into(),
            timings,
        );
        retirement.retire();
        assert!(matches!(
            receiver.poll_next(&mut cx),
            Poll::Ready(Some(Publication::Completed {
                finish: FinishReason::Length,
                ..
            }))
        ));
        assert!(
            matches!(session_retirement.poll(&waker), Poll::Ready(())),
            "retirement must be Ready after completion"
        );
        assert_eq!(received, vec![200, 201, 202, 203]);

        // 2. Cancel path: dropping receiver emits Cancelled wake; processing it
        //    and retiring makes `session_retirement` Ready.
        let wakes2: Arc<Mutex<Vec<PublicationWake>>> = Arc::new(Mutex::new(Vec::new()));
        let wakes2_sink = Arc::clone(&wakes2);
        let (sender2, receiver2) = PublicationQueue::bounded(1, move |wake| {
            wakes2_sink.lock().unwrap().push(wake);
        })
        .unwrap();
        let ret2 = receiver2.retirement();
        let sess_ret2 = receiver2.retirement();
        sender2.began();
        drop(receiver2);
        let mut cancel_wakes: Vec<PublicationWake> = std::mem::take(&mut *wakes2.lock().unwrap());
        assert_eq!(cancel_wakes.len(), 1);
        assert!(sender2.process_cancelled(cancel_wakes.pop().unwrap()));
        assert!(matches!(sess_ret2.poll(&waker), Poll::Pending));
        ret2.retire();
        assert!(
            matches!(sess_ret2.poll(&waker), Poll::Ready(())),
            "retirement must be Ready after cancel"
        );
    }

    #[test]
    fn sharded_multi_turn_prefix_reuse_sets_cached_tokens_and_clamps_prefill_checkpoints() {
        use magnitude_family_contracts::InputLayout;
        use magnitude_generation::Options;
        use magnitude_state::{
            BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout,
            HistoryDomainPlan, LayerRef, MeshAdvanceResolution, MeshStateStore, StateStore,
        };
        use seismic::DType;

        // Build a 2-rank CPU MeshStateStore (pure attention, supporting both
        // endpoint and interior forks).
        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let granule = 1u64 << 20;
        let context_capacity = 512usize;
        let mut _devices = Vec::with_capacity(2);
        let mut bindings = Vec::with_capacity(2);
        for _ in 0..2 {
            let (device, tally) = seismic::testing::open_backend_tallied(
                &catalog,
                seismic::BackendName::Cpu,
                Default::default(),
            )
            .expect("open CPU backend");
            let entry: Arc<dyn seismic::memory::Entry> = Arc::new(tally);
            let charges = seismic::PoolCharges::one(
                &device.charges_in(seismic::Contract::DeviceOnly, entry),
            );
            let pool = seismic::Pool::open(
                &charges,
                seismic::Contract::DeviceOnly,
                granule,
                granule,
            )
            .expect("open pool");
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![ComponentDescriptor::new(
                        LayerRef::Target(0),
                        CodecSpec::dense(DType::F16, 64, 64),
                        2,
                    )
                    .unwrap()],
                },
                logical_rows: context_capacity,
            }];
            let (_store, rank_bindings) = StateStore::new(
                &seismic::Charges::tally(&device),
                pool,
                context_capacity,
                context_capacity,
                domains,
                Vec::new(),
                BankCapacity {
                    active: 4,
                    in_flight: 4,
                    retained: 8,
                },
            )
            .expect("create rank store");
            _devices.push(std::rc::Rc::new(device));
            bindings.push(rank_bindings);
        }
        let mut mesh = MeshStateStore::new(bindings).expect("create 2-rank mesh store");
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 16,
            workload_state_bytes: u64::MAX,
        });

        let advance_mesh =
            |mesh: &mut MeshStateStore, seq: MeshSequenceState, rows: usize| -> MeshSequenceState {
                mesh.provision(&seq.demands(rows), 0).unwrap();
                let adv = mesh.prepare_advance(seq, rows).ok().unwrap();
                let MeshAdvanceResolution::Committed(next) = mesh.commit_all(adv).ok().unwrap()
                else {
                    panic!("commit_all must commit");
                };
                next
            };

        let make_gen = |tokens: Vec<u32>, max_tokens: usize| -> Generation {
            use magnitude_executor::Shaping;
            use magnitude_generation::{EndOfGeneration, MethodChoice};
            let prompt: Vec<TokenId> = tokens.into_iter().map(TokenId).collect();
            let layout = InputLayout::new(prompt.len(), vec![]).unwrap();
            let opts = Options {
                max_tokens,
                output_capacity: 64,
                context_limit: context_capacity,
                vocabulary: 16_384,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Shaping::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(prompt, layout, opts, None).unwrap()
        };

        // Turn 1: 100-token prompt with a declared user_branch at 72, generating 4 tokens.
        let turn1_prompt: Vec<u32> = (1000..1100).collect();
        let mut gen1 = make_gen(turn1_prompt.clone(), 4);
        let mut plan1 = admit_sharded_prefix(
            &mut cache,
            &mut gen1,
            PrefixRetention::Retain {
                cache_points: vec![72],
                user_branch: Some(72),
                partition: Some("conv-a".into()),
            },
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert_eq!(gen1.detailed_usage().cached_tokens, 0);
        assert_eq!(plan1.branches, vec![72]);
        assert!(!plan1.prompt_boundary_retained);

        let mut seq1 = plan1.seq;
        let mut next_sample = 5000u32;
        let mut retained_points = Vec::new();
        while gen1.finish_reason().is_none() {
            let allowance = clamped_sharded_round_allowance(
                &gen1,
                plan1.retain,
                &plan1.branches,
                plan1.prompt_boundary_retained,
                cache.thresholds().min_prefix_hit,
                512,
                32,
            );
            let started = match gen1.start_round(RequestId(1), allowance, FrontGrant::Plain) {
                Ok(RoundStart::Target(started)) => started,
                Ok(RoundStart::Method(_, _)) => panic!("expected plain target round"),
                Err((_, err)) => panic!("start_round failed: {err}"),
            };
            let forward_len = started.round_forward().tokens.len();
            let needs_sel = !started.round_forward().selects.is_empty();
            seq1 = advance_mesh(&mut mesh, seq1, forward_len);
            let samples = if needs_sel {
                let tok = TokenId(next_sample);
                next_sample += 1;
                vec![tok]
            } else {
                Vec::new()
            };
            let mut reader = HostFeatureReader::empty();
            let tr = started
                .prepare_round_transition(RequestId(1), &samples, Vec::new(), None, &mut reader)
                .unwrap();
            let (g, _) = started.commit(tr);
            gen1 = g;

            if gen1.finish_reason().is_none() {
                let res = gen1.resident_position();
                if plan1.branches.contains(&res) {
                    plan1.branches.retain(|&b| b > res);
                    let pt = if plan1.user_branch == Some(res) {
                        CachePoint::UserBranch
                    } else {
                        CachePoint::Branch
                    };
                    retain_sharded_checkpoint(&mut cache, &gen1, &seq1, pt, |_| BTreeSet::new(), || 0)
                        .unwrap();
                    retained_points.push((res, pt));
                }
                if !plan1.prompt_boundary_retained && gen1.prompt().len().checked_sub(1) == Some(res) {
                    retain_sharded_checkpoint(
                        &mut cache,
                        &gen1,
                        &seq1,
                        CachePoint::PromptBoundary,
                        |_| BTreeSet::new(),
                        || 0,
                    )
                    .unwrap();
                    plan1.prompt_boundary_retained = true;
                    retained_points.push((res, CachePoint::PromptBoundary));
                }
            }
        }
        retain_sharded_checkpoint(
            &mut cache,
            &gen1,
            &seq1,
            CachePoint::Terminal,
            |_| BTreeSet::new(),
            || 0,
        )
        .unwrap();
        let terminal_pos = gen1.resident_position();
        assert_eq!(
            retained_points,
            vec![(72, CachePoint::UserBranch), (99, CachePoint::PromptBoundary)],
            "prefill chunks must land on both the planned UserBranch and PromptBoundary"
        );
        assert_eq!(terminal_pos, 103); // 100 prompt + 3 fed generated tokens
        mesh.close(seq1);

        // Turn 2: extends Turn 1's prompt + reply with 20 new user tokens in the same partition.
        let mut turn2_prompt = turn1_prompt.clone();
        turn2_prompt.extend(gen1.generated().iter().map(|t| t.0));
        turn2_prompt.extend(9000..9020);
        let mut gen2 = make_gen(turn2_prompt, 2);
        let plan2 = admit_sharded_prefix(
            &mut cache,
            &mut gen2,
            PrefixRetention::Retain {
                cache_points: vec![],
                user_branch: None,
                partition: Some("conv-a".into()),
            },
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert_eq!(
            gen2.detailed_usage().cached_tokens,
            terminal_pos,
            "Turn 2 must reuse Turn 1's cached terminal prefix with cached_tokens > 0"
        );
        assert_eq!(gen2.resident_position(), terminal_pos);
        assert_eq!(plan2.seq.position(), terminal_pos);
        assert!(plan2.source.is_some());
        mesh.close(plan2.seq);

        // Turn 3: different partition must NOT reuse conv-a's cached prefix.
        let mut gen3 = make_gen(turn1_prompt.clone(), 2);
        let plan3 = admit_sharded_prefix(
            &mut cache,
            &mut gen3,
            PrefixRetention::Retain {
                cache_points: vec![],
                user_branch: None,
                partition: Some("conv-b".into()),
            },
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert_eq!(gen3.detailed_usage().cached_tokens, 0);
        assert!(plan3.source.is_none());
        mesh.close(plan3.seq);

        // Clean drop safety: evicting all checkpoints drops all referenced mesh rows.
        cache.evict_all();
        assert_eq!(mesh.referenced_bytes(), 0);
        drop(cache);
        drop(mesh);
    }

    #[test]
    fn sharded_prefix_cache_eviction_recovers_from_kv_and_bank_pressure() {
        use magnitude_artifacts::InputLayout;
        use magnitude_generation::{EndOfGeneration, MethodChoice, Options, Sampling};
        use magnitude_state::{
            BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan,
            LayerRef, MeshAdvanceResolution, MeshStateStore, StateStore,
        };
        use seismic::DType;

        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let granule = 1u64 << 20;
        // Tight history capacity: 128 rows total across slabs, so one 96-row
        // cached prefix plus a second 96-row request exceeds capacity until
        // the idle prefix is evicted.
        let context_capacity = 128usize;
        let mut _devices = Vec::with_capacity(2);
        let mut bindings = Vec::with_capacity(2);
        for _ in 0..2 {
            let (device, tally) = seismic::testing::open_backend_tallied(
                &catalog,
                seismic::BackendName::Cpu,
                Default::default(),
            )
            .expect("open CPU backend");
            let entry: Arc<dyn seismic::memory::Entry> = Arc::new(tally);
            let charges = seismic::PoolCharges::one(
                &device.charges_in(seismic::Contract::DeviceOnly, entry),
            );
            let pool = seismic::Pool::open(
                &charges,
                seismic::Contract::DeviceOnly,
                granule,
                granule,
            )
            .expect("open pool");
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![ComponentDescriptor::new(
                        LayerRef::Target(0),
                        CodecSpec::dense(DType::F16, 64, 64),
                        2,
                    )
                    .unwrap()],
                },
                logical_rows: context_capacity,
            }];
            let (_store, rank_bindings) = StateStore::new(
                &seismic::Charges::tally(&device),
                pool,
                context_capacity,
                context_capacity,
                domains,
                Vec::new(),
                BankCapacity {
                    active: 2,
                    in_flight: 2,
                    retained: 2,
                },
            )
            .expect("create rank store");
            _devices.push(std::rc::Rc::new(device));
            bindings.push(rank_bindings);
        }
        let mut mesh = MeshStateStore::new(bindings).expect("create 2-rank mesh store");
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 16,
            workload_state_bytes: u64::MAX,
        });

        let make_gen = |tokens: Vec<u32>| -> Generation {
            use magnitude_executor::Shaping;
            let prompt: Vec<TokenId> = tokens.into_iter().map(TokenId).collect();
            let layout = InputLayout::new(prompt.len(), vec![]).unwrap();
            let opts = Options {
                max_tokens: 2,
                output_capacity: 16,
                context_limit: context_capacity,
                vocabulary: 16_384,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Shaping::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(prompt, layout, opts, None).unwrap()
        };

        // 1. Retain an idle 96-row prefix checkpoint in `cache` occupying > half of KV slabs.
        let prompt_a: Vec<u32> = (1000..1096).collect();
        let mut gen_a = make_gen(prompt_a);
        let plan_a = admit_sharded_prefix(
            &mut cache,
            &mut gen_a,
            PrefixRetention::Retain {
                cache_points: vec![],
                user_branch: None,
                partition: Some("conv-a".into()),
            },
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        let mut seq_a = plan_a.seq;
        // Advance both gen_a and seq_a to position 96 via one round.
        let started = match gen_a.start_round(RequestId(1), 96, FrontGrant::Plain) {
            Ok(RoundStart::Target(s)) => s,
            Ok(RoundStart::Method(_, _)) => panic!("expected target round"),
            Err((_, err)) => panic!("start_round failed: {err}"),
        };
        let n = started.round_forward().tokens.len();
        mesh.provision(&seq_a.demands(n), 0).unwrap();
        let adv = mesh.prepare_advance(seq_a, n).ok().unwrap();
        let MeshAdvanceResolution::Committed(next_a) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("commit_all must commit");
        };
        seq_a = next_a;
        let mut reader = HostFeatureReader::empty();
        let tr = started
            .prepare_round_transition(RequestId(1), &[TokenId(42)], Vec::new(), None, &mut reader)
            .unwrap();
        let (gen_a, _) = started.commit(tr);
        retain_sharded_checkpoint(
            &mut cache,
            &gen_a,
            &seq_a,
            CachePoint::Terminal,
            |_| BTreeSet::new(),
            || mesh.referenced_bytes(),
        )
        .unwrap();
        mesh.close(seq_a);
        assert!(
            mesh.referenced_bytes() > 0,
            "retained idle checkpoint must hold KV slabs"
        );

        // 2. Admission eviction recovery: simulate bank exhaustion on first `create_fresh`
        //    attempt while an idle checkpoint exists; `admit_sharded_prefix` must evict it
        //    and succeed on retry!
        let mut gen_b = make_gen((2000..2096).collect());
        let mut attempts = 0usize;
        let plan_b = admit_sharded_prefix(
            &mut cache,
            &mut gen_b,
            PrefixRetention::Transient,
            512,
            |_| BTreeSet::new(),
            || {
                attempts += 1;
                if attempts == 1 {
                    Err("create mesh sequence: all 1 recurrent banks have live claims".into())
                } else {
                    mesh.create().map_err(|e| e.to_string())
                }
            },
        )
        .expect("admit_sharded_prefix must evict idle entry and retry on bank exhaustion");
        assert_eq!(attempts, 2, "must retry once after evicting idle entry");
        assert_eq!(
            mesh.referenced_bytes(),
            0,
            "evicted idle checkpoint must release its KV slabs"
        );

        // 3. Step-time KV provision recovery: re-populate an idle 96-row checkpoint,
        //    then attempt to provision 96 rows for `plan_b.seq` (total 192 > 128).
        //    Initial provision fails with a state-pressure error; evicting the idle
        //    entry via `cache.evict_one` recovers and allows provision to succeed!
        let mut seq_c = mesh.create().unwrap();
        mesh.provision(&seq_c.demands(96), 0).unwrap();
        let adv_c = mesh.prepare_advance(seq_c, 96).ok().unwrap();
        let MeshAdvanceResolution::Committed(next_c) = mesh.commit_all(adv_c).ok().unwrap() else {
            panic!("commit_all must commit");
        };
        seq_c = next_c;
        retain_sharded_checkpoint(
            &mut cache,
            &gen_a,
            &seq_c,
            CachePoint::Terminal,
            |_| BTreeSet::new(),
            || mesh.referenced_bytes(),
        )
        .unwrap();
        mesh.close(seq_c);

        let err_msg = mesh
            .provision(&plan_b.seq.demands(96), 0)
            .expect_err("96 cached + 96 active rows must exceed 128-row pool")
            .to_string();
        let wrapped = format!("mesh KV provision: {err_msg}");
        assert!(
            is_sharded_state_pressure_error(&wrapped),
            "provision failure must be classified as state pressure: {wrapped}"
        );
        assert!(
            cache.evict_one(&BTreeSet::new()),
            "idle cached prefix must be evictable"
        );
        mesh.provision(&plan_b.seq.demands(96), 0)
            .expect("provision must succeed after evicting idle cached prefix");

        mesh.close(plan_b.seq);
        cache.evict_all();
        assert_eq!(mesh.referenced_bytes(), 0);
        drop(cache);
        drop(mesh);
    }

    #[test]
    fn sharded_drafter_skips_plain_prefix_cache_and_avoids_method_mismatch() {
        use magnitude_artifacts::InputLayout;
        use magnitude_generation::{EndOfGeneration, Method, MethodChoice, Mtp, Options, Sampling};
        use magnitude_state::{
            BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan,
            LayerRef, MeshAdvanceResolution, MeshStateStore, StateStore,
        };
        use seismic::DType;

        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let granule = 1u64 << 20;
        let context_capacity = 256usize;
        let mut _devices = Vec::with_capacity(2);
        let mut bindings = Vec::with_capacity(2);
        for _ in 0..2 {
            let (device, tally) = seismic::testing::open_backend_tallied(
                &catalog,
                seismic::BackendName::Cpu,
                Default::default(),
            )
            .expect("open CPU backend");
            let entry: Arc<dyn seismic::memory::Entry> = Arc::new(tally);
            let charges = seismic::PoolCharges::one(
                &device.charges_in(seismic::Contract::DeviceOnly, entry),
            );
            let pool = seismic::Pool::open(
                &charges,
                seismic::Contract::DeviceOnly,
                granule,
                granule,
            )
            .expect("open pool");
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![ComponentDescriptor::new(
                        LayerRef::Target(0),
                        CodecSpec::dense(DType::F16, 64, 64),
                        2,
                    )
                    .unwrap()],
                },
                logical_rows: context_capacity,
            }];
            let (_store, rank_bindings) = StateStore::new(
                &seismic::Charges::tally(&device),
                pool,
                context_capacity,
                context_capacity,
                domains,
                Vec::new(),
                BankCapacity {
                    active: 2,
                    in_flight: 2,
                    retained: 4,
                },
            )
            .expect("create rank store");
            _devices.push(std::rc::Rc::new(device));
            bindings.push(rank_bindings);
        }
        let mut mesh = MeshStateStore::new(bindings).expect("create 2-rank mesh store");
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 16,
            workload_state_bytes: u64::MAX,
        });

        let prompt: Vec<TokenId> = (1000..1080).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), vec![]).unwrap();
        let make_opts = |method: MethodChoice| Options {
            max_tokens: 4,
            output_capacity: 16,
            context_limit: context_capacity,
            vocabulary: 16_384,
            stop_tokens: BTreeSet::new(),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: magnitude_executor::Shaping {
                temperature: 0.0,
                ..magnitude_executor::Shaping::default()
            },
            seed: 0,
            forced_quantum: 0,
            method,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };

        let drafter_method: Arc<dyn Method> = Arc::new(Mtp::new("test-mtp", 2).unwrap());

        // Simulate the buggy state we guard against: a Turn-1 drafter generation whose
        // checkpoint was retained into `cache` with `MethodCheckpoint::Plain`.
        let mut turn1_gen = Generation::new_with_method(
            prompt.clone(),
            layout.clone(),
            make_opts(MethodChoice::Mtp { proposals: 2 }),
            None,
            Arc::clone(&drafter_method),
        )
        .unwrap();
        turn1_gen
            .set_prefix_reuse(PrefixReuse::Reusable {
                partition: Some(Arc::from("shared")),
            })
            .unwrap();
        let mut seq = mesh.create().unwrap();
        mesh.provision(&seq.demands(prompt.len()), 0).unwrap();
        let adv = mesh.prepare_advance(seq, prompt.len()).ok().unwrap();
        let MeshAdvanceResolution::Committed(next) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("commit_all must commit");
        };
        seq = next;
        cache
            .retain(
                PrefixPath::of(&turn1_gen),
                prompt.len(),
                CachePoint::Terminal,
                MeshCheckpoint::plain(seq.checkpoint()),
                MethodCheckpoint::Plain,
            )
            .unwrap();
        mesh.close(seq);

        // 1. Proves why `MethodCheckpoint::Plain` is incompatible with a drafter:
        //    attempting to restore a `Plain` checkpoint into an MTP `Generation`
        //    fails immediately!
        let mut turn2_prompt = prompt.clone();
        turn2_prompt.push(TokenId(2000));
        turn2_prompt.push(TokenId(2001));
        let turn2_layout = InputLayout::new(turn2_prompt.len(), vec![]).unwrap();
        let mut failing_drafter_gen = Generation::new_with_method(
            turn2_prompt.clone(),
            turn2_layout.clone(),
            make_opts(MethodChoice::Mtp { proposals: 2 }),
            None,
            Arc::clone(&drafter_method),
        )
        .unwrap();
        let err = failing_drafter_gen
            .resume_at(Some((prompt.len(), &MethodCheckpoint::Plain)))
            .expect_err("restoring Plain checkpoint into drafter method must fail");
        assert!(
            err.contains("does not match") || err.contains("cannot restore"),
            "unexpected error: {err}"
        );

        // 2. With `ShardedExecutionOwner`'s drafter bypass (`PrefixRetention::Transient`),
        //    admission succeeds cleanly at position 0 (matching fresh `head_seq` at 0)
        //    with `retain == false` and `source == None`, never attempting Plain restore
        //    or clamping prefill for prefix cache retention!
        let mut safe_drafter_gen = Generation::new_with_method(
            turn2_prompt,
            turn2_layout,
            make_opts(MethodChoice::Mtp { proposals: 2 }),
            None,
            drafter_method,
        )
        .unwrap();
        let safe_plan = admit_sharded_prefix(
            &mut cache,
            &mut safe_drafter_gen,
            PrefixRetention::Transient,
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .expect("drafter admission with Transient bypass must succeed");
        assert_eq!(safe_drafter_gen.resident_position(), 0);
        assert_eq!(safe_plan.seq.position(), 0);
        assert!(!safe_plan.retain);
        assert!(safe_plan.source.is_none());
        assert!(safe_plan.branches.is_empty());

        mesh.close(safe_plan.seq);
        cache.evict_all();
        drop(cache);
        drop(mesh);
    }

    #[test]
    fn sharded_periodic_checkpoints_align_to_streamed_pass_without_splitting_rounds() {
        use magnitude_artifacts::InputLayout;
        use magnitude_generation::{EndOfGeneration, MethodChoice, Options, Sampling};
        use magnitude_state::{
            BankCapacity, CodecSpec, ComponentDescriptor, HistoryDomainLayout, HistoryDomainPlan,
            LayerRef, MeshStateStore, StateStore,
        };
        use seismic::DType;

        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let granule = 1u64 << 20;
        let context_capacity = 32_768usize;
        let mut _devices = Vec::with_capacity(2);
        let mut bindings = Vec::with_capacity(2);
        for _ in 0..2 {
            let (device, tally) = seismic::testing::open_backend_tallied(
                &catalog,
                seismic::BackendName::Cpu,
                Default::default(),
            )
            .expect("open CPU backend");
            let entry: Arc<dyn seismic::memory::Entry> = Arc::new(tally);
            let charges = seismic::PoolCharges::one(
                &device.charges_in(seismic::Contract::DeviceOnly, entry),
            );
            let pool = seismic::Pool::open(
                &charges,
                seismic::Contract::DeviceOnly,
                granule,
                granule,
            )
            .expect("open pool");
            // Sliding-window domain forces endpoint-only checkpoints
            // (`!seq.supports_unbounded_interior_fork()`).
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Window {
                    rows: 256,
                    components: vec![ComponentDescriptor::new(
                        LayerRef::Target(0),
                        CodecSpec::dense(DType::F16, 64, 64),
                        2,
                    )
                    .unwrap()],
                },
                logical_rows: context_capacity,
            }];
            let (_store, rank_bindings) = StateStore::new(
                &seismic::Charges::tally(&device),
                pool,
                context_capacity,
                context_capacity,
                domains,
                Vec::new(),
                BankCapacity {
                    active: 4,
                    in_flight: 4,
                    retained: 8,
                },
            )
            .expect("create rank store");
            _devices.push(std::rc::Rc::new(device));
            bindings.push(rank_bindings);
        }
        let mesh = MeshStateStore::new(bindings).expect("create 2-rank mesh store");
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(PrefixCacheCapacity {
            max_entries: 32,
            workload_state_bytes: u64::MAX,
        });

        let make_gen = |len: usize| -> Generation {
            let prompt: Vec<TokenId> = (0..len).map(|i| TokenId((i % 1024) as u32)).collect();
            let layout = InputLayout::new(len, vec![]).unwrap();
            let opts = Options {
                max_tokens: 4,
                output_capacity: 16,
                context_limit: context_capacity,
                vocabulary: 16_384,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: magnitude_executor::Shaping {
                    temperature: 0.0,
                    ..magnitude_executor::Shaping::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            Generation::new(prompt, layout, opts, None).unwrap()
        };

        let retain = || PrefixRetention::Retain {
            cache_points: Vec::new(),
            user_branch: None,
            partition: None,
        };

        // 1. Resident sharded (1 place * 512 = 512): responsive 2048-token checkpoints.
        let mut gen_res = make_gen(6700);
        let plan_res = admit_sharded_prefix(
            &mut cache,
            &mut gen_res,
            retain(),
            512,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert!(!plan_res.seq.supports_unbounded_interior_fork());
        assert_eq!(plan_res.branches, vec![2048, 4096, 6144]);
        mesh.close(plan_res.seq);

        // 2. Streamed MoE pass=16 (16 * 512 = 8192): 6.7K prompt fits in 1 pass
        //    with zero interior checkpoints; 27K prompt checkpoints at exact pass
        //    boundaries [8192, 16384, 24576].
        let mut gen_6k7 = make_gen(6700);
        let plan_6k7 = admit_sharded_prefix(
            &mut cache,
            &mut gen_6k7,
            retain(),
            8192,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert!(plan_6k7.branches.is_empty());
        mesh.close(plan_6k7.seq);

        let mut gen_27k = make_gen(27_000);
        let plan_27k = admit_sharded_prefix(
            &mut cache,
            &mut gen_27k,
            retain(),
            8192,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert_eq!(plan_27k.branches, vec![8192, 16384, 24576]);
        mesh.close(plan_27k.seq);

        // 3. Streamed MoE pass=8 (8 * 512 = 4096): 20K prompt checkpoints at
        //    [4096, 8192, 12288, 16384] and takes the EXACT same prefill round
        //    allowances/count as a no-periodic-branch baseline (zero split passes).
        let mut gen_20k = make_gen(20_000);
        let plan_20k = admit_sharded_prefix(
            &mut cache,
            &mut gen_20k,
            retain(),
            4096,
            |_| BTreeSet::new(),
            || mesh.create().map_err(|e| e.to_string()),
        )
        .unwrap();
        assert_eq!(plan_20k.branches, vec![4096, 8192, 12288, 16384]);
        mesh.close(plan_20k.seq);

        let count_prefill_rounds = |prompt_len: usize, pass_tokens: usize, branches: &[usize]| {
            let mut pos = 0usize;
            let mut rounds = Vec::new();
            let prompt_boundary = prompt_len - 1;
            while pos < prompt_boundary {
                let next_branch = branches.iter().copied().find(|&b| b > pos);
                let stop = [next_branch, Some(prompt_boundary)].into_iter().flatten().min().unwrap();
                let step = pass_tokens.min(stop - pos);
                rounds.push(step);
                pos += step;
            }
            rounds
        };
        assert_eq!(
            count_prefill_rounds(20_000, 4096, &plan_20k.branches),
            count_prefill_rounds(20_000, 4096, &[]),
            "pass=8 periodic checkpoints must not split sharded prefill passes"
        );
        assert_eq!(
            count_prefill_rounds(27_000, 8192, &plan_27k.branches),
            count_prefill_rounds(27_000, 8192, &[]),
            "pass=16 periodic checkpoints must not split sharded prefill passes"
        );

        cache.evict_all();
        drop(cache);
        drop(mesh);
    }

    struct TestShardedCleanupDir(std::path::PathBuf);
    impl Drop for TestShardedCleanupDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct TestShardedNoopWake;
    impl std::task::Wake for TestShardedNoopWake {
        fn wake(self: Arc<Self>) {}
    }

    struct TestShardedRecordingWakes;
    impl Wakes for TestShardedRecordingWakes {
        fn completion(&self) -> CompletionWake {
            CompletionWake::new(|| {})
        }
        fn publication(&self, _: RequestId, _: magnitude_scheduler::publication::PublicationWake) {}
        fn pressure(&self) -> Box<dyn Fn() + Send + Sync> {
            Box::new(|| {})
        }
    }

    struct TestShardedMmFixture {
        def: magnitude_family_contracts::ModelDefinition,
        pkg_mm: Arc<magnitude_artifacts::Package>,
        target_path: std::path::PathBuf,
        _cleanup: TestShardedCleanupDir,
    }

    impl TestShardedMmFixture {
        fn write_f32_gguf(path: &std::path::Path, tensors: &[(String, Vec<u64>, f32)]) {
            use magnitude_artifacts::gguf::Encoding;
            use std::io::Write;
            let mut header = Vec::new();
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&0u64.to_le_bytes());
            let mut offset = 0usize;
            for (name, shape, _) in tensors {
                offset = offset.div_ceil(32) * 32;
                push_str(&mut header, name);
                header.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &ext in shape.iter().rev() {
                    header.extend_from_slice(&ext.to_le_bytes());
                }
                header.extend_from_slice(&(Encoding::F32 as u32).to_le_bytes());
                header.extend_from_slice(&(offset as u64).to_le_bytes());
                offset += (shape.iter().product::<u64>() as usize) * 4;
            }
            header.resize(header.len().div_ceil(32) * 32, 0);
            let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
            f.write_all(&header).unwrap();
            let mut written = 0usize;
            for (_, shape, val) in tensors {
                let aligned = written.div_ceil(32) * 32;
                if aligned > written {
                    f.write_all(&vec![0u8; aligned - written]).unwrap();
                    written = aligned;
                }
                let count = shape.iter().product::<u64>() as usize;
                let bytes = val.to_le_bytes();
                let mut buf = Vec::with_capacity(count * 4);
                for _ in 0..count {
                    buf.extend_from_slice(&bytes);
                }
                f.write_all(&buf).unwrap();
                written += count * 4;
            }
            f.flush().unwrap();
        }

        fn new() -> Self {
            use magnitude_artifacts::Package;
            use magnitude_family_contracts::{
                ActivationDType, CellReduction, MergerStage, PositionSampling, VisionDescription,
                VisionLinear, VisionMerger, VisionPositions, VisionPreprocessing, VisionResampling,
                VisionResize, VisionStem, WeightDescriptor,
            };

            let mut def = fixtures::tiny_definition();
            def.decoder.activation_dtype = ActivationDType::F16;
            let hidden = def.decoder.hidden;
            let v_hidden = hidden / 4;
            let stored = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
            def.vision = Some(Box::new(VisionDescription {
                activation_dtype: ActivationDType::F16,
                hidden: v_hidden,
                output_hidden: hidden,
                preprocessing: VisionPreprocessing {
                    resize: VisionResize::PixelBounds {
                        min_pixels: 16,
                        max_pixels: 64,
                    },
                    resampling: VisionResampling::Bicubic,
                    mean: [0.5; 3],
                    std: [0.5; 3],
                    channels: 3,
                    patch: 2,
                    merge: 2,
                },
                stem: VisionStem::Patch {
                    frames: vec![
                        stored("patch.0", &[v_hidden, 3, 2, 2]),
                        stored("patch.1", &[v_hidden, 3, 2, 2]),
                    ],
                    bias: None,
                    positions: Some(VisionPositions {
                        table: stored("position", &[16, v_hidden]),
                        sampling: PositionSampling::AlignedCorners { side: 4 },
                    }),
                    norm: None,
                    registers: None,
                    register_positions: None,
                },
                window: None,
                blocks: Vec::new(),
                merger: VisionMerger {
                    norm: None,
                    reduction: CellReduction::Concatenate,
                    padding: Default::default(),
                    standardize: None,
                    projection_norm: None,
                    stages: vec![MergerStage {
                        linear: VisionLinear {
                            weight: stored("merger.weight", &[hidden, hidden]),
                            bias: None,
                            clamp: None,
                        },
                        norm: None,
                        activation: None,
                    }],
                    feed_forward: None,
                    output_norm: None,
                    framing: None,
                },
            }));

            let manifest_for_weights = fixtures::tiny_manifest(&def);
            let target_tensors: Vec<(String, Vec<u64>, f32)> = manifest_for_weights
                .target
                .tensors
                .iter()
                .map(|t| {
                    let v = if t.name.contains("norm") { 1.0 } else { 0.02 };
                    (t.name.clone(), t.shape.clone(), v)
                })
                .collect();
            let vision_tensors: Vec<(String, Vec<u64>, f32)> = def
                .vision
                .as_ref()
                .unwrap()
                .weights()
                .into_iter()
                .map(|(_, d)| (d.name.clone(), d.shape.clone(), 0.05))
                .collect();

            static UNIQUE_DIR: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let seq = UNIQUE_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "magnitude-sharded-owner-mm-{}-{}-{}",
                std::process::id(),
                seq,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let cleanup = TestShardedCleanupDir(dir.clone());
            let target_path = dir.join("model.gguf");
            let proj_path = dir.join("mmproj.gguf");
            Self::write_f32_gguf(&target_path, &target_tensors);
            Self::write_f32_gguf(&proj_path, &vision_tensors);

            let pkg_mm = Arc::new(Package::open_with_projector(&target_path, &proj_path).unwrap());
            def.artifact_identity = pkg_mm.manifest().identity;
            Self {
                def,
                pkg_mm,
                target_path,
                _cleanup: cleanup,
            }
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        fn prepare_rank_exec_plan(
            rank: usize,
            device: &seismic::Device,
            charges: &seismic::Charges,
            base_draft: Box<magnitude_executor::ExecutionPlanDraft>,
            sharded_def: &magnitude_family_contracts::ModelDefinition,
            sharded_load: &magnitude_executor::ModelLoadPlan,
            rv: magnitude_executor::mesh::RankReadoutVocab,
            pkg: &magnitude_artifacts::Package,
            with_vision: bool,
            context_len: usize,
        ) -> (
            Box<magnitude_executor::StateResourcePlan>,
            std::rc::Rc<magnitude_executor::AttestedPrograms>,
            std::rc::Rc<magnitude_executor::ExecutionPlan>,
            usize,
        ) {
            use magnitude_executor::{
                mesh::{definition_for_readout_prepare, plan_sharded_state},
                AttestedPrograms, ResolvedNumericalProfile, ResourcePlanner, TuningContext,
                TuningSettings, UnpreparedUnits, UnreportedTuning,
            };
            use magnitude_state::KvCodec;
            use std::rc::Rc;

            let state_plan = Box::new(
                plan_sharded_state(
                    sharded_def,
                    sharded_load,
                    KvCodec::Dense,
                    context_len as u64,
                    1u64 << 28,
                )
                .unwrap(),
            );
            let draft = Box::new(
                base_draft
                    .with_sharded_load(sharded_def, sharded_load.clone())
                    .unwrap(),
            );
            let prep_def = Box::new(definition_for_readout_prepare(sharded_def, rv).unwrap());
            let mut attested = AttestedPrograms::prepare_draft(
                &draft,
                charges,
                TuningContext {
                    definition: &prep_def,
                    weights: pkg,
                    observer: &UnreportedTuning,
                    cache: None,
                    numerical_profile: &ResolvedNumericalProfile::standard(),
                    settings: TuningSettings::STANDARD,
                },
                UnpreparedUnits::ServeDefaults,
            )
            .unwrap();
            let max_cells = draft.policy().limits().max_image_cells;
            if rank == 0 && with_vision {
                attested
                    .prepare_vision_graphs(device, draft.load(), sharded_def, max_cells)
                    .unwrap();
            }
            let resources = ResourcePlanner::plan_sharded((*state_plan).clone()).unwrap();
            let exec_plan = Rc::new(draft.admit(resources).unwrap());
            (state_plan, Rc::new(attested), exec_plan, max_cells)
        }

        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        fn build_rank_init(
            scope: &magnitude_executor::memory::ledger::Ledgers,
            rank: usize,
            device: seismic::Device,
            base_draft: Box<magnitude_executor::ExecutionPlanDraft>,
            sharded_def: Box<magnitude_family_contracts::ModelDefinition>,
            sharded_load: Box<magnitude_executor::ModelLoadPlan>,
            rv: magnitude_executor::mesh::RankReadoutVocab,
            pkg: &Arc<magnitude_artifacts::Package>,
            with_vision: bool,
            context_len: usize,
        ) -> Box<magnitude_executor::mesh::ShardedRankInit> {
            use magnitude_executor::{
                mesh::{ShardedRankInit, ShardedVisionRuntime},
                memory::{
                    ledger::{CommittedKind, DeviceLedgers, LoadShape},
                    ClaimDemand,
                },
                platform::ReleaseRate,
                ComponentLoader, DeviceReader, LoadPools, MachineReading, ResidencyStore,
                ResourceDomainId,
            };
            use seismic::Charges;
            use std::rc::Rc;

            let charges = Charges::tally(&device);
            let (state_plan, attested_rc, exec_plan, max_cells) = Self::prepare_rank_exec_plan(
                rank,
                &device,
                &charges,
                base_draft,
                &sharded_def,
                &sharded_load,
                rv,
                pkg.as_ref(),
                with_vision,
                context_len,
            );
            let reader = DeviceReader::open(
                Rc::new(MachineReading::new(Rc::new(
                    seismic::Devices::discover(&[]).unwrap(),
                ))),
                ReleaseRate::of_machine(None),
                Rc::new(device.clone()),
            )
            .unwrap();
            let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_in_rank(
                scope,
                &device,
                Arc::new(LoadShape { stores: Vec::new() }),
                rank as u32,
            ));
            let _own = ledgers.changes().own();
            let pools = LoadPools::open_at(&device, &ledgers, Some(&reading), &exec_plan).unwrap();
            let domain_id = ResourceDomainId::new(format!("owner-mm-{rank}")).unwrap();
            let vision = if rank == 0 && with_vision {
                let vstore = ResidencyStore::for_component(
                    Rc::new(device.clone()),
                    Rc::clone(&attested_rc),
                    (*exec_plan).clone(),
                    domain_id.clone(),
                    &ledgers,
                    pools.clone(),
                )
                .unwrap();
                let loader = ComponentLoader::vision(
                    vstore,
                    Rc::new((*sharded_def).clone()),
                    Arc::clone(pkg),
                )
                .unwrap();
                Some(
                    ShardedVisionRuntime::new(
                        loader,
                        &attested_rc,
                        &sharded_def,
                        domain_id.clone(),
                        max_cells,
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            let host_tables = ledgers
                .changes()
                .back(|c| {
                    ledgers.claim_at(
                        &c,
                        &reading,
                        &device,
                        CommittedKind::Component,
                        ClaimDemand::default(),
                    )
                })
                .unwrap();
            let mut store = ResidencyStore::for_target_without_bank(
                Rc::new(device.clone()),
                Rc::clone(&attested_rc),
                (*exec_plan).clone(),
                domain_id,
                &ledgers,
                pools,
            )
            .unwrap();
            let resident = store
                .load_target_without_bank(
                    &charges,
                    &sharded_def,
                    pkg.as_ref(),
                    &host_tables,
                    Box::new(|_, _| {}),
                )
                .unwrap();
            Box::new(ShardedRankInit {
                rank,
                device,
                definition: *sharded_def,
                load_plan: *sharded_load,
                resident,
                attested: attested_rc,
                state_plan: *state_plan,
                readout_vocab: rv,
                vision,
                drafter: None,
            })
        }

        fn build_executor(&self, with_vision: bool, context_len: usize) -> Box<ShardedMeshExecutor> {
            use magnitude_artifacts::Package;
            use magnitude_cost_model::{
                solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry,
                PlacementInput, WorkloadPrior,
            };
            use magnitude_executor::{
                mesh::{
                    default_sharded_limits, resolve_readout_vocab, shard_model_definition,
                    DeviceGroup, MeshShardPlan,
                },
                platform::{DeviceRequest, ReleaseRate},
                ComponentSelection, ExecutionPath, ExecutionPlanner, PlannedMethod,
            };
            use magnitude_state::KvCodec;
            use seismic::BackendName;

            let hidden = self.def.decoder.hidden;
            let vocab = self.def.decoder.vocabulary;
            let mut local_def = self.def.clone();
            local_def.decoder.context_limit =
                local_def.decoder.context_limit.max(context_len as u64);
            let pkg = if with_vision {
                Arc::clone(&self.pkg_mm)
            } else {
                local_def.vision = None;
                Arc::new(Package::open_without_projector(&self.target_path).unwrap())
            };
            local_def.artifact_identity = pkg.manifest().identity;
            let catalog = seismic::Devices::discover(&[]).unwrap();
            let release = ReleaseRate::of_machine(None);
            let selected_cpu = magnitude_executor::platform::select_device(
                &catalog,
                ExecutionPath::Native,
                DeviceRequest::Backend(BackendName::Cpu),
                &release,
            )
            .unwrap();
            let devices = vec![
                catalog.open(selected_cpu.info.id()).unwrap(),
                catalog.open(selected_cpu.info.id()).unwrap(),
            ];
            let device_group = DeviceGroup::from_devices(devices.clone()).unwrap();
            let dev_cap = DeviceCapability::measured(100e9, 1e12, 4u64 << 30, 5e-6);
            let geom = ModelGeometry::dense(
                hidden,
                128,
                1,
                2,
                local_def.decoder.blocks.len() as u64,
                vocab,
                4.0,
                context_len.min(64) as u64,
            );
            let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
            let mut placement = solve_placement(&PlacementInput::two_device(
                [dev_cap.clone(), dev_cap],
                link,
                geom,
                64 << 20,
                WorkloadPrior::default(),
            ))
            .unwrap();
            assert_eq!(placement.active_devices.len(), 2);
            placement.sublayers.attention.q_head_ranges = vec![
                magnitude_cost_model::IndexRange::new(0, 1),
                magnitude_cost_model::IndexRange::new(1, 2),
            ];
            placement.sublayers.attention.kv_head_ranges = vec![
                magnitude_cost_model::IndexRange::new(0, 1),
                magnitude_cost_model::IndexRange::new(0, 1),
            ];
            placement.sublayers.attention.kv_replicated = true;
            placement.sublayers.vocab.ranges = vec![
                magnitude_cost_model::IndexRange::new(0, vocab / 2),
                magnitude_cost_model::IndexRange::new(vocab / 2, vocab),
            ];
            let mut shard_plan = MeshShardPlan::from_definition(&local_def, &placement).unwrap();
            let base_limits = default_sharded_limits(context_len as u64);
            let resolve_enc = |w: &magnitude_executor::WeightPlan| {
                let info = pkg.target().tensor(&w.descriptor.name).unwrap();
                Ok((info.encoding, None))
            };
            let mut staged = Vec::new();
            for (rank, device) in devices.into_iter().enumerate() {
                let sel = magnitude_executor::platform::select_device(
                    &catalog,
                    ExecutionPath::Native,
                    DeviceRequest::Selector(device.info().selector()),
                    &ReleaseRate::of_machine(None),
                )
                .unwrap();
                let v = rank == 0 && with_vision;
                let mut rank_def = local_def.clone();
                if !v {
                    rank_def.vision = None;
                }
                let mut lim = base_limits;
                if v {
                    lim.max_image_cells = 4;
                    lim.max_images_per_request = 4;
                }
                let base_draft = ExecutionPlanner::prepare(
                    &sel,
                    &pkg.manifest(),
                    &rank_def,
                    ComponentSelection {
                        head: false,
                        vision: v,
                    },
                    ExecutionPath::Native,
                    PlannedMethod::Plain,
                    KvCodec::Dense,
                    lim,
                )
                .unwrap();
                let sharded_def = shard_model_definition(&local_def, &shard_plan, rank).unwrap();
                let sharded_load = base_draft
                    .load()
                    .sliced_for_rank(&shard_plan, rank, &resolve_enc)
                    .unwrap();
                staged.push((
                    rank,
                    device,
                    Box::new(base_draft),
                    Box::new(sharded_def),
                    Box::new(sharded_load),
                ));
            }
            let out_role = magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::Output,
            };
            let out_refs: Vec<_> = staged
                .iter()
                .map(|(_, _, _, _, l)| l.weights().find(|w| w.role == out_role).unwrap())
                .collect();
            let (_, rvs) = resolve_readout_vocab(&mut shard_plan, &out_refs, |r, s, e| {
                out_refs[r].resident.can_slice_leading(&out_refs[r].shape, s, e)
            })
            .unwrap();
            let ledgers_scope = magnitude_executor::memory::ledger::Ledgers::new();
            let mut inits = Vec::new();
            for ((rank, device, base_draft, sharded_def, sharded_load), rv) in
                staged.into_iter().zip(rvs)
            {
                let init = Self::build_rank_init(
                    &ledgers_scope,
                    rank,
                    device,
                    base_draft,
                    sharded_def,
                    sharded_load,
                    rv,
                    &pkg,
                    with_vision,
                    context_len,
                );
                inits.push(*init);
            }
            Box::new(
                ShardedMeshExecutor::load(device_group, shard_plan, inits, context_len).unwrap(),
            )
        }

        fn make_vision_input(&self, pixel_base: f32) -> magnitude_family_contracts::PreparedVisionInput {
            use magnitude_artifacts::media::{DType, PreparedTensor};
            use magnitude_family_contracts::{
                PreparedVisionInput, VisionPositionBlend, VisionSpatialControls,
            };

            let pixels = PreparedTensor::new(
                "pixel_values".into(),
                DType::F32,
                vec![4, 24],
                (0..(4 * 24))
                    .flat_map(|i| ((i as f32) * 0.1 + pixel_base).to_le_bytes())
                    .collect(),
            )
            .unwrap();
            let spatial = VisionSpatialControls::new(
                (0..4).collect(),
                vec![[0, 0], [0, 1], [1, 0], [1, 1]],
                Some(VisionPositionBlend {
                    indices: std::array::from_fn(|k| vec![k as i32; 4]),
                    coefficients: std::array::from_fn(|_| vec![0.25; 4]),
                }),
                Vec::new(),
            )
            .unwrap();
            PreparedVisionInput::new(&self.def, [1, 2, 2], pixels, spatial).unwrap()
        }

        fn make_options(&self, max_tokens: usize, context_limit: usize) -> magnitude_generation::Options {
            use magnitude_generation::{EndOfGeneration, MethodChoice, Options};

            Options {
                max_tokens,
                output_capacity: 8,
                context_limit,
                vocabulary: self.def.decoder.vocabulary as usize,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: magnitude_executor::Shaping {
                    temperature: 0.0,
                    ..magnitude_executor::Shaping::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            }
        }
    }

    #[test]
    fn sharded_execution_owner_accepts_multimodal_when_vision_enabled_and_rejects_otherwise() {
        use magnitude_artifacts::{BoundaryRule, InputLayout, InputSpan};
        use magnitude_family_contracts::{PreparedModelInput, TokenPlan};
        use magnitude_generation::GenerationSeed;
        use magnitude_scheduler::publication::Publication;
        use std::collections::BTreeMap;
        use std::task::{Context, Poll};

        let fixture = TestShardedMmFixture::new();
        let img = fixture.make_vision_input(0.5);
        let mut vision_map = BTreeMap::new();
        vision_map.insert("img-0".to_owned(), img);
        let tokens = vec![TokenId(1), TokenId(5), TokenId(9)];
        let layout = InputLayout::new(
            tokens.len(),
            vec![InputSpan {
                start: 1,
                end: 2,
                identity: "img-0".into(),
                boundaries: BoundaryRule::Causal,
                language_history: false,
            }],
        )
        .unwrap();
        let mm_input = PreparedModelInput::new(
            &fixture.def,
            TokenPlan::new(tokens.clone(), layout.clone()).unwrap(),
            vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]],
            tokens.len(),
            vec![0, 1, 2, 3],
            vision_map,
        )
        .unwrap();

        let service_limits = || ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let make_seed = || {
            GenerationSeed::new(
                tokens.clone(),
                layout.clone(),
                fixture.make_options(2, 256),
                None,
            )
            .unwrap()
        };

        // 1. Text-only ShardedExecutionOwner rejects multimodal admission.
        {
            let exec = fixture.build_executor(false, 256);
            assert!(!exec.supports_vision());
            let mut owner = ShardedExecutionOwner::new(
                exec,
                Arc::new(Plain),
                service_limits(),
                Arc::new(TestShardedRecordingWakes),
                16 << 20,
                4,
            );
            let reply = owner
                .command(
                    WorkerCommand::Admit(AdmitRequest {
                        seed: make_seed(),
                        input: mm_input.clone(),
                        retention: PrefixRetention::Transient,
                        output_capacity: 8,
                    }),
                    0,
                )
                .unwrap();
            assert!(
                matches!(
                    reply,
                    WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::Input(_)))
                ),
                "text-only ShardedExecutionOwner must refuse multimodal input"
            );
        }

        // 2. Vision-enabled ShardedExecutionOwner accepts multimodal admission and completes.
        {
            let exec = fixture.build_executor(true, 256);
            assert!(exec.supports_vision());
            let mut owner = ShardedExecutionOwner::new(
                exec,
                Arc::new(Plain),
                service_limits(),
                Arc::new(TestShardedRecordingWakes),
                16 << 20,
                4,
            );
            let reply = owner
                .command(
                    WorkerCommand::Admit(AdmitRequest {
                        seed: make_seed(),
                        input: mm_input,
                        retention: PrefixRetention::Transient,
                        output_capacity: 8,
                    }),
                    0,
                )
                .unwrap();
            let WorkerReply::Admitted { mut receiver, .. } = reply else {
                panic!("vision-enabled ShardedExecutionOwner must admit multimodal input");
            };
            let waker = Waker::from(Arc::new(TestShardedNoopWake));
            let mut cx = Context::from_waker(&waker);
            let mut generated = Vec::new();
            let mut completed = false;
            for _ in 0..16 {
                owner.run(0).unwrap();
                while let Poll::Ready(Some(pub_item)) = receiver.poll_next(&mut cx) {
                    match pub_item {
                        Publication::Output(toks) => generated.extend(toks),
                        Publication::Completed { finish, .. } => {
                            assert_eq!(finish, FinishReason::Length);
                            completed = true;
                        }
                        Publication::Failed(err) => panic!("multimodal request failed: {err:?}"),
                    }
                }
                if completed {
                    break;
                }
            }
            assert!(completed, "multimodal request must complete cleanly");
            assert_eq!(generated.len(), 2, "must generate 2 tokens");
        }
    }

    #[test]
    fn sharded_execution_owner_validates_multimodal_prefix_cache_layout_and_coordinates() {
        use magnitude_artifacts::{BoundaryRule, InputLayout, InputSpan, PromptCoordinates};
        use magnitude_family_contracts::{PreparedModelInput, TokenPlan};
        use magnitude_generation::GenerationSeed;
        use magnitude_scheduler::publication::Publication;
        use std::collections::BTreeMap;
        use std::task::{Context, Poll};

        let fixture = TestShardedMmFixture::new();
        let exec = fixture.build_executor(true, 2048);
        assert!(exec.supports_vision());
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(512),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            16,
        );

        let prompt_len = 72usize;
        let tokens: Vec<TokenId> = (0..prompt_len)
            .map(|i| TokenId(((i % 13) + 1) as u32))
            .collect();
        let source_boundaries: Vec<usize> = (0..=prompt_len).collect();
        let img = fixture.make_vision_input(0.5);

        let build_mm = |identity: Option<(&str, usize)>,
                        coords: Vec<[i32; 3]>,
                        continuation: usize| {
            let mut vision_map = BTreeMap::new();
            let spans = match identity {
                Some((id, start)) => {
                    vision_map.insert(id.to_owned(), img.clone());
                    vec![InputSpan {
                        start,
                        end: start + 1,
                        identity: id.into(),
                        boundaries: BoundaryRule::Causal,
                        language_history: false,
                    }]
                }
                None => Vec::new(),
            };
            let layout = InputLayout::new(prompt_len, spans).unwrap();
            let input = PreparedModelInput::new(
                &fixture.def,
                TokenPlan::new(tokens.clone(), layout.clone()).unwrap(),
                coords,
                continuation,
                source_boundaries.clone(),
                vision_map,
            )
            .unwrap();
            let seed = GenerationSeed::with_coordinates(
                tokens.clone(),
                layout,
                input.prompt_coordinates(),
                fixture.make_options(2, 2048),
                None,
            )
            .unwrap();
            (input, seed)
        };

        let linear_coords: Vec<[i32; 3]> = (0..prompt_len).map(|i| [i as i32; 3]).collect();
        let (base_input, base_seed) =
            build_mm(Some(("img-a", 10)), linear_coords.clone(), prompt_len);

        // 1. Admission must refuse mismatched seed vs input layout or coordinates.
        let (diff_layout_input, _) =
            build_mm(Some(("img-b", 10)), linear_coords.clone(), prompt_len);
        assert!(
            matches!(
                owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed: GenerationSeed::with_coordinates(
                                base_seed.prompt().to_vec(),
                                base_seed.layout().clone(),
                                base_seed.coordinates().clone(),
                                fixture.make_options(2, 2048),
                                None,
                            )
                            .unwrap(),
                            input: diff_layout_input,
                            retention: PrefixRetention::Transient,
                            output_capacity: 8,
                        }),
                        0,
                    )
                    .unwrap(),
                WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::Input(_)))
            ),
            "Admit must refuse input whose multimodal layout differs from GenerationSeed"
        );

        let mut shifted_coords = linear_coords.clone();
        shifted_coords[10] = [10, 42, 7];
        let (diff_coords_input, diff_coords_seed) =
            build_mm(Some(("img-a", 10)), shifted_coords.clone(), prompt_len);
        assert!(
            matches!(
                owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed: GenerationSeed::with_coordinates(
                                base_seed.prompt().to_vec(),
                                base_seed.layout().clone(),
                                base_seed.coordinates().clone(),
                                fixture.make_options(2, 2048),
                                None,
                            )
                            .unwrap(),
                            input: diff_coords_input.clone(),
                            retention: PrefixRetention::Transient,
                            output_capacity: 8,
                        }),
                        0,
                    )
                    .unwrap(),
                WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::Input(_)))
            ),
            "Admit must refuse input whose prompt coordinates differ from GenerationSeed"
        );

        let diff_cont_seed = GenerationSeed::with_coordinates(
            tokens.clone(),
            base_seed.layout().clone(),
            PromptCoordinates::new(linear_coords.clone(), prompt_len + 100).unwrap(),
            fixture.make_options(2, 2048),
            None,
        )
        .unwrap();
        assert!(
            matches!(
                owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed: diff_cont_seed,
                            input: base_input.clone(),
                            retention: PrefixRetention::Transient,
                            output_capacity: 8,
                        }),
                        0,
                    )
                    .unwrap(),
                WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::Input(_)))
            ),
            "Admit must refuse input whose continuation coordinate differs from GenerationSeed"
        );

        assert!(
            matches!(
                owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed: base_seed,
                            input: PreparedModelInput::continuation_only(),
                            retention: PrefixRetention::Transient,
                            output_capacity: 8,
                        }),
                        0,
                    )
                    .unwrap(),
                WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::Input(_)))
            ),
            "Admit must refuse continuation_only input against multimodal seed spans"
        );

        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        let retain_mm = || PrefixRetention::Retain {
            cache_points: Vec::new(),
            user_branch: None,
            partition: Some("mm-part".into()),
        };

        let mut run_to_completion =
            |owner: &mut ShardedExecutionOwner,
             seed: GenerationSeed,
             input: PreparedModelInput|
             -> (usize, Vec<OutputToken>) {
                let WorkerReply::Admitted {
                    request,
                    mut receiver,
                } = owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed,
                            input,
                            retention: retain_mm(),
                            output_capacity: 8,
                        }),
                        0,
                    )
                    .unwrap()
                else {
                    panic!("expected admission");
                };
                let cached = match owner.command(WorkerCommand::Status { request }, 0).unwrap() {
                    WorkerReply::Status(Some(snap)) => snap.cached_tokens,
                    _ => panic!("unexpected status reply"),
                };
                let mut outs = Vec::new();
                let mut completed = false;
                for _ in 0..32 {
                    owner.run(0).unwrap();
                    while let Poll::Ready(Some(pub_item)) = receiver.poll_next(&mut cx) {
                        match pub_item {
                            Publication::Output(toks) => outs.extend(toks),
                            Publication::Completed { .. } => completed = true,
                            Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                        }
                    }
                    if completed {
                        break;
                    }
                }
                assert!(completed, "request must complete cleanly");
                (cached, outs)
            };

        // 2. Retain base multimodal request into `prefix_cache`.
        let (base_input_1, base_seed_1) =
            build_mm(Some(("img-a", 10)), linear_coords.clone(), prompt_len);
        let (cached_first, _) = run_to_completion(&mut owner, base_seed_1, base_input_1);
        assert_eq!(cached_first, 0);

        // 3. Different multimodal overlay/layout identity or position must NOT reuse cached KV.
        let (other_id_input, other_id_seed) =
            build_mm(Some(("img-other", 10)), linear_coords.clone(), prompt_len);
        let (cached_other_id, _) = run_to_completion(&mut owner, other_id_seed, other_id_input);
        assert_eq!(
            cached_other_id, 0,
            "different multimodal image identity must not reuse retained prefix"
        );

        let (text_only_input, text_only_seed) = build_mm(None, linear_coords.clone(), prompt_len);
        let (cached_text_only, _) = run_to_completion(&mut owner, text_only_seed, text_only_input);
        assert_eq!(
            cached_text_only, 0,
            "text-only layout must not reuse multimodal retained prefix"
        );

        // 4. Same tokens and layout, different coordinates must NOT reuse cached KV.
        let (cached_diff_coords, _) =
            run_to_completion(&mut owner, diff_coords_seed, diff_coords_input);
        assert_eq!(
            cached_diff_coords, 0,
            "different multimodal prompt coordinates must not reuse retained prefix"
        );

        // 5. Exact matching multimodal tokens + layout + coordinates MUST reuse retained KV.
        let (match_input, match_seed) =
            build_mm(Some(("img-a", 10)), linear_coords, prompt_len);
        let (cached_match, _) = run_to_completion(&mut owner, match_seed, match_input);
        assert!(
            cached_match > 0,
            "identical multimodal tokens/layout/coordinates should hit prefix cache (got {cached_match})"
        );
    }

    #[test]
    fn sharded_execution_owner_quarantine_settles_active_and_refuses_new_admits() {
        use magnitude_artifacts::InputLayout;
        use magnitude_executor::DeviceError;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::GenerationSeed;
        use magnitude_scheduler::publication::Publication;
        use std::task::{Context, Poll};

        struct QuarantiningTestExecutor {
            inner: Box<ShardedMeshExecutor>,
            fail_on_step: bool,
            quarantined: bool,
        }

        impl ShardedExecutorOps for QuarantiningTestExecutor {
            fn is_quarantined(&self) -> bool {
                self.quarantined || self.inner.is_quarantined()
            }
            fn hidden(&self) -> u64 {
                self.inner.hidden()
            }
            fn supports_vision(&self) -> bool {
                self.inner.supports_vision()
            }
            fn encode_vision(
                &mut self,
                prepared: &magnitude_family_contracts::PreparedVisionInput,
            ) -> Result<Vec<u8>, String> {
                self.inner.encode_vision(prepared)
            }
            fn supports_drafter(&self) -> bool {
                self.inner.supports_drafter()
            }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
                self.inner.drafter_domain_id()
            }
            fn mesh_state_occupied_bytes(&self) -> u64 {
                self.inner.mesh_state_occupied_bytes()
            }
            fn reclaim_state_pools(&mut self) -> u64 {
                self.inner.reclaim_state_pools()
            }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.inner.reclaim_under_pressure()
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> {
                self.inner.store_allocations()
            }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> {
                self.inner.observe_memory()
            }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
                self.inner.create_sequence()
            }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
                self.inner.create_head_sequence()
            }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                operation: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                self.inner.step_drafter(head_seq, operation)
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                target_position: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                self.inner
                    .reconcile_head_sequence(head_seq, target_position)
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                if self.fail_on_step {
                    self.quarantined = true;
                    return Err((
                        seq,
                        "simulated uncertain whole-step submission fault".into(),
                    ));
                }
                self.inner.step_verify_with_conditioning(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    committed,
                    acceptable,
                    out_rows,
                    collect_full_logits,
                    capture_features,
                    launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(advance, accepted)
            }
            fn abort_verify(
                &mut self,
                advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(advance)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (MeshSequenceState, magnitude_executor::MeshStepOutput),
                (MeshSequenceState, String),
            > {
                if self.fail_on_step {
                    self.quarantined = true;
                    return Err((
                        seq,
                        "simulated uncertain whole-step submission fault".into(),
                    ));
                }
                self.inner.step_tokens_with_work_recoverable(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    collect_full_logits,
                    launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let inner = fixture.build_executor(false, 64);
        let fault_exec = Box::new(QuarantiningTestExecutor {
            inner,
            fail_on_step: true,
            quarantined: false,
        });
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            fault_exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );

        let make_req = |start_tok: u32| {
            let prompt: Vec<TokenId> = (start_tok..start_tok + 4).map(TokenId).collect();
            let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
            GenerationSeed::new(prompt, layout, fixture.make_options(2, 64), None).unwrap()
        };

        let WorkerReply::Admitted {
            receiver: mut rx1, ..
        } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_req(1),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 8,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("first request must be admitted before fault");
        };
        let WorkerReply::Admitted {
            receiver: mut rx2, ..
        } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_req(5),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 8,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("second request must be admitted before fault");
        };

        let cause = owner
            .run(0)
            .expect_err("quarantined step must return terminal UnloadCause");
        assert!(
            matches!(cause, UnloadCause::DeviceLost { ref reason } if reason.contains("uncertain"))
        );

        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        for (idx, rx) in [(1, &mut rx1), (2, &mut rx2)] {
            match rx.poll_next(&mut cx) {
                Poll::Ready(Some(Publication::Failed(RequestError::Device(DeviceError::Lost(
                    reason,
                ))))) => {
                    assert!(reason.contains("uncertain"), "req {idx}: {reason}");
                }
                other => panic!("req {idx} expected DeviceLost failure, got {other:?}"),
            }
            assert!(
                matches!(rx.poll_next(&mut cx), Poll::Ready(None)),
                "req {idx} stream must terminate cleanly after quarantine settlement"
            );
        }

        // Drop check: quarantine_unload dropped the executor handle cleanly.
        assert!(owner.executor.is_none(), "quarantine_unload must drop executor handle");

        // Subsequent run(), Observe, and Admit must all stay permanently refused/unloaded.
        assert!(matches!(
            owner.run(0),
            Err(UnloadCause::DeviceLost { .. })
        ));
        assert!(owner.command(WorkerCommand::Observe, 0).is_err());
        let refused = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_req(10),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 8,
                }),
                0,
            )
            .unwrap();
        assert!(matches!(
            refused,
            WorkerReply::AdmissionRefused(AdmissionError::Refused(RequestError::WorkerClosed))
        ));
    }

    #[test]
    fn sharded_execution_owner_stop_drains_buffered_tokens_status_observe_and_memory_pressure() {
        use magnitude_artifacts::InputLayout;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::GenerationSeed;
        use magnitude_scheduler::publication::Publication;
        use std::task::{Context, Poll};

        let fixture = TestShardedMmFixture::new();
        let exec = fixture.build_executor(false, 256);
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );

        // Observe returns group_places == 1.
        let WorkerReply::Observed { serving, .. } =
            owner.command(WorkerCommand::Observe, 0).unwrap()
        else {
            panic!("Observe must return Observed");
        };
        assert_eq!(serving.group_places.get(), 1);

        // output_capacity = 1 so step 1 fills queue, step 2 buffers into req.output (OutputBlocked).
        let prompt: Vec<TokenId> = (1..=4).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let seed = GenerationSeed::new(prompt, layout.clone(), fixture.make_options(4, 256), None).unwrap();
        let WorkerReply::Admitted { request, mut receiver } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed,
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 1,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("Admit must succeed");
        };

        owner.run(0).unwrap();
        owner.run(1).unwrap();
        let snap = match owner.command(WorkerCommand::Status { request }, 2).unwrap() {
            WorkerReply::Status(Some(snap)) => snap,
            _ => {
                let waker = Waker::from(Arc::new(TestShardedNoopWake));
                let mut cx = Context::from_waker(&waker);
                let mut items = Vec::new();
                while let Poll::Ready(Some(item)) = receiver.poll_next(&mut cx) {
                    items.push(format!("{item:?}"));
                }
                panic!("Status must return snapshot for active OutputBlocked request, receiver={items:?}");
            }
        };
        assert_eq!(snap.status, Status::OutputBlocked);

        // Stop while PublicationQueue is full must retain request until buffered tokens drain.
        assert!(matches!(
            owner.command(WorkerCommand::Stop { request }, 3).unwrap(),
            WorkerReply::Acknowledged
        ));
        let WorkerReply::Status(Some(after_stop)) =
            owner.command(WorkerCommand::Status { request }, 4).unwrap()
        else {
            panic!("request with buffered tokens after Stop must stay active until drained");
        };
        assert_eq!(after_stop.status, Status::OutputBlocked);

        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        let mut collected = Vec::new();
        let mut finished = None;
        for step in 5..12 {
            while let Poll::Ready(Some(item)) = receiver.poll_next(&mut cx) {
                match item {
                    Publication::Output(toks) => collected.extend(toks),
                    Publication::Completed { finish, timings, .. } => {
                        finished = Some((finish, timings));
                    }
                    Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                }
            }
            if finished.is_some() {
                break;
            }
            owner.run(step).unwrap();
        }
        let (finish, _timings) = finished.expect("Stop must complete once buffered tokens drain");
        assert_eq!(finish, FinishReason::Cancelled);
        assert!(
            collected.len() >= 2,
            "all generated+buffered tokens must drain without loss after Stop (got {})",
            collected.len()
        );
        assert!(matches!(
            owner.command(WorkerCommand::Status { request }, 13).unwrap(),
            WorkerReply::Status(None)
        ));

        // Retain a closed request and verify Stop retains CachePoint::Terminal + MemoryPressure evicts it.
        let prompt2: Vec<TokenId> = (0..72).map(|i| TokenId(((i % 13) + 1) as u32)).collect();
        let layout2 = InputLayout::new(prompt2.len(), Vec::new()).unwrap();
        let seed2 = GenerationSeed::new(prompt2, layout2, fixture.make_options(4, 256), None).unwrap();
        let WorkerReply::Admitted { request: req2, receiver: rx2 } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: seed2,
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Retain {
                        cache_points: Vec::new(),
                        user_branch: None,
                        partition: Some("stop-retain".into()),
                    },
                    output_capacity: 1,
                }),
                14,
            )
            .unwrap()
        else {
            panic!("Admit retained request must succeed");
        };
        owner.run(15).unwrap();
        drop(rx2);
        owner.command(WorkerCommand::Stop { request: req2 }, 16).unwrap();
        assert!(
            owner.prefix_cache.len() >= 1,
            "Stop with closed receiver must retain terminal prefix checkpoint"
        );
        owner.event(Event::MemoryPressure, 17);
        assert_eq!(
            owner.prefix_cache.len(),
            0,
            "MemoryPressure must evict idle unheld prefix cache entries"
        );
    }

    #[test]
    fn sharded_round_allowance_grants_decode_proposals_after_prefill() {
        use magnitude_generation::{
            EndOfGeneration, InputLayout, MethodChoice, Mtp, Options, Sampling, Shaping,
        };

        let prompt: Vec<TokenId> = (1..=8).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let opts = Options {
            vocabulary: 256,
            max_tokens: 16,
            context_limit: 64,
            output_capacity: 16,
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            suppressed_tokens: BTreeSet::new(),
            stop_tokens: BTreeSet::new(),
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Mtp { proposals: 2 },
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };
        let mtp: Arc<dyn Method> = Arc::new(Mtp::new("test-mtp", 2).unwrap());
        let mut generation = Generation::new_with_method(prompt, layout, opts, None, mtp).unwrap();
        generation.resume_at(None).unwrap();

        // Prefill round uses max_prefill_tokens.
        let prefill_allowance =
            clamped_sharded_round_allowance(&generation, false, &[], false, 64, 512, 32);
        assert_eq!(prefill_allowance, 512);
        let prefill_round =
            match generation.start_round(RequestId(1), prefill_allowance, FrontGrant::Plain) {
                Ok(RoundStart::Target(started)) => started,
                Ok(RoundStart::Method(_, _)) => panic!("prefill must start a target round"),
                Err((_, err)) => panic!("prefill start_round failed: {err}"),
            };
        let features = FeatureRows::new(
            (0u32..8)
                .flat_map(|row| row.to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
            8,
        )
        .unwrap();
        let domain = magnitude_executor::ResourceDomainId::new("test-mtp-features").unwrap();
        let (feat_ref, boundary_ref) = sharded_feature_ref(domain, &features).unwrap();
        assert!(
            feat_ref.boundary().is_some(),
            "sharded_feature_ref must attach an independently owned boundary feature"
        );
        let mut reader = HostFeatureReader::new(Some(&features), Some(boundary_ref.clone()));
        // Reading the boundary ref at (0, 1) must return the chunk's final row (row 7), not row 0.
        let boundary_span = FeatureSpan::new(boundary_ref, 0, 1).unwrap();
        let read_boundary = reader.read(&boundary_span).unwrap();
        assert_eq!(read_boundary.bytes(), &7u32.to_le_bytes());

        let tr = prefill_round
            .prepare_round_transition(
                RequestId(1),
                &[TokenId(42)],
                Vec::new(),
                Some(feat_ref),
                &mut reader,
            )
            .unwrap();
        let (post_prefill, _) = prefill_round.commit(tr);
        assert_eq!(post_prefill.resident_position(), post_prefill.prompt().len());

        // Steady-state decode must grant max_decode_tokens (not 1), so a positive
        // fixed draft budget actually produces proposals after prefill.
        let decode_allowance =
            clamped_sharded_round_allowance(&post_prefill, false, &[], false, 64, 512, 32);
        assert_eq!(decode_allowance, 32);

        match post_prefill.start_round(RequestId(1), decode_allowance, FrontGrant::Plain) {
            Ok(RoundStart::Method(_, ops)) => {
                assert!(
                    !ops.is_empty(),
                    "MTP method must emit drafting operations when decode allowance > 1"
                );
            }
            Ok(RoundStart::Target(_)) => {
                panic!(
                    "steady-state decode with MTP proposals=2 must draft, not collapse to 0 proposals"
                );
            }
            Err((_, err)) => panic!("decode start_round failed: {err}"),
        }
    }

    /// Regression test (BUG-058): `ShardedExecutionOwner` with deferred prefill
    /// priming keeps rank-0 `head_seq` locked in step with `DrafterState` across:
    /// 1. Single-chunk multi-token prefill (`prompt_len = 70` -> primed `0..69`)
    ///    for BOTH `DFlash` (DFlash2) and embedded `Mtp`, followed by multiple
    ///    speculative draft + verify + partial-acceptance decode steps;
    /// 2. Multi-chunk prefill (`prompt_len = 140`, chunked `64 + 64 + 12` with
    ///    `max_entry_rows = 32` -> multi-flush priming `0 -> 32 -> 64 -> 96 ->
    ///    128 -> 139`), followed by speculative decode;
    /// 3. Structural guard: a misconfigured non-deferred drafter `Method` is
    ///    rejected cleanly BEFORE desyncing `head_seq`, retiring both `seq` and
    ///    `head_seq` with zero leaked sequence handles.
    #[test]
    fn sharded_owner_deferred_prefill_priming_dflash2_and_mtp_multi_chunk_speculative_decode() {
        use magnitude_artifacts::InputLayout;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::{
            DFlash, EndOfGeneration, GenerationSeed, MethodChoice, Mtp, Options, Sampling, Shaping,
        };
        use magnitude_scheduler::publication::Publication;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::{Context, Poll, Waker};

        struct StrictDrafterHarness {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            head_store: std::rc::Rc<magnitude_state::StateStore>,
            head_bindings: magnitude_state::StoreBindings,
            active_seqs: Arc<AtomicUsize>,
            drafter_steps: usize,
            priming_steps: usize,
            proposing_steps: usize,
            verify_steps: usize,
            max_head_entry_rows: usize,
        }

        impl StrictDrafterHarness {
            fn new(
                inner: Box<magnitude_executor::ShardedMeshExecutor>,
                max_head_entry_rows: usize,
                active_seqs: Arc<AtomicUsize>,
            ) -> Self {
                let catalog = seismic::Devices::discover(&[]).unwrap();
                let (cpu, _) = seismic::testing::open_backend_tallied(
                    &catalog,
                    seismic::BackendName::Cpu,
                    Default::default(),
                )
                .unwrap();
                let charges = seismic::Charges::tally(&cpu);
                let pool_charges = seismic::PoolCharges::one(&charges);
                let granule = 64 * 1024u64;
                let history_pool = seismic::Pool::open(
                    &pool_charges,
                    seismic::Contract::DeviceOnly,
                    granule,
                    granule * 16,
                )
                .expect("head pool");
                let (head_store, head_bindings) = magnitude_state::StateStore::new(
                    &charges,
                    magnitude_state::StatePools {
                        history: history_pool,
                        recurrent: None,
                    },
                    2048,
                    2048,
                    Vec::new(),
                    Vec::new(),
                    magnitude_state::BankCapacity {
                        active: 2,
                        in_flight: 2,
                        retained: 0,
                    },
                )
                .expect("head store");
                Self {
                    inner,
                    head_store,
                    head_bindings,
                    active_seqs,
                    drafter_steps: 0,
                    priming_steps: 0,
                    proposing_steps: 0,
                    verify_steps: 0,
                    max_head_entry_rows,
                }
            }
        }

        impl ShardedExecutorOps for StrictDrafterHarness {
            fn is_quarantined(&self) -> bool {
                self.inner.is_quarantined()
            }
            fn hidden(&self) -> u64 {
                self.inner.hidden()
            }
            fn supports_vision(&self) -> bool {
                false
            }
            fn encode_vision(
                &mut self,
                _: &magnitude_family_contracts::PreparedVisionInput,
            ) -> Result<Vec<u8>, String> {
                Err("no vision".into())
            }
            fn supports_drafter(&self) -> bool {
                true
            }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
                Some(ResourceDomainId::new("strict-drafter-rank-0").unwrap())
            }
            fn mesh_state_occupied_bytes(&self) -> u64 {
                self.inner.mesh_state_occupied_bytes()
            }
            fn reclaim_state_pools(&mut self) -> u64 {
                self.inner.reclaim_state_pools()
            }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.inner.reclaim_under_pressure()
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> {
                self.inner.store_allocations()
            }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> {
                self.inner.observe_memory()
            }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
                self.active_seqs.fetch_add(1, Ordering::SeqCst);
                self.inner.create_sequence()
            }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
                self.head_store.create().map_err(|e| e.to_string())
            }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                operation: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                let Operation::Head {
                    tokens,
                    position,
                    proposals,
                    ..
                } = operation
                else {
                    return Err((Some(head_seq), "expected Operation::Head".into()));
                };
                // Exact invariant check from `ShardedDrafterRuntime::step`!
                let head_pos = head_seq.position();
                if head_pos != *position {
                    return Err((
                        Some(head_seq),
                        format!(
                            "sharded drafter head_seq position {head_pos} != operation position {position}"
                        ),
                    ));
                }
                if tokens.len() > self.max_head_entry_rows {
                    return Err((
                        Some(head_seq),
                        format!(
                            "entry rows {} exceed max_head_entry_rows {}",
                            tokens.len(),
                            self.max_head_entry_rows
                        ),
                    ));
                }
                let demands = head_seq.demands(tokens.len());
                if let Err(e) = self.head_bindings.provision(&demands, 0) {
                    return Err((Some(head_seq), e.to_string()));
                }
                let adv = match magnitude_state::OwnedStateAdvance::begin(head_seq, tokens.len()) {
                    Ok(a) => a,
                    Err((seq_back, e)) => return Err((Some(seq_back), e.to_string())),
                };
                let next_seq = match adv.commit(tokens.len()) {
                    Ok(magnitude_state::OwnedAdvanceResolution::Committed(s)) => s,
                    Ok(_) => unreachable!(),
                    Err((seq_back, e)) => return Err((Some(seq_back), e.to_string())),
                };
                self.drafter_steps += 1;
                if proposals.is_empty() {
                    self.priming_steps += 1;
                } else {
                    self.proposing_steps += 1;
                }
                // Propose deterministic tokens (some will mismatch target -> exercises partial acceptance / rollback!).
                let selected: Vec<magnitude_executor::Selected> = (0..proposals.len())
                    .map(|k| {
                        magnitude_executor::Selected::Token(TokenId(
                            ((position + k) % 13 + 1) as u32,
                        ))
                    })
                    .collect();
                Ok((
                    next_seq,
                    magnitude_executor::Outcome::Head {
                        proposals: selected,
                        confidence: None,
                    },
                ))
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                target_position: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                if head_seq.position() > target_position {
                    head_seq.checkpoint().fork_at(target_position)
                } else {
                    Ok(head_seq)
                }
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                if acceptable > 0 {
                    self.verify_steps += 1;
                }
                self.inner.step_verify_with_conditioning(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    committed,
                    acceptable,
                    out_rows,
                    collect_full_logits,
                    capture_features,
                    launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(advance, accepted)
            }
            fn abort_verify(
                &mut self,
                advance: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(advance)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (MeshSequenceState, magnitude_executor::MeshStepOutput),
                (MeshSequenceState, String),
            > {
                self.inner.step_tokens_with_work_recoverable(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    collect_full_logits,
                    launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let make_opts = |method: MethodChoice, max_tokens: usize| Options {
            vocabulary: 32,
            max_tokens,
            context_limit: 256,
            output_capacity: 32,
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            suppressed_tokens: BTreeSet::new(),
            stop_tokens: BTreeSet::new(),
            seed: 0,
            forced_quantum: 0,
            method,
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };

        let cases: [(&str, MethodChoice, Arc<dyn Method>); 2] = [
            (
                "DFlash2",
                MethodChoice::DFlash { proposals: 3 },
                Arc::new(
                    DFlash::new("test-dflash2", 3)
                        .unwrap()
                        .with_deferred_prefill_priming(32),
                ),
            ),
            (
                "MTP",
                MethodChoice::Mtp { proposals: 2 },
                Arc::new(
                    Mtp::new("test-mtp", 2)
                        .unwrap()
                        .with_deferred_prefill_priming(32),
                ),
            ),
        ];

        for (label, choice, method) in cases {
            let active_seqs = Arc::new(AtomicUsize::new(0));
            let inner = fixture.build_executor(false, 256);
            let harness = Box::new(StrictDrafterHarness::new(inner, 32, Arc::clone(&active_seqs)));
            let service = ServiceLimits {
                prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
                decode_tokens: 16,
                decode_share: 0.5,
                locality_seconds: 1.0,
                conversations: std::num::NonZeroUsize::MIN,
            };
            let mut owner = ShardedExecutionOwner::new(
                harness,
                method,
                service,
                Arc::new(TestShardedRecordingWakes),
                16 << 20,
                4,
            );
            let waker = Waker::from(Arc::new(TestShardedNoopWake));
            let mut cx = Context::from_waker(&waker);

            // Request 1 (`prompt_len = 70`, chunked 64 + 6) & Request 2 (`prompt_len = 140`, chunked 64 + 64 + 12)
            for (req_idx, prompt_len) in [(1usize, 70usize), (2usize, 140usize)] {
                let prompt: Vec<TokenId> = (0..prompt_len)
                    .map(|i| TokenId(((i % 15) + 1) as u32))
                    .collect();
                let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
                let seed =
                    GenerationSeed::new(prompt, layout, make_opts(choice, 8), None).unwrap();
                let WorkerReply::Admitted { mut receiver, .. } = owner
                    .command(
                        WorkerCommand::Admit(AdmitRequest {
                            seed,
                            input: PreparedModelInput::continuation_only(),
                            retention: PrefixRetention::Transient,
                            output_capacity: 32,
                        }),
                        0,
                    )
                    .unwrap()
                else {
                    panic!("{label} req {req_idx}: Admit must succeed");
                };

                let mut emitted = Vec::new();
                let mut completed = None;
                for tick in 0..64 {
                    owner.run(tick).unwrap();
                    while let Poll::Ready(Some(item)) = receiver.poll_next(&mut cx) {
                        match item {
                            Publication::Output(toks) => emitted.extend(toks),
                            Publication::Completed { finish, .. } => completed = Some(finish),
                            Publication::Failed(err) => {
                                panic!("{label} req {req_idx} failed unexpectedly: {err:?}")
                            }
                        }
                    }
                    if completed.is_some() {
                        break;
                    }
                }
                assert_eq!(
                    completed,
                    Some(FinishReason::Length),
                    "{label} req {req_idx} (prompt_len={prompt_len}) must finish cleanly"
                );
                assert_eq!(
                    emitted.len(),
                    8,
                    "{label} req {req_idx} must emit all 8 tokens"
                );
                assert!(
                    owner.active.is_empty(),
                    "{label} req {req_idx}: retired request must leave zero active requests"
                );
            }
            let exec = owner.executor.as_ref().expect("executor alive");
            assert!(
                exec.priming_steps >= 6,
                "{label}: expected multi-chunk priming flushes (>= 6), got {}",
                exec.priming_steps
            );
            assert!(
                exec.proposing_steps >= 2,
                "{label}: expected proposing drafter steps, got {}",
                exec.proposing_steps
            );
            assert!(
                exec.verify_steps >= 2,
                "{label}: expected speculative verify steps, got {}",
                exec.verify_steps
            );
            assert_eq!(
                exec.mesh_state_occupied_bytes(),
                0,
                "{label}: zero target KV bytes must remain occupied after requests retire"
            );
        }

        // Structural guard: a non-deferred drafter Method is rejected explicitly
        // BEFORE running target prefill or desyncing head_seq.
        let active_seqs = Arc::new(AtomicUsize::new(0));
        let inner = fixture.build_executor(false, 256);
        let harness = Box::new(StrictDrafterHarness::new(inner, 32, Arc::clone(&active_seqs)));
        let non_deferred: Arc<dyn Method> = Arc::new(DFlash::new("non-deferred", 3).unwrap());
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            harness,
            non_deferred,
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );
        let prompt: Vec<TokenId> = (1..=10).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let seed = GenerationSeed::new(
            prompt,
            layout,
            make_opts(MethodChoice::DFlash { proposals: 3 }, 4),
            None,
        )
        .unwrap();
        let WorkerReply::Admitted { mut receiver, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed,
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("Admit must succeed");
        };
        owner.run(0).unwrap();
        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        match receiver.poll_next(&mut cx) {
            Poll::Ready(Some(Publication::Failed(RequestError::Input(msg)))) => {
                assert!(
                    msg.contains("deferred prefill priming"),
                    "unexpected guard error: {msg}"
                );
            }
            other => panic!("expected deferred-prefill-priming guard error, got {other:?}"),
        }
        assert!(owner.active.is_empty());
        assert_eq!(
            owner.executor.as_ref().unwrap().mesh_state_occupied_bytes(),
            0,
            "guard failure must retire seq and leak zero KV bytes"
        );
    }

    /// Regression test (BUG-058 Defect B): a driver allocation refusal such as
    /// `allocate output slot: the driver refused an allocation of ...` is
    /// classified as recoverable memory pressure, triggers `prefix_cache`
    /// eviction + `reclaim_state_pools()` and `reclaim_under_pressure()` retry,
    /// and completes the request cleanly instead of failing.
    #[test]
    fn sharded_owner_recovers_from_output_slot_driver_oom_via_reclaim_under_pressure() {
        use magnitude_artifacts::InputLayout;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::GenerationSeed;
        use magnitude_scheduler::publication::Publication;
        use std::task::{Context, Poll, Waker};

        assert!(is_sharded_state_pressure_error(
            "allocate output slot: the driver refused an allocation of 1073741824 bytes: the device has 610861056 of its 33711521792 bytes free"
        ));
        assert!(is_sharded_state_pressure_error(
            "allocate shared row-class workspace arena (134217728 B): out of memory"
        ));

        struct OomOnceExecutor {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            fail_first_step: bool,
            reclaim_pressure_calls: usize,
            reclaim_pool_calls: usize,
        }

        impl ShardedExecutorOps for OomOnceExecutor {
            fn is_quarantined(&self) -> bool {
                self.inner.is_quarantined()
            }
            fn hidden(&self) -> u64 {
                self.inner.hidden()
            }
            fn supports_vision(&self) -> bool {
                false
            }
            fn encode_vision(
                &mut self,
                _: &magnitude_family_contracts::PreparedVisionInput,
            ) -> Result<Vec<u8>, String> {
                Err("no vision".into())
            }
            fn supports_drafter(&self) -> bool {
                false
            }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
                None
            }
            fn mesh_state_occupied_bytes(&self) -> u64 {
                self.inner.mesh_state_occupied_bytes()
            }
            fn reclaim_state_pools(&mut self) -> u64 {
                self.reclaim_pool_calls += 1;
                self.inner.reclaim_state_pools()
            }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.reclaim_pressure_calls += 1;
                self.inner.reclaim_under_pressure()
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> {
                self.inner.store_allocations()
            }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> {
                self.inner.observe_memory()
            }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
                self.inner.create_sequence()
            }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
                self.inner.create_head_sequence()
            }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                op: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                self.inner.step_drafter(head_seq, op)
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                pos: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                self.inner.reconcile_head_sequence(head_seq, pos)
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                self.inner.step_verify_with_conditioning(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    committed,
                    acceptable,
                    out_rows,
                    collect_full_logits,
                    capture_features,
                    launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(adv, accepted)
            }
            fn abort_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(adv)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (MeshSequenceState, magnitude_executor::MeshStepOutput),
                (MeshSequenceState, String),
            > {
                if self.fail_first_step {
                    self.fail_first_step = false;
                    return Err((
                        seq,
                        "allocate output slot: the driver refused an allocation of 1073741824 bytes: the device has 610861056 of its 33711521792 bytes free".into(),
                    ));
                }
                self.inner.step_tokens_with_work_recoverable(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    collect_full_logits,
                    launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let exec = Box::new(OomOnceExecutor {
            inner: fixture.build_executor(false, 256),
            fail_first_step: true,
            reclaim_pressure_calls: 0,
            reclaim_pool_calls: 0,
        });
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );
        let prompt: Vec<TokenId> = (1..=8).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let seed = GenerationSeed::new(prompt, layout, fixture.make_options(3, 256), None).unwrap();
        let WorkerReply::Admitted { mut receiver, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed,
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("Admit must succeed");
        };
        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        let mut emitted = Vec::new();
        let mut finished = None;
        for tick in 0..16 {
            owner.run(tick).unwrap();
            while let Poll::Ready(Some(item)) = receiver.poll_next(&mut cx) {
                match item {
                    Publication::Output(toks) => emitted.extend(toks),
                    Publication::Completed { finish, .. } => finished = Some(finish),
                    Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                }
            }
            if finished.is_some() {
                break;
            }
        }
        assert_eq!(finished, Some(FinishReason::Length));
        assert_eq!(emitted.len(), 3);
        let exec = owner.executor.as_ref().unwrap();
        assert_eq!(
            exec.reclaim_pressure_calls, 1,
            "driver allocation refusal must trigger reclaim_under_pressure() retry"
        );
        assert!(
            exec.reclaim_pool_calls >= 1,
            "transient completion must reclaim idle state pools"
        );
        assert_eq!(exec.mesh_state_occupied_bytes(), 0);
    }

    /// Regression test (T4 P=2 MTP VRAM refusal class):
    /// 1. Multi-round `allocate output slot` driver refusal on `step_verify_with_conditioning`
    ///    must progressively invoke `reclaim_under_pressure()` while it returns `> 0`
    ///    bytes (never giving up after 1 fixed reclaim while evictable bank slots remain).
    /// 2. `provision sharded drafter head state` driver refusal on `step_drafter` must
    ///    preserve `head_seq`, invoke `reclaim_under_pressure()` progressively, and retry
    ///    until the drafter succeeds and the request finishes cleanly.
    #[test]
    fn sharded_owner_recovers_from_multi_round_output_slot_and_drafter_head_vram_refusals() {
        use magnitude_artifacts::InputLayout;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::{
            EndOfGeneration, GenerationSeed, MethodChoice, Mtp, Options, Sampling, Shaping,
        };
        use magnitude_scheduler::publication::Publication;
        use std::task::{Context, Poll, Waker};

        assert!(is_sharded_state_pressure_error(
            "allocate output slot: the driver refused an allocation of 14680064 bytes: the device has 12713984 of its 12450922496 bytes free"
        ));
        assert!(is_sharded_state_pressure_error(
            "provision sharded drafter head state: the driver refused an allocation of 25165824 bytes: the device has 10616832 of its 12450922496 bytes free"
        ));

        struct MultiRoundPressureDrafterHarness {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            head_store: std::rc::Rc<magnitude_state::StateStore>,
            head_bindings: magnitude_state::StoreBindings,
            remaining_verify_refusals: usize,
            remaining_drafter_refusals: usize,
            reclaim_pressure_calls: usize,
            drafter_steps: usize,
        }

        impl MultiRoundPressureDrafterHarness {
            fn new(inner: Box<magnitude_executor::ShardedMeshExecutor>) -> Self {
                let catalog = seismic::Devices::discover(&[]).unwrap();
                let (cpu, _) = seismic::testing::open_backend_tallied(
                    &catalog,
                    seismic::BackendName::Cpu,
                    Default::default(),
                )
                .unwrap();
                let charges = seismic::Charges::tally(&cpu);
                let pool_charges = seismic::PoolCharges::one(&charges);
                let granule = 64 * 1024u64;
                let history_pool = seismic::Pool::open(
                    &pool_charges,
                    seismic::Contract::DeviceOnly,
                    granule,
                    granule * 16,
                )
                .expect("head pool");
                let (head_store, head_bindings) = magnitude_state::StateStore::new(
                    &charges,
                    magnitude_state::StatePools {
                        history: history_pool,
                        recurrent: None,
                    },
                    256,
                    256,
                    Vec::new(),
                    Vec::new(),
                    magnitude_state::BankCapacity {
                        active: 2,
                        in_flight: 2,
                        retained: 0,
                    },
                )
                .expect("head store");
                Self {
                    inner,
                    head_store,
                    head_bindings,
                    remaining_verify_refusals: 2,
                    remaining_drafter_refusals: 2,
                    reclaim_pressure_calls: 0,
                    drafter_steps: 0,
                }
            }
        }

        impl ShardedExecutorOps for MultiRoundPressureDrafterHarness {
            fn is_quarantined(&self) -> bool {
                self.inner.is_quarantined()
            }
            fn hidden(&self) -> u64 {
                self.inner.hidden()
            }
            fn supports_vision(&self) -> bool {
                false
            }
            fn encode_vision(
                &mut self,
                _: &magnitude_family_contracts::PreparedVisionInput,
            ) -> Result<Vec<u8>, String> {
                Err("no vision".into())
            }
            fn supports_drafter(&self) -> bool {
                true
            }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
                Some(ResourceDomainId::new("pressure-drafter-rank-0").unwrap())
            }
            fn mesh_state_occupied_bytes(&self) -> u64 {
                self.inner.mesh_state_occupied_bytes()
            }
            fn reclaim_state_pools(&mut self) -> u64 {
                self.inner.reclaim_state_pools()
            }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.reclaim_pressure_calls += 1;
                let _ = self.inner.reclaim_under_pressure();
                // Simulate evictable streamed expert bank returning 256 MiB per call.
                256 << 20
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> {
                self.inner.store_allocations()
            }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> {
                self.inner.observe_memory()
            }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
                self.inner.create_sequence()
            }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
                self.head_store.create().map_err(|e| e.to_string())
            }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                operation: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                if self.remaining_drafter_refusals > 0 {
                    self.remaining_drafter_refusals -= 1;
                    return Err((
                        Some(head_seq),
                        "provision sharded drafter head state: the driver refused an allocation of 25165824 bytes: the device has 10616832 of its 12450922496 bytes free".into(),
                    ));
                }
                let Operation::Head {
                    tokens,
                    position,
                    proposals,
                    ..
                } = operation
                else {
                    return Err((Some(head_seq), "expected Operation::Head".into()));
                };
                assert_eq!(head_seq.position(), *position);
                let demands = head_seq.demands(tokens.len());
                if let Err(e) = self.head_bindings.provision(&demands, 0) {
                    return Err((Some(head_seq), e.to_string()));
                }
                let adv = magnitude_state::OwnedStateAdvance::begin(head_seq, tokens.len())
                    .map_err(|(s, e)| (Some(s), e.to_string()))?;
                let next_seq = match adv.commit(tokens.len()) {
                    Ok(magnitude_state::OwnedAdvanceResolution::Committed(s)) => s,
                    Ok(_) => unreachable!(),
                    Err((s, e)) => return Err((Some(s), e.to_string())),
                };
                self.drafter_steps += 1;
                let selected: Vec<magnitude_executor::Selected> = (0..proposals.len())
                    .map(|k| {
                        magnitude_executor::Selected::Token(TokenId(
                            ((position + k) % 13 + 1) as u32,
                        ))
                    })
                    .collect();
                Ok((
                    next_seq,
                    magnitude_executor::Outcome::Head {
                        proposals: selected,
                        confidence: None,
                    },
                ))
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                target_position: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                if head_seq.position() > target_position {
                    head_seq.checkpoint().fork_at(target_position)
                } else {
                    Ok(head_seq)
                }
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                if self.remaining_verify_refusals > 0 {
                    self.remaining_verify_refusals -= 1;
                    return Err((
                        seq,
                        "allocate output slot: the driver refused an allocation of 14680064 bytes: the device has 12713984 of its 12450922496 bytes free".into(),
                    ));
                }
                self.inner.step_verify_with_conditioning(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    committed,
                    acceptable,
                    out_rows,
                    collect_full_logits,
                    capture_features,
                    launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(adv, accepted)
            }
            fn abort_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(adv)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (MeshSequenceState, magnitude_executor::MeshStepOutput),
                (MeshSequenceState, String),
            > {
                self.inner.step_tokens_with_work_recoverable(
                    seq,
                    tokens,
                    coords,
                    conditioning,
                    collect_full_logits,
                    launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let harness = Box::new(MultiRoundPressureDrafterHarness::new(
            fixture.build_executor(false, 256),
        ));
        let method = Arc::new(
            Mtp::new("test-mtp-pressure", 2)
                .unwrap()
                .with_deferred_prefill_priming(32),
        );
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            harness,
            method,
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );
        let prompt: Vec<TokenId> = (1..=8).map(TokenId).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let opts = Options {
            vocabulary: 32,
            max_tokens: 4,
            context_limit: 256,
            output_capacity: 32,
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            suppressed_tokens: BTreeSet::new(),
            stop_tokens: BTreeSet::new(),
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Mtp { proposals: 2 },
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
        };
        let seed = GenerationSeed::new(prompt, layout, opts, None).unwrap();
        let WorkerReply::Admitted { mut receiver, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed,
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                0,
            )
            .unwrap()
        else {
            panic!("Admit must succeed");
        };
        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);
        let mut emitted = Vec::new();
        let mut finished = None;
        for tick in 0..32 {
            owner.run(tick).unwrap();
            while let Poll::Ready(Some(item)) = receiver.poll_next(&mut cx) {
                match item {
                    Publication::Output(toks) => emitted.extend(toks),
                    Publication::Completed { finish, .. } => finished = Some(finish),
                    Publication::Failed(err) => panic!("unexpected failure: {err:?}"),
                }
            }
            if finished.is_some() {
                break;
            }
        }
        assert_eq!(finished, Some(FinishReason::Length));
        assert_eq!(emitted.len(), 4);
        let exec = owner.executor.as_ref().unwrap();
        assert_eq!(
            exec.reclaim_pressure_calls, 4,
            "must recover across 2 output-slot refusals + 2 drafter head-state refusals"
        );
        assert!(exec.drafter_steps >= 1, "drafter must run after recovery");
    }

    #[test]
    fn sharded_owner_polls_streamed_banks_across_reread_pressure_and_idle_admit() {
        use std::collections::VecDeque as StdVecDeque;
        use magnitude_executor::MemoryStanding;

        struct BankPollExecutor {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            standings: StdVecDeque<MemoryStanding>,
            poll_calls: usize,
        }

        impl ShardedExecutorOps for BankPollExecutor {
            fn is_quarantined(&self) -> bool { self.inner.is_quarantined() }
            fn hidden(&self) -> u64 { self.inner.hidden() }
            fn supports_vision(&self) -> bool { false }
            fn encode_vision(&mut self, _: &magnitude_family_contracts::PreparedVisionInput) -> Result<Vec<u8>, String> { Err("no vision".into()) }
            fn supports_drafter(&self) -> bool { false }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> { None }
            fn mesh_state_occupied_bytes(&self) -> u64 { self.inner.mesh_state_occupied_bytes() }
            fn reclaim_state_pools(&mut self) -> u64 { self.inner.reclaim_state_pools() }
            fn reclaim_under_pressure(&mut self) -> u64 { self.inner.reclaim_under_pressure() }
            fn poll_streamed_banks(
                &mut self,
                _make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
            ) -> MemoryStanding {
                self.poll_calls += 1;
                self.standings.pop_front().unwrap_or(MemoryStanding::Settled)
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> { self.inner.store_allocations() }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> { self.inner.observe_memory() }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> { self.inner.create_sequence() }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> { self.inner.create_head_sequence() }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                op: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                self.inner.step_drafter(head_seq, op)
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                pos: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                self.inner.reconcile_head_sequence(head_seq, pos)
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                self.inner.step_verify_with_conditioning(
                    seq, tokens, coords, conditioning, committed, acceptable,
                    out_rows, collect_full_logits, capture_features, launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(adv, accepted)
            }
            fn abort_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(adv)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<(MeshSequenceState, magnitude_executor::MeshStepOutput), (MeshSequenceState, String)> {
                self.inner.step_tokens_with_work_recoverable(
                    seq, tokens, coords, conditioning, collect_full_logits, launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let exec = Box::new(BankPollExecutor {
            inner: fixture.build_executor(false, 256),
            standings: StdVecDeque::from([
                MemoryStanding::Opportunity,
                MemoryStanding::Active,
                MemoryStanding::Settled,
            ]),
            poll_calls: 0,
        });
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );

        // Initial run owes a bank poll and propagates `Opportunity` via `Reread::Stands`.
        assert!(matches!(
            owner.run(0).unwrap(),
            Reread::Stands { changed: false, ceiling: Some(d), .. } if d == std::time::Duration::from_secs(2)
        ));
        assert_eq!(owner.executor.as_ref().unwrap().poll_calls, 1);

        // Back-to-back idle run within the 250ms cadence skips redundant polling.
        assert!(matches!(
            owner.run(1).unwrap(),
            Reread::Stands { changed: false, .. }
        ));
        assert_eq!(owner.executor.as_ref().unwrap().poll_calls, 1);

        // Timed `Event::Reread` owes an immediate poll and propagates `Active`.
        owner.event(Event::Reread, 2);
        assert!(matches!(
            owner.run(2).unwrap(),
            Reread::Stands { changed: true, ceiling: Some(d), .. } if d == std::time::Duration::from_millis(250)
        ));
        assert_eq!(owner.executor.as_ref().unwrap().poll_calls, 2);

        // `Event::MemoryPressure` owes an immediate poll and propagates `Settled`.
        owner.event(Event::MemoryPressure, 3);
        assert_eq!(owner.run(3).unwrap(), Reread::Settled);
        assert_eq!(owner.executor.as_ref().unwrap().poll_calls, 3);

        // Once `Settled`, elapsed wall time alone must NOT trigger redundant
        // `poll_streamed_banks` calls (matches single-GPU `Owner` cadence).
        owner.last_bank_poll = Some(Instant::now() - std::time::Duration::from_secs(10));
        assert_eq!(owner.run(4).unwrap(), Reread::Settled);
        assert_eq!(
            owner.executor.as_ref().unwrap().poll_calls,
            3,
            "settled sharded owner must not poll streamed banks on wall-clock timer"
        );
    }

    #[test]
    fn select_spec_is_raw_greedy_avoids_full_logits_for_zero_temp_greedy() {
        use magnitude_executor::Shaping;
        let base = |sampling, shaping| SelectSpec {
            sampling,
            seed: 42,
            position: 7,
            domain: 0,
            mask: None,
            shaping,
            history: None,
        };
        assert!(base(Sampling::Greedy, Shaping::default()).is_raw_greedy());
        assert!(base(
            Sampling::Greedy,
            Shaping {
                temperature: 0.0,
                ..Shaping::default()
            }
        )
        .is_raw_greedy());
        // `temperature == 0.0` ignores `top_p`/`top_k`/`min_p` when valid.
        assert!(base(
            Sampling::Greedy,
            Shaping {
                temperature: 0.0,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.05,
                ..Shaping::default()
            }
        )
        .is_raw_greedy());
        // History penalties, mask, categorical sampling, or invalid shaping require full logits.
        assert!(!base(
            Sampling::Greedy,
            Shaping {
                temperature: 0.0,
                repetition_penalty: 1.1,
                ..Shaping::default()
            }
        )
        .is_raw_greedy());
        assert!(!base(Sampling::Categorical, Shaping::default()).is_raw_greedy());
        assert!(!SelectSpec {
            mask: Some(Arc::from([1u32])),
            ..base(
                Sampling::Greedy,
                Shaping {
                    temperature: 0.0,
                    ..Shaping::default()
                }
            )
        }
        .is_raw_greedy());
        assert!(!base(
            Sampling::Greedy,
            Shaping {
                temperature: 0.0,
                top_p: 0.0,
                ..Shaping::default()
            }
        )
        .is_raw_greedy());
    }

    #[test]
    fn select_token_from_spec_fast_matches_bruteforce_reference_bit_for_bit() {
        use magnitude_executor::Shaping;
        fn ref_select(logits: &[f32], spec: &SelectSpec) -> Result<TokenId, String> {
            let shaping = spec.shaping.validate().map_err(str::to_owned)?;
            let vocab = logits.len();
            let mut values = logits.to_vec();
            if shaping.uses_history() {
                if let Some(history) = spec.history.as_deref() {
                    let mut recent: Vec<usize> = history
                        .iter()
                        .filter_map(|&t| (t >= 0 && (t as usize) < vocab).then_some(t as usize))
                        .collect();
                    recent.sort_unstable();
                    let mut i = 0;
                    while i < recent.len() {
                        let token = recent[i];
                        let count = recent[i..].iter().take_while(|&&o| o == token).count();
                        let v = &mut values[token];
                        *v = if *v < 0.0 {
                            *v * shaping.repetition_penalty
                        } else {
                            *v / shaping.repetition_penalty
                        };
                        *v = *v
                            - shaping.presence_penalty
                            - shaping.frequency_penalty * count as f32;
                        i += count;
                    }
                }
            }
            let mask = spec.mask.as_deref();
            let tempered = shaping.temperature != 0.0;
            let mut maximum = f32::NEG_INFINITY;
            for (token, slot) in values.iter_mut().enumerate() {
                let mut v = *slot;
                if tempered {
                    v /= shaping.temperature;
                }
                if !(v < f32::INFINITY) {
                    return Err("nonfinite".into());
                }
                if let Some(m) = mask {
                    let word = token / 32;
                    let bit = token % 32;
                    if word >= m.len() || ((m[word] >> bit) & 1) == 0 {
                        v = f32::NEG_INFINITY;
                    }
                }
                *slot = v;
                maximum = maximum.max(v);
            }
            if maximum == f32::NEG_INFINITY {
                return Err("no finite".into());
            }
            let has_top_k = shaping.top_k > 0;
            let has_min_p = shaping.min_p > 0.0;
            let has_top_p = shaping.top_p < 1.0;
            if tempered && (has_top_k || has_min_p || has_top_p) {
                let need = shaping.top_k as usize;
                let threshold = if has_top_k && need <= vocab {
                    let mut keys: Vec<u32> =
                        values.iter().map(|&v| finite_ordered_key(v)).collect();
                    let (_, kth, _) = keys.select_nth_unstable_by(need - 1, |a, b| b.cmp(a));
                    *kth
                } else {
                    0
                };
                if !has_top_p {
                    for v in &mut values {
                        if finite_ordered_key(*v) < threshold
                            || (has_min_p && (*v - maximum).exp() < shaping.min_p)
                        {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                } else {
                    let mut order: Vec<u64> = Vec::with_capacity(vocab);
                    let mut total = 0u64;
                    for (token, v) in values.iter_mut().enumerate() {
                        let key = finite_ordered_key(*v);
                        if key < threshold {
                            *v = f32::NEG_INFINITY;
                            continue;
                        }
                        let diff = *v - maximum;
                        if has_min_p && diff.exp() < shaping.min_p {
                            *v = f32::NEG_INFINITY;
                            continue;
                        }
                        order.push((u64::from(!key) << 32) | token as u64);
                        total += mass_from_diff(diff);
                    }
                    let target = top_p_target(shaping.top_p, total);
                    order.sort_unstable();
                    let mut before = 0u64;
                    for entry in order {
                        let token = (entry & 0xffff_ffff) as usize;
                        if before < target {
                            before += mass_from_diff(values[token] - maximum);
                        } else {
                            values[token] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            let draw = [
                match spec.sampling {
                    Sampling::Greedy => 0u32,
                    Sampling::Categorical => 1u32,
                },
                spec.seed as u32,
                (spec.seed >> 32) as u32,
                spec.position as u32,
                ((spec.position as u64) >> 32) as u32,
                spec.domain,
            ];
            let noisy = matches!(spec.sampling, Sampling::Categorical);
            let mut best_score = f32::NEG_INFINITY;
            let mut best_token = u32::MAX;
            for (token, &v) in values.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let tok = token as u32;
                let score = if noisy { gumbel_score(v, tok, &draw) } else { v };
                if best_token == u32::MAX
                    || score > best_score
                    || (score == best_score && tok < best_token)
                {
                    best_score = score;
                    best_token = tok;
                }
            }
            Ok(TokenId(best_token))
        }

        // Deterministic PRNG producing peaked, flat, tied, and extreme-tail distributions.
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let mut logits = vec![0.0f32; 2048];
        for (i, l) in logits.iter_mut().enumerate() {
            let u = (next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            *l = if i % 64 == 0 {
                12.0 + (u - 0.5) * 4.0
            } else if i % 7 == 0 {
                -40.0 + u * 20.0
            } else {
                -5.0 + u * 10.0
            };
        }
        // Inject exact ties including -0.0 and +0.0.
        logits[10] = -0.0;
        logits[11] = 0.0;
        logits[100] = 15.5;
        logits[200] = 15.5;

        let configs = [
            (Sampling::Greedy, 0.0, 0, 1.0, 0.0, 1.0, 0.0),
            (Sampling::Greedy, 0.7, 40, 0.95, 0.05, 1.15, 0.2),
            (Sampling::Categorical, 0.7, 0, 1.0, 0.0, 1.0, 0.0),
            (Sampling::Categorical, 0.7, 40, 1.0, 0.0, 1.0, 0.0),
            (Sampling::Categorical, 0.7, 0, 0.95, 0.0, 1.0, 0.0),
            (Sampling::Categorical, 0.7, 40, 0.95, 0.05, 1.0, 0.0),
            (Sampling::Categorical, 1.0, 0, 0.5, 0.1, 1.2, 0.3),
            (Sampling::Categorical, 0.2, 1, 0.1, 1.0, 1.0, 0.0),
            (Sampling::Categorical, 1.5, 1500, 0.99, 0.0, 1.0, 0.0),
            (Sampling::Categorical, 1.0, 0, 1.0, 0.02, 1.0, 0.0),
        ];
        let history: Arc<[i32]> = Arc::from([100i32, 200, 100, 10]);
        let mask: Arc<[u32]> = Arc::from(vec![0xaaaa_aaaau32; 64]);
        for (cfg_idx, &(sampling, temperature, top_k, top_p, min_p, rep, pres)) in
            configs.iter().enumerate()
        {
            for use_mask in [false, true] {
                for seed in 0..8u64 {
                    let spec = SelectSpec {
                        sampling,
                        seed: seed * 1337 + cfg_idx as u64,
                        position: cfg_idx * 17 + seed as usize,
                        domain: 0,
                        mask: use_mask.then(|| Arc::clone(&mask)),
                        shaping: Shaping {
                            temperature,
                            top_p,
                            top_k,
                            min_p,
                            repetition_penalty: rep,
                            presence_penalty: pres,
                            frequency_penalty: if pres > 0.0 { 0.1 } else { 0.0 },
                        },
                        history: Some(Arc::clone(&history)),
                    };
                    let expected = ref_select(&logits, &spec).unwrap();
                    let actual = select_token_from_spec(&logits, &spec).unwrap();
                    assert_eq!(
                        actual, expected,
                        "mismatch for cfg={cfg_idx} mask={use_mask} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn classify_sharded_request_error_maps_vram_refusal_to_retryable_capacity() {
        let oom_err = "allocate output slot: the driver refused an allocation of 20971520 bytes: the device has 3997696 of its 25351356416 bytes free";
        assert_eq!(
            classify_sharded_request_error(oom_err.into()),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 20_971_520,
                available: 0,
            })
        );
        assert_eq!(
            classify_sharded_request_error("provision sharded drafter head state: allocation failed: out of space".into()),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 0,
                available: 0,
            })
        );
        assert_eq!(
            classify_sharded_request_error("deferred prefill priming".into()),
            RequestError::Input("deferred prefill priming".into()),
        );
    }

    #[test]
    fn sharded_owner_multi_place_prefill_allowance_shrinks_on_decode_and_preserves_boundary() {
        use magnitude_artifacts::InputLayout;
        use magnitude_executor::Shaping;
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::{EndOfGeneration, GenerationSeed, MethodChoice, Options};
        use std::num::NonZeroUsize;
        use std::task::{Context, Poll};

        struct MultiPlaceTestExecutor {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            places: NonZeroUsize,
            recorded_token_lens: Vec<usize>,
        }

        impl ShardedExecutorOps for MultiPlaceTestExecutor {
            fn is_quarantined(&self) -> bool { self.inner.is_quarantined() }
            fn hidden(&self) -> u64 { self.inner.hidden() }
            fn supports_vision(&self) -> bool { false }
            fn encode_vision(&mut self, _: &magnitude_family_contracts::PreparedVisionInput) -> Result<Vec<u8>, String> { Err("no vision".into()) }
            fn supports_drafter(&self) -> bool { false }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> { None }
            fn mesh_state_occupied_bytes(&self) -> u64 { self.inner.mesh_state_occupied_bytes() }
            fn reclaim_state_pools(&mut self) -> u64 { self.inner.reclaim_state_pools() }
            fn reclaim_under_pressure(&mut self) -> u64 { self.inner.reclaim_under_pressure() }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> { self.inner.store_allocations() }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> { self.inner.observe_memory() }
            fn group_places(&self) -> NonZeroUsize { self.places }
            fn group_places_for(&self, decode_waiting: bool) -> NonZeroUsize {
                if decode_waiting { NonZeroUsize::MIN } else { self.places }
            }
            fn group_capacity(&self) -> NonZeroUsize { self.places }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> { self.inner.create_sequence() }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> { self.inner.create_head_sequence() }
            fn step_drafter(
                &mut self,
                head_seq: magnitude_state::SequenceState,
                op: &Operation,
            ) -> Result<
                (magnitude_state::SequenceState, magnitude_executor::Outcome),
                (Option<magnitude_state::SequenceState>, String),
            > {
                self.inner.step_drafter(head_seq, op)
            }
            fn reconcile_head_sequence(
                &self,
                head_seq: magnitude_state::SequenceState,
                pos: usize,
            ) -> Result<magnitude_state::SequenceState, String> {
                self.inner.reconcile_head_sequence(head_seq, pos)
            }
            fn step_verify_with_conditioning(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                committed: usize,
                acceptable: usize,
                out_rows: usize,
                collect_full_logits: bool,
                capture_features: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<
                (
                    magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                    magnitude_executor::MeshVerifyOutput,
                ),
                (MeshSequenceState, String),
            > {
                self.inner.step_verify_with_conditioning(
                    seq, tokens, coords, conditioning, committed, acceptable,
                    out_rows, collect_full_logits, capture_features, launch_work,
                )
            }
            fn commit_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
                accepted: usize,
            ) -> Result<MeshSequenceState, String> {
                self.inner.commit_verify(adv, accepted)
            }
            fn abort_verify(
                &mut self,
                adv: magnitude_executor::mesh::sharded::MeshVerifyAdvance,
            ) -> MeshSequenceState {
                self.inner.abort_verify(adv)
            }
            fn step_tokens_with_work_recoverable(
                &mut self,
                seq: MeshSequenceState,
                tokens: &[i32],
                coords: Option<&[[i32; 3]]>,
                conditioning: Option<&[ConditioningOverlay<'_>]>,
                collect_full_logits: bool,
                launch_work: magnitude_executor::LaunchWork,
            ) -> Result<(MeshSequenceState, magnitude_executor::MeshStepOutput), (MeshSequenceState, String)> {
                self.recorded_token_lens.push(tokens.len());
                self.inner.step_tokens_with_work_recoverable(
                    seq, tokens, coords, conditioning, collect_full_logits, launch_work,
                )
            }
        }

        let fixture = TestShardedMmFixture::new();
        let places = NonZeroUsize::new(4).unwrap();
        let exec = Box::new(MultiPlaceTestExecutor {
            inner: fixture.build_executor(false, 256),
            places,
            recorded_token_lens: Vec::new(),
        });
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: NonZeroUsize::new(2).unwrap(),
        };
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
        );

        // 1. Observe must expose the executor's `group_places` and `group_capacity`.
        let WorkerReply::Observed { serving, .. } =
            owner.command(WorkerCommand::Observe, 0).unwrap()
        else {
            panic!("expected Observed");
        };
        assert_eq!(serving.group_places, places);
        assert_eq!(serving.group_capacity, places);

        let make_seed = |prompt_len: usize, max_tokens: usize| {
            let prompt: Vec<TokenId> = (0..prompt_len).map(|i| TokenId((i % 31 + 1) as u32)).collect();
            let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
            let opts = Options {
                vocabulary: 32,
                max_tokens,
                context_limit: 256,
                output_capacity: 32,
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Shaping::default()
                },
                suppressed_tokens: BTreeSet::new(),
                stop_tokens: BTreeSet::new(),
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            GenerationSeed::new(prompt, layout, opts, None).unwrap()
        };

        let waker = Waker::from(Arc::new(TestShardedNoopWake));
        let mut cx = Context::from_waker(&waker);

        // 2. Transient 180-token prompt (`64 < 180 <= 4 * 64`) must run in ONE
        //    multi-place prefill round rather than three 64-token chunks.
        let WorkerReply::Admitted { receiver: mut rx1, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_seed(180, 1),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                1,
            )
            .unwrap()
        else {
            panic!("Admit 1 must succeed");
        };
        owner.run(2).unwrap();
        while let Poll::Ready(Some(_)) = rx1.poll_next(&mut cx) {}
        owner.run(3).unwrap();
        assert_eq!(
            owner.executor.as_ref().unwrap().recorded_token_lens,
            vec![180],
            "transient 180-token prompt must execute in a single multi-place round"
        );

        // 3. Retained 180-token prompt clamps to `prompt_boundary = 179` on the
        //    first multi-place round (still > 64) and runs the final 1 token next.
        owner.executor.as_mut().unwrap().recorded_token_lens.clear();
        let WorkerReply::Admitted { receiver: mut rx2, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_seed(180, 1),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Retain {
                        cache_points: vec![],
                        user_branch: None,
                        partition: Some("multi-place-test".into()),
                    },
                    output_capacity: 16,
                }),
                4,
            )
            .unwrap()
        else {
            panic!("Admit 2 must succeed");
        };
        for tick in 5..10 {
            owner.run(tick).unwrap();
            while let Poll::Ready(Some(_)) = rx2.poll_next(&mut cx) {}
            if owner.active.is_empty() {
                break;
            }
        }
        assert_eq!(
            owner.executor.as_ref().unwrap().recorded_token_lens,
            vec![179, 1],
            "retained 180-token prompt must clamp to prompt_boundary (179) in one multi-place round + 1 tail"
        );

        // 4. When a second active request is in decode, `decode_waiting == true`
        //    shrinks the new prompt's round allowance back to `1 * 64 = 64`.
        owner.executor.as_mut().unwrap().recorded_token_lens.clear();
        let WorkerReply::Admitted { receiver: mut rx_dec, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_seed(4, 3),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                11,
            )
            .unwrap()
        else {
            panic!("Admit decode req must succeed");
        };
        // Finish the 4-token prompt so `rx_dec` is now waiting in decode.
        owner.run(12).unwrap();
        while let Poll::Ready(Some(_)) = rx_dec.poll_next(&mut cx) {}
        owner.executor.as_mut().unwrap().recorded_token_lens.clear();

        let WorkerReply::Admitted { receiver: mut rx_pre, .. } = owner
            .command(
                WorkerCommand::Admit(AdmitRequest {
                    seed: make_seed(140, 1),
                    input: PreparedModelInput::continuation_only(),
                    retention: PrefixRetention::Transient,
                    output_capacity: 16,
                }),
                13,
            )
            .unwrap()
        else {
            panic!("Admit prefill req must succeed");
        };
        // Run ticks until both complete; the first prefill chunk for `rx_pre`
        // while `rx_dec` is waiting in decode must be clamped to 64 (not 140).
        for tick in 14..32 {
            owner.run(tick).unwrap();
            while let Poll::Ready(Some(_)) = rx_dec.poll_next(&mut cx) {}
            while let Poll::Ready(Some(_)) = rx_pre.poll_next(&mut cx) {}
            if owner.active.is_empty() {
                break;
            }
        }
        let recorded = &owner.executor.as_ref().unwrap().recorded_token_lens;
        assert!(
            recorded.contains(&64),
            "prefill while a decode request is waiting must shrink to 1*64=64 tokens; got {recorded:?}"
        );
    }
}

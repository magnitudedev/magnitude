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
use magnitude_executor::mesh::sharded::MeshLaunchEpoch;
use magnitude_generation::{
    FinishReason, FrontGrant, Generation, Method, MethodCheckpoint, MethodChoice, MethodEffects,
    OutputToken, PrefixReuse, RoundStart, StartedRound, TimedLaunch,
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
use magnitude_state::{MeshCheckpoint, MeshSequenceState};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::{Duration, Instant};

/// Upper bound on waiting for an in-flight step to retire during graceful
/// worker drain (`Event::Close` or memory-pressure unload). Normal decode
/// steps finish in <50 ms; slow GPU steps and heavy multi-second prefills cut
/// cleanly at 2 s plus durable settling and exit quiescence, strictly below
/// both `controller::INTERRUPTED_ANSWER` (3 s) and `controller::GRACEFUL_EXIT`
/// (8 s) so the worker announces `Unloaded` cleanly instead of timing out as
/// `worker_unresponsive` and getting `SIGKILL`ed (Issue #724).
pub const DRAIN_TIMEOUT: Duration = Duration::from_millis(2000);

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

/// Latest per-request scheduling snapshots published by the execution owner
/// at every request lifecycle and round transition, read directly by `Session`
/// on the IPC thread so `HostMessage::Status` replies immediately even while
/// the execution thread is busy inside a long healthy prefill step.
#[derive(Default)]
pub(crate) struct StatusTable {
    snapshots: Mutex<HashMap<RequestId, RequestSnapshot>>,
}

impl StatusTable {
    pub(crate) fn get(&self, request: RequestId) -> Option<RequestSnapshot> {
        self.snapshots.lock().unwrap().get(&request).cloned()
    }

    pub(crate) fn set(&self, request: RequestId, snapshot: RequestSnapshot) {
        self.snapshots.lock().unwrap().insert(request, snapshot);
    }

    fn replace(&self, next: HashMap<RequestId, RequestSnapshot>) {
        *self.snapshots.lock().unwrap() = next;
    }

    fn clear(&self) {
        self.snapshots.lock().unwrap().clear();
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
    /// Published per-request snapshots read by `Session` on the IPC thread.
    statuses: Arc<StatusTable>,
    last_census: Option<CountedCensus>,
}

impl<F: ProgramFamily> ExecutionOwner<F> {
    pub fn new(
        owner: Owner<F>,
        method: Arc<dyn Method>,
        pricing: LoadPricing,
        census: Arc<CensusWatch>,
        statuses: Arc<StatusTable>,
    ) -> Self {
        Self {
            execution: Execution::Serving(owner),
            method,
            pricing,
            census,
            statuses,
            last_census: None,
        }
    }

    fn sync_statuses(&self) {
        match &self.execution {
            Execution::Serving(owner) | Execution::Draining(owner, _, _) => {
                self.statuses.replace(owner.snapshots());
            }
            Execution::Stopped { .. } => self.statuses.clear(),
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

/// The terminal error delivered to every live request and in-flight round
/// member whenever execution transitions into `Draining` or `Stopped`.
fn terminal_error(cause: &UnloadCause) -> RequestError {
    match cause {
        UnloadCause::MemoryPressure => RequestError::ModelUnloaded {
            cause: ModelUnloadCause::MemoryPressure,
        },
        UnloadCause::Shutdown => RequestError::WorkerClosed,
        UnloadCause::DeviceLost { reason } => {
            RequestError::Device(magnitude_executor::DeviceError::Lost(reason.clone()))
        }
        UnloadCause::Internal { reason } => {
            RequestError::Invariant(magnitude_executor::InvariantError {
                context: "worker execution",
                detail: reason.clone(),
            })
        }
    }
}

impl<F: ProgramFamily> Execution<F> {
    /// Transition into `Draining`, ensuring every live request and in-flight
    /// round member has already received a terminal outcome before draining.
    fn drain(mut owner: Owner<F>, cause: UnloadCause) -> Self {
        owner.terminate_all(terminal_error(&cause));
        Self::Draining(owner, cause, Instant::now())
    }

    /// Transition into `Stopped` while keeping `owner` parked for
    /// `Worker::close`, ensuring no un-terminalized `PublicationSender` can
    /// remain alive in `ended: Some(owner)` and deadlock `Session::progress()`
    /// (#982).
    fn stop(mut owner: Owner<F>, cause: UnloadCause) -> Self {
        owner.terminate_all(terminal_error(&cause));
        Self::Stopped {
            cause,
            ended: Some(owner),
        }
    }
}

impl<F: ProgramFamily> Driven for ExecutionOwner<F> {
    type Stopped = UnloadCause;

    fn command(&mut self, command: WorkerCommand, now: u64) -> Result<WorkerReply, String> {
        let reply = match command {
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
            WorkerCommand::AdmitWithMongrelKv {
                request:
                    AdmitRequest {
                        seed,
                        input,
                        retention,
                        output_capacity,
                    },
                payload,
            } => match &mut self.execution {
                Execution::Serving(owner) => {
                    let generation = seed.into_generation(self.method.clone())?;
                    Ok(
                        match owner.admit_with_mongrelkv(
                            generation,
                            input,
                            retention,
                            output_capacity,
                            now,
                            Some(payload),
                        ) {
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
        };
        self.sync_statuses();
        reply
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
                    Execution::Serving(owner) => Execution::drain(owner, UnloadCause::Shutdown),
                    draining @ Execution::Draining(..) => draining,
                    stopped @ Execution::Stopped { .. } => stopped,
                }
            }
        }
        self.sync_statuses();
    }

    fn run(&mut self, now: u64) -> Result<Reread, UnloadCause> {
        loop {
            match self.take() {
                Execution::Serving(owner) => match owner.run(now) {
                    Ok((owner, Ran { unload: true, .. })) => {
                        self.execution = Execution::drain(owner, UnloadCause::MemoryPressure);
                        self.sync_statuses();
                    }
                    Ok((owner, Ran { reread, .. })) => match self.count(&owner) {
                        Ok(()) => {
                            self.execution = Execution::Serving(owner);
                            self.sync_statuses();
                            return Ok(reread);
                        }
                        Err(reason) => {
                            self.execution =
                                Execution::stop(owner, UnloadCause::Internal { reason });
                            self.statuses.clear();
                        }
                    },
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        };
                        self.statuses.clear();
                    }
                },
                Execution::Draining(owner, cause, started) => match owner.run(now) {
                    Ok((owner, Ran { in_flight: false, .. })) => {
                        self.execution = Execution::stop(owner, cause);
                        self.statuses.clear();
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
                            self.execution = Execution::stop(owner, cause);
                            self.statuses.clear();
                        } else {
                            let remaining = DRAIN_TIMEOUT.saturating_sub(elapsed);
                            self.execution = Execution::Draining(owner, cause, started);
                            self.sync_statuses();
                            return Ok(Reread::After(remaining.min(Duration::from_millis(50))));
                        }
                    }
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        };
                        self.statuses.clear();
                    }
                },
                Execution::Stopped { cause, ended } => {
                    // Before the stop is announced, every durable effect of
                    // the load is made (`magnitude_executor::settle` and
                    // `seismic::ProgramStore::user().settle()`).
                    self.statuses.clear();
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

/// Mesh calls are synchronous, one request at a time. Include sharded
/// readout and host selection, which are both on the verification path.
/// A retry still advances the controller but gives it no price.
struct ShardedLaunch {
    epoch: MeshLaunchEpoch,
    start: Instant,
    retried: bool,
}

impl ShardedLaunch {
    fn begin(executor: &impl ShardedExecutorOps) -> Self {
        Self {
            epoch: executor.launch_epoch(),
            start: Instant::now(),
            retried: false,
        }
    }

    fn target(
        executor: &impl ShardedExecutorOps,
        started: &StartedRound,
        work: magnitude_executor::LaunchWork,
    ) -> Option<Self> {
        (work == magnitude_executor::LaunchWork::Generation && started.generation().is_adaptive_draft())
            .then(|| Self::begin(executor))
    }

    fn duration(self, executor: &impl ShardedExecutorOps) -> Option<magnitude_executor::LaunchDuration> {
        let duration = self.start.elapsed();
        (!self.retried && self.epoch == executor.launch_epoch()).then_some(magnitude_executor::LaunchDuration {
            duration,
            covering: self.epoch.covering(),
        })
    }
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
        let mut timing = match &op {
            Operation::Head { phase, proposals, .. } if generation.is_adaptive_draft() => {
                magnitude_scheduler::owner::head_timed_launch(*phase, proposals.is_empty())
                    .map(|launch| (launch, ShardedLaunch::begin(executor)))
            }
            _ => None,
        };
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
                        if let Some((_, timer)) = &mut timing {
                            timer.retried = true;
                        }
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
        if let Some((launch, timer)) = timing {
            generation.timed(launch, timer.duration(executor), 1, op.row_count());
        }
        if let magnitude_executor::Outcome::Head { proposals, .. } = &outcome {
            let drafted: Vec<TokenId> = proposals
                .iter()
                .filter_map(|sel| match sel {
                    magnitude_executor::Selected::Token(tok) => Some(*tok),
                    _ => None,
                })
                .collect();
            if !drafted.is_empty() {
                executor.notify_draft_tokens(request_id, &drafted);
            }
        }
        let transition = match generation.prepare_method_transition(&op, &outcome) {
            Ok(t) => t,
            Err(err) => {
                *head_seq_slot = Some(next_head_seq);
                return Err(err);
            }
        };
        generation.commit_method_transition(transition);
        *head_seq_slot = Some(next_head_seq);
    }
    Ok(())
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

struct ShardedRequest {
    id: RequestId,
    generation: Generation,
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
    branches: Vec<usize>,
    user_branch: Option<usize>,
    prompt_boundary_retained: bool,
}

struct ShardedPrefixPlan {
    seq: MeshSequenceState,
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

/// Returns `true` when an unrecovered sharded error indicates a per-request
/// KV/recurrent/drafter state capacity refusal (distinct from transient
/// workspace/staging/admission VRAM pressure).
fn is_sharded_kv_state_capacity_error(err: &str) -> bool {
    err.contains("mesh KV provision:")
        || err.contains("mesh tail relocation provision:")
        || err.contains("state capacity requires")
        || err.contains("provision sharded drafter head state")
}

/// Returns `true` when a non-OOM sharded error came from a GPU driver,
/// collective transport, or device execution fault rather than bad client input.
fn is_sharded_device_execution_error(err: &str) -> bool {
    err.contains("CUDA ")
        || err.contains("CUDA_ERROR_")
        || err.contains("cuda:")
        || err.contains("cuMemcpy")
        || err.contains("cuStream")
        || err.contains("cuEvent")
        || err.contains("cuGraph")
        || err.contains("cuLaunch")
        || err.contains("cuModule")
        || err.contains("cuMem")
        || err.contains("Vulkan ")
        || err.contains("VK_ERROR_")
        || err.contains("driver error")
        || err.contains("device lost")
        || err.contains("GPU fault")
        || err.contains("collective ")
}

/// Map an unrecovered sharded execution error to the typed scheduler
/// [`RequestError`] variant:
/// - Solo exhausted KV/state capacity refusal with `required > 0` maps to
///   [`RequestError::ContextExceedsMemory`] (non-retryable);
/// - VRAM / allocation / state pressure refusals map to
///   [`RequestError::Capacity`] on [`ResourceKind::DeviceMemory`] (which
///   always surfaces as `InsufficientMemory`, never `Overloaded`);
/// - Non-OOM CUDA / driver / GPU / collective execution faults map to
///   [`RequestError::Device`];
/// - True request-input validation failures map to [`RequestError::Input`].
fn classify_sharded_request_error(err: String, solo_exhausted: bool) -> RequestError {
    if is_sharded_state_pressure_error(&err) {
        let required =
            magnitude_executor::mesh::sharded::extract_refused_allocation_bytes(&err).unwrap_or(0);
        let available =
            magnitude_executor::mesh::sharded::extract_refused_allocation_available_bytes(&err)
                .unwrap_or(0);
        if solo_exhausted && required > 0 && is_sharded_kv_state_capacity_error(&err) {
            return RequestError::ContextExceedsMemory {
                required,
                available,
            };
        }
        RequestError::Capacity(ServiceCapacityError {
            resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
            required,
            available,
        })
    } else if is_sharded_device_execution_error(&err) {
        RequestError::Device(magnitude_executor::DeviceError::Execution(err))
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
#[cfg(test)]
fn admit_sharded_prefix(
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &mut Generation,
    retention: PrefixRetention,
    pass_tokens: usize,
    held: impl Fn(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    mut create_fresh: impl FnMut() -> Result<MeshSequenceState, String>,
) -> Result<ShardedPrefixPlan, String> {
    admit_sharded_prefix_inner(
        &mut (),
        prefix_cache,
        generation,
        retention,
        pass_tokens,
        &held,
        |_| create_fresh(),
        |_, cache, exclude, _err| {
            let held_set = held(cache);
            match exclude {
                Some(id) => cache.evict_one_excluding(&held_set, Some(id)),
                None => cache.evict_one(&held_set),
            }
        },
        |_| {},
    )
}

/// Production single-owner prefix admission for `ShardedExecutionOwner`:
/// wires [`try_relieve_sharded_pressure`] into both fresh `create_sequence()`
/// and cache-hit `fork_at` so KV/VRAM exhaustion evicts idle `prefix_cache`
/// entries, shrinks empty state pools, and falls back to
/// `executor.reclaim_under_pressure()` before refusing admission.
fn admit_sharded_prefix_on<E: ShardedExecutorOps>(
    executor: &mut E,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    active: &VecDeque<Box<ShardedRequest>>,
    generation: &mut Generation,
    retention: PrefixRetention,
    pass_tokens: usize,
) -> Result<ShardedPrefixPlan, String> {
    let mut pressure_reclaims = 0usize;
    admit_sharded_prefix_inner(
        executor,
        prefix_cache,
        generation,
        retention,
        pass_tokens,
        &|cache| ShardedExecutionOwner::<E>::held_entries_with(cache, active, None),
        |exec| exec.create_sequence(),
        |exec, cache, exclude, err| {
            if exec.is_quarantined() || !is_sharded_state_pressure_error(err) {
                return false;
            }
            let mut req_held = BTreeSet::new();
            if let Some(id) = exclude {
                req_held.insert(id);
            }
            try_relieve_sharded_pressure(
                exec,
                cache,
                active,
                &req_held,
                false,
                &mut pressure_reclaims,
            )
        },
        |exec| {
            exec.reclaim_state_pools();
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn admit_sharded_prefix_inner<C>(
    ctx: &mut C,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &mut Generation,
    retention: PrefixRetention,
    pass_tokens: usize,
    held: &dyn Fn(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    mut create_fresh: impl FnMut(&mut C) -> Result<MeshSequenceState, String>,
    mut relieve: impl FnMut(&mut C, &mut PrefixCache<MeshCheckpoint>, Option<u64>, &str) -> bool,
    mut on_evict_active: impl FnMut(&mut C),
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

    let mut create_fresh_with_relief =
        |ctx: &mut C,
         cache: &mut PrefixCache<MeshCheckpoint>,
         relieve: &mut dyn FnMut(&mut C, &mut PrefixCache<MeshCheckpoint>, Option<u64>, &str) -> bool|
         -> Result<MeshSequenceState, String> {
            loop {
                match create_fresh(ctx) {
                    Ok(seq) => return Ok(seq),
                    Err(err) => {
                        if relieve(ctx, cache, None, &err) {
                            continue;
                        }
                        return Err(err);
                    }
                }
            }
        };

    let (seq, source, resumed_pos) = if retain {
        let first = prefix_cache.lookup(path, generation.resume_bound())?.map(|hit| {
            let hit_id = hit.id();
            let hit_pos = hit.position();
            let method_ckpt = hit.method().clone();
            let res = if hit_pos == hit.state().position() {
                Ok(hit.state().fork())
            } else {
                hit.state().fork_at(hit_pos)
            };
            (hit_id, hit_pos, method_ckpt, res)
        });
        match first {
            Some((hit_id, hit_pos, method_ckpt, Ok(seq))) => {
                if let Err(err) = generation.resume_at(Some((hit_pos, &method_ckpt))) {
                    drop(seq);
                    return Err(err);
                }
                (seq, Some(hit_id), hit_pos)
            }
            Some((mut active_id, _, _, Err(mut err))) => loop {
                if !is_sharded_state_pressure_error(&err) {
                    return Err(err);
                }
                if !relieve(ctx, prefix_cache, Some(active_id), &err) {
                    let held_set = held(prefix_cache);
                    if prefix_cache.evict_one(&held_set) {
                        on_evict_active(ctx);
                        generation.resume_at(None)?;
                        break (
                            create_fresh_with_relief(ctx, prefix_cache, &mut relieve)?,
                            None,
                            0,
                        );
                    }
                    return Err(err);
                }
                let Some((id, pos, method_ckpt, res)) =
                    prefix_cache.peek(path, generation.resume_bound()).map(|(entry, pos)| {
                        let method_ckpt = entry.method().clone();
                        let res = if pos == entry.state().position() {
                            Ok(entry.state().fork())
                        } else {
                            entry.state().fork_at(pos)
                        };
                        (entry.id(), pos, method_ckpt, res)
                    })
                else {
                    generation.resume_at(None)?;
                    break (
                        create_fresh_with_relief(ctx, prefix_cache, &mut relieve)?,
                        None,
                        0,
                    );
                };
                match res {
                    Ok(seq) => {
                        if let Err(resume_err) = generation.resume_at(Some((pos, &method_ckpt))) {
                            drop(seq);
                            return Err(resume_err);
                        }
                        break (seq, Some(id), pos);
                    }
                    Err(next_err) => {
                        active_id = id;
                        err = next_err;
                    }
                }
            },
            None => {
                generation.resume_at(None)?;
                (create_fresh_with_relief(ctx, prefix_cache, &mut relieve)?, None, 0)
            }
        }
    } else {
        generation.resume_at(None)?;
        (create_fresh_with_relief(ctx, prefix_cache, &mut relieve)?, None, 0)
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
        retain,
        source,
        branches: cache_points,
        user_branch,
        prompt_boundary_retained: resumed_pos >= prompt_boundary,
    })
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
        seq.checkpoint(),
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
    fn launch_epoch(&self) -> MeshLaunchEpoch {
        MeshLaunchEpoch::default()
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
    fn reclaim_under_pressure_with_standing(
        &mut self,
        make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
    ) -> (u64, magnitude_executor::MemoryStanding) {
        let reclaimed = self.reclaim_under_pressure();
        let standing = self.poll_streamed_banks(make_wake);
        (reclaimed, standing)
    }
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
    fn launch_epoch(&self) -> MeshLaunchEpoch {
        ShardedMeshExecutor::launch_epoch(self)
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
    fn reclaim_under_pressure_with_standing(
        &mut self,
        make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
    ) -> (u64, magnitude_executor::MemoryStanding) {
        ShardedMeshExecutor::reclaim_under_pressure_with_standing(self, make_wake)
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
    /// Published per-request snapshots read by `Session` on the IPC thread.
    statuses: Arc<StatusTable>,
}

fn sharded_request_snapshot(r: &ShardedRequest, in_flight: bool) -> RequestSnapshot {
    let status = if in_flight {
        Status::AwaitingCompletion
    } else if !r.output.is_empty() || r.output.has_pending_finish() {
        Status::OutputBlocked
    } else if let Some(finish) = r.generation.finish_reason() {
        Status::Terminal(finish)
    } else {
        Status::Runnable
    };
    RequestSnapshot {
        status,
        prompt_tokens: r.generation.prompt().len(),
        cached_tokens: r.generation.detailed_usage().cached_tokens,
        resident_position: r.generation.resident_position(),
        output_tokens: r.generation.output_len(),
    }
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
        statuses: Arc<StatusTable>,
    ) -> Self {
        Self {
            active: VecDeque::new(),
            prefix_cache: PrefixCache::new(PrefixCacheCapacity {
                max_entries: retention_entries,
                workload_state_bytes: target_kv_budget_bytes,
            }),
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
            statuses,
        }
    }

    fn sync_statuses(&self) {
        if self.stopped.is_some() {
            self.statuses.clear();
        } else {
            self.statuses.replace(
                self.active
                    .iter()
                    .map(|r| (r.id, sharded_request_snapshot(r, false)))
                    .collect(),
            );
        }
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
            .filter(|req| req.retain && req.seq.is_some())
            .flat_map(|req| {
                prefix_cache.held(
                    req.source,
                    PrefixPath::of(&req.generation),
                    req.generation.resident_position(),
                )
            })
            .collect()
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
        // Drafter-enabled executors require matching `head_seq` checkpoints;
        // never retain `MethodCheckpoint::Plain` into `prefix_cache`.
        if executor.supports_drafter() {
            return;
        }
        let active = &self.active;
        let evicted = {
            let occupied = || executor.mesh_state_occupied_bytes();
            retain_sharded_checkpoint(
                &mut self.prefix_cache,
                &req.generation,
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
                req.sender.complete(
                    finish,
                    req.generation.detailed_usage(),
                    req.generation.method_identity().to_owned(),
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
        tracing::warn!(
            request = req.id.0,
            active_others = self.active.len(),
            prefix_cache_entries = self.prefix_cache.len(),
            error = %err,
            "sharded active request failed"
        );
        let solo_exhausted = self.active.is_empty() && self.prefix_cache.len() == 0;
        req.sender
            .fail(classify_sharded_request_error(err, solo_exhausted));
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
        mut started: StartedRound,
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
            let mut timing = ShardedLaunch::target(executor, &started, launch_work);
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
                    Ok(ok) => break Ok((ok, timing)),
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
                            if let Some(timer) = &mut timing {
                                timer.retried = true;
                            }
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let ((advance, verify_out), timing) = match verify_res {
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
        if let Some(timer) = timing {
            started.timed(TimedLaunch::Target, timer.duration(executor), 1, tokens_i32.len());
        }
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
        mut started: StartedRound,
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
            let mut timing = ShardedLaunch::target(executor, &started, launch_work);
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
                    Ok(ok) => break Ok((ok, timing)),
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
                            if let Some(timer) = &mut timing {
                                timer.retried = true;
                            }
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let ((seq_after, step_out), timing) = match step_res {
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
        if let Some(timer) = timing {
            started.timed(TimedLaunch::Target, timer.duration(executor), 1, tokens_i32.len());
        }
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

    #[inline(never)]
    fn finish_sharded_round(
        &mut self,
        mut req: Box<ShardedRequest>,
        effects: MethodEffects,
    ) -> Result<Reread, UnloadCause> {
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        if !effects.operations.is_empty() {
            let req_held_ids: BTreeSet<u64> = if req.retain {
                self.prefix_cache
                    .held(
                        req.source,
                        PrefixPath::of(&req.generation),
                        req.generation.resident_position(),
                    )
                    .collect()
            } else {
                BTreeSet::new()
            };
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
                &mut req.generation,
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
            match executor.reconcile_head_sequence(hs, req.generation.resident_position()) {
                Ok(reconciled) => req.head_seq = Some(reconciled),
                Err(err) => {
                    return self.fail_active_request(req, err);
                }
            }
        }

        if req.retain && req.generation.finish_reason().is_none() {
            let resident = req.generation.resident_position();
            let hit_branch = req.branches.contains(&resident);
            req.branches.retain(|&b| b > resident);
            if hit_branch {
                let point = if req.user_branch == Some(resident) {
                    CachePoint::UserBranch
                } else {
                    CachePoint::Branch
                };
                self.retain_request_checkpoint(&req, point);
            }
            if !req.prompt_boundary_retained
                && req.generation.prompt().len().checked_sub(1) == Some(resident)
            {
                self.retain_request_checkpoint(&req, CachePoint::PromptBoundary);
                req.prompt_boundary_retained = true;
            }
        }

        if req.generation.output_len() > 0 {
            if req.first_token_at.is_none() {
                req.first_token_at = Some(Instant::now());
            }
            if let Ok(out_tokens) = req.generation.take(req.generation.output_len()) {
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

        if let Some(finish) = req.generation.finish_reason() {
            let timings = sharded_request_timings(&req);
            // Retain terminal prefix checkpoint BEFORE dropping `req.seq`.
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            drop(req.head_seq.take());
            drop(req.seq.take());
            req.output.set_finish(finish, timings);
            if let Some((ready_finish, ready_timings)) = req.output.take_ready_finish() {
                req.sender.complete(
                    ready_finish,
                    req.generation.detailed_usage(),
                    req.generation.method_identity().to_owned(),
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

    fn command(&mut self, command: WorkerCommand, now: u64) -> Result<WorkerReply, String> {
        let result = self.handle_command(command, now);
        self.sync_statuses();
        result
    }

    fn event(&mut self, event: Event, now: u64) {
        self.handle_event(event, now);
        self.sync_statuses();
    }

    fn run(&mut self, now: u64) -> Result<Reread, UnloadCause> {
        let result = self.run_step(now);
        self.sync_statuses();
        result
    }
}

impl<E: ShardedExecutorOps> ShardedExecutionOwner<E> {
    fn handle_command(&mut self, command: WorkerCommand, _now: u64) -> Result<WorkerReply, String> {
        match command {
            WorkerCommand::AdmitWithMongrelKv { .. } => {
                Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                    RequestError::Input(
                        "MongrelKV page injection is not supported on TP-sharded mesh workers (fail-closed)"
                            .into(),
                    ),
                )))
            }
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
                // Skip prefix cache lookup/retention when a drafter is active:
                // `prefix_cache` currently stores `MethodCheckpoint::Plain` without
                // `head_seq` checkpoints, so resuming a drafter request from it would
                // fail method restoration or desync `head_seq` at position 0.
                let effective_retention = if supports_drafter {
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
                    admit_sharded_prefix_on(
                        executor.as_mut(),
                        &mut self.prefix_cache,
                        active,
                        &mut generation,
                        effective_retention,
                        pass_tokens,
                    )
                };
                let plan = match plan_res {
                    Ok(plan) => plan,
                    Err(err) => {
                        if self.is_executor_quarantined() {
                            let cause = self.quarantine_unload(None, err);
                            return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                        }
                        tracing::warn!(
                            active = self.active.len(),
                            prefix_cache_entries = self.prefix_cache.len(),
                            error = %err,
                            "sharded request admission failed during sequence/prefix creation"
                        );
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            classify_sharded_request_error(err, false),
                        )));
                    }
                };
                let head_seq = if supports_drafter {
                    let plan_held: BTreeSet<u64> = plan.source.into_iter().collect();
                    let mut head_pressure_reclaims = 0usize;
                    let head_res = loop {
                        let res = self
                            .executor
                            .as_ref()
                            .expect("executor checked present")
                            .create_head_sequence();
                        match res {
                            Ok(hs) => break Ok(hs),
                            Err(err) => {
                                let executor = self
                                    .executor
                                    .as_mut()
                                    .expect("executor checked present");
                                if !executor.is_quarantined()
                                    && is_sharded_state_pressure_error(&err)
                                    && try_relieve_sharded_pressure(
                                        executor.as_mut(),
                                        &mut self.prefix_cache,
                                        &self.active,
                                        &plan_held,
                                        true,
                                        &mut head_pressure_reclaims,
                                    )
                                {
                                    continue;
                                }
                                break Err(err);
                            }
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
                            tracing::warn!(
                                active = self.active.len(),
                                prefix_cache_entries = self.prefix_cache.len(),
                                error = %err,
                                "sharded request admission failed during drafter head sequence creation"
                            );
                            return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                                classify_sharded_request_error(err, false),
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
                self.active.push_back(Box::new(ShardedRequest {
                    id: request,
                    generation,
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
                    branches: plan.branches,
                    user_branch: plan.user_branch,
                    prompt_boundary_retained: plan.prompt_boundary_retained,
                }));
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
                                    .generation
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
                                            req.generation
                                                .finish_reason()
                                                .unwrap_or(FinishReason::Cancelled),
                                            timings,
                                        )
                                    });
                                req.sender.complete(
                                    finish,
                                    req.generation.detailed_usage(),
                                    req.generation.method_identity().to_owned(),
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
                let snap = self
                    .active
                    .iter()
                    .find(|r| r.id == request)
                    .map(|r| sharded_request_snapshot(r, false));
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

    fn handle_event(&mut self, event: Event, _now: u64) {
        match event {
            Event::Completion => {}
            Event::Reread => {
                self.bank_poll_owed = true;
            }
            Event::MemoryPressure => {
                let held = Self::held_entries_with(&self.prefix_cache, &self.active, None);
                if held.is_empty() {
                    self.prefix_cache.evict_all();
                } else {
                    while self.prefix_cache.release_unspared(&held) {}
                    while self.prefix_cache.len() > held.len()
                        && self.prefix_cache.evict_one(&held)
                    {}
                }
                let wakes = Arc::clone(&self.wakes);
                if let Some(executor) = self.executor.as_mut() {
                    let (_, standing) =
                        executor.reclaim_under_pressure_with_standing(&|| wakes.completion());
                    self.bank_standing = standing;
                    self.last_bank_poll = Some(Instant::now());
                    self.bank_poll_owed =
                        standing != magnitude_executor::MemoryStanding::Settled;
                } else {
                    self.bank_poll_owed = true;
                }
                if self.bank_standing != magnitude_executor::MemoryStanding::Settled
                    || self.bank_poll_owed
                {
                    self.wakes.completion().complete();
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

    fn run_step(&mut self, _now: u64) -> Result<Reread, UnloadCause> {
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
            .position(|r| r.output.is_empty() && !r.output.has_pending_finish())
        else {
            return Ok(self.bank_reread());
        };
        let mut req = self.active.remove(runnable_pos).expect("runnable request");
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
        // Publish `AwaitingCompletion` before entering the synchronous GPU
        // step so `Session` on the IPC thread answers `HostMessage::Status`
        // immediately while this step executes.
        self.statuses.set(req.id, sharded_request_snapshot(&req, true));
        let decode_waiting = self.active.iter().any(|r| {
            r.output.is_empty()
                && !r.output.has_pending_finish()
                && r.generation.resident_position() >= r.generation.prompt().len()
        });
        let prefill_places = self
            .executor
            .as_ref()
            .map(|ex| ex.group_places_for(decode_waiting).get())
            .unwrap_or(1);
        let allowance = clamped_sharded_round_allowance(
            &req.generation,
            req.retain,
            &req.branches,
            req.prompt_boundary_retained,
            self.prefix_cache.thresholds().min_prefix_hit,
            self.service.prefill_tokens().saturating_mul(prefill_places),
            self.service.decode_tokens,
        );
        let req_held_ids: BTreeSet<u64> = if req.retain {
            self.prefix_cache
                .held(
                    req.source,
                    PrefixPath::of(&req.generation),
                    req.generation.resident_position(),
                )
                .collect()
        } else {
            BTreeSet::new()
        };
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        if req.generation.is_adaptive_draft()
            && req.generation.resident_position() >= req.generation.prompt().len()
        {
            req.generation.observe_cover_reading(executor.launch_epoch().covering());
        }
        let started = match req
            .generation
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
                req.generation = generation;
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
                req.generation = generation;
                return self.fail_active_request(req, err);
            }
        };

        let forward = started.round_forward();
        if forward.prime.is_some() {
            req.generation = started.abandon();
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
                req.generation = started.abandon();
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
            req.generation = started.abandon();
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
                req.generation = generation;
                return self.fail_active_request(req, err);
            }
        };
        if seq_after.position() >= req.input.tokens().len() {
            req.encoded_vision.clear();
        }
        req.seq = Some(seq_after);
        req.generation = generation;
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
        let mut execution = ExecutionOwner::new(owner, Arc::new(Plain), pricing, Arc::default(), Arc::default());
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
                seq.checkpoint(),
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
                header.extend_from_slice(&Encoding::F32.ggml_id().to_le_bytes());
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
    fn sharded_launch_prices_reuse_but_not_row_class_or_verify_preparation() {
        let fixture = TestShardedMmFixture::new();
        let mut executor = fixture.build_executor(false, 256);
        let tokens = [1, 2];
        let seq = executor.create_sequence().unwrap();
        let timer = ShardedLaunch::begin(&*executor);
        executor.step_tokens(seq, &tokens, false).unwrap();
        assert!(timer.duration(&*executor).is_none());

        // Prefill prepared the same two-row class but only its last-row
        // readout. First verification still needs the multi-row readout.
        let mut seq = executor.create_sequence().unwrap();
        for warm in [false, true] {
            let timer = ShardedLaunch::begin(&*executor);
            let (advance, _) = executor
                .step_verify(seq, &tokens, None, 1, 1, false, false)
                .unwrap_or_else(|(_, err)| panic!("{err}"));
            assert_eq!(timer.duration(&*executor).is_some(), warm);
            seq = executor.abort_verify(advance);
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
                Arc::default(),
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
                Arc::default(),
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
            Arc::default(),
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
            Arc::default(),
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
        let statuses = Arc::new(StatusTable::default());
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
            statuses.clone(),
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
        // Published StatusTable is populated immediately on Admit before any run().
        let admitted_snap = statuses
            .get(request)
            .expect("StatusTable must publish request immediately on Admit");
        assert_eq!(admitted_snap.status, Status::Runnable);
        assert_eq!(admitted_snap.prompt_tokens, 4);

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
        assert_eq!(statuses.get(request), Some(snap));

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
        assert_eq!(statuses.get(request), Some(after_stop));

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
        assert_eq!(statuses.get(request), None);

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
                Arc::default(),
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
            Arc::default(),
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
            Arc::default(),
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
        exercise_sharded_pressure(false, 4);
    }

    #[test]
    fn sharded_timing_reaches_the_adaptive_controller_after_pressure() {
        exercise_sharded_pressure(true, 16);
    }

    fn exercise_sharded_pressure(adaptive: bool, max_tokens: usize) {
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
            fn launch_epoch(&self) -> MeshLaunchEpoch {
                self.inner.launch_epoch()
            }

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
        let method = Mtp::new("test-mtp-pressure", 2)
            .unwrap()
            .with_deferred_prefill_priming(32);
        let method = Arc::new(if adaptive { method.adaptive() } else { method });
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
            Arc::default(),
        );
        let prompt: Vec<TokenId> = (1..=8).map(TokenId).collect();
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
        for tick in 0..64 {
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
        assert_eq!(emitted.len(), max_tokens);
        let exec = owner.executor.as_ref().unwrap();
        assert_eq!(
            exec.reclaim_pressure_calls, 4,
            "must recover across 2 output-slot refusals + 2 drafter head-state refusals"
        );
        assert!(exec.drafter_steps >= 1, "drafter must run after recovery");

        let stats = owner.method.draft_runtime_stats();
        if adaptive {
            let stats = stats.unwrap();
            assert!(stats.draft_tps.is_some(), "missing draft rate: {stats:?}");
            assert!(stats.plain_seconds.is_some(), "missing plain price: {stats:?}");
        } else {
            assert!(stats.is_none());
        }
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
            Arc::default(),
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
            classify_sharded_request_error(oom_err.into(), false),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 20_971_520,
                available: 3_997_696,
            })
        );
        // General VRAM/staging refusal stays `Capacity(DeviceMemory)` even when solo,
        // mapping to `InsufficientMemory` rather than `Overloaded`.
        assert_eq!(
            classify_sharded_request_error(oom_err.into(), true),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 20_971_520,
                available: 3_997_696,
            })
        );
        // Enriched CUDA peer allocation OOM carries both requested & available bytes.
        let peer_oom = "CUDA driver error: CUDA peer device allocation: the driver refused an allocation of 41943040 bytes on cuda:1: the device has 12582912 of its 25769803776 bytes free (out of memory) (2)";
        assert_eq!(
            classify_sharded_request_error(peer_oom.into(), true),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 41_943_040,
                available: 12_582_912,
            })
        );
        // Solo exhausted KV/state refusal with `required > 0` maps to `ContextExceedsMemory`;
        // non-solo maps to retryable `Capacity(DeviceMemory)`.
        let kv_oom = "mesh KV provision: the driver refused an allocation of 209715200 bytes: the device has 35323904 of its 25296044032 bytes free";
        assert_eq!(
            classify_sharded_request_error(kv_oom.into(), true),
            RequestError::ContextExceedsMemory {
                required: 209_715_200,
                available: 35_323_904,
            }
        );
        assert_eq!(
            classify_sharded_request_error(kv_oom.into(), false),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 209_715_200,
                available: 35_323_904,
            })
        );
        // Unsized state/VRAM refusal (`required == 0`) stays `Capacity(DeviceMemory)`
        // (maps to `InsufficientMemory`, never `ContextExceedsMemory` or `Overloaded`).
        assert_eq!(
            classify_sharded_request_error(
                "provision sharded drafter head state: allocation failed: out of space".into(),
                true,
            ),
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 0,
                available: 0,
            })
        );
        // Non-OOM CUDA/driver/GPU fault maps to `Device(Execution)`, never `Input`.
        let cuda_fault = "CUDA peer kernel launch: an illegal memory access was encountered (700)";
        assert_eq!(
            classify_sharded_request_error(cuda_fault.into(), true),
            RequestError::Device(magnitude_executor::DeviceError::Execution(
                cuda_fault.into()
            ))
        );
        assert_eq!(
            classify_sharded_request_error("deferred prefill priming".into(), false),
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
            Arc::default(),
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

    /// Regression for GitHub Issue #982 (Bug B):
    /// `Execution::drain` and `Execution::stop` must ALWAYS terminalize every
    /// live request and in-flight round member before entering `Draining` or
    /// parking `ended: Some(owner)` in `Stopped`, so even when a flight stalls
    /// past `DRAIN_TIMEOUT` and `owner` remains parked at `queue.wait_release()`,
    /// no un-failed `PublicationSender` can ever deadlock `Session::progress()`.
    #[inline(never)]
    fn issue_982_make_in_flight_owner() -> (
        Box<Owner<fixtures::TestFamily>>,
        magnitude_scheduler::publication::PublicationReceiver,
    ) {
        use magnitude_executor::fixtures::PendingControl;
        use magnitude_executor::{Shaping, TokenId};
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::{
            EndOfGeneration, GenerationSeed, InputLayout, MethodChoice, Options, Sampling,
        };
        use magnitude_scheduler::prefix_cache::PrefixRetention;

        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(2),
            decode_tokens: 2,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let vocabulary = fixtures::tiny_definition().decoder.vocabulary as usize;
        let prompt = vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)];
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let opts = Options {
            vocabulary,
            max_tokens: 2,
            context_limit: 8,
            output_capacity: 4,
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
        let gen = GenerationSeed::new(prompt, layout, opts, None)
            .unwrap()
            .into_generation(Arc::new(Plain))
            .unwrap();

        let control = PendingControl::default();
        let (domain, bindings) = fixtures::fixture(Some(control));
        let mut owner = Box::new(Owner::new(domain, bindings, limits, Arc::new(Unwoken)).unwrap());
        let (_req, rx) = owner
            .admit(
                gen,
                PreparedModelInput::continuation_only(),
                PrefixRetention::Transient,
                4,
                0,
            )
            .unwrap();
        let (owner, ran) = (*owner).run(1).expect("submit into InFlight");
        assert!(ran.in_flight);
        (Box::new(owner), rx)
    }

    #[inline(never)]
    fn issue_982_make_draining_execution(
        owner: Box<Owner<fixtures::TestFamily>>,
        cache_dir: std::path::PathBuf,
    ) -> Box<ExecutionOwner<fixtures::TestFamily>> {
        let (pricing, _) = LoadPricing::fixture(
            magnitude_executor::platform::DeviceRequest::Automatic,
            false,
            Some(cache_dir),
        );
        Box::new(ExecutionOwner {
            execution: Execution::drain(*owner, UnloadCause::MemoryPressure),
            method: Arc::new(Plain),
            pricing,
            census: Arc::default(),
            last_census: None,
            statuses: Arc::default(),
        })
    }

    #[inline(never)]
    fn issue_982_stop_internal(
        owner: Box<Owner<fixtures::TestFamily>>,
    ) -> Box<Execution<fixtures::TestFamily>> {
        Box::new(Execution::stop(
            *owner,
            UnloadCause::Internal {
                reason: "synthetic census failure".into(),
            },
        ))
    }

    #[test]
    fn issue_982_execution_owner_drain_and_stop_always_terminalize_in_flight_members() {
        use magnitude_scheduler::publication::Publication;
        use std::task::{Context, Poll, Waker};

        let cache = tempfile::tempdir().unwrap();

        // 1. In-flight flight + `Execution::drain(_, MemoryPressure)` followed by
        //    `DRAIN_TIMEOUT` -> `Execution::Stopped { ended: Some(owner) }`:
        //    receiver must fail immediately with `ModelUnloaded(MemoryPressure)`
        //    and close even while `execution` keeps `ended: Some(owner)` alive.
        let (owner, mut rx) = issue_982_make_in_flight_owner();
        let mut execution = issue_982_make_draining_execution(owner, cache.path().to_owned());
        // Force `DRAIN_TIMEOUT` expiry by backdating `started`.
        if let Execution::Draining(_, _, started) = &mut execution.execution {
            *started = Instant::now() - DRAIN_TIMEOUT - Duration::from_secs(1);
        }
        let stopped = execution.run(2);
        assert_eq!(stopped, Err(UnloadCause::MemoryPressure));
        assert!(
            matches!(
                execution.execution,
                Execution::Stopped {
                    cause: UnloadCause::MemoryPressure,
                    ended: Some(_),
                }
            ),
            "timed-out drain parks ended: Some(owner) for Worker::close"
        );

        // While `execution` (and `ended: Some(owner)`) is STILL ALIVE, the
        // receiver must ALREADY have observed `ModelUnloaded(MemoryPressure)`
        // and stream EOF (`None`).
        let mut cx = Context::from_waker(Waker::noop());
        let msg = rx.poll_next(&mut cx);
        assert!(
            matches!(
                msg,
                Poll::Ready(Some(Publication::Failed(RequestError::ModelUnloaded {
                    cause: ModelUnloadCause::MemoryPressure,
                })))
            ),
            "expected ModelUnloaded(MemoryPressure) while ended owner is parked, got {msg:?}"
        );
        assert!(
            matches!(rx.poll_next(&mut cx), Poll::Ready(None)),
            "stream must close while ended owner is parked (no Session::progress deadlock)"
        );

        // 2. `Execution::stop(_, Internal)` (e.g. census count failure) must
        //    likewise fail live/in-flight requests while parking `ended: Some(owner)`.
        let (owner2, mut rx2) = issue_982_make_in_flight_owner();
        let _parked = issue_982_stop_internal(owner2);
        let msg2 = rx2.poll_next(&mut cx);
        assert!(
            matches!(
                msg2,
                Poll::Ready(Some(Publication::Failed(RequestError::Invariant(_))))
            ),
            "Execution::stop(Internal) must fail in-flight request with Invariant error, got {msg2:?}"
        );
        assert!(
            matches!(rx2.poll_next(&mut cx), Poll::Ready(None)),
            "stream must close immediately on Execution::stop(Internal)"
        );
    }

    #[test]
    fn sharded_admit_reclaims_pressure_and_classifies_exhaustion_as_capacity_503() {
        use magnitude_artifacts::InputLayout;
        use magnitude_executor::{MemoryStanding, Shaping};
        use magnitude_family_contracts::PreparedModelInput;
        use magnitude_generation::{EndOfGeneration, GenerationSeed, MethodChoice, Options};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct AdmitPressureExecutor {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            drafter: bool,
            fail_create_seq_remaining: usize,
            create_seq_err: String,
            fail_head_seq_remaining: AtomicUsize,
            head_seq_err: String,
            reclaim_state_calls: usize,
            reclaim_pressure_calls: usize,
            reclaim_rank0_calls: usize,
        }

        impl ShardedExecutorOps for AdmitPressureExecutor {
            fn is_quarantined(&self) -> bool { self.inner.is_quarantined() }
            fn hidden(&self) -> u64 { self.inner.hidden() }
            fn supports_vision(&self) -> bool { false }
            fn encode_vision(&mut self, _: &magnitude_family_contracts::PreparedVisionInput) -> Result<Vec<u8>, String> { Err("no vision".into()) }
            fn supports_drafter(&self) -> bool { self.drafter }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> { None }
            fn mesh_state_occupied_bytes(&self) -> u64 { self.inner.mesh_state_occupied_bytes() }
            fn reclaim_state_pools(&mut self) -> u64 {
                self.reclaim_state_calls += 1;
                self.inner.reclaim_state_pools()
            }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.reclaim_pressure_calls += 1;
                64 << 20
            }
            fn reclaim_rank0_under_pressure(&mut self) -> u64 {
                self.reclaim_rank0_calls += 1;
                64 << 20
            }
            fn poll_streamed_banks(
                &mut self,
                _make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
            ) -> MemoryStanding {
                MemoryStanding::Settled
            }
            fn store_allocations(&self) -> Vec<magnitude_executor::StoreAllocation> { self.inner.store_allocations() }
            fn observe_memory(&self) -> Vec<magnitude_executor::platform::DomainReading> { self.inner.observe_memory() }
            fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
                if self.fail_create_seq_remaining > 0 {
                    self.fail_create_seq_remaining -= 1;
                    return Err(self.create_seq_err.clone());
                }
                self.inner.create_sequence()
            }
            fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
                let rem = self.fail_head_seq_remaining.load(Ordering::SeqCst);
                if rem > 0 {
                    self.fail_head_seq_remaining.store(rem - 1, Ordering::SeqCst);
                    return Err(self.head_seq_err.clone());
                }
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

        let make_admit = |tokens: Vec<TokenId>, retention: PrefixRetention| -> WorkerCommand {
            let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
            let opts = Options {
                vocabulary: 32,
                max_tokens: 4,
                context_limit: 256,
                output_capacity: 16,
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Shaping::default()
                },
                suppressed_tokens: BTreeSet::new(),
                stop_tokens: BTreeSet::new(),
                seed: 1,
                forced_quantum: 0,
                method: MethodChoice::Plain,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
            };
            let seed = GenerationSeed::new(tokens, layout, opts, None).expect("seed");
            WorkerCommand::Admit(AdmitRequest {
                input: PreparedModelInput::continuation_only(),
                seed,
                retention,
                output_capacity: 8,
            })
        };

        let fixture = TestShardedMmFixture::new();
        let service = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(64),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let exec = Box::new(AdmitPressureExecutor {
            inner: fixture.build_executor(false, 256),
            drafter: false,
            fail_create_seq_remaining: 0,
            create_seq_err: "create mesh sequence: the ledger admits 0 of 134217728 bytes".into(),
            fail_head_seq_remaining: AtomicUsize::new(0),
            head_seq_err: "create sharded drafter head sequence: the driver refused an allocation of 33554432 bytes".into(),
            reclaim_state_calls: 0,
            reclaim_pressure_calls: 0,
            reclaim_rank0_calls: 0,
        });
        let mut owner = ShardedExecutionOwner::new(
            exec,
            Arc::new(Plain),
            service,
            Arc::new(TestShardedRecordingWakes),
            16 << 20,
            4,
            Arc::default(),
        );

        // 1. Seed an idle retained prefix checkpoint, then fail `create_sequence` once
        //    with a ledger refusal: admission must evict the idle entry, call
        //    `reclaim_state_pools()`, retry, and succeed!
        let prompt0: Vec<TokenId> = (0..72).map(|i| TokenId(((i % 13) + 1) as u32)).collect();
        let r0 = match owner
            .command(
                make_admit(
                    prompt0,
                    PrefixRetention::Retain {
                        cache_points: vec![],
                        user_branch: None,
                        partition: None,
                    },
                ),
                1,
            )
            .unwrap()
        {
            WorkerReply::Admitted { request, receiver } => (request, receiver),
            _ => panic!("expected Admitted"),
        };
        owner.run(2).unwrap();
        drop(r0.1);
        owner
            .command(WorkerCommand::Stop { request: r0.0 }, 3)
            .unwrap();
        assert!(owner.prefix_cache.len() >= 1);

        owner.executor.as_mut().unwrap().fail_create_seq_remaining = 1;
        let r1 = match owner
            .command(
                make_admit(vec![TokenId(4), TokenId(5)], PrefixRetention::Transient),
                4,
            )
            .unwrap()
        {
            WorkerReply::Admitted { request, receiver } => (request, receiver),
            _ => panic!("expected Admitted after prefix eviction"),
        };
        assert_eq!(owner.prefix_cache.len(), 0, "idle prefix must be evicted");
        assert!(
            owner.executor.as_ref().unwrap().reclaim_state_calls >= 1,
            "admission relief must call reclaim_state_pools() after prefix eviction"
        );
        owner
            .command(WorkerCommand::Stop { request: r1.0 }, 5)
            .unwrap();
        drop(r1.1);

        // 2. With empty prefix cache, fail `create_sequence` once: must fall back
        //    to `reclaim_under_pressure()`, retry, and succeed!
        owner.executor.as_mut().unwrap().fail_create_seq_remaining = 1;
        let r2 = match owner
            .command(
                make_admit(vec![TokenId(6), TokenId(7)], PrefixRetention::Transient),
                6,
            )
            .unwrap()
        {
            WorkerReply::Admitted { request, receiver } => (request, receiver),
            _ => panic!("expected Admitted after pressure reclaim"),
        };
        assert!(
            owner.executor.as_ref().unwrap().reclaim_pressure_calls >= 1,
            "admission relief must fall back to reclaim_under_pressure()"
        );
        owner
            .command(WorkerCommand::Stop { request: r2.0 }, 7)
            .unwrap();
        drop(r2.1);

        // 3. Persistent exhaustion on `create_sequence`: must classify as
        //    `RequestError::Capacity` (HTTP 503) with parsed `required == 134217728`,
        //    NOT `RequestError::Input` (HTTP 400)!
        owner.executor.as_mut().unwrap().fail_create_seq_remaining = 100;
        let refused = owner
            .command(
                make_admit(vec![TokenId(8), TokenId(9)], PrefixRetention::Transient),
                8,
            )
            .unwrap();
        let WorkerReply::AdmissionRefused(err) = refused else {
            panic!("expected AdmissionRefused on persistent create_sequence exhaustion");
        };
        assert_eq!(
            err,
            AdmissionError::Refused(RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 134_217_728,
                available: 0,
            })),
            "exhausted sharded admission must classify as RequestError::Capacity (503)"
        );

        // 4. Persistent exhaustion on `create_head_sequence` (drafter path):
        //    must invoke `reclaim_rank0_under_pressure()` and classify as
        //    `RequestError::Capacity` (503) with `required == 33554432`!
        {
            let ex = owner.executor.as_mut().unwrap();
            ex.fail_create_seq_remaining = 0;
            ex.drafter = true;
            ex.fail_head_seq_remaining.store(100, Ordering::SeqCst);
            ex.reclaim_rank0_calls = 0;
        }
        let head_refused = owner
            .command(
                make_admit(vec![TokenId(10), TokenId(11)], PrefixRetention::Transient),
                9,
            )
            .unwrap();
        assert!(
            owner.executor.as_ref().unwrap().reclaim_rank0_calls >= 1,
            "create_head_sequence exhaustion must invoke reclaim_rank0_under_pressure()"
        );
        let WorkerReply::AdmissionRefused(head_err) = head_refused else {
            panic!("expected AdmissionRefused on persistent create_head_sequence exhaustion");
        };
        assert_eq!(
            head_err,
            AdmissionError::Refused(RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
                required: 33_554_432,
                available: 0,
            })),
            "exhausted create_head_sequence must classify as RequestError::Capacity (503)"
        );
    }

    #[test]
    fn sharded_memory_pressure_updates_standing_and_wakes() {
        use magnitude_executor::MemoryStanding;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingWakes {
            completions: Arc<AtomicUsize>,
        }
        impl Wakes for CountingWakes {
            fn completion(&self) -> magnitude_executor::CompletionWake {
                let c = Arc::clone(&self.completions);
                magnitude_executor::CompletionWake::new(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            }
            fn publication(
                &self,
                _request: RequestId,
                _wake: magnitude_scheduler::publication::PublicationWake,
            ) {
            }
            fn pressure(&self) -> Box<dyn Fn() + Send + Sync> {
                Box::new(|| {})
            }
        }

        struct PressureStandingExecutor {
            inner: Box<magnitude_executor::ShardedMeshExecutor>,
            standing_on_pressure: MemoryStanding,
            reclaim_calls: usize,
        }

        impl ShardedExecutorOps for PressureStandingExecutor {
            fn is_quarantined(&self) -> bool { self.inner.is_quarantined() }
            fn hidden(&self) -> u64 { self.inner.hidden() }
            fn supports_vision(&self) -> bool { false }
            fn encode_vision(&mut self, _: &magnitude_family_contracts::PreparedVisionInput) -> Result<Vec<u8>, String> { Err("no vision".into()) }
            fn supports_drafter(&self) -> bool { false }
            fn drafter_domain_id(&self) -> Option<ResourceDomainId> { None }
            fn mesh_state_occupied_bytes(&self) -> u64 { self.inner.mesh_state_occupied_bytes() }
            fn reclaim_state_pools(&mut self) -> u64 { self.inner.reclaim_state_pools() }
            fn reclaim_under_pressure(&mut self) -> u64 {
                self.reclaim_calls += 1;
                256 << 20
            }
            fn reclaim_under_pressure_with_standing(
                &mut self,
                _make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
            ) -> (u64, MemoryStanding) {
                self.reclaim_calls += 1;
                (256 << 20, self.standing_on_pressure)
            }
            fn poll_streamed_banks(
                &mut self,
                _make_wake: &dyn Fn() -> magnitude_executor::CompletionWake,
            ) -> MemoryStanding {
                self.standing_on_pressure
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
        let completions = Arc::new(AtomicUsize::new(0));
        let exec = Box::new(PressureStandingExecutor {
            inner: fixture.build_executor(false, 256),
            standing_on_pressure: MemoryStanding::Active,
            reclaim_calls: 0,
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
            Arc::new(CountingWakes {
                completions: Arc::clone(&completions),
            }),
            16 << 20,
            4,
            Arc::default(),
        );
        assert_eq!(owner.bank_standing, MemoryStanding::Settled);
        assert_eq!(completions.load(Ordering::SeqCst), 0);

        owner.event(Event::MemoryPressure, 1);

        assert_eq!(
            owner.executor.as_ref().unwrap().reclaim_calls,
            1,
            "Event::MemoryPressure must invoke reclaim_under_pressure_with_standing"
        );
        assert_eq!(
            owner.bank_standing,
            MemoryStanding::Active,
            "Event::MemoryPressure must update bank_standing from no-growth bank poll"
        );
        assert!(
            owner.bank_poll_owed,
            "Active standing after MemoryPressure must keep bank_poll_owed set"
        );
        assert!(
            completions.load(Ordering::SeqCst) >= 1,
            "Event::MemoryPressure must wake an idle worker immediately via wakes.completion().complete()"
        );
        assert!(matches!(
            owner.bank_reread(),
            Reread::Stands {
                changed: true,
                ceiling: Some(d),
                ..
            } if d == std::time::Duration::from_millis(250)
        ));
    }
}

//! The worker's thread-confined execution owner over the family-neutral
//! scheduler. Only the closed scheduler command vocabulary reaches it.

use crate::error::UnloadCause;
use crate::execution::{LoadPricing, load_measures};
use crate::census::AllocationCensus;
use magnitude_executor::{
    ExpertCover, FeatureReader, FeatureRows, FeatureSpan, ProgramFamily, RequestId, Sampling,
    SelectSpec, ShardedMeshExecutor, TokenId,
};
use magnitude_generation::{FinishReason, FrontGrant, Generation, Method, OutputToken, RoundStart};
use magnitude_scheduler::{
    owner::{AdmissionError, Owner, Ran, Status},
    protocol::{
        AdmitRequest, RequestSnapshot, RoomAnswer, RoomGrant, RoomRefusal, WorkerCommand,
        WorkerReply,
    },
    publication::{
        ModelUnloadCause, PublicationQueue, PublicationSender, PublishError, RequestError,
        RequestTimings,
    },
    serving::ServingCensus,
    worker::{Driven, Event, Reread, Wakes},
    ServiceLimits,
};
use magnitude_state::MeshSequenceState;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::Instant;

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
    Draining(Owner<F>, UnloadCause),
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
                Execution::Draining(_, cause) | Execution::Stopped { cause, .. } => {
                    Ok(WorkerReply::AdmissionRefused(unloaded(cause)))
                }
            },
            WorkerCommand::Stop { request } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _) =
                    &mut self.execution
                {
                    owner.stop(request);
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => Ok(WorkerReply::Status(match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _) => {
                    owner.snapshot(request)
                }
                Execution::Stopped { .. } => None,
            })),
            WorkerCommand::Observe => match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _) => owner.observe(),
                Execution::Stopped { cause, .. } => Err(format!("execution stopped: {cause}")),
            },
            WorkerCommand::ClaimMeasurementRoom { bytes } => Ok(WorkerReply::MeasurementRoom(match &mut self.execution {
                Execution::Serving(owner) => owner.claim_measurement_room(bytes),
                // An ending model holds no claim; its end answers the host.
                Execution::Draining(..) | Execution::Stopped { .. } => RoomGrant::released(),
            })),
            WorkerCommand::AttachMeasurementProcess { process } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _) = &mut self.execution {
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
                Execution::Serving(owner) | Execution::Draining(owner, _) => {
                    owner.publication_wake(request, wake)
                }
                Execution::Stopped { .. } => {}
            },
            Event::ReleaseMeasurementRoom => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _) = &mut self.execution {
                    owner.release_measurement_room();
                }
            }
            Event::Cancel(request) => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _) => owner.cancel(request),
                Execution::Stopped { .. } => {}
            },
            // The owner reads memory when it next runs: the reader marks the
            // pressure event it was woken for.
            Event::MemoryPressure => {}
            // The worker's timed reading is due: the owner reads memory when
            // it next runs.
            Event::Reread => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _) => owner.reread(),
                Execution::Stopped { .. } => {}
            },
            Event::Close => {
                self.execution = match self.take() {
                    Execution::Serving(mut owner) => {
                        owner.terminate_all(RequestError::WorkerClosed);
                        Execution::Draining(owner, UnloadCause::Shutdown)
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
                        self.execution = Execution::Draining(owner, UnloadCause::MemoryPressure)
                    }
                    Ok((owner, Ran { reread, .. })) => match self.count(&owner) {
                        Ok(()) => {
                            self.execution = Execution::Serving(owner);
                            return Ok(reread);
                        }
                        Err(reason) => {
                            self.execution = Execution::Stopped {
                                cause: UnloadCause::Internal { reason },
                                ended: None,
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
                Execution::Draining(owner, cause) => match owner.run(now) {
                    Ok((owner, Ran { in_flight: false, .. })) => {
                        self.execution = Execution::Stopped { cause, ended: Some(owner) }
                    }
                    // A draining owner answers no shortage: its flight's end
                    // is all it waits for.
                    Ok((owner, Ran { .. })) => {
                        self.execution = Execution::Draining(owner, cause);
                        return Ok(Reread::Settled);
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
                    // the load is made (`magnitude_executor::settle`).
                    magnitude_executor::settle::settle();
                    self.execution = Execution::Stopped { cause: cause.clone(), ended };
                    return Err(cause);
                }
            }
        }
    }
}

struct NoopFeatureReader;

impl FeatureReader for NoopFeatureReader {
    fn read(&mut self, _span: &FeatureSpan) -> Result<FeatureRows, String> {
        Err("sharded plain execution produces no draft features".into())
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

struct ShardedRequest {
    id: RequestId,
    generation: Generation,
    input: magnitude_family_contracts::PreparedModelInput,
    seq: Option<MeshSequenceState>,
    sender: PublicationSender,
    retirement: Option<magnitude_scheduler::publication::Retirement>,
    output: ShardedOutputBuffer,
    started_at: Instant,
    first_token_at: Option<Instant>,
}

/// Release physical sequence state and signal request retirement to the
/// worker session (idempotent if already retired).
fn retire_request(
    seq: &mut Option<MeshSequenceState>,
    retirement: &mut Option<magnitude_scheduler::publication::Retirement>,
) {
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

/// Select one token from full `logits` using the exact same shaping
/// (`shape_rows`) and Philox4x32-10 Gumbel-max categorical/greedy selection
/// (`sample_rows`) as ordinary single-device `ExecutionOwner`.
pub(crate) fn select_token_from_spec(
    logits: &[f32],
    spec: &SelectSpec,
) -> Result<TokenId, String> {
    if logits.is_empty() {
        return Err("selection received empty logits".into());
    }
    let shaping = spec.shaping.validate().map_err(str::to_owned)?;
    let vocab = logits.len();
    let mut values = logits.to_vec();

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
    let mut maximum = f32::NEG_INFINITY;
    let mut nonfinite = false;
    for (token, slot) in values.iter_mut().enumerate() {
        let mut v = *slot;
        if tempered {
            v /= shaping.temperature;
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
        maximum = maximum.max(v);
    }
    if nonfinite {
        return Err("selection logits contain NaN or +inf".into());
    }
    if maximum == f32::NEG_INFINITY {
        return Err("selection has no competing finite token".into());
    }

    // 3. Apply top-k, min-p, and fixed-point top-p cuts matching `shape_rows`.
    let has_top_k = shaping.top_k > 0;
    let has_min_p = shaping.min_p > 0.0;
    let has_top_p = shaping.top_p < 1.0;
    if tempered && (has_top_k || has_min_p || has_top_p) {
        let need = shaping.top_k as usize;
        let threshold = if has_top_k && need <= vocab {
            let mut keys: Vec<u32> = values.iter().map(|&v| finite_ordered_key(v)).collect();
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

    // 4. Sample (Philox4x32-10 Gumbel-max for Categorical, argmax for Greedy).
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
    if best_token == u32::MAX {
        return Err("selection produced no finite token".into());
    }
    Ok(TokenId(best_token))
}

/// Thread-confined multi-GPU serving owner implementing [`Driven`] over a
/// [`ShardedMeshExecutor`] (`P >= 2`), supporting interleaved multi-sequence
/// prefill and decode through the ordinary worker protocol.
pub(crate) struct ShardedExecutionOwner {
    executor: Option<Box<ShardedMeshExecutor>>,
    method: Arc<dyn Method>,
    service: ServiceLimits,
    wakes: Arc<dyn Wakes>,
    next_request_id: u64,
    active: VecDeque<ShardedRequest>,
    measurement_room_claim: Option<u64>,
    stopped: Option<UnloadCause>,
}

impl ShardedExecutionOwner {
    pub fn new(
        executor: Box<ShardedMeshExecutor>,
        method: Arc<dyn Method>,
        service: ServiceLimits,
        wakes: Arc<dyn Wakes>,
    ) -> Self {
        Self {
            executor: Some(executor),
            method,
            service,
            wakes,
            next_request_id: 1,
            active: VecDeque::new(),
            measurement_room_claim: None,
            stopped: None,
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
                        retire_request(&mut req.seq, &mut req.retirement);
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
                retire_request(&mut req.seq, &mut req.retirement);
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
}

impl Driven for ShardedExecutionOwner {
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
                if !input.vision().is_empty() || !input.layout().spans().is_empty() {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "sharded multi-GPU worker does not yet support multimodal/vision inputs"
                                .into(),
                        ),
                    )));
                }
                // `PrefixRetention::Retain` is advisory/permitted caching (used by
                // default ordinary chat `cache_prompt = true` and Anthropic /
                // Responses `PromptCache::Allowed`). Admit it transiently without
                // prefix reuse (`resume_at(None)` -> `cached_tokens == 0`) rather
                // than rejecting default chat traffic.
                let _ = retention;
                if !input.tokens().is_empty() && input.tokens() != seed.prompt() {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "prepared input tokens do not match generation seed prompt".into(),
                        ),
                    )));
                }
                let Some(executor) = self.executor.as_mut() else {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::WorkerClosed,
                    )));
                };
                let mut generation = seed.into_generation(self.method.clone())?;
                if let Err(err) = generation.resume_at(None) {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(err),
                    )));
                }
                let seq = match executor.create_sequence() {
                    Ok(seq) => seq,
                    Err(err) => {
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::Input(err),
                        )));
                    }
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
                self.active.push_back(ShardedRequest {
                    id: request,
                    generation,
                    input,
                    seq: Some(seq),
                    sender,
                    retirement: Some(retirement),
                    output: ShardedOutputBuffer::default(),
                    started_at: Instant::now(),
                    first_token_at: None,
                });
                self.wakes.completion().complete();
                Ok(WorkerReply::Admitted { request, receiver })
            }
            WorkerCommand::Stop { request } => {
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    if let Some(mut req) = self.active.remove(pos) {
                        let timings = RequestTimings::default();
                        req.sender.complete(
                            FinishReason::Cancelled,
                            req.generation.detailed_usage(),
                            req.generation.method_identity().to_owned(),
                            timings,
                        );
                        retire_request(&mut req.seq, &mut req.retirement);
                    }
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => {
                let snap = self.active.iter().find(|r| r.id == request).map(|r| {
                    RequestSnapshot {
                        status: Status::Runnable,
                        prompt_tokens: r.generation.prompt().len(),
                        cached_tokens: r.generation.detailed_usage().cached_tokens,
                        resident_position: r.generation.resident_position(),
                        output_tokens: r.generation.generated().len(),
                    }
                });
                Ok(WorkerReply::Status(snap))
            }
            WorkerCommand::Observe => {
                if let Some(cause) = &self.stopped {
                    return Err(format!("execution stopped: {cause}"));
                }
                let Some(executor) = self.executor.as_ref() else {
                    return Err("execution stopped".into());
                };
                Ok(WorkerReply::Observed {
                    stores: executor.store_allocations(),
                    readings: executor.observe_memory(),
                    serving: ServingCensus {
                        group_places: std::num::NonZeroUsize::new(self.active.len().max(1))
                            .unwrap_or(std::num::NonZeroUsize::MIN),
                        group_capacity: self.service.conversations,
                        experts: None,
                    },
                })
            }
            WorkerCommand::ClaimMeasurementRoom { bytes } => {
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
            WorkerCommand::AttachMeasurementProcess { .. } | WorkerCommand::Reprice => {
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _now: u64) {
        match event {
            Event::Completion | Event::MemoryPressure | Event::Reread => {}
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
                                    retire_request(&mut removed.seq, &mut removed.retirement);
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
                        retire_request(&mut req.seq, &mut req.retirement);
                    }
                }
            }
            Event::Close => {
                self.measurement_room_claim = None;
                while let Some(mut req) = self.active.pop_front() {
                    req.sender.fail(RequestError::WorkerClosed);
                    retire_request(&mut req.seq, &mut req.retirement);
                }
                self.stopped = Some(UnloadCause::Shutdown);
            }
        }
    }

    fn run(&mut self, _now: u64) -> Result<Reread, UnloadCause> {
        if let Some(cause) = &self.stopped {
            magnitude_executor::settle::settle();
            return Err(cause.clone());
        }
        // First retry publishing any buffered tokens and complete any finished
        // requests whose output buffer is now completely drained.
        self.flush_all_pending();

        // Pick the next active request whose output queue has room (not blocked
        // on unpublished tokens or pending completion).
        let Some(runnable_pos) = self
            .active
            .iter()
            .position(|r| r.output.is_empty() && !r.output.has_pending_finish())
        else {
            return Ok(Reread::Settled);
        };
        let mut req = self.active.remove(runnable_pos).expect("runnable request");
        if !req.sender.receiver_open() {
            retire_request(&mut req.seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
            }
            return Ok(Reread::Settled);
        }
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };

        let allowance = if req.generation.resident_position() < req.generation.prompt().len() {
            self.service.prefill_tokens().max(1)
        } else {
            1
        };
        let started = match req
            .generation
            .start_round(req.id, allowance, FrontGrant::Plain)
        {
            Ok(RoundStart::Target(started)) => started,
            Ok(RoundStart::Method(generation, _)) => {
                req.generation = generation;
                req.sender.fail(RequestError::Input(
                    "sharded worker currently supports plain generation".into(),
                ));
                retire_request(&mut req.seq, &mut req.retirement);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                }
                return Ok(Reread::Settled);
            }
            Err((generation, err)) => {
                req.generation = generation;
                req.sender.fail(RequestError::Input(err));
                retire_request(&mut req.seq, &mut req.retirement);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                }
                return Ok(Reread::Settled);
            }
        };

        let forward = started.round_forward();
        let tokens_i32: Vec<i32> = forward.tokens.iter().map(|t| t.0 as i32).collect();
        let needs_selection = !forward.selects.is_empty();
        let needs_logits = forward.selects.iter().any(|s| {
            s.mask.is_some()
                || !matches!(s.sampling, Sampling::Greedy)
                || !s.shaping.is_identity()
        });
        let select_spec = forward.selects.first().cloned();

        let seq = req.seq.take().expect("active request holds MeshSequenceState");
        let row_coords = match coordinates_for(&req.input, seq.position(), tokens_i32.len()) {
            Ok(coords) => coords,
            Err(err) => {
                drop(seq);
                let _ = started.abandon();
                req.sender.fail(RequestError::Input(err));
                retire_request(&mut req.seq, &mut req.retirement);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                }
                return Ok(Reread::Settled);
            }
        };
        let launch_work = magnitude_executor::LaunchWork::of([forward.kind]);
        let (seq_after, step_out) = match executor.step_tokens_with_work_recoverable(
            seq,
            &tokens_i32,
            Some(&row_coords),
            needs_logits,
            launch_work,
        ) {
            Ok(ok) => ok,
            Err((seq_back, err)) => {
                drop(seq_back);
                let _ = started.abandon();
                req.sender.fail(RequestError::Input(err));
                retire_request(&mut req.seq, &mut req.retirement);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                }
                return Ok(Reread::Settled);
            }
        };
        req.seq = Some(seq_after);

        let samples = if needs_selection {
            let chosen = if let (Some(logits), Some(spec)) =
                (step_out.full_logits.as_deref(), select_spec.as_ref())
            {
                match select_token_from_spec(logits, spec) {
                    Ok(tok) => tok,
                    Err(err) => {
                        let _ = started.abandon();
                        req.sender.fail(RequestError::Input(err));
                        retire_request(&mut req.seq, &mut req.retirement);
                        if self.has_runnable_request() {
                            self.wakes.completion().complete();
                        }
                        return Ok(Reread::Settled);
                    }
                }
            } else {
                TokenId(step_out.argmax_token)
            };
            vec![chosen]
        } else {
            Vec::new()
        };

        let mut reader = NoopFeatureReader;
        let transition = match started.prepare_round_transition(
            req.id,
            &samples,
            Vec::new(),
            None,
            &mut reader,
        ) {
            Ok(t) => t,
            Err(err) => {
                let _ = started.abandon();
                req.sender.fail(RequestError::Input(err));
                retire_request(&mut req.seq, &mut req.retirement);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                }
                return Ok(Reread::Settled);
            }
        };
        let (mut generation, _effects) = started.commit(transition);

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
            retire_request(&mut req.seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
            }
            return Ok(Reread::Settled);
        }

        if let Some(finish) = generation.finish_reason() {
            let now_inst = Instant::now();
            let prompt_ns = req
                .first_token_at
                .unwrap_or(now_inst)
                .saturating_duration_since(req.started_at)
                .as_nanos() as u64;
            let predicted_ns = req
                .first_token_at
                .map(|t| now_inst.saturating_duration_since(t).as_nanos() as u64)
                .unwrap_or(0);
            let timings = RequestTimings {
                prompt_ns,
                predicted_ns,
            };
            drop(req.seq.take());
            req.output.set_finish(finish, timings);
            if let Some((ready_finish, ready_timings)) = req.output.take_ready_finish() {
                req.sender.complete(
                    ready_finish,
                    generation.detailed_usage(),
                    generation.method_identity().to_owned(),
                    ready_timings,
                );
                retire_request(&mut req.seq, &mut req.retirement);
            } else {
                // Output queue is still full: keep request active until every
                // buffered token is delivered, NEVER dropping tokens or
                // completing early.
                req.generation = generation;
                self.active.push_back(req);
            }
        } else {
            req.generation = generation;
            self.active.push_back(req);
        }

        if self.has_runnable_request() {
            self.wakes.completion().complete();
        }
        Ok(Reread::Settled)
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
}

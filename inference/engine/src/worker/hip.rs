//! Single-resident HIP sequence behind the engine's ordinary generation and publication protocol.
use super::{
    execution::{select_token_from_spec_owned, HostFeatureReader},
    ExecutionReady,
};
use crate::{
    census::AllocationCensus,
    error::{LoadError, UnloadCause},
    options::{ExecutionManifest, ResourcePlanSummary},
};
use magnitude_artifacts::Package;
use magnitude_executor::{
    platform::{DomainReading, DomainRole, MemoryConstraint},
    RequestId, StoreAllocation,
};
use magnitude_generation::{FrontGrant, Generation, Method, PrefixReuse, RoundStart};
use magnitude_scheduler::{
    owner::{AdmissionError, Status},
    protocol::{RequestSnapshot, RoomAnswer, RoomGrant, RoomRefusal, WorkerCommand, WorkerReply},
    publication::{
        PublicationQueue, PublicationSender, PublicationWakeKind, RequestError, RequestTimings,
        Retirement,
    },
    serving::ServingCensus,
    worker::{Driven, Event, Reread, Wakes},
};
use seismic::{DeviceTopology, Executor, ExecutorSelector, StoreId};
use std::{collections::VecDeque, num::NonZeroUsize, rc::Rc, sync::Arc, time::Instant};

fn configuration(reason: impl Into<String>) -> LoadError {
    LoadError::Configuration {
        reason: reason.into(),
    }
}

pub(super) fn load(
    manifest: &ExecutionManifest,
    package: &Package,
    topology: &DeviceTopology,
    info: Executor,
    wakes: Arc<dyn Wakes>,
) -> Result<(Box<dyn Driven<Stopped = UnloadCause>>, ExecutionReady), LoadError> {
    let ExecutorSelector::Hip { uuid } = info.selector() else {
        return Err(configuration("expected HIP device"));
    };
    let context = manifest.definition.decoder.context_limit;
    let context =
        u32::try_from(context).map_err(|_| configuration("context exceeds HIP index domain"))?;
    let store = topology
        .first_store(&info, seismic::Contract::DeviceOnly)
        .ok_or_else(|| configuration("HIP device has no local memory"))?;
    let identity = topology
        .store_identity(store)
        .expect("device store identity");
    let queue = seismic_hip::Queue::open(uuid).map_err(configuration)?;
    let (free, total) = queue.memory().map_err(configuration)?;
    let plan = magnitude_executor_hip::MemoryPlan::from_headers(
        &manifest.definition,
        &manifest.package.target.tensors,
    )
    .map_err(configuration)?;
    if manifest
        .model
        .weight_bound
        .is_some_and(|bound| plan.weights > bound.bytes())
    {
        return Err(configuration(
            "weight bound is too small for resident HIP weights",
        ));
    }
    let required = plan
        .at_context(u64::from(context))
        .map_err(configuration)?
        .0;
    if required > free as u64 {
        return Err(LoadError::InsufficientMemory {
            purpose: "native HIP weights and context".into(),
            store: identity,
            memory: crate::error::InsufficientMemory {
                required,
                available: free as u64,
            },
        });
    }
    let artifacts = manifest
        .kernel_cache
        .as_ref()
        .map(|_| seismic::ProgramStore::user());
    let cache = artifacts
        .as_deref()
        .map(|s| s as &dyn seismic::ArtifactStore);
    let (model, weight_bytes, state_bytes, scratch_bytes) = if plan.streaming.is_some() {
        let slots = plan
            .bank_slots(
                u64::from(context),
                free as u64,
                manifest.model.weight_bound.map(|bound| bound.bytes()),
            )
            .map_err(configuration)?;
        let m =
            magnitude_executor_hip::Qwen4Model::load(&queue, package, context, &plan, slots, cache)
                .map_err(configuration)?;
        let bytes = (m.weight_bytes, m.state_bytes, m.scratch_bytes);
        (HipDecoder::Qwen4(Box::new(m)), bytes.0, bytes.1, bytes.2)
    } else {
        let m = magnitude_executor_hip::Model::load_cached(queue.clone(), package, context, cache)
            .map_err(configuration)?;
        let bytes = (m.weight_bytes, m.state_bytes, m.scratch_bytes);
        (HipDecoder::Lfm2(Box::new(m)), bytes.0, bytes.1, bytes.2)
    };
    let mut policy = manifest.model.clone();
    policy.kv_codec = magnitude_state::KvCodec::Dense;
    let method = policy
        .factory(&manifest.package.identity.to_string(), false)
        .map_err(configuration)?;
    let mut service = manifest.service.clone();
    service.conversations = NonZeroUsize::MIN;
    let allocation = StoreAllocation {
        store: identity,
        model_bytes: weight_bytes,
        context_bytes: state_bytes,
        compute_bytes: scratch_bytes,
        auxiliary_bytes: 0,
    };
    let census = AllocationCensus {
        stores: vec![allocation],
        serving: ServingCensus {
            group_places: NonZeroUsize::MIN,
            group_capacity: NonZeroUsize::MIN,
            experts: None,
        },
    };
    let ready = ExecutionReady {
        model: policy,
        service: service.clone(),
        resources: ResourcePlanSummary {
            domain_capacity_bytes: total as u64,
            planned_bytes: weight_bytes + state_bytes + scratch_bytes,
            immutable_bytes: weight_bytes,
            state_bytes,
            scratch_bytes,
            active_sequences: 1,
            in_flight_sequences: 1,
            retained_sequences: 0,
            retention_entries: 0,
            history_rows: context as usize,
        },
        device: info.selector(),
        active_devices: vec![info.selector()],
        split_percents: vec![],
        interconnect: None,
        single_gpu_reason: None,
        supports_vision: false,
        backend: seismic::BackendName::Hip,
        census: census.clone(),
    };
    Ok((
        Box::new(Owner {
            model,
            queue,
            method,
            census,
            store,
            wakes,
            requests: VecDeque::new(),
            next: 1,
            prefill: service.prefill_tokens(),
            closing: false,
        }),
        ready,
    ))
}

struct Request {
    id: RequestId,
    generation: Option<Generation>,
    sender: PublicationSender,
    retirement: Retirement,
    started: Option<Instant>,
    first: Option<Instant>,
    bank_start: Option<(u64, u64, u64)>,
}

enum RoundError {
    Request(String),
    Device(String),
}

impl From<String> for RoundError {
    fn from(reason: String) -> Self {
        Self::Request(reason)
    }
}
impl From<&str> for RoundError {
    fn from(reason: &str) -> Self {
        Self::Request(reason.to_owned())
    }
}

enum HipDecoder {
    Lfm2(Box<magnitude_executor_hip::Model>),
    Qwen4(Box<magnitude_executor_hip::Qwen4Model>),
}

impl HipDecoder {
    fn reset(&mut self) {
        match self {
            Self::Lfm2(m) => m.reset(),
            Self::Qwen4(m) => m.reset(),
        }
    }
    fn step(&mut self, token: u32, readout: bool) -> Result<Option<Vec<f32>>, String> {
        match self {
            Self::Lfm2(m) => m.step(token, readout),
            Self::Qwen4(m) => m.step(token, readout),
        }
    }
    fn bank_stats(&self) -> Option<(u64, u64, u64)> {
        match self {
            Self::Lfm2(_) => None,
            Self::Qwen4(m) => Some(m.bank_stats()),
        }
    }
}

struct Owner {
    model: HipDecoder,
    queue: Rc<seismic_hip::Queue>,
    method: Arc<dyn Method>,
    census: AllocationCensus,
    store: StoreId,
    wakes: Arc<dyn Wakes>,
    requests: VecDeque<Request>,
    next: u64,
    prefill: usize,
    closing: bool,
}

impl Owner {
    fn remove(&mut self, id: RequestId) {
        if let Some(i) = self.requests.iter().position(|r| r.id == id) {
            let req = self.requests.remove(i).expect("live request");
            req.retirement.retire();
        }
    }

    fn advance(&mut self, req: &mut Request) -> Result<(), RoundError> {
        if req.started.is_none() {
            req.bank_start = self.model.bank_stats();
            self.model.reset();
            req.started = Some(Instant::now());
            req.sender.began();
        }
        let generation = req.generation.take().expect("round owns its generation");
        let started = match generation
            .start_round(req.id, self.prefill.max(1), FrontGrant::Plain)
            .map_err(|(_, e)| e)?
        {
            RoundStart::Target(s) => s,
            RoundStart::Method(..) => return Err("unsupported draft operation on HIP".into()),
        };
        let forward = started.round_forward();
        let mut samples = Vec::new();
        if forward.selects.len() > 1 {
            return Err("HIP supports one plain readout per round".into());
        }
        for (i, t) in forward.tokens.iter().enumerate() {
            let select = (i + 1 == forward.tokens.len())
                .then(|| forward.selects.first())
                .flatten();
            if let Some(logits) = self
                .model
                .step(t.0, select.is_some())
                .map_err(RoundError::Device)?
            {
                samples.push(select_token_from_spec_owned(
                    logits,
                    select.expect("readout requested"),
                )?);
            }
        }
        let transition = started.prepare_round_transition(
            req.id,
            &samples,
            Vec::new(),
            None,
            &mut HostFeatureReader::empty(),
        )?;
        let (mut generation, _) = started.commit(transition);
        if generation.output_len() > 0 {
            req.first.get_or_insert_with(Instant::now);
            let output = generation.take(generation.output_len())?;
            req.sender
                .try_output(output)
                .map_err(|(e, _)| format!("HIP publication: {e:?}"))?;
        }
        req.generation = Some(generation);
        Ok(())
    }
}

impl Driven for Owner {
    type Stopped = UnloadCause;
    fn command(&mut self, cmd: WorkerCommand, _: u64) -> Result<WorkerReply, String> {
        match cmd {
            WorkerCommand::Admit(req) => {
                if !req.input.vision().is_empty() {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input("native HIP supports text input".into()),
                    )));
                }
                let mut generation = req.seed.into_generation(self.method.clone())?;
                generation.set_prefix_reuse(PrefixReuse::Transient)?;
                generation.resume_at(None)?;
                let id = RequestId(self.next);
                self.next += 1;
                let wakes = self.wakes.clone();
                let (sender, receiver) =
                    PublicationQueue::bounded(req.output_capacity.max(1), move |wake| {
                        wakes.publication(id, wake)
                    })
                    .map_err(|e| e.to_string())?;
                self.requests.push_back(Request {
                    id,
                    generation: Some(generation),
                    retirement: receiver.retirement(),
                    sender,
                    started: None,
                    first: None,
                    bank_start: None,
                });
                Ok(WorkerReply::Admitted {
                    request: id,
                    receiver,
                })
            }
            WorkerCommand::Stop { request } => {
                if let Some(req) = self.requests.iter_mut().find(|r| r.id == request) {
                    req.generation
                        .as_mut()
                        .expect("generation between rounds")
                        .cancel();
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => Ok(WorkerReply::Status(
                self.requests.iter().find(|r| r.id == request).map(|r| {
                    let g = r.generation.as_ref().expect("generation between rounds");
                    RequestSnapshot {
                        status: if !r.sender.has_capacity() {
                            Status::OutputBlocked
                        } else {
                            Status::Runnable
                        },
                        prompt_tokens: g.prompt().len(),
                        cached_tokens: 0,
                        resident_position: g.resident_position(),
                        output_tokens: g.detailed_usage().completion_tokens,
                    }
                }),
            )),
            WorkerCommand::Observe => Ok(WorkerReply::Observed {
                stores: self.census.stores.clone(),
                serving: self.census.serving.clone(),
                readings: vec![DomainReading {
                    role: DomainRole::Allocation,
                    domain: self.store,
                    identity: self.census.stores[0].store.clone(),
                    constraint: MemoryConstraint::DeviceLocal,
                    headroom_bytes: self.queue.memory()?.0 as u64,
                }],
            }),
            WorkerCommand::ClaimMeasurementRoom { bytes } => Ok(WorkerReply::MeasurementRoom(
                RoomGrant::answered(if bytes == 0 {
                    RoomAnswer::Made
                } else {
                    RoomAnswer::Refused(RoomRefusal::Short { bytes })
                }),
            )),
            WorkerCommand::AttachMeasurementProcess { .. } | WorkerCommand::Reprice => {
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _: u64) {
        match event {
            Event::Publication(id, wake) => {
                if let Some(req) = self.requests.iter_mut().find(|r| r.id == id) {
                    match wake.kind() {
                        PublicationWakeKind::Cancelled => {
                            if req.sender.process_cancelled(wake) {
                                self.remove(id);
                            }
                        }
                        PublicationWakeKind::OutputCredit => {
                            req.sender.process_output_credit(wake);
                        }
                    }
                }
            }
            Event::Cancel(id) => self.remove(id),
            Event::Close => {
                self.closing = true;
            }
            _ => {}
        }
    }

    fn run(&mut self, _: u64) -> Result<Reread, UnloadCause> {
        if self.closing {
            for req in self.requests.drain(..) {
                req.sender.fail(RequestError::WorkerClosed);
                req.retirement.retire();
            }
            return Err(UnloadCause::Shutdown);
        }
        let Some(mut req) = self.requests.pop_front() else {
            return Ok(Reread::Settled);
        };
        if !req.sender.receiver_open() {
            req.retirement.retire();
        } else {
            let g = req.generation.as_ref().expect("generation between rounds");
            if g.finish_reason().is_none() {
                if !req.sender.has_capacity() {
                    self.requests.push_front(req);
                    return Ok(Reread::Settled);
                }
                if let Err(error) = self.advance(&mut req) {
                    let reason = match error {
                        RoundError::Request(reason) => {
                            req.sender.fail(RequestError::Input(reason));
                            req.retirement.retire();
                            self.wakes.completion().complete();
                            return Ok(Reread::Settled);
                        }
                        RoundError::Device(reason) => reason,
                    };
                    req.sender.fail(RequestError::Device(
                        magnitude_executor::DeviceError::Execution(reason.clone()),
                    ));
                    req.retirement.retire();
                    for pending in self.requests.drain(..) {
                        pending.sender.fail(RequestError::WorkerClosed);
                        pending.retirement.retire();
                    }
                    return Err(UnloadCause::DeviceLost { reason });
                }
            }
            let g = req.generation.as_ref().expect("generation between rounds");
            if let Some(finish) = g.finish_reason() {
                let end = Instant::now();
                let first = req.first.unwrap_or(end);
                let timings = RequestTimings {
                    prompt_ns: first
                        .duration_since(req.started.unwrap_or(first))
                        .as_nanos() as u64,
                    predicted_ns: end.duration_since(first).as_nanos() as u64,
                };
                if let (Some((h0, m0, b0)), Some((h, m, b))) =
                    (req.bank_start, self.model.bank_stats())
                {
                    tracing::info!(target: "magnitude_engine::hip", hits=h-h0, misses=m-m0, h2d_expert_bytes=b-b0, "HIP expert cache");
                }
                req.sender.complete(
                    finish,
                    g.detailed_usage(),
                    g.method_identity().to_owned(),
                    timings,
                );
                req.retirement.retire();
            } else {
                self.requests.push_front(req);
            }
        }
        if !self.requests.is_empty() {
            self.wakes.completion().complete();
        }
        Ok(Reread::Settled)
    }
}

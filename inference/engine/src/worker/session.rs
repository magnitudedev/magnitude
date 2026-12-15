//! The worker side of one host connection.
//!
//! Three threads: a reader decodes host messages into the session inbox; the
//! execution thread owns the device, scheduler and publication queues; the
//! session thread binds admissions (constraint matcher, prefix-cache opt-in),
//! dispatches them to the execution owner and forwards each request's
//! publications while the host holds credit for them.

use super::binding::GenerationBinding;
use super::protocol::{
    Admission, ExecutionTimings, HostMessage, HostRequestId, MemoryObservation, RequestProgress,
    RequestState, RoomClaimId, StoreHeadroom, WorkerMessage,
};
use super::transport::{MessageReceiver, MessageSender, TransportError};
use super::WorkerExit;
use crate::census::AllocationCensus;
use crate::error::{RequestError, UnloadCause};
use magnitude_executor::RequestId;
use magnitude_family_contracts::ModelDefinition;
use magnitude_scheduler::{
    owner::Status,
    protocol::{AdmitRequest, RequestSnapshot, RoomAnswer, RoomGrant, WorkerCommand, WorkerReply},
    publication::{Publication, PublicationReceiver, Retirement},
    worker::{Call, CallError, Client, DispatchError, Worker},
};
use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    pin::Pin,
    sync::{Arc, Condvar, Mutex},
    task::{Context, Poll, Wake, Waker},
};

pub(crate) type Outbound = Arc<Mutex<Box<dyn MessageSender<WorkerMessage>>>>;

enum Inbound {
    Message(HostMessage),
    Disconnected(Option<TransportError>),
}

/// The session's single wake source: inbound messages, execution replies,
/// publication readiness and the execution stopping all land here.
#[derive(Default)]
pub(crate) struct Signal {
    state: Mutex<SignalState>,
    changed: Condvar,
}

#[derive(Default)]
struct SignalState {
    inbox: VecDeque<Inbound>,
    woken: bool,
}

impl Signal {
    fn push(&self, inbound: Inbound) {
        self.state.lock().unwrap().inbox.push_back(inbound);
        self.changed.notify_one();
    }

    fn notify(&self) {
        self.state.lock().unwrap().woken = true;
        self.changed.notify_one();
    }

    fn wait(&self) -> VecDeque<Inbound> {
        let mut state = self.state.lock().unwrap();
        while state.inbox.is_empty() && !state.woken {
            state = self.changed.wait(state).unwrap();
        }
        state.woken = false;
        std::mem::take(&mut state.inbox)
    }
}

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.notify();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.notify();
    }
}

/// Decode host messages until the stream ends.
pub(crate) fn spawn_reader(
    mut receiver: impl MessageReceiver<HostMessage>,
    signal: Arc<Signal>,
) -> std::thread::JoinHandle<()> {
    seismic::threads::spawn("magnitude-worker-reader", move || loop {
        match receiver.receive() {
            Ok(Some(message)) => signal.push(Inbound::Message(message)),
            Ok(None) => {
                signal.push(Inbound::Disconnected(None));
                return;
            }
            Err(error) => {
                signal.push(Inbound::Disconnected(Some(error)));
                return;
            }
        }
    })
    .expect("spawn the worker reader thread")
}

/// Host intent recorded while an admission call is still in flight.
enum PendingDisposition {
    Open,
    Stop,
    Cancelled,
}

/// The measurement room's claim: dispatched to the execution owner, then
/// held there until it answers.
enum RoomClaim {
    Dispatched(Call<UnloadCause>),
    Claimed(RoomGrant),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamAnswer {
    AwaitingBegin,
    Admitted,
}

struct Stream {
    request: RequestId,
    receiver: PublicationReceiver,
    credit: u64,
    /// Whether the host has been answered admitted ([`Stream::answer`]).
    answer: StreamAnswer,
}

impl Stream {
    fn new(request: RequestId, receiver: PublicationReceiver, output_capacity: usize) -> Self {
        Self {
            request,
            receiver,
            credit: output_capacity as u64,
            answer: StreamAnswer::AwaitingBegin,
        }
    }

    /// Its host's answer, once it can be given: admitted once the request
    /// began, or once it published anything else first (`read`: what it
    /// published, `None` once its stream ended; `None` before a
    /// publication is read); refused when it failed before it began.
    fn answer(&mut self, id: HostRequestId, read: Option<Option<&Publication>>) -> Option<WorkerMessage> {
        if self.answer == StreamAnswer::Admitted {
            return None;
        }
        // The request begins before anything it publishes, so this reads
        // whether it began before what was read.
        match (self.receiver.began(), read) {
            (false, None) => None,
            (false, Some(Some(Publication::Failed(error)))) => Some(WorkerMessage::AdmissionRefused {
                request_id: id,
                error: error.clone().into(),
            }),
            (true, _) | (false, Some(_)) => {
                self.answer = StreamAnswer::Admitted;
                Some(WorkerMessage::Admitted { request_id: id })
            }
        }
    }
}

/// Lifecycle of one host request owned by the session.
enum HostRequest {
    Admitting {
        call: Call<UnloadCause>,
        output_capacity: usize,
        disposition: PendingDisposition,
    },
    Streaming {
        stream: Stream,
        /// `Some` until `WorkerMessage::Retired` has been sent for this request.
        /// Scheduler retirement is observed independently of host output credit.
        retirement: Option<Retirement>,
    },
    Retiring(Retirement),
}

/// What readiness fixed about the loaded model that the session needs.
pub(crate) struct Loaded {
    pub execution: Worker<UnloadCause>,
    pub binding: GenerationBinding,
    pub definition: ModelDefinition,
    /// The census as the owner counts it changing ([`WorkerMessage::Census`]).
    pub census: Arc<super::execution::CensusWatch>,
}

pub(crate) struct Session {
    outbound: Outbound,
    signal: Arc<Signal>,
    waker: Waker,
    loaded: Loaded,
    client: Client<UnloadCause>,
    requests: BTreeMap<HostRequestId, HostRequest>,
    /// Commands the host awaits no reply to (stops, process attachment, repricing).
    unanswered: Vec<Call<UnloadCause>>,
    /// The measurement room's claim, until its answer is sent.
    room: Option<(RoomClaimId, RoomClaim)>,
    statuses: Vec<(HostRequestId, Call<UnloadCause>)>,
    observations: Vec<Call<UnloadCause>>,
    hot_reloads: VecDeque<Call<UnloadCause>>,
    /// The model stopped serving; the session ends once every open request
    /// has delivered its terminal outcome.
    unloading: Option<UnloadCause>,
}

enum Flow {
    Continue,
    Exit(WorkerExit),
}

impl Session {
    pub fn new(outbound: Outbound, signal: Arc<Signal>, loaded: Loaded) -> Self {
        let waker = Waker::from(signal.clone());
        let client = loaded.execution.client();
        // Watch for execution stopping from the start: the session sleeps
        // until a signal arrives.
        let unloading = client.poll_stopped(&waker);
        Self {
            outbound,
            signal,
            waker,
            loaded,
            client,
            requests: BTreeMap::new(),
            unanswered: Vec::new(),
            room: None,
            statuses: Vec::new(),
            observations: Vec::new(),
            hot_reloads: VecDeque::new(),
            unloading,
        }
    }

    fn send(&self, message: WorkerMessage) -> Result<(), TransportError> {
        self.outbound.lock().unwrap().send(message)
    }

    /// Serve the connection until shutdown, host loss or unload; then the
    /// load, stopped, its durable effects made, still holding the device.
    pub fn run(mut self) -> (WorkerExit, Loaded) {
        loop {
            match self.progress() {
                Ok(Flow::Continue) => {}
                Ok(Flow::Exit(exit)) => return self.finish(exit),
                Err(error) => return self.finish(WorkerExit::TransportFailed(error.to_string())),
            }
            let inbound = self.signal.wait();
            for inbound in inbound {
                let flow = match inbound {
                    Inbound::Message(message) => self.handle(message),
                    Inbound::Disconnected(error) => Ok(Flow::Exit(WorkerExit::HostLost {
                        reason: error.map(|error| error.to_string()),
                    })),
                };
                match flow {
                    Ok(Flow::Continue) => {}
                    Ok(Flow::Exit(exit)) => return self.finish(exit),
                    Err(error) => return self.finish(WorkerExit::TransportFailed(error.to_string())),
                }
            }
        }
    }

    /// Stop the load: dropping receivers cancels their requests, then
    /// execution stops with every durable effect of the load made
    /// (`magnitude_executor::settle`). Only then is a shutdown answered, so
    /// its answer means nothing remains but releasing what the load holds.
    fn finish(mut self, exit: WorkerExit) -> (WorkerExit, Loaded) {
        self.requests.clear();
        self.unanswered.clear();
        self.room = None;
        self.statuses.clear();
        self.observations.clear();
        self.hot_reloads.clear();
        self.loaded.execution.stop();
        let exit = match exit {
            WorkerExit::Shutdown => match self.send(WorkerMessage::Unloaded { cause: UnloadCause::Shutdown }) {
                Ok(()) => WorkerExit::Shutdown,
                Err(error) => WorkerExit::TransportFailed(error.to_string()),
            },
            exit => exit,
        };
        (exit, self.loaded)
    }

    fn dispatch(
        &self,
        command: WorkerCommand,
    ) -> Result<Call<UnloadCause>, DispatchError<UnloadCause>> {
        self.client.dispatch(command)
    }

    fn handle(&mut self, message: HostMessage) -> Result<Flow, TransportError> {
        match message {
            HostMessage::Hello { .. }
            | HostMessage::Load { .. }
            | HostMessage::Prepare { .. }
            | HostMessage::Measure { .. } => {
                return Ok(Flow::Exit(WorkerExit::ProtocolViolation(
                    "handshake message after readiness".into(),
                )))
            }
            HostMessage::Admit(admission) => self.admit(admission)?,
            HostMessage::Credit {
                request_id,
                batches,
            } => {
                if let Some(HostRequest::Streaming { stream, .. }) = self.requests.get_mut(&request_id) {
                    stream.credit = stream.credit.saturating_add(u64::from(batches));
                }
            }
            HostMessage::Stop { request_id } => match self.requests.get_mut(&request_id) {
                Some(HostRequest::Admitting { disposition, .. }) => {
                    if matches!(disposition, PendingDisposition::Open) {
                        *disposition = PendingDisposition::Stop;
                    }
                }
                Some(HostRequest::Streaming { stream, .. }) => {
                    let request = stream.request;
                    match self.dispatch_lifecycle(WorkerCommand::Stop { request }) {
                        Ok(call) => self.unanswered.push(call),
                        Err(cause) => {
                            self.unloading.get_or_insert(cause.clone());
                            self.fail_stream(request_id, DispatchError::Stopped(cause))?;
                        }
                    }
                }
                Some(HostRequest::Retiring(_)) | None => {}
            },
            HostMessage::Cancel { request_id } => match self.requests.get_mut(&request_id) {
                Some(HostRequest::Admitting { disposition, .. }) => {
                    *disposition = PendingDisposition::Cancelled;
                }
                Some(HostRequest::Streaming { .. }) => {
                    // Dropping the receiver wakes the owner to release the request.
                    self.retire_stream(request_id);
                }
                Some(HostRequest::Retiring(_)) | None => {}
            },
            HostMessage::Status { request_id } => match self.requests.get(&request_id) {
                Some(HostRequest::Streaming { stream, .. }) => match self.dispatch(WorkerCommand::Status {
                    request: stream.request,
                }) {
                    Ok(call) => self.statuses.push((request_id, call)),
                    Err(_) => self.send(WorkerMessage::Status {
                        request_id,
                        progress: None,
                    })?,
                },
                _ => self.send(WorkerMessage::Status {
                    request_id,
                    progress: None,
                })?,
            },
            HostMessage::Observe => match self.dispatch(WorkerCommand::Observe) {
                Ok(call) => self.observations.push(call),
                Err(error) => self.send(WorkerMessage::Observed { observation: Err(undispatched(error)) })?,
            },
            HostMessage::ClaimMeasurementRoom { claim, bytes } => {
                match self.dispatch(WorkerCommand::ClaimMeasurementRoom { bytes }) {
                    Ok(call) => self.room = Some((claim, RoomClaim::Dispatched(call))),
                    Err(error) => self.send(WorkerMessage::MeasurementRoom {
                        claim,
                        room: Err(undispatched(error)),
                    })?,
                }
            }
            HostMessage::AttachMeasurementProcess { process } => {
                self.dispatch_lifecycle_signal(WorkerCommand::AttachMeasurementProcess { process });
            }
            HostMessage::ReleaseMeasurementRoom => {
                // A claim not yet answered is withdrawn with it.
                self.room = None;
                self.client.release_measurement_room();
            }
            HostMessage::Reprice => {
                self.dispatch_lifecycle_signal(WorkerCommand::Reprice);
            }
            HostMessage::HotReloadRowClass {
                row_class,
                demand_bits,
            } => {
                let Some(demand) = magnitude_executor::Demand::from_bits(demand_bits) else {
                    self.send(WorkerMessage::HotReloaded {
                        result: Err(RequestError::InvalidRequest {
                            reason: format!("invalid hot-reload demand bits: {demand_bits:#x}"),
                        }),
                    })?;
                    return Ok(Flow::Continue);
                };
                match self.dispatch(WorkerCommand::HotReloadRowClass {
                    row_class: row_class.into(),
                    demand,
                }) {
                    Ok(call) => self.hot_reloads.push_back(call),
                    Err(error) => self.send(WorkerMessage::HotReloaded {
                        result: Err(undispatched(error)),
                    })?,
                }
            }
            // Answered once the load has stopped (`Session::finish`).
            HostMessage::Shutdown => return Ok(Flow::Exit(WorkerExit::Shutdown)),
        }
        Ok(Flow::Continue)
    }

    /// Dispatch a non-admitting lifecycle command (`Stop`,
    /// `AttachMeasurementProcess`, `Reprice`) via the uncounted lifecycle lane
    /// so it can never fail with `DispatchError::Full`.
    fn dispatch_lifecycle(
        &self,
        command: WorkerCommand,
    ) -> Result<Call<UnloadCause>, UnloadCause> {
        self.client.dispatch_lifecycle(command)
    }

    /// Route a host-initiated lifecycle signal without swallowing errors:
    /// `DispatchError::Full` is impossible by construction, and a stopped
    /// execution owner transitions `self.unloading` immediately.
    fn dispatch_lifecycle_signal(&mut self, command: WorkerCommand) {
        match self.dispatch_lifecycle(command) {
            Ok(call) => self.unanswered.push(call),
            Err(cause) => {
                self.unloading.get_or_insert(cause);
            }
        }
    }

    fn admit(&mut self, admission: Admission) -> Result<(), TransportError> {
        let id = admission.request_id;
        match self.bind(admission) {
            Ok((command, output_capacity)) => match self.dispatch(command) {
                Ok(call) => {
                    self.requests.insert(
                        id,
                        HostRequest::Admitting {
                            call,
                            output_capacity,
                            disposition: PendingDisposition::Open,
                        },
                    );
                }
                Err(error) => self.refuse(id, undispatched(error))?,
            },
            Err(error) => self.refuse(id, error)?,
        }
        Ok(())
    }

    /// Validate the decoded input against the loaded definition, instantiate
    /// the constraint with this worker's vocabulary and bind the prefix-cache
    /// opt-in.
    fn bind(&mut self, admission: Admission) -> Result<(WorkerCommand, usize), RequestError> {
        if let Some(cause) = &self.unloading {
            return Err(RequestError::ModelUnloaded {
                cause: cause.clone(),
            });
        }
        let Admission {
            request_id: _,
            input,
            options,
            constraint,
            retention,
            output_capacity,
        } = admission;
        let invalid = |reason: String| RequestError::InvalidRequest { reason };
        if output_capacity == 0 {
            return Err(invalid("request output capacity must be positive".into()));
        }
        let input = input
            .validated(&self.loaded.definition)
            .map_err(|error| invalid(error.to_string()))?;
        let limit = self.loaded.definition.decoder.context_limit;
        let required = input.tokens().len() as u64;
        if required >= limit {
            return Err(RequestError::ContextLengthExceeded { required, limit });
        }
        let seed = self
            .loaded
            .binding
            .seed(
                constraint.as_ref(),
                options,
                input.tokens(),
                input.layout(),
                input.prompt_coordinates(),
            )
            .map_err(invalid)?;
        Ok((
            WorkerCommand::Admit(AdmitRequest {
                seed,
                input,
                retention,
                output_capacity,
            }),
            output_capacity,
        ))
    }

    fn refuse(&self, id: HostRequestId, error: RequestError) -> Result<(), TransportError> {
        self.send(WorkerMessage::AdmissionRefused { request_id: id, error })?;
        self.send(WorkerMessage::Retired { request_id: id })
    }

    /// End a streaming request, retaining its retirement handle if the
    /// scheduler has not retired it yet.
    fn retire_stream(&mut self, id: HostRequestId) -> Option<Stream> {
        if !matches!(self.requests.get(&id), Some(HostRequest::Streaming { .. })) {
            return None;
        }
        let Some(HostRequest::Streaming { stream, retirement }) = self.requests.remove(&id) else {
            unreachable!()
        };
        if let Some(retirement) = retirement {
            self.requests.insert(id, HostRequest::Retiring(retirement));
        }
        Some(stream)
    }

    fn fail_stream(
        &mut self,
        id: HostRequestId,
        error: DispatchError<UnloadCause>,
    ) -> Result<(), TransportError> {
        if let Some(stream) = self.retire_stream(id) {
            let error = undispatched(error);
            self.send(match stream.answer {
                StreamAnswer::Admitted => WorkerMessage::Failed { request_id: id, error },
                StreamAnswer::AwaitingBegin => {
                    WorkerMessage::AdmissionRefused { request_id: id, error }
                }
            })?;
        }
        Ok(())
    }

    fn poll_call(
        waker: &Waker,
        call: &mut Call<UnloadCause>,
    ) -> Poll<Result<WorkerReply, CallError<UnloadCause>>> {
        Pin::new(call).poll(&mut Context::from_waker(waker))
    }

    /// Advance every pending reply and every stream holding credit.
    fn progress(&mut self) -> Result<Flow, TransportError> {
        if self.unloading.is_none() {
            self.unloading = self.client.poll_stopped(&self.waker);
        }
        let waker = self.waker.clone();
        let mut ready_admissions = Vec::new();
        for (&id, request) in &mut self.requests {
            if let HostRequest::Admitting { call, .. } = request {
                if let Poll::Ready(reply) = Self::poll_call(&waker, call) {
                    ready_admissions.push((id, reply));
                }
            }
        }
        for (id, reply) in ready_admissions {
            let Some(HostRequest::Admitting {
                output_capacity,
                disposition,
                ..
            }) = self.requests.remove(&id)
            else {
                unreachable!("ready admission must still be admitting");
            };
            self.admitted(id, output_capacity, disposition, reply)?;
        }
        self.unanswered.retain_mut(|call| match Self::poll_call(&waker, call) {
            Poll::Pending => true,
            Poll::Ready(Err(CallError::Refused(reason))) => {
                tracing::warn!("the execution owner refused a command: {reason}");
                false
            }
            Poll::Ready(_) => false,
        });
        if let Some((id, claim)) = &mut self.room {
            let mut answer = None;
            if let RoomClaim::Dispatched(call) = claim {
                if let Poll::Ready(reply) = Self::poll_call(&waker, call) {
                    match reply {
                        Ok(WorkerReply::MeasurementRoom(grant)) => *claim = RoomClaim::Claimed(grant),
                        Ok(_) => unreachable!("the execution owner answers a room claim with its grant"),
                        Err(CallError::Refused(reason)) => {
                            unreachable!("the execution owner refuses no room claim: {reason}")
                        }
                        Err(CallError::Stopped(cause)) => answer = Some(Err(RequestError::ModelUnloaded { cause })),
                    }
                }
            }
            if let RoomClaim::Claimed(grant) = claim {
                if let Poll::Ready(room) = grant.poll_answer(&mut Context::from_waker(&waker)) {
                    answer = Some(Ok(room));
                }
            }
            match answer {
                // The session drops a claim the host released or replaced, so
                // one the owner released is released by its ending, which the
                // host learns from `Unloaded`.
                Some(Ok(RoomAnswer::Released)) => self.room = None,
                Some(room) => {
                    let claim = *id;
                    self.room = None;
                    self.send(WorkerMessage::MeasurementRoom { claim, room })?;
                }
                None => {}
            }
        }
        let mut index = 0;
        while index < self.statuses.len() {
            let Poll::Ready(reply) = Self::poll_call(&waker, &mut self.statuses[index].1) else {
                index += 1;
                continue;
            };
            let (request_id, _) = self.statuses.swap_remove(index);
            let progress = match reply {
                Ok(WorkerReply::Status(snapshot)) => snapshot.map(progress),
                _ => None,
            };
            self.send(WorkerMessage::Status {
                request_id,
                progress,
            })?;
        }
        let mut index = 0;
        while index < self.observations.len() {
            let Poll::Ready(reply) = Self::poll_call(&waker, &mut self.observations[index]) else {
                index += 1;
                continue;
            };
            self.observations.swap_remove(index);
            match reply {
                Ok(WorkerReply::Observed {
                    stores: allocations,
                    readings,
                    serving,
                }) => {
                    let census = AllocationCensus { stores: allocations, serving };
                    let stores = readings
                        .iter()
                        .map(|reading| StoreHeadroom {
                            store: reading.identity.clone(),
                            headroom_bytes: reading.headroom_bytes,
                            physical_free_bytes: Some(reading.physical_free_bytes),
                        })
                        .collect();
                    self.send(WorkerMessage::Observed {
                        observation: Ok(MemoryObservation { census, stores }),
                    })?
                }
                Ok(_) => self.send(WorkerMessage::Observed {
                    observation: Err(RequestError::internal(
                        "execution owner returned an invalid observation reply",
                    )),
                })?,
                Err(CallError::Refused(reason)) => self.send(WorkerMessage::Observed {
                    observation: Err(RequestError::MemoryObservationUnavailable { reason }),
                })?,
                Err(CallError::Stopped(cause)) => self.send(WorkerMessage::Observed {
                    observation: Err(RequestError::ModelUnloaded { cause }),
                })?,
            }
        }
        while let Some(front) = self.hot_reloads.front_mut() {
            let Poll::Ready(reply) = Self::poll_call(&waker, front) else {
                break;
            };
            self.hot_reloads.pop_front();
            match reply {
                Ok(WorkerReply::HotReloaded(result)) => {
                    self.send(WorkerMessage::HotReloaded { result: Ok(result) })?
                }
                Ok(_) => self.send(WorkerMessage::HotReloaded {
                    result: Err(RequestError::internal(
                        "execution owner returned an invalid hot-reload reply",
                    )),
                })?,
                Err(CallError::Refused(reason)) => self.send(WorkerMessage::HotReloaded {
                    result: Err(RequestError::internal(reason)),
                })?,
                Err(CallError::Stopped(cause)) => self.send(WorkerMessage::HotReloaded {
                    result: Err(RequestError::ModelUnloaded { cause }),
                })?,
            }
        }
        if let Some(census) = self.loaded.census.take(&self.waker) {
            self.send(WorkerMessage::Census { census })?;
        }
        self.forward_streams()?;
        let mut retired = Vec::new();
        let unloading = self.unloading.is_some();
        self.requests.retain(|&id, request| match request {
            HostRequest::Admitting { .. } => true,
            HostRequest::Streaming { retirement, .. } => {
                if let Some(pending) = retirement {
                    if unloading || pending.poll(&waker).is_ready() {
                        *retirement = None;
                        retired.push(id);
                    }
                }
                true
            }
            HostRequest::Retiring(retirement) => {
                if unloading || retirement.poll(&waker).is_ready() {
                    retired.push(id);
                    false
                } else {
                    true
                }
            }
        });
        if !retired.is_empty() {
            let mut outbound = self.outbound.lock().unwrap();
            for id in retired {
                outbound.send(WorkerMessage::Retired { request_id: id })?;
            }
        }
        if let Some(cause) = &self.unloading {
            if self.requests.is_empty() {
                let cause = cause.clone();
                self.send(WorkerMessage::Unloaded {
                    cause: cause.clone(),
                })?;
                return Ok(Flow::Exit(WorkerExit::Unloaded(cause)));
            }
        }
        Ok(Flow::Continue)
    }

    fn admitted(
        &mut self,
        id: HostRequestId,
        output_capacity: usize,
        disposition: PendingDisposition,
        reply: Result<WorkerReply, CallError<UnloadCause>>,
    ) -> Result<(), TransportError> {
        match reply {
            Ok(WorkerReply::Admitted { request, receiver }) => {
                let retirement = receiver.retirement();
                match disposition {
                    PendingDisposition::Cancelled => {
                        self.requests.insert(id, HostRequest::Retiring(retirement));
                    }
                    PendingDisposition::Open => {
                        // Its host is answered once it begins.
                        self.requests.insert(
                            id,
                            HostRequest::Streaming {
                                stream: Stream::new(request, receiver, output_capacity),
                                retirement: Some(retirement),
                            },
                        );
                    }
                    PendingDisposition::Stop => {
                        match self.dispatch_lifecycle(WorkerCommand::Stop { request }) {
                            Ok(call) => {
                                self.unanswered.push(call);
                                self.requests.insert(
                                    id,
                                    HostRequest::Streaming {
                                        stream: Stream::new(request, receiver, output_capacity),
                                        retirement: Some(retirement),
                                    },
                                );
                            }
                            Err(cause) => {
                                self.unloading.get_or_insert(cause.clone());
                                self.requests.insert(id, HostRequest::Retiring(retirement));
                                self.send(WorkerMessage::AdmissionRefused {
                                    request_id: id,
                                    error: RequestError::ModelUnloaded { cause },
                                })?;
                            }
                        }
                    }
                }
                Ok(())
            }
            Ok(WorkerReply::AdmissionRefused(error)) => self.refuse(id, error.into()),
            Ok(_) => unreachable!("the owner returned an invalid admission reply"),
            Err(CallError::Refused(reason)) => self.refuse(id, RequestError::internal(reason)),
            Err(CallError::Stopped(cause)) => {
                self.refuse(id, RequestError::ModelUnloaded { cause })
            }
        }
    }

    /// Answer each stream's host once it can be, and forward publications
    /// of every stream the host has credit for. A request is answered
    /// admitted once it began (became resident), or once it published
    /// anything else first; one that failed before it began is refused, so
    /// a request is never answered admitted and then refused for what kept
    /// it from beginning. Once execution stops it produces nothing more: move
    /// the bounded remainder of each stream to the host in order, so a paused
    /// reader cannot keep the stopped worker alive.
    fn forward_streams(&mut self) -> Result<(), TransportError> {
        let mut context = Context::from_waker(&self.waker);
        let mut finished = Vec::new();
        let mut messages = Vec::new();
        for (&id, request) in &mut self.requests {
            let HostRequest::Streaming { stream, .. } = request else {
                continue;
            };
            while stream.credit > 0 || self.unloading.is_some() {
                let publication = stream.receiver.poll_next(&mut context);
                if let Poll::Ready(publication) = &publication {
                    let answer = stream.answer(id, Some(publication.as_ref()));
                    if let Some(refused @ WorkerMessage::AdmissionRefused { .. }) = answer {
                        messages.push(refused);
                        finished.push(id);
                        break;
                    }
                    messages.extend(answer);
                }
                match publication {
                    Poll::Pending => {
                        // poll_next armed the wake before we check began. A
                        // concurrent begin is visible here or wakes us again.
                        messages.extend(stream.answer(id, None));
                        break;
                    }
                    Poll::Ready(Some(Publication::Output(tokens))) => {
                        if self.unloading.is_none() {
                            stream.credit -= 1;
                        }
                        messages.push(WorkerMessage::Output {
                            request_id: id,
                            tokens,
                        });
                    }
                    Poll::Ready(Some(Publication::Completed {
                        finish,
                        usage,
                        method,
                        timings,
                    })) => {
                        messages.push(WorkerMessage::Completed {
                            request_id: id,
                            finish,
                            usage,
                            method,
                            timings: ExecutionTimings {
                                prompt_ns: timings.prompt_ns,
                                predicted_ns: timings.predicted_ns,
                            },
                        });
                        finished.push(id);
                        break;
                    }
                    Poll::Ready(Some(Publication::Failed(error))) => {
                        messages.push(WorkerMessage::Failed {
                            request_id: id,
                            error: error.into(),
                        });
                        finished.push(id);
                        break;
                    }
                    Poll::Ready(None) => {
                        messages.push(WorkerMessage::Failed {
                            request_id: id,
                            error: RequestError::internal(
                                "publication stream ended without a terminal outcome",
                            ),
                        });
                        finished.push(id);
                        break;
                    }
                }
            }
        }
        for id in finished {
            self.retire_stream(id);
        }
        if !messages.is_empty() {
            let mut outbound = self.outbound.lock().unwrap();
            for message in messages {
                outbound.send(message)?;
            }
        }
        Ok(())
    }
}

/// Why a command the session could not dispatch fails its request.
fn undispatched(error: DispatchError<UnloadCause>) -> RequestError {
    match error {
        DispatchError::Stopped(cause) => RequestError::ModelUnloaded { cause },
        DispatchError::Full => RequestError::Overloaded,
    }
}

fn progress(snapshot: RequestSnapshot) -> RequestProgress {
    RequestProgress {
        state: match snapshot.status {
            Status::Runnable => RequestState::Runnable,
            Status::AwaitingCompletion => RequestState::AwaitingCompletion,
            Status::OutputBlocked => RequestState::OutputBlocked,
            Status::Preempted => RequestState::Preempted,
            Status::MemoryBlocked => RequestState::MemoryBlocked,
            Status::Terminal(finish) => RequestState::Finished(finish),
        },
        prompt_tokens: snapshot.prompt_tokens,
        cached_tokens: snapshot.cached_tokens,
        resident_tokens: snapshot.resident_position,
        output_tokens: snapshot.output_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inputs::{BpeConfig, ByteBpeTokenizer, PieceKind, TokenId};
    use crate::worker::execution::{CensusWatch, ExecutionOwner};
    use magnitude_chat::{Normalization, PieceEncoding};
    use magnitude_executor::fixtures::{bank_backends, banked, tiny_definition};
    use magnitude_generation::Plain;
    use magnitude_scheduler::{
        owner::Owner,
        publication::{PublicationQueue, RequestError as Scheduled},
        worker::{Driven, Event, Reread, Wakes},
        ServiceLimits,
    };
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};

    fn stream() -> (magnitude_scheduler::publication::PublicationSender, Stream) {
        let (sender, receiver) = PublicationQueue::bounded(1, |_| {}).unwrap();
        (sender, Stream::new(RequestId(1), receiver, 1))
    }

    /// A request is answered admitted once it began, and only once; one
    /// that failed before it began is refused instead, never admitted and
    /// then failed; one that published anything else first is admitted.
    #[test]
    fn a_request_is_answered_admitted_once_it_began_and_refused_if_it_failed_before() {
        let id = HostRequestId(7);
        let (sender, mut began) = stream();
        assert!(began.answer(id, None).is_none(), "not answered before it began");
        sender.began();
        assert!(matches!(began.answer(id, None), Some(WorkerMessage::Admitted { request_id }) if request_id == id));
        assert!(began.answer(id, None).is_none(), "answered once");
        // Failed after it began: admitted already, the failure is its own.
        let failed = Publication::Failed(Scheduled::WorkerClosed);
        assert!(began.answer(id, Some(Some(&failed))).is_none());

        let (_sender, mut refused) = stream();
        assert!(matches!(
            refused.answer(id, Some(Some(&failed))),
            Some(WorkerMessage::AdmissionRefused { error: RequestError::WorkerLost { .. }, .. })
        ));

        let (_sender, mut ended) = stream();
        assert!(matches!(ended.answer(id, Some(None)), Some(WorkerMessage::Admitted { .. })));
    }

    /// Records every message the session sends the host.
    struct Recorded(Arc<Mutex<Vec<WorkerMessage>>>);

    impl MessageSender<WorkerMessage> for Recorded {
        fn send(&mut self, message: WorkerMessage) -> Result<(), TransportError> {
            self.0.lock().unwrap().push(message);
            Ok(())
        }
    }

    /// The 256 byte-fallback pieces and a stop token: the least vocabulary
    /// a generation binding takes.
    fn binding() -> GenerationBinding {
        let mut pieces = (0..=255u8).map(|byte| format!("<0x{byte:02X}>")).collect::<Vec<_>>();
        pieces.push("<eos>".into());
        let mut kinds = vec![PieceKind::Byte; 256];
        kinds.push(PieceKind::Control);
        let projection = pieces.len();
        let tokenizer = ByteBpeTokenizer::new(BpeConfig {
            artifact_identity: "fixture".into(),
            pieces,
            kinds,
            merges: vec![],
            normalization: Normalization::None,
            splits: vec![],
            encoding: PieceEncoding::MetaspaceByteFallback,
            ignore_merges: false,
            implicit_bos: None,
            stop_tokens: BTreeSet::from([TokenId(256)]),
            suppressed_tokens: BTreeSet::new(),
        })
        .unwrap();
        GenerationBinding::new(Arc::new(tokenizer), projection, super::super::CONSTRAINT_CACHE).unwrap()
    }

    /// A session whose execution owner serves the controlled domain with a
    /// fake expert bank of four slots on `backend`'s device, and what it
    /// sends the host.
    fn session(backend: seismic::BackendName) -> (Session, Arc<Mutex<Vec<WorkerMessage>>>) {
        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(2),
            decode_tokens: 2,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let census = Arc::new(CensusWatch::default());
        let owner_census = census.clone();
        let spawned = Worker::spawn(
            move |wakes| {
                let (domain, bindings) = banked(backend, 4, 4);
                let owner = Owner::new(domain, bindings, limits, Arc::new(wakes) as Arc<dyn Wakes>)?;
                // Priced by no kernel cache: every input unavailable.
                let request = magnitude_executor::platform::DeviceRequest::Backend(backend);
                let (pricing, _) = crate::execution::LoadPricing::fixture(request, true, None);
                Ok(Box::new(ExecutionOwner::new(owner, Arc::new(Plain), pricing, owner_census)) as Box<dyn Driven<Stopped = UnloadCause>>)
            },
            usize::MAX,
        );
        let execution = spawned.unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        recorded_session(execution, census)
    }

    fn recorded_session(execution: Worker<UnloadCause>, census: Arc<CensusWatch>) -> (Session, Arc<Mutex<Vec<WorkerMessage>>>) {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let outbound: Outbound = Arc::new(Mutex::new(Box::new(Recorded(sent.clone()))));
        let loaded = Loaded {
            execution,
            binding: binding(),
            definition: tiny_definition(),
            census,
        };
        (Session::new(outbound, Arc::new(Signal::default()), loaded), sent)
    }

    fn control_session() -> (Session, Arc<Mutex<Vec<WorkerMessage>>>) {
        struct Control { closing: bool }

        impl Driven for Control {
            type Stopped = UnloadCause;

            fn command(&mut self, command: WorkerCommand, _: u64) -> Result<WorkerReply, String> {
                assert!(matches!(command, WorkerCommand::Status { .. }));
                Ok(WorkerReply::Status(None))
            }

            fn event(&mut self, event: Event, _: u64) {
                assert!(matches!(event, Event::Close));
                self.closing = true;
            }

            fn run(&mut self, _: u64) -> Result<Reread, UnloadCause> {
                if self.closing { Err(UnloadCause::Shutdown) } else { Ok(Reread::Settled) }
            }
        }

        let execution = Worker::spawn(|_| Ok(Box::new(Control { closing: false })), 1).unwrap();
        recorded_session(execution, Arc::new(CensusWatch::default()))
    }

    #[test]
    fn observation_is_answered_when_the_command_queue_is_full() {
        let (mut session, sent) = control_session();
        let _held = session.dispatch(WorkerCommand::Status { request: RequestId(1) }).unwrap();
        session.handle(HostMessage::Observe).unwrap();
        assert!(matches!(sent.lock().unwrap().as_slice(), [WorkerMessage::Observed {
            observation: Err(RequestError::Overloaded)
        }]));
    }

    #[test]
    fn unloading_drains_accepted_output_before_retirement_without_credit() {
        let (mut session, sent) = control_session();
        let (mut sender, mut stream) = stream();
        stream.credit = 0;
        stream.answer = StreamAnswer::Admitted;
        let id = HostRequestId(5);
        let retirement = stream.receiver.retirement();
        session.requests.insert(
            id,
            HostRequest::Streaming {
                stream,
                retirement: Some(retirement),
            },
        );
        sender.try_output(vec![magnitude_generation::OutputToken { index: 0, token: TokenId(7) }]).unwrap();
        sender.fail(Scheduled::WorkerClosed);
        session.forward_streams().unwrap();
        assert!(sent.lock().unwrap().is_empty());

        session.loaded.execution.stop();
        assert!(matches!(session.progress(), Ok(Flow::Exit(_))));
        let sent = sent.lock().unwrap();
        assert!(matches!(sent.as_slice(), [
            WorkerMessage::Output { request_id: output, .. },
            WorkerMessage::Failed { request_id: failed, .. },
            WorkerMessage::Retired { request_id: retired },
            WorkerMessage::Unloaded { .. }
        ] if *output == id && *failed == id && *retired == id));
    }

    #[test]
    fn run_exits_immediately_when_execution_stopped_before_session_started() {
        struct AlreadyStopped;

        impl Driven for AlreadyStopped {
            type Stopped = UnloadCause;

            fn command(&mut self, _: WorkerCommand, _: u64) -> Result<WorkerReply, String> {
                unreachable!("no command is sent")
            }

            fn event(&mut self, _: Event, _: u64) {}

            fn run(&mut self, _: u64) -> Result<Reread, UnloadCause> {
                Err(UnloadCause::Shutdown)
            }
        }

        let execution = Worker::spawn(|_| Ok(Box::new(AlreadyStopped)), 1).unwrap();
        execution.stop();
        let (session, sent) = recorded_session(execution, Arc::new(CensusWatch::default()));
        let (exit, _) = session.run();
        assert!(matches!(exit, WorkerExit::Unloaded(UnloadCause::Shutdown)));
        assert!(matches!(
            sent.lock().unwrap().as_slice(),
            [WorkerMessage::Unloaded { cause: UnloadCause::Shutdown }]
        ));
    }

    /// The room answers the session has sent the host, in order.
    fn answers(sent: &Mutex<Vec<WorkerMessage>>) -> Vec<(RoomClaimId, Result<RoomAnswer, RequestError>)> {
        sent.lock()
            .unwrap()
            .iter()
            .filter_map(|message| match message {
                WorkerMessage::MeasurementRoom { claim, room } => Some((*claim, room.clone())),
                _ => None,
            })
            .collect()
    }

    /// Progress the session until it has sent `count` room answers.
    fn progress_until(session: &mut Session, sent: &Mutex<Vec<WorkerMessage>>, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while answers(sent).len() < count {
            assert!(Instant::now() < deadline, "answers so far: {:?}", answers(sent));
            assert!(matches!(session.progress(), Ok(Flow::Continue)));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The session relays each room claim to the execution owner and the
    /// owner's answer back under the claim's id: one made is answered made;
    /// one released before its answer is withdrawn, so no answer names it,
    /// and the claim after it is answered under its own id; and one the
    /// stopped execution cannot take is answered refused at once.
    #[test]
    fn each_room_claim_is_answered_under_its_id() {
        for backend in bank_backends() {
            let (mut session, sent) = session(backend);
            let claim = |claim, bytes| HostMessage::ClaimMeasurementRoom { claim: RoomClaimId(claim), bytes };
            assert!(matches!(session.handle(claim(1, 0)), Ok(Flow::Continue)));
            progress_until(&mut session, &sent, 1);
            assert!(matches!(session.handle(claim(2, u64::MAX / 4)), Ok(Flow::Continue)));
            assert!(matches!(session.handle(HostMessage::ReleaseMeasurementRoom), Ok(Flow::Continue)));
            assert!(matches!(session.handle(claim(3, 0)), Ok(Flow::Continue)));
            progress_until(&mut session, &sent, 2);
            session.loaded.execution.close();
            assert!(matches!(session.handle(claim(4, 0)), Ok(Flow::Continue)));
            let answers = answers(&sent);
            let made = Ok(RoomAnswer::Made);
            assert_eq!(answers[..2], [(RoomClaimId(1), made.clone()), (RoomClaimId(3), made)], "{answers:?}");
            assert!(matches!(&answers[2..], [(RoomClaimId(4), Err(RequestError::ModelUnloaded { .. }))]), "{answers:?}");
        }
    }

    /// `Session` relays `HostMessage::HotReloadRowClass` to `WorkerCommand::HotReloadRowClass`,
    /// preserves `HotReloadReceipt` and fail-closed `HotReloadError::IncompatibleReload` in FIFO
    /// order, and rejects invalid demand bits before dispatching.
    #[test]
    fn session_relays_hot_reload_and_preserves_incompatible_reload() {
        use super::super::protocol::{HotReloadError, HotReloadReceipt, HotReloadRowClass};
        use magnitude_executor::programs::RowClass;
        use magnitude_executor::Demand;

        struct ReloadDriven {
            calls: u64,
            closing: bool,
        }

        impl Driven for ReloadDriven {
            type Stopped = UnloadCause;

            fn command(&mut self, command: WorkerCommand, _: u64) -> Result<WorkerReply, String> {
                let WorkerCommand::HotReloadRowClass { row_class, demand } = command else {
                    return Ok(WorkerReply::Acknowledged);
                };
                self.calls += 1;
                if self.calls == 1 {
                    assert_eq!(row_class, RowClass::Decode { segments: 1 });
                    assert_eq!(demand, Demand::SELECT);
                    Ok(WorkerReply::HotReloaded(Ok(HotReloadReceipt {
                        family: "decode_s1".into(),
                        new_generation: 2,
                        superseded_generation: Some(1),
                        superseded_retired: true,
                    })))
                } else {
                    Ok(WorkerReply::HotReloaded(Err(
                        HotReloadError::IncompatibleReload {
                            active_generation: 2,
                            reason: "abi port mismatch".into(),
                        },
                    )))
                }
            }

            fn event(&mut self, event: Event, _: u64) {
                if matches!(event, Event::Close) {
                    self.closing = true;
                }
            }

            fn run(&mut self, _: u64) -> Result<Reread, UnloadCause> {
                if self.closing {
                    Err(UnloadCause::Shutdown)
                } else {
                    Ok(Reread::Settled)
                }
            }
        }

        let execution = Worker::spawn(
            |_| {
                Ok(Box::new(ReloadDriven {
                    calls: 0,
                    closing: false,
                }))
            },
            8,
        )
        .unwrap();
        let (mut session, sent) = recorded_session(execution, Arc::new(CensusWatch::default()));

        // Invalid demand bits fail closed before reaching execution owner.
        assert!(matches!(
            session.handle(HostMessage::HotReloadRowClass {
                row_class: HotReloadRowClass::Decode { segments: 1 },
                demand_bits: 0xFFFF_FFFF,
            }),
            Ok(Flow::Continue)
        ));
        assert!(matches!(
            sent.lock().unwrap().as_slice(),
            [WorkerMessage::HotReloaded {
                result: Err(RequestError::InvalidRequest { .. })
            }]
        ));
        sent.lock().unwrap().clear();

        // Dispatch two reloads: first succeeds (G1 -> G2), second fails closed with IncompatibleReload.
        assert!(matches!(
            session.handle(HostMessage::HotReloadRowClass {
                row_class: HotReloadRowClass::Decode { segments: 1 },
                demand_bits: Demand::SELECT.bits(),
            }),
            Ok(Flow::Continue)
        ));
        assert!(matches!(
            session.handle(HostMessage::HotReloadRowClass {
                row_class: HotReloadRowClass::Decode { segments: 1 },
                demand_bits: Demand::SELECT.bits(),
            }),
            Ok(Flow::Continue)
        ));

        let deadline = Instant::now() + Duration::from_secs(10);
        while sent.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for hot-reload replies");
            assert!(matches!(session.progress(), Ok(Flow::Continue)));
            std::thread::sleep(Duration::from_millis(1));
        }
        let messages = sent.lock().unwrap().clone();
        assert!(matches!(
            &messages[0],
            WorkerMessage::HotReloaded {
                result: Ok(Ok(HotReloadReceipt {
                    family,
                    new_generation: 2,
                    superseded_generation: Some(1),
                    superseded_retired: true,
                }))
            } if family == "decode_s1"
        ));
        assert!(matches!(
            &messages[1],
            WorkerMessage::HotReloaded {
                result: Ok(Err(HotReloadError::IncompatibleReload {
                    active_generation: 2,
                    reason,
                }))
            } if reason == "abi port mismatch"
        ));
    }

    /// Full wire-to-program E2E: `HostMessage::HotReloadRowClass` -> `Session`
    /// -> `Worker` -> `ExecutionOwner<NativeFamily>` -> `Owner` ->
    /// `ExecutorDomain` -> `TargetProgram::hot_reload_row_class` swaps
    /// `Decode { segments: 1 }` atomically from `G1 -> G2` on a real live
    /// target program without mocks.
    #[test]
    fn session_live_host_message_hot_reload_swaps_generation_on_real_target_program() {
        use super::super::protocol::{HotReloadReceipt, HotReloadRowClass};
        use magnitude_executor::Demand;

        let limits = ServiceLimits {
            prefill: magnitude_scheduler::PrefillAllowance::Explicit(8),
            decode_tokens: 4,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let census = Arc::new(CensusWatch::default());
        let owner_census = census.clone();
        let execution = Worker::spawn(
            move |wakes| {
                let (_fixture, _definition, domain, bindings, pricing) =
                    super::super::execution::tests::load_live_native_domain(64);
                let owner =
                    Owner::new(domain, bindings, limits, Arc::new(wakes) as Arc<dyn Wakes>)?;
                Ok(Box::new(ExecutionOwner::new(
                    owner,
                    Arc::new(Plain),
                    pricing,
                    owner_census,
                )) as Box<dyn Driven<Stopped = UnloadCause>>)
            },
            usize::MAX,
        )
        .unwrap();
        let (mut session, sent) = recorded_session(execution, census);

        for _ in 0..2 {
            assert!(matches!(
                session.handle(HostMessage::HotReloadRowClass {
                    row_class: HotReloadRowClass::Decode { segments: 1 },
                    demand_bits: Demand::SELECT.bits(),
                }),
                Ok(Flow::Continue)
            ));
        }

        let deadline = Instant::now() + Duration::from_secs(30);
        while sent.lock().unwrap().len() < 2 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for live Session hot-reload receipts"
            );
            assert!(matches!(session.progress(), Ok(Flow::Continue)));
            std::thread::sleep(Duration::from_millis(1));
        }

        let messages = sent.lock().unwrap().clone();
        let WorkerMessage::HotReloaded {
            result:
                Ok(Ok(HotReloadReceipt {
                    family: family_1,
                    new_generation: g1,
                    superseded_generation: sup_1,
                    superseded_retired: retired_1,
                })),
        } = &messages[0]
        else {
            panic!("first live HostMessage::HotReloadRowClass must succeed: {:?}", messages[0]);
        };
        let WorkerMessage::HotReloaded {
            result:
                Ok(Ok(HotReloadReceipt {
                    family: family_2,
                    new_generation: g2,
                    superseded_generation: sup_2,
                    superseded_retired: retired_2,
                })),
        } = &messages[1]
        else {
            panic!("second live HostMessage::HotReloadRowClass must succeed: {:?}", messages[1]);
        };

        assert!(!family_1.is_empty());
        assert_eq!(family_2, family_1);
        assert_eq!(*sup_1, None);
        assert!(*retired_1);
        assert_eq!(*sup_2, Some(*g1));
        assert!(*g2 > *g1, "expected monotonic generation swap: g2={g2} > g1={g1}");
        assert!(*retired_2);
    }
}

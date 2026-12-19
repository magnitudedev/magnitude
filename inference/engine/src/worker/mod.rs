//! The numerical worker and its host connection (integration spec §8.1).
//!
//! `run_worker` is the worker: it loads the manifest's model on its own
//! device catalog and serves one host over a [`transport::WorkerTransport`].
//! The host side is [`EngineClient`]. The same code runs in-process (CLI,
//! tests: a thread over a channel transport) and in a worker process (the
//! service: framed messages over stdio).
//!
//! A load never searches kernels. A worker process given `Prepare` instead
//! of `Load` runs the engine's only search and exits. Every host loads
//! through [`load_prepared`], which has the Prepare run, to its end, only
//! when a load finds tuning units without a stored record. Given `Measure`,
//! it runs the measurement job ([`measure`]) and exits.

mod binding;
mod client;
mod execution;
pub mod measure;
mod preparation;
pub mod protocol;
mod session;
pub mod transport;

pub use binding::GenerationBinding;
pub use client::{
    connect_worker, EngineClient, EngineRequest, RequestEvent, RequestOptions, WorkerConnection,
};
pub use preparation::{
    load_prepared, observe_worker_process, prepare, run_priced, start_worker_process,
    ChildTransport, Preparation, PricedError, PricedFailure, SettleProgress, WorkerEnd,
    WorkerProcess, WorkerReport,
};

use crate::census::AllocationCensus;
use crate::execution::LoadAttempt;
use magnitude_executor::UnpreparedUnits;
use crate::error::{ArtifactError, LoadError, UnloadCause};
use crate::options::{ExecutionManifest, InputModalities, ReadyInfo, ResolvedModelPolicy, ResourcePlanSummary};
use execution::{ExecutionOwner, ShardedExecutionOwner};
use magnitude_artifacts::Package;
use magnitude_chat::{
    artifacts::{gguf_byte_bpe, gguf_templates},
    ByteBpeTokenizer,
};
use magnitude_grammar::CacheLimits;
use magnitude_scheduler::{
    owner::Owner,
    worker::{Driven, SpawnError, Wakes, Worker, WorkerWakeHandle},
};
use protocol::{EngineBuild, HostMessage, WorkerMessage};
use session::{Loaded, Outbound, Session, Signal};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use transport::{MessageReceiver, MessageSender, WorkerTransport};

/// Compiled constraint matchers the worker keeps for reuse across requests.
const CONSTRAINT_CACHE: CacheLimits = CacheLimits {
    entries: 16,
    bytes: 64 << 20,
};

/// How a worker ended.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerExit {
    /// The host asked it to shut down.
    Shutdown,
    /// A `Prepare` finished; the host received `Prepared`.
    Prepared,
    /// A `Measure` finished; the host received `MeasureFinished`.
    Measured,
    /// A `Load` asked to report tuning units without a stored record met
    /// one and placed nothing; the host received `Unprepared`.
    Unprepared,
    /// The model stopped serving (memory pressure or an execution failure).
    Unloaded(UnloadCause),
    /// Loading failed; the host received `LoadFailed`.
    LoadFailed(LoadError),
    /// The host's end of the transport closed.
    HostLost { reason: Option<String> },
    /// The host speaks a different engine build.
    BuildMismatch { host: EngineBuild, worker: EngineBuild },
    /// The host broke the protocol.
    ProtocolViolation(String),
    /// Writing to the host failed.
    TransportFailed(String),
}

fn internal(reason: impl Into<String>) -> LoadError {
    LoadError::Internal {
        reason: reason.into(),
    }
}

/// Load `manifest`'s model and serve the host at the other end of
/// `transport` until shutdown, host loss or unload; or, asked to report
/// tuning units without a stored record, end unprepared at the first.
pub fn run_worker(
    manifest: ExecutionManifest,
    unprepared: UnpreparedUnits,
    transport: impl WorkerTransport,
) -> WorkerExit {
    run_worker_with_tokenizer(manifest, unprepared, transport, None)
}

/// In-process variant of [`run_worker`] that reuses the host's already-built
/// [`ByteBpeTokenizer`] instead of constructing a second copy of the BPE tables.
pub(crate) fn run_worker_with_tokenizer(
    manifest: ExecutionManifest,
    unprepared: UnpreparedUnits,
    transport: impl WorkerTransport,
    shared_tokenizer: Option<Arc<ByteBpeTokenizer>>,
) -> WorkerExit {
    let (receiver, sender) = transport.split();
    serve(manifest, unprepared, receiver, Box::new(sender), shared_tokenizer).exit
}

/// A worker process's entry: accept the host's `Hello`, then either run the
/// worker on a `Load`'s manifest, only prepare a `Prepare`'s, or only
/// measure the machine for a `Measure`.
pub fn serve_worker(transport: impl WorkerTransport) -> Served {
    let (mut receiver, mut sender) = transport.split();
    let worker = EngineBuild::current();
    let host = match receiver.receive() {
        Ok(Some(HostMessage::Hello { build })) => build,
        Ok(Some(_)) => return WorkerExit::ProtocolViolation("expected Hello".into()).into(),
        Ok(None) => return WorkerExit::HostLost { reason: None }.into(),
        Err(error) => return WorkerExit::HostLost { reason: Some(error.to_string()) }.into(),
    };
    if host != worker {
        // The host learns the mismatch from our Hello.
        let _ = sender.send(WorkerMessage::Hello {
            build: worker.clone(),
        });
        return WorkerExit::BuildMismatch { host, worker }.into();
    }
    let (manifest, unprepared) = match receiver.receive() {
        Ok(Some(HostMessage::Load {
            manifest,
            unprepared,
        })) => (manifest, unprepared),
        Ok(Some(HostMessage::Prepare { manifest })) => return prepare_only(manifest, sender).into(),
        Ok(Some(HostMessage::Measure { request })) => {
            return measure::measure_only(request, sender)
        }
        Ok(Some(_)) => {
            return WorkerExit::ProtocolViolation("expected Load, Prepare or Measure".into()).into()
        }
        Ok(None) => return WorkerExit::HostLost { reason: None }.into(),
        Err(error) => return WorkerExit::HostLost { reason: Some(error.to_string()) }.into(),
    };
    serve(manifest, unprepared, receiver, Box::new(sender), None)
}

/// How a worker's serving ended: its exit, and what its work still holds
/// on the device, if it held any once its every durable effect was made: a
/// load it served, stopped (`magnitude_executor::settle`) with a shutdown
/// answered, or a measurement job's points, reported with every record
/// stored. Dropping it joins that teardown; a worker process instead ends
/// with [`Self::end_process`], cutting it short.
#[must_use]
pub struct Served {
    pub exit: WorkerExit,
    /// Held for its drop, which joins its teardown.
    _held: Option<Held>,
}

/// What a worker's work holds on the device after its last durable effect.
enum Held {
    Load { _load: Loaded },
    /// The points' storage and programs, and the thread forming them,
    /// whose drop waits for the compiles it began.
    Measurement { _points: magnitude_executor::assessment::Held },
}

impl From<WorkerExit> for Served {
    fn from(exit: WorkerExit) -> Self {
        Self { exit, _held: None }
    }
}

impl Served {
    /// End this worker process with `code`. A process that served a load
    /// ends at once ([`end_at_once`]). A measurement job's ends as
    /// [`measure::end_measured`] ends it. Any other exits normally, its
    /// devices dropped, each waiting for its own stores.
    pub fn end_process(self, code: i32) -> ! {
        match self._held {
            Some(Held::Load { _load: _loaded }) => end_at_once(code),
            Some(Held::Measurement { _points: points }) => measure::end_measured(Some(points), code),
            None => std::process::exit(code),
        }
    }
}

/// End this process with `code` at once, without dropping the device it
/// held: every durable effect (including `seismic::ProgramStore::user().settle()`)
/// is settled before `Unloaded` is announced, so what the process still holds
/// is released by the OS on exit with no userspace device teardown.
pub(crate) fn end_at_once(code: i32) -> ! {
    magnitude_service_utils::process::end(code)
}

/// A Prepare: search the tuning units of `manifest`'s model the kernel cache
/// has no record for, on the device its load selects, and report the
/// outcome. Each record is published as it stands, so a Prepare that is
/// stopped leaves what it reached. Nothing is prepared for serving: no
/// serving kernels are formed and held, no graph is sealed, nothing is
/// allocated or imported for the model. The process ends after the outcome.
fn prepare_only(
    manifest: ExecutionManifest,
    sender: impl MessageSender<WorkerMessage>,
) -> WorkerExit {
    let outbound: Outbound = Arc::new(Mutex::new(Box::new(sender)));
    let hello = WorkerMessage::Hello {
        build: EngineBuild::current(),
    };
    if let Err(error) = outbound.lock().unwrap().send(hello) {
        return WorkerExit::TransportFailed(error.to_string());
    }
    let progress_outbound = outbound.clone();
    let prepared = Package::open_manifest(&manifest.package)
        .map_err(|error| {
            LoadError::Artifact(ArtifactError::from_artifacts(
                error,
                manifest.package.target.path(),
            ))
        })
        .and_then(|package| {
            let catalog = seismic::Devices::discover_with_limits(
                &[],
                manifest.memory_limits.clone(),
            )
            .map_err(|error| internal(error.to_string()))?;
            crate::execution::search(
                Rc::new(catalog),
                &manifest,
                &package,
                Rc::new(move |progress| {
                    let _ = progress_outbound
                        .lock()
                        .unwrap()
                        .send(WorkerMessage::LoadProgress { progress });
                }),
            )
        });
    let (message, exit) = match prepared {
        Ok(()) => (WorkerMessage::Prepared, WorkerExit::Prepared),
        Err(error) => (
            WorkerMessage::LoadFailed {
                error: error.clone(),
            },
            WorkerExit::LoadFailed(error),
        ),
    };
    let sent = outbound.lock().unwrap().send(message);
    match sent {
        Ok(()) => exit,
        Err(error) => WorkerExit::TransportFailed(error.to_string()),
    }
}

fn serve(
    manifest: ExecutionManifest,
    unprepared: UnpreparedUnits,
    receiver: impl MessageReceiver<HostMessage>,
    sender: Box<dyn MessageSender<WorkerMessage>>,
    shared_tokenizer: Option<Arc<ByteBpeTokenizer>>,
) -> Served {
    let outbound: Outbound = Arc::new(Mutex::new(sender));
    let hello = WorkerMessage::Hello {
        build: EngineBuild::current(),
    };
    if let Err(error) = outbound.lock().unwrap().send(hello) {
        return WorkerExit::TransportFailed(error.to_string()).into();
    }
    let signal = Arc::new(Signal::default());
    // Host messages that arrive during the load wait in the session inbox.
    let _reader = session::spawn_reader(receiver, signal.clone());
    match load(manifest, unprepared, &outbound, shared_tokenizer) {
        Ok(LoadAttempt::Loaded(attempt)) => {
            let (loaded, ready) = *attempt;
            if let Err(error) = outbound.lock().unwrap().send(WorkerMessage::Ready { ready }) {
                return WorkerExit::TransportFailed(error.to_string()).into();
            }
            let (exit, loaded) = Session::new(outbound, signal, loaded).run();
            Served { exit, _held: Some(Held::Load { _load: loaded }) }
        }
        // Nothing of the model was placed, and everything the attempt
        // opened was dropped before this answer.
        Ok(LoadAttempt::Unprepared) => match outbound.lock().unwrap().send(WorkerMessage::Unprepared)
        {
            Ok(()) => WorkerExit::Unprepared,
            Err(transport) => WorkerExit::TransportFailed(transport.to_string()),
        }
        .into(),
        Err(error) => {
            let failed = WorkerMessage::LoadFailed {
                error: error.clone(),
            };
            match outbound.lock().unwrap().send(failed) {
                Ok(()) => WorkerExit::LoadFailed(error),
                Err(transport) => WorkerExit::TransportFailed(transport.to_string()),
            }
            .into()
        }
    }
}

/// Readiness facts of the constructed execution domain.
struct ExecutionReady {
    /// The model policy the load serves: the manifest's.
    model: ResolvedModelPolicy,
    /// The service limits the load serves, with `prefill` reflecting any
    /// VRAM-gated promotion in the prepared domain while preserving explicit
    /// prefill budgets.
    service: magnitude_scheduler::ServiceLimits,
    resources: ResourcePlanSummary,
    device: seismic::ExecutorSelector,
    active_devices: Vec<seismic::ExecutorSelector>,
    split_percents: Vec<u8>,
    interconnect: Option<seismic::InterconnectKind>,
    single_gpu_reason: Option<String>,
    supports_vision: bool,
    backend: seismic::BackendName,
    census: AllocationCensus,
}

/// The chat semantics the worker reads from its own opened package.
struct ChatIdentity {
    template_fingerprint: String,
    modalities: InputModalities,
}

/// Construct the single-device execution owner and readiness summary from a
/// built [`magnitude_executor::ExecutorDomain`] and its admitted plan. Shared
/// by [`load`] and the `P == 1` [`crate::execution::MeshRuntime::Single`] arm
/// in [`load_mesh_worker`].
#[allow(clippy::too_many_arguments)]
fn build_single_execution_owner(
    manifest: &ExecutionManifest,
    domain: Box<magnitude_executor::ExecutorDomain>,
    bindings: magnitude_executor::StateBindings,
    plan: magnitude_executor::ResourcePlan,
    device: seismic::ExecutorSelector,
    active_devices: Vec<seismic::ExecutorSelector>,
    interconnect: Option<seismic::InterconnectKind>,
    single_gpu_reason: Option<String>,
    pricing: crate::execution::LoadPricing,
    wakes: WorkerWakeHandle<UnloadCause>,
    owner_census: Arc<execution::CensusWatch>,
) -> Result<(Box<dyn Driven<Stopped = UnloadCause>>, ExecutionReady), LoadError> {
    let prepared_method = domain.execution_method();
    let model = manifest.model.capped_to_execution_method(prepared_method);
    let max_entry_rows = Some(domain.execution_limits().max_launch_rows);
    let defer_prefill_priming = domain.parks_drafter_for_prefill();
    let head_window = domain.head_window();
    let method = model
        .factory_for_domain(
            &manifest.package.identity.to_string(),
            domain.fronts(),
            prepared_method.draft_rows(),
            max_entry_rows,
            defer_prefill_priming,
            head_window,
        )
        .map_err(internal)?;
    if domain.execution_path() != manifest.path {
        return Err(internal(
            "executor domain differs from the planned execution path",
        ));
    }
    let backend = domain.execution_backend();
    let service = resolved_service_limits(&manifest.service, &domain.execution_limits());
    let resources = ResourcePlanSummary::from_plan(&plan).map_err(internal)?;
    let owner = Owner::with_resource_plan(
        domain,
        bindings,
        service.clone(),
        &plan,
        Arc::new(wakes) as Arc<dyn Wakes>,
    )
    .map_err(internal)?;
    let census = AllocationCensus {
        stores: owner.store_allocations(),
        serving: owner.serving_census().map_err(internal)?,
    };
    let ready = ExecutionReady {
        model,
        service,
        resources,
        device,
        active_devices,
        split_percents: Vec::new(),
        interconnect,
        single_gpu_reason,
        supports_vision: true,
        backend,
        census,
    };
    Ok((
        Box::new(ExecutionOwner::new(owner, method, pricing, owner_census))
            as Box<dyn Driven<Stopped = UnloadCause>>,
        ready,
    ))
}

/// Narrow the method before creating any requests. The loaded native MTP
/// head already has a graph for each step count up to its prepared width.
/// Keep the ready policy and generation factory together so a client can
/// never request a wider chain than this worker will generate.
fn staged_fixed_k2(
    enabled: bool,
    layer_stages: bool,
    model: &ResolvedModelPolicy,
    prepared: magnitude_executor::PlannedMethod,
    artifact: &str,
    entry_rows: Option<usize>,
) -> Option<(ResolvedModelPolicy, Arc<dyn magnitude_generation::Method>)> {
    staged_fixed_width(2, enabled, layer_stages, model, prepared, artifact, entry_rows)
}

fn staged_fixed_width(
    width: u8,
    enabled: bool,
    layer_stages: bool,
    model: &ResolvedModelPolicy,
    prepared: magnitude_executor::PlannedMethod,
    artifact: &str,
    entry_rows: Option<usize>,
) -> Option<(ResolvedModelPolicy, Arc<dyn magnitude_generation::Method>)> {
    use crate::options::{DraftBudget, DraftPolicy, ResolvedMethod};
    use magnitude_executor::PlannedMethod;
    use magnitude_generation::{MethodChoice, Sampling};

    let n = usize::from(width);
    if !enabled || !layer_stages || !matches!(width, 2 | 3)
        || prepared.widest() < width || entry_rows.is_some_and(|available| available < n)
        || !matches!(prepared, PlannedMethod::Mtp { greedy_proposals, sampled_proposals, .. }
            if greedy_proposals >= width && sampled_proposals >= width)
        || !matches!(model.method, ResolvedMethod::Mtp { greedy_proposals, sampled_proposals, .. }
            if greedy_proposals >= width && sampled_proposals >= width)
        || matches!(model.draft_policy, Some(DraftPolicy::Fixed(b)) if b.generated < n || b.verified < n)
    {
        return None;
    }
    let mut candidate = model.clone();
    candidate.method = model.method.capped_to(width);
    candidate.draft_policy = Some(DraftPolicy::Fixed(DraftBudget { generated: n, verified: n }));
    let method = candidate.factory_for_domain(
        artifact, false, prepared.draft_rows(), entry_rows, entry_rows.is_some(), None,
    ).ok()?;
    let policy = candidate.method.policy();
    let expected = MethodChoice::Mtp { proposals: width };
    if policy.validate_method(method.as_ref()).is_err()
        || policy.resolve(Sampling::Greedy) != expected
        || policy.resolve(Sampling::Categorical) != expected
        || method.capability() != expected || method.is_adaptive_draft()
        || method.max_verify_proposals() != n
    {
        return None;
    }
    Some((candidate, method))
}

/// Construct the worker's execution owner through `load_mesh_domain_in` when
/// `manifest.device_selection` admits multiple devices (`P >= 2` candidates).
#[inline(never)]
fn load_mesh_worker(
    catalog: &Rc<seismic::Devices>,
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    wakes: WorkerWakeHandle<UnloadCause>,
    owner_census: Arc<execution::CensusWatch>,
) -> Result<Option<(Box<dyn Driven<Stopped = UnloadCause>>, ExecutionReady)>, LoadError> {
    let loaded = match crate::execution::load_mesh_domain_in(
        catalog,
        manifest,
        package,
        unprepared,
        std::collections::BTreeMap::new(),
    )? {
        LoadAttempt::Loaded(loaded) => *loaded,
        LoadAttempt::Unprepared => return Ok(None),
    };
    match loaded.runtime {
        crate::execution::MeshRuntime::Single {
            domain,
            bindings,
            plan,
            ..
        } => {
            let single_gpu_reason = crate::planning::single_gpu_fallback_reason_for(
                loaded.candidate_count,
                &loaded.placement,
                loaded.interconnect,
                crate::planning::sharded_mesh_unsupported_output_form(&manifest.definition),
            );
            let pricing = loaded
                .pricing
                .ok_or_else(|| internal("single-device mesh load missing pricing"))?;
            Ok(Some(build_single_execution_owner(
                manifest,
                domain,
                *bindings,
                *plan,
                loaded.device,
                loaded.active_devices,
                loaded.interconnect,
                single_gpu_reason,
                pricing,
                wakes,
                owner_census,
            )?))
        }
        crate::execution::MeshRuntime::Sharded(sharded) => {
            let prepared_method = sharded.drafter_method();
            let model = manifest.model.capped_to_execution_method(prepared_method);
            // `ShardedMeshExecutor` captures host-staged Rank-0 features during
            // target prefill and runs rank-0 drafter steps via host
            // `Operation::Head` transactions (never inline device priming).
            // Defer prefill priming in chunks bounded by rank 0's prepared
            // drafter row limit so `DrafterState` and rank 0's `head_seq` stay
            // locked in step across arbitrary prompt lengths.
            let max_entry_rows = sharded.drafter_max_entry_rows();
            let defer_prefill_priming = max_entry_rows.is_some();
            let artifact = manifest.package.identity.to_string();
            let requested = std::env::var("MAGNITUDE_MESH_FIXED_K2").as_deref() == Ok("1");
            // Never widen the prepared graph or exceed a caller's policy.
            // K2 remains a fallback only when explicitly requested.
            let k3 = std::env::var("MAGNITUDE_MESH_CONFIDENT_K3").as_deref() == Ok("1");
            let staged = sharded.uses_layer_stages();
            let wider = staged_fixed_width(3, k3, staged, &model, prepared_method, &artifact, max_entry_rows);
            if k3 {
                tracing::info!(active = wider.is_some(), prepared_rows = prepared_method.draft_rows(),
                    "mesh staged fixed K3");
            }
            let fixed_k3_active = wider.is_some();
            let fixed = wider.or_else(|| {
                let result = staged_fixed_k2(requested, staged, &model, prepared_method, &artifact, max_entry_rows);
                if requested {
                    tracing::info!(active = result.is_some(), prepared_rows = prepared_method.draft_rows(),
                        "mesh staged fixed K2");
                }
                result
            });
            let (model, method) = match fixed {
                Some(pair) => pair,
                None => {
                    let method = model.factory_for_domain(
                        &artifact, false, prepared_method.draft_rows(), max_entry_rows, defer_prefill_priming, None,
                    ).map_err(internal)?;
                    (model, method)
                }
            };
            let service = manifest.service.clone();
            let immutable_bytes: u64 = sharded
                .rank_summaries()
                .iter()
                .map(|&(_, _, bytes, _, _)| bytes)
                .fold(0u64, u64::saturating_add);
            let domain_capacity_bytes: u64 = loaded
                .budget
                .devices
                .iter()
                .map(|d| d.available)
                .fold(0u64, u64::saturating_add);
            let state_bytes = loaded.target_kv_budget_bytes;
            let retention_entries = if state_bytes == 0 || loaded.admitted_history_rows == 0 {
                0
            } else {
                (loaded.admitted_history_rows
                    / magnitude_scheduler::prefix_cache::MIN_PREFIX_HIT)
                    .max(magnitude_executor::CONVERSATION_CHECKPOINTS)
            };
            let resources = ResourcePlanSummary {
                domain_capacity_bytes,
                planned_bytes: immutable_bytes.saturating_add(state_bytes),
                immutable_bytes,
                state_bytes,
                scratch_bytes: 0,
                active_sequences: service.conversations.get(),
                in_flight_sequences: service.conversations.get(),
                retained_sequences: retention_entries,
                retention_entries,
                history_rows: loaded.admitted_history_rows,
            };
            let census = AllocationCensus {
                stores: sharded.store_allocations(),
                serving: magnitude_scheduler::serving::ServingCensus {
                    group_places: sharded.group_places(),
                    group_capacity: sharded.group_capacity().max(service.conversations),
                    experts: None,
                },
            };
            let split_percents = crate::planning::split_percents(&loaded.placement);
            let supports_vision = sharded.supports_vision();
            let ready = ExecutionReady {
                model,
                service: service.clone(),
                resources,
                device: loaded.device,
                active_devices: loaded.active_devices,
                split_percents,
                interconnect: loaded.interconnect,
                single_gpu_reason: None,
                supports_vision,
                backend: loaded.backend,
                census,
            };
            let owner = ShardedExecutionOwner::new(
                sharded,
                method,
                service,
                Arc::new(wakes) as Arc<dyn Wakes>,
                state_bytes,
                retention_entries,
            )
            .with_confident_k3(fixed_k3_active)
            .with_pricings(loaded.sharded_pricings);
            Ok(Some((
                Box::new(owner) as Box<dyn Driven<Stopped = UnloadCause>>,
                ready,
            )))
        }
    }
}

/// Build the execution owner on its own thread while this thread prepares
/// the worker's tokenizer, constraint vocabulary and chat identity.
fn load(
    manifest: ExecutionManifest,
    unprepared: UnpreparedUnits,
    outbound: &Outbound,
    shared_tokenizer: Option<Arc<ByteBpeTokenizer>>,
) -> Result<LoadAttempt<(Loaded, ReadyInfo)>, LoadError> {
    /// Why the worker's two halves stopped constructing.
    enum Stopped {
        Unprepared,
        Failed(LoadError),
    }
    impl From<LoadError> for Stopped {
        fn from(error: LoadError) -> Self {
            Self::Failed(error)
        }
    }
    impl std::fmt::Display for Stopped {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Unprepared => formatter.write_str("the load stopped unprepared"),
                Self::Failed(error) => error.fmt(formatter),
            }
        }
    }
    let package = Arc::new(Package::open_manifest(&manifest.package).map_err(|error| {
        LoadError::Artifact(ArtifactError::from_artifacts(
            error,
            manifest.package.target.path(),
        ))
    })?);
    let definition = manifest.definition.clone();
    let session_definition = manifest.definition.clone();
    let manifest_identity = manifest.package.identity;
    let ready_path = manifest.path;
    let host_package = package.clone();
    let progress_outbound = outbound.clone();
    let census = Arc::new(execution::CensusWatch::default());
    let owner_census = census.clone();
    let factory = move |wakes: WorkerWakeHandle<UnloadCause>| -> Result<
        (Box<dyn Driven<Stopped = UnloadCause>>, ExecutionReady),
        Stopped,
    > {
        let catalog = Rc::new(
            seismic::Devices::discover_with_limits(&[], manifest.memory_limits.clone())
                .map_err(|error| internal(error.to_string()))?,
        );
        let selected_single = match &manifest.device_selection {
            crate::options::DeviceSelection::Single(_) => None,
            crate::options::DeviceSelection::Mesh(_)
            | crate::options::DeviceSelection::AutoMesh { .. } => {
                let devs = crate::planning::select_mesh_devices(&catalog, &manifest)
                    .map_err(|error| LoadError::from(crate::error::classify_platform(error)))?;
                if devs.len() >= 2 {
                    return match load_mesh_worker(
                        &catalog,
                        &manifest,
                        package,
                        unprepared,
                        wakes,
                        owner_census,
                    )? {
                        Some(loaded) => Ok(loaded),
                        None => Err(Stopped::Unprepared),
                    };
                }
                devs.into_iter().next()
            }
        };

        let progress_cb = Rc::new(move |progress| {
            // A host that is gone is noticed by the session reader.
            let _ = progress_outbound
                .lock()
                .unwrap()
                .send(WorkerMessage::LoadProgress { progress });
        });
        let built = match match selected_single {
            Some(selected) => crate::execution::build_on_selected(
                catalog,
                &manifest,
                selected,
                package,
                unprepared,
                progress_cb,
            )?,
            None => crate::execution::build(
                catalog,
                &manifest,
                package,
                unprepared,
                progress_cb,
            )?,
        } {
            LoadAttempt::Loaded(built) => *built,
            LoadAttempt::Unprepared => return Err(Stopped::Unprepared),
        };
        Ok(build_single_execution_owner(
            &manifest,
            built.domain,
            built.bindings,
            built.plan,
            built.device,
            vec![built.device],
            None,
            None,
            built.pricing,
            wakes,
            owner_census,
        )?)
    };
    let host = move || -> Result<(GenerationBinding, ChatIdentity), Stopped> {
        use crate::error::UnsupportedModel;
        // The worker's own reading of its package's chat semantics, which the
        // host verifies against its resolution.
        let family = crate::families::recognize(host_package.target().directory())
            .map_err(LoadError::Unsupported)?;
        let chat = ChatIdentity {
            template_fingerprint: gguf_templates(host_package.templates(), host_package.tokenizer())
                .and_then(|templates| templates.inspect_cached())
                .map_err(|detail| LoadError::Unsupported(UnsupportedModel::chat_template(detail)))?
                .fingerprint,
            modalities: InputModalities::of(family, &definition),
        };
        let tokenizer = match shared_tokenizer {
            Some(tokenizer) => tokenizer,
            None => Arc::new(
                gguf_byte_bpe(
                    host_package.tokenizer(),
                    definition.artifact_identity.target.to_string(),
                )
                .and_then(ByteBpeTokenizer::new)
                .map_err(|error| LoadError::Unsupported(error.into()))?,
            ),
        };
        let projection = usize::try_from(definition.decoder.active_vocabulary())
            .map_err(|_| internal("model vocabulary exceeds the host domain"))?;
        let binding =
            GenerationBinding::new(tokenizer, projection, CONSTRAINT_CACHE)
                .map_err(|detail| {
                    LoadError::Unsupported(crate::host::tokenizer_refusal(
                        host_package.tokenizer(),
                        detail,
                    ))
                })?;
        Ok((binding, chat))
    };
    let (
        execution,
        execution_ready,
        (binding, chat),
    ) = match Worker::spawn_ready_with(factory, usize::MAX, host) {
        Ok(spawned) => spawned,
        Err(SpawnError::Factory(Stopped::Unprepared) | SpawnError::Host(Stopped::Unprepared)) => {
            return Ok(LoadAttempt::Unprepared)
        }
        Err(
            SpawnError::Factory(Stopped::Failed(error)) | SpawnError::Host(Stopped::Failed(error)),
        ) => return Err(error),
        Err(error @ (SpawnError::Capacity | SpawnError::Thread(_))) => {
            return Err(internal(error.to_string()))
        }
    };
    let modalities = InputModalities {
        image: chat.modalities.image && execution_ready.supports_vision,
    };
    let ready = ReadyInfo {
        package: manifest_identity,
        template_fingerprint: chat.template_fingerprint,
        modalities,
        model: execution_ready.model,
        service: execution_ready.service,
        resources: execution_ready.resources,
        path: ready_path,
        device: execution_ready.device,
        active_devices: execution_ready.active_devices,
        split_percents: execution_ready.split_percents,
        interconnect: execution_ready.interconnect,
        single_gpu_reason: execution_ready.single_gpu_reason,
        backend: execution_ready.backend,
        census: execution_ready.census,
    };
    Ok(LoadAttempt::Loaded(Box::new((
        Loaded {
            execution,
            binding,
            definition: session_definition,
            census,
        },
        ready,
    ))))
}

fn resolved_service_limits(
    manifest: &magnitude_scheduler::ServiceLimits,
    prepared: &magnitude_executor::ResourceLimits,
) -> magnitude_scheduler::ServiceLimits {
    let mut service = manifest.clone();
    if prepared.max_prefill_rows != service.prefill_tokens() {
        service.prefill = magnitude_scheduler::PrefillAllowance::Explicit(prepared.max_prefill_rows);
    }
    service
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::options::{DraftBudget, DraftPolicy, ResolvedMethod, ResolvedModelPolicy};
    use magnitude_executor::{DraftWidths, PlannedMethod, ResourceLimits};
    use magnitude_family_contracts::HeadHistory;
    use magnitude_generation::{MethodChoice, Sampling};
    use magnitude_scheduler::{PrefillAllowance, ServiceLimits};
    use magnitude_state::KvCodec;

    use super::{resolved_service_limits, staged_fixed_k2};

    fn k2_fixture() -> (ResolvedModelPolicy, PlannedMethod) {
        let model = ResolvedModelPolicy {
            method: ResolvedMethod::Mtp {
                greedy_proposals: 15,
                sampled_proposals: 3,
                history: HeadHistory::Own,
            },
            draft_policy: Some(DraftPolicy::Adaptive),
            kv_codec: KvCodec::Dense,
            lookahead: false,
            exported_logits_rows: 1,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        };
        let prepared = PlannedMethod::Mtp {
            greedy_proposals: 15,
            sampled_proposals: 3,
            widths: DraftWidths::Adaptive,
        };
        (model, prepared)
    }

    #[test]
    fn mesh_r13_k3_requires_matching_policy_and_both_modes() {
        let (mut model, prepared) = k2_fixture();
        let choose = |m: &ResolvedModelPolicy, p, n| super::staged_fixed_width(3, true, true, m, p, "test", Some(n));
        let (ready, method) = choose(&model, prepared, 16).unwrap();
        let expected = MethodChoice::Mtp { proposals: 3 };
        for sampling in [Sampling::Greedy, Sampling::Categorical] {
            assert_eq!(ready.method.policy().resolve(sampling), expected);
        }
        assert_eq!(method.capability(), expected);
        assert_eq!(method.max_verify_proposals(), 3);
        assert!(!method.is_adaptive_draft());
        assert!(choose(&model, prepared, 2).is_none());
        assert!(choose(&model, PlannedMethod::Mtp {
            greedy_proposals: 15, sampled_proposals: 2, widths: DraftWidths::Adaptive,
        }, 16).is_none());
        model.draft_policy = Some(DraftPolicy::Fixed(DraftBudget { generated: 3, verified: 2 }));
        assert!(choose(&model, prepared, 16).is_none());
        assert!(staged_fixed_k2(true, true, &model, prepared, "test", Some(16)).is_some());
    }

    #[test]
    fn mesh_r8_fixed_k2_ready_matches_factory_and_both_request_modes() {
        let (mut model, prepared) = k2_fixture();
        for policy in [None, Some(DraftPolicy::Adaptive),
            Some(DraftPolicy::Fixed(DraftBudget { generated: 3, verified: 3 }))] {
            model.draft_policy = policy;
            let (ready, method) = staged_fixed_k2(true, true, &model, prepared, "test", Some(16)).unwrap();
            let expected = MethodChoice::Mtp { proposals: 2 };
            for sampling in [Sampling::Greedy, Sampling::Categorical] {
                assert_eq!(ready.method.policy().resolve(sampling), expected);
            }
            assert_eq!(method.capability(), expected);
            assert_eq!(method.proposals(), 2);
            assert_eq!(method.max_verify_proposals(), 2);
            assert!(!method.is_adaptive_draft());
            assert!(method.create(None).is_ok());
            let Some(DraftPolicy::Fixed(b)) = ready.draft_policy else { panic!("expected fixed budget") };
            assert_eq!((b.generated, b.verified), (2, 2));
            assert_eq!(b.generated_within(2), 2);
            assert_eq!(b.generated_within(1), 1);
            assert_eq!(model.method.proposals(), 15);
            assert_eq!(model.draft_policy, policy);
        }
    }

    #[test]
    fn mesh_r8_fixed_k2_requires_stages_and_prepared_mtp_capacity() {
        let (model, prepared) = k2_fixture();
        assert!(staged_fixed_k2(false, true, &model, prepared, "test", Some(16)).is_none());
        assert!(staged_fixed_k2(true, false, &model, prepared, "test", Some(16)).is_none());
        assert!(staged_fixed_k2(true, true, &model, prepared, "test", Some(1)).is_none());
        for plan in [
            PlannedMethod::Plain,
            PlannedMethod::DFlash { proposals: 3, widths: DraftWidths::Adaptive },
            PlannedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 1, widths: DraftWidths::Adaptive },
            PlannedMethod::Mtp { greedy_proposals: 3, sampled_proposals: 1, widths: DraftWidths::Adaptive },
            PlannedMethod::Mtp { greedy_proposals: 3, sampled_proposals: 3, widths: DraftWidths::Fixed(0) },
        ] {
            assert!(staged_fixed_k2(true, true, &model, plan, "test", Some(16)).is_none());
        }
        let exact = PlannedMethod::Mtp {
            greedy_proposals: 2, sampled_proposals: 2, widths: DraftWidths::Fixed(2),
        };
        assert!(staged_fixed_k2(true, true, &model, exact, "test", Some(16)).is_some());
    }

    #[test]
    fn mesh_r8_fixed_k2_preserves_disabled_or_narrower_policy() {
        let (mut model, prepared) = k2_fixture();
        for (generated, verified) in [(0, 0), (1, 1), (3, 1)] {
            model.draft_policy = Some(DraftPolicy::Fixed(DraftBudget { generated, verified }));
            assert!(staged_fixed_k2(true, true, &model, prepared, "test", Some(16)).is_none());
        }
        model.draft_policy = Some(DraftPolicy::Adaptive);
        for method in [
            ResolvedMethod::Plain,
            ResolvedMethod::DFlash { proposals: 3 },
            ResolvedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 3, history: HeadHistory::Own },
        ] {
            model.method = method;
            assert!(staged_fixed_k2(true, true, &model, prepared, "test", Some(16)).is_none());
        }
    }

    fn prepared_limits(max_launch_rows: usize, max_prefill_rows: usize) -> ResourceLimits {
        ResourceLimits {
            max_launch_rows,
            max_prefill_rows,
            max_launch_slots: 1,
            max_selected_rows: 32,
            max_drafting_slots: 1,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        }
    }

    #[test]
    fn resolved_service_limits_preserves_explicit_prefill_below_decode_and_explicit_512() {
        let low_prefill = ServiceLimits {
            prefill: PrefillAllowance::Explicit(8),
            decode_tokens: 32,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: NonZeroUsize::MIN,
        };
        let resolved_low = resolved_service_limits(&low_prefill, &prepared_limits(32, 8));
        assert_eq!(resolved_low.prefill, PrefillAllowance::Explicit(8));
        assert_eq!(resolved_low.prefill_tokens(), 8);

        let explicit_512 = ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            ..low_prefill.clone()
        };
        let resolved_512 = resolved_service_limits(&explicit_512, &prepared_limits(512, 512));
        assert_eq!(resolved_512.prefill, PrefillAllowance::Explicit(512));
        assert_eq!(resolved_512.prefill_tokens(), 512);

        let auto_promoted = ServiceLimits {
            prefill: PrefillAllowance::Auto,
            decode_tokens: 32,
            ..low_prefill
        };
        let resolved_auto = resolved_service_limits(&auto_promoted, &prepared_limits(2048, 2048));
        assert_eq!(resolved_auto.prefill, PrefillAllowance::Explicit(2048));
    }
}

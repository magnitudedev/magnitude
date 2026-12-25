//! Model residency on the engine worker (integration spec §10): the driver that loads models in
//! an `inference-worker` process, and the instance operations the API serves.
//!
//! A load resolves the model through the shared resolved-configuration cache (§8.5), previews the
//! load on the serving device in the service's device catalog (the admission check and the load
//! plan), waiting first, without the device, for the machine's standing figures its plan is priced
//! on, takes its share of the device, previews again if it waited for either, and loads exactly
//! that device in a worker. The worker's
//! measured load progress drives the instance's stage and fraction; readiness is verified against
//! the host's resolution before the instance is Ready, and the Ready instance records the device
//! the worker opened.

use magnitude_serving::source::{ModelLoadDetails, KernelTuningWork, KernelTuningOperation};
use magnitude_engine::worker::protocol::TuningOperation;
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{FutureExt as _, StreamExt as _};
use magnitude_engine::assessment::Measurements;
use magnitude_engine::composition::{ReadinessMismatch, ReadyEngine};
use magnitude_engine::error::{LoadError, PreviewError, RequestError, UnloadCause};
use magnitude_engine::host::HostArtifacts;
use magnitude_engine::preview::LoadPreview;
use magnitude_engine::worker::{
    EngineClient, Preparation, PricedError, PricedFailure, SettleProgress, load_prepared,
    run_priced,
};
use magnitude_engine::worker::protocol::{LoadProgress, MemoryObservation, RoomAnswer};
use magnitude_service_contracts::models::{
    ContextChoice, DrafterChoice, InstalledModelPackages as _, LoadedPackages, LocalModelState,
    MemoryShortage, ModelAssessment, ModelAssessmentDomainSnapshot, ModelAssessmentEntryState,
    ModelAssessments, ModelAssessmentsSnapshot, ModelId, ModelInstance, ModelInstanceId,
    ModelInstancesInvalidation, ModelInstancesSnapshot, ModelLoadDevice, ModelLoadPlan,
    ModelLoadStage, ModelOptimizationProgress, ModelOptimizer, ModelPackageId,
    ModelServingConfiguration, PackageRemover, ServableModelBundle, ServingProfile,
};
use magnitude_service_contracts::{HardwareDeviceId, InventoryError};
use magnitude_service_models::{
    ManagedModelStore, ModelDomainResolver, serving_configuration_fingerprint,
    servable_model_bundle_key_for_bundle,
};
use seismic::{BackendName, Devices, ExecutorSelector};

use super::optimization::{self, PreparationJobs, PreparationKey};
use super::supervisor::MemorySupervisor;
use super::worker::{EngineWorker, SpawnedWorker};
use super::{
    LoadSequence, LoadingObserver, ModelOperationFailure, ModelResidency, ModelResidencyDriver,
    PreparedResidency, ReleaseControl, ResidencyAcquisition, ResidencyClient, ResidencyGrant,
    ResidencyLease, ResidencyNotification, ResidencyWorker, ResolvedResidencyTarget,
};
use crate::assessment::assessor::ModelAssessor;
use crate::assessment::environment::AssessmentEnvironment;
use crate::assessment::measurement::{MeasurementStatus, StoredRecords};
use crate::configurations::{HeldConfiguration, ResolvedConfiguration, ResolvedConfigurations};
use crate::device_lock::{DeviceHold, DeviceLock, DeviceShare, IdleResident, ResidentRoom};
use crate::hardware::execution_backend;
use crate::memory_domains::instance_allocation;
use crate::worker_process::WorkerLauncher;

/// How long a released worker has to answer its shutdown (`Unloaded`) before it is killed.
pub(crate) const GRACEFUL_EXIT: std::time::Duration = std::time::Duration::from_secs(8);
/// The same pre-answer bound for an explicit stop, which must end active execution promptly.
const INTERRUPTED_ANSWER: std::time::Duration = std::time::Duration::from_millis(500);
/// How long a worker that has already answered `Unloaded` (so every durable effect is settled and
/// only OS process exit / kernel GPU BO teardown remains) has to exit before being force-killed.
/// Independent of `interrupted`, because a `SIGKILL` cannot accelerate kernel `exit_group` /
/// `amdgpu` BO release across large VRAM/GTT allocations.
const POST_ANSWER_EXIT: std::time::Duration = std::time::Duration::from_secs(15);
/// How long `release_worker_process` waits for the OS to reap a worker after sending a kill signal
/// (`SIGKILL`) before returning `worker_retirement_failed` (`ReleaseOperation::RetirementFailed`).
/// Prevents an unreapable process (e.g. macOS `?E` / `P_WEXIT` stuck in driver teardown) from
/// pinning residency in `Releasing` forever; if the OS reaps it later,
/// `reconcile_retirement_failure` self-heals to `Vacant`.
const POST_KILL_REAP: std::time::Duration = std::time::Duration::from_secs(10);
/// How long a load retries `InsufficientMemory` after a previous worker exited, giving the OS
/// (e.g. macOS's 1s `host_statistics64` cache window and IOGPU teardown) time to surface the
/// reclaimed memory before concluding the machine lacks room.
const POST_RELEASE_MEMORY_SETTLE: std::time::Duration = std::time::Duration::from_millis(1500);
/// Poll interval during [`POST_RELEASE_MEMORY_SETTLE`].
const POST_RELEASE_MEMORY_SETTLE_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// A ready instance's engine: its host chat semantics and its worker client. A lease hands it
/// out; the protocol layer binds requests to it. It holds its resolved configuration, so
/// host-only operations on the resident model find it in the shared cache however many other
/// models were resolved since.
#[derive(Clone)]
pub struct ResidentEngine {
    pub host: Arc<HostArtifacts>,
    pub client: EngineClient,
    pub context_window_tokens: u32,
    _configuration: Arc<HeldConfiguration>,
}

/// Everything a model load needs besides the model.
pub struct ResidencyEnvironment {
    pub models: Arc<ManagedModelStore>,
    pub model_variants: Arc<ModelDomainResolver>,
    pub configurations: Arc<ResolvedConfigurations>,
    /// The model assessor whose preparation and planner-bundle caches are
    /// released before a model load starts so `magnitude-main` does not hold
    /// stale planning graphs when the worker measures available RAM.
    pub assessor: Option<Arc<ModelAssessor>>,
    /// The service process's device catalog: previews read it.
    pub catalog: Arc<Devices>,
    /// How long a ready instance with no lease stays resident; `None` disables idle unloading.
    pub idle_timeout: Arc<std::sync::RwLock<Option<std::time::Duration>>>,
    pub launcher: WorkerLauncher,
    /// Shared by every load and optimization for its lifetime, against the measurement job.
    pub device: DeviceLock,
    /// Current status of the machine's background measurement job: loads and previews fail fast
    /// with `device_unavailable` when measurements are permanently unavailable.
    pub measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    /// Distinguishes this service run's instance identifiers.
    pub instance_id_namespace: String,
}

/// Settles a model's automatic-drafter enrichment in a measured assessment environment before
/// a cold load spawns its worker. Returns `true` when enrichment work ran (and cached
/// assessment preparations may have been populated), `false` when already current.
pub trait AutoDrafterSettler: Send + Sync {
    fn settle_auto_drafter<'a>(
        &'a self,
        model_id: &'a ModelId,
        environment: &'a Arc<AssessmentEnvironment>,
    ) -> BoxFuture<'a, Result<bool, InventoryError>>;
}

#[derive(Clone)]
struct EngineResidency {
    environment: Arc<ResidencyEnvironment>,
    client: ResidencyClient<ResidentEngine>,
    supervisor: MemorySupervisor,
    preparations: PreparationJobs,
    assessments: Arc<std::sync::OnceLock<Arc<dyn ModelAssessments>>>,
    drafter_settler: Arc<std::sync::OnceLock<Arc<dyn AutoDrafterSettler>>>,
    next_instance_id: Arc<AtomicU64>,
    /// Residency's share of the device while it has demand
    /// ([`ModelResidencyDriver::demand_ended`]): taken by the first load, held across each release
    /// and the next queued load, so the device is never free between them.
    demand: Arc<std::sync::Mutex<Option<Arc<DeviceShare>>>>,
    /// When the most recent worker process finished exiting, so an immediately following load
    /// allows the OS a brief settle window to surface the reclaimed memory.
    last_release: Arc<std::sync::Mutex<Option<tokio::time::Instant>>>,
}

/// Why an inference request's model could not be bound: either a rich user-facing `NotFound`
/// message (already formatted with loaded/available models) or an underlying inventory error.
#[derive(Debug)]
pub enum InferenceResolutionError {
    NotFound(String),
    Inventory(InventoryError),
}

impl From<InventoryError> for InferenceResolutionError {
    fn from(error: InventoryError) -> Self {
        Self::Inventory(error)
    }
}

/// Maximum available model IDs listed inline in a 404 message before summarizing the remainder.
const MAX_LISTED_MODELS_IN_ERROR: usize = 10;

fn is_explicit_magnitude_id(raw: &str) -> bool {
    raw.starts_with("hf:") || raw.starts_with("local:")
}

fn format_model_list(models: &[ModelId]) -> String {
    let shown = models
        .iter()
        .take(MAX_LISTED_MODELS_IN_ERROR)
        .map(ModelId::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    if models.len() > MAX_LISTED_MODELS_IN_ERROR {
        format!(
            "{shown}, and {} more (see GET /v1/models)",
            models.len() - MAX_LISTED_MODELS_IN_ERROR
        )
    } else {
        shown
    }
}

fn format_model_not_found(
    requested: Option<&str>,
    active: Option<&ModelId>,
    available: &[ModelId],
    explicit_not_installed: bool,
) -> String {
    if explicit_not_installed {
        let name = requested.unwrap_or_default();
        let mut parts = vec![format!("Model '{name}' is not installed.")];
        if let Some(loaded) = active {
            parts.push(format!("Currently loaded: {loaded}."));
        }
        if available.is_empty() {
            parts.push("No models are currently installed in Magnitude.".to_owned());
        } else {
            parts.push(format!("Available models: {}.", format_model_list(available)));
        }
        return parts.join(" ");
    }
    if available.is_empty() {
        return match requested {
            Some(name) => format!(
                "Model '{name}' not found: no models are loaded or available for inference. Download a model in Magnitude first."
            ),
            None => "No model specified and no models are loaded or available for inference. Download a model in Magnitude first.".to_owned(),
        };
    }
    let count = available.len();
    let list = format_model_list(available);
    match requested {
        Some(name) => format!(
            "Model '{name}' not found: no model is currently loaded, and {count} models are available ({list}). Load a model in Magnitude or specify one of these model IDs."
        ),
        None => format!(
            "No model specified and no model is currently loaded; {count} models are available ({list}). Load a model in Magnitude or specify one of these model IDs."
        ),
    }
}

/// The model instances this service holds: residency, load plans and host-only resolution.
#[derive(Clone)]
pub struct ModelInstances {
    environment: Arc<ResidencyEnvironment>,
    residency: ResidencyClient<ResidentEngine>,
    supervisor: MemorySupervisor,
    preparations: PreparationJobs,
    /// The assessment pool whose verdicts admit loads. It is built from these instances, so it
    /// is attached once both exist.
    assessments: Arc<std::sync::OnceLock<Arc<dyn ModelAssessments>>>,
    /// Settles measured automatic-drafter admission before a cold load imports weights.
    drafter_settler: Arc<std::sync::OnceLock<Arc<dyn AutoDrafterSettler>>>,
    actor_task: Arc<std::sync::Mutex<Option<magnitude_service_utils::owner::Owner>>>,
}

impl ModelInstances {
    /// Start the residency actor and the resident-worker supervisor.
    pub fn start(environment: ResidencyEnvironment) -> Self {
        Self::start_with_revision(environment, 0)
    }

    /// Start the residency actor with an initial snapshot revision so live runtime swaps keep
    /// snapshot revisions strictly monotonic for downstream observers.
    pub fn start_with_revision(environment: ResidencyEnvironment, initial_revision: u64) -> Self {
        let environment = Arc::new(environment);
        let (client, inbox) = ResidencyClient::channel();
        let supervisor = MemorySupervisor::new(client.notifier());
        let preparations = PreparationJobs::default();
        let assessments: Arc<std::sync::OnceLock<Arc<dyn ModelAssessments>>> = Arc::default();
        let drafter_settler: Arc<std::sync::OnceLock<Arc<dyn AutoDrafterSettler>>> = Arc::default();
        let driver = EngineResidency {
            environment: Arc::clone(&environment),
            client: client.clone(),
            supervisor: supervisor.clone(),
            preparations: preparations.clone(),
            assessments: Arc::clone(&assessments),
            drafter_settler: Arc::clone(&drafter_settler),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            demand: Arc::default(),
            last_release: Arc::default(),
        };
        let task = magnitude_service_utils::owner::spawn(
            "model residency",
            ModelResidency::new_with_revision(driver, initial_revision).run(inbox),
        );
        Self {
            environment,
            residency: client,
            supervisor,
            preparations,
            assessments,
            drafter_settler,
            actor_task: Arc::new(std::sync::Mutex::new(Some(task))),
        }
    }

    /// Gracefully stop any resident or loading worker and then stop the residency actor task.
    pub async fn shutdown(&self) {
        let _ = self.residency.shutdown().await;
        let task = self
            .actor_task
            .lock()
            .expect("residency actor lock poisoned")
            .take();
        if let Some(task) = task {
            task.abort();
            task.ended().await;
        }
    }

    /// Admit loads by `assessments`' verdicts from now on.
    pub fn attach_assessments(&self, assessments: Arc<dyn ModelAssessments>) {
        let _ = self.assessments.set(assessments);
    }

    /// Settle measured automatic-drafter admission through `settler` before cold loads import weights.
    pub fn attach_auto_drafter_settler(&self, settler: Arc<dyn AutoDrafterSettler>) {
        let _ = self.drafter_settler.set(settler);
    }

    /// The residency target serving `model_id`: its configuration at the context its assessment
    /// serves it at, so a change of that context is a different instance. A load the assessment
    /// says cannot fit or the engine cannot run is refused before the residency replaces anything.
    /// A model still being assessed waits for its verdict, since nothing else bounds the context
    /// it would serve. A model whose assessment failed, or a service without an assessment pool,
    /// serves the full context, guarded only by the engine's own resource plan.
    async fn serving_target(&self, model_id: &str) -> Result<ResolvedResidencyTarget, InventoryError> {
        let resolved = self
            .environment
            .model_variants
            .resolve_model_id(model_id)?;
        self.serving_target_for(resolved).await
    }

    async fn serving_target_for(
        &self,
        model_id: ModelId,
    ) -> Result<ResolvedResidencyTarget, InventoryError> {
        let (target, drafter_choice) = self.target_for(model_id.clone())?;
        // Hidden models are excluded from background assessments, so explicit loads by ID
        // resolve immediately (honoring any user-pinned fixed context) instead of waiting on
        // an assessment that will never arrive.
        if self
            .environment
            .model_variants
            .is_model_hidden(&target.model_id)
        {
            let context_choice = self
                .environment
                .model_variants
                .model_context_choice(&target.model_id);
            return Ok(hidden_serving_target(target, drafter_choice, context_choice));
        }
        let Some(assessments) = self.assessments.get() else {
            let context_choice = self
                .environment
                .model_variants
                .model_context_choice(&target.model_id);
            return Ok(hidden_serving_target(target, drafter_choice, context_choice));
        };
        let mut changes = assessments.watch();
        let deadline = tokio::time::Instant::now() + ASSESSMENT_WAIT;
        loop {
            let (current_target, current_drafter_choice) = self.target_for(model_id.clone())?;
            let expected_choice = self
                .environment
                .model_variants
                .model_context_choice(&current_target.model_id);
            let outcome = if assessments.is_revalidating(&current_target.model_id) {
                ServedProfile::Assessing
            } else {
                let snapshot = assessments.snapshot().await?;
                served_profile_for_bundle(
                    &snapshot,
                    &current_target.model_id,
                    &current_target.configuration.profile,
                    expected_choice,
                    Some(&current_target.configuration.bundle),
                )
            };
            match outcome {
                ServedProfile::Served(profile) => {
                    // Re-read the serving configuration after assessment settles so any
                    // automatic drafter shedding/restoration for `expected_choice` that landed
                    // while waiting is reflected in the loaded bundle.
                    let (fresh_target, fresh_drafter_choice) = self.target_for(model_id.clone())?;
                    if self
                        .environment
                        .model_variants
                        .model_context_choice(&fresh_target.model_id)
                        != expected_choice
                    {
                        continue;
                    }
                    return Ok(residency_target(
                        fresh_target.model_id,
                        ModelServingConfiguration {
                            profile,
                            ..fresh_target.configuration
                        },
                        fresh_drafter_choice,
                        expected_choice,
                    ));
                }
                ServedProfile::FallbackOnly {
                    refusal,
                    has_projector,
                    has_drafter,
                } => {
                    let (fresh_target, fresh_drafter_choice) = self.target_for(model_id.clone())?;
                    if self
                        .environment
                        .model_variants
                        .model_context_choice(&fresh_target.model_id)
                        != expected_choice
                    {
                        continue;
                    }
                    let can_shed_drafter = has_drafter
                        && fresh_drafter_choice == DrafterChoice::Auto
                        && matches!(
                            fresh_target.configuration.bundle,
                            ServableModelBundle::SpeculativeDecoding { .. }
                        );
                    let can_shed_projector =
                        has_projector || bundle_has_projector(&fresh_target.configuration.bundle);
                    if !can_shed_drafter && !can_shed_projector {
                        return Err(refusal);
                    }
                    let profile = match expected_choice {
                        ContextChoice::Auto => fresh_target.configuration.profile.clone(),
                        ContextChoice::Fixed { tokens } => ServingProfile {
                            context_length: tokens
                                .min(fresh_target.configuration.profile.context_length),
                        },
                    };
                    return Ok(residency_target(
                        fresh_target.model_id,
                        ModelServingConfiguration {
                            profile,
                            ..fresh_target.configuration
                        },
                        fresh_drafter_choice,
                        expected_choice,
                    ));
                }
                ServedProfile::Refused(refusal) => return Err(refusal),
                ServedProfile::Unassessed => {
                    return Ok(hidden_serving_target(
                        current_target,
                        current_drafter_choice,
                        expected_choice,
                    ));
                }
                ServedProfile::Assessing => {}
            }
            match tokio::time::timeout_at(deadline, changes.next()).await {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => {
                    return Err(InventoryError::NotReady(format!(
                        "{} is still being assessed for this computer",
                        current_target.model_id
                    )));
                }
            }
        }
    }

    /// Unload `model_id` immediately if it is resident and idle (no active leases or queued waiters).
    pub async fn release_idle_model(&self, model_id: ModelId) {
        let _ = self.residency.release_idle_model(model_id).await;
    }

    /// Recompute the active idle-unload deadline from the shared timeout without unloading.
    pub async fn refresh_idle_timeout(&self) -> Result<(), InventoryError> {
        self.residency.refresh_idle_timeout().await
    }

    /// Cancel any background kernel optimization jobs targeting `model_id`'s bundle (for example
    /// after its serving context changes).
    pub fn cancel_optimizations_for(&self, model_id: &ModelId) {
        if let Ok(configuration) = self
            .environment
            .model_variants
            .serving_configuration(model_id)
        {
            let bundle = servable_model_bundle_key_for_bundle(&configuration.bundle);
            self.preparations.cancel_bundle(&bundle);
        }
    }

    /// The residency loads `target` unless it is resident, and the load's Prepare searches what
    /// its bundle's catalog optimization would: the optimization leaves the device to it while
    /// the request lasts. Taken before the residency releases another model, whose release frees
    /// the device.
    fn requested(&self, target: &ResolvedResidencyTarget) -> optimization::LoadRequest {
        self.preparations.request(PreparationKey::new(
            servable_model_bundle_key_for_bundle(&target.configuration.bundle),
            target.configuration.profile.context_length,
        ))
    }

    /// A fresh memory observation from the resident worker, when one is resident.
    pub async fn resident_memory(&self) -> Result<Option<MemoryObservation>, RequestError> {
        self.supervisor.observe_resident().await
    }

    /// What loading `model_id` now would use: the engine's live preview on this service's catalog,
    /// applying the single-owner live-headroom adaptation policy when `Auto` choices can fit live
    /// RAM (#620).
    pub fn preview_load(&self, model_id: String) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>> {
        Box::pin(async move {
            if self.residency.active_model().await.ok().flatten().is_none()
                && let Some(assessor) = &self.environment.assessor
            {
                assessor.release_caches();
            }
            let target = self.serving_target(&model_id).await?;
            let drafter_choice = self
                .environment
                .model_variants
                .drafter_choice(&target.model_id)
                .unwrap_or(DrafterChoice::Auto);
            let context_choice = self
                .environment
                .model_variants
                .model_context_choice(&target.model_id);
            let resolved = Arc::new(
                self.environment
                    .configurations
                    .resolve(&target.configuration)
                    .await?,
            );
            let live = resolve_live_preview(
                &self.environment,
                &target.configuration,
                resolved,
                &drafter_choice,
                context_choice,
                None,
                false,
            )
            .await
            .map_err(|error| {
                InventoryError::from(preview_failure(error, &self.environment.measurement))
            })?;
            load_plan(&live.preview).map_err(InventoryError::from)
        })
    }

    /// Make `model_id` resident without leasing it.
    pub fn ensure_resident(&self, model_id: String) -> BoxFuture<'_, Result<ModelInstance, InventoryError>> {
        Box::pin(async move {
            let target = self.serving_target(&model_id).await?;
            let _request = self.requested(&target);
            match self
                .residency
                .acquire(target, ResidencyAcquisition::Warm)
                .await?
            {
                ResidencyGrant::Ready(instance) => Ok(instance),
                ResidencyGrant::Lease(_) => unreachable!("a warm acquisition is granted without a lease"),
            }
        })
    }

    /// Visible installed `Ready` models not explicitly refused by this machine's assessments.
    async fn servable_model_ids(&self) -> Result<Vec<ModelId>, InventoryError> {
        let local = self.environment.model_variants.local_models_snapshot()?;
        let assessment_snapshot = match self.assessments.get() {
            Some(assessments) => assessments.snapshot().await.ok(),
            None => None,
        };
        let mut servable = Vec::new();
        for model in local.models {
            if !matches!(model.state, LocalModelState::Ready { .. }) {
                continue;
            }
            if let Some(snapshot) = assessment_snapshot.as_ref() {
                if let Ok(configuration) = self
                    .environment
                    .model_variants
                    .serving_configuration(&model.model_id)
                {
                    let expected_choice = self
                        .environment
                        .model_variants
                        .model_context_choice(&model.model_id);
                    if matches!(
                        served_profile(
                            snapshot,
                            &model.model_id,
                            &configuration.profile,
                            expected_choice,
                        ),
                        ServedProfile::Refused(_)
                    ) {
                        continue;
                    }
                }
            }
            servable.push(model.model_id);
        }
        Ok(servable)
    }

    /// Resolve an inference protocol's `model` field using two-tier rules:
    /// 1. Explicit Magnitude references (`hf:`, `local:`, or known legacy catalog aliases)
    ///    resolve strictly and never silently substitute another model.
    /// 2. Omitted, empty, generic (`local-model`, `auto`, `default`, `local`), or third-party
    ///    harness model names resolve to the currently active (`Ready` / `Loading` / incoming)
    ///    model, or to the sole servable installed model when vacant.
    pub async fn resolve_inference_model(
        &self,
        requested: Option<&str>,
    ) -> Result<ModelId, InferenceResolutionError> {
        let requested = requested.map(str::trim).filter(|value| !value.is_empty());
        if let Some(raw) = requested {
            match self.environment.model_variants.resolve_model_id(raw) {
                Ok(model_id) => {
                    match self.environment.model_variants.serving_configuration(&model_id) {
                        Err(InventoryError::NotFound(_)) => {
                            let active = self.residency.active_model().await.ok().flatten();
                            let available = self.servable_model_ids().await.unwrap_or_default();
                            return Err(InferenceResolutionError::NotFound(
                                format_model_not_found(
                                    Some(raw),
                                    active.as_ref(),
                                    &available,
                                    true,
                                ),
                            ));
                        }
                        Ok(_) | Err(_) => return Ok(model_id),
                    }
                }
                Err(_) if is_explicit_magnitude_id(raw) => {
                    let active = self.residency.active_model().await.ok().flatten();
                    let available = self.servable_model_ids().await.unwrap_or_default();
                    return Err(InferenceResolutionError::NotFound(
                        format_model_not_found(Some(raw), active.as_ref(), &available, true),
                    ));
                }
                Err(_) => {}
            }
        }
        if let Some(active) = self.residency.active_model().await? {
            return Ok(active);
        }
        let available = self.servable_model_ids().await?;
        if available.len() == 1 {
            return Ok(available[0].clone());
        }
        Err(InferenceResolutionError::NotFound(format_model_not_found(
            requested,
            None,
            &available,
            false,
        )))
    }

    /// Lease a model for inference, resolving omitted/generic/third-party names when appropriate
    /// and loading the resolved model if needed.
    pub async fn acquire_for_inference(
        &self,
        requested: Option<&str>,
        progress: Option<LoadingObserver>,
    ) -> Result<(ModelId, ResidencyLease<ResidentEngine>), InferenceResolutionError> {
        let model_id = self.resolve_inference_model(requested).await?;
        let target = self.serving_target_for(model_id.clone()).await?;
        let _request = self.requested(&target);
        match self
            .residency
            .acquire(
                target,
                ResidencyAcquisition::Inference { progress },
            )
            .await?
        {
            ResidencyGrant::Lease(lease) => Ok((model_id, self.admitted(lease).await)),
            ResidencyGrant::Ready(_) => {
                unreachable!("an inference acquisition is granted with a lease")
            }
        }
    }

    /// Lease exactly the ready instance `instance_id`.
    pub async fn lease(
        &self,
        instance_id: ModelInstanceId,
    ) -> Result<ResidencyLease<ResidentEngine>, InventoryError> {
        let lease = self.residency.lease(instance_id).await?;
        Ok(self.admitted(lease).await)
    }

    /// `lease` once the measurement it preempted beside its idle model is gone
    /// ([`DeviceLock::admit_request`]): no request is served while one is timed.
    async fn admitted(&self, lease: ResidencyLease<ResidentEngine>) -> ResidencyLease<ResidentEngine> {
        self.environment.device.admit_request().await;
        lease
    }

    pub fn stop_instance(
        &self,
        instance_id: ModelInstanceId,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        Box::pin(self.residency.stop(instance_id))
    }

    pub fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>> {
        Box::pin(self.residency.snapshot())
    }

    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<ModelInstancesInvalidation> {
        self.residency.subscribe()
    }

    /// The model's host chat semantics for strict explicit-ID lookups (properties, template apply).
    pub async fn host(&self, model_id: &str) -> Result<Arc<HostArtifacts>, InventoryError> {
        let (target, _) = self.target(model_id)?;
        Ok(Arc::clone(
            &self
                .environment
                .configurations
                .resolve(&target.configuration)
                .await?
                .host,
        ))
    }

    /// The model's host chat semantics for inference protocol operations (`count_tokens`), using
    /// the same two-tier model resolution as generation without leasing or loading.
    pub async fn host_for_inference(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<HostArtifacts>, InferenceResolutionError> {
        let model_id = self.resolve_inference_model(requested).await?;
        let (target, _) = self.target_for(model_id)?;
        Ok(Arc::clone(
            &self
                .environment
                .configurations
                .resolve(&target.configuration)
                .await?
                .host,
        ))
    }

    fn target(
        &self,
        model_id: &str,
    ) -> Result<(ResolvedResidencyTarget, DrafterChoice), InventoryError> {
        let model_id = self
            .environment
            .model_variants
            .resolve_model_id(model_id)?;
        self.target_for(model_id)
    }

    fn target_for(
        &self,
        model_id: ModelId,
    ) -> Result<(ResolvedResidencyTarget, DrafterChoice), InventoryError> {
        let configuration = self.environment.model_variants.serving_configuration(&model_id)?;
        let drafter_choice = self.environment.model_variants.drafter_choice(&model_id)?;
        let context_choice = self
            .environment
            .model_variants
            .model_context_choice(&model_id);
        Ok((
            residency_target(model_id, configuration, drafter_choice.clone(), context_choice),
            drafter_choice,
        ))
    }
}

impl magnitude_service_api::ModelInstanceController for ModelInstances {
    fn preview_load(&self, model_id: String) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>> {
        ModelInstances::preview_load(self, model_id)
    }

    fn ensure_resident(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelInstance, InventoryError>> {
        ModelInstances::ensure_resident(self, model_id)
    }

    fn stop_instance(&self, instance_id: ModelInstanceId) -> BoxFuture<'_, Result<(), InventoryError>> {
        ModelInstances::stop_instance(self, instance_id)
    }

    fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>> {
        ModelInstances::instances(self)
    }

    /// The current revision, then every change.
    fn watch_instances(&self) -> BoxStream<'static, ModelInstancesInvalidation> {
        let changes = futures_util::stream::unfold(self.subscribe(), |mut receiver| async move {
            loop {
                match receiver.recv().await {
                    Ok(event) => return Some((event, receiver)),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        let residency = self.residency.clone();
        let current = futures_util::stream::once(async move { residency.snapshot().await })
            .filter_map(|snapshot| async move {
                snapshot.ok().map(|snapshot| ModelInstancesInvalidation {
                    revision: snapshot.revision,
                })
            });
        Box::pin(current.chain(changes))
    }
}

impl ModelOptimizer for ModelInstances {
    fn optimize_model(
        &self,
        model_id: ModelId,
        progress: Box<dyn Fn(ModelOptimizationProgress) + Send + Sync>,
    ) -> BoxFuture<'static, ()> {
        let environment = Arc::clone(&self.environment);
        let assessments = Arc::clone(&self.assessments);
        let preparations = self.preparations.clone();
        Box::pin(async move {
            optimization::optimize(
                &environment,
                &assessments,
                &preparations,
                &model_id,
                Arc::from(progress),
            )
            .await;
        })
    }
}

impl PackageRemover for ModelInstances {
    fn remove_packages(
        &self,
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
    ) -> BoxFuture<'_, Result<u64, InventoryError>> {
        let (models, residency, configurations) = (
            Arc::clone(&self.environment.models),
            self.residency.clone(),
            Arc::clone(&self.environment.configurations),
        );
        // On a task of its own: a removal runs to its end whatever its caller does.
        let removal = tokio::spawn(async move {
            let release_ids = package_ids.clone();
            let release = async move {
                residency.release_packages(release_ids.clone(), loaded).await?;
                configurations.evict_packages(&release_ids);
                Ok(())
            };
            models.remove_installed_packages(&package_ids, Box::pin(release)).await
        });
        Box::pin(async move {
            match removal.await {
                Ok(removed) => removed,
                Err(ended) => match ended.try_into_panic() {
                    Ok(panic) => std::panic::resume_unwind(panic),
                    Err(_) => Err(InventoryError::Internal("the removal's task was cancelled".to_owned())),
                },
            }
        })
    }
}

/// How long a load waits for its model's assessment, which reads only headers.
pub(super) const ASSESSMENT_WAIT: std::time::Duration = std::time::Duration::from_secs(600);

/// What the assessment of `model_id` at `profile`, its ceiling, says it serves.
pub(super) enum ServedProfile {
    /// It fits at this context (either at/above the 32K floor or at a verified tight-fit context).
    Served(ServingProfile),
    /// Static assessment returned `DoesNotFit`, but a bound projector or drafter was included so
    /// live preview/fallback may still rescue the load by shedding `Auto` drafter or `mmproj`.
    FallbackOnly {
        refusal: InventoryError,
        has_projector: bool,
        has_drafter: bool,
    },
    /// It fits at no context, or the engine cannot run it, with the engine's reasons.
    Refused(InventoryError),
    /// Its assessment is still to come.
    Assessing,
    /// Its assessments ended without a verdict for the profile: one failed.
    Unassessed,
}

fn assessment_drafter_matches(
    verdict: &magnitude_service_contracts::models::DrafterVerdict,
    bundle: &ServableModelBundle,
) -> bool {
    use magnitude_service_contracts::models::DrafterVerdict;
    match bundle {
        ServableModelBundle::Standalone { .. } => matches!(verdict, DrafterVerdict::None),
        ServableModelBundle::SpeculativeDecoding { method, .. } => match verdict {
            DrafterVerdict::Bound {
                method: assessed, ..
            } => assessed == method,
            DrafterVerdict::Rejected { .. } => true,
            DrafterVerdict::None => false,
        },
    }
}

pub(super) fn served_profile(
    snapshot: &ModelAssessmentsSnapshot,
    model_id: &ModelId,
    profile: &ServingProfile,
    expected_choice: ContextChoice,
) -> ServedProfile {
    served_profile_for_bundle(snapshot, model_id, profile, expected_choice, None)
}

pub(super) fn served_profile_for_bundle(
    snapshot: &ModelAssessmentsSnapshot,
    model_id: &ModelId,
    profile: &ServingProfile,
    expected_choice: ContextChoice,
    expected_bundle: Option<&ServableModelBundle>,
) -> ServedProfile {
    let entries = match &snapshot.models {
        ModelAssessmentDomainSnapshot::Available { entries, .. } => entries.as_slice(),
        ModelAssessmentDomainSnapshot::Pending { .. } => &[],
    }
    .iter()
    .filter(|entry| entry.subject.model_id() == model_id)
    .collect::<Vec<_>>();
    let stale_choice = entries.iter().any(|entry| match &entry.state {
        ModelAssessmentEntryState::Assessed { context_choice, .. } => {
            *context_choice != expected_choice
        }
        _ => false,
    });
    let mut stale_drafter = false;
    let assessed = entries
        .iter()
        .filter_map(|entry| match &entry.state {
            ModelAssessmentEntryState::Assessed {
                context_choice,
                profiles,
                ..
            } if *context_choice == expected_choice => Some(profiles),
            _ => None,
        })
        .flatten()
        .find_map(|assessment| match assessment {
            ModelAssessment::Fits {
                profile: assessed,
                served,
                drafter,
                ..
            } if assessed == profile => {
                if let Some(bundle) = expected_bundle
                    && !assessment_drafter_matches(drafter, bundle)
                {
                    stale_drafter = true;
                    return None;
                }
                Some(ServedProfile::Served(served.clone()))
            }
            ModelAssessment::DoesNotFit {
                profile: assessed,
                shortfall,
                deficit_bytes,
                projector,
                drafter,
                tight_fit_context,
                ..
            } if assessed == profile => {
                if let Some(bundle) = expected_bundle
                    && !assessment_drafter_matches(drafter, bundle)
                {
                    stale_drafter = true;
                    return None;
                }
                if expected_choice.is_auto()
                    && let Some(tight) = tight_fit_context
                {
                    return Some(ServedProfile::Served(ServingProfile {
                        context_length: tight.tokens,
                    }));
                }
                let has_projector = matches!(
                    projector,
                    magnitude_service_contracts::models::ProjectorVerdict::Bound
                );
                let has_drafter = matches!(
                    drafter,
                    magnitude_service_contracts::models::DrafterVerdict::Bound { .. }
                );
                let message = match expected_choice {
                    ContextChoice::Auto => format!(
                        "{model_id} needs {} more memory than this computer can provide, even for a {} context",
                        memory_size(*deficit_bytes),
                        context_size(shortfall.context_length)
                    ),
                    ContextChoice::Fixed { .. } => {
                        let base = format!(
                            "{model_id} needs {} more memory than this computer can provide for a {} context",
                            memory_size(*deficit_bytes),
                            context_size(shortfall.context_length)
                        );
                        match (tight_fit_context, has_drafter) {
                            (Some(tight), true) => format!(
                                "{base} (fits at {} or try disabling the drafter)",
                                context_size(tight.tokens)
                            ),
                            (Some(tight), false) => {
                                format!("{base} (fits at {})", context_size(tight.tokens))
                            }
                            (None, true) => format!(
                                "{base} — try reducing the context length or disabling the drafter"
                            ),
                            (None, false) => format!("{base} — try reducing the context length"),
                        }
                    }
                };
                let refusal = InventoryError::DoesNotFit(message);
                if has_projector || has_drafter {
                    Some(ServedProfile::FallbackOnly {
                        refusal,
                        has_projector,
                        has_drafter,
                    })
                } else {
                    Some(ServedProfile::Refused(refusal))
                }
            }
            ModelAssessment::Unsupported {
                profile: assessed, reasons, detail,
            } if assessed.as_ref().is_none_or(|assessed| assessed == profile) => Some(ServedProfile::Refused(InventoryError::ModelUnsupported {
                message: format!("Magnitude can't run {model_id}: {detail}"),
                reasons: reasons.clone(),
            })),
            _ => None,
        });
    // Without a verdict for the profile (and expected context choice / drafter), the load waits
    // while any of the model's assessments is still to come (none listed yet, one assessing, or
    // one still carrying a stale context choice or drafter verdict while revalidating); once all
    // have ended without one, it has none to wait for.
    match assessed {
        Some(served) => served,
        None if stale_choice
            || stale_drafter
            || entries.is_empty()
            || entries
                .iter()
                .any(|entry| matches!(entry.state, ModelAssessmentEntryState::Assessing)) =>
        {
            ServedProfile::Assessing
        }
        None => ServedProfile::Unassessed,
    }
}

/// A context as people name it: 32K for 32,768 tokens.
fn context_size(tokens: u32) -> String {
    if tokens >= 1024 && tokens % 1024 == 0 {
        format!("{}K", tokens / 1024)
    } else {
        format!("{tokens}-token")
    }
}

/// `bytes` as the clients show a shortfall: binary units from MB, one decimal, rounded up.
fn memory_size(bytes: u64) -> String {
    const MEBIBYTE: f64 = 1024.0 * 1024.0;
    let tenths = |amount: f64| (amount * 10.0).ceil() / 10.0;
    let megabytes = tenths(bytes as f64 / MEBIBYTE);
    if megabytes < 1024.0 {
        format!("{megabytes:.1} MB")
    } else {
        format!("{:.1} GB", tenths(bytes as f64 / (MEBIBYTE * 1024.0)))
    }
}

/// Instance equality: the serving configuration fingerprint (bundle identity and serving
/// profile), plus a compatibility key over ONLY the user-pinned serving axes when either
/// `drafter_choice` is [`DrafterChoice::Auto`] or `context_choice` is [`ContextChoice::Auto`],
/// so automatic drafter flips and live-headroom `Auto` step-downs reuse the ready instance
/// across turns while explicit user changes trigger immediate replacement (#620).
fn hidden_serving_target(
    target: ResolvedResidencyTarget,
    drafter_choice: DrafterChoice,
    context_choice: ContextChoice,
) -> ResolvedResidencyTarget {
    match context_choice {
        ContextChoice::Auto => target,
        ContextChoice::Fixed { tokens } => {
            let profile = ServingProfile {
                context_length: tokens.min(target.configuration.profile.context_length),
            };
            residency_target(
                target.model_id,
                ModelServingConfiguration {
                    profile,
                    ..target.configuration
                },
                drafter_choice,
                context_choice,
            )
        }
    }
}

fn residency_target(
    model_id: ModelId,
    configuration: ModelServingConfiguration,
    drafter_choice: DrafterChoice,
    context_choice: ContextChoice,
) -> ResolvedResidencyTarget {
    let configuration_key = serving_configuration_fingerprint(
        &servable_model_bundle_key_for_bundle(&configuration.bundle),
        &configuration.profile,
    );
    let auto_drafter = drafter_choice == DrafterChoice::Auto;
    let auto_context = context_choice.is_auto();
    let stable_auto_key = (auto_drafter || auto_context).then(|| {
        let bundle_key = if auto_drafter {
            let target_package = match &configuration.bundle {
                ServableModelBundle::Standalone { package }
                | ServableModelBundle::SpeculativeDecoding { target: package, .. } => {
                    package.clone()
                }
            };
            servable_model_bundle_key_for_bundle(&ServableModelBundle::Standalone {
                package: target_package,
            })
        } else {
            servable_model_bundle_key_for_bundle(&configuration.bundle)
        };
        // When context is Auto, exclude the resolved context length from the
        // compatibility key so live headroom step-downs and background
        // assessment refinishes reuse the ready instance instead of triggering
        // a spurious Replacement reload. Explicit Fixed context keeps the
        // exact context length in the key so user context changes still
        // replace immediately.
        let pinned_profile = if auto_context {
            ServingProfile { context_length: 0 }
        } else {
            configuration.profile.clone()
        };
        let base = serving_configuration_fingerprint(&bundle_key, &pinned_profile);
        let drafter_tag = if auto_drafter { "da" } else { "de" };
        let context_tag = if auto_context { "ca" } else { "ce" };
        format!("{drafter_tag}:{context_tag}:{base}")
    });
    ResolvedResidencyTarget {
        model_id,
        configuration,
        configuration_key,
        stable_auto_key,
    }
}

fn bundle_has_projector(bundle: &ServableModelBundle) -> bool {
    let target = match bundle {
        ServableModelBundle::Standalone { package }
        | ServableModelBundle::SpeculativeDecoding { target: package, .. } => package,
    };
    target.files.iter().any(|file| {
        file.role == magnitude_service_contracts::models::ModelFileRole::Projector
    })
}

fn bundle_without_projector(bundle: &ServableModelBundle) -> ServableModelBundle {
    let strip = |package: &magnitude_service_contracts::models::ModelPackage| {
        let mut stripped = package.clone();
        stripped.files.retain(|file| {
            file.role != magnitude_service_contracts::models::ModelFileRole::Projector
        });
        stripped.relationships.retain(|rel| {
            !matches!(
                rel,
                magnitude_service_contracts::models::ModelFileRelationship::ProjectorFor { .. }
            )
        });
        stripped
    };
    match bundle {
        ServableModelBundle::Standalone { package } => ServableModelBundle::Standalone {
            package: strip(package),
        },
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
        } => ServableModelBundle::SpeculativeDecoding {
            target: strip(target),
            draft_source: draft_source.clone(),
            method: method.clone(),
        },
    }
}

/// Ordered fallback configurations when `initial` fails live preview/load with
/// `InsufficientMemory`, matching static assessment's single-owner policy (#620):
/// 1. Preserve the current bundle (including an `Auto` drafter like `DFlash2` for 2–3× decode
///    speedup) while stepping down `Auto` context rungs strictly below `initial` down to `32K`.
/// 2. Only if `drafter_choice == DrafterChoice::Auto` and the current bundle is
///    `SpeculativeDecoding`, shed the automatic drafter to `Standalone` across `>= 32K` rungs
///    (or only the pinned rung for `Fixed`).
/// 3. For `ContextChoice::Auto`, append tight-fit `< 32K` rungs (`24K -> 16K -> 12K -> 8K -> 4K`)
///    after `>= 32K` tiers so `>= 32K` is always preferred whenever it fits.
/// 4. Only if the initial bundle carried a vision projector (`mmproj`), append a text-only
///    (`ProjectorSelection::Disabled`) rescue tail at the very end so a model whose `mmproj`
///    alone pushes it over memory still loads for text inference.
/// 5. Never degrade user-pinned `ContextChoice::Fixed` or shed user-pinned
///    `DrafterChoice::Reference`.
fn live_fallback_configurations(
    initial: &ModelServingConfiguration,
    drafter_choice: &DrafterChoice,
    context_choice: ContextChoice,
) -> Vec<ModelServingConfiguration> {
    let initial_ctx = initial.profile.context_length;
    let all_rungs = magnitude_engine::assessment::context_rungs(initial_ctx);
    let floor_rungs = magnitude_engine::assessment::served_contexts(initial_ctx);
    let tight_rungs: Vec<u32> = all_rungs
        .iter()
        .copied()
        .filter(|&tokens| tokens < magnitude_engine::assessment::SERVED_CONTEXT_FLOOR)
        .collect();
    let shed_auto_drafter = *drafter_choice == DrafterChoice::Auto
        && matches!(initial.bundle, ServableModelBundle::SpeculativeDecoding { .. });
    let post_drafter_bundle = match &initial.bundle {
        ServableModelBundle::SpeculativeDecoding { target, .. } if shed_auto_drafter => {
            ServableModelBundle::Standalone {
                package: target.clone(),
            }
        }
        _ => initial.bundle.clone(),
    };

    let mut candidates = Vec::new();
    let mut push_rung = |bundle: &ServableModelBundle, tokens: u32| {
        let candidate = ModelServingConfiguration {
            bundle: bundle.clone(),
            profile: ServingProfile {
                context_length: tokens,
            },
        };
        if candidate != *initial && !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    };

    // 1. Preserve current bundle across >= 32K tiers strictly below initial_ctx.
    if context_choice.is_auto() {
        for &tokens in &floor_rungs {
            if tokens < initial_ctx {
                push_rung(&initial.bundle, tokens);
            }
        }
    }

    // 2. Shed Auto drafter to Standalone across >= 32K tiers (or pinned Fixed context).
    if shed_auto_drafter {
        match context_choice {
            ContextChoice::Auto => {
                for &tokens in &floor_rungs {
                    push_rung(&post_drafter_bundle, tokens);
                }
            }
            ContextChoice::Fixed { tokens } => {
                push_rung(&post_drafter_bundle, tokens);
            }
        }
    }

    // 3. Tight-fit < 32K tiers (24K -> 16K -> 12K -> 8K -> 4K) for Auto context.
    if context_choice.is_auto() {
        for &tokens in &tight_rungs {
            push_rung(&post_drafter_bundle, tokens);
        }
    }

    // 4. Text-only (ProjectorSelection::Disabled) rescue tail when initial bundle has mmproj.
    if bundle_has_projector(&initial.bundle) {
        let text_only = bundle_without_projector(&post_drafter_bundle);
        match context_choice {
            ContextChoice::Auto => {
                for &tokens in &all_rungs {
                    push_rung(&text_only, tokens);
                }
            }
            ContextChoice::Fixed { tokens } => {
                push_rung(&text_only, tokens);
            }
        }
    }

    candidates
}

#[derive(Clone)]
struct LivePreviewResolution {
    configuration: ModelServingConfiguration,
    resolved: Arc<HeldConfiguration>,
    preview: LoadPreview,
    adapted: bool,
}

async fn preview_streamed_only(
    catalog: &Arc<Devices>,
    resolved: &Arc<ResolvedConfiguration>,
) -> Result<LoadPreview, PreviewError> {
    let catalog = Arc::clone(catalog);
    let manifest = resolved
        .manifest
        .clone()
        .with_plan_form(magnitude_executor::PlanForm::Streamed);
    magnitude_service_utils::blocking::run(move || manifest.preview(&catalog)).await
}

enum InitialPreviewAttempt {
    Ready(LoadPreview),
    Fallback(PreviewError),
}

async fn preview_with_optional_streamed(
    catalog: &Arc<Devices>,
    resolved: &Arc<ResolvedConfiguration>,
    force_streamed: bool,
) -> Result<InitialPreviewAttempt, PreviewError> {
    let preview = match preview(catalog, resolved).await {
        Ok(preview) => preview,
        Err(error @ PreviewError::InsufficientMemory { .. }) => {
            return Ok(InitialPreviewAttempt::Fallback(error));
        }
        Err(error) => return Err(error),
    };
    if force_streamed && preview.form == magnitude_executor::PlanForm::Whole {
        return match preview_streamed_only(catalog, resolved).await {
            Ok(streamed) => Ok(InitialPreviewAttempt::Ready(streamed)),
            // Dense models cannot stream (`PlanError::Unstreamed` -> `PreviewError::Unsupported`):
            // treat cleanly as "no streamed form available" so callers proceed down the fallback
            // ladder instead of aborting recovery.
            Err(error @ (PreviewError::InsufficientMemory { .. } | PreviewError::Unsupported(_))) => {
                Ok(InitialPreviewAttempt::Fallback(error))
            }
            Err(error) => Err(error),
        };
    }
    Ok(InitialPreviewAttempt::Ready(preview))
}

/// Search `live_fallback_configurations(initial_configuration, drafter_choice, context_choice)`
/// starting at `skip_prefix` and return the first candidate that fits live memory headroom, or
/// `Ok(None)` if no remaining fallback fits (#620).
async fn first_live_fallback(
    environment: &ResidencyEnvironment,
    initial_configuration: &ModelServingConfiguration,
    drafter_choice: &DrafterChoice,
    context_choice: ContextChoice,
    skip_prefix: usize,
) -> Result<Option<LivePreviewResolution>, PreviewError> {
    let candidates =
        live_fallback_configurations(initial_configuration, drafter_choice, context_choice);
    for candidate in candidates.into_iter().skip(skip_prefix) {
        let Ok(candidate_resolved) = environment.configurations.resolve(&candidate).await else {
            continue;
        };
        seismic::reset_host_sample_history();
        match preview(&environment.catalog, &candidate_resolved.configuration).await {
            Ok(preview) => {
                let drafter_shed = matches!(
                    (&initial_configuration.bundle, &candidate.bundle),
                    (
                        ServableModelBundle::SpeculativeDecoding { .. },
                        ServableModelBundle::Standalone { .. }
                    )
                );
                let projector_shed = bundle_has_projector(&initial_configuration.bundle)
                    && !bundle_has_projector(&candidate.bundle);
                tracing::info!(
                    from_context = initial_configuration.profile.context_length,
                    to_context = candidate.profile.context_length,
                    drafter_shed,
                    projector_shed,
                    required_bytes = preview.required_bytes,
                    form = ?preview.form,
                    "adapted Auto serving target to fit live memory headroom"
                );
                return Ok(Some(LivePreviewResolution {
                    configuration: candidate,
                    resolved: Arc::new(candidate_resolved),
                    preview,
                    adapted: true,
                }));
            }
            Err(PreviewError::InsufficientMemory { .. }) => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

/// Single-owner live preview resolver shared by `preview_load`, cold-load pre-flight,
/// measured auto-drafter refresh, and mid-load `InsufficientMemory` recovery (#620).
async fn resolve_live_preview(
    environment: &ResidencyEnvironment,
    initial_configuration: &ModelServingConfiguration,
    initial_resolved: Arc<HeldConfiguration>,
    drafter_choice: &DrafterChoice,
    context_choice: ContextChoice,
    last_release: Option<tokio::time::Instant>,
    force_streamed_initial: bool,
) -> Result<LivePreviewResolution, PreviewError> {
    let first_attempt = preview_with_settle(last_release, || {
        seismic::reset_host_sample_history();
        preview_with_optional_streamed(
            &environment.catalog,
            &initial_resolved.configuration,
            force_streamed_initial,
        )
    })
    .await?;
    let first_error = match first_attempt {
        InitialPreviewAttempt::Ready(preview) => {
            return Ok(LivePreviewResolution {
                configuration: initial_configuration.clone(),
                resolved: initial_resolved,
                preview,
                adapted: force_streamed_initial,
            });
        }
        InitialPreviewAttempt::Fallback(error) => error,
    };

    if let Some(fallback) = first_live_fallback(
        environment,
        initial_configuration,
        drafter_choice,
        context_choice,
        0,
    )
    .await?
    {
        return Ok(fallback);
    }

    Err(first_error)
}

pub(super) async fn preview(
    catalog: &Arc<Devices>,
    resolved: &Arc<ResolvedConfiguration>,
) -> Result<LoadPreview, PreviewError> {
    let catalog = Arc::clone(catalog);
    let resolved = Arc::clone(resolved);
    magnitude_service_utils::blocking::run(move || resolved.manifest.preview(&catalog)).await
}

/// When the background measurement job has marked the machine's measurements permanently
/// unavailable (for example, the device could not be opened), return the corresponding
/// `device_unavailable` failure instead of reporting `prices_pending`.
fn unavailable_measurement<S: StoredRecords>(
    measurement: &tokio::sync::watch::Receiver<MeasurementStatus<S>>,
) -> Option<ModelOperationFailure> {
    measurement
        .borrow()
        .unavailable_reason()
        .map(|reason| ModelOperationFailure::new("device_unavailable", reason.to_owned(), false))
}

/// Ask the measurement job for pending figures via `defer` and wait for the next measurement job
/// release, holding nothing of the device. Subscribes to `device.releases()` before `defer` so a
/// job release that finishes during `defer` is never missed. Returns [`SettleProgress::Progressed`]
/// when the released job stored new measurements without failing, and [`SettleProgress::Unchanged`]
/// otherwise. Fails fast with `device_unavailable` if `measurement` is already or becomes
/// permanently unavailable.
pub(super) async fn settle_prices<S: StoredRecords>(
    device: &DeviceLock,
    measurement: &tokio::sync::watch::Receiver<MeasurementStatus<S>>,
    defer: impl std::future::Future<Output = Result<(), ModelOperationFailure>>,
) -> Result<SettleProgress, ModelOperationFailure> {
    if let Some(failure) = unavailable_measurement(measurement) {
        return Err(failure);
    }
    let mut releases = device.releases();
    let mut status = measurement.clone();
    defer.await?;
    device.requested();
    let unavailable = async {
        loop {
            if let Some(failure) = unavailable_measurement(&status) {
                return failure;
            }
            if status.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    };
    let progressed = tokio::select! {
        progressed = releases.released() => progressed,
        failure = unavailable => return Err(failure),
    };
    if let Some(failure) = unavailable_measurement(measurement) {
        return Err(failure);
    }
    Ok(match progressed {
        true => SettleProgress::Progressed,
        false => SettleProgress::Unchanged,
    })
}

/// Ask the measurement job for the standing figures `resolved`'s plan is priced on.
pub(super) async fn request_prices(
    catalog: &Arc<Devices>,
    resolved: &Arc<ResolvedConfiguration>,
) -> Result<(), ModelOperationFailure> {
    let (catalog, resolved) = (Arc::clone(catalog), Arc::clone(resolved));
    magnitude_service_utils::blocking::run(move || resolved.manifest.request_prices(&catalog))
        .await
        .map_err(|reason| ModelOperationFailure::new("measurement_request_failed", reason, true))
}

pub(super) fn load_plan(preview: &LoadPreview) -> Result<ModelLoadPlan, ModelOperationFailure> {
    let device = load_device(preview.device, preview.backend);
    let devices = if preview.devices.is_empty() {
        vec![device.clone()]
    } else {
        preview
            .devices
            .iter()
            .map(|&sel| load_device(sel, preview.backend))
            .collect()
    };
    Ok(ModelLoadPlan {
        context_window_tokens: context_window_tokens(preview.context_tokens)?,
        required_memory_bytes: preview.required_bytes,
        device,
        devices,
    })
}

/// An engine executor as the instance state names it.
fn load_device(device: ExecutorSelector, backend: BackendName) -> ModelLoadDevice {
    ModelLoadDevice {
        id: HardwareDeviceId::new(device.to_string()),
        backend: execution_backend(backend),
    }
}

fn context_window_tokens(tokens: u64) -> Result<u32, ModelOperationFailure> {
    u32::try_from(tokens).map_err(|_| {
        ModelOperationFailure::new(
            "unsupported_model",
            format!("the served context of {tokens} tokens exceeds the public context range"),
            false,
        )
    })
}

fn preview_failure<S: StoredRecords>(
    error: PreviewError,
    measurement: &tokio::sync::watch::Receiver<MeasurementStatus<S>>,
) -> ModelOperationFailure {
    let (code, retryable) = match &error {
        PreviewError::Unsupported(_) => ("unsupported_model", false),
        PreviewError::Device(_) => ("device_unavailable", true),
        PreviewError::MemoryObservationUnavailable { .. } => ("memory_observation_unavailable", true),
        PreviewError::InsufficientMemory { store, memory } => {
            return ModelOperationFailure::MemoryShortage {
                shortage: MemoryShortage::Blocked {
                    required_bytes: memory.required,
                    available_bytes: memory.available,
                    domain: Some(super::memory_shortage_domain(store)),
                },
                store: store.clone(),
            };
        }
        PreviewError::WeightBound(bound) => return ModelOperationFailure::WeightBound(*bound),
        PreviewError::PricesPending { .. } => {
            if let Some(failure) = unavailable_measurement(measurement) {
                return failure;
            }
            ("prices_pending", true)
        }
        PreviewError::PricesUnavailable { .. } => ("device_unavailable", false),
        PreviewError::Internal { .. } => ("load_preview_failed", false),
    };
    ModelOperationFailure::new(code, error.to_string(), retryable)
}

/// A worker's load failure. A memory refusal is a shortage: blocked by the bytes the engine's
/// claim found available above the domain's reserve.
fn load_failure<S: StoredRecords>(
    error: LoadError,
    worker: Option<&EngineWorker>,
    measurement: &tokio::sync::watch::Receiver<MeasurementStatus<S>>,
) -> ModelOperationFailure {
    let retryable = error.retryable();
    let code = match &error {
        LoadError::InsufficientMemory { store, memory, .. } => {
            return ModelOperationFailure::MemoryShortage {
                shortage: MemoryShortage::Blocked {
                    required_bytes: memory.required,
                    available_bytes: memory.available,
                    domain: Some(super::memory_shortage_domain(store)),
                },
                store: store.clone(),
            };
        }
        LoadError::WeightBound(bound) => return ModelOperationFailure::WeightBound(*bound),
        LoadError::Artifact(_) => "invalid_model_package",
        LoadError::Unsupported(_) => "unsupported_model",
        LoadError::Device(_) => "device_unavailable",
        LoadError::MemoryObservationUnavailable { .. } => "memory_observation_unavailable",
        LoadError::DeviceLost { .. } => super::DEVICE_LOST_FAILURE_CODE,
        LoadError::WorkerLost { .. } => "worker_exited",
        LoadError::Configuration { .. } => "invalid_model_configuration",
        LoadError::PricesPending { .. } => {
            if let Some(failure) = unavailable_measurement(measurement) {
                return failure;
            }
            "prices_pending"
        }
        LoadError::PricesUnavailable { .. } => "device_unavailable",
        LoadError::Internal { .. } => "model_load_failed",
    };
    let message = match (&error, worker) {
        (LoadError::WorkerLost { .. }, Some(worker)) => {
            super::ResidencyWorker::loss(worker, &error)
        }
        _ => error.to_string(),
    };
    ModelOperationFailure::new(code, message, retryable)
}

/// The share of a load's fraction that cold kernel compilation fills before tuning search.
const COMPILING_SHARE: f32 = 0.25;
/// The share of a load's fraction that a Prepare worker's compiling + tuning fills when the
/// load needed one; the Load worker's weight import fills the rest, or all of a load that
/// needed none.
const TUNING_SHARE: f32 = 0.5;
/// The least fraction a stage reports again after, so a load publishes a bounded number of
/// snapshots however many weights it imports.
const REPORT_STEP: f32 = 0.005;

/// A load's stage and fraction from the progress of its workers in turn (the Load; or, with
/// tuning records missing, a Load that ends unprepared, the Prepare and the Load), by measured
/// work. Monotonic.
#[derive(Default)]
struct LoadProgression {
    compiled: bool,
    tuned: bool,
    reported: Option<(ModelLoadStage, f32)>,
    details: Option<ModelLoadDetails>,
}

impl LoadProgression {
    /// The stage and fraction `progress` advances the load to, or `None` when it is too little
    /// to report.
    fn advance(&mut self, progress: LoadProgress) -> Option<(ModelLoadStage, f32, Option<ModelLoadDetails>)> {
        let previous = self.reported.map_or(0.0, |(_, fraction)| fraction);
        let mut details = None;
        let (stage, fraction) = match progress {
            // The second Load worker starts after the Prepare worker finished compiling/tuning:
            // transition immediately into `initializing` rather than staying on `optimizing` or
            // returning to `preparing`.
            LoadProgress::Preparing if self.tuned || self.compiled => {
                (ModelLoadStage::Initializing, previous)
            }
            // If an earlier probe already moved past `preparing` before triggering Prepare,
            // do not bounce backward to `preparing`.
            LoadProgress::Preparing
                if self
                    .reported
                    .is_some_and(|(reported, _)| reported != ModelLoadStage::Preparing) =>
            {
                return None;
            }
            LoadProgress::Preparing => (ModelLoadStage::Preparing, 0.0),
            LoadProgress::Compiling { completed, total } => {
                self.compiled = true;
                details = Some(ModelLoadDetails::Compiling {
                    compiled_programs: completed,
                    total_programs: total,
                });
                (ModelLoadStage::Compiling, COMPILING_SHARE * ratio(completed, total))
            }
            LoadProgress::Tuning { completed, total, work, measured_configurations, formed_programs } => {
                self.tuned = true;
                details = Some(ModelLoadDetails::Tuning {
                    elapsed_ms: completed,
                    budget_ms: total,
                    work: work.map(|work| KernelTuningWork {
                        entry: work.entry,
                        operation: match work.operation {
                            TuningOperation::Discovery => KernelTuningOperation::Discovery,
                            TuningOperation::Form => KernelTuningOperation::Form,
                            TuningOperation::Measure => KernelTuningOperation::Measure,
                            TuningOperation::Promote => KernelTuningOperation::Promote,
                            TuningOperation::Confirm => KernelTuningOperation::Confirm,
                        },
                    }),
                    measured_configurations,
                    formed_programs,
                });
                let start = if self.compiled { COMPILING_SHARE } else { 0.0 };
                (
                    ModelLoadStage::Optimizing,
                    start + (TUNING_SHARE - start) * ratio(completed, total),
                )
            }
            LoadProgress::Initializing => (ModelLoadStage::Initializing, previous),
            LoadProgress::ImportingWeights {
                completed_bytes,
                total_bytes,
            } => {
                details = Some(ModelLoadDetails::Weights { completed_bytes, total_bytes });
                let start = if self.tuned || self.compiled { TUNING_SHARE } else { 0.0 };
                (
                    ModelLoadStage::LoadingWeights,
                    start + (1.0 - start) * ratio(completed_bytes, total_bytes),
                )
            }
            LoadProgress::Finalizing => (ModelLoadStage::Finalizing, previous),
        };
        let fraction = fraction.max(previous);
        // Do not throttle away a selected operation or a fresh count snapshot.
        let changed_work = match (&self.details, &details) {
            (
                Some(ModelLoadDetails::Compiling { compiled_programs: ac, total_programs: at }),
                Some(ModelLoadDetails::Compiling { compiled_programs: bc, total_programs: bt }),
            ) => ac != bc || at != bt,
            (Some(ModelLoadDetails::Tuning { work: a, measured_configurations: am, formed_programs: ap, .. }),
             Some(ModelLoadDetails::Tuning { work: b, measured_configurations: bm, formed_programs: bp, .. })) =>
                a != b || am != bm || ap != bp,
            _ => false,
        };
        let reported = !changed_work && self.reported.is_some_and(|(reported, _)| reported == stage)
            && fraction < 1.0
            && fraction - previous < REPORT_STEP;
        if reported {
            return None;
        }
        self.reported = Some((stage, fraction));
        self.details = details.clone();
        Some((stage, fraction, details))
    }
}

/// `completed` of `total`, in `[0, 1]`; nothing to do is complete.
fn ratio(completed: u64, total: u64) -> f32 {
    if total == 0 {
        return 1.0;
    }
    (completed as f64 / total as f64).min(1.0) as f32
}

async fn preview_with_settle<T, F, Fut>(
    last_release: Option<tokio::time::Instant>,
    mut run_preview: F,
) -> Result<T, PreviewError>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, PreviewError>>,
{
    let settle_until = last_release.map(|released| released + POST_RELEASE_MEMORY_SETTLE);
    loop {
        match run_preview().await {
            Ok(plan) => return Ok(plan),
            Err(error @ PreviewError::InsufficientMemory { .. }) => {
                let Some(deadline) = settle_until else {
                    return Err(error);
                };
                let now = tokio::time::Instant::now();
                if now >= deadline {
                    return Err(error);
                }
                tokio::time::sleep((deadline - now).min(POST_RELEASE_MEMORY_SETTLE_POLL)).await;
            }
            Err(error) => return Err(error),
        }
    }
}

async fn release_worker_process(
    worker: &dyn ResidencyWorker,
    interrupt_immediately: bool,
    interruption: &mut tokio::sync::watch::Receiver<bool>,
) -> Result<(), ModelOperationFailure> {
    // If the worker process has already exited (e.g. crash, SIGKILL, SIGABRT),
    // skip sending `Shutdown` over the dead pipe and retire immediately.
    if let Ok(Some(_)) = worker.try_wait() {
        return Ok(());
    }
    // If the worker already answered `Unloaded` (e.g. a self-unload on memory pressure or device
    // loss), skip sending a redundant `Shutdown` over the already-closed session and enter the
    // post-answer exit phase directly. If its IPC connection is already closed without answering
    // `Unloaded` (`WorkerLost`), it can never receive or answer `Shutdown`, so terminate it
    // immediately rather than waiting `INTERRUPTED_ANSWER`. Otherwise ask it to shut down first
    // so it ends its open requests with `ModelUnloaded { Shutdown }` (`model_instance_stopped`).
    let mut answered = worker.answered_shutdown();
    let mut killed = false;
    let mut lost = !answered && worker.connection_closed();
    if !answered && !lost {
        worker.shutdown();
        // If sending `Shutdown` itself observed a broken pipe, skip the pre-answer wait.
        answered = worker.answered_shutdown();
        lost = !answered && worker.connection_closed();
    }
    if lost {
        if let Err(error) = worker.terminate("worker_lost", "inference worker connection closed") {
            return Err(ModelOperationFailure::new(
                "worker_retirement_failed",
                format!("the inference worker could not be killed: {error}"),
                true,
            ));
        }
        killed = true;
    }
    let mut watch_interruption = !answered && !killed && !interrupt_immediately;
    let mut deadline = tokio::time::Instant::now()
        + if killed {
            POST_KILL_REAP
        } else if answered {
            POST_ANSWER_EXIT
        } else if interrupt_immediately {
            INTERRUPTED_ANSWER
        } else {
            GRACEFUL_EXIT
        };
    loop {
        match worker.try_wait() {
            Ok(Some(_)) => return Ok(()),
            Ok(None) => {
                if !answered && worker.answered_shutdown() {
                    answered = true;
                    watch_interruption = false;
                    // Once the worker answers `Unloaded`, all durable effects are settled and only
                    // OS process exit / driver BO release remains. Bound it by `POST_ANSWER_EXIT`
                    // regardless of `interrupted` so a genuinely wedged worker still gets
                    // force-killed without falsely killing slow kernel VRAM/GTT teardown.
                    deadline = tokio::time::Instant::now() + POST_ANSWER_EXIT;
                }
                if !answered && !killed && worker.connection_closed() {
                    match worker.terminate("worker_lost", "inference worker connection closed") {
                        Ok(()) => {
                            killed = true;
                            watch_interruption = false;
                            deadline = tokio::time::Instant::now() + POST_KILL_REAP;
                        }
                        Err(error) => {
                            return Err(ModelOperationFailure::new(
                                "worker_retirement_failed",
                                format!("the inference worker could not be killed: {error}"),
                                true,
                            ));
                        }
                    }
                }
                if tokio::time::Instant::now() < deadline {
                    tokio::select! {
                        biased;
                        changed = interruption.changed(), if watch_interruption => {
                            match changed {
                                Ok(()) if *interruption.borrow() => {
                                    watch_interruption = false;
                                    deadline = deadline.min(
                                        tokio::time::Instant::now() + INTERRUPTED_ANSWER,
                                    );
                                }
                                Ok(()) => {}
                                Err(_) => watch_interruption = false,
                            }
                        }
                        () = tokio::time::sleep(std::time::Duration::from_millis(10)) => {}
                    }
                } else if killed {
                    let detail = worker
                        .process_exiting_reason()
                        .unwrap_or_else(|| "the OS has not reaped the process".to_owned());
                    tracing::error!(
                        worker.pid = worker.pid(),
                        reap_timeout_s = POST_KILL_REAP.as_secs(),
                        %detail,
                        "inference worker remained unreaped after kill; reporting retirement failure"
                    );
                    return Err(ModelOperationFailure::new(
                        "worker_retirement_failed",
                        format!(
                            "the inference worker could not be reaped within {}s after kill ({detail})",
                            POST_KILL_REAP.as_secs(),
                        ),
                        true,
                    ));
                } else {
                    let reason = if answered {
                        "inference worker did not exit after answering its shutdown"
                    } else {
                        "inference worker did not answer its shutdown"
                    };
                    match worker.terminate("worker_unresponsive", reason) {
                        Ok(()) => {
                            killed = true;
                            watch_interruption = false;
                            deadline = tokio::time::Instant::now() + POST_KILL_REAP;
                        }
                        Err(error) => {
                            return Err(ModelOperationFailure::new(
                                "worker_retirement_failed",
                                format!("the inference worker could not be killed: {error}"),
                                true,
                            ));
                        }
                    }
                }
            }
            Err(error) => {
                if let Err(kill) = worker.terminate(
                    "worker_monitor_failed",
                    "failed to observe inference worker during shutdown",
                ) {
                    tracing::error!(error = %kill, "the inference worker could not be killed");
                }
                return Err(ModelOperationFailure::new(
                    "worker_monitor_failed",
                    format!("failed to observe inference worker during shutdown: {error}"),
                    true,
                ));
            }
        }
    }
}

struct RefreshedAutoTarget {
    root_configuration: ModelServingConfiguration,
    target: ResolvedResidencyTarget,
    resolved: Arc<HeldConfiguration>,
    preview: LoadPreview,
}

type RefreshAutoResult = Result<
    Option<Box<RefreshedAutoTarget>>,
    PricedFailure<ModelOperationFailure, Option<Arc<EngineWorker>>, ()>,
>;

impl EngineResidency {
    async fn resolve_preview_for_load(
        &self,
        initial_configuration: &ModelServingConfiguration,
        initial_resolved: Arc<HeldConfiguration>,
        drafter_choice: &DrafterChoice,
        context_choice: ContextChoice,
        force_streamed_initial: bool,
    ) -> Result<LivePreviewResolution, PreviewError> {
        let last_release = *self.last_release.lock().expect("last release");
        resolve_live_preview(
            &self.environment,
            initial_configuration,
            initial_resolved,
            drafter_choice,
            context_choice,
            last_release,
            force_streamed_initial,
        )
        .await
    }

    async fn run_worker_load(
        &self,
        load_instance: ModelInstanceId,
        worker_device: Arc<DeviceShare>,
        effective_configuration: &ModelServingConfiguration,
        effective_resolved: &Arc<HeldConfiguration>,
        effective_preview: &LoadPreview,
        sequence: LoadSequence,
    ) -> Result<
        (Arc<EngineWorker>, magnitude_engine::worker::WorkerConnection),
        PricedFailure<ModelOperationFailure, Option<Arc<EngineWorker>>, LoadSequence>,
    > {
        let plan = load_plan(effective_preview).map_err(PricedFailure::Host)?;
        let initial_form = effective_preview.form;
        let base_manifest = effective_resolved.manifest.clone();
        let preparation_key = PreparationKey::new(
            servable_model_bundle_key_for_bundle(&effective_configuration.bundle),
            effective_configuration.profile.context_length,
        );
        self.progress(&load_instance, ModelLoadStage::Preparing, Some(&plan));
        let preparation = self.preparations.load(preparation_key, plan.device.clone());
        let driver = self.clone();
        let runtime = tokio::runtime::Handle::current();
        magnitude_service_utils::blocking::run(move || {
            let progression = RefCell::new(LoadProgression::default());
            let notifier = driver.client.notifier();
            let report = |progress: LoadProgress| {
                if let Some((stage, fraction, details)) =
                    progression.borrow_mut().advance(progress)
                {
                    notifier.send(ResidencyNotification::LoadProgress {
                        instance_id: load_instance.clone(),
                        stage,
                        fraction,
                        details,
                        planned_allocation: Some(plan.clone()),
                    });
                }
            };
            let last_worker = RefCell::new(None);
            let spawn_failure = RefCell::new(None);
            let spawn = || {
                let stopped = |reason: String| LoadError::WorkerLost { reason };
                let Some(spawned) =
                    sequence.start(|| driver.spawn_load_worker(&load_instance, &worker_device))
                else {
                    return Err(stopped("the load was stopped".into()));
                };
                match spawned {
                    Ok(spawned) => {
                        *last_worker.borrow_mut() = Some(Arc::clone(&spawned.worker));
                        Ok(spawned)
                    }
                    Err(failure) => {
                        let reason = failure.message();
                        *spawn_failure.borrow_mut() = Some(failure);
                        Err(stopped(reason))
                    }
                }
            };
            let preparation = RefCell::new(preparation);
            let manifest = base_manifest.with_plan_form(initial_form);
            let loaded = load_prepared(
                &manifest,
                |unprepared| {
                    spawn()?
                        .connect(manifest.clone(), unprepared, &report)
                        .map_err(|(_, error)| error)
                },
                || {
                    let quiet = runtime.block_on(driver.environment.device.quiet_for_tuning());
                    let process = spawn()?.into_process();
                    let retire = process.retire;
                    Ok(magnitude_engine::worker::WorkerProcess {
                        transport: process.transport,
                        retire: move |report| {
                            let outcome = retire(report);
                            drop(quiet);
                            outcome
                        },
                    })
                },
                |progress: LoadProgress| {
                    preparation.borrow_mut().report(progress.clone());
                    report(progress);
                },
            );
            match loaded {
                Ok((loaded, prepared)) => {
                    match prepared {
                        Preparation::Incomplete(error) => tracing::warn!(
                            %error,
                            "kernel preparation did not finish; the load serves \
                             canonical defaults for the units without a tuning record"
                        ),
                        Preparation::Unneeded | Preparation::Prepared | Preparation::Unshared => {
                            preparation.into_inner().prepared();
                        }
                    }
                    Ok(loaded)
                }
                Err(error) => Err(match spawn_failure.take() {
                    Some(failure) => PricedFailure::Host(failure),
                    None => PricedFailure::Load(error, last_worker.take(), sequence),
                }),
            }
        })
        .await
    }
    fn progress(
        &self,
        instance_id: &ModelInstanceId,
        stage: ModelLoadStage,
        plan: Option<&ModelLoadPlan>,
    ) {
        self.client
            .notifier()
            .send(ResidencyNotification::LoadProgress {
                instance_id: instance_id.clone(),
                stage,
                fraction: 0.0,
                details: None,
                planned_allocation: plan.cloned(),
            });
    }

    /// Spawn an inference worker for `instance_id`'s load, sharing the load's `device`, and
    /// hand it to the residency, which terminates it when the load is stopped.
    fn spawn_load_worker(
        &self,
        instance_id: &ModelInstanceId,
        device: &Arc<DeviceShare>,
    ) -> Result<SpawnedWorker, ModelOperationFailure> {
        let spawned = EngineWorker::spawn(
            &self.environment.launcher,
            DeviceHold::Share(Arc::clone(device)),
        )
        .map_err(|error| {
            ModelOperationFailure::new("worker_spawn_failed", format!("{error:#}"), true)
        })?;
        let worker: Arc<dyn ResidencyWorker> = spawned.worker.clone();
        self.client
            .notifier()
            .send(ResidencyNotification::LoadWorkerStarted {
                instance_id: instance_id.clone(),
                worker,
            });
        Ok(spawned)
    }

    /// Defer `instance_id`'s load until the machine's standing figures its plan is priced on are
    /// stored: it shows `Queued`, gives up residency's share of the device, which a load after a
    /// release kept, so the measurement job can take the device, and asks the job for the
    /// figures of its model's store.
    async fn defer_unpriced(
        &self,
        instance_id: &ModelInstanceId,
        resolved: &Arc<ResolvedConfiguration>,
    ) -> Result<(), ModelOperationFailure> {
        self.progress(instance_id, ModelLoadStage::Queued, None);
        self.demand.lock().expect("device demand").take();
        request_prices(&self.environment.catalog, resolved).await
    }

    /// For an `Auto`-drafter load, settle the model's automatic drafter decision against measured
    /// machine costs (either already adopted by `assessor` or newly stored on disk after
    /// `settle_prices` / measurement preemption) before spawning the load worker. Never mutates
    /// `assessor`'s watch channel (which `ManagedModelAssessments` owns exclusively); returns
    /// `Some((updated_target, resolved, preview))` only when the settled `Auto` decision selects
    /// a different serving bundle.
    fn refresh_auto_target_if_measured<'a>(
        &'a self,
        model_id: &'a ModelId,
        root_configuration: &'a ModelServingConfiguration,
        current_configuration: &'a ModelServingConfiguration,
        initial_live_shed_drafter: bool,
    ) -> BoxFuture<'a, RefreshAutoResult> {
        Box::pin(async move {
        let (Some(assessor), Some(settler)) =
            (&self.environment.assessor, self.drafter_settler.get())
        else {
            return Ok(None);
        };
        if self.environment.model_variants.drafter_choice(model_id).ok() != Some(DrafterChoice::Auto)
        {
            return Ok(None);
        }
        let current_env = assessor.environment();
        let env = if matches!(current_env.setup.measurements, Measurements::Pending(_)) {
            let structure = Arc::clone(&current_env.setup.structure);
            let kernels = self
                .environment
                .configurations
                .kernel_directory()
                .to_path_buf();
            let storage = self.environment.models.root().to_path_buf();
            let stored = magnitude_service_utils::blocking::run(move || {
                structure.stored(&kernels, &storage)
            })
            .await;
            if matches!(stored.measurements, Measurements::Pending(_)) {
                return Ok(None);
            }
            Arc::new(current_env.stored(stored))
        } else {
            current_env
        };

        let mut caches_populated = match settler.settle_auto_drafter(model_id, &env).await {
            Ok(ran) => ran,
            Err(error) => {
                tracing::warn!(
                    model.id = %model_id.as_str(),
                    %error,
                    "measured automatic-drafter refresh failed; proceeding with current target"
                );
                return Ok(None);
            }
        };

        let fresh_choice = self
            .environment
            .model_variants
            .drafter_choice(model_id)
            .ok();
        if fresh_choice != Some(DrafterChoice::Auto) {
            if caches_populated {
                assessor.release_caches();
            }
            return Ok(None);
        }
        let Ok(fresh_config) = self
            .environment
            .model_variants
            .serving_configuration(model_id)
        else {
            if caches_populated {
                assessor.release_caches();
            }
            return Ok(None);
        };

        let fresh_key = servable_model_bundle_key_for_bundle(&fresh_config.bundle);
        if fresh_key == servable_model_bundle_key_for_bundle(&root_configuration.bundle)
            || fresh_key == servable_model_bundle_key_for_bundle(&current_configuration.bundle)
            || (initial_live_shed_drafter
                && matches!(
                    fresh_config.bundle,
                    ServableModelBundle::SpeculativeDecoding { .. }
                ))
        {
            if caches_populated {
                assessor.release_caches();
            }
            return Ok(None);
        }

        let served_profile = if self.assessments.get().is_some() {
            caches_populated = true;
            let context_choice = assessor.model_context_choice(model_id);
            match assessor
                .assess(ModelAssessor::work_for(
                    &env,
                    fresh_config.clone(),
                    fresh_config.profile.clone(),
                    context_choice,
                ))
                .await
            {
                Ok(outcome) => match outcome.result {
                    Ok(cached) => match cached.profile {
                        ModelAssessment::Fits { served, .. } => served,
                        _ => fresh_config.profile.clone(),
                    },
                    Err(_) => fresh_config.profile.clone(),
                },
                Err(_) => fresh_config.profile.clone(),
            }
        } else {
            fresh_config.profile.clone()
        };
        if caches_populated {
            assessor.release_caches();
        }

        let updated_config = ModelServingConfiguration {
            profile: served_profile,
            ..fresh_config
        };
        let context_choice = self
            .environment
            .model_variants
            .model_context_choice(model_id);
        let static_updated_target = residency_target(
            model_id.clone(),
            updated_config.clone(),
            DrafterChoice::Auto,
            context_choice,
        );
        let fresh_resolved = Arc::new(
            self.environment
                .configurations
                .resolve(&updated_config)
                .await
                .map_err(|error| PricedFailure::Host(ModelOperationFailure::from(error)))?,
        );
        let live = match self
            .resolve_preview_for_load(
                &updated_config,
                fresh_resolved,
                &DrafterChoice::Auto,
                context_choice,
                false,
            )
            .await
        {
            Ok(live) => live,
            Err(PreviewError::PricesPending { reason, pending }) => {
                return Err(PricedFailure::Load(
                    LoadError::PricesPending { reason, pending },
                    None,
                    (),
                ));
            }
            Err(error) => {
                return Err(PricedFailure::Host(preview_failure(
                    error,
                    &self.environment.measurement,
                )));
            }
        };
        let effective_configuration_key = serving_configuration_fingerprint(
            &servable_model_bundle_key_for_bundle(&live.configuration.bundle),
            &live.configuration.profile,
        );
        let updated_target = ResolvedResidencyTarget {
            model_id: model_id.clone(),
            configuration: live.configuration,
            configuration_key: effective_configuration_key,
            stable_auto_key: static_updated_target.stable_auto_key,
        };
        Ok(Some(Box::new(RefreshedAutoTarget {
            root_configuration: updated_config,
            target: updated_target,
            resolved: live.resolved,
            preview: live.preview,
        })))
        })
    }

    fn load<'a>(
        &'a self,
        instance_id: &'a ModelInstanceId,
        target: ResolvedResidencyTarget,
        sequence: LoadSequence,
    ) -> BoxFuture<'a, Result<PreparedResidency<ResidentEngine>, ModelOperationFailure>> {
        Box::pin(async move {
            let environment = &self.environment;
            environment.configurations.release_idle();
            if let Some(assessor) = &environment.assessor {
                assessor.release_caches();
            } else {
                crate::allocator::release_now();
            }
            seismic::reset_host_sample_history();
            let model_id = target.model_id;
            let configuration = target.configuration;
            let original_stable_auto_key = target.stable_auto_key;
            let drafter_choice = environment
                .model_variants
                .drafter_choice(&model_id)
                .unwrap_or(DrafterChoice::Auto);
            let context_choice = environment
                .model_variants
                .model_context_choice(&model_id);
            let auto_drafter = drafter_choice == DrafterChoice::Auto;
            let resolved = Arc::new(environment.configurations.resolve(&configuration).await?);

            let ((worker, connection, effective_resolved, effective_preview), _initial_live, _device) = run_priced(
                || {
                    self.resolve_preview_for_load(
                        &configuration,
                        Arc::clone(&resolved),
                        &drafter_choice,
                        context_choice,
                        false,
                    )
                },
                || {
                    settle_prices(
                        &environment.device,
                        &environment.measurement,
                        self.defer_unpriced(instance_id, &resolved.configuration),
                    )
                },
                || async {
                    let held = self.demand.lock().expect("device demand").clone();
                    match held {
                        Some(device) => {
                            environment.device.admit_request().await;
                            Ok(device)
                        }
                        None => {
                            let device = match environment.device.try_share() {
                                Some(device) => Arc::new(device),
                                None => {
                                    self.progress(instance_id, ModelLoadStage::Queued, None);
                                    tracing::info!(
                                        "load preempts the job holding the device and waits for its kill"
                                    );
                                    let device = Arc::new(environment.device.share().await);
                                    self.progress(instance_id, ModelLoadStage::Preparing, None);
                                    device
                                }
                            };
                            *self.demand.lock().expect("device demand") = Some(Arc::clone(&device));
                            Ok(device)
                        }
                    }
                },
                |device| {
                    self.demand.lock().expect("device demand").take();
                    drop(device);
                },
                sequence,
                |initial_live, device, sequence| {
                    let initial_live = initial_live.clone();
                    let root_configuration = configuration.clone();
                    let driver = self.clone();
                    let load_instance = instance_id.clone();
                    let model_id = model_id.clone();
                    let drafter_choice = drafter_choice.clone();
                    let original_stable_auto_key = original_stable_auto_key.clone();
                    let worker_device = Arc::clone(device);
                    Box::pin(async move {
                        let mut active_stable_auto_key = original_stable_auto_key;
                        let mut ladder_root = root_configuration;
                        if initial_live.adapted {
                            let configuration_key = serving_configuration_fingerprint(
                                &servable_model_bundle_key_for_bundle(
                                    &initial_live.configuration.bundle,
                                ),
                                &initial_live.configuration.profile,
                            );
                            driver.client.notifier().send(
                                ResidencyNotification::LoadConfigurationUpdated {
                                    instance_id: load_instance.clone(),
                                    configuration: Box::new(initial_live.configuration.clone()),
                                    configuration_key,
                                    stable_auto_key: active_stable_auto_key.clone(),
                                },
                            );
                        }
                        let initial_live_shed_drafter = initial_live.adapted
                            && matches!(
                                ladder_root.bundle,
                                ServableModelBundle::SpeculativeDecoding { .. }
                            )
                            && matches!(
                                initial_live.configuration.bundle,
                                ServableModelBundle::Standalone { .. }
                            );
                        let (
                            mut effective_configuration,
                            mut effective_resolved,
                            mut effective_preview,
                        ) = if auto_drafter {
                            match driver
                                .refresh_auto_target_if_measured(
                                    &model_id,
                                    &ladder_root,
                                    &initial_live.configuration,
                                    initial_live_shed_drafter,
                                )
                                .await
                            {
                                Ok(Some(refreshed)) => {
                                    let RefreshedAutoTarget {
                                        root_configuration: refreshed_root,
                                        target: updated_target,
                                        resolved: fresh_resolved,
                                        preview: fresh_preview,
                                    } = *refreshed;
                                    tracing::info!(
                                        model.id = %model_id.as_str(),
                                        "refreshed automatic drafter target after standing measurements settled"
                                    );
                                    active_stable_auto_key = updated_target.stable_auto_key.clone();
                                    ladder_root = refreshed_root;
                                    driver.client.notifier().send(
                                        ResidencyNotification::LoadConfigurationUpdated {
                                            instance_id: load_instance.clone(),
                                            configuration: Box::new(
                                                updated_target.configuration.clone(),
                                            ),
                                            configuration_key: updated_target.configuration_key,
                                            stable_auto_key: updated_target.stable_auto_key,
                                        },
                                    );
                                    (
                                        updated_target.configuration,
                                        fresh_resolved,
                                        Box::new(fresh_preview),
                                    )
                                }
                                Ok(None) => (
                                    initial_live.configuration,
                                    initial_live.resolved,
                                    Box::new(initial_live.preview),
                                ),
                                Err(PricedFailure::Load(error, worker, ())) => {
                                    return Err(PricedFailure::Load(error, worker, sequence));
                                }
                                Err(PricedFailure::Host(failure)) => {
                                    return Err(PricedFailure::Host(failure));
                                }
                            }
                        } else {
                            (
                                initial_live.configuration,
                                initial_live.resolved,
                                Box::new(initial_live.preview),
                            )
                        };

                        // If loading hits InsufficientMemory mid-load (e.g. an external app took
                        // RAM between preview and import, or Metal import overhead slightly
                        // exceeded the pre-load estimate), step strictly forward along the
                        // single-owner live fallback ladder (Whole -> Streamed first, then
                        // stepping down Auto context rungs keeping Auto drafter, and shedding
                        // Auto drafter to Standalone only after 32K) until a candidate loads or
                        // the finite ladder is exhausted (#620).
                        const MAX_MID_LOAD_MEMORY_RETRIES: usize = 4;
                        let mut min_fallback_idx: usize = 0;
                        let mut mid_load_retries: usize = 0;
                        let mut active_sequence = sequence;
                        let (worker, connection) = loop {
                            let attempt = driver
                                .run_worker_load(
                                    load_instance.clone(),
                                    Arc::clone(&worker_device),
                                    &effective_configuration,
                                    &effective_resolved,
                                    &effective_preview,
                                    active_sequence,
                                )
                                .await;
                            match attempt {
                                Ok(loaded) => break loaded,
                                Err(PricedFailure::Load(
                                    error @ LoadError::InsufficientMemory { .. },
                                    failed_worker,
                                    retry_sequence,
                                )) => {
                                    // Prove the failed worker has exited and released its GPU/RAM
                                    // allocations before sampling live memory or spawning a retry
                                    // worker; dropping the local Arc alone is insufficient because
                                    // `LoadingResidency` also retains a handle until completion.
                                    if let Some(worker) = failed_worker {
                                        let _ = magnitude_service_utils::blocking::run(move || {
                                            worker.retire_failed()
                                        })
                                        .await;
                                    }
                                    mid_load_retries += 1;
                                    if mid_load_retries > MAX_MID_LOAD_MEMORY_RETRIES {
                                        tracing::warn!(
                                            retries = MAX_MID_LOAD_MEMORY_RETRIES,
                                            "mid-load insufficient memory retries exhausted; failing cleanly"
                                        );
                                        return Err(PricedFailure::Load(
                                            error,
                                            None,
                                            retry_sequence,
                                        ));
                                    }
                                    let was_whole = effective_preview.form
                                        == magnitude_executor::PlanForm::Whole;
                                    let streamed_retry = if was_whole {
                                        seismic::reset_host_sample_history();
                                        preview_streamed_only(
                                            &driver.environment.catalog,
                                            &effective_resolved.configuration,
                                        )
                                        .await
                                        .ok()
                                        .map(|streamed_preview| LivePreviewResolution {
                                            configuration: effective_configuration.clone(),
                                            resolved: Arc::clone(&effective_resolved),
                                            preview: streamed_preview,
                                            adapted: true,
                                        })
                                    } else {
                                        None
                                    };
                                    let next_target = match streamed_retry {
                                        Some(streamed) => Some(streamed),
                                        None => {
                                            let ladder = live_fallback_configurations(
                                                &ladder_root,
                                                &drafter_choice,
                                                context_choice,
                                            );
                                            if let Some(pos) = ladder
                                                .iter()
                                                .position(|c| *c == effective_configuration)
                                            {
                                                min_fallback_idx = min_fallback_idx.max(pos + 1);
                                            }
                                            first_live_fallback(
                                                &driver.environment,
                                                &ladder_root,
                                                &drafter_choice,
                                                context_choice,
                                                min_fallback_idx,
                                            )
                                            .await
                                            .ok()
                                            .flatten()
                                        }
                                    };
                                    match next_target {
                                        Some(recovered)
                                            if recovered.configuration != effective_configuration
                                                || recovered.preview.form
                                                    != effective_preview.form =>
                                        {
                                            tracing::info!(
                                                from_form = ?effective_preview.form,
                                                to_form = ?recovered.preview.form,
                                                from_context = effective_configuration.profile.context_length,
                                                to_context = recovered.configuration.profile.context_length,
                                                "load hit insufficient memory; retrying with live-adapted target"
                                            );
                                            if recovered.configuration != effective_configuration {
                                                let configuration_key =
                                                    serving_configuration_fingerprint(
                                                        &servable_model_bundle_key_for_bundle(
                                                            &recovered.configuration.bundle,
                                                        ),
                                                        &recovered.configuration.profile,
                                                    );
                                                driver.client.notifier().send(
                                                    ResidencyNotification::LoadConfigurationUpdated {
                                                        instance_id: load_instance.clone(),
                                                        configuration: Box::new(
                                                            recovered.configuration.clone(),
                                                        ),
                                                        configuration_key,
                                                        stable_auto_key: active_stable_auto_key
                                                            .clone(),
                                                    },
                                                );
                                            }
                                            effective_configuration = recovered.configuration;
                                            effective_resolved = recovered.resolved;
                                            effective_preview = Box::new(recovered.preview);
                                            active_sequence = retry_sequence;
                                        }
                                        _ => {
                                            return Err(PricedFailure::Load(
                                                error,
                                                None,
                                                retry_sequence,
                                            ));
                                        }
                                    }
                                }
                                Err(other) => return Err(other),
                            }
                        };
                        Ok((worker, connection, effective_resolved, effective_preview))
                    })
                },
            )
            .await
            .map_err(|error| match error {
                PricedError::Preview(error) => preview_failure(error, &environment.measurement),
                PricedError::Host(failure) => failure,
                PricedError::Load(error, worker) => {
                    load_failure(error, worker.as_deref(), &environment.measurement)
                }
            })?;
            let plan = load_plan(&effective_preview)?;

            // The worker read its own package: it must agree with the host's resolution on the
            // package identity, the chat templates and the input modalities. This is the end of the
            // worker's finalizing stage.
            let ready =
                ReadyEngine::new(Arc::clone(&effective_resolved.host), connection).map_err(|mismatch| {
                    let code = match &mismatch {
                        ReadinessMismatch::Package { .. } => "worker_package_mismatch",
                        ReadinessMismatch::TemplateFingerprint { .. } => "worker_template_mismatch",
                        ReadinessMismatch::Modalities { .. } => "worker_modalities_mismatch",
                        ReadinessMismatch::ImageCells { .. } => "worker_image_cells_mismatch",
                    };
                    ModelOperationFailure::new(code, mismatch.to_string(), false)
                })?;
            let context_window_tokens = plan.context_window_tokens;
            let ready_info = ready.ready_info();
            let allocation = instance_allocation(context_window_tokens, &ready_info.census)
                .map_err(|error| {
                    ModelOperationFailure::new("worker_census_invalid", error.to_string(), false)
                })?;
            let device = load_device(ready_info.device, ready_info.backend);
            let devices: Vec<ModelLoadDevice> = if ready_info.active_devices.is_empty() {
                vec![device.clone()]
            } else {
                ready_info
                    .active_devices
                    .iter()
                    .map(|&sel| load_device(sel, ready_info.backend))
                    .collect()
            };
            let mesh = if devices.len() > 1 || ready_info.single_gpu_reason.is_some() {
                Some(magnitude_service_contracts::models::ModelMeshPlacement {
                    gpu_count: u32::try_from(devices.len()).unwrap_or(1),
                    devices: devices.iter().map(|d| d.id.clone()).collect(),
                    split_percents: ready_info.split_percents.clone(),
                    gpu_split_bytes: Vec::new(),
                    interconnect: ready_info
                        .interconnect
                        .map(crate::assessment::environment::hardware_interconnect),
                    single_gpu_reason: ready_info.single_gpu_reason.clone(),
                })
            } else {
                None
            };
            let (host, client, _) = ready.into_parts();
            tracing::info!(device = %device.id, active_devices = devices.len(), "model ready");
            Ok(PreparedResidency {
                package_ids: effective_resolved.package_ids.clone(),
                allocation,
                device,
                devices,
                mesh,
                worker,
                resident: ResidentEngine {
                    host,
                    client,
                    context_window_tokens,
                    _configuration: Arc::clone(&effective_resolved),
                },
            })
        })
    }
}

impl ModelResidencyDriver for EngineResidency {
    type Resident = ResidentEngine;

    fn client(&self) -> &ResidencyClient<ResidentEngine> {
        &self.client
    }

    fn next_instance_id(&self) -> ModelInstanceId {
        ModelInstanceId(format!(
            "instance-{}-{}",
            self.environment.instance_id_namespace,
            self.next_instance_id.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn start_model_load(
        &self,
        instance_id: ModelInstanceId,
        target: ResolvedResidencyTarget,
        sequence: LoadSequence,
    ) -> Result<tokio::task::JoinHandle<()>, InventoryError> {
        let driver = self.clone();
        Ok(tokio::spawn(async move {
            let result = std::panic::AssertUnwindSafe(driver.load(&instance_id, target, sequence))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| {
                    Err(ModelOperationFailure::new(
                        "model_instance_operation_panicked",
                        "model instance operation panicked",
                        true,
                    ))
                });
            driver.client.load_completion().finish(instance_id, result);
        }))
    }

    fn start_worker_release(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        interrupt_immediately: bool,
    ) -> ReleaseControl {
        let (interrupt, mut interruption) = tokio::sync::watch::channel(interrupt_immediately);
        let control = ReleaseControl::new(interrupt, Arc::clone(&worker));
        let notifier = self.client.notifier();
        let last_release = Arc::clone(&self.last_release);
        magnitude_service_utils::owner::spawn("a worker's release", async move {
            let result = release_worker_process(
                worker.as_ref(),
                interrupt_immediately,
                &mut interruption,
            )
            .await;
            if result.is_ok() {
                *last_release.lock().expect("last release") = Some(tokio::time::Instant::now());
            }
            notifier.send(ResidencyNotification::ReleaseFinished {
                instance_id,
                result,
            });
        });
        control
    }

    fn supervise_worker(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        resident: ResidentEngine,
    ) {
        self.supervisor.supervise(
            instance_id,
            worker,
            Arc::new(resident.client),
            resident.context_window_tokens,
        );
    }

    fn check_resident(
        &self,
        resident: &ResidentEngine,
        worker: &dyn ResidencyWorker,
    ) -> super::ResidentHealth {
        if resident.client.check().is_ok() {
            if let Some(reason) = worker.process_exiting_reason() {
                resident.client.close_lost(reason);
            }
        }
        match resident.client.check() {
            Ok(()) => super::ResidentHealth::Serving,
            Err(RequestError::ModelUnloaded {
                cause: UnloadCause::MemoryPressure,
            }) => super::ResidentHealth::MemoryPressure,
            Err(error) => {
                let code = super::supervisor::request_failure_code(&error);
                let reason = match error {
                    RequestError::WorkerLost { .. } => worker.loss_now(&error),
                    error => error.to_string(),
                };
                super::ResidentHealth::Failed(ModelOperationFailure::new(
                    code,
                    format!("inference worker stopped serving: {reason}"),
                    true,
                ))
            }
        }
    }

    fn idle_timeout(&self) -> Option<std::time::Duration> {
        *self
            .environment
            .idle_timeout
            .read()
            .expect("idle timeout lock poisoned")
    }

    fn demand_ended(&self) {
        self.demand.lock().expect("device demand").take();
    }

    fn resident_idle(&self, resident: Option<(&ModelInstanceId, &ResidentEngine)>) {
        self.environment.device.resident_idle(resident.map(|(instance, resident)| IdleResident {
            instance: instance.clone(),
            room: Arc::new(resident.client.clone()),
        }));
    }

    fn resident_leased(&self) {
        self.environment.device.resident_leased();
    }
}

/// A measurement beside the resident model reaches its worker through its client.
impl ResidentRoom for EngineClient {
    fn claim(&self, bytes: u64) -> futures_util::future::BoxFuture<'static, Result<RoomAnswer, RequestError>> {
        let client = self.clone();
        Box::pin(async move { client.claim_measurement_room(bytes).await })
    }

    fn attach(&self, process: seismic::ProcessId) {
        // A worker that is gone holds no room to credit.
        if let Err(error) = self.attach_measurement_process(process) {
            tracing::debug!(%error, "the measurement process reached no worker");
        }
    }

    fn release(&self) {
        // A worker that is gone holds no room.
        if let Err(error) = self.release_measurement_room() {
            tracing::debug!(%error, "the measurement room's release reached no worker");
        }
    }

    fn reprice(&self) {
        // A worker that is gone prices nothing.
        if let Err(error) = EngineClient::reprice(self) {
            tracing::debug!(%error, "the reprice reached no worker");
        }
    }
}

impl From<ModelOperationFailure> for InventoryError {
    fn from(failure: ModelOperationFailure) -> Self {
        InventoryError::ModelOperation {
            code: failure.code().to_owned(),
            message: failure.message(),
            retryable: failure.retryable(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf";

    #[derive(Clone)]
    enum TestRecords {
        Pending,
        Unavailable(String),
    }

    impl StoredRecords for TestRecords {
        fn stage(&self) -> crate::assessment::measurement::Stage {
            match self {
                Self::Pending => crate::assessment::measurement::Stage::Unmeasured,
                Self::Unavailable(_) => crate::assessment::measurement::Stage::Settled,
            }
        }

        fn unavailable(&self, reason: String) -> Self {
            Self::Unavailable(reason)
        }

        fn unavailable_reason(&self) -> Option<&str> {
            match self {
                Self::Pending => None,
                Self::Unavailable(reason) => Some(reason.as_str()),
            }
        }
    }

    fn test_measurement(
        records: TestRecords,
    ) -> (
        tokio::sync::watch::Sender<MeasurementStatus<TestRecords>>,
        tokio::sync::watch::Receiver<MeasurementStatus<TestRecords>>,
    ) {
        tokio::sync::watch::channel(MeasurementStatus::stored(records))
    }

    /// A weight cap below the load's least weights is the service's own failure, with its own
    /// code and both numbers, never retried: not a memory shortage, which clears with memory.
    #[test]
    fn a_weight_cap_below_the_least_weights_is_never_retried() {
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let cap = magnitude_engine::error::WeightBoundBelowWeights { bound: magnitude_executor::WeightBound::Cap(2_100_000_000), needed: 2_130_136_892 };
        let failure = preview_failure(PreviewError::WeightBound(cap), &measurement);
        assert!(matches!(&failure, ModelOperationFailure::WeightBound(found) if *found == cap));
        assert_eq!(failure.code(), magnitude_serving::error::WEIGHT_BOUND_BELOW_WEIGHTS);
        assert!(!failure.retryable());
        assert!(failure.message().contains("2100000000") && failure.message().contains("2130136892"));
    }

    fn sample_pending_prices() -> magnitude_engine::error::PendingPrices {
        magnitude_engine::error::PendingPrices::new(magnitude_executor::assessment::Outstanding {
            standing: vec![magnitude_executor::assessment::PointRequest::GraphCost],
            loads: Vec::new(),
        })
        .expect("non-empty pending set")
    }

    /// A load on a machine with none of the standing figures its plan is priced on stored is
    /// deferred before it takes the device: it shows `Queued`, asks the measurement job for the
    /// figures once and tells it so, and holds nothing of the device, which the job takes. Once
    /// the job has stored them and released the device, the load proceeds with its preview.
    #[tokio::test]
    async fn an_unpriced_load_waits_without_the_device_until_its_figures_are_stored() {
        use std::sync::atomic::AtomicBool;
        let device = DeviceLock::default();
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let stored = Arc::new(AtomicBool::new(false));
        let (requests, previews) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let (shown, mut stages) = tokio::sync::mpsc::unbounded_channel();
        let mut changes = device.changes();
        let load = tokio::spawn({
            let (device, stored, requests, previews) =
                (device.clone(), Arc::clone(&stored), Arc::clone(&requests), Arc::clone(&previews));
            async move {
                run_priced(
                    || {
                        previews.fetch_add(1, Ordering::Relaxed);
                        let priced = stored.load(Ordering::Relaxed);
                        async move {
                            match priced {
                                true => Ok("the plan"),
                                false => Err(PreviewError::PricesPending {
                                    reason: "nothing is measured".into(),
                                    pending: sample_pending_prices(),
                                }),
                            }
                        }
                    },
                    || {
                        settle_prices(&device, &measurement, async {
                            shown.send(ModelLoadStage::Queued).expect("stages");
                            requests.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        })
                    },
                    || std::future::ready(Ok(())),
                    |()| {},
                    (),
                    |&plan, &(), ()| std::future::ready(Ok::<_, PricedFailure<ModelOperationFailure, ()>>(plan)),
                )
                .await
                .map(|(plan, _, _)| plan)
            }
        });
        // The job is told of the load's requests, and takes the device the load left to it.
        changes.changed().await;
        assert_eq!(stages.recv().await, Some(ModelLoadStage::Queued));
        assert_eq!(requests.load(Ordering::Relaxed), 1);
        let job = device.try_job().expect("a deferred load holds nothing of the device");
        tokio::task::yield_now().await;
        assert!(!load.is_finished(), "the load waits while the job measures");
        stored.store(true, Ordering::Relaxed);
        drop(job);
        assert_eq!(load.await.expect("load").expect("priced"), "the plan");
        assert_eq!(requests.load(Ordering::Relaxed), 1, "the figures are asked for once");
        assert_eq!(previews.load(Ordering::Relaxed), 2, "the load previews again only once the job ended");
        assert!(device.try_share().is_some(), "the load then takes its share");
    }

    /// If a device release ends without changing this load's pending figures (for example, the
    /// measurement job failed or measured another load's points), `run_priced` sees the same
    /// pending set after one settle and fails with `PricesPending` instead of looping forever.
    #[tokio::test]
    async fn an_unpriced_load_fails_when_a_measurement_release_stores_nothing() {
        let device = DeviceLock::default();
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let previews = Arc::new(AtomicU64::new(0));
        let mut changes = device.changes();
        let load = tokio::spawn({
            let (device, previews) = (device.clone(), Arc::clone(&previews));
            async move {
                run_priced(
                    || {
                        previews.fetch_add(1, Ordering::Relaxed);
                        async {
                            Err::<&str, _>(PreviewError::PricesPending {
                                reason: "nothing is measured".into(),
                                pending: sample_pending_prices(),
                            })
                        }
                    },
                    || settle_prices(&device, &measurement, async { Ok(()) }),
                    || std::future::ready(Ok(())),
                    |()| {},
                    (),
                    |&plan, &(), ()| {
                        std::future::ready(Ok::<_, PricedFailure<ModelOperationFailure, ()>>(plan))
                    },
                )
                .await
            }
        });
        changes.changed().await;
        let job = device.try_job().expect("a deferred load holds nothing of the device");
        drop(job);
        let outcome = load.await.expect("load");
        assert!(matches!(
            outcome,
            Err(PricedError::Preview(PreviewError::PricesPending { .. }))
        ));
        assert_eq!(previews.load(Ordering::Relaxed), 2, "re-previews once after settle, then stops");
    }

    /// When the measurement job has already marked measurements permanently unavailable,
    /// `settle_prices` fails fast with `device_unavailable` carrying the reason without waiting
    /// for a device release, and `preview_failure` translates `PricesPending` the same way.
    #[tokio::test]
    async fn unavailable_measurements_fail_fast_with_device_unavailable() {
        let device = DeviceLock::default();
        let reason = "the measurement job could not open the device in 2 jobs in a row: no timestamps";
        let (_tx, measurement) = test_measurement(TestRecords::Unavailable(reason.into()));
        let previews = Arc::new(AtomicU64::new(0));
        let outcome = run_priced(
            || {
                previews.fetch_add(1, Ordering::Relaxed);
                async {
                    Err::<&str, _>(PreviewError::PricesPending {
                        reason: "nothing is measured".into(),
                        pending: sample_pending_prices(),
                    })
                }
            },
            || settle_prices(&device, &measurement, async { Ok(()) }),
            || std::future::ready(Ok(())),
            |()| {},
            (),
            |&plan, &(), ()| {
                std::future::ready(Ok::<_, PricedFailure<ModelOperationFailure, ()>>(plan))
            },
        )
        .await;
        match outcome {
            Err(PricedError::Host(failure)) => {
                assert_eq!(failure.code(), "device_unavailable");
                assert_eq!(failure.message(), reason);
                assert!(!failure.retryable());
            }
            other => panic!("expected Host(device_unavailable), got {other:?}"),
        }
        assert_eq!(previews.load(Ordering::Relaxed), 1, "does not loop or wait on a device release");

        let direct = preview_failure(
            PreviewError::PricesPending {
                reason: "nothing is measured".into(),
                pending: sample_pending_prices(),
            },
            &measurement,
        );
        assert_eq!(direct.code(), "device_unavailable");
        assert_eq!(direct.message(), reason);
        assert!(!direct.retryable());

        // `PreviewError::PricesUnavailable` surfaces directly as `device_unavailable`
        // carrying the measurement failure reason, never `load_preview_failed`.
        let (_pending_tx, pending_measurement) = test_measurement(TestRecords::Pending);
        let unavail_reason = "measuring it ended 2 measurement jobs (last failure: hung after 250s)";
        let direct_unavailable = preview_failure(
            PreviewError::PricesUnavailable {
                reason: unavail_reason.into(),
            },
            &pending_measurement,
        );
        assert_eq!(direct_unavailable.code(), "device_unavailable");
        assert!(direct_unavailable.message().contains(unavail_reason), "{}", direct_unavailable.message());
        assert!(!direct_unavailable.retryable());
    }

    /// When a background job (measurement or optimization) holds the device and occupies VRAM
    /// (for example after a worker crash released residency's share), a load's `run_priced`
    /// preempts and waits for that job to release the device before `preview` observes memory,
    /// avoiding a spurious `InsufficientMemory` (`memory_shortage`) failure.
    #[tokio::test]
    async fn a_load_preempts_a_background_job_before_preview_observes_memory() {
        use std::sync::atomic::AtomicBool;
        let device = DeviceLock::default();
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let job_holding_vram = Arc::new(AtomicBool::new(true));
        let mut job = device.try_job().expect("background job holds device");
        let job_task = tokio::spawn({
            let job_holding_vram = Arc::clone(&job_holding_vram);
            async move {
                job.preempted().await;
                job_holding_vram.store(false, Ordering::Release);
                drop(job);
            }
        });
        let demand = Arc::new(std::sync::Mutex::new(None::<Arc<DeviceShare>>));
        let (plan, _, _share) = run_priced(
            || {
                let busy = job_holding_vram.load(Ordering::Acquire);
                async move {
                    if busy {
                        Err(PreviewError::InsufficientMemory {
                            store: seismic::StoreIdentity::DeviceMemory(
                                seismic::PhysicalIdentity::Uuid([7; 16]),
                            ),
                            memory: magnitude_engine::error::InsufficientMemory {
                                required: 10 << 30,
                                available: 2 << 30,
                            },
                        })
                    } else {
                        Ok("clean-plan")
                    }
                }
            },
            || settle_prices(&device, &measurement, async { Ok(()) }),
            || {
                let device = device.clone();
                let demand = Arc::clone(&demand);
                async move {
                    let share = Arc::new(device.share().await);
                    *demand.lock().expect("demand") = Some(Arc::clone(&share));
                    Ok::<_, ModelOperationFailure>(share)
                }
            },
            |share| {
                demand.lock().expect("demand").take();
                drop(share);
            },
            (),
            |&plan, _share, ()| {
                std::future::ready(Ok::<_, PricedFailure<ModelOperationFailure, ()>>(plan))
            },
        )
        .await
        .expect("load must preempt background job before previewing");
        job_task.await.expect("background job retired");
        assert_eq!(plan, "clean-plan");
    }

    /// When measurements transition to `Unavailable` while `settle_prices` is waiting for a
    /// device release, it wakes immediately and surfaces `device_unavailable` with the reason.
    #[tokio::test]
    async fn settle_prices_wakes_when_measurements_become_unavailable() {
        let device = DeviceLock::default();
        let (tx, measurement) = test_measurement(TestRecords::Pending);
        let mut changes = device.changes();
        let waiter = tokio::spawn({
            let device = device.clone();
            async move { settle_prices(&device, &measurement, async { Ok(()) }).await }
        });
        changes.changed().await;
        let reason = "cannot open GPU";
        tx.send_replace(MeasurementStatus::stored(TestRecords::Unavailable(
            reason.into(),
        )));
        let failure = waiter
            .await
            .expect("waiter")
            .expect_err("must fail with device_unavailable");
        assert_eq!(failure.code(), "device_unavailable");
        assert_eq!(failure.message(), reason);
        assert!(!failure.retryable());
    }

    /// When a multi-job measurement (for example, `CostWalk::Required` or an external folder's
    /// `Storage` behind required standing work) records progress in job 1 without yet satisfying
    /// the load's pending set, `settle_prices` reports `Progressed` so `run_priced` waits for
    /// job 2 instead of aborting with `prices_pending`, and still stops if a job later stalls
    /// without progress.
    #[tokio::test]
    async fn an_unpriced_load_waits_across_multiple_progressing_jobs_and_stops_on_stall() {
        use std::sync::atomic::AtomicBool;
        let device = DeviceLock::default();
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let stored = Arc::new(AtomicBool::new(false));
        let previews = Arc::new(AtomicU64::new(0));
        let (requested_tx, mut requested_rx) = tokio::sync::mpsc::unbounded_channel();

        let load = tokio::spawn({
            let (device, measurement, stored, previews, requested_tx) = (
                device.clone(),
                measurement.clone(),
                Arc::clone(&stored),
                Arc::clone(&previews),
                requested_tx.clone(),
            );
            async move {
                run_priced(
                    || {
                        previews.fetch_add(1, Ordering::Relaxed);
                        let priced = stored.load(Ordering::Relaxed);
                        async move {
                            match priced {
                                true => Ok("multi-job-plan"),
                                false => Err(PreviewError::PricesPending {
                                    reason: "still measuring".into(),
                                    pending: sample_pending_prices(),
                                }),
                            }
                        }
                    },
                    || {
                        let requested_tx = requested_tx.clone();
                        settle_prices(&device, &measurement, async move {
                            requested_tx.send(()).expect("notify settle");
                            Ok(())
                        })
                    },
                    || std::future::ready(Ok(())),
                    |()| {},
                    (),
                    |&plan, &(), ()| {
                        std::future::ready(Ok::<_, PricedFailure<ModelOperationFailure, ()>>(plan))
                    },
                )
                .await
                .map(|(plan, _, _)| plan)
            }
        });

        // Job 1 makes progress (`job.progressed()`), but required prices are not all done yet.
        requested_rx.recv().await.expect("first settle");
        let mut job1 = device.try_job().expect("job 1 takes device");
        job1.progressed();
        drop(job1);

        // Load re-previews, sees same pending set, keeps waiting because job 1 progressed.
        requested_rx.recv().await.expect("second settle");
        assert!(!load.is_finished(), "load must keep waiting after progressing job");
        let mut job2 = device.try_job().expect("job 2 takes device");
        job2.progressed();
        stored.store(true, Ordering::Relaxed);
        drop(job2);

        assert_eq!(load.await.expect("load").expect("priced"), "multi-job-plan");
        assert_eq!(previews.load(Ordering::Relaxed), 3);

        // Unrelated `DeviceShare` releases must not wake `settle_prices` and cause a spurious
        // `PricesPending` abort before a measurement job has run.
        let waiter = tokio::spawn({
            let device = device.clone();
            let measurement = measurement.clone();
            let requested_tx = requested_tx.clone();
            async move {
                settle_prices(&device, &measurement, async move {
                    requested_tx.send(()).expect("notify waiter");
                    Ok(())
                })
                .await
            }
        });
        requested_rx.recv().await.expect("waiter settle");
        let share = device.try_share().expect("unrelated share");
        drop(share);
        tokio::task::yield_now().await;
        assert!(
            !waiter.is_finished(),
            "unrelated DeviceShare release must not wake settle_prices"
        );
        let mut job3 = device.try_job().expect("job 3 takes device");
        job3.progressed();
        drop(job3);
        assert_eq!(
            waiter.await.expect("waiter").expect("settled"),
            SettleProgress::Progressed
        );
    }

    fn snapshot(model: &str, assessment: serde_json::Value) -> ModelAssessmentsSnapshot {
        snapshot_in(
            model,
            serde_json::json!({
                "_tag": "Assessed",
                "capabilities": {
                    "vision": false, "tools": true, "structuredOutput": true,
                    "reasoning": { "supported": false, "efforts": [] },
                },
                "templateFingerprint": "template",
                "profiles": [assessment],
            }),
        )
    }

    fn snapshot_in(model: &str, state: serde_json::Value) -> ModelAssessmentsSnapshot {
        serde_json::from_value(serde_json::json!({
            "revision": 1,
            "environmentId": "environment",
            "models": {
                "_tag": "Available",
                "sourceRevision": 1,
                "entries": [{
                    "subject": { "modelId": model },
                    "state": state,
                }],
            },
            "measurement": { "_tag": "Unmeasured" },
        }))
        .expect("assessment snapshot")
    }

    fn does_not_fit(context_length: u32, deficit_bytes: u64) -> serde_json::Value {
        serde_json::json!({
            "_tag": "DoesNotFit",
            "profile": { "contextLength": context_length },
            "shortfall": { "contextLength": 32_768 },
            "assessmentId": "assessment",
            "memory": [],
            "limitingResource": "gpu",
            "deficitBytes": deficit_bytes,
            "projector": { "_tag": "None" },
            "drafter": { "_tag": "None" },
        })
    }

    fn fits(context_length: u32, served: u32) -> serde_json::Value {
        serde_json::json!({
            "_tag": "Fits",
            "profile": { "contextLength": context_length },
            "served": { "contextLength": served },
            "assessmentId": "assessment",
            "memory": [],
            "memoryBreakdown": { "weightsBytes": 0, "contextBytes": 0, "overheadBytes": 0 },
            "placement": { "deviceBytes": 0, "hostBytes": 0, "diskBytes": 0, "lookupDiskBytes": 0 },
            "residency": { "_tag": "Resident", "performance": { "_tag": "Pending" } },
            "projector": { "_tag": "None" },
            "drafter": { "_tag": "None" },
        })
    }

    fn model_id(model: &str) -> ModelId {
        model.parse().expect("model id")
    }

    const CEILING: ServingProfile = ServingProfile { context_length: 262_144 };

    #[test]
    fn a_load_assessed_as_not_fitting_is_refused_with_the_shortfall() {
        let snapshot = snapshot(MODEL, does_not_fit(262_144, 1_825_361_000));
        let ServedProfile::Refused(InventoryError::DoesNotFit(message)) =
            served_profile(&snapshot, &model_id(MODEL), &CEILING, ContextChoice::Auto)
        else {
            panic!("expected a does-not-fit refusal");
        };
        assert_eq!(
            message,
            format!(
                "{MODEL} needs 1.7 GB more memory than this computer can provide, even for a 32K context"
            )
        );
    }

    #[test]
    fn a_fitting_load_serves_its_assessed_context() {
        let ServedProfile::Served(served) = served_profile(
            &snapshot(MODEL, fits(262_144, 65_536)),
            &model_id(MODEL),
            &CEILING,
            ContextChoice::Auto,
        ) else {
            panic!("expected the served profile");
        };
        assert_eq!(served, ServingProfile { context_length: 65_536 });
        // While a context-choice change is revalidating, the stale Auto verdict must not admit a load.
        assert!(matches!(
            served_profile(
                &snapshot(MODEL, fits(262_144, 65_536)),
                &model_id(MODEL),
                &CEILING,
                ContextChoice::Fixed { tokens: 24_576 },
            ),
            ServedProfile::Assessing
        ));
    }

    #[test]
    fn hidden_serving_target_respects_fixed_context_cap_and_preserves_auto() {
        let id = model_id(MODEL);
        let standalone = ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone {
                package: test_package("target-v1"),
            },
            profile: ServingProfile { context_length: 131_072 },
        };
        let auto_target = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        let resolved_auto = hidden_serving_target(
            auto_target.clone(),
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        assert_eq!(resolved_auto.configuration.profile.context_length, 131_072);

        let fixed_choice = ContextChoice::Fixed { tokens: 32_768 };
        let fixed_target = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::None,
            fixed_choice,
        );
        let resolved_fixed = hidden_serving_target(
            fixed_target,
            DrafterChoice::None,
            fixed_choice,
        );
        assert_eq!(resolved_fixed.configuration.profile.context_length, 32_768);

        // Fixed context above native limit is clamped to the model's profile ceiling.
        let clamped_choice = ContextChoice::Fixed { tokens: 262_144 };
        let clamped_target = residency_target(
            id,
            standalone,
            DrafterChoice::None,
            clamped_choice,
        );
        let resolved_clamped = hidden_serving_target(
            clamped_target,
            DrafterChoice::None,
            clamped_choice,
        );
        assert_eq!(resolved_clamped.configuration.profile.context_length, 131_072);
    }

    #[test]
    fn a_load_waits_for_its_assessment() {
        let pending = |snapshot: &ModelAssessmentsSnapshot| {
            matches!(
                served_profile(snapshot, &model_id(MODEL), &CEILING, ContextChoice::Auto),
                ServedProfile::Assessing
            )
        };
        assert!(pending(&snapshot_in(MODEL, serde_json::json!({ "_tag": "Assessing" }))));
        assert!(pending(&snapshot("hf:test/other/other-q4.gguf", does_not_fit(262_144, 1))));
        // A verdict for another profile only, with no assessment to come, leaves nothing to wait
        // for; nor does a failed one.
        assert!(matches!(
            served_profile(
                &snapshot(MODEL, does_not_fit(131_072, 1)),
                &model_id(MODEL),
                &CEILING,
                ContextChoice::Auto,
            ),
            ServedProfile::Unassessed
        ));
        assert!(matches!(
            served_profile(
                &snapshot_in(MODEL, serde_json::json!({ "_tag": "Dropped" })),
                &model_id(MODEL),
                &CEILING,
                ContextChoice::Auto,
            ),
            ServedProfile::Unassessed
        ));
    }

    #[test]
    fn an_unsupported_model_without_a_profile_is_refused_at_every_ceiling() {
        let snapshot = snapshot(MODEL, serde_json::json!({
            "_tag": "Unsupported",
            "reasons": [],
            "detail": "cannot read model header",
        }));
        assert!(matches!(
            served_profile(&snapshot, &model_id(MODEL), &CEILING, ContextChoice::Auto),
            ServedProfile::Refused(_)
        ));
    }

    #[test]
    fn a_load_the_engine_cannot_run_is_refused_with_its_reasons() {
        let snapshot = snapshot(
            MODEL,
            serde_json::json!({
                "_tag": "Unsupported",
                "profile": { "contextLength": 131_072 },
                "reasons": [{ "_tag": "Architecture", "architecture": "deepseek4" }],
                "detail": "no family recognizes deepseek4",
            }),
        );
        assert!(matches!(
            served_profile(&snapshot, &model_id(MODEL), &CEILING, ContextChoice::Auto),
            ServedProfile::Unassessed
        ));
        let ServedProfile::Refused(InventoryError::ModelUnsupported { message, reasons }) =
            served_profile(
                &snapshot,
                &model_id(MODEL),
                &ServingProfile { context_length: 131_072 },
                ContextChoice::Auto,
            )
        else {
            panic!("expected an unsupported refusal");
        };
        assert_eq!(
            message,
            format!("Magnitude can't run {MODEL}: no family recognizes deepseek4")
        );
        assert_eq!(
            serde_json::to_value(&reasons).unwrap(),
            serde_json::json!([{ "_tag": "Architecture", "architecture": "deepseek4" }])
        );
    }

    #[test]
    fn contexts_read_as_people_name_them() {
        assert_eq!(context_size(32_768), "32K");
        assert_eq!(context_size(262_144), "256K");
        assert_eq!(context_size(40_960), "40K");
        assert_eq!(context_size(8_000), "8000-token");
    }

    #[test]
    fn shortfalls_read_as_the_clients_show_them() {
        assert_eq!(memory_size(1_000), "0.1 MB");
        assert_eq!(memory_size(359_000_000), "342.4 MB");
        assert_eq!(memory_size(1_825_361_000), "1.7 GB");
        assert_eq!(memory_size(3_758_096_384), "3.5 GB");
    }

    fn weights(completed_bytes: u64, total_bytes: u64) -> LoadProgress {
        LoadProgress::ImportingWeights {
            completed_bytes,
            total_bytes,
        }
    }

    #[test]
    fn a_tuning_load_fills_half_tuning_then_half_weights() {
        let mut progression = LoadProgression::default();
        let steps = [
            LoadProgress::Preparing,
            LoadProgress::Tuning {
                completed: 0,
                total: 100,
            work: None,
            measured_configurations: 0,
            formed_programs: 0,
            },
            LoadProgress::Tuning {
                completed: 50,
                total: 100,
            work: None,
            measured_configurations: 0,
            formed_programs: 0,
            },
            weights(0, 1000),
            weights(500, 1000),
            weights(1000, 1000),
            LoadProgress::Finalizing,
        ];
        let reported = steps
            .into_iter()
            .map(|progress| {
                let (stage, fraction, _) = progression.advance(progress).unwrap();
                (stage, fraction)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            reported,
            [
                (ModelLoadStage::Preparing, 0.0),
                (ModelLoadStage::Optimizing, 0.0),
                (ModelLoadStage::Optimizing, 0.25),
                (ModelLoadStage::LoadingWeights, 0.5),
                (ModelLoadStage::LoadingWeights, 0.75),
                (ModelLoadStage::LoadingWeights, 1.0),
                (ModelLoadStage::Finalizing, 1.0),
            ]
        );
    }

    /// A first load is three workers in turn. The Prepare worker's compiling and tuning fill the
    /// first half; the second Load worker's own preparation advances cleanly into `initializing`
    /// rather than staying on `optimizing` or returning to `preparing`.
    #[test]
    fn the_load_worker_continues_where_the_prepare_worker_ended() {
        let mut progression = LoadProgression::default();
        // The Load worker that ends unprepared, then the Prepare worker.
        progression.advance(LoadProgress::Preparing);
        progression.advance(LoadProgress::Preparing);
        assert_eq!(
            progression.advance(LoadProgress::Compiling { completed: 0, total: 100 }),
            Some((
                ModelLoadStage::Compiling,
                0.0,
                Some(ModelLoadDetails::Compiling {
                    compiled_programs: 0,
                    total_programs: 100,
                }),
            ))
        );
        assert_eq!(
            progression.advance(LoadProgress::Compiling { completed: 100, total: 100 }),
            Some((
                ModelLoadStage::Compiling,
                0.25,
                Some(ModelLoadDetails::Compiling {
                    compiled_programs: 100,
                    total_programs: 100,
                }),
            ))
        );
        assert_eq!(
            progression
                .advance(LoadProgress::Tuning {
                    completed: 100,
                    total: 100,
                    work: None,
                    measured_configurations: 12,
                    formed_programs: 24,
                })
                .map(|(stage, fraction, _)| (stage, fraction)),
            Some((ModelLoadStage::Optimizing, 0.5))
        );
        // The second Load worker's Preparing immediately transitions to Initializing; its
        // subsequent explicit Initializing does not duplicate the report.
        assert_eq!(
            progression.advance(LoadProgress::Preparing),
            Some((ModelLoadStage::Initializing, 0.5, None))
        );
        assert_eq!(progression.advance(LoadProgress::Initializing), None);
        assert_eq!(
            progression.advance(weights(500, 1000)).map(|(stage, fraction, _)| (stage, fraction)),
            Some((ModelLoadStage::LoadingWeights, 0.75))
        );
        // No tuning was reported (warm load): Preparing -> Initializing -> LoadingWeights -> Finalizing.
        let mut progression = LoadProgression::default();
        assert_eq!(
            progression.advance(LoadProgress::Preparing),
            Some((ModelLoadStage::Preparing, 0.0, None))
        );
        assert_eq!(progression.advance(LoadProgress::Preparing), None);
        assert_eq!(
            progression.advance(LoadProgress::Initializing),
            Some((ModelLoadStage::Initializing, 0.0, None))
        );
        assert_eq!(
            progression.advance(weights(500, 1000)).map(|(stage, fraction, _)| (stage, fraction)),
            Some((ModelLoadStage::LoadingWeights, 0.5))
        );
        // Surprise cache miss during warm probe: Preparing -> Initializing -> Prepare worker's
        // Preparing is ignored (no backward bounce) -> Compiling -> Optimizing -> Initializing.
        let mut progression = LoadProgression::default();
        assert_eq!(
            progression.advance(LoadProgress::Preparing),
            Some((ModelLoadStage::Preparing, 0.0, None))
        );
        assert_eq!(
            progression.advance(LoadProgress::Initializing),
            Some((ModelLoadStage::Initializing, 0.0, None))
        );
        assert_eq!(progression.advance(LoadProgress::Preparing), None);
        assert_eq!(
            progression.advance(LoadProgress::Compiling { completed: 50, total: 100 }).map(|(s, f, _)| (s, f)),
            Some((ModelLoadStage::Compiling, 0.125))
        );
    }

    #[test]
    fn a_load_without_tuning_fills_with_weights() {
        let mut progression = LoadProgression::default();
        progression.advance(LoadProgress::Preparing);
        assert_eq!(
            progression.advance(weights(250, 1000)).map(|(stage, fraction, _)| (stage, fraction)),
            Some((ModelLoadStage::LoadingWeights, 0.25))
        );
    }

    #[test]
    fn progress_reports_in_bounded_steps_and_never_regresses() {
        let mut progression = LoadProgression::default();
        progression.advance(weights(0, 100_000));
        // Less than a report step within the same stage is not reported.
        assert_eq!(progression.advance(weights(100, 100_000)), None);
        assert_eq!(
            progression.advance(weights(1000, 100_000)).map(|(stage, fraction, _)| (stage, fraction)),
            Some((ModelLoadStage::LoadingWeights, 0.01))
        );
        // A unit found unexpectedly to search raises the tuning total; the fraction holds.
        let mut progression = LoadProgression::default();
        progression.advance(LoadProgress::Tuning {
            completed: 50,
            total: 100,
            work: None,
            measured_configurations: 0,
            formed_programs: 0,
        });
        assert_eq!(
            progression.advance(LoadProgress::Tuning {
                completed: 60,
                total: 200,
            work: None,
            measured_configurations: 0,
            formed_programs: 0,
            }),
            None
        );
    }

    fn test_insufficient_memory() -> PreviewError {
        PreviewError::InsufficientMemory {
            store: seismic::StoreIdentity::HostRam,
            memory: magnitude_engine::error::InsufficientMemory {
                required: 8 << 30,
                available: 4 << 30,
            },
        }
    }

    #[tokio::test(start_paused = true)]
    async fn preview_with_settle_retries_shortage_after_recent_release_and_succeeds() {
        let released = tokio::time::Instant::now();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let result = preview_with_settle(Some(released), || {
            let attempts = std::sync::Arc::clone(&attempts);
            async move {
                let n = attempts.fetch_add(1, Ordering::AcqRel) + 1;
                if n < 4 {
                    Err(test_insufficient_memory())
                } else {
                    Ok("planned")
                }
            }
        })
        .await;
        assert_eq!(result.expect("succeeds once memory settles"), "planned");
        assert_eq!(attempts.load(Ordering::Acquire), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn preview_with_settle_does_not_retry_without_recent_release_or_on_other_errors() {
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let result: Result<(), PreviewError> = preview_with_settle(None, || {
            let attempts = std::sync::Arc::clone(&attempts);
            async move {
                attempts.fetch_add(1, Ordering::AcqRel);
                Err(test_insufficient_memory())
            }
        })
        .await;
        assert!(matches!(result, Err(PreviewError::InsufficientMemory { .. })));
        assert_eq!(attempts.load(Ordering::Acquire), 1);

        let released = tokio::time::Instant::now();
        tokio::time::advance(POST_RELEASE_MEMORY_SETTLE + std::time::Duration::from_millis(1)).await;
        let expired_attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let expired: Result<(), PreviewError> = preview_with_settle(Some(released), || {
            let attempts = std::sync::Arc::clone(&expired_attempts);
            async move {
                attempts.fetch_add(1, Ordering::AcqRel);
                Err(test_insufficient_memory())
            }
        })
        .await;
        assert!(matches!(expired, Err(PreviewError::InsufficientMemory { .. })));
        assert_eq!(expired_attempts.load(Ordering::Acquire), 1);

        let recent = tokio::time::Instant::now();
        let other_attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let other: Result<(), PreviewError> = preview_with_settle(Some(recent), || {
            let attempts = std::sync::Arc::clone(&other_attempts);
            async move {
                attempts.fetch_add(1, Ordering::AcqRel);
                Err(PreviewError::Internal {
                    reason: "bad config".into(),
                })
            }
        })
        .await;
        assert!(matches!(other, Err(PreviewError::Internal { .. })));
        assert_eq!(other_attempts.load(Ordering::Acquire), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn preview_with_settle_gives_up_when_shortage_persists_past_window() {
        let released = tokio::time::Instant::now();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let result: Result<(), PreviewError> = preview_with_settle(Some(released), || {
            let attempts = std::sync::Arc::clone(&attempts);
            async move {
                attempts.fetch_add(1, Ordering::AcqRel);
                Err(test_insufficient_memory())
            }
        })
        .await;
        assert!(matches!(result, Err(PreviewError::InsufficientMemory { .. })));
        assert!(attempts.load(Ordering::Acquire) > 1);
        assert!(released.elapsed() >= POST_RELEASE_MEMORY_SETTLE);
    }

    struct HangingShutdownWorker {
        answered: std::sync::atomic::AtomicBool,
        connection_closed: std::sync::atomic::AtomicBool,
        exited: std::sync::atomic::AtomicBool,
        shutdown_calls: AtomicU64,
        terminate_calls: AtomicU64,
    }

    impl HangingShutdownWorker {
        fn new(answered: bool) -> Self {
            Self {
                answered: std::sync::atomic::AtomicBool::new(answered),
                connection_closed: std::sync::atomic::AtomicBool::new(false),
                exited: std::sync::atomic::AtomicBool::new(false),
                shutdown_calls: AtomicU64::new(0),
                terminate_calls: AtomicU64::new(0),
            }
        }
    }

    impl ResidencyWorker for HangingShutdownWorker {
        fn pid(&self) -> Option<u32> {
            None
        }

        fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
            #[cfg(unix)]
            use std::os::unix::process::ExitStatusExt;
            #[cfg(windows)]
            use std::os::windows::process::ExitStatusExt;
            Ok(self
                .exited
                .load(Ordering::Acquire)
                .then(|| std::process::ExitStatus::from_raw(0)))
        }

        fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
            self.terminate_calls.fetch_add(1, Ordering::AcqRel);
            self.exited.store(true, Ordering::Release);
            Ok(())
        }

        fn shutdown(&self) {
            self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
        }

        fn answered_shutdown(&self) -> bool {
            self.answered.load(Ordering::Acquire)
        }

        fn connection_closed(&self) -> bool {
            self.connection_closed.load(Ordering::Acquire)
        }

        fn loss(&self, error: &dyn std::fmt::Display) -> String {
            error.to_string()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn release_worker_process_skips_shutdown_on_self_unload_and_force_kills_at_post_answer_bound() {
        // Self-unload: already answered `Unloaded` on entry -> skips redundant `shutdown()` and
        // waits the full `POST_ANSWER_EXIT` bound before force-killing.
        let worker = HangingShutdownWorker::new(true);
        let (_tx, mut rx) = tokio::sync::watch::channel(false);
        let start = tokio::time::Instant::now();
        release_worker_process(&worker, false, &mut rx)
            .await
            .expect("worker force-killed and retired");
        assert_eq!(worker.shutdown_calls.load(Ordering::Acquire), 0);
        assert_eq!(worker.terminate_calls.load(Ordering::Acquire), 1);
        assert!(start.elapsed() >= POST_ANSWER_EXIT);

        // Even with `interrupt_immediately = true`, a self-unloaded worker still gets the full
        // `POST_ANSWER_EXIT` bound for OS process / kernel BO teardown.
        let fast_worker = HangingShutdownWorker::new(true);
        let (_tx2, mut rx2) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        release_worker_process(&fast_worker, true, &mut rx2)
            .await
            .expect("interrupted self-unloaded worker force-killed at post-answer bound");
        assert_eq!(fast_worker.shutdown_calls.load(Ordering::Acquire), 0);
        assert_eq!(fast_worker.terminate_calls.load(Ordering::Acquire), 1);
        assert!(start.elapsed() >= POST_ANSWER_EXIT);
    }

    #[tokio::test(start_paused = true)]
    async fn release_worker_process_interrupted_shortens_only_pre_answer_wait() {
        // Worker never answers shutdown: `interrupt_immediately` shortens pre-answer kill to
        // `INTERRUPTED_ANSWER`, whereas a non-interrupted release waits `GRACEFUL_EXIT`.
        let unresponsive_fast = HangingShutdownWorker::new(false);
        let (_tx, mut rx) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        release_worker_process(&unresponsive_fast, true, &mut rx)
            .await
            .expect("unresponsive worker killed promptly");
        assert_eq!(unresponsive_fast.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(unresponsive_fast.terminate_calls.load(Ordering::Acquire), 1);
        assert!(start.elapsed() >= INTERRUPTED_ANSWER);
        assert!(start.elapsed() < GRACEFUL_EXIT);

        let unresponsive_graceful = HangingShutdownWorker::new(false);
        let (_tx2, mut rx2) = tokio::sync::watch::channel(false);
        let start = tokio::time::Instant::now();
        release_worker_process(&unresponsive_graceful, false, &mut rx2)
            .await
            .expect("unresponsive worker killed at graceful bound");
        assert_eq!(unresponsive_graceful.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(unresponsive_graceful.terminate_calls.load(Ordering::Acquire), 1);
        assert!(start.elapsed() >= GRACEFUL_EXIT);
        assert!(start.elapsed() < POST_ANSWER_EXIT);

        // Interruption arriving mid-wait before `Unloaded` shortens the pre-answer deadline to
        // `INTERRUPTED_ANSWER` from the interruption point.
        let escalated_unresponsive = HangingShutdownWorker::new(false);
        let (tx_esc, mut rx_esc) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let _ = tx_esc.send(true);
        });
        let start = tokio::time::Instant::now();
        release_worker_process(&escalated_unresponsive, false, &mut rx_esc)
            .await
            .expect("escalated unresponsive worker killed promptly");
        assert_eq!(escalated_unresponsive.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(escalated_unresponsive.terminate_calls.load(Ordering::Acquire), 1);
        assert!(start.elapsed() >= std::time::Duration::from_millis(50) + INTERRUPTED_ANSWER);
        assert!(start.elapsed() < GRACEFUL_EXIT);

        // Worker answers shutdown quickly, then takes longer than `GRACEFUL_EXIT` (3s) in OS
        // exit_group / GPU BO teardown while `interrupted` is asserted both before and after the
        // answer: must NOT be killed before `POST_ANSWER_EXIT`.
        let slow_os_exit = Arc::new(HangingShutdownWorker::new(false));
        let (tx3, mut rx3) = tokio::sync::watch::channel(false);
        let worker_bg = Arc::clone(&slow_os_exit);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            worker_bg.answered.store(true, Ordering::Release);
            let _ = tx3.send(true);
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            worker_bg.exited.store(true, Ordering::Release);
        });
        release_worker_process(slow_os_exit.as_ref(), true, &mut rx3)
            .await
            .expect("clean exit within POST_ANSWER_EXIT");
        assert_eq!(slow_os_exit.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(slow_os_exit.terminate_calls.load(Ordering::Acquire), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn release_worker_process_does_not_kill_worker_that_exits_promptly_after_answering() {
        let worker = Arc::new(HangingShutdownWorker::new(false));
        let (_tx, mut rx) = tokio::sync::watch::channel(false);
        let worker_bg = Arc::clone(&worker);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            worker_bg.answered.store(true, Ordering::Release);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            worker_bg.exited.store(true, Ordering::Release);
        });
        release_worker_process(worker.as_ref(), false, &mut rx)
            .await
            .expect("clean exit");
        assert_eq!(worker.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(worker.terminate_calls.load(Ordering::Acquire), 0);
    }

    /// Issue #696 (Bug 2C): for a lost worker whose IPC connection is already
    /// closed (without `Unloaded`), `release_worker_process` must skip
    /// `shutdown()` and skip the 500 ms `INTERRUPTED_ANSWER` wait, terminating
    /// immediately; and for an already-exited worker, it must return immediately
    /// with 0 `shutdown()` and 0 `terminate()` calls.
    #[tokio::test(start_paused = true)]
    async fn release_worker_process_skips_shutdown_and_wait_on_lost_or_exited_worker() {
        // Case 1: Connection already closed (`WorkerLost`), process still alive.
        let lost_worker = HangingShutdownWorker::new(false);
        lost_worker.connection_closed.store(true, Ordering::Release);
        let (_tx, mut rx) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        release_worker_process(&lost_worker, true, &mut rx)
            .await
            .expect("lost worker terminated immediately");
        assert_eq!(lost_worker.shutdown_calls.load(Ordering::Acquire), 0);
        assert_eq!(lost_worker.terminate_calls.load(Ordering::Acquire), 1);
        assert!(
            start.elapsed() < std::time::Duration::from_millis(50),
            "lost worker must not sleep INTERRUPTED_ANSWER (500ms), elapsed {:?}",
            start.elapsed()
        );

        // Case 2: Process already exited (e.g. SIGKILL / SIGABRT) before release starts.
        let exited_worker = HangingShutdownWorker::new(false);
        exited_worker.exited.store(true, Ordering::Release);
        let (_tx2, mut rx2) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        release_worker_process(&exited_worker, true, &mut rx2)
            .await
            .expect("already-exited worker reaped immediately");
        assert_eq!(exited_worker.shutdown_calls.load(Ordering::Acquire), 0);
        assert_eq!(exited_worker.terminate_calls.load(Ordering::Acquire), 0);
        assert_eq!(start.elapsed(), std::time::Duration::ZERO);
    }

    /// Issue #807 (Part B): when a killed worker stays unreapable (e.g. macOS
    /// `?E` / `P_WEXIT` stuck in kernel/driver teardown), `release_worker_process`
    /// must bound the post-kill wait by `POST_KILL_REAP` and return
    /// `worker_retirement_failed` instead of looping forever in `Releasing`.
    #[tokio::test(start_paused = true)]
    async fn release_worker_process_bounds_post_kill_reap_and_returns_retirement_failed_for_unreapable_worker() {
        struct UnreapableWorker {
            connection_closed: std::sync::atomic::AtomicBool,
            exited: std::sync::atomic::AtomicBool,
            terminate_calls: AtomicU64,
        }
        impl ResidencyWorker for UnreapableWorker {
            fn pid(&self) -> Option<u32> {
                Some(7777)
            }
            fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
                #[cfg(unix)]
                use std::os::unix::process::ExitStatusExt;
                #[cfg(windows)]
                use std::os::windows::process::ExitStatusExt;
                Ok(self
                    .exited
                    .load(Ordering::Acquire)
                    .then(|| std::process::ExitStatus::from_raw(9)))
            }
            fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
                self.terminate_calls.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            fn shutdown(&self) {}
            fn answered_shutdown(&self) -> bool {
                false
            }
            fn connection_closed(&self) -> bool {
                self.connection_closed.load(Ordering::Acquire)
            }
            fn process_exiting_reason(&self) -> Option<String> {
                Some("inference worker process 7777 is exiting in kernel teardown (P_WEXIT)".to_owned())
            }
            fn loss(&self, error: &dyn std::fmt::Display) -> String {
                error.to_string()
            }
        }

        // Case 1: Already-lost unreapable worker terminates immediately and
        // returns `worker_retirement_failed` after `POST_KILL_REAP`.
        let lost_unreapable = UnreapableWorker {
            connection_closed: std::sync::atomic::AtomicBool::new(true),
            exited: std::sync::atomic::AtomicBool::new(false),
            terminate_calls: AtomicU64::new(0),
        };
        let (_tx, mut rx) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        let err = release_worker_process(&lost_unreapable, true, &mut rx)
            .await
            .expect_err("unreapable worker must fail retirement at POST_KILL_REAP");
        assert_eq!(lost_unreapable.terminate_calls.load(Ordering::Acquire), 1);
        assert_eq!(err.code(), "worker_retirement_failed");
        assert!(err.retryable());
        assert!(err.message().contains("P_WEXIT"), "{}", err.message());
        assert!(start.elapsed() >= POST_KILL_REAP);
        assert!(start.elapsed() < POST_KILL_REAP + std::time::Duration::from_secs(1));

        // Case 2: Unresponsive unreapable worker fails after `INTERRUPTED_ANSWER + POST_KILL_REAP`.
        let hung_unreapable = UnreapableWorker {
            connection_closed: std::sync::atomic::AtomicBool::new(false),
            exited: std::sync::atomic::AtomicBool::new(false),
            terminate_calls: AtomicU64::new(0),
        };
        let (_tx2, mut rx2) = tokio::sync::watch::channel(true);
        let start = tokio::time::Instant::now();
        let err2 = release_worker_process(&hung_unreapable, true, &mut rx2)
            .await
            .expect_err("hung unreapable worker must fail retirement after kill + POST_KILL_REAP");
        assert_eq!(hung_unreapable.terminate_calls.load(Ordering::Acquire), 1);
        assert_eq!(err2.code(), "worker_retirement_failed");
        assert!(start.elapsed() >= INTERRUPTED_ANSWER + POST_KILL_REAP);
        assert!(start.elapsed() < INTERRUPTED_ANSWER + POST_KILL_REAP + std::time::Duration::from_secs(1));

        // Case 3: Slow-to-reap worker that IS reaped within `POST_KILL_REAP` succeeds cleanly.
        let slow_reap = Arc::new(UnreapableWorker {
            connection_closed: std::sync::atomic::AtomicBool::new(true),
            exited: std::sync::atomic::AtomicBool::new(false),
            terminate_calls: AtomicU64::new(0),
        });
        let bg = Arc::clone(&slow_reap);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            bg.exited.store(true, Ordering::Release);
        });
        let (_tx3, mut rx3) = tokio::sync::watch::channel(true);
        release_worker_process(slow_reap.as_ref(), true, &mut rx3)
            .await
            .expect("worker reaped within POST_KILL_REAP must succeed");
        assert_eq!(slow_reap.terminate_calls.load(Ordering::Acquire), 1);
    }

    fn test_package(id: &str) -> magnitude_service_contracts::models::ModelPackage {
        magnitude_service_contracts::models::ModelPackage {
            id: ModelPackageId(id.to_owned()),
            source: magnitude_service_contracts::models::ModelPackageSource::Local {
                path: std::path::PathBuf::from(format!("/models/{id}")),
            },
            files: Vec::new(),
            relationships: Vec::new(),
            properties: magnitude_service_contracts::models::ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "q4_k_m".to_owned(),
                quantization_name: "Q4_K_M".to_owned(),
                architecture: "test".to_owned(),
                maximum_context_length: Some(65_536),
                intrinsic_model_id: Some(id.to_owned()),
                intrinsic_quality_id: None,
            },
        }
    }

    #[test]
    fn residency_target_sets_stable_auto_key_only_for_auto_choice_and_tracks_target_and_profile() {
        let id = model_id(MODEL);
        let target_v1 = test_package("target-v1");
        let target_v2 = test_package("target-v2");
        let draft = test_package("draft-v1");
        let profile_32k = ServingProfile { context_length: 32_768 };
        let profile_64k = ServingProfile { context_length: 65_536 };

        let standalone = ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone {
                package: target_v1.clone(),
            },
            profile: profile_32k.clone(),
        };
        let drafted = ModelServingConfiguration {
            bundle: ServableModelBundle::SpeculativeDecoding {
                target: target_v1.clone(),
                draft_source: magnitude_service_contracts::models::SpeculativeDraftSource::Separate {
                    draft: draft.clone(),
                },
                method: magnitude_service_contracts::models::SpeculativeMethod::DFlash,
            },
            profile: profile_32k.clone(),
        };

        let auto_plain = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        let auto_drafted = residency_target(
            id.clone(),
            drafted.clone(),
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        assert_ne!(auto_plain.configuration_key, auto_drafted.configuration_key);
        assert!(auto_plain.stable_auto_key.is_some());
        assert_eq!(auto_plain.stable_auto_key, auto_drafted.stable_auto_key);
        assert!(auto_plain.matches(&auto_drafted));
        assert!(auto_drafted.matches(&auto_plain));

        // Explicit DrafterChoice::None / Reference with Fixed context clears stable_auto_key so
        // explicit user changes replace a differently-configured resident immediately; even with
        // ContextChoice::Auto, changing drafter choice changes the key tag so mismatched bundles
        // never reuse.
        let fixed_32k = ContextChoice::Fixed { tokens: 32_768 };
        let explicit_none_fixed = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::None,
            fixed_32k,
        );
        assert!(explicit_none_fixed.stable_auto_key.is_none());
        assert!(!auto_drafted.matches(&explicit_none_fixed));
        assert!(
            auto_plain.matches(&explicit_none_fixed),
            "identical concrete bundle still matches"
        );

        let explicit_none_auto_ctx = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::None,
            ContextChoice::Auto,
        );
        assert!(explicit_none_auto_ctx.stable_auto_key.is_some());
        assert!(!auto_drafted.matches(&explicit_none_auto_ctx));

        let explicit_ref_fixed = residency_target(
            id.clone(),
            drafted.clone(),
            DrafterChoice::Reference {
                reference: magnitude_service_contracts::models::DrafterReference::Embedded,
            },
            fixed_32k,
        );
        assert!(explicit_ref_fixed.stable_auto_key.is_none());
        assert!(!auto_plain.matches(&explicit_ref_fixed));

        // Explicit context switch (Auto -> Fixed) invalidates stable_auto_key so a stepped-down
        // Auto instance is replaced immediately when the user pins a fixed context.
        let auto_drafter_fixed_ctx = residency_target(
            id.clone(),
            standalone.clone(),
            DrafterChoice::Auto,
            fixed_32k,
        );
        assert_ne!(auto_plain.stable_auto_key, auto_drafter_fixed_ctx.stable_auto_key);
        assert!(!auto_drafted.matches(&auto_drafter_fixed_ctx));

        // Under Auto context, a resolved context shift (32K -> 64K) keeps matching the ready
        // instance (preventing spurious Replacement reloads when background assessment refinishes
        // or live headroom shifts), whereas under Fixed context a context change invalidates
        // `stable_auto_key` immediately. Target package changes always invalidate it.
        let auto_64k = residency_target(
            id.clone(),
            ModelServingConfiguration {
                profile: profile_64k.clone(),
                ..standalone.clone()
            },
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        assert!(auto_plain.matches(&auto_64k));

        let auto_drafter_fixed_64k = residency_target(
            id.clone(),
            ModelServingConfiguration {
                profile: profile_64k,
                ..standalone
            },
            DrafterChoice::Auto,
            ContextChoice::Fixed { tokens: 65_536 },
        );
        assert!(!auto_drafter_fixed_ctx.matches(&auto_drafter_fixed_64k));

        let auto_v2 = residency_target(
            id,
            ModelServingConfiguration {
                bundle: ServableModelBundle::Standalone { package: target_v2 },
                profile: profile_32k,
            },
            DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        assert!(!auto_plain.matches(&auto_v2));
    }

    #[test]
    fn of11_served_profile_waits_on_stale_drafter_verdict() {
        use magnitude_service_contracts::models::{
            DrafterVerdict, SpeculativeDraftSource, SpeculativeMethod,
        };
        let id = model_id(MODEL);
        let standalone = ServableModelBundle::Standalone {
            package: test_package("target-v1"),
        };
        let mtp = ServableModelBundle::SpeculativeDecoding {
            target: test_package("target-v1"),
            draft_source: SpeculativeDraftSource::Embedded,
            method: SpeculativeMethod::Mtp,
        };
        let dflash = ServableModelBundle::SpeculativeDecoding {
            target: test_package("target-v1"),
            draft_source: SpeculativeDraftSource::Separate {
                draft: test_package("draft-v1"),
            },
            method: SpeculativeMethod::DFlash2,
        };
        let snapshot_with_drafter = |drafter: DrafterVerdict, served_ctx: u32| {
            let mut assessment = fits(CEILING.context_length, served_ctx);
            assessment["drafter"] = serde_json::to_value(drafter).expect("serialize drafter");
            snapshot(MODEL, assessment)
        };
        // Stale Standalone verdict (DrafterVerdict::None) must NOT be accepted for MTP bundle.
        let stale_none = snapshot_with_drafter(DrafterVerdict::None, 65_536);
        assert!(matches!(
            served_profile_for_bundle(&stale_none, &id, &CEILING, ContextChoice::Auto, Some(&mtp)),
            ServedProfile::Assessing
        ));
        // Stale DFlash2 verdict must NOT be accepted for MTP or Standalone bundles.
        let stale_dflash = snapshot_with_drafter(
            DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash2,
                memory_bytes: 1_000_000,
            },
            131_072,
        );
        assert!(matches!(
            served_profile_for_bundle(&stale_dflash, &id, &CEILING, ContextChoice::Auto, Some(&mtp)),
            ServedProfile::Assessing
        ));
        assert!(matches!(
            served_profile_for_bundle(
                &stale_dflash,
                &id,
                &CEILING,
                ContextChoice::Auto,
                Some(&standalone)
            ),
            ServedProfile::Assessing
        ));
        // Matching MTP verdict is accepted immediately.
        let fresh_mtp = snapshot_with_drafter(
            DrafterVerdict::Bound {
                method: SpeculativeMethod::Mtp,
                memory_bytes: 1_000_000,
            },
            65_536,
        );
        assert!(matches!(
            served_profile_for_bundle(&fresh_mtp, &id, &CEILING, ContextChoice::Auto, Some(&mtp)),
            ServedProfile::Served(ServingProfile {
                context_length: 65_536
            })
        ));
        // Matching DFlash2 verdict is accepted for DFlash2 bundle.
        assert!(matches!(
            served_profile_for_bundle(
                &stale_dflash,
                &id,
                &CEILING,
                ContextChoice::Auto,
                Some(&dflash)
            ),
            ServedProfile::Served(ServingProfile {
                context_length: 131_072
            })
        ));
    }

    #[test]
    fn of11_auto_context_change_must_not_trigger_replacement() {
        let id = model_id(MODEL);
        let target = test_package("target-v1");
        let draft = test_package("draft-v1");
        let cfg_192k = ModelServingConfiguration {
            bundle: ServableModelBundle::SpeculativeDecoding {
                target: target.clone(),
                draft_source: magnitude_service_contracts::models::SpeculativeDraftSource::Separate {
                    draft: draft.clone(),
                },
                method: magnitude_service_contracts::models::SpeculativeMethod::DFlash2,
            },
            profile: ServingProfile { context_length: 196_608 },
        };
        let cfg_128k = ModelServingConfiguration {
            profile: ServingProfile { context_length: 131_072 },
            ..cfg_192k.clone()
        };
        let explicit_ref = DrafterChoice::Reference {
            reference: magnitude_service_contracts::models::DrafterReference::Embedded,
        };
        // Both targets have ContextChoice::Auto and identical user-pinned drafter:
        // a background refinish/revalidation changing Auto served context from 192K to 128K
        // must NOT cause ready.matches(incoming) == false (spurious Replacement reload).
        let loaded = residency_target(id.clone(), cfg_192k, explicit_ref.clone(), ContextChoice::Auto);
        let incoming = residency_target(id, cfg_128k, explicit_ref, ContextChoice::Auto);
        assert!(
            loaded.matches(&incoming),
            "O2 BUG-3: Auto context change (192K -> 128K) must keep matching ready instance without Replacement"
        );
    }

    #[test]
    fn live_fallback_configurations_steps_down_auto_context_before_shedding_auto_drafter_and_respects_pins() {
        let target_pkg = test_package("target-v1");
        let draft_pkg = test_package("draft-v1");
        let drafted_256k = ModelServingConfiguration {
            bundle: ServableModelBundle::SpeculativeDecoding {
                target: target_pkg.clone(),
                draft_source: magnitude_service_contracts::models::SpeculativeDraftSource::Separate {
                    draft: draft_pkg,
                },
                method: magnitude_service_contracts::models::SpeculativeMethod::DFlash2,
            },
            profile: ServingProfile {
                context_length: 262_144,
            },
        };

        // 1. (Auto drafter, Auto context): step down Auto context keeping DFlash2 down to 32K
        //    FIRST, and only then shed DFlash2 to Standalone across 256K..32K.
        let auto_both = live_fallback_configurations(
            &drafted_256k,
            &DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        let drafted_part: Vec<u32> = auto_both
            .iter()
            .take_while(|c| matches!(c.bundle, ServableModelBundle::SpeculativeDecoding { .. }))
            .map(|c| c.profile.context_length)
            .collect();
        let standalone_part: Vec<u32> = auto_both
            .iter()
            .skip(drafted_part.len())
            .map(|c| {
                assert!(
                    matches!(c.bundle, ServableModelBundle::Standalone { .. }),
                    "all post-shed candidates must be Standalone"
                );
                c.profile.context_length
            })
            .collect();
        assert_eq!(
            drafted_part,
            vec![196_608, 131_072, 98_304, 65_536, 49_152, 32_768],
            "must preserve Auto DFlash2 and step down Auto context down to 32K first"
        );
        assert_eq!(
            standalone_part,
            vec![
                262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 24_576, 16_384,
                12_288, 8_192, 4_096,
            ],
            "only after 32K+DFlash2 fails may Auto DFlash2 be shed to Standalone, followed by tight-fit < 32K rungs"
        );

        // 2. (Pinned drafter, Auto context): step down Auto context, NEVER shed pinned drafter.
        let pinned_drafter = DrafterChoice::Reference {
            reference: magnitude_service_contracts::models::DrafterReference::Embedded,
        };
        let pinned_drafter_cands =
            live_fallback_configurations(&drafted_256k, &pinned_drafter, ContextChoice::Auto);
        assert!(
            pinned_drafter_cands
                .iter()
                .all(|c| matches!(c.bundle, ServableModelBundle::SpeculativeDecoding { .. })),
            "pinned drafter must never be shed"
        );
        assert_eq!(
            pinned_drafter_cands
                .iter()
                .map(|c| c.profile.context_length)
                .collect::<Vec<_>>(),
            vec![
                196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 24_576, 16_384, 12_288, 8_192,
                4_096,
            ]
        );

        // 3. (Auto drafter, Fixed context): NEVER drop Fixed context; only shed Auto drafter at
        //    that exact fixed context.
        let fixed_256k = ContextChoice::Fixed { tokens: 262_144 };
        let fixed_ctx_cands =
            live_fallback_configurations(&drafted_256k, &DrafterChoice::Auto, fixed_256k);
        assert_eq!(fixed_ctx_cands.len(), 1);
        assert!(matches!(
            fixed_ctx_cands[0].bundle,
            ServableModelBundle::Standalone { .. }
        ));
        assert_eq!(fixed_ctx_cands[0].profile.context_length, 262_144);

        // 4. (Pinned drafter, Fixed context) or (None drafter, Fixed context): zero fallbacks.
        assert!(
            live_fallback_configurations(&drafted_256k, &pinned_drafter, fixed_256k).is_empty()
        );
        assert!(
            live_fallback_configurations(&drafted_256k, &DrafterChoice::None, fixed_256k)
                .is_empty()
        );
    }

    /// Cold load arriving while the startup measurement job holds the device still preempts the
    /// job (`served.py` `preempted=True`), settles standing prices, and refreshes an `Auto`
    /// drafter target to the measured bundle before spawning its load worker.
    #[tokio::test]
    async fn cold_load_during_startup_job_preempts_settles_prices_and_refreshes_auto_target() {
        use std::sync::atomic::AtomicBool;
        let device = DeviceLock::default();
        let (_tx, measurement) = test_measurement(TestRecords::Pending);
        let stored = Arc::new(AtomicBool::new(false));
        let preempted_job = Arc::new(AtomicBool::new(false));
        let loaded_bundle = Arc::new(std::sync::Mutex::new(String::new()));

        // Startup measurement job holds the device before the cold load arrives.
        let mut startup_job = device.try_job().expect("startup measurement job takes device");
        let job_task = tokio::spawn({
            let device = device.clone();
            let stored = Arc::clone(&stored);
            let preempted_job = Arc::clone(&preempted_job);
            async move {
                // 1. Preempted by the incoming cold load's `acquire_device`.
                startup_job.preempted().await;
                preempted_job.store(true, Ordering::Release);
                drop(startup_job);
                // 2. Load hits PricesPending and calls settle_prices -> job runs again and stores
                //    standing prices.
                let mut changes = device.changes();
                let second_job = loop {
                    if let Some(job) = device.try_job() {
                        break job;
                    }
                    changes.changed().await;
                };
                stored.store(true, Ordering::Release);
                drop(second_job);
            }
        });

        let outcome = run_priced(
            || {
                let priced = stored.load(Ordering::Acquire);
                async move {
                    if priced {
                        Ok("pending-preview")
                    } else {
                        Err(PreviewError::PricesPending {
                            reason: "standing prices missing".into(),
                            pending: sample_pending_prices(),
                        })
                    }
                }
            },
            || settle_prices(&device, &measurement, async { Ok(()) }),
            || {
                let device = device.clone();
                async move {
                    let share = match device.try_share() {
                        Some(share) => share,
                        None => device.share().await,
                    };
                    Ok::<_, ModelOperationFailure>(share)
                }
            },
            drop,
            (),
            |_preview, _share, ()| {
                let stored = Arc::clone(&stored);
                let loaded_bundle = Arc::clone(&loaded_bundle);
                async move {
                    // Refresh Auto drafter decision after standing prices settled, before worker spawn.
                    let bundle = if stored.load(Ordering::Acquire) {
                        "standalone-measured"
                    } else {
                        "drafted-pending"
                    };
                    *loaded_bundle.lock().unwrap() = bundle.to_owned();
                    Ok::<_, PricedFailure<ModelOperationFailure, ()>>(bundle)
                }
            },
        )
        .await
        .expect("cold load succeeds");

        job_task.await.expect("measurement job task finished");
        assert!(
            preempted_job.load(Ordering::Acquire),
            "cold load must still preempt the running startup measurement job"
        );
        assert_eq!(outcome.0, "standalone-measured");
        assert_eq!(*loaded_bundle.lock().unwrap(), "standalone-measured");
    }

    #[test]
    fn explicit_magnitude_id_classification_separates_namespaces_from_generic_aliases() {
        assert!(is_explicit_magnitude_id("hf:owner/repo/model.gguf"));
        assert!(is_explicit_magnitude_id("hf:malformed"));
        assert!(is_explicit_magnitude_id("local:my-model-q4:0123456789ab"));
        assert!(is_explicit_magnitude_id("local:malformed"));

        assert!(!is_explicit_magnitude_id("local"));
        assert!(!is_explicit_magnitude_id("local-model"));
        assert!(!is_explicit_magnitude_id("default"));
        assert!(!is_explicit_magnitude_id("auto"));
        assert!(!is_explicit_magnitude_id("claude-sonnet-4-5"));
        assert!(!is_explicit_magnitude_id("gpt-4o"));
    }

    #[test]
    fn model_not_found_messages_include_loaded_and_available_models() {
        let model_a: ModelId = "hf:owner/repo-a/model-a.gguf".parse().unwrap();
        let model_b: ModelId = "hf:owner/repo-b/model-b.gguf".parse().unwrap();

        let explicit_miss = format_model_not_found(
            Some("hf:owner/missing/file.gguf"),
            Some(&model_a),
            &[model_a.clone(), model_b.clone()],
            true,
        );
        assert!(explicit_miss.contains("Model 'hf:owner/missing/file.gguf' is not installed."));
        assert!(explicit_miss.contains("Currently loaded: hf:owner/repo-a/model-a.gguf."));
        assert!(explicit_miss.contains("Available models: hf:owner/repo-a/model-a.gguf, hf:owner/repo-b/model-b.gguf."));

        let multi_unloaded = format_model_not_found(
            Some("local-model"),
            None,
            &[model_a.clone(), model_b.clone()],
            false,
        );
        assert!(multi_unloaded.contains("Model 'local-model' not found: no model is currently loaded, and 2 models are available"));
        assert!(multi_unloaded.contains("hf:owner/repo-a/model-a.gguf"));
        assert!(multi_unloaded.contains("hf:owner/repo-b/model-b.gguf"));

        let omitted_empty = format_model_not_found(None, None, &[], false);
        assert!(omitted_empty.contains("No model specified and no models are loaded or available for inference."));

        let named_empty = format_model_not_found(Some("local-model"), None, &[], false);
        assert!(named_empty.contains("Model 'local-model' not found: no models are loaded or available for inference."));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn of8_b2_dense_force_streamed_unsupported_falls_back_along_ladder() {
        use magnitude_service_contracts::models::{
            LocalModelsConfiguration, ModelRoot, ModelRootKind,
        };
        use magnitude_service_models::{
            InventoryConfig, ManagedModelStore, ModelDomainResolver, RecommendableModelCatalog,
        };

        let temp = tempfile::tempdir().expect("tempdir");
        let models_folder = temp.path().join("user-models");
        std::fs::create_dir_all(&models_folder).expect("create user-models");

        // Write a tiny valid dense Llama GGUF (supports Whole, unstreamable -> PlanError::Unstreamed).
        let model_path = models_folder.join("dense-llama-Q8_0.gguf");
        crate::assessment::candidates::hub_tests::write_test_dense_llama(&model_path);

        let mut config = InventoryConfig::with_roots(
            temp.path().join("store"),
            temp.path().join("cache"),
        )
        .expect("inventory config");
        config.local_models = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                kind: ModelRootKind::Folder,
                path: models_folder,
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        };
        let store = Arc::new(
            ManagedModelStore::open(
                config,
                Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX)),
            )
            .await
            .expect("open store"),
        );
        store.ensure_model_inventory().await.expect("scan inventory");
        let catalog = RecommendableModelCatalog {
            models: Vec::new(),
            diagnostics: Vec::new(),
        };
        let resolver = ModelDomainResolver::new(Arc::clone(&store), catalog);
        let local = resolver.local_models_snapshot().expect("local snapshot");
        let model_id = local.models[0].model_id.clone();
        let mut initial_config = resolver
            .serving_configuration(&model_id)
            .expect("serving config");
        initial_config.profile.context_length = 65_536;

        let kernels_dir = temp.path().join("kernels");
        let configurations = Arc::new(ResolvedConfigurations::new(
            Arc::clone(&store),
            kernels_dir.clone(),
            magnitude_executor::platform::ReleaseRate::of_machine(None),
            crate::assessment::environment::ServingDevice::of(seismic::ExecutorSelector::HostCpu),
            Default::default(),
        ));
        let initial_resolved = Arc::new(
            configurations
                .resolve(&initial_config)
                .await
                .expect("resolve dense model"),
        );
        let catalog_devices = Arc::new(Devices::discover(&[]).expect("discover devices"));
        let structure = magnitude_engine::assessment::AssessmentStructure::discover(
            &catalog_devices,
            magnitude_executor::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            None,
            magnitude_executor::platform::ReleaseRate::of_machine(None),
            crate::assessment::environment::serving_policy(),
            magnitude_engine::options::standard_service_limits(),
        )
        .expect("cpu structure");
        // Seed deterministic CPU executor costs so `manifest.preview(&catalog)` prices the plan
        // (reaching `PlanForm::Whole` -> `force_streamed` -> `PlanError::Unstreamed`).
        {
            use magnitude_executor::assessment::{ExecutorCosts, StoredCosts};
            use seismic::measure::{Record, RecordStore, Timing};
            let records = magnitude_executor::KernelCache::measurement_records(&kernels_dir);
            let cpu_exec = &structure.selected.info;
            while let StoredCosts::Missing(key) = ExecutorCosts::stored(
                &catalog_devices.topology(),
                cpu_exec,
                &records,
            )
            .expect("stored costs")
            {
                RecordStore::store(
                    &records,
                    &key,
                    &Record::Measured(Timing {
                        median: 1e-3,
                        interval: None,
                        samples: 1,
                    }),
                )
                .expect("store fixed cost");
            }
        }
        let setup = magnitude_engine::assessment::AssessmentSetup {
            structure: Arc::new(structure),
            measurements: magnitude_engine::assessment::Measurements::Pending(
                magnitude_executor::assessment::PendingPrices::standing(
                    magnitude_executor::assessment::PointRequest::Costs(
                        magnitude_executor::assessment::CostWalk::Required,
                    ),
                ),
            ),
        };
        let (_tx, measurement) = tokio::sync::watch::channel(MeasurementStatus::stored(setup));
        let environment = ResidencyEnvironment {
            models: store,
            model_variants: resolver,
            configurations,
            assessor: None,
            catalog: catalog_devices,
            idle_timeout: Arc::new(std::sync::RwLock::new(None)),
            launcher: WorkerLauncher::current().expect("worker launcher"),
            device: DeviceLock::default(),
            measurement,
            instance_id_namespace: "of8-test".to_owned(),
        };

        // Dense 8B model cannot run `PlanForm::Streamed` (`PlanError::Unstreamed` ->
        // `PreviewError::Unsupported`). `resolve_live_preview(..., force_streamed_initial=true)`
        // must treat `Unsupported` cleanly as "unstreamable" and step down the fallback ladder
        // instead of aborting with `Err(PreviewError::Unsupported)`.
        let live = resolve_live_preview(
            &environment,
            &initial_config,
            initial_resolved,
            &DrafterChoice::Auto,
            ContextChoice::Auto,
            None,
            true,
        )
        .await
        .expect("dense model force_streamed must fall through to fallback ladder instead of aborting with Unsupported");
        assert!(live.adapted);
        assert!(
            live.configuration.profile.context_length < 65_536,
            "expected context step-down below 65536, got {}",
            live.configuration.profile.context_length
        );
    }

    #[test]
    fn of8_b7_live_fallback_includes_below_32k_and_text_only_projector_rescue() {
        use magnitude_service_contracts::models::{ModelFile, ModelFileId, ModelFileRole};

        let mut vlm_pkg = test_package("vlm-target");
        vlm_pkg.files = vec![
            ModelFile {
                id: ModelFileId("weights".to_owned()),
                path: std::path::PathBuf::from("model.gguf"),
                role: ModelFileRole::Weights,
                size_bytes: 4_000_000_000,
                tensor_storage_bytes: Some(4_000_000_000),
                sha256: "a".repeat(64),
            },
            ModelFile {
                id: ModelFileId("projector".to_owned()),
                path: std::path::PathBuf::from("mmproj-BF16.gguf"),
                role: ModelFileRole::Projector,
                size_bytes: 1_000_000_000,
                tensor_storage_bytes: Some(1_000_000_000),
                sha256: "b".repeat(64),
            },
        ];
        let vlm_64k = ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone { package: vlm_pkg },
            profile: ServingProfile {
                context_length: 65_536,
            },
        };
        let fallbacks = live_fallback_configurations(
            &vlm_64k,
            &DrafterChoice::Auto,
            ContextChoice::Auto,
        );
        let has_projector = |config: &ModelServingConfiguration| match &config.bundle {
            ServableModelBundle::Standalone { package }
            | ServableModelBundle::SpeculativeDecoding { target: package, .. } => package
                .files
                .iter()
                .any(|file| file.role == ModelFileRole::Projector),
        };
        let with_proj_ctxs: Vec<u32> = fallbacks
            .iter()
            .take_while(|c| has_projector(c))
            .map(|c| c.profile.context_length)
            .collect();
        let text_only_ctxs: Vec<u32> = fallbacks
            .iter()
            .skip(with_proj_ctxs.len())
            .map(|c| {
                assert!(
                    !has_projector(c),
                    "text-only rescue tail must come strictly after with-projector rungs"
                );
                c.profile.context_length
            })
            .collect();

        assert_eq!(
            with_proj_ctxs,
            vec![49_152, 32_768, 24_576, 16_384, 12_288, 8_192, 4_096],
            "must try >= 32K tiers first, then tight-fit < 32K rungs before dropping projector"
        );
        assert_eq!(
            text_only_ctxs,
            vec![65_536, 49_152, 32_768, 24_576, 16_384, 12_288, 8_192, 4_096],
            "must append text-only (ProjectorSelection::Disabled) rescue tail when initial bundle has projector"
        );
    }

    #[test]
    fn of8_b7_served_profile_admits_tight_fit_and_projector_or_drafter_fallback() {
        // 1. DoesNotFit with verified tightFitContext (< 32K) under Auto must NOT hard-refuse.
        let tight_fit_snapshot = snapshot(
            MODEL,
            serde_json::json!({
                "_tag": "DoesNotFit",
                "profile": { "contextLength": 262_144 },
                "shortfall": { "contextLength": 32_768 },
                "assessmentId": "assessment",
                "memory": [],
                "limitingResource": "gpu",
                "deficitBytes": 500_000_000,
                "projector": { "_tag": "None" },
                "drafter": { "_tag": "None" },
                "tightFitContext": { "tokens": 16_384 }
            }),
        );
        match served_profile(
            &tight_fit_snapshot,
            &model_id(MODEL),
            &CEILING,
            ContextChoice::Auto,
        ) {
            ServedProfile::Served(profile) => assert_eq!(profile.context_length, 16_384),
            other => panic!(
                "DoesNotFit with tightFitContext(16K) under Auto must serve 16K instead of hard-refusing, got {:?}",
                std::mem::discriminant(&other)
            ),
        }

        // 2. DoesNotFit without tightFitContext but with a Bound projector must NOT hard-refuse
        //    before live fallback gets a chance to rescue text-only.
        let projector_snapshot = snapshot(
            MODEL,
            serde_json::json!({
                "_tag": "DoesNotFit",
                "profile": { "contextLength": 262_144 },
                "shortfall": { "contextLength": 32_768 },
                "assessmentId": "assessment",
                "memory": [],
                "limitingResource": "gpu",
                "deficitBytes": 500_000_000,
                "projector": { "_tag": "Bound" },
                "drafter": { "_tag": "None" }
            }),
        );
        assert!(
            !matches!(
                served_profile(
                    &projector_snapshot,
                    &model_id(MODEL),
                    &CEILING,
                    ContextChoice::Auto,
                ),
                ServedProfile::Refused(_)
            ),
            "DoesNotFit with Bound projector must proceed to live fallback instead of premature hard-refusal"
        );

        // 3. BUG-O4-1: Fixed-context DoesNotFit (e.g. user pinned 1024K) must NOT claim
        //    "even for a 1024K context" as if 1024K were a minimum floor; it must suggest
        //    reducing context (and cite tightFitContext when present).
        let fixed_1m = ContextChoice::Fixed { tokens: 1_048_576 };
        let fixed_snapshot = snapshot_in(
            MODEL,
            serde_json::json!({
                "_tag": "Assessed",
                "contextChoice": { "_tag": "Fixed", "tokens": 1_048_576 },
                "capabilities": {
                    "vision": false, "tools": true, "structuredOutput": true,
                    "reasoning": { "supported": false, "efforts": [] },
                },
                "templateFingerprint": "template",
                "profiles": [{
                    "_tag": "DoesNotFit",
                    "profile": { "contextLength": 1_048_576 },
                    "shortfall": { "contextLength": 1_048_576 },
                    "assessmentId": "assessment",
                    "memory": [],
                    "limitingResource": "gpu",
                    "deficitBytes": 858_680_000,
                    "projector": { "_tag": "None" },
                    "drafter": { "_tag": "None" },
                    "tightFitContext": { "tokens": 524_288 }
                }],
            }),
        );
        let ServedProfile::Refused(InventoryError::DoesNotFit(fixed_msg)) = served_profile(
            &fixed_snapshot,
            &model_id(MODEL),
            &ServingProfile { context_length: 1_048_576 },
            fixed_1m,
        ) else {
            panic!("fixed 1M DoesNotFit with no sheddable drafter/projector must still refuse");
        };
        assert!(
            !fixed_msg.contains("even for a 1024K context"),
            "fixed-context refusal must not say 'even for a 1024K context': {fixed_msg}"
        );
        assert!(
            fixed_msg.contains("512K"),
            "fixed-context refusal should hint the fitting 512K tightFitContext: {fixed_msg}"
        );
    }
}

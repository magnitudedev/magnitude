//! Live-swappable model-store runtime for the inference service.
//!
//! Every store-bound subsystem (`ManagedModelStore`, `Devices`, `ServedVolumes`, `HardwareInventory`,
//! `ServiceMachine`, `ManagedModelDownloads`, `ModelInstances`, `ModelAssessor`,
//! `ManagedModelAssessments`, `ManagedModelCandidates`, `HuggingFaceDiscovery`, and
//! `ServiceModels`) is constructed immutably inside [`StoreRuntime`]. Switching the model storage
//! root validates the new folder while the current runtime keeps serving, verifies no model is
//! loaded or downloading, cleanly shuts down the old runtime, starts a fresh [`StoreRuntime`] on
//! the new root (preserving Hugging Face credentials and local-models configuration), swaps it
//! atomically inside [`SwappableRuntime`], and pivots every SSE watch stream with immediate
//! invalidation across all resource topics.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::Context;
use futures_util::StreamExt as _;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use magnitude_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
use magnitude_executor::platform::ReleaseRate;
use magnitude_service_api::ModelInstanceController;
use magnitude_service_contracts::models::{
    CandidateInspection, CandidateInspectionProgressSink, CandidateInspectionRequest,
    ContextCandidatesRequest, ContextCandidatesResponse, ContextChoice, DrafterCandidatesRequest,
    DrafterCandidatesResponse, DrafterPruning, ExploreCatalog, ExploreResponse, LocalModelRemoval,
    LocalModels, LocalModelsConfiguration, LocalModelsResponse, ModelAssessment, ModelAssessments,
    ModelAssessmentsInvalidation, ModelAssessmentsSnapshot, ModelCandidate, ModelCandidates,
    ModelDomainInvalidation, ModelDownload, ModelDownloadId, ModelDownloadState, ModelDownloads,
    ModelDownloadsInvalidation, ModelDownloadsResponse, ModelId, ModelInstance, ModelInstanceId,
    ModelInstanceLifecycle, ModelInstancesInvalidation, ModelInstancesSnapshot, ModelLoadPlan,
    StartModelDownloadRequest, StartModelDownloadResponse,
};
use magnitude_service_contracts::{
    DeviceSelectionMode, HardwareBackendDiagnostic, HardwareDeviceController,
    HardwareDeviceSelection, HardwareDiagnosticSource, HardwareMemoryLimits,
    HardwareMemoryLimitsController, HardwareProvider, HardwareSnapshot, HardwareStoreMemoryLimit,
    HuggingFaceCredential, HuggingFaceModelCatalog, HuggingFaceModelSearchRequest,
    HuggingFaceModelSearchResults, HuggingFaceRepositoryCheck, HuggingFaceRepositoryCheckRequest,
    HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot, InventoryError, ModelIdleTimeout,
    ModelIdleTimeoutController, ModelStoreController, ModelStoreLocation,
    SetHardwareDevicesRequest, SetModelStoreRequest,
};
use magnitude_service_models::lineage::CatalogLineage;
use magnitude_service_models::{
    HuggingFaceDiscovery, InventoryConfig, ManagedModelDownloads, ManagedModelServices,
    ManagedModelStore, ModelDomainResolver, ReleaseCatalog, managed_model_services,
};
use magnitude_service_utils::owner::Owner;
use magnitude_serving::{BoundInvocation, HostChat, LoadProgress, ModelLookup, ServedModels, ServingError};
use tokio::sync::{Mutex, watch};

use crate::assessment::assessor::{EngineHeaderVerdicts, ModelAssessor};
use crate::assessment::candidates::{ManagedModelCandidates, engine_architectures};
use crate::assessment::environment::{AssessmentEnvironment, ServingDevice, assessment_structure};
use crate::assessment::measurement::{self, MeasurementStatus, ServiceMachine, StoredRecords as _};
use crate::assessment::{HostDevice, ManagedModelAssessments};
use crate::configurations::{LoadBounds, ResolvedConfigurations};
use crate::device_lock::DeviceLock;
use crate::hardware::HardwareInventory;
use crate::model_store::{ServedStore, ServedVolumes, open_served_store};
use crate::residency::controller::{ModelInstances, ResidencyEnvironment};
use crate::serving::ServiceModels;
use crate::worker_process::WorkerLauncher;

#[cfg(test)]
struct SwapTestHooks {
    after_shutdown_entered: Arc<tokio::sync::Notify>,
    after_shutdown_release: Arc<tokio::sync::Notify>,
    fail_next_activation: std::sync::atomic::AtomicBool,
}

/// Immutable server-wide configuration shared across every [`StoreRuntime`] generation.
#[derive(Clone)]
pub struct StoreRuntimeConfig {
    pub cache_root: PathBuf,
    pub release_catalog: Arc<ReleaseCatalog>,
    pub worker_launcher: WorkerLauncher,
    pub bounds: LoadBounds,
    pub instance_id: String,
    /// Initial duration a ready instance with no lease stays resident; `None` disables idle unloading.
    pub idle_timeout: Option<std::time::Duration>,
}

/// One complete, immutable store-bound inference service runtime.
pub struct StoreRuntime {
    inventory: Arc<ManagedModelStore>,
    model_downloads: Arc<ManagedModelDownloads>,
    model_variants: Arc<ModelDomainResolver>,
    model_services: ManagedModelServices,
    assessments: Arc<ManagedModelAssessments>,
    candidates: Arc<ManagedModelCandidates>,
    instances: Arc<ModelInstances>,
    hardware: Arc<HardwareInventory>,
    serving_device: ServingDevice,
    catalog: Arc<seismic::Devices>,
    volumes: ServedVolumes,
    limit_diagnostics: Vec<HardwareBackendDiagnostic>,
    measurement: watch::Receiver<MeasurementStatus>,
    hugging_face: Arc<HuggingFaceDiscovery>,
    serving: Arc<ServiceModels>,
    measurement_shutdown_tx: Arc<watch::Sender<bool>>,
    measurement_owner: Mutex<Option<Owner>>,
    resume_task: std::sync::Mutex<Option<Owner>>,
}

/// Validated store and assessment structure built BEFORE shutting down the active
/// [`StoreRuntime`].
///
/// Building this opens no GPU executor, spawns no worker processes, and does not run the
/// CPU-heavy cost-graph retrace yet, so validation failures leave the active runtime untouched
/// while avoiding blocking-pool starvation against the outgoing runtime's assessment pool.
struct PreparedStructure {
    inventory: Arc<ManagedModelStore>,
    catalog: Arc<seismic::Devices>,
    volumes: ServedVolumes,
    kernels: PathBuf,
    storage: PathBuf,
    release: ReleaseRate,
    serving_device: ServingDevice,
    structure: Arc<AssessmentStructure>,
    model_downloads: Arc<ManagedModelDownloads>,
    limit_diagnostics: Vec<HardwareBackendDiagnostic>,
}

type SettledMeasurementKey = (seismic::Revision, seismic::ExecutorSelector, PathBuf, PathBuf);

impl PreparedStructure {
    async fn build(
        served: ServedStore,
        existing_downloads: Option<Arc<ManagedModelDownloads>>,
        hub_token: Option<String>,
        device_preference: Option<SetHardwareDevicesRequest>,
        limit_diagnostics: Vec<HardwareBackendDiagnostic>,
    ) -> anyhow::Result<Self> {
        let ServedStore {
            store: inventory,
            devices: catalog,
            volumes,
        } = served;
        if let Some(token) = hub_token {
            inventory
                .configure_hub_credential(Some(token))
                .context("failed to restore Hugging Face credential")?;
        }
        let kernels = inventory.derived_cache().kernel_directory();
        let storage = inventory.root().to_owned();
        let release = ReleaseRate::of_machine(Some((kernels.as_path(), &*catalog.topology())));
        let (serving_device, structure) = {
            let catalog = Arc::clone(&catalog);
            let kernels = kernels.clone();
            magnitude_service_utils::blocking::run(move || {
                let serving_device =
                    ServingDevice::select_with(&catalog, device_preference.as_ref())?;
                let structure = Arc::new(assessment_structure(
                    &catalog,
                    &serving_device,
                    Some(kernels.as_path()),
                )?);
                anyhow::Ok((serving_device, structure))
            })
            .await
            .context("failed to establish the assessment structure")?
        };
        let model_downloads = match existing_downloads {
            Some(downloads) => downloads,
            None => Arc::new(
                ManagedModelDownloads::open(inventory.clone())
                    .await
                    .context("failed to initialize model downloads")?,
            ),
        };
        Ok(Self {
            inventory,
            catalog,
            volumes,
            kernels,
            storage,
            release,
            serving_device,
            structure,
            model_downloads,
            limit_diagnostics,
        })
    }

    async fn activate(
        self,
        config: &StoreRuntimeConfig,
        idle_timeout: Arc<RwLock<Option<std::time::Duration>>>,
        reused_measurements: Option<Measurements>,
        initial_instances_revision: u64,
        initial_local_generation: u64,
    ) -> anyhow::Result<StoreRuntime> {
        let Self {
            inventory,
            catalog,
            volumes,
            kernels,
            storage,
            release,
            serving_device,
            structure,
            model_downloads,
            limit_diagnostics,
        } = self;
        let stored = match reused_measurements {
            Some(measurements) => AssessmentSetup {
                structure: Arc::clone(&structure),
                measurements,
            },
            None => {
                let structure = Arc::clone(&structure);
                let (kernels, storage) = (kernels.clone(), storage.clone());
                magnitude_service_utils::blocking::run(move || structure.stored(&kernels, &storage))
                    .await
            }
        };
        let assessment_environment = Arc::new(
            AssessmentEnvironment::new(Arc::clone(&stored.structure), stored.measurements.clone())
                .context("failed to establish the assessment environment")?,
        );
        let device = DeviceLock::default();
        let host = HostDevice::new(
            &device,
            serving_device.selector().backend() == seismic::BackendName::Cpu,
        );
        let (measurement_shutdown_tx, measurement_shutdown_rx) = watch::channel(false);
        let measurement_shutdown_tx = Arc::new(measurement_shutdown_tx);
        let (measurement, measurement_owner) = measurement::start(
            Arc::new(ServiceMachine::new(
                structure,
                config.worker_launcher.clone(),
                inventory.served_paths(),
                kernels.clone(),
                storage,
            )),
            stored,
            device.clone(),
            host.settled(),
            measurement_shutdown_rx,
        );
        let model_variants = ModelDomainResolver::with_initial_generation(
            inventory.clone(),
            config.release_catalog.catalog().clone(),
            initial_local_generation,
        );
        let assessor = Arc::new(ModelAssessor::new(
            inventory.clone(),
            model_variants.clone(),
            config.release_catalog.clone(),
            assessment_environment,
        ));
        let instances = ModelInstances::start_with_revision(
            ResidencyEnvironment {
                models: inventory.clone(),
                model_variants: model_variants.clone(),
                configurations: Arc::new(
                    ResolvedConfigurations::new(
                        inventory.clone(),
                        kernels,
                        release,
                        serving_device.clone(),
                        config.bounds,
                    )
                    .with_memory_limits((**catalog.memory_limits()).clone()),
                ),
                assessor: Some(assessor.clone()),
                catalog: catalog.clone(),
                idle_timeout,
                launcher: config.worker_launcher.clone(),
                device,
                measurement: measurement.clone(),
                instance_id_namespace: config.instance_id.clone(),
            },
            initial_instances_revision,
        );
        let instances = Arc::new(instances);
        let model_services = managed_model_services(
            model_variants.clone(),
            model_downloads.clone(),
            Arc::clone(&instances) as _,
            Arc::clone(&instances) as _,
        )
        .context("failed to initialize model domains")?;
        let architectures = engine_architectures();
        let lineage = CatalogLineage::new(inventory.clone(), config.release_catalog.catalog().clone());
        let candidates = ManagedModelCandidates::new(
            assessor.clone(),
            lineage.clone(),
            architectures.clone(),
            model_services.local.clone(),
            host.clone(),
        );
        candidates.start_enrichment(model_variants.clone());
        instances.attach_auto_drafter_settler(candidates.clone());
        model_downloads.set_model_acquisition(candidates.clone());
        let resume_task = magnitude_service_utils::owner::spawn("the requested downloads' resumption", {
            let downloads = model_downloads.clone();
            async move { downloads.resume_requested_downloads().await }
        });
        let assessments = ManagedModelAssessments::start_with_hydrator(
            assessor,
            model_services.explore.clone(),
            model_services.local.clone(),
            measurement.clone(),
            host,
            Some(candidates.clone()),
        );
        if config.bounds == LoadBounds::default() {
            instances.attach_assessments(assessments.clone());
        }
        let hugging_face = Arc::new(HuggingFaceDiscovery::new(
            inventory.clone(),
            architectures,
            Arc::new(EngineHeaderVerdicts),
            lineage,
            candidates.clone(),
            candidates.clone(),
        ));
        let hardware = Arc::new(
            HardwareInventory::new(
                Arc::clone(catalog.inventory()),
                volumes.clone(),
                serving_device.clone(),
                Arc::clone(&instances) as _,
            )
            .map_err(anyhow::Error::msg)?
            .with_diagnostics(limit_diagnostics.clone()),
        );
        let serving = Arc::new(ServiceModels::new((*instances).clone()));
        Ok(StoreRuntime {
            inventory,
            model_downloads,
            model_variants,
            model_services,
            assessments,
            candidates,
            instances,
            hardware,
            serving_device,
            catalog,
            volumes,
            limit_diagnostics,
            measurement,
            hugging_face,
            serving,
            measurement_shutdown_tx,
            measurement_owner: Mutex::new(Some(measurement_owner)),
            resume_task: std::sync::Mutex::new(Some(resume_task)),
        })
    }
}

impl StoreRuntime {
    fn inventory_config(
        config: &StoreRuntimeConfig,
        root: PathBuf,
        local_models: LocalModelsConfiguration,
    ) -> anyhow::Result<InventoryConfig> {
        let mut inventory_config = InventoryConfig::with_roots(root, config.cache_root.clone())
            .context("invalid model inventory configuration")?;
        inventory_config.local_models = local_models;
        inventory_config.catalog_models = config.release_catalog.catalog().models.clone();
        inventory_config.catalog_header_digests = config.release_catalog.file_header_digests();
        inventory_config.header_seed =
            Some(Arc::clone(&config.release_catalog) as Arc<dyn magnitude_service_models::HeaderSeed>);
        inventory_config.architectures = engine_architectures();
        inventory_config.scan_threads = seismic::threads::share();
        Ok(inventory_config)
    }

    async fn open_store(
        config: &StoreRuntimeConfig,
        root: PathBuf,
        local_models: LocalModelsConfiguration,
    ) -> anyhow::Result<ServedStore> {
        let inventory_config = Self::inventory_config(config, root, local_models)?;
        open_served_store(inventory_config).await
    }

    fn served_store(&self) -> ServedStore {
        ServedStore {
            store: Arc::clone(&self.inventory),
            devices: Arc::clone(&self.catalog),
            volumes: self.volumes.clone(),
        }
    }

    fn measurement_key(&self) -> SettledMeasurementKey {
        (
            self.catalog.topology().revision(),
            self.serving_device.selector(),
            self.inventory.derived_cache().kernel_directory(),
            self.inventory.root().to_path_buf(),
        )
    }

    /// Reuses the outgoing runtime's measurements when switching GPU selection on the exact same
    /// primary executor, topology revision, kernel cache, and model store, avoiding a redundant
    /// full cost-graph retrace.
    fn reusable_measurements(
        &self,
        candidate: &ServingDevice,
        kernels: &Path,
        storage: &Path,
    ) -> Option<Measurements> {
        if candidate.selector() != self.serving_device.selector()
            || kernels != self.inventory.derived_cache().kernel_directory().as_path()
            || storage != self.inventory.root()
        {
            return None;
        }
        let status = self.measurement.borrow();
        if status.measurements.structure.topology.revision() != self.catalog.topology().revision()
            || status.measurements.structure.selected.info.selector() != candidate.selector()
        {
            return None;
        }
        matches!(
            status.measurements.measurements,
            Measurements::Measured { .. } | Measurements::Pending(_)
        )
        .then(|| status.measurements.measurements.clone())
    }

    fn settled_measurements(&self) -> Option<(SettledMeasurementKey, Measurements)> {
        let status = self.measurement.borrow();
        matches!(
            status.measurements.measurements,
            Measurements::Measured { pending: false, .. }
        )
        .then(|| {
            (
                self.measurement_key(),
                status.measurements.measurements.clone(),
            )
        })
    }

    async fn start(
        config: &StoreRuntimeConfig,
        idle_timeout: Arc<RwLock<Option<std::time::Duration>>>,
        served: ServedStore,
        existing_downloads: Option<Arc<ManagedModelDownloads>>,
        initial_local_generation: u64,
        hub_token: Option<String>,
        device_preference: Option<SetHardwareDevicesRequest>,
        limit_diagnostics: Vec<HardwareBackendDiagnostic>,
    ) -> anyhow::Result<Self> {
        PreparedStructure::build(
            served,
            existing_downloads,
            hub_token,
            device_preference,
            limit_diagnostics,
        )
        .await?
        .activate(config, idle_timeout, None, 0, initial_local_generation)
        .await
    }

    /// Stops compute-bound subsystems (assessments, candidates, residency, measurement, and
    /// device-bound kernel optimizations) while leaving the model store and active file downloads
    /// running for handoff to a replacement compute runtime during `set_devices`.
    async fn shutdown_compute(&self) {
        let resume_task = self
            .resume_task
            .lock()
            .expect("resume task lock poisoned")
            .take();
        if let Some(task) = resume_task {
            task.abort();
            task.ended().await;
        }
        self.model_downloads.pause_optimizations().await;
        // Signal measurement shutdown before gracefully retiring resident workers: retiring a
        // worker releases `DeviceLock` and notifies `changes`, which would otherwise wake
        // `measurement::run()` into a blocking `read_stored()` pass before shutdown arrives.
        self.measurement_shutdown_tx.send_replace(true);
        self.assessments.shutdown();
        self.candidates.shutdown();
        self.instances.shutdown().await;
        if let Some(owner) = self.measurement_owner.lock().await.take() {
            owner.ended().await;
        }
    }

    /// Full teardown when the store itself is being closed (process exit or `set_root`). Cancels
    /// any active downloads without discarding partial files or persisted requests so checkpoints
    /// are flushed and repository locks are released cleanly.
    async fn shutdown(&self) {
        self.shutdown_compute().await;
        self.model_downloads.shutdown().await;
    }
}

/// RAII marker for the post-shutdown / pre-install swap window inside
/// [`SwappableRuntime::commit_swap`].
///
/// While active, `swapping` holds the monotonic instances snapshot revision served to polling
/// `instances()` callers while the outgoing runtime's residency actor is stopped and the
/// replacement runtime is activating (or recovering). Clearing via `Drop` ensures waiters can
/// never remain blocked on error or panic.
struct SwapGuard<'a> {
    swapping: &'a watch::Sender<Option<u64>>,
}

impl<'a> SwapGuard<'a> {
    fn enter(swapping: &'a watch::Sender<Option<u64>>, revision: u64) -> Self {
        swapping.send_replace(Some(revision));
        Self { swapping }
    }
}

impl Drop for SwapGuard<'_> {
    fn drop(&mut self) {
        self.swapping.send_if_modified(|state| state.take().is_some());
    }
}

struct SwappableRuntimeInner {
    config: StoreRuntimeConfig,
    /// Single owner for the live idle-unload timeout shared across every runtime generation.
    idle_timeout: Arc<RwLock<Option<std::time::Duration>>>,
    current: RwLock<Arc<StoreRuntime>>,
    swap_gate: Mutex<()>,
    /// `Some(mid_swap_revision)` while `commit_swap` has shut down `old` and has not yet
    /// installed the replacement (or recovered) runtime.
    swapping: watch::Sender<Option<u64>>,
    generation_tx: watch::Sender<u64>,
    generation_counter: AtomicU64,
    settled_measurements: std::sync::Mutex<std::collections::HashMap<SettledMeasurementKey, Measurements>>,
    floor_watcher_shutdown: watch::Sender<bool>,
    floor_watcher: Mutex<Option<Owner>>,
    #[cfg(test)]
    test_hooks: std::sync::Mutex<Option<Arc<SwapTestHooks>>>,
}

/// Facade over the active [`StoreRuntime`] that allows live-swapping the model store root or active
/// GPU selection without restarting the inference server or dropping SSE watchers.
#[derive(Clone)]
pub struct SwappableRuntime(Arc<SwappableRuntimeInner>);

impl SwappableRuntime {
    pub async fn start(
        config: StoreRuntimeConfig,
        initial_root: PathBuf,
        initial_local_models: LocalModelsConfiguration,
        initial_devices: Option<SetHardwareDevicesRequest>,
    ) -> anyhow::Result<Self> {
        Self::start_with_memory_limits(
            config,
            initial_root,
            initial_local_models,
            initial_devices,
            None,
        )
        .await
    }

    pub async fn start_with_memory_limits(
        config: StoreRuntimeConfig,
        initial_root: PathBuf,
        initial_local_models: LocalModelsConfiguration,
        initial_devices: Option<SetHardwareDevicesRequest>,
        initial_memory_limits: Option<HardwareMemoryLimits>,
    ) -> anyhow::Result<Self> {
        let idle_timeout = Arc::new(RwLock::new(config.idle_timeout));
        let mut served = StoreRuntime::open_store(&config, initial_root, initial_local_models).await?;
        let limit_diagnostics = if let Some(configured) = initial_memory_limits.as_ref() {
            let (clamped, diagnostics) =
                clamp_startup_memory_limits(&served.devices.topology(), configured);
            let next_inventory = Arc::new(served.devices.inventory().with_limits(clamped));
            served.devices = Arc::new(seismic::Devices::new(next_inventory));
            diagnostics
        } else {
            Vec::new()
        };
        let runtime = StoreRuntime::start(
            &config,
            Arc::clone(&idle_timeout),
            served,
            None,
            0,
            None,
            initial_devices,
            limit_diagnostics,
        )
        .await?;
        let (swapping, _) = watch::channel(None);
        let (generation_tx, _) = watch::channel(0u64);
        let (floor_watcher_shutdown, floor_watcher_shutdown_rx) = watch::channel(false);
        let swappable = Self(Arc::new(SwappableRuntimeInner {
            config,
            idle_timeout,
            current: RwLock::new(Arc::new(runtime)),
            swap_gate: Mutex::new(()),
            swapping,
            generation_tx,
            generation_counter: AtomicU64::new(0),
            settled_measurements: std::sync::Mutex::new(std::collections::HashMap::new()),
            floor_watcher_shutdown,
            floor_watcher: Mutex::new(None),
            #[cfg(test)]
            test_hooks: std::sync::Mutex::new(None),
        }));
        let watcher = swappable.spawn_floor_watcher(floor_watcher_shutdown_rx);
        *swappable.0.floor_watcher.lock().await = Some(watcher);
        Ok(swappable)
    }

    fn spawn_floor_watcher(&self, mut shutdown: watch::Receiver<bool>) -> Owner {
        enum WaitOutcome {
            Shutdown,
            GenerationChanged,
            MeasurementChanged,
            MeasurementClosed,
        }

        let weak = Arc::downgrade(&self.0);
        let mut generation = self.0.generation_tx.subscribe();
        let mut measurement = self.active().measurement.clone();
        magnitude_service_utils::owner::spawn(
            "the floor-probe disqualification watcher",
            async move {
                loop {
                    let check_now = {
                        let status = measurement.borrow();
                        status.unavailable_reason().is_some()
                            || status.measurements.stage() == measurement::Stage::Settled
                    };
                    if check_now {
                        let Some(inner) = weak.upgrade() else {
                            return;
                        };
                        SwappableRuntime(inner)
                            .recover_floor_disqualified_devices()
                            .await;
                    }
                    let outcome = tokio::select! {
                        biased;
                        _ = shutdown.wait_for(|shutting_down| *shutting_down) => WaitOutcome::Shutdown,
                        changed = generation.changed() => {
                            if changed.is_err() {
                                WaitOutcome::Shutdown
                            } else {
                                WaitOutcome::GenerationChanged
                            }
                        }
                        changed = measurement.changed() => {
                            if changed.is_err() {
                                WaitOutcome::MeasurementClosed
                            } else {
                                WaitOutcome::MeasurementChanged
                            }
                        }
                    };
                    match outcome {
                        WaitOutcome::Shutdown => return,
                        WaitOutcome::MeasurementChanged => {}
                        WaitOutcome::GenerationChanged => {
                            let Some(inner) = weak.upgrade() else {
                                return;
                            };
                            measurement = SwappableRuntime(inner).active().measurement.clone();
                        }
                        WaitOutcome::MeasurementClosed => {
                            // Outgoing runtime shut down during a swap; wait for the
                            // replacement generation or watcher shutdown.
                            let next = tokio::select! {
                                biased;
                                _ = shutdown.wait_for(|shutting_down| *shutting_down) => WaitOutcome::Shutdown,
                                changed = generation.changed() => {
                                    if changed.is_err() {
                                        WaitOutcome::Shutdown
                                    } else {
                                        WaitOutcome::GenerationChanged
                                    }
                                }
                            };
                            match next {
                                WaitOutcome::GenerationChanged => {
                                    let Some(inner) = weak.upgrade() else {
                                        return;
                                    };
                                    measurement =
                                        SwappableRuntime(inner).active().measurement.clone();
                                }
                                _ => return,
                            }
                        }
                    }
                }
            },
        )
    }

    /// Re-discover hardware and live-swap to fallback devices when any active
    /// serving executor fails a mandatory floor probe (e.g. `compute_numerics`
    /// or `logical_subgroup_ops`) during background first-boot probing (#717,
    /// #749, #757).
    async fn recover_floor_disqualified_devices(&self) {
        let _guard = self.0.swap_gate.lock().await;
        let old = self.active();
        let disqualified = {
            let topology = old.catalog.topology();
            let active = old.serving_device.active_selectors().to_vec();
            magnitude_service_utils::blocking::run(move || {
                disqualified_active_executors(&topology, &active, &*seismic::ProgramStore::user())
            })
            .await
        };
        if disqualified.is_empty() {
            return;
        }
        for (selector, reason) in &disqualified {
            tracing::warn!(
                device = %selector,
                reason = %reason,
                "active serving device failed mandatory floor probe; disqualifying and falling back"
            );
        }
        let refresh_result = {
            let inventory = Arc::clone(old.catalog.inventory());
            magnitude_service_utils::blocking::run(move || inventory.refresh()).await
        };
        if let Err(error) = refresh_result {
            tracing::error!(
                %error,
                "failed to refresh hardware topology after floor probe failure"
            );
            return;
        }
        let preference = old.serving_device.as_preference();
        let prepared = match PreparedStructure::build(
            old.served_store(),
            Some(Arc::clone(&old.model_downloads)),
            None,
            Some(preference),
            old.limit_diagnostics.clone(),
        )
        .await
        {
            Ok(prepared) => prepared,
            Err(error) => {
                tracing::error!(
                    %error,
                    "failed to prepare fallback runtime after floor probe disqualification"
                );
                return;
            }
        };
        if prepared.serving_device.active_selectors() == old.serving_device.active_selectors() {
            tracing::warn!(
                devices = ?old.serving_device.active_selectors(),
                "topology refresh after floor probe failure left active serving devices unchanged; skipping swap"
            );
            return;
        }
        let instances_snapshot = old.instances.instances().await.ok();
        if let Some(snapshot) = &instances_snapshot {
            for instance in &snapshot.instances {
                if matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Loading { .. } | ModelInstanceLifecycle::Ready { .. }
                ) {
                    let _ = old.instances.stop_instance(instance.id.clone()).await;
                }
            }
        }
        let final_revision = old
            .instances
            .instances()
            .await
            .map(|snapshot| snapshot.revision)
            .unwrap_or_else(|_| instances_snapshot.map_or(0, |snapshot| snapshot.revision));
        let previous_devices: Vec<String> = old
            .serving_device
            .active_selectors()
            .iter()
            .map(ToString::to_string)
            .collect();
        let next_devices: Vec<String> = prepared
            .serving_device
            .active_selectors()
            .iter()
            .map(ToString::to_string)
            .collect();
        match self
            .commit_swap(
                &old,
                prepared,
                false,
                true,
                final_revision,
                "Failed to switch to fallback device after floor probe failure",
            )
            .await
        {
            Ok(_) => {
                tracing::info!(
                    previous_devices = ?previous_devices,
                    fallback_devices = ?next_devices,
                    "switched serving runtime to fallback device after floor probe disqualification"
                );
            }
            Err(error) => {
                tracing::error!(
                    %error,
                    previous_devices = ?previous_devices,
                    fallback_devices = ?next_devices,
                    "failed to swap to fallback device after floor probe disqualification"
                );
            }
        }
    }

    fn active(&self) -> Arc<StoreRuntime> {
        Arc::clone(
            &self
                .0
                .current
                .read()
                .expect("swappable runtime lock poisoned"),
        )
    }

    /// Returns the active [`StoreRuntime`], waiting for any in-flight post-shutdown swap window
    /// to install the replacement runtime before returning. Zero-cost fast path when idle.
    async fn ready(&self) -> Arc<StoreRuntime> {
        if self.0.swapping.borrow().is_some() {
            let mut swapping = self.0.swapping.subscribe();
            let _ = swapping.wait_for(|state| state.is_none()).await;
        }
        self.active()
    }

    /// Runs a multi-step runtime mutation in a detached Tokio task so dropping the caller's HTTP
    /// request future can never cancel the operation mid-flight.
    fn run_detached<T, Fut>(fut: Fut) -> BoxFuture<'static, Result<T, InventoryError>>
    where
        T: Send + 'static,
        Fut: std::future::Future<Output = Result<T, InventoryError>> + Send + 'static,
    {
        Box::pin(async move {
            let handle = tokio::spawn(fut);
            handle.await.map_err(|error| {
                InventoryError::Internal(format!("runtime operation task panicked: {error}"))
            })?
        })
    }

    fn install(&self, next: StoreRuntime) -> Arc<StoreRuntime> {
        let next = Arc::new(next);
        *self
            .0
            .current
            .write()
            .expect("swappable runtime lock poisoned") = Arc::clone(&next);
        let next_generation = self
            .0
            .generation_counter
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        // Clear the swapping state after `current` is replaced and before notifying SSE
        // watchers so every waiter and reacting client immediately observes the new runtime.
        self.0
            .swapping
            .send_if_modified(|state| state.take().is_some());
        self.0.generation_tx.send_replace(next_generation);
        next
    }

    /// Shuts down `old`, activates `prepared`, and atomically installs it into `self.0.current`.
    ///
    /// When `reuse_downloads` is `true` (during `set_devices`), only compute-bound subsystems are
    /// shut down so in-flight downloads continue streaming uninterrupted on the single
    /// [`ManagedModelDownloads`] owner. When `false` (during `set_root`), the full store teardown
    /// cancels active downloads cleanly before switching roots.
    ///
    /// Running shutdown before cost-graph retracing frees all CPU cores from `old`'s background
    /// assessment pool and measurement worker. If activation fails after shutdown, this restarts a
    /// healthy runtime from `old`'s store and device preference so `self.0.current` is never left
    /// pointing at a shut-down runtime.
    async fn commit_swap(
        &self,
        old: &Arc<StoreRuntime>,
        prepared: PreparedStructure,
        allow_measurement_reuse: bool,
        reuse_downloads: bool,
        old_instances_revision: u64,
        failure_context: &str,
    ) -> Result<Arc<StoreRuntime>, InventoryError> {
        let mid_swap_revision = old_instances_revision.saturating_add(1);
        let next_revision = mid_swap_revision.saturating_add(1);
        let next_local_generation = if reuse_downloads {
            old.model_variants.local_generation().saturating_add(1)
        } else {
            0
        };
        let fallback_hub_token = old.inventory.hub_token();
        let fallback_device_preference = old.serving_device.as_preference();
        let _swap_guard = SwapGuard::enter(&self.0.swapping, mid_swap_revision);
        if reuse_downloads {
            old.shutdown_compute().await;
        } else {
            old.shutdown().await;
        }

        if let Some((key, settled)) = old.settled_measurements() {
            self.0
                .settled_measurements
                .lock()
                .expect("settled measurements lock poisoned")
                .insert(key, settled);
        }

        let reused_measurements = if allow_measurement_reuse {
            old.reusable_measurements(&prepared.serving_device, &prepared.kernels, &prepared.storage)
                .or_else(|| {
                    let key = (
                        prepared.catalog.topology().revision(),
                        prepared.serving_device.selector(),
                        prepared.kernels.clone(),
                        prepared.storage.clone(),
                    );
                    self.0
                        .settled_measurements
                        .lock()
                        .expect("settled measurements lock poisoned")
                        .get(&key)
                        .cloned()
                })
        } else {
            None
        };

        #[cfg(test)]
        let injected_failure = {
            let hooks = self
                .0
                .test_hooks
                .lock()
                .expect("test hooks lock poisoned")
                .clone();
            if let Some(hooks) = hooks {
                hooks.after_shutdown_entered.notify_one();
                hooks.after_shutdown_release.notified().await;
                hooks
                    .fail_next_activation
                    .swap(false, Ordering::AcqRel)
            } else {
                false
            }
        };
        #[cfg(not(test))]
        let injected_failure = false;

        let activated = if injected_failure {
            Err(anyhow::anyhow!("injected activation failure"))
        } else {
            prepared
                .activate(
                    &self.0.config,
                    Arc::clone(&self.0.idle_timeout),
                    reused_measurements,
                    next_revision,
                    next_local_generation,
                )
                .await
        };

        match activated {
            Ok(next) => Ok(self.install(next)),
            Err(error) => {
                tracing::error!(
                    %error,
                    context = failure_context,
                    "failed to activate next runtime after shutting down previous runtime; restoring previous configuration"
                );
                let reused = old.reusable_measurements(
                    &old.serving_device,
                    &old.inventory.derived_cache().kernel_directory(),
                    old.inventory.root(),
                );
                let fallback_downloads = reuse_downloads.then(|| Arc::clone(&old.model_downloads));
                match PreparedStructure::build(
                    old.served_store(),
                    fallback_downloads,
                    fallback_hub_token,
                    Some(fallback_device_preference),
                    old.limit_diagnostics.clone(),
                )
                .await
                {
                    Ok(recovered) => match recovered
                        .activate(
                            &self.0.config,
                            Arc::clone(&self.0.idle_timeout),
                            reused,
                            next_revision,
                            next_local_generation,
                        )
                        .await
                    {
                        Ok(recovered) => {
                            self.install(recovered);
                        }
                        Err(recovery_error) => {
                            tracing::error!(
                                %recovery_error,
                                "failed to restore previous inference runtime after failed swap"
                            );
                        }
                    },
                    Err(recovery_error) => {
                        tracing::error!(
                            %recovery_error,
                            "failed to rebuild previous inference runtime after failed swap"
                        );
                    }
                }
                Err(InventoryError::Internal(format!("{failure_context}: {error}")))
            }
        }
    }

    pub async fn shutdown(&self) {
        self.0.floor_watcher_shutdown.send_replace(true);
        if let Some(watcher) = self.0.floor_watcher.lock().await.take() {
            watcher.ended().await;
        }
        let _guard = self.0.swap_gate.lock().await;
        let active = self.active();
        active.shutdown().await;
    }

    fn swappable_watch<T, F, R>(
        &self,
        make_stream: F,
        make_reset: R,
    ) -> BoxStream<'static, T>
    where
        T: Send + 'static,
        F: Fn(&StoreRuntime) -> BoxStream<'static, T> + Send + Sync + 'static,
        R: Fn(u64) -> T + Send + Sync + 'static,
    {
        let runtime = self.clone();
        let generation = self.0.generation_tx.subscribe();
        let initial = make_stream(&runtime.active());
        Box::pin(futures_util::stream::unfold(
            (runtime, generation, initial, make_stream, make_reset),
            |(runtime, mut generation, mut stream, make_stream, make_reset)| async move {
                tokio::select! {
                    biased;
                    changed = generation.changed() => {
                        if changed.is_err() {
                            return None;
                        }
                        let rev = *generation.borrow_and_update();
                        let next_stream = make_stream(&runtime.active());
                        Some((
                            make_reset(rev),
                            (runtime, generation, next_stream, make_stream, make_reset),
                        ))
                    }
                    item = stream.next() => {
                        match item {
                            Some(event) => {
                                Some((
                                    event,
                                    (runtime, generation, stream, make_stream, make_reset),
                                ))
                            }
                            None => {
                                // Old runtime stream closed during a swap; wait for generation
                                // change to pivot cleanly instead of terminating the SSE client.
                                if generation.changed().await.is_err() {
                                    return None;
                                }
                                let rev = *generation.borrow_and_update();
                                let next_stream = make_stream(&runtime.active());
                                Some((
                                    make_reset(rev),
                                    (runtime, generation, next_stream, make_stream, make_reset),
                                ))
                            }
                        }
                    }
                }
            },
        ))
    }
}

/// Active serving executors that are currently `Available` in `topology` but
/// now fail a mandatory floor probe in `probes` (e.g. `compute_numerics` or
/// `logical_subgroup_ops` stored by the background measurement worker).
fn disqualified_active_executors(
    topology: &seismic::DeviceTopology,
    active: &[seismic::ExecutorSelector],
    probes: &dyn seismic::ArtifactStore,
) -> Vec<(seismic::ExecutorSelector, String)> {
    active
        .iter()
        .filter_map(|&selector| {
            let executor = topology.resolve(selector)?;
            if !matches!(executor.availability(), seismic::Availability::Available) {
                return None;
            }
            let reason = seismic::probe_floor_failure(topology, executor, probes)?;
            Some((selector, reason))
        })
        .collect()
}

/// Validates and resolves a requested model store root before opening it.
fn resolve_requested_root(raw: &str) -> Result<PathBuf, InventoryError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InventoryError::InvalidRequest(
            "Choose a full folder path for model storage.".to_owned(),
        ));
    }
    let path = Path::new(trimmed);
    if !path.is_absolute() {
        return Err(InventoryError::InvalidRequest(
            "Choose a full folder path for model storage.".to_owned(),
        ));
    }
    match std::fs::metadata(path) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(InventoryError::InvalidRequest(format!(
                    "{trimmed} exists and is not a folder."
                )));
            }
            // Follow symlinks once (the underlying store refuses a symlink root).
            std::fs::canonicalize(path).map_err(|error| {
                InventoryError::Io(format!("Could not open {trimmed}: {error}"))
            })
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(path).map_err(|create_err| {
                InventoryError::Io(format!(
                    "Magnitude can't create {trimmed}: {create_err}. Choose a folder the Magnitude service can write to."
                ))
            })?;
            std::fs::canonicalize(path).map_err(|canon_err| {
                InventoryError::Io(format!("Could not open {trimmed}: {canon_err}"))
            })
        }
        Err(error) => Err(InventoryError::Io(format!(
            "Magnitude can't access {trimmed}: {error}. Choose a folder the Magnitude service can write to."
        ))),
    }
}

fn image_tokens_by_model(
    configuration: &LocalModelsConfiguration,
) -> std::collections::BTreeMap<ModelId, std::num::NonZeroU32> {
    configuration
        .image_tokens
        .iter()
        .map(|attachment| (attachment.model_id.clone(), attachment.tokens))
        .collect()
}

fn ensure_writable(root: &Path) -> Result<(), InventoryError> {
    let probe = root.join(format!(".magnitude-write-check-{}", std::process::id()));
    std::fs::write(&probe, b"").map_err(|error| {
        InventoryError::Io(format!(
            "Magnitude can't create or write files in {}: {error}. Choose a folder the Magnitude service can write to.",
            root.display()
        ))
    })?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

impl ModelStoreController for SwappableRuntime {
    fn current(&self) -> BoxFuture<'_, Result<ModelStoreLocation, InventoryError>> {
        let root = self.active().inventory.root().to_string_lossy().into_owned();
        Box::pin(async move { Ok(ModelStoreLocation { root }) })
    }

    fn set_root(
        &self,
        request: SetModelStoreRequest,
    ) -> BoxFuture<'_, Result<ModelStoreLocation, InventoryError>> {
        let runtime = self.clone();
        Self::run_detached(async move {
            let _guard = runtime.0.swap_gate.lock().await;
            let raw = request.root.clone();
            let resolved = magnitude_service_utils::blocking::run(move || {
                let root = resolve_requested_root(&raw)?;
                ensure_writable(&root)?;
                Ok::<_, InventoryError>(root)
            })
            .await?;

            let old = runtime.active();
            let old_root = old.inventory.root().to_path_buf();
            let same_root = old_root == resolved
                || std::fs::canonicalize(&old_root)
                    .map(|canon| canon == resolved)
                    .unwrap_or(false);
            if same_root {
                return Ok(ModelStoreLocation {
                    root: old_root.to_string_lossy().into_owned(),
                });
            }

            // Refuse to swap while a model is loaded/loading or any download/install is in flight.
            let instances_snapshot = old.instances.instances().await?;
            let has_active_instance = instances_snapshot.instances.iter().any(|instance| {
                matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Loading { .. }
                        | ModelInstanceLifecycle::Ready { .. }
                        | ModelInstanceLifecycle::Stopping { .. }
                )
            });
            if has_active_instance {
                return Err(InventoryError::Busy(
                    "Stop the active model before changing the model storage folder.".to_owned(),
                ));
            }
            let downloads_snapshot = old.model_downloads.list().await?;
            let has_active_download = downloads_snapshot.downloads.iter().any(|download| {
                matches!(
                    download.state,
                    ModelDownloadState::Pending { .. }
                        | ModelDownloadState::Downloading { .. }
                        | ModelDownloadState::Optimizing { .. }
                )
            });
            if has_active_download {
                return Err(InventoryError::Busy(
                    "Wait for active downloads to finish before changing the model storage folder."
                        .to_owned(),
                ));
            }

            let local_models = old.model_services.local.configuration().await?;
            let hub_token = old.inventory.hub_token();
            let device_preference = old.serving_device.as_preference();
            let active_limits = (**old.catalog.memory_limits()).clone();
            let active_diagnostics = old.limit_diagnostics.clone();

            // Open, validate, and build the new structure BEFORE shutting down the old runtime so
            // any validation failure leaves the running service untouched.
            let mut served =
                StoreRuntime::open_store(&runtime.0.config, resolved.clone(), local_models)
                    .await
                    .map_err(|error| {
                        InventoryError::Io(format!(
                            "Could not open model storage at {}: {error}",
                            resolved.display()
                        ))
                    })?;
            if !active_limits.is_default() {
                let next_inventory = Arc::new(served.devices.inventory().with_limits(active_limits));
                served.devices = Arc::new(seismic::Devices::new(next_inventory));
            }
            let prepared = PreparedStructure::build(
                served,
                None,
                hub_token.clone(),
                Some(device_preference.clone()),
                active_diagnostics,
            )
            .await
            .map_err(|error| {
                InventoryError::Internal(format!(
                    "Failed to prepare inference runtime on {}: {error}",
                    resolved.display()
                ))
            })?;

            tracing::info!(
                previous = %old_root.display(),
                next = %resolved.display(),
                "switching model store root live"
            );
            let failure_context = format!("Failed to start inference runtime on {}", resolved.display());
            let next = runtime
                .commit_swap(
                    &old,
                    prepared,
                    false,
                    false,
                    instances_snapshot.revision,
                    &failure_context,
                )
                .await?;
            let active_root = next.inventory.root().to_string_lossy().into_owned();
            Ok(ModelStoreLocation { root: active_root })
        })
    }
}

impl HardwareDeviceController for SwappableRuntime {
    fn current(&self) -> BoxFuture<'_, Result<HardwareDeviceSelection, InventoryError>> {
        let selection = self.active().serving_device.as_contract();
        Box::pin(async move { Ok(selection) })
    }

    fn set_devices(
        &self,
        request: SetHardwareDevicesRequest,
    ) -> BoxFuture<'_, Result<HardwareDeviceSelection, InventoryError>> {
        let runtime = self.clone();
        Self::run_detached(async move {
            let _guard = runtime.0.swap_gate.lock().await;
            let old = runtime.active();

            // Validate custom selection before stopping or swapping anything.
            if request.mode == DeviceSelectionMode::Custom {
                if request.device_ids.is_empty() {
                    return Err(InventoryError::InvalidRequest(
                        "Select at least one GPU when using custom GPU selection.".to_owned(),
                    ));
                }
                let topology = old.catalog.topology();
                for id in &request.device_ids {
                    if let Err(reason) =
                        crate::assessment::environment::resolve_custom_device(&topology, id.as_str())
                    {
                        return Err(InventoryError::InvalidRequest(reason));
                    }
                }
            }

            let candidate = {
                let catalog = Arc::clone(&old.catalog);
                let req = request.clone();
                magnitude_service_utils::blocking::run(move || {
                    ServingDevice::select_with(&catalog, Some(&req))
                })
                .await
                .map_err(|error| InventoryError::InvalidRequest(error.to_string()))?
            };

            if candidate.as_contract() == old.serving_device.as_contract() {
                return Ok(old.serving_device.as_contract());
            }

            let instances_snapshot = old.instances.instances().await?;
            let has_active_instance = instances_snapshot.instances.iter().any(|instance| {
                matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Loading { .. }
                        | ModelInstanceLifecycle::Ready { .. }
                        | ModelInstanceLifecycle::Stopping { .. }
                )
            });

            // Reuse the open store, device catalog, served volumes, and single download owner
            // directly: changing GPU selection does not change the model storage root or machine
            // topology, so in-flight downloads continue streaming uninterrupted with live progress
            // and zero repository-lock contention. Validate and build the new structure BEFORE
            // unloading models or shutting down the old compute runtime.
            let served = old.served_store();
            let downloads = Arc::clone(&old.model_downloads);
            let prepared = PreparedStructure::build(
                served,
                Some(downloads),
                None,
                Some(request.clone()),
                old.limit_diagnostics.clone(),
            )
            .await
            .map_err(|error| {
                InventoryError::Internal(format!(
                    "Failed to prepare inference runtime with new GPU selection: {error}"
                ))
            })?;

            // Stop any active model instances cleanly so their VRAM is freed before activating the
            // next runtime.
            for instance in &instances_snapshot.instances {
                if matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Loading { .. }
                        | ModelInstanceLifecycle::Ready { .. }
                ) {
                    let _ = old.instances.stop_instance(instance.id.clone()).await;
                }
            }
            let final_revision = old
                .instances
                .instances()
                .await
                .map(|snapshot| snapshot.revision)
                .unwrap_or(instances_snapshot.revision);

            tracing::info!(
                mode = ?request.mode,
                devices = ?candidate.as_contract().device_ids,
                "switching active GPU selection live"
            );
            let next = runtime
                .commit_swap(
                    &old,
                    prepared,
                    !has_active_instance,
                    true,
                    final_revision,
                    "Failed to restart inference runtime with new GPU selection",
                )
                .await?;
            Ok(next.serving_device.as_contract())
        })
    }
}

impl ModelIdleTimeoutController for SwappableRuntime {
    fn current(&self) -> BoxFuture<'_, Result<ModelIdleTimeout, InventoryError>> {
        let minutes = self
            .0
            .idle_timeout
            .read()
            .expect("idle timeout lock poisoned")
            .and_then(|duration| u16::try_from(duration.as_secs() / 60).ok())
            .and_then(std::num::NonZeroU16::new);
        Box::pin(async move { Ok(ModelIdleTimeout { minutes }) })
    }

    fn set_idle_timeout(
        &self,
        timeout: ModelIdleTimeout,
    ) -> BoxFuture<'_, Result<ModelIdleTimeout, InventoryError>> {
        let next = timeout
            .minutes
            .map(|minutes| std::time::Duration::from_secs(u64::from(minutes.get()) * 60));
        *self
            .0
            .idle_timeout
            .write()
            .expect("idle timeout lock poisoned") = next;
        let runtime = self.clone();
        Box::pin(async move {
            loop {
                let active = runtime.ready().await;
                let generation = runtime.0.generation_counter.load(Ordering::Acquire);
                match active.instances.refresh_idle_timeout().await {
                    Ok(()) => return Ok(timeout),
                    Err(error) => {
                        if runtime.0.swapping.borrow().is_some()
                            || runtime.0.generation_counter.load(Ordering::Acquire) != generation
                        {
                            continue;
                        }
                        return Err(error);
                    }
                }
            }
        })
    }
}

/// Minimum allowed configured store limit or usable remainder (512 MiB).
const MIN_MEMORY_LIMIT_BYTES: u64 = 512 << 20;

fn host_physical_capacities(topology: &seismic::DeviceTopology) -> (u64, u64) {
    let os_ram = topology.host_ram().capacity().value;
    let integrated_dedicated: u64 = topology
        .stores()
        .iter()
        .filter_map(|store| match store.kind() {
            seismic::StoreKind::DeviceMemory(phys_id)
                if topology
                    .physical_device(*phys_id)
                    .is_some_and(|p| p.memory() == seismic::DeviceMemory::Host) =>
            {
                Some(store.capacity().value)
            }
            _ => None,
        })
        .fold(0u64, u64::saturating_add);
    (os_ram.saturating_add(integrated_dedicated), os_ram)
}

fn discrete_gpu_capacities(
    topology: &seismic::DeviceTopology,
) -> std::collections::BTreeMap<seismic::PhysicalIdentity, u64> {
    let mut map = std::collections::BTreeMap::new();
    for store in topology.stores() {
        if let seismic::StoreKind::DeviceMemory(phys_id) = store.kind() {
            if let Some(physical) = topology.physical_device(*phys_id) {
                if physical.memory() == seismic::DeviceMemory::Own {
                    map.insert(physical.identity().clone(), store.capacity().value);
                }
            }
        }
    }
    map
}

fn validate_store_limit(
    label: &str,
    limit: HardwareStoreMemoryLimit,
    max_physical: u64,
    reserve_physical: u64,
) -> Result<seismic::StoreMemoryLimit, InventoryError> {
    if let Some(max_bytes) = limit.max_bytes {
        if max_bytes < MIN_MEMORY_LIMIT_BYTES {
            return Err(InventoryError::InvalidRequest(format!(
                "{label} maxBytes ({max_bytes}) must be at least 512 MiB ({MIN_MEMORY_LIMIT_BYTES} bytes)."
            )));
        }
        if max_bytes > max_physical {
            return Err(InventoryError::InvalidRequest(format!(
                "{label} maxBytes ({max_bytes}) exceeds physical capacity ({max_physical} bytes)."
            )));
        }
    }
    if let Some(reserve_bytes) = limit.reserve_bytes {
        let max_reserve = reserve_physical.saturating_sub(MIN_MEMORY_LIMIT_BYTES);
        if reserve_bytes > max_reserve {
            return Err(InventoryError::InvalidRequest(format!(
                "{label} reserveBytes ({reserve_bytes}) must leave at least 512 MiB usable (at most {max_reserve} bytes)."
            )));
        }
    }
    Ok(seismic::StoreMemoryLimit {
        max_bytes: limit.max_bytes,
        reserve_bytes: limit.reserve_bytes,
    })
}

fn validate_memory_limits(
    topology: &seismic::DeviceTopology,
    request: &HardwareMemoryLimits,
) -> Result<seismic::MemoryLimits, InventoryError> {
    let (unified_physical, os_ram) = host_physical_capacities(topology);
    let discrete = discrete_gpu_capacities(topology);
    let host = match request.host.filter(|limit| !limit.is_empty()) {
        Some(limit) => validate_store_limit("host", limit, unified_physical, os_ram)?,
        None => seismic::StoreMemoryLimit::default(),
    };
    let vram = match request.vram.filter(|limit| !limit.is_empty()) {
        Some(limit) => {
            let Some(&max_vram) = discrete.values().max() else {
                return Err(InventoryError::InvalidRequest(
                    "No discrete GPU is present on this machine for VRAM limits.".to_owned(),
                ));
            };
            validate_store_limit("vram", limit, max_vram, max_vram)?
        }
        None => seismic::StoreMemoryLimit::default(),
    };
    let mut devices = std::collections::BTreeMap::new();
    for (raw_id, &limit) in &request.devices {
        if limit.is_empty() {
            continue;
        }
        let identity = seismic::parse_gpu_physical_identity(raw_id)
            .map_err(InventoryError::InvalidRequest)?;
        let Some(&gpu_bytes) = discrete.get(&identity) else {
            return Err(InventoryError::InvalidRequest(format!(
                "GPU device '{raw_id}' is not present on this machine."
            )));
        };
        let validated =
            validate_store_limit(&format!("device '{raw_id}'"), limit, gpu_bytes, gpu_bytes)?;
        devices.insert(identity, validated);
    }
    Ok(seismic::MemoryLimits {
        host,
        vram,
        devices,
    }
    .normalized())
}

fn clamp_store_limit(
    label: &str,
    limit: HardwareStoreMemoryLimit,
    max_physical: u64,
    reserve_physical: u64,
    diagnostics: &mut Vec<HardwareBackendDiagnostic>,
) -> seismic::StoreMemoryLimit {
    let min_cap = MIN_MEMORY_LIMIT_BYTES.min(max_physical);
    let max_bytes = limit.max_bytes.map(|raw| {
        let clamped = raw.clamp(min_cap, max_physical);
        if clamped != raw {
            let message = format!(
                "configured {label} maxBytes ({raw}) was clamped to {clamped} bytes for current hardware capacity ({max_physical} bytes)"
            );
            tracing::warn!("{message}");
            diagnostics.push(HardwareBackendDiagnostic {
                source: HardwareDiagnosticSource::Host,
                message,
            });
        }
        clamped
    });
    let max_reserve = reserve_physical.saturating_sub(MIN_MEMORY_LIMIT_BYTES);
    let reserve_bytes = limit.reserve_bytes.map(|raw| {
        let clamped = raw.min(max_reserve);
        if clamped != raw {
            let message = format!(
                "configured {label} reserveBytes ({raw}) was clamped to {clamped} bytes to leave at least 512 MiB usable"
            );
            tracing::warn!("{message}");
            diagnostics.push(HardwareBackendDiagnostic {
                source: HardwareDiagnosticSource::Host,
                message,
            });
        }
        clamped
    });
    seismic::StoreMemoryLimit {
        max_bytes,
        reserve_bytes,
    }
}

pub(crate) fn clamp_startup_memory_limits(
    topology: &seismic::DeviceTopology,
    configured: &HardwareMemoryLimits,
) -> (seismic::MemoryLimits, Vec<HardwareBackendDiagnostic>) {
    let mut diagnostics = Vec::new();
    let (unified_physical, os_ram) = host_physical_capacities(topology);
    let discrete = discrete_gpu_capacities(topology);
    let host = match configured.host.filter(|limit| !limit.is_empty()) {
        Some(limit) => clamp_store_limit("host", limit, unified_physical, os_ram, &mut diagnostics),
        None => seismic::StoreMemoryLimit::default(),
    };
    let vram = match configured.vram.filter(|limit| !limit.is_empty()) {
        Some(limit) => match discrete.values().max().copied() {
            Some(max_vram) => {
                clamp_store_limit("vram", limit, max_vram, max_vram, &mut diagnostics)
            }
            None => {
                let message = "configured default VRAM limit ignored because no discrete GPU is currently present".to_owned();
                tracing::warn!("{message}");
                diagnostics.push(HardwareBackendDiagnostic {
                    source: HardwareDiagnosticSource::Host,
                    message,
                });
                seismic::StoreMemoryLimit::default()
            }
        },
        None => seismic::StoreMemoryLimit::default(),
    };
    let mut devices = std::collections::BTreeMap::new();
    for (raw_id, &limit) in &configured.devices {
        if limit.is_empty() {
            continue;
        }
        match seismic::parse_gpu_physical_identity(raw_id) {
            Ok(identity) => match discrete.get(&identity).copied() {
                Some(gpu_bytes) => {
                    let clamped = clamp_store_limit(
                        &format!("device '{raw_id}'"),
                        limit,
                        gpu_bytes,
                        gpu_bytes,
                        &mut diagnostics,
                    );
                    if !clamped.is_empty() {
                        devices.insert(identity, clamped);
                    }
                }
                None => {
                    let message = format!(
                        "configured VRAM limit for GPU '{raw_id}' ignored because that GPU is not currently present"
                    );
                    tracing::warn!("{message}");
                    diagnostics.push(HardwareBackendDiagnostic {
                        source: HardwareDiagnosticSource::Host,
                        message,
                    });
                }
            },
            Err(reason) => {
                let message = format!("configured GPU limit key ignored: {reason}");
                tracing::warn!("{message}");
                diagnostics.push(HardwareBackendDiagnostic {
                    source: HardwareDiagnosticSource::Host,
                    message,
                });
            }
        }
    }
    (
        seismic::MemoryLimits {
            host,
            vram,
            devices,
        }
        .normalized(),
        diagnostics,
    )
}

fn memory_limits_to_contract(limits: &seismic::MemoryLimits) -> HardwareMemoryLimits {
    let to_contract = |limit: seismic::StoreMemoryLimit| {
        (!limit.is_empty()).then_some(HardwareStoreMemoryLimit {
            max_bytes: limit.max_bytes,
            reserve_bytes: limit.reserve_bytes,
        })
    };
    HardwareMemoryLimits {
        host: to_contract(limits.host),
        vram: to_contract(limits.vram),
        devices: limits
            .devices
            .iter()
            .filter_map(|(id, &limit)| to_contract(limit).map(|c| (id.to_string(), c)))
            .collect(),
    }
}

impl HardwareMemoryLimitsController for SwappableRuntime {
    fn current(&self) -> BoxFuture<'_, Result<HardwareMemoryLimits, InventoryError>> {
        let current = memory_limits_to_contract(self.active().catalog.memory_limits());
        Box::pin(async move { Ok(current) })
    }

    fn set_memory_limits(
        &self,
        request: HardwareMemoryLimits,
    ) -> BoxFuture<'_, Result<HardwareMemoryLimits, InventoryError>> {
        let runtime = self.clone();
        Self::run_detached(async move {
            let _guard = runtime.0.swap_gate.lock().await;
            let old = runtime.active();
            let topology = old.catalog.topology();
            let next_limits = validate_memory_limits(&topology, &request)?;
            if next_limits == **old.catalog.memory_limits() {
                return Ok(memory_limits_to_contract(&next_limits));
            }

            // Overlay limits onto a new Inventory sharing the exact same physical
            // DeviceTopology and Revision -> zero kernel re-measurement and safe rollback.
            let next_inventory = Arc::new(old.catalog.inventory().with_limits(next_limits.clone()));
            let next_catalog = Arc::new(seismic::Devices::new(next_inventory));
            let served = ServedStore {
                store: Arc::clone(&old.inventory),
                devices: next_catalog,
                volumes: old.volumes.clone(),
            };
            let downloads = Arc::clone(&old.model_downloads);
            let device_preference = old.serving_device.as_preference();
            let prepared = PreparedStructure::build(
                served,
                Some(downloads),
                None,
                Some(device_preference),
                Vec::new(),
            )
            .await
            .map_err(|error| {
                InventoryError::Internal(format!(
                    "Failed to prepare inference runtime with new memory limits: {error}"
                ))
            })?;

            // Stop any active model instances cleanly so they release memory and reload
            // under the new limits.
            let instances_snapshot = old.instances.instances().await?;
            for instance in &instances_snapshot.instances {
                if matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Loading { .. }
                        | ModelInstanceLifecycle::Ready { .. }
                ) {
                    let _ = old.instances.stop_instance(instance.id.clone()).await;
                }
            }
            let final_revision = old
                .instances
                .instances()
                .await
                .map(|snapshot| snapshot.revision)
                .unwrap_or(instances_snapshot.revision);

            tracing::info!(
                ?next_limits,
                "switching configured memory limits live (reusing kernel measurements)"
            );
            let next = runtime
                .commit_swap(
                    &old,
                    prepared,
                    true,
                    true,
                    final_revision,
                    "Failed to restart inference runtime with new memory limits",
                )
                .await?;
            Ok(memory_limits_to_contract(next.catalog.memory_limits()))
        })
    }
}

impl ExploreCatalog for SwappableRuntime {
    fn explore(&self) -> BoxFuture<'_, Result<ExploreResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_services.explore.explore().await })
    }
}

impl LocalModels for SwappableRuntime {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_services.local.configuration().await })
    }

    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        let runtime = self.clone();
        Self::run_detached(async move {
            let active = runtime.ready().await;
            let previous_config = active.model_services.local.configuration().await.ok();
            let previous_contexts: std::collections::BTreeMap<ModelId, ContextChoice> =
                previous_config
                    .as_ref()
                    .map(|cfg| {
                        cfg.contexts
                            .iter()
                            .map(|entry| (entry.model_id.clone(), entry.context))
                            .collect()
                    })
                    .unwrap_or_default();
            let previous_drafters: std::collections::BTreeMap<
                ModelId,
                magnitude_service_contracts::models::DrafterChoice,
            > = previous_config
                .as_ref()
                .map(|cfg| {
                    cfg.drafters
                        .iter()
                        .map(|entry| (entry.model_id.clone(), entry.drafter.clone()))
                        .collect()
                })
                .unwrap_or_default();
            let previous_vision: std::collections::BTreeMap<
                ModelId,
                magnitude_service_contracts::models::VisionChoice,
            > = previous_config
                .as_ref()
                .map(|cfg| {
                    cfg.vision
                        .iter()
                        .map(|entry| (entry.model_id.clone(), entry.vision))
                        .collect()
                })
                .unwrap_or_default();
            let previous_image_tokens = previous_config
                .as_ref()
                .map(image_tokens_by_model)
                .unwrap_or_default();
            let updated = active.model_services.local.configure(configuration).await?;
            let next_image_tokens = image_tokens_by_model(&updated);
            let next_contexts: std::collections::BTreeMap<ModelId, ContextChoice> = updated
                .contexts
                .iter()
                .map(|entry| (entry.model_id.clone(), entry.context))
                .collect();
            let next_drafters: std::collections::BTreeMap<
                ModelId,
                magnitude_service_contracts::models::DrafterChoice,
            > = updated
                .drafters
                .iter()
                .map(|entry| (entry.model_id.clone(), entry.drafter.clone()))
                .collect();
            let next_vision: std::collections::BTreeMap<
                ModelId,
                magnitude_service_contracts::models::VisionChoice,
            > = updated
                .vision
                .iter()
                .map(|entry| (entry.model_id.clone(), entry.vision))
                .collect();
            let mut changed_context_models = std::collections::BTreeSet::new();
            for (model_id, choice) in &previous_contexts {
                if next_contexts
                    .get(model_id)
                    .copied()
                    .unwrap_or(ContextChoice::Auto)
                    != *choice
                {
                    changed_context_models.insert(model_id.clone());
                }
            }
            for (model_id, choice) in &next_contexts {
                if previous_contexts
                    .get(model_id)
                    .copied()
                    .unwrap_or(ContextChoice::Auto)
                    != *choice
                {
                    changed_context_models.insert(model_id.clone());
                }
            }
            for (model_id, choice) in &previous_vision {
                if next_vision
                    .get(model_id)
                    .copied()
                    .unwrap_or(magnitude_service_contracts::models::VisionChoice::Auto)
                    != *choice
                {
                    changed_context_models.insert(model_id.clone());
                }
            }
            for (model_id, choice) in &next_vision {
                if previous_vision
                    .get(model_id)
                    .copied()
                    .unwrap_or(magnitude_service_contracts::models::VisionChoice::Auto)
                    != *choice
                {
                    changed_context_models.insert(model_id.clone());
                }
            }
            let changed_image_models: std::collections::BTreeSet<ModelId> = previous_image_tokens
                .keys()
                .chain(next_image_tokens.keys())
                .filter(|model_id| {
                    previous_image_tokens.get(*model_id) != next_image_tokens.get(*model_id)
                        && !changed_context_models.contains(*model_id)
                })
                .cloned()
                .collect();
            let mut drafter_refresh_models = changed_context_models.clone();
            for (model_id, previous_drafter) in &previous_drafters {
                let next_drafter = next_drafters
                    .get(model_id)
                    .cloned()
                    .unwrap_or(magnitude_service_contracts::models::DrafterChoice::Auto);
                if next_drafter == magnitude_service_contracts::models::DrafterChoice::Auto
                    && *previous_drafter != next_drafter
                {
                    drafter_refresh_models.insert(model_id.clone());
                }
            }
            for model_id in &changed_context_models {
                active.instances.cancel_optimizations_for(model_id);
            }
            for model_id in &drafter_refresh_models {
                if let Err(error) = active.candidates.refresh_context_drafter_fit(model_id).await {
                    tracing::warn!(
                        model.id = %model_id.as_str(),
                        %error,
                        "synchronous context drafter fit refresh failed"
                    );
                }
            }
            for model_id in changed_context_models {
                active.instances.cancel_optimizations_for(&model_id);
                active.instances.release_idle_model(model_id).await;
            }
            for model_id in changed_image_models {
                active.instances.release_idle_model(model_id).await;
            }
            Ok(updated)
        })
    }

    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_services.local.list_local().await })
    }

    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.model_services.local.refresh_local().await })
    }

    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        let runtime = self.clone();
        let model_id = model_id.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .model_services
                .local
                .remove_local(&model_id)
                .await
        })
    }

    fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .model_services
                .local
                .prune_drafters()
                .await
        })
    }

    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
        self.swappable_watch(
            |rt| rt.model_services.local.watch_local(),
            |revision| ModelDomainInvalidation { revision },
        )
    }
}

impl ModelAssessments for SwappableRuntime {
    fn snapshot(&self) -> BoxFuture<'_, Result<ModelAssessmentsSnapshot, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.assessments.snapshot().await })
    }

    fn watch(&self) -> BoxStream<'static, ModelAssessmentsInvalidation> {
        self.swappable_watch(
            |rt| rt.assessments.watch(),
            |revision| ModelAssessmentsInvalidation { revision },
        )
    }
}

impl ModelDownloads for SwappableRuntime {
    fn start(
        &self,
        request: StartModelDownloadRequest,
    ) -> BoxFuture<'_, Result<StartModelDownloadResponse, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.model_downloads.start(request).await })
    }

    fn list(&self) -> BoxFuture<'_, Result<ModelDownloadsResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_downloads.list().await })
    }

    fn cancel(&self, id: &ModelDownloadId) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let runtime = self.clone();
        let id = id.clone();
        Box::pin(async move { runtime.ready().await.model_downloads.cancel(&id).await })
    }

    fn acknowledge_failure(
        &self,
        id: &ModelDownloadId,
    ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let runtime = self.clone();
        let id = id.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .model_downloads
                .acknowledge_failure(&id)
                .await
        })
    }

    fn watch(&self) -> BoxStream<'static, ModelDownloadsInvalidation> {
        self.swappable_watch(
            |rt| rt.model_downloads.watch(),
            |revision| ModelDownloadsInvalidation { revision },
        )
    }
}

impl ModelCandidates for SwappableRuntime {
    fn inspect_with_progress(
        &self,
        request: CandidateInspectionRequest,
        progress: CandidateInspectionProgressSink,
    ) -> BoxFuture<'_, Result<CandidateInspection, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .candidates
                .inspect_with_progress(request, progress)
                .await
        })
    }

    fn drafters(
        &self,
        request: DrafterCandidatesRequest,
    ) -> BoxFuture<'_, Result<DrafterCandidatesResponse, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.candidates.drafters(request).await })
    }

    fn contexts(
        &self,
        request: ContextCandidatesRequest,
    ) -> BoxFuture<'_, Result<ContextCandidatesResponse, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.candidates.contexts(request).await })
    }

    fn assess_candidate(
        &self,
        candidate: ModelCandidate,
    ) -> BoxFuture<'_, Result<ModelAssessment, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .candidates
                .assess_candidate(candidate)
                .await
        })
    }
}

impl HardwareProvider for SwappableRuntime {
    fn snapshot(&self) -> BoxFuture<'_, Result<HardwareSnapshot, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.hardware.snapshot().await })
    }
}

impl HuggingFaceModelCatalog for SwappableRuntime {
    fn search(
        &self,
        request: HuggingFaceModelSearchRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceModelSearchResults, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.hugging_face.search(request).await })
    }

    fn check(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositoryCheck, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.hugging_face.check(request).await })
    }

    fn resolve(
        &self,
        request: HuggingFaceRepositoryRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositorySnapshot, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.hugging_face.resolve(request).await })
    }

    fn configure_credential(
        &self,
        credential: HuggingFaceCredential,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .hugging_face
                .configure_credential(credential)
                .await
        })
    }
}

impl ModelInstanceController for SwappableRuntime {
    fn preview_load(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move { runtime.ready().await.instances.preview_load(model_id).await })
    }

    fn ensure_resident(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelInstance, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .instances
                .ensure_resident(model_id)
                .await
        })
    }

    fn stop_instance(
        &self,
        instance_id: ModelInstanceId,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            runtime
                .ready()
                .await
                .instances
                .stop_instance(instance_id)
                .await
        })
    }

    fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>> {
        let runtime = self.clone();
        Box::pin(async move {
            loop {
                if let Some(revision) = *runtime.0.swapping.borrow() {
                    return Ok(ModelInstancesSnapshot {
                        revision,
                        instances: Vec::new(),
                    });
                }
                let generation = runtime.0.generation_counter.load(Ordering::Acquire);
                let active = runtime.active();
                match active.instances.instances().await {
                    Ok(snapshot) => return Ok(snapshot),
                    Err(error) => {
                        if runtime.0.swapping.borrow().is_some()
                            || runtime.0.generation_counter.load(Ordering::Acquire) != generation
                        {
                            continue;
                        }
                        return Err(error);
                    }
                }
            }
        })
    }

    fn watch_instances(&self) -> BoxStream<'static, ModelInstancesInvalidation> {
        self.swappable_watch(
            |rt| rt.instances.watch_instances(),
            |revision| ModelInstancesInvalidation { revision },
        )
    }
}

impl ServedModels for SwappableRuntime {
    fn invoke(
        &self,
        model: Option<&str>,
        progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let runtime = self.clone();
        let model = model.map(str::to_owned);
        Box::pin(async move {
            runtime
                .ready()
                .await
                .serving
                .invoke(model.as_deref(), progress)
                .await
        })
    }

    fn host(
        &self,
        lookup: ModelLookup<'_>,
    ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        enum OwnedLookup {
            Inference(Option<String>),
            Exact(String),
        }
        let runtime = self.clone();
        let owned = match lookup {
            ModelLookup::Inference(model) => OwnedLookup::Inference(model.map(str::to_owned)),
            ModelLookup::Exact(model) => OwnedLookup::Exact(model.to_owned()),
        };
        Box::pin(async move {
            let lookup = match &owned {
                OwnedLookup::Inference(model) => ModelLookup::Inference(model.as_deref()),
                OwnedLookup::Exact(model) => ModelLookup::Exact(model.as_str()),
            };
            runtime.ready().await.serving.host(lookup).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_requested_root_rejects_relative_and_file_paths() {
        assert!(matches!(
            resolve_requested_root("relative/path"),
            Err(InventoryError::InvalidRequest(_))
        ));
        assert!(matches!(
            resolve_requested_root("   "),
            Err(InventoryError::InvalidRequest(_))
        ));
        let temp = tempfile::tempdir().expect("tempdir");
        let file = temp.path().join("not-a-dir");
        std::fs::write(&file, b"hello").expect("write file");
        assert!(matches!(
            resolve_requested_root(file.to_str().unwrap()),
            Err(InventoryError::InvalidRequest(_))
        ));
    }

    #[test]
    fn resolve_requested_root_creates_missing_directory_and_checks_writability() {
        let temp = tempfile::tempdir().expect("tempdir");
        let missing = temp.path().join("nested").join("models");
        let resolved = resolve_requested_root(missing.to_str().unwrap()).expect("resolved");
        assert!(resolved.is_dir());
        ensure_writable(&resolved).expect("writable");
    }

    async fn test_swappable_runtime(temp: &tempfile::TempDir) -> (SwappableRuntime, PathBuf) {
        let root_a = temp.path().join("models-a");
        let cache = temp.path().join("cache");
        std::fs::create_dir_all(&root_a).expect("root_a");
        std::fs::create_dir_all(&cache).expect("cache");
        let catalog = magnitude_service_models::RecommendableModelCatalog {
            models: Vec::new(),
            diagnostics: Vec::new(),
        };
        let release_catalog =
            Arc::new(ReleaseCatalog::without_material(catalog).expect("release catalog"));
        let config = StoreRuntimeConfig {
            cache_root: cache,
            release_catalog,
            worker_launcher: WorkerLauncher::current().expect("worker launcher"),
            bounds: LoadBounds::default(),
            instance_id: "test-swappable-runtime".to_owned(),
            idle_timeout: Some(std::time::Duration::from_secs(60 * 60)),
        };
        let runtime = SwappableRuntime::start(
            config,
            root_a.clone(),
            LocalModelsConfiguration::default(),
            None,
        )
        .await
        .expect("start swappable runtime");
        (runtime, root_a)
    }

    fn install_test_hooks(runtime: &SwappableRuntime, fail_next_activation: bool) -> Arc<SwapTestHooks> {
        let hooks = Arc::new(SwapTestHooks {
            after_shutdown_entered: Arc::new(tokio::sync::Notify::new()),
            after_shutdown_release: Arc::new(tokio::sync::Notify::new()),
            fail_next_activation: std::sync::atomic::AtomicBool::new(fail_next_activation),
        });
        *runtime
            .0
            .test_hooks
            .lock()
            .expect("test hooks lock poisoned") = Some(Arc::clone(&hooks));
        hooks
    }

    fn clear_test_hooks(runtime: &SwappableRuntime) {
        *runtime
            .0
            .test_hooks
            .lock()
            .expect("test hooks lock poisoned") = None;
    }

    #[tokio::test]
    async fn set_devices_is_cancel_safe_when_dropped_mid_swap() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;
        let initial = HardwareDeviceController::current(&runtime)
            .await
            .expect("initial device selection");
        assert_eq!(initial.mode, DeviceSelectionMode::Automatic);
        assert!(!initial.device_ids.is_empty());
        let initial_rev = runtime.instances().await.expect("initial instances").revision;

        let mut generations = runtime.0.generation_tx.subscribe();
        let hooks = install_test_hooks(&runtime, false);
        let target = SetHardwareDevicesRequest {
            mode: DeviceSelectionMode::Custom,
            device_ids: vec![initial.device_ids[0].clone()],
        };

        // Start set_devices, wait until old.shutdown().await has completed, then DROP the future
        // mid-flight (simulating an HTTP client disconnect / timeout -s KILL).
        {
            let mut set_fut = runtime.set_devices(target.clone());
            tokio::select! {
                _ = &mut set_fut => panic!("set_devices should pause at post-shutdown hook"),
                () = hooks.after_shutdown_entered.notified() => {}
            }
            drop(set_fut);
        }

        // Release the detached swap task and verify it completes the swap to Custom cleanly.
        hooks.after_shutdown_release.notify_one();
        clear_test_hooks(&runtime);
        generations
            .changed()
            .await
            .expect("detached swap must publish next generation");
        let after_dropped_swap = HardwareDeviceController::current(&runtime)
            .await
            .expect("current selection after dropped swap");
        assert_eq!(after_dropped_swap.mode, DeviceSelectionMode::Custom);
        assert_eq!(after_dropped_swap.device_ids, target.device_ids);

        // Subsequent calls must NOT fail with "model residency owner stopped".
        let back_to_auto = runtime
            .set_devices(SetHardwareDevicesRequest {
                mode: DeviceSelectionMode::Automatic,
                device_ids: Vec::new(),
            })
            .await
            .expect("subsequent set_devices must succeed after mid-swap drop");
        assert_eq!(back_to_auto.mode, DeviceSelectionMode::Automatic);

        let after = runtime
            .instances()
            .await
            .expect("instances must stay healthy after mid-swap drop");
        assert!(
            after.revision > initial_rev,
            "instances revision must remain strictly monotonic across swaps ({} > {})",
            after.revision,
            initial_rev
        );

        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn set_root_is_cancel_safe_when_dropped_mid_swap() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;
        let root_b = temp.path().join("models-b");
        let root_c = temp.path().join("models-c");
        let initial_rev = runtime.instances().await.expect("initial instances").revision;

        let mut generations = runtime.0.generation_tx.subscribe();
        let hooks = install_test_hooks(&runtime, false);

        // Start set_root, wait until old.shutdown().await has completed, then DROP the future.
        {
            let mut set_fut = runtime.set_root(SetModelStoreRequest {
                root: root_b.to_string_lossy().into_owned(),
            });
            tokio::select! {
                _ = &mut set_fut => panic!("set_root should pause at post-shutdown hook"),
                () = hooks.after_shutdown_entered.notified() => {}
            }
            drop(set_fut);
        }

        hooks.after_shutdown_release.notify_one();
        clear_test_hooks(&runtime);
        generations
            .changed()
            .await
            .expect("detached set_root must publish next generation");
        let after_dropped_swap = ModelStoreController::current(&runtime)
            .await
            .expect("current root after dropped swap");
        assert_eq!(
            std::fs::canonicalize(&after_dropped_swap.root).expect("canon after_dropped_swap"),
            std::fs::canonicalize(&root_b).expect("canon root_b")
        );

        // Subsequent set_root and instances queries must succeed cleanly.
        let switched = runtime
            .set_root(SetModelStoreRequest {
                root: root_c.to_string_lossy().into_owned(),
            })
            .await
            .expect("subsequent set_root must succeed after mid-swap drop");
        assert_eq!(
            std::fs::canonicalize(&switched.root).expect("canon switched"),
            std::fs::canonicalize(&root_c).expect("canon root_c")
        );

        let after = runtime
            .instances()
            .await
            .expect("instances must stay healthy after set_root drop");
        assert!(after.revision > initial_rev);

        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn commit_swap_recovers_runtime_when_activation_fails_after_shutdown() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;
        let initial = HardwareDeviceController::current(&runtime)
            .await
            .expect("initial device selection");

        let hooks = install_test_hooks(&runtime, true);
        hooks.after_shutdown_release.notify_one();

        let err = runtime
            .set_devices(SetHardwareDevicesRequest {
                mode: DeviceSelectionMode::Custom,
                device_ids: vec![initial.device_ids[0].clone()],
            })
            .await
            .expect_err("injected activation failure must return Err");
        assert!(matches!(err, InventoryError::Internal(_)));
        clear_test_hooks(&runtime);

        assert!(
            runtime.0.swapping.borrow().is_none(),
            "swapping state must be cleared after failed-activation recovery"
        );
        // Even after activation failed post-shutdown, the runtime must have recovered cleanly
        // rather than leaving the shut-down runtime installed.
        runtime
            .instances()
            .await
            .expect("instances must succeed after activation failure recovery");
        let recovered = HardwareDeviceController::current(&runtime)
            .await
            .expect("current selection after recovery");
        assert_eq!(recovered, initial);

        let succeeded = runtime
            .set_devices(SetHardwareDevicesRequest {
                mode: DeviceSelectionMode::Custom,
                device_ids: vec![initial.device_ids[0].clone()],
            })
            .await
            .expect("subsequent set_devices must succeed after recovery");
        assert_eq!(succeeded.mode, DeviceSelectionMode::Custom);

        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn idle_timeout_updates_live_and_persists_across_store_swaps() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;

        assert_eq!(
            ModelIdleTimeoutController::current(&runtime)
                .await
                .expect("initial idle timeout"),
            ModelIdleTimeout {
                minutes: std::num::NonZeroU16::new(60),
            }
        );

        let disabled = ModelIdleTimeoutController::set_idle_timeout(
            &runtime,
            ModelIdleTimeout { minutes: None },
        )
        .await
        .expect("disable idle timeout");
        assert_eq!(disabled, ModelIdleTimeout { minutes: None });
        assert_eq!(
            ModelIdleTimeoutController::current(&runtime)
                .await
                .expect("current disabled"),
            ModelIdleTimeout { minutes: None }
        );

        let shortened = ModelIdleTimeoutController::set_idle_timeout(
            &runtime,
            ModelIdleTimeout {
                minutes: std::num::NonZeroU16::new(15),
            },
        )
        .await
        .expect("set 15-minute idle timeout");
        assert_eq!(
            shortened,
            ModelIdleTimeout {
                minutes: std::num::NonZeroU16::new(15),
            }
        );

        // Switching the model store root live must retain the updated idle timeout.
        let root_b = temp.path().join("store-b");
        std::fs::create_dir_all(&root_b).expect("store-b");
        runtime
            .set_root(SetModelStoreRequest {
                root: root_b.to_string_lossy().into_owned(),
            })
            .await
            .expect("swap store root");
        assert_eq!(
            ModelIdleTimeoutController::current(&runtime)
                .await
                .expect("idle timeout after swap"),
            ModelIdleTimeout {
                minutes: std::num::NonZeroU16::new(15),
            }
        );

        runtime.shutdown().await;
    }

    #[test]
    fn memory_limits_validation_and_startup_clamping_rules() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let topology = seismic::fixtures::recorded::rtx3090();
        let gpu_phys = topology
            .physical_devices()
            .iter()
            .find(|p| p.memory() == seismic::DeviceMemory::Own)
            .expect("discrete GPU")
            .identity()
            .to_string();
        let unknown_gpu = "uuid:ffffffffffffffffffffffffffffffff".to_owned();

        // Reject < 512 MiB.
        assert!(validate_memory_limits(
            &topology,
            &HardwareMemoryLimits {
                host: Some(HardwareStoreMemoryLimit {
                    max_bytes: Some(256 * MIB),
                    reserve_bytes: None,
                }),
                ..Default::default()
            },
        )
        .is_err());

        // Reject unknown GPU interactively.
        let mut bad_dev = std::collections::BTreeMap::new();
        bad_dev.insert(
            unknown_gpu.clone(),
            HardwareStoreMemoryLimit {
                max_bytes: Some(8 * GIB),
                reserve_bytes: None,
            },
        );
        assert!(validate_memory_limits(
            &topology,
            &HardwareMemoryLimits {
                devices: bad_dev.clone(),
                ..Default::default()
            },
        )
        .is_err());

        // Valid per-GPU override succeeds.
        let mut good_dev = std::collections::BTreeMap::new();
        good_dev.insert(
            gpu_phys.clone(),
            HardwareStoreMemoryLimit {
                max_bytes: Some(12 * GIB),
                reserve_bytes: None,
            },
        );
        let validated = validate_memory_limits(
            &topology,
            &HardwareMemoryLimits {
                host: Some(HardwareStoreMemoryLimit {
                    max_bytes: Some(32 * GIB),
                    reserve_bytes: None,
                }),
                devices: good_dev,
                ..Default::default()
            },
        )
        .expect("valid limits");
        assert_eq!(validated.host.max_bytes, Some(32 * GIB));
        assert_eq!(validated.devices.len(), 1);

        // Startup clamping never fails: ignores removed GPU and clamps out-of-range host/VRAM,
        // emitting Host diagnostics.
        let mut startup_devices = bad_dev;
        startup_devices.insert(
            gpu_phys,
            HardwareStoreMemoryLimit {
                max_bytes: Some(999 * GIB),
                reserve_bytes: None,
            },
        );
        let (clamped, diagnostics) = clamp_startup_memory_limits(
            &topology,
            &HardwareMemoryLimits {
                host: Some(HardwareStoreMemoryLimit {
                    max_bytes: Some(9999 * GIB),
                    reserve_bytes: None,
                }),
                devices: startup_devices,
                ..Default::default()
            },
        );
        assert_eq!(clamped.host.max_bytes, Some(topology.host_ram().capacity().value));
        assert_eq!(clamped.devices.len(), 1);
        assert!(diagnostics.len() >= 3);
        assert!(diagnostics
            .iter()
            .all(|d| d.source == HardwareDiagnosticSource::Host));
    }

    #[tokio::test]
    async fn set_memory_limits_preserves_topology_revision_and_updates_hardware_snapshot() {
        const GIB: u64 = 1 << 30;
        let dir = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&dir).await;

        let rev_before = runtime.active().catalog.topology().revision();
        let snap_before = HardwareProvider::snapshot(&runtime).await.expect("snap before");
        let host_phys = snap_before.host_ram.store.total_capacity_bytes;
        assert!(snap_before.host_ram.store.configured_limit.is_none());

        let target_cap = (host_phys / 2).max(MIN_MEMORY_LIMIT_BYTES);
        let updated = HardwareMemoryLimitsController::set_memory_limits(
            &runtime,
            HardwareMemoryLimits {
                host: Some(HardwareStoreMemoryLimit {
                    max_bytes: Some(target_cap),
                    reserve_bytes: None,
                }),
                ..Default::default()
            },
        )
        .await
        .expect("set memory limits");
        assert_eq!(
            updated.host.and_then(|h| h.max_bytes),
            Some(target_cap)
        );
        assert_eq!(
            runtime.active().catalog.topology().revision(),
            rev_before,
            "changing memory limits must preserve DeviceTopology Revision for zero kernel re-measurement"
        );
        let snap_after = HardwareProvider::snapshot(&runtime).await.expect("snap after");
        assert_eq!(snap_after.host_ram.store.total_capacity_bytes, host_phys);
        assert_eq!(
            snap_after.host_ram.store.configured_limit,
            Some(HardwareStoreMemoryLimit {
                max_bytes: Some(target_cap),
                reserve_bytes: None,
            })
        );
        assert!(snap_after.host_ram.store.allocation_capacity_bytes <= target_cap);

        // Reset back to Automatic.
        let reset = HardwareMemoryLimitsController::set_memory_limits(
            &runtime,
            HardwareMemoryLimits::default(),
        )
        .await
        .expect("reset memory limits");
        assert_eq!(reset, HardwareMemoryLimits::default());
        assert_eq!(runtime.active().catalog.topology().revision(), rev_before);

        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn mid_swap_instances_and_compute_calls_do_not_500_during_set_devices() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;
        let initial = HardwareDeviceController::current(&runtime)
            .await
            .expect("initial device selection");
        let initial_rev = runtime.instances().await.expect("initial instances").revision;

        let hooks = install_test_hooks(&runtime, false);
        let target = SetHardwareDevicesRequest {
            mode: DeviceSelectionMode::Custom,
            device_ids: vec![initial.device_ids[0].clone()],
        };
        let swap_task = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.set_devices(target).await }
        });

        hooks.after_shutdown_entered.notified().await;

        // Polling GET /api/v1/instances mid-swap must return 200 OK immediately with an empty
        // instance list and strictly monotonic revision rather than 500 ("model residency owner stopped").
        let mid_snapshot = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            runtime.instances(),
        )
        .await
        .expect("mid-swap instances() must return immediately without blocking")
        .expect("mid-swap instances() must not return 500 / owner_stopped");
        assert!(mid_snapshot.instances.is_empty());
        assert!(
            mid_snapshot.revision > initial_rev,
            "mid-swap revision ({}) must advance past pre-swap revision ({initial_rev})",
            mid_snapshot.revision
        );

        // Read-only hardware & assessments snapshots must also succeed cleanly mid-swap.
        HardwareProvider::snapshot(&runtime)
            .await
            .expect("mid-swap hardware snapshot must succeed");
        ModelAssessments::snapshot(&runtime)
            .await
            .expect("mid-swap assessments snapshot must succeed");

        // Compute-bound operations arriving mid-swap must wait for the new runtime instead of
        // hitting the shut-down outgoing residency actor.
        let stop_task = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                runtime
                    .stop_instance(ModelInstanceId("missing".to_owned()))
                    .await
            }
        });
        let timeout_task = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                ModelIdleTimeoutController::set_idle_timeout(
                    &runtime,
                    ModelIdleTimeout {
                        minutes: std::num::NonZeroU16::new(30),
                    },
                )
                .await
            }
        });
        let invoke_task = tokio::spawn({
            let runtime = runtime.clone();
            async move { ServedModels::invoke(&runtime, None, None).await }
        });
        let preview_task = tokio::spawn({
            let runtime = runtime.clone();
            async move { runtime.preview_load("missing-model".to_owned()).await }
        });

        // Give spawned tasks a moment to reach the swap barrier; none may fail with owner_stopped.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !stop_task.is_finished(),
            "stop_instance should wait for swap completion instead of failing against old runtime"
        );
        assert!(
            !timeout_task.is_finished(),
            "set_idle_timeout should wait for swap completion instead of failing against old runtime"
        );
        assert!(
            !invoke_task.is_finished(),
            "ServedModels::invoke should wait for swap completion instead of failing against old runtime"
        );
        assert!(
            !preview_task.is_finished(),
            "preview_load should wait for swap completion instead of running against old runtime"
        );

        hooks.after_shutdown_release.notify_one();
        clear_test_hooks(&runtime);

        let swapped = swap_task
            .await
            .expect("swap task join")
            .expect("set_devices swap must succeed");
        assert_eq!(swapped.mode, DeviceSelectionMode::Custom);

        stop_task
            .await
            .expect("stop task join")
            .expect("stop_instance after swap must succeed idempotently without owner_stopped");
        let timeout_res = timeout_task
            .await
            .expect("timeout task join")
            .expect("set_idle_timeout after swap must succeed");
        assert_eq!(timeout_res.minutes, std::num::NonZeroU16::new(30));
        let invoke_err = invoke_task
            .await
            .expect("invoke task join")
            .err()
            .expect("invoke(None) with no loaded model should return Err");
        assert!(
            matches!(
                invoke_err,
                ServingError::Model(magnitude_serving::ModelUnavailable::NotFound(_))
            ),
            "invoke(None) with no loaded model should return NotFound, got: {invoke_err:?}"
        );
        let preview_res = preview_task.await.expect("preview task join");
        assert!(
            matches!(preview_res, Err(InventoryError::NotFound(_))),
            "preview_load for missing model should return NotFound, got: {preview_res:?}"
        );

        let after_snapshot = runtime
            .instances()
            .await
            .expect("post-swap instances must succeed");
        assert!(
            after_snapshot.revision > mid_snapshot.revision,
            "post-swap revision ({}) must advance past mid-swap revision ({})",
            after_snapshot.revision,
            mid_snapshot.revision
        );

        runtime.shutdown().await;
    }

    #[tokio::test]
    async fn mid_swap_instances_and_compute_calls_do_not_500_during_set_root() {
        let temp = tempfile::tempdir().expect("tempdir");
        let (runtime, _) = test_swappable_runtime(&temp).await;
        let root_b = temp.path().join("models-b");
        let initial_rev = runtime.instances().await.expect("initial instances").revision;

        let hooks = install_test_hooks(&runtime, false);
        let swap_task = tokio::spawn({
            let runtime = runtime.clone();
            let root = root_b.to_string_lossy().into_owned();
            async move { runtime.set_root(SetModelStoreRequest { root }).await }
        });

        hooks.after_shutdown_entered.notified().await;

        let mid_snapshot = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            runtime.instances(),
        )
        .await
        .expect("mid-swap instances() must return immediately")
        .expect("mid-swap instances() must not 500 during set_root");
        assert!(mid_snapshot.instances.is_empty());
        assert!(mid_snapshot.revision > initial_rev);

        // ModelDownloads::list must remain readable mid-swap.
        ModelDownloads::list(&runtime)
            .await
            .expect("mid-swap downloads list must succeed");

        let timeout_task = tokio::spawn({
            let runtime = runtime.clone();
            async move {
                ModelIdleTimeoutController::set_idle_timeout(
                    &runtime,
                    ModelIdleTimeout {
                        minutes: std::num::NonZeroU16::new(20),
                    },
                )
                .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !timeout_task.is_finished(),
            "set_idle_timeout should wait for set_root swap completion"
        );

        hooks.after_shutdown_release.notify_one();
        clear_test_hooks(&runtime);

        swap_task
            .await
            .expect("set_root join")
            .expect("set_root must succeed");
        let timeout_res = timeout_task
            .await
            .expect("timeout task join")
            .expect("set_idle_timeout must succeed after set_root");
        assert_eq!(timeout_res.minutes, std::num::NonZeroU16::new(20));

        let after_snapshot = runtime
            .instances()
            .await
            .expect("post-swap instances must succeed");
        assert!(after_snapshot.revision > mid_snapshot.revision);

        runtime.shutdown().await;
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn disqualified_active_executors_detects_failed_vulkan_floor_probe_and_ignores_unavailable_or_cpu() {
        let mut reports = seismic::fixtures::ryzen_igpu_and_rtx4070();
        let topology = seismic::fixtures::topology(&reports);
        let store = seismic::MemoryStore::default();
        let gpus: Vec<_> = topology
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Vulkan)
            .collect();
        assert_eq!(gpus.len(), 2);
        let bad_gpu = gpus[0];
        let good_gpu = gpus[1];
        let active = vec![bad_gpu.selector(), good_gpu.selector(), seismic::ExecutorSelector::HostCpu];

        // No stored probe failures -> nothing disqualified.
        assert!(disqualified_active_executors(&topology, &active, &store).is_empty());

        // Store a compute_numerics failure on bad_gpu -> detected immediately; good_gpu and CPU untouched.
        let bad_id = topology.executor_identity(bad_gpu.id()).unwrap();
        let detail = "gemv bfly row 0: got -1.1972498e4 (clst -1.1972498e4), expected -3.6859227e1 (32 mismatches)";
        seismic::store_vulkan_probes_for_test(
            &store,
            &bad_id,
            &[(
                "compute_numerics",
                seismic::device::ProbeResult::Unanswerable(detail.into()),
            )],
        );
        let disqualified = disqualified_active_executors(&topology, &active, &store);
        assert_eq!(disqualified.len(), 1);
        assert_eq!(disqualified[0].0, bad_gpu.selector());
        assert!(disqualified[0].1.contains("compute_numerics"));
        assert!(disqualified[0].1.contains("gemv bfly row 0"));

        // Once topology has been refreshed with bad_gpu marked unavailable, it is no longer
        // flagged as needing another refresh/swap.
        reports.vulkan[0].floor = Err(disqualified[0].1.clone());
        let refreshed = seismic::fixtures::topology(&reports);
        assert!(disqualified_active_executors(&refreshed, &active, &store).is_empty());
    }
}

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
    DeviceSelectionMode, HardwareDeviceController, HardwareDeviceSelection, HardwareProvider,
    HardwareSnapshot, HuggingFaceCredential, HuggingFaceModelCatalog,
    HuggingFaceModelSearchRequest, HuggingFaceModelSearchResults, HuggingFaceRepositoryCheck,
    HuggingFaceRepositoryCheckRequest, HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot,
    InventoryError, ModelStoreController, ModelStoreLocation, SetHardwareDevicesRequest,
    SetModelStoreRequest,
};
use magnitude_service_models::lineage::CatalogLineage;
use magnitude_service_models::{
    HuggingFaceDiscovery, InventoryConfig, ManagedModelDownloads, ManagedModelServices,
    ManagedModelStore, ModelDomainResolver, ReleaseCatalog, managed_model_services,
};
use magnitude_service_utils::owner::Owner;
use magnitude_serving::{HostChat, LoadProgress, ModelInvocation, ServedModels, ServingError};
use tokio::sync::{Mutex, watch};

use crate::assessment::assessor::{EngineHeaderVerdicts, ModelAssessor};
use crate::assessment::candidates::{ManagedModelCandidates, engine_architectures};
use crate::assessment::environment::{AssessmentEnvironment, ServingDevice, assessment_structure};
use crate::assessment::measurement::{self, ServiceMachine};
use crate::assessment::{HostDevice, ManagedModelAssessments};
use crate::configurations::{LoadBounds, ResolvedConfigurations};
use crate::device_lock::DeviceLock;
use crate::hardware::HardwareInventory;
use crate::model_store::{ServedStore, ServedVolumes, open_served_store};
use crate::residency::controller::{MODEL_IDLE_TIMEOUT, ModelInstances, ResidencyEnvironment};
use crate::serving::ServiceModels;
use crate::worker_process::WorkerLauncher;

/// Immutable server-wide configuration shared across every [`StoreRuntime`] generation.
#[derive(Clone)]
pub struct StoreRuntimeConfig {
    pub cache_root: PathBuf,
    pub release_catalog: Arc<ReleaseCatalog>,
    pub worker_launcher: WorkerLauncher,
    pub bounds: LoadBounds,
    pub instance_id: String,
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
    hugging_face: Arc<HuggingFaceDiscovery>,
    serving: Arc<ServiceModels>,
    measurement_shutdown_tx: Arc<watch::Sender<bool>>,
    measurement_owner: Mutex<Option<Owner>>,
    resume_task: std::sync::Mutex<Option<Owner>>,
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

    async fn start(
        config: &StoreRuntimeConfig,
        served: ServedStore,
        existing_downloads: Option<Arc<ManagedModelDownloads>>,
        initial_local_generation: u64,
        hub_token: Option<String>,
        device_preference: Option<SetHardwareDevicesRequest>,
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
        let (serving_device, structure, stored) = {
            let catalog = Arc::clone(&catalog);
            let (kernels, storage) = (kernels.clone(), storage.clone());
            magnitude_service_utils::blocking::run(move || {
                let serving_device =
                    ServingDevice::select_with(&catalog, device_preference.as_ref())?;
                let structure = Arc::new(assessment_structure(
                    &catalog,
                    &serving_device,
                    Some(kernels.as_path()),
                )?);
                let stored = structure.stored(&kernels, &storage);
                anyhow::Ok((serving_device, structure, stored))
            })
            .await
            .context("failed to establish the assessment structure")?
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
        let model_downloads = match existing_downloads {
            Some(downloads) => downloads,
            None => Arc::new(
                ManagedModelDownloads::open(inventory.clone())
                    .await
                    .context("failed to initialize model downloads")?,
            ),
        };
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
        let instances = ModelInstances::start(ResidencyEnvironment {
            models: inventory.clone(),
            model_variants: model_variants.clone(),
            configurations: Arc::new(ResolvedConfigurations::new(
                inventory.clone(),
                kernels,
                release,
                serving_device.clone(),
                config.bounds,
            )),
            assessor: Some(assessor.clone()),
            catalog: catalog.clone(),
            idle_timeout: MODEL_IDLE_TIMEOUT,
            launcher: config.worker_launcher.clone(),
            device,
            measurement: measurement.clone(),
            instance_id_namespace: config.instance_id.clone(),
        });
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
        let assessments = ManagedModelAssessments::start(
            assessor,
            model_services.explore.clone(),
            model_services.local.clone(),
            measurement,
            host,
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
            .map_err(anyhow::Error::msg)?,
        );
        let serving = Arc::new(ServiceModels::new((*instances).clone()));
        Ok(Self {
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
            hugging_face,
            serving,
            measurement_shutdown_tx,
            measurement_owner: Mutex::new(Some(measurement_owner)),
            resume_task: std::sync::Mutex::new(Some(resume_task)),
        })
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
        self.assessments.shutdown();
        self.candidates.shutdown();
        self.instances.shutdown();
        self.measurement_shutdown_tx.send_replace(true);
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

struct SwappableRuntimeInner {
    config: StoreRuntimeConfig,
    current: RwLock<Arc<StoreRuntime>>,
    swap_gate: Mutex<()>,
    generation_tx: watch::Sender<u64>,
    generation_counter: AtomicU64,
}

/// Facade over the active [`StoreRuntime`] that allows live-swapping the model store root without
/// restarting the inference server or dropping SSE watchers.
#[derive(Clone)]
pub struct SwappableRuntime(Arc<SwappableRuntimeInner>);

impl SwappableRuntime {
    pub async fn start(
        config: StoreRuntimeConfig,
        initial_root: PathBuf,
        initial_local_models: LocalModelsConfiguration,
        initial_devices: Option<SetHardwareDevicesRequest>,
    ) -> anyhow::Result<Self> {
        let served = StoreRuntime::open_store(&config, initial_root, initial_local_models).await?;
        let runtime = StoreRuntime::start(&config, served, None, 0, None, initial_devices).await?;
        let (generation_tx, _) = watch::channel(0u64);
        Ok(Self(Arc::new(SwappableRuntimeInner {
            config,
            current: RwLock::new(Arc::new(runtime)),
            swap_gate: Mutex::new(()),
            generation_tx,
            generation_counter: AtomicU64::new(0),
        })))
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

    pub async fn shutdown(&self) {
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
        Box::pin(async move {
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
            let device_preference = Some(old.serving_device.as_preference());

            // Open and validate the new store BEFORE shutting down the old runtime so any failure
            // leaves the running service untouched.
            let served = StoreRuntime::open_store(&runtime.0.config, resolved.clone(), local_models)
                .await
                .map_err(|error| {
                    InventoryError::Io(format!(
                        "Could not open model storage at {}: {error}",
                        resolved.display()
                    ))
                })?;

            tracing::info!(
                previous = %old_root.display(),
                next = %resolved.display(),
                "switching model store root live"
            );
            old.shutdown().await;

            let next = StoreRuntime::start(
                &runtime.0.config,
                served,
                None,
                0,
                hub_token,
                device_preference,
            )
            .await
                    .map_err(|error| {
                        InventoryError::Internal(format!(
                            "Failed to start inference runtime on {}: {error}",
                            resolved.display()
                        ))
                    })?;
            let active_root = next.inventory.root().to_string_lossy().into_owned();
            *runtime
                .0
                .current
                .write()
                .expect("swappable runtime lock poisoned") = Arc::new(next);
            let next_generation = runtime
                .0
                .generation_counter
                .fetch_add(1, Ordering::AcqRel)
                .saturating_add(1);
            runtime.0.generation_tx.send_replace(next_generation);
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
        Box::pin(async move {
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
                    let found = topology.executors().iter().find(|ex| {
                        ex.selector().to_string() == id.as_str()
                            && magnitude_executor::platform::unusable_reason(ex).is_none()
                    });
                    if found.is_none() {
                        return Err(InventoryError::InvalidRequest(format!(
                            "GPU device '{}' is not available on this machine.",
                            id.as_str()
                        )));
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

            // Stop any active model instances cleanly so their VRAM is freed before re-initializing.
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

            // The model store root is unchanged across a GPU selection swap: reuse the open store
            // and single download owner so in-flight downloads continue streaming uninterrupted
            // with live progress and zero repository-lock contention.
            let served = old.served_store();
            let downloads = Arc::clone(&old.model_downloads);
            let next_local_generation = old.model_variants.local_generation().saturating_add(1);

            tracing::info!(
                mode = ?request.mode,
                devices = ?candidate.as_contract().device_ids,
                "switching active GPU selection live"
            );
            old.shutdown_compute().await;

            let next = StoreRuntime::start(
                &runtime.0.config,
                served,
                Some(downloads),
                next_local_generation,
                None,
                Some(request),
            )
            .await
            .map_err(|error| {
                InventoryError::Internal(format!(
                    "Failed to restart inference runtime with new GPU selection: {error}"
                ))
            })?;
            let active_selection = next.serving_device.as_contract();
            *runtime
                .0
                .current
                .write()
                .expect("swappable runtime lock poisoned") = Arc::new(next);
            let next_generation = runtime
                .0
                .generation_counter
                .fetch_add(1, Ordering::AcqRel)
                .saturating_add(1);
            runtime.0.generation_tx.send_replace(next_generation);
            Ok(active_selection)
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
        let active = self.active();
        Box::pin(async move {
            let previous_contexts: std::collections::BTreeMap<ModelId, ContextChoice> = active
                .model_services
                .local
                .configuration()
                .await
                .map(|cfg| {
                    cfg.contexts
                        .into_iter()
                        .map(|entry| (entry.model_id, entry.context))
                        .collect()
                })
                .unwrap_or_default();
            let updated = active.model_services.local.configure(configuration).await?;
            let next_contexts: std::collections::BTreeMap<ModelId, ContextChoice> = updated
                .contexts
                .iter()
                .map(|entry| (entry.model_id.clone(), entry.context))
                .collect();
            let mut changed_models = std::collections::BTreeSet::new();
            for (model_id, choice) in &previous_contexts {
                if next_contexts
                    .get(model_id)
                    .copied()
                    .unwrap_or(ContextChoice::Auto)
                    != *choice
                {
                    changed_models.insert(model_id.clone());
                }
            }
            for (model_id, choice) in &next_contexts {
                if previous_contexts
                    .get(model_id)
                    .copied()
                    .unwrap_or(ContextChoice::Auto)
                    != *choice
                {
                    changed_models.insert(model_id.clone());
                }
            }
            for model_id in changed_models {
                active.instances.cancel_optimizations_for(&model_id);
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
        let active = self.active();
        Box::pin(async move { active.model_services.local.refresh_local().await })
    }

    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        let active = self.active();
        let model_id = model_id.clone();
        Box::pin(async move { active.model_services.local.remove_local(&model_id).await })
    }

    fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_services.local.prune_drafters().await })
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
        let active = self.active();
        Box::pin(async move { active.model_downloads.start(request).await })
    }

    fn list(&self) -> BoxFuture<'_, Result<ModelDownloadsResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.model_downloads.list().await })
    }

    fn cancel(&self, id: &ModelDownloadId) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let active = self.active();
        let id = id.clone();
        Box::pin(async move { active.model_downloads.cancel(&id).await })
    }

    fn acknowledge_failure(
        &self,
        id: &ModelDownloadId,
    ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let active = self.active();
        let id = id.clone();
        Box::pin(async move { active.model_downloads.acknowledge_failure(&id).await })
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
        let active = self.active();
        Box::pin(async move { active.candidates.inspect_with_progress(request, progress).await })
    }

    fn drafters(
        &self,
        request: DrafterCandidatesRequest,
    ) -> BoxFuture<'_, Result<DrafterCandidatesResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.candidates.drafters(request).await })
    }

    fn contexts(
        &self,
        request: ContextCandidatesRequest,
    ) -> BoxFuture<'_, Result<ContextCandidatesResponse, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.candidates.contexts(request).await })
    }

    fn assess_candidate(
        &self,
        candidate: ModelCandidate,
    ) -> BoxFuture<'_, Result<ModelAssessment, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.candidates.assess_candidate(candidate).await })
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
        let active = self.active();
        Box::pin(async move { active.hugging_face.search(request).await })
    }

    fn check(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositoryCheck, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.hugging_face.check(request).await })
    }

    fn resolve(
        &self,
        request: HuggingFaceRepositoryRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositorySnapshot, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.hugging_face.resolve(request).await })
    }

    fn configure_credential(
        &self,
        credential: HuggingFaceCredential,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.hugging_face.configure_credential(credential).await })
    }
}

impl ModelInstanceController for SwappableRuntime {
    fn preview_load(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelLoadPlan, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.instances.preview_load(model_id).await })
    }

    fn ensure_resident(
        &self,
        model_id: String,
    ) -> BoxFuture<'_, Result<ModelInstance, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.instances.ensure_resident(model_id).await })
    }

    fn stop_instance(
        &self,
        instance_id: ModelInstanceId,
    ) -> BoxFuture<'_, Result<(), InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.instances.stop_instance(instance_id).await })
    }

    fn instances(&self) -> BoxFuture<'_, Result<ModelInstancesSnapshot, InventoryError>> {
        let active = self.active();
        Box::pin(async move { active.instances.instances().await })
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
        model: &str,
        progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<Box<dyn ModelInvocation>, ServingError>> {
        let active = self.active();
        let model = model.to_owned();
        Box::pin(async move { active.serving.invoke(&model, progress).await })
    }

    fn host(&self, model: &str) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let active = self.active();
        let model = model.to_owned();
        Box::pin(async move { active.serving.host(&model).await })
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
}

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use futures_util::StreamExt as _;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::{
    CatalogComponent, CatalogInstallationAdmission, CatalogInstallationOperation,
    CatalogInstallationOperationId,
    CatalogInstallationOperationState, CatalogInstallationProgress, CatalogInstallationRemoval,
    CatalogInstallationRetentionReason, CatalogInstallations, CatalogInstallationsInvalidation,
    CatalogInstallationsResponse, CatalogModelOptimizer, CatalogOptimizationProgress,
    CatalogPackageRemover, CustomModelPart, LoadedPackages, ModelDownload, ModelDownloadId, ModelDownloadState,
    ModelDownloads, ModelId, ModelPackageId, ServableModelBundle,
};

use crate::ManagedModelDownloads;
use crate::model_domains::ModelDomainResolver;
use crate::requested_downloads::{RequestedDownload, RequestedPart};

/// Maximum number of completed/failed/cancelled operations retained in memory. Active
/// operations are always retained regardless of this cap.
const MAX_RETAINED_TERMINAL_OPERATIONS: usize = 128;

#[derive(Debug, Clone)]
struct OperationBinding {
    operation_id: CatalogInstallationOperationId,
    model_id: ModelId,
    download_id: ModelDownloadId,
    optimization: Option<CatalogOptimizationProgress>,
}

/// Catalog installations: a download, then kernel tuning for the installed model. Each admitted
/// installation has one job that follows its download and, once the download is verified and
/// published, runs the optimizer. The operation is `Optimizing` until the optimizer ends, its
/// progress `Waiting` while the job waits for the device, and `Completed` once it has ended.
pub struct ManagedCatalogInstallations {
    this: Weak<Self>,
    resolver: Arc<ModelDomainResolver>,
    downloads: Arc<ManagedModelDownloads>,
    remover: Arc<dyn CatalogPackageRemover>,
    optimizer: Arc<dyn CatalogModelOptimizer>,
    operations: RwLock<Vec<OperationBinding>>,
    jobs: Mutex<HashMap<CatalogInstallationOperationId, magnitude_service_utils::owner::Owner>>,
    mutations: tokio::sync::Mutex<()>,
    revision: Arc<AtomicU64>,
    changes: tokio::sync::broadcast::Sender<CatalogInstallationsInvalidation>,
}

impl ManagedCatalogInstallations {
    pub(crate) fn new(
        resolver: Arc<ModelDomainResolver>,
        downloads: Arc<ManagedModelDownloads>,
        remover: Arc<dyn CatalogPackageRemover>,
        optimizer: Arc<dyn CatalogModelOptimizer>,
    ) -> Arc<Self> {
        let (changes, _) = tokio::sync::broadcast::channel(64);
        Arc::new_cyclic(|this| Self {
            this: this.clone(),
            resolver,
            downloads,
            remover,
            optimizer,
            operations: RwLock::new(Vec::new()),
            jobs: Mutex::new(HashMap::new()),
            mutations: tokio::sync::Mutex::new(()),
            revision: Arc::new(AtomicU64::new(0)),
            changes,
        })
    }

    fn invalidate(&self) {
        let revision = self.revision.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        let _ = self.changes.send(CatalogInstallationsInvalidation { revision });
    }

    fn set_optimization(
        &self,
        id: &CatalogInstallationOperationId,
        optimization: Option<CatalogOptimizationProgress>,
    ) {
        let Ok(mut operations) = self.operations.write() else {
            return;
        };
        if let Some(binding) = operations.iter_mut().find(|binding| binding.operation_id == *id) {
            if binding.optimization == optimization {
                return;
            }
            binding.optimization = optimization;
            drop(operations);
            self.invalidate();
        }
    }

    fn prune_terminal_operations(&self) {
        let jobs = self.jobs.lock().expect("catalog installation job lock");
        let Ok(mut operations) = self.operations.write() else {
            return;
        };
        prune_terminal_bindings(
            &mut operations,
            |binding| jobs.contains_key(&binding.operation_id) || binding.optimization.is_some(),
            MAX_RETAINED_TERMINAL_OPERATIONS,
        );
    }

    async fn run(self: Arc<Self>, id: CatalogInstallationOperationId, binding: OperationBinding) {
        self.follow(&id, binding).await;
        self.jobs
            .lock()
            .expect("catalog installation job lock")
            .remove(&id);
        self.set_optimization(&id, None);
        self.prune_terminal_operations();
    }

    /// Follow the download to its end; a completed download is optimized.
    async fn follow(self: &Arc<Self>, id: &CatalogInstallationOperationId, binding: OperationBinding) {
        let mut changes = self.downloads.watch();
        loop {
            let state = match self.downloads.list().await {
                Ok(response) => response
                    .downloads
                    .into_iter()
                    .find(|download| download.id == binding.download_id)
                    .map(|download| download.state),
                Err(error) => {
                    tracing::warn!(operation_id = %id.0, %error, "catalog installation could not read its download");
                    None
                }
            };
            match state {
                Some(ModelDownloadState::Completed) => break,
                Some(ModelDownloadState::Pending { .. } | ModelDownloadState::Downloading { .. }) => {
                    if changes.next().await.is_none() {
                        return;
                    }
                }
                _ => return,
            }
        }
        self.set_optimization(id, Some(CatalogOptimizationProgress::preparing(None)));
        let this = Arc::downgrade(self);
        let progress_id = id.clone();
        self.optimizer
            .optimize_catalog_model(
                binding.model_id,
                Box::new(move |progress| {
                    if let Some(installations) = this.upgrade() {
                        installations.set_optimization(&progress_id, Some(progress));
                    }
                }),
            )
            .await;
    }

    /// Stop the operation's optimization, if it is optimizing or waiting for the device to, and
    /// wait until it has stopped. Returns whether it was.
    async fn stop_optimization(&self, id: &CatalogInstallationOperationId) -> Result<bool, InventoryError> {
        let optimizing = match self.operation(id).await?.state {
            CatalogInstallationOperationState::Optimizing { .. } => true,
            CatalogInstallationOperationState::Completed => false,
            _ => return Ok(false),
        };
        let job = self
            .jobs
            .lock()
            .expect("catalog installation job lock")
            .remove(id);
        let stopped = optimizing || job.is_some();
        if let Some(job) = job {
            job.abort();
            job.ended().await;
        }
        self.set_optimization(id, None);
        self.prune_terminal_operations();
        Ok(stopped)
    }

    fn binding(
        &self,
        id: &CatalogInstallationOperationId,
    ) -> Result<OperationBinding, InventoryError> {
        self.operations
            .read()
            .map_err(|_| InventoryError::Internal("catalog installation lock poisoned".to_owned()))?
            .iter()
            .find(|binding| binding.operation_id == *id)
            .cloned()
            .ok_or_else(|| InventoryError::NotFound(id.0.clone()))
    }

    async fn operation(
        &self,
        id: &CatalogInstallationOperationId,
    ) -> Result<CatalogInstallationOperation, InventoryError> {
        let binding = self.binding(id)?;
        let download = self
            .downloads
            .list()
            .await?
            .downloads
            .into_iter()
            .find(|download| download.id == binding.download_id)
            .ok_or_else(|| InventoryError::NotFound(id.0.clone()))?;
        Ok(operation_from_download(id.clone(), binding, download))
    }

    pub(crate) async fn cleanup_model(&self, model_id: &ModelId) -> Result<(), InventoryError> {
        let package_ids = self.resolver.catalog_cleanup_package_ids(model_id)?;
        self.remove_cleanup_packages(package_ids).await
    }

    pub(crate) async fn remove_cleanup_packages(
        &self,
        package_ids: Vec<ModelPackageId>,
    ) -> Result<(), InventoryError> {
        if !package_ids.is_empty() {
            self.remover
                .remove_catalog_packages(package_ids, LoadedPackages::Keep)
                .await?;
        }
        Ok(())
    }

    pub(crate) fn install<'a>(
        &'a self,
        id: &'a ModelId,
    ) -> BoxFuture<'a, Result<CatalogInstallationAdmission, InventoryError>> {
        Box::pin(async move {
            let _mutation = self.mutations.lock().await;
            let canonical = crate::catalog_models::catalog_id(self.resolver.catalog_definition(id)?);
            self.reject_active(&canonical).await?;
            let bundle = self.resolver.desired_catalog_configuration(&canonical)?.bundle;
            let requested = RequestedDownload {
                model: canonical.clone(),
                part: None,
            };
            self.admit(&canonical, bundle, requested).await
        })
    }

    /// Fetches only one component a found exact target lacks; the found weights stay where they
    /// are and the rest of the bundle is untouched.
    pub(crate) fn install_component<'a>(
        &'a self,
        id: &'a ModelId,
        component: CatalogComponent,
    ) -> BoxFuture<'a, Result<CatalogInstallationAdmission, InventoryError>> {
        Box::pin(async move {
            let _mutation = self.mutations.lock().await;
            let canonical = crate::catalog_models::catalog_id(self.resolver.catalog_definition(id)?);
            self.reject_active(&canonical).await?;
            match self
                .resolver
                .catalog_component_download(&canonical, component)?
            {
                Some(bundle) => {
                    let requested = RequestedDownload {
                        model: canonical.clone(),
                        part: Some(component.into()),
                    };
                    self.admit(&canonical, bundle, requested).await
                }
                None => Ok(CatalogInstallationAdmission::Current),
            }
        })
    }

    async fn reject_active(&self, id: &ModelId) -> Result<(), InventoryError> {
        let existing_bindings = self
            .operations
            .read()
            .map_err(|_| InventoryError::Internal("catalog installation lock poisoned".to_owned()))?
            .iter()
            .filter(|binding| binding.model_id == *id)
            .cloned()
            .collect::<Vec<_>>();
        if existing_bindings.is_empty() {
            return Ok(());
        }
        let mut downloads = self
            .downloads
            .list()
            .await?
            .downloads
            .into_iter()
            .map(|download| (download.id.clone(), download))
            .collect::<HashMap<_, _>>();
        for binding in existing_bindings {
            let Some(download) = downloads.remove(&binding.download_id) else {
                continue;
            };
            let operation = operation_from_download(binding.operation_id.clone(), binding, download);
            if matches!(
                operation.state,
                CatalogInstallationOperationState::Pending { .. }
                    | CatalogInstallationOperationState::Running { .. }
                    | CatalogInstallationOperationState::Optimizing { .. }
            ) {
                return Err(InventoryError::ModelOperation {
                    code: "catalog_installation_active".to_owned(),
                    message: format!("catalog model {id} already has an active installation"),
                    retryable: true,
                });
            }
        }
        Ok(())
    }

    async fn admit(
        &self,
        id: &ModelId,
        bundle: ServableModelBundle,
        requested: RequestedDownload,
    ) -> Result<CatalogInstallationAdmission, InventoryError> {
        let started = self
            .downloads
            .start_requested(bundle, id.clone(), requested)
            .await?;
        let Some(download) = started.download else {
            self.cleanup_model(id).await?;
            return Ok(CatalogInstallationAdmission::Current);
        };
        let operation_id = CatalogInstallationOperationId(download.id.0.clone());
        let binding = OperationBinding {
            operation_id: operation_id.clone(),
            model_id: id.clone(),
            download_id: download.id,
            optimization: None,
        };
        let this = self.this.upgrade().expect("catalog installations are alive while in use");
        // Lock `jobs` before `operations` so an active operation is always visible in `jobs`
        // before it appears in `operations`, and a job that ends at once removes its entry after.
        let mut jobs = self.jobs.lock().expect("catalog installation job lock");
        let job = magnitude_service_utils::owner::spawn(
            "a catalog installation",
            this.run(operation_id.clone(), binding.clone()),
        );
        jobs.insert(operation_id.clone(), job);
        let mut operations = self
            .operations
            .write()
            .map_err(|_| InventoryError::Internal("catalog installation lock poisoned".to_owned()))?;
        operations.push(binding);
        prune_terminal_bindings(
            &mut operations,
            |binding| jobs.contains_key(&binding.operation_id) || binding.optimization.is_some(),
            MAX_RETAINED_TERMINAL_OPERATIONS,
        );
        drop(operations);
        drop(jobs);
        Ok(CatalogInstallationAdmission::Admitted { operation_id })
    }

    pub(crate) async fn remove(
        &self,
        id: &ModelId,
    ) -> Result<CatalogInstallationRemoval, InventoryError> {
        let _mutation = self.mutations.lock().await;
        let canonical = crate::catalog_models::catalog_id(self.resolver.catalog_definition(id)?);
        let id = &canonical;
        let operation_ids = self
            .operations
            .read()
            .map_err(|_| InventoryError::Internal("catalog installation lock poisoned".to_owned()))?
            .iter()
            .filter(|binding| binding.model_id == *id)
            .map(|binding| binding.operation_id.clone())
            .collect::<Vec<_>>();
        for operation_id in operation_ids {
            // An installed model's optimization yields to its removal.
            match self.stop_optimization(&operation_id).await {
                Ok(_) => {}
                Err(InventoryError::NotFound(_)) => continue,
                Err(error) => return Err(error),
            }
            let operation = match self.operation(&operation_id).await {
                Ok(operation) => operation,
                Err(InventoryError::NotFound(_)) => continue,
                Err(error) => return Err(error),
            };
            if matches!(
                operation.state,
                CatalogInstallationOperationState::Pending { .. }
                    | CatalogInstallationOperationState::Running { .. }
            ) {
                return Err(InventoryError::ModelOperation {
                    code: "catalog_installation_active".to_owned(),
                    message: format!(
                        "catalog model {id} has an active installation; cancel it before removal"
                    ),
                    retryable: false,
                });
            }
        }
        // Reconcile before planning so the removal plan sees every managed package
        // that `remove_managed_packages`'s own reconciliation will observe (such as
        // a target's standalone projector package and weights-only discovered group).
        self.resolver
            .inventory
            .ensure_installed_model_inventory()
            .await?;
        let plan = self.resolver.catalog_removal_plan(id)?;
        if !plan.installed {
            return Err(InventoryError::ModelOperation {
                code: "catalog_model_not_installed".to_owned(),
                message: format!("catalog model {id} is not installed"),
                retryable: false,
            });
        }
        // Remove ends every download requested for the model, whatever it keeps, so none resumes.
        self.downloads.forget_requests_for(id);
        if plan.shared {
            return Ok(CatalogInstallationRemoval::Retained {
                reason: CatalogInstallationRetentionReason::SharedMaterial,
            });
        }
        // A found target with nothing of Magnitude's is another app's to keep; with stored parts,
        // removal deletes those no other model needs, even none.
        if plan.externally_owned && !plan.stores_packages {
            return Ok(CatalogInstallationRemoval::Retained {
                reason: CatalogInstallationRetentionReason::ExternalOwnership,
            });
        }
        let reclaimed_bytes = self
            .remover
            .remove_catalog_packages(plan.package_ids, LoadedPackages::Stop)
            .await?;
        Ok(CatalogInstallationRemoval::Removed {
            reclaimed_bytes,
            kept_components: plan.kept_components,
        })
    }

    /// Admits again every download requested before a restart that has not ended, once the files
    /// on this computer are known, by resolving its intent now: a catalog installation or
    /// component through the current catalog, a custom model's part through the current
    /// local-models configuration. A request already admitted again meanwhile is left alone, and
    /// one with nothing left to fetch, or that can no longer be admitted (its model, added model or
    /// drafter choice is gone), ends.
    pub async fn resume_requested_downloads(&self) {
        if let Err(error) = self.resolver.inventory.ensure_installed_model_inventory().await {
            tracing::warn!(%error, "resuming requested downloads before the model inventory is complete");
        }
        for requested in self.downloads.unresumed_requests() {
            if !self.downloads.is_unresumed(&requested) {
                continue;
            }
            let model = self
                .resolver
                .canonical_model_id(requested.model.clone())
                .unwrap_or_else(|_| requested.model.clone());
            let is_catalog = self.resolver.catalog_definition(&model).is_ok();
            let admitted = match (is_catalog, requested.part) {
                (true, None) => self.install(&model).await.map(drop),
                (true, Some(RequestedPart::Projector)) => self
                    .install_component(&model, CatalogComponent::Projector)
                    .await
                    .map(drop),
                (true, Some(RequestedPart::Drafter)) => self
                    .install_component(&model, CatalogComponent::Drafter)
                    .await
                    .map(drop),
                (false, Some(RequestedPart::Projector))
                | (true, Some(RequestedPart::Update)) => {
                    Err(InventoryError::InvalidRequest(format!(
                        "{model} has no such part to download"
                    )))
                }
                (false, None) => self.downloads.start_custom(model, None).await.map(drop),
                (false, Some(RequestedPart::Drafter)) => self
                    .downloads
                    .start_custom(model, Some(CustomModelPart::Drafter))
                    .await
                    .map(drop),
                (false, Some(RequestedPart::Update)) => self
                    .downloads
                    .start_custom(model, Some(CustomModelPart::Update))
                    .await
                    .map(drop),
            };
            if let Err(error) = admitted {
                tracing::warn!(%error, ?requested, "a requested download could not be resumed");
            }
            self.downloads.forget_unresumed_request(&requested);
        }
    }
}

impl CatalogInstallations for ManagedCatalogInstallations {
    /// The current revision, then every change to an operation's download or optimization.
    fn watch_catalog_installations(&self) -> BoxStream<'static, CatalogInstallationsInvalidation> {
        let revision = Arc::clone(&self.revision);
        let downloads = self.downloads.watch().map(move |_| CatalogInstallationsInvalidation {
            revision: revision.fetch_add(1, Ordering::AcqRel).saturating_add(1),
        });
        let optimizations =
            futures_util::stream::unfold(self.changes.subscribe(), |mut receiver| async move {
                loop {
                    match receiver.recv().await {
                        Ok(event) => return Some((event, receiver)),
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                    }
                }
            });
        Box::pin(futures_util::stream::select(downloads, optimizations))
    }

    fn list_catalog_installations(
        &self,
    ) -> BoxFuture<'_, Result<CatalogInstallationsResponse, InventoryError>> {
        Box::pin(async move {
            let bindings = self
                .operations
                .read()
                .map_err(|_| {
                    InventoryError::Internal("catalog installation lock poisoned".to_owned())
                })?
                .clone();
            let mut downloads = self
                .downloads
                .list()
                .await?
                .downloads
                .into_iter()
                .map(|download| (download.id.clone(), download))
                .collect::<HashMap<_, _>>();
            let mut operations = Vec::with_capacity(bindings.len());
            for binding in bindings {
                let Some(download) = downloads.remove(&binding.download_id) else {
                    continue;
                };
                operations.push(operation_from_download(
                    binding.operation_id.clone(),
                    binding,
                    download,
                ));
            }
            Ok(CatalogInstallationsResponse { operations })
        })
    }

    fn cancel_catalog_installation(
        &self,
        id: &CatalogInstallationOperationId,
    ) -> BoxFuture<'_, Result<CatalogInstallationOperation, InventoryError>> {
        let id = id.clone();
        Box::pin(async move {
            // Cancelling an optimization leaves the model installed; its next load tunes.
            if self.stop_optimization(&id).await? {
                return self.operation(&id).await;
            }
            let binding = self.binding(&id)?;
            let download = self.downloads.cancel(&binding.download_id).await?;
            Ok(operation_from_download(id, binding, download))
        })
    }

    fn acknowledge_catalog_installation_failure(
        &self,
        id: &CatalogInstallationOperationId,
    ) -> BoxFuture<'_, Result<CatalogInstallationOperation, InventoryError>> {
        let id = id.clone();
        Box::pin(async move {
            let binding = self.binding(&id)?;
            let download = self
                .downloads
                .acknowledge_failure(&binding.download_id)
                .await?;
            Ok(operation_from_download(id, binding, download))
        })
    }
}

fn operation_from_download(
    operation_id: CatalogInstallationOperationId,
    binding: OperationBinding,
    download: ModelDownload,
) -> CatalogInstallationOperation {
    let progress =
        |stage, completed_bytes, total_bytes, bytes_per_second| CatalogInstallationProgress {
            stage,
            completed_bytes,
            total_bytes,
            bytes_per_second,
        };
    let state = match download.state {
        ModelDownloadState::Pending {
            completed_bytes,
            total_bytes,
        } => CatalogInstallationOperationState::Pending {
            progress: progress(
                magnitude_service_contracts::DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                None,
            ),
        },
        ModelDownloadState::Downloading {
            stage,
            completed_bytes,
            total_bytes,
            bytes_per_second,
        } => CatalogInstallationOperationState::Running {
            progress: progress(stage, completed_bytes, total_bytes, bytes_per_second),
        },
        ModelDownloadState::Completed => match binding.optimization {
            Some(progress) => CatalogInstallationOperationState::Optimizing { progress },
            None => CatalogInstallationOperationState::Completed,
        },
        ModelDownloadState::Failed {
            completed_bytes,
            total_bytes,
            failure,
            acknowledged,
        } => CatalogInstallationOperationState::Failed {
            progress: progress(
                magnitude_service_contracts::DownloadStage::Downloading,
                completed_bytes,
                total_bytes,
                None,
            ),
            failure,
            acknowledged,
        },
        ModelDownloadState::Cancelled {
            completed_bytes,
            total_bytes,
        } => CatalogInstallationOperationState::Cancelled {
            progress: progress(
                magnitude_service_contracts::DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                None,
            ),
        },
    };
    CatalogInstallationOperation {
        operation_id,
        model_id: binding.model_id,
        state,
    }
}

fn prune_terminal_bindings(
    operations: &mut Vec<OperationBinding>,
    is_active: impl Fn(&OperationBinding) -> bool,
    max_terminal: usize,
) {
    let terminal_count = operations.iter().filter(|binding| !is_active(binding)).count();
    let Some(mut excess) = terminal_count.checked_sub(max_terminal) else {
        return;
    };
    if excess == 0 {
        return;
    }
    operations.retain(|binding| {
        if is_active(binding) || excess == 0 {
            true
        } else {
            excess -= 1;
            false
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn binding(index: usize) -> OperationBinding {
        let id = format!("op_{index:03}");
        OperationBinding {
            operation_id: CatalogInstallationOperationId(id.clone()),
            model_id: "qwen3.5-4b:gguf:q4".parse().unwrap(),
            download_id: ModelDownloadId(id),
            optimization: None,
        }
    }

    #[test]
    fn terminal_operation_retention_caps_terminal_entries_and_preserves_active_ones() {
        let mut operations = (0..140).map(binding).collect::<Vec<_>>();
        let active: HashSet<_> = [0, 5, 139]
            .into_iter()
            .map(|index| CatalogInstallationOperationId(format!("op_{index:03}")))
            .collect();

        prune_terminal_bindings(
            &mut operations,
            |entry| active.contains(&entry.operation_id),
            MAX_RETAINED_TERMINAL_OPERATIONS,
        );

        let retained_ids = operations
            .iter()
            .map(|entry| entry.operation_id.0.as_str())
            .collect::<Vec<_>>();
        assert_eq!(retained_ids.len(), MAX_RETAINED_TERMINAL_OPERATIONS + active.len());
        // Active entries are always preserved, including the oldest ones.
        assert!(retained_ids.contains(&"op_000"));
        assert!(retained_ids.contains(&"op_005"));
        assert!(retained_ids.contains(&"op_139"));
        // Oldest 9 terminal entries (1..=4, 6..=10) are pruned; newest 128 (11..=138) remain.
        assert!(!retained_ids.contains(&"op_001"));
        assert!(!retained_ids.contains(&"op_010"));
        assert!(retained_ids.contains(&"op_011"));
        assert!(retained_ids.contains(&"op_138"));
    }
}

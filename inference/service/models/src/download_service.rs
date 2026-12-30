use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use getrandom::fill;
use magnitude_service_contracts::models::{
    LocalModelPart, ModelDownload, ModelDownloadId, ModelDownloadState, ModelDownloads,
    ModelDownloadsInvalidation, ModelDownloadsResponse, ModelId, ModelOptimizationProgress,
    ModelOptimizer, ModelPackage, ModelPackageId, ModelPackageSource, ServableModelBundle,
    StartModelDownloadRequest, StartModelDownloadResponse,
};
use magnitude_service_contracts::{DownloadFailure, DownloadStage, InventoryError, ModelDownloadEvent};

use crate::inventory::ManagedModelStore;
use crate::requested_downloads::RequestedDownload;

/// What a download of a model fetches, worked out from the local-models configuration, Explore
/// defaults, and the files here whenever it is requested or resumed: an added model's files at its
/// pinned commit with the drafter it downloads with, only its projector, only the drafter its
/// choice resolves to, or an added model's files at the commit its repository has moved to.
/// Nothing, when all of it is here.
pub trait ModelAcquisition: Send + Sync + 'static {
    fn bundle(
        &self,
        model_id: ModelId,
        part: Option<LocalModelPart>,
    ) -> BoxFuture<'_, Result<Option<ServableModelBundle>, InventoryError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DownloadAttemptId(String);

#[derive(Debug, Clone, PartialEq, Eq)]
enum DownloadAttempt {
    Pending {
        id: DownloadAttemptId,
        package_id: ModelPackageId,
    },
    Downloading {
        id: DownloadAttemptId,
        package_id: ModelPackageId,
        stage: DownloadStage,
        completed_bytes: u64,
        total_bytes: u64,
        bytes_per_second: Option<u64>,
    },
    Completed {
        id: DownloadAttemptId,
        package_id: ModelPackageId,
    },
    Failed {
        id: DownloadAttemptId,
        package_id: ModelPackageId,
        completed_bytes: u64,
        total_bytes: u64,
        failure: DownloadFailure,
    },
    Cancelled {
        id: DownloadAttemptId,
        package_id: ModelPackageId,
        completed_bytes: u64,
        total_bytes: u64,
    },
}

impl DownloadAttempt {
    fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed { .. } | Self::Failed { .. } | Self::Cancelled { .. }
        )
    }
}

/// Applies a monotonic transition to a download attempt. Once an attempt reaches a terminal state
/// (`Completed`, `Failed`, or `Cancelled`), all subsequent updates are ignored so stale stream
/// events cannot regress a cancelled attempt back to `Downloading` or overwrite it with `Failed`.
fn apply_attempt_transition(current: &mut DownloadAttempt, next: DownloadAttempt) -> bool {
    if current.is_terminal() {
        return false;
    }
    *current = next;
    true
}

/// Maximum number of terminal (completed/failed/cancelled) model downloads retained in memory.
/// Active downloads and all attempt records referenced by retained downloads are always preserved.
const MAX_RETAINED_TERMINAL_DOWNLOADS: usize = 128;

#[derive(Clone)]
pub struct ManagedModelDownloads {
    manager: Arc<ManagedModelStore>,
    records: Arc<RwLock<BTreeMap<DownloadAttemptId, AttemptRecord>>>,
    downloads: Arc<RwLock<BTreeMap<ModelDownloadId, DownloadRecord>>>,
    requests: Arc<Mutex<crate::requested_downloads::RequestedDownloads>>,
    acquisition: Arc<RwLock<Option<Arc<dyn ModelAcquisition>>>>,
    optimizer: Arc<RwLock<Option<Arc<dyn ModelOptimizer>>>>,
    optimization_jobs: Arc<Mutex<HashMap<ModelDownloadId, magnitude_service_utils::owner::Owner>>>,
    starts: Arc<tokio::sync::Mutex<()>>,
    shutting_down: Arc<AtomicBool>,
    revision: Arc<AtomicU64>,
    changes: tokio::sync::broadcast::Sender<ModelDownloadsInvalidation>,
}

#[derive(Debug, Clone)]
struct AttemptRecord {
    attempt: DownloadAttempt,
    package: ModelPackage,
    sequence: u64,
}

#[derive(Debug, Clone)]
struct DownloadRecord {
    id: ModelDownloadId,
    bundle: ServableModelBundle,
    for_model: ModelId,
    attempt_ids: Vec<DownloadAttemptId>,
    optimization: Option<ModelOptimizationProgress>,
    needs_optimization: bool,
    cancelled: bool,
    failure_acknowledged: bool,
    sequence: u64,
}

impl ManagedModelDownloads {
    pub async fn open(manager: Arc<ManagedModelStore>) -> Result<Self, InventoryError> {
        let (changes, _) = tokio::sync::broadcast::channel(64);
        let requests = crate::requested_downloads::RequestedDownloads::load(manager.root());
        Ok(Self {
            manager,
            records: Arc::new(RwLock::new(BTreeMap::new())),
            downloads: Arc::new(RwLock::new(BTreeMap::new())),
            requests: Arc::new(Mutex::new(requests)),
            acquisition: Arc::new(RwLock::new(None)),
            optimizer: Arc::new(RwLock::new(None)),
            optimization_jobs: Arc::new(Mutex::new(HashMap::new())),
            starts: Arc::new(tokio::sync::Mutex::new(())),
            shutting_down: Arc::new(AtomicBool::new(false)),
            revision: Arc::new(AtomicU64::new(0)),
            changes,
        })
    }

    fn invalidate(&self) {
        self.settle_requests();
        let revision = self
            .revision
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        let _ = self.changes.send(ModelDownloadsInvalidation { revision });
    }

    /// Ends every requested download whose download completed, was cancelled, or had its failure
    /// dismissed; a running, optimizing, or undismissed failed download stays requested, so a
    /// restart resumes it.
    fn settle_requests(&self) {
        if self.shutting_down.load(Ordering::Acquire) {
            return;
        }
        let (Ok(attempts), Ok(downloads), Ok(mut requests)) =
            (self.records.read(), self.downloads.read(), self.requests.lock())
        else {
            return;
        };
        let changed = requests.retain_live(|id| {
            downloads.get(id).is_some_and(|record| {
                matches!(
                    model_download(record, &attempts).state,
                    ModelDownloadState::Pending { .. }
                        | ModelDownloadState::Downloading { .. }
                        | ModelDownloadState::Optimizing { .. }
                        | ModelDownloadState::Failed {
                            acknowledged: false,
                            ..
                        }
                )
            })
        });
        drop(downloads);
        drop(attempts);
        if changed {
            self.persist_requests(&mut requests);
        }
    }

    fn change_requests(&self, change: impl FnOnce(&mut crate::requested_downloads::RequestedDownloads) -> bool) {
        let Ok(mut requests) = self.requests.lock() else {
            tracing::warn!("requested download lock poisoned");
            return;
        };
        if change(&mut requests) {
            self.persist_requests(&mut requests);
        }
    }

    /// Persist what this process changed of the requests; a failure keeps it for the next change.
    fn persist_requests(&self, requests: &mut crate::requested_downloads::RequestedDownloads) {
        if let Err(error) = requests.persist(self.manager.root()) {
            tracing::warn!(%error, "failed to persist requested downloads");
        }
    }

    /// Requests a restart interrupted that have not been admitted again.
    pub(crate) fn unresumed_requests(&self) -> Vec<RequestedDownload> {
        self.requests
            .lock()
            .map(|requests| requests.unresumed())
            .unwrap_or_default()
    }

    pub(crate) fn is_unresumed(&self, request: &RequestedDownload) -> bool {
        self.requests
            .lock()
            .is_ok_and(|requests| requests.is_unresumed(request))
    }

    /// Ends an interrupted request that admission did not take up again: everything it asked for
    /// is already here, or it can no longer be admitted.
    pub(crate) fn forget_unresumed_request(&self, request: &RequestedDownload) {
        self.change_requests(|requests| requests.forget_unresumed(request));
    }

    /// Ends every request for a model that was removed.
    pub(crate) fn forget_requests_for(&self, model: &ModelId) {
        self.change_requests(|requests| requests.forget_model(model));
    }

    fn current_acquisition(&self) -> Option<Arc<dyn ModelAcquisition>> {
        self.acquisition
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    fn current_optimizer(&self) -> Option<Arc<dyn ModelOptimizer>> {
        self.optimizer
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Installs or replaces what works out a model download's files. Until one is installed,
    /// downloads are refused and none resumes.
    pub fn set_model_acquisition(&self, acquisition: Arc<dyn ModelAcquisition>) {
        if let Ok(mut slot) = self.acquisition.write() {
            *slot = Some(acquisition);
        }
    }

    /// Installs or replaces the post-download kernel optimizer, attaching optimization jobs for
    /// any active or freshly completed downloads that still need optimization on this device.
    pub(crate) fn set_optimizer(&self, optimizer: Arc<dyn ModelOptimizer>) {
        if let Ok(mut slot) = self.optimizer.write() {
            *slot = Some(optimizer);
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let pending: Vec<(ModelDownloadId, ModelId)> = {
            let (Ok(attempts), Ok(downloads), Ok(jobs)) = (
                self.records.read(),
                self.downloads.read(),
                self.optimization_jobs.lock(),
            ) else {
                return;
            };
            downloads
                .values()
                .filter(|record| {
                    record.needs_optimization
                        && !record.cancelled
                        && !jobs.contains_key(&record.id)
                        && matches!(
                            model_download(record, &attempts).state,
                            ModelDownloadState::Pending { .. }
                                | ModelDownloadState::Downloading { .. }
                                | ModelDownloadState::Completed
                        )
                })
                .map(|record| (record.id.clone(), record.for_model.clone()))
                .collect()
        };
        for (id, model_id) in pending {
            let job = magnitude_service_utils::owner::spawn(
                "a model download's optimization",
                self.clone().run_optimization(id.clone(), model_id),
            );
            if let Ok(mut jobs) = self.optimization_jobs.lock() {
                jobs.insert(id, job);
            }
        }
    }

    /// Detaches and stops any optimization jobs bound to the outgoing device selection while
    /// keeping every active file download running uninterrupted. Downloads that still need
    /// optimization retain `needs_optimization` so the replacement optimizer picks them up.
    pub async fn pause_optimizations(&self) {
        if let Ok(mut slot) = self.optimizer.write() {
            *slot = None;
        }
        let jobs: Vec<magnitude_service_utils::owner::Owner> = self
            .optimization_jobs
            .lock()
            .map(|mut jobs| jobs.drain().map(|(_, job)| job).collect())
            .unwrap_or_default();
        for job in &jobs {
            job.abort();
        }
        for job in jobs {
            job.ended().await;
        }
        let cleared = {
            let Ok(mut downloads) = self.downloads.write() else {
                return;
            };
            let mut changed = false;
            for record in downloads.values_mut() {
                if record.optimization.take().is_some() {
                    changed = true;
                }
            }
            changed
        };
        if cleared {
            self.invalidate();
        }
    }

    /// Stops all optimization jobs and active file downloads when the underlying model store is
    /// being torn down (process exit or store root change). Partial files and persisted
    /// `requested-downloads.json` entries are preserved so the next startup resumes cleanly.
    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        self.pause_optimizations().await;
        self.manager.cancel_all_downloads_and_wait().await;
    }

    /// Admits downloads interrupted by a restart, once the initial store scan completes.
    pub async fn resume_requested_downloads(&self) {
        if self.unresumed_requests().is_empty() {
            return;
        }
        if let Err(error) = self.manager.ensure_installed_model_inventory().await {
            tracing::warn!(%error, "could not scan inventory before resuming requested downloads");
            return;
        }
        for request in self.unresumed_requests() {
            if !self.is_unresumed(&request) {
                continue;
            }
            match self
                .start_model(request.model.clone(), request.part)
                .await
            {
                Ok(StartModelDownloadResponse { download: Some(_) }) => {}
                Ok(StartModelDownloadResponse { download: None }) => {
                    self.forget_unresumed_request(&request);
                }
                Err(error) => {
                    tracing::warn!(
                        model = %request.model,
                        %error,
                        "could not resume interrupted download request"
                    );
                    if !error.transient() {
                        self.forget_unresumed_request(&request);
                    }
                }
            }
        }
    }

    /// Admits a model's download of `part`, resolving its files now.
    pub(crate) async fn start_model(
        &self,
        model_id: ModelId,
        part: Option<LocalModelPart>,
    ) -> Result<StartModelDownloadResponse, InventoryError> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(InventoryError::NotReady(
                "model downloads are shutting down".to_owned(),
            ));
        }
        let acquisition = self.current_acquisition().ok_or_else(|| {
            InventoryError::NotReady("model downloads are not available yet".to_owned())
        })?;
        let requested = RequestedDownload {
            model: model_id.clone(),
            part,
        };
        match acquisition.bundle(model_id.clone(), part).await? {
            Some(bundle) => self.start_requested(bundle, model_id, requested).await,
            None => Ok(StartModelDownloadResponse { download: None }),
        }
    }

    /// Admits a download of `bundle` for `for_model` as `requested`, which is kept until the
    /// download ends so a restart admits it again.
    pub(crate) async fn start_requested(
        &self,
        bundle: ServableModelBundle,
        for_model: ModelId,
        requested: RequestedDownload,
    ) -> Result<StartModelDownloadResponse, InventoryError> {
        let _start_guard = self.starts.lock().await;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(InventoryError::NotReady(
                "model downloads are shutting down".to_owned(),
            ));
        }
        let packages = bundle_packages(&bundle)
            .into_iter()
            .map(|package| self.manager.acquisition_package(package.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        if packages
            .iter()
            .map(|package| &package.id)
            .collect::<BTreeSet<_>>()
            .len()
            != packages.len()
        {
            return Err(InventoryError::InvalidRequest(
                "a separate speculative draft must be distinct from its target".to_owned(),
            ));
        }
        validate_bundle_repository_revisions(&packages)?;
        let active = {
            let existing = self.records.read().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            packages
                .iter()
                .map(|package| {
                    existing
                        .values()
                        .find(|record| {
                            record.package.id == package.id
                                && matches!(
                                    record.attempt,
                                    DownloadAttempt::Pending { .. }
                                        | DownloadAttempt::Downloading { .. }
                                )
                        })
                        .map(|record| record.attempt.clone())
                })
                .collect::<Vec<_>>()
        };
        let candidates = packages
            .iter()
            .zip(&active)
            .filter_map(|(package, attempt)| attempt.is_none().then_some(package.clone()))
            .collect::<Vec<_>>();
        let mut missing = Vec::new();
        for package in candidates {
            match self.manager.acquired_package_from_snapshot(&package.id) {
                Ok(_) => {}
                Err(InventoryError::NotFound(_)) | Err(InventoryError::NotReady(_)) => {
                    missing.push(package);
                }
                Err(error) => return Err(error),
            }
        }
        let new_attempts = missing
            .iter()
            .map(|package| {
                let id = random_attempt_id()?;
                let attempt = DownloadAttempt::Pending {
                    id: id.clone(),
                    package_id: package.id.clone(),
                };
                Ok((id, attempt))
            })
            .collect::<Result<Vec<_>, InventoryError>>()?;
        let streams = self.manager.start_target_downloads(missing.clone()).await?;
        if streams.len() != missing.len() {
            return Err(InventoryError::Internal(
                "download admission returned an unexpected number of streams".to_owned(),
            ));
        }
        let mut admitted = active.into_iter().flatten().collect::<Vec<_>>();
        {
            let mut records = self.records.write().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            let mut sequence = records
                .values()
                .map(|record| record.sequence)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            for (package, (id, attempt)) in missing.iter().zip(&new_attempts) {
                records.insert(
                    id.clone(),
                    AttemptRecord {
                        attempt: attempt.clone(),
                        package: package.clone(),
                        sequence,
                    },
                );
                sequence = sequence.saturating_add(1);
            }
        }
        for ((package, (id, attempt)), stream) in missing
            .into_iter()
            .zip(new_attempts.into_iter())
            .zip(streams)
        {
            magnitude_service_utils::owner::spawn("a download's stream", self.clone().consume(id, package, stream));
            admitted.push(attempt);
        }
        let download = if admitted.is_empty() {
            None
        } else {
            let id = random_download_id()?;
            let mut record = DownloadRecord {
                id: id.clone(),
                bundle,
                for_model: for_model.clone(),
                attempt_ids: admitted
                    .iter()
                    .map(|attempt| attempt_identity(attempt).0)
                    .collect(),
                optimization: None,
                needs_optimization: true,
                cancelled: false,
                failure_acknowledged: false,
                sequence: 0,
            };
            let attempts = self.records.read().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            let projected = model_download(&record, &attempts);
            drop(attempts);
            let mut downloads = self.downloads.write().map_err(|_| {
                InventoryError::Internal("model download registry lock poisoned".to_owned())
            })?;
            record.sequence = downloads
                .values()
                .map(|record| record.sequence)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            downloads.insert(id.clone(), record);
            drop(downloads);
            self.change_requests(|requests| {
                requests.admitted(requested, id.clone());
                true
            });
            if self.current_optimizer().is_some() {
                let job = magnitude_service_utils::owner::spawn(
                    "a model download's optimization",
                    self.clone().run_optimization(id.clone(), for_model),
                );
                if let Ok(mut jobs) = self.optimization_jobs.lock() {
                    jobs.insert(id, job);
                }
            }
            Some(projected)
        };
        if download.is_some() {
            self.prune_terminal_records();
            self.invalidate();
        }
        Ok(StartModelDownloadResponse { download })
    }

    fn set_optimization(
        &self,
        id: &ModelDownloadId,
        optimization: Option<ModelOptimizationProgress>,
    ) {
        let Ok(mut downloads) = self.downloads.write() else {
            return;
        };
        if let Some(record) = downloads.get_mut(id) {
            if record.optimization == optimization {
                return;
            }
            record.optimization = optimization;
            drop(downloads);
            self.invalidate();
        }
    }

    async fn run_optimization(self, id: ModelDownloadId, model_id: ModelId) {
        let finished = self.follow_optimization(&id, model_id).await;
        if let Ok(mut jobs) = self.optimization_jobs.lock() {
            jobs.remove(&id);
        }
        if finished
            && let Ok(mut downloads) = self.downloads.write()
            && let Some(record) = downloads.get_mut(&id)
        {
            record.needs_optimization = false;
        }
        self.set_optimization(&id, None);
        self.prune_terminal_records();
    }

    async fn follow_optimization(&self, id: &ModelDownloadId, model_id: ModelId) -> bool {
        let mut changes = self.watch();
        loop {
            let state = {
                let (Ok(attempts), Ok(downloads)) = (self.records.read(), self.downloads.read())
                else {
                    return true;
                };
                downloads
                    .get(id)
                    .map(|record| model_download(record, &attempts).state)
            };
            match state {
                Some(ModelDownloadState::Completed) => break,
                Some(ModelDownloadState::Pending { .. } | ModelDownloadState::Downloading { .. }) => {
                    if changes.next().await.is_none() {
                        return false;
                    }
                }
                _ => return true,
            }
        }
        let Some(optimizer) = self.current_optimizer() else {
            return false;
        };
        self.set_optimization(id, Some(ModelOptimizationProgress::preparing(None)));
        let downloads = self.clone();
        let progress_id = id.clone();
        optimizer
            .optimize_model(
                model_id,
                Box::new(move |progress| {
                    downloads.set_optimization(&progress_id, Some(progress));
                }),
            )
            .await;
        true
    }

    fn prune_terminal_records(&self) {
        let (Ok(mut records), Ok(mut downloads)) = (self.records.write(), self.downloads.write())
        else {
            return;
        };
        prune_terminal_maps(&mut records, &mut downloads, MAX_RETAINED_TERMINAL_DOWNLOADS);
    }

    fn update(&self, id: &DownloadAttemptId, attempt: DownloadAttempt) -> bool {
        let Ok(mut records) = self.records.write() else {
            return false;
        };
        let Some(record) = records.get_mut(id) else {
            return false;
        };
        if !apply_attempt_transition(&mut record.attempt, attempt) {
            return false;
        }
        drop(records);
        self.invalidate();
        true
    }

    async fn consume(
        self,
        id: DownloadAttemptId,
        package: ModelPackage,
        mut stream: magnitude_service_contracts::DownloadEventStream,
    ) {
        let mut completed_bytes = 0;
        let mut total_bytes = 0;
        let mut terminal = false;
        while let Some(event) = stream.next().await {
            let attempt = match event {
                ModelDownloadEvent::Resolving { .. } => DownloadAttempt::Pending {
                    id: id.clone(),
                    package_id: package.id.clone(),
                },
                ModelDownloadEvent::CheckingSpace {
                    completed_bytes,
                    total_bytes,
                    ..
                } => DownloadAttempt::Downloading {
                    id: id.clone(),
                    package_id: package.id.clone(),
                    stage: DownloadStage::CheckingSpace,
                    completed_bytes,
                    total_bytes,
                    bytes_per_second: None,
                },
                ModelDownloadEvent::Progress {
                    completed_bytes,
                    total_bytes,
                    stage,
                    bytes_per_second,
                    ..
                } => DownloadAttempt::Downloading {
                    id: id.clone(),
                    package_id: package.id.clone(),
                    stage,
                    completed_bytes,
                    total_bytes,
                    bytes_per_second: bytes_per_second.map(|value| value.round() as u64),
                },
                ModelDownloadEvent::Ready { .. } => DownloadAttempt::Completed {
                    id: id.clone(),
                    package_id: package.id.clone(),
                },
                ModelDownloadEvent::Cancelled {
                    completed_bytes,
                    total_bytes,
                    ..
                } => DownloadAttempt::Cancelled {
                    id: id.clone(),
                    package_id: package.id.clone(),
                    completed_bytes,
                    total_bytes,
                },
                ModelDownloadEvent::Failed {
                    error,
                    completed_bytes,
                    total_bytes,
                    ..
                } => DownloadAttempt::Failed {
                    id: id.clone(),
                    package_id: package.id.clone(),
                    completed_bytes,
                    total_bytes,
                    failure: error,
                },
            };
            let is_terminal = attempt.is_terminal();
            (completed_bytes, total_bytes) = attempt_progress(&attempt);
            let failed = matches!(attempt, DownloadAttempt::Failed { .. });
            let applied = self.update(&id, attempt);
            if failed && applied {
                self.stop_failed_bundle_work(&id).await;
            }
            if is_terminal {
                self.prune_terminal_records();
                terminal = true;
                break;
            }
        }
        if !terminal {
            if self.update(
                &id,
                DownloadAttempt::Failed {
                    id: id.clone(),
                    package_id: package.id,
                    completed_bytes,
                    total_bytes,
                    failure: DownloadFailure::Interrupted,
                },
            ) {
                self.stop_failed_bundle_work(&id).await;
            }
            self.prune_terminal_records();
        }
    }

    /// A model download fails as a whole when one of its packages fails. Its other package work is
    /// stopped like a cancellation, so a retry admits fresh work instead of joining an attempt that
    /// belongs to the failed occurrence. Serialized with `self.starts` so a delayed stop cannot
    /// cancel a newly-admitted retry for the same package.
    async fn stop_failed_bundle_work(&self, failed: &DownloadAttemptId) {
        let _start_guard = self.starts.lock().await;
        let siblings = {
            let (Ok(attempts), Ok(downloads)) = (self.records.read(), self.downloads.read()) else {
                return;
            };
            unshared_live_siblings(failed, &downloads, &attempts)
                .into_iter()
                .filter_map(|id| attempts.get(&id).map(|record| (id, record.clone())))
                .collect::<Vec<_>>()
        };
        for (attempt_id, record) in siblings {
            match self
                .manager
                .cancel_package_download(&record.package, false)
                .await
            {
                Ok(()) => {
                    let (completed_bytes, total_bytes) = attempt_progress(&record.attempt);
                    self.update(
                        &attempt_id,
                        DownloadAttempt::Cancelled {
                            id: attempt_id.clone(),
                            package_id: record.package.id,
                            completed_bytes,
                            total_bytes,
                        },
                    );
                }
                // The package work ended on its own after the snapshot above.
                Err(InventoryError::NotFound(_)) => {}
                Err(error) => tracing::warn!(%error, "could not stop package work of a failed model download"),
            }
        }
    }
}

fn prune_terminal_maps(
    records: &mut BTreeMap<DownloadAttemptId, AttemptRecord>,
    downloads: &mut BTreeMap<ModelDownloadId, DownloadRecord>,
    max_terminal: usize,
) {
    let mut terminal_downloads = downloads
        .values()
        .filter(|record| {
            !matches!(
                model_download(record, records).state,
                ModelDownloadState::Pending { .. }
                    | ModelDownloadState::Downloading { .. }
                    | ModelDownloadState::Optimizing { .. }
            )
        })
        .map(|record| (record.sequence, record.id.clone()))
        .collect::<Vec<_>>();
    if let Some(excess) = terminal_downloads.len().checked_sub(max_terminal)
        && excess > 0
    {
        terminal_downloads.sort_by_key(|(sequence, _)| *sequence);
        for (_, id) in terminal_downloads.into_iter().take(excess) {
            downloads.remove(&id);
        }
    }
    let referenced = downloads
        .values()
        .flat_map(|record| record.attempt_ids.iter().cloned())
        .collect::<BTreeSet<_>>();
    records.retain(|id, record| {
        referenced.contains(id)
            || matches!(
                record.attempt,
                DownloadAttempt::Pending { .. } | DownloadAttempt::Downloading { .. }
            )
    });
}

fn bundle_packages(bundle: &ServableModelBundle) -> Vec<&ModelPackage> {
    match bundle {
        ServableModelBundle::Standalone { package, .. } => vec![package],
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            ..
        } => match draft_source {
            magnitude_service_contracts::models::SpeculativeDraftSource::Embedded => vec![target],
            magnitude_service_contracts::models::SpeculativeDraftSource::Separate { draft } => {
                vec![target, draft]
            }
        },
    }
}

fn validate_bundle_repository_revisions(packages: &[ModelPackage]) -> Result<(), InventoryError> {
    let mut revisions = BTreeMap::new();
    for package in packages {
        let ModelPackageSource::HuggingFace {
            repository,
            revision,
        } = &package.source
        else {
            continue;
        };
        if revisions
            .insert(repository, revision)
            .is_some_and(|existing| existing != revision)
        {
            return Err(InventoryError::InvalidRequest(format!(
                "a model bundle cannot require multiple revisions of {repository}"
            )));
        }
    }
    Ok(())
}

fn package_bytes(package: &ModelPackage) -> u64 {
    package
        .files
        .iter()
        .map(|file| file.size_bytes)
        .fold(0_u64, u64::saturating_add)
}

fn model_download(
    record: &DownloadRecord,
    attempts: &BTreeMap<DownloadAttemptId, AttemptRecord>,
) -> ModelDownload {
    let admitted = record
        .attempt_ids
        .iter()
        .filter_map(|id| attempts.get(id))
        .collect::<Vec<_>>();
    let total_bytes = admitted
        .iter()
        .map(|attempt| package_bytes(&attempt.package))
        .fold(0_u64, u64::saturating_add);
    let attempted_bytes = admitted
        .iter()
        .map(|record| match &record.attempt {
            DownloadAttempt::Completed { .. } => package_bytes(&record.package),
            DownloadAttempt::Downloading {
                completed_bytes, ..
            }
            | DownloadAttempt::Failed {
                completed_bytes, ..
            } => *completed_bytes,
            DownloadAttempt::Cancelled {
                completed_bytes, ..
            } => *completed_bytes,
            DownloadAttempt::Pending { .. } => 0,
        })
        .fold(0_u64, u64::saturating_add);
    let completed_bytes = attempted_bytes.min(total_bytes);
    let missing_attempt = admitted.len() != record.attempt_ids.len();
    let state = if record.cancelled {
        ModelDownloadState::Cancelled {
            completed_bytes,
            total_bytes,
        }
    } else if missing_attempt {
        ModelDownloadState::Failed {
            completed_bytes,
            total_bytes,
            failure: DownloadFailure::Internal {
                message: "model download references missing package-attempt state".to_owned(),
            },
            acknowledged: record.failure_acknowledged,
        }
    } else if let Some(failure) = admitted.iter().find_map(|record| match &record.attempt {
        DownloadAttempt::Failed { failure, .. } => Some(failure),
        _ => None,
    }) {
        ModelDownloadState::Failed {
            completed_bytes,
            total_bytes,
            failure: failure.clone(),
            acknowledged: record.failure_acknowledged,
        }
    } else if admitted
        .iter()
        .any(|record| matches!(&record.attempt, DownloadAttempt::Cancelled { .. }))
    {
        ModelDownloadState::Cancelled {
            completed_bytes,
            total_bytes,
        }
    } else if admitted
        .iter()
        .any(|record| matches!(&record.attempt, DownloadAttempt::Downloading { .. }))
    {
        let active = admitted
            .iter()
            .filter_map(|record| match &record.attempt {
                DownloadAttempt::Downloading {
                    stage,
                    bytes_per_second,
                    ..
                } => Some((*stage, *bytes_per_second)),
                _ => None,
            })
            .collect::<Vec<_>>();
        ModelDownloadState::Downloading {
            stage: active
                .first()
                .map(|(stage, _)| *stage)
                .unwrap_or(DownloadStage::Queued),
            completed_bytes,
            total_bytes,
            bytes_per_second: active
                .iter()
                .filter_map(|(_, rate)| *rate)
                .reduce(u64::saturating_add),
        }
    } else if admitted
        .iter()
        .any(|record| matches!(&record.attempt, DownloadAttempt::Pending { .. }))
    {
        ModelDownloadState::Pending {
            completed_bytes,
            total_bytes,
        }
    } else if let Some(progress) = &record.optimization {
        ModelDownloadState::Optimizing {
            progress: progress.clone(),
        }
    } else {
        ModelDownloadState::Completed
    };
    ModelDownload {
        id: record.id.clone(),
        bundle: record.bundle.clone(),
        for_model: record.for_model.clone(),
        state,
    }
}

fn attempt_has_other_live_download(
    attempt_id: &DownloadAttemptId,
    excluded_id: &ModelDownloadId,
    downloads: &BTreeMap<ModelDownloadId, DownloadRecord>,
    attempts: &BTreeMap<DownloadAttemptId, AttemptRecord>,
) -> bool {
    downloads.values().any(|other| {
        other.id != *excluded_id
            && !other.cancelled
            && other.attempt_ids.contains(attempt_id)
            && matches!(
                model_download(other, attempts).state,
                ModelDownloadState::Pending { .. } | ModelDownloadState::Downloading { .. }
            )
    })
}

/// Live package attempts of failed model downloads containing `failed` that no other live download
/// depends on.
fn unshared_live_siblings(
    failed: &DownloadAttemptId,
    downloads: &BTreeMap<ModelDownloadId, DownloadRecord>,
    attempts: &BTreeMap<DownloadAttemptId, AttemptRecord>,
) -> Vec<DownloadAttemptId> {
    downloads
        .values()
        .filter(|download| {
            !download.cancelled
                && download.attempt_ids.contains(failed)
                && matches!(
                    model_download(download, attempts).state,
                    ModelDownloadState::Failed { .. }
                )
        })
        .flat_map(|download| {
            download.attempt_ids.iter().filter(move |sibling| {
                *sibling != failed
                    && attempts.get(*sibling).is_some_and(|record| {
                        matches!(
                            record.attempt,
                            DownloadAttempt::Pending { .. } | DownloadAttempt::Downloading { .. }
                        )
                    })
                    && !attempt_has_other_live_download(sibling, &download.id, downloads, attempts)
            })
        })
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn attempt_progress(attempt: &DownloadAttempt) -> (u64, u64) {
    match attempt {
        DownloadAttempt::Downloading {
            completed_bytes,
            total_bytes,
            ..
        }
        | DownloadAttempt::Failed {
            completed_bytes,
            total_bytes,
            ..
        } => (*completed_bytes, *total_bytes),
        DownloadAttempt::Cancelled {
            completed_bytes,
            total_bytes,
            ..
        } => (*completed_bytes, *total_bytes),
        DownloadAttempt::Pending { .. } | DownloadAttempt::Completed { .. } => (0, 0),
    }
}

fn attempt_identity(
    attempt: &DownloadAttempt,
) -> (DownloadAttemptId, magnitude_service_contracts::models::ModelPackageId) {
    match attempt {
        DownloadAttempt::Pending { id, package_id }
        | DownloadAttempt::Downloading { id, package_id, .. }
        | DownloadAttempt::Completed { id, package_id }
        | DownloadAttempt::Failed { id, package_id, .. }
        | DownloadAttempt::Cancelled { id, package_id, .. } => (id.clone(), package_id.clone()),
    }
}

fn random_attempt_id() -> Result<DownloadAttemptId, InventoryError> {
    let mut bytes = [0_u8; 16];
    fill(&mut bytes).map_err(|error| InventoryError::Internal(error.to_string()))?;
    Ok(DownloadAttemptId(format!(
        "download_{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )))
}

fn random_download_id() -> Result<ModelDownloadId, InventoryError> {
    let mut bytes = [0_u8; 16];
    fill(&mut bytes).map_err(|error| InventoryError::Internal(error.to_string()))?;
    Ok(ModelDownloadId(format!(
        "model_download_{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )))
}

impl ModelDownloads for ManagedModelDownloads {
    fn start(
        &self,
        request: StartModelDownloadRequest,
    ) -> BoxFuture<'_, Result<StartModelDownloadResponse, InventoryError>> {
        Box::pin(self.start_model(request.model_id, request.part))
    }

    fn list(&self) -> BoxFuture<'_, Result<ModelDownloadsResponse, InventoryError>> {
        Box::pin(async move {
            let records = self.records.read().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            let downloads = self.downloads.read().map_err(|_| {
                InventoryError::Internal("model download registry lock poisoned".to_owned())
            })?;
            let mut downloads = downloads.values().collect::<Vec<_>>();
            downloads.sort_by_key(|record| record.sequence);
            Ok(ModelDownloadsResponse {
                downloads: downloads
                    .into_iter()
                    .map(|record| model_download(record, &records))
                    .collect(),
            })
        })
    }

    fn cancel(&self, id: &ModelDownloadId) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let id = id.clone();
        Box::pin(async move {
            // Serialize with `start_requested` so a stale cancel cannot kill a newly-started
            // retry for the same package.
            let _start_guard = self.starts.lock().await;
            enum CancelOutcome {
                StopOptimization,
                CancelAttempts(DownloadRecord, Vec<DownloadAttemptId>),
            }
            let outcome = {
                let attempts = self.records.read().map_err(|_| {
                    InventoryError::Internal("download registry lock poisoned".to_owned())
                })?;
                let mut downloads = self.downloads.write().map_err(|_| {
                    InventoryError::Internal("model download registry lock poisoned".to_owned())
                })?;
                let current = downloads
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| InventoryError::NotFound(id.0.clone()))?;
                let state = model_download(&current, &attempts).state;
                if matches!(state, ModelDownloadState::Optimizing { .. }) {
                    CancelOutcome::StopOptimization
                } else if !matches!(
                    state,
                    ModelDownloadState::Pending { .. } | ModelDownloadState::Downloading { .. }
                ) {
                    CancelOutcome::CancelAttempts(current, Vec::new())
                } else {
                    downloads
                        .get_mut(&id)
                        .expect("active model download must remain retained")
                        .cancelled = true;
                    let record = downloads
                        .get(&id)
                        .cloned()
                        .expect("cancelled model download must remain retained");
                    let unshared_attempt_ids = record
                        .attempt_ids
                        .iter()
                        .filter(|attempt_id| {
                            !attempt_has_other_live_download(attempt_id, &id, &downloads, &attempts)
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    CancelOutcome::CancelAttempts(record, unshared_attempt_ids)
                }
            };
            let (record, unshared_attempt_ids) = match outcome {
                CancelOutcome::StopOptimization => {
                    let job = self
                        .optimization_jobs
                        .lock()
                        .ok()
                        .and_then(|mut jobs| jobs.remove(&id));
                    if let Some(job) = job {
                        job.abort();
                        job.ended().await;
                    }
                    if let Ok(mut downloads) = self.downloads.write()
                        && let Some(record) = downloads.get_mut(&id)
                    {
                        record.needs_optimization = false;
                    }
                    self.set_optimization(&id, None);
                    self.prune_terminal_records();
                    let attempts = self.records.read().map_err(|_| {
                        InventoryError::Internal("download registry lock poisoned".to_owned())
                    })?;
                    let downloads = self.downloads.read().map_err(|_| {
                        InventoryError::Internal("model download registry lock poisoned".to_owned())
                    })?;
                    let record = downloads
                        .get(&id)
                        .ok_or_else(|| InventoryError::NotFound(id.0.clone()))?;
                    return Ok(model_download(record, &attempts));
                }
                CancelOutcome::CancelAttempts(record, unshared) => (record, unshared),
            };
            for attempt_id in unshared_attempt_ids {
                let attempt = self
                    .records
                    .read()
                    .map_err(|_| {
                        InventoryError::Internal("download registry lock poisoned".to_owned())
                    })?
                    .get(&attempt_id)
                    .cloned();
                let Some(attempt) = attempt else {
                    continue;
                };
                if !matches!(
                    attempt.attempt,
                    DownloadAttempt::Pending { .. } | DownloadAttempt::Downloading { .. }
                ) {
                    continue;
                }
                match self
                    .manager
                    .cancel_package_download(&attempt.package, true)
                    .await
                {
                    Ok(()) => {
                        let (completed_bytes, total_bytes) = attempt_progress(&attempt.attempt);
                        self.update(
                            &attempt_id,
                            DownloadAttempt::Cancelled {
                                id: attempt_id.clone(),
                                package_id: attempt.package.id,
                                completed_bytes,
                                total_bytes,
                            },
                        );
                    }
                    // The operation may have crossed its terminal boundary after the
                    // attempt snapshot above. The model-download cancellation is already
                    // durable and remains successful in that race.
                    Err(InventoryError::NotFound(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            let attempts = self.records.read().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            let download = model_download(&record, &attempts);
            drop(attempts);
            self.prune_terminal_records();
            drop(_start_guard);
            self.invalidate();
            Ok(download)
        })
    }

    fn acknowledge_failure(
        &self,
        id: &ModelDownloadId,
    ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>> {
        let id = id.clone();
        Box::pin(async move {
            let attempts = self.records.read().map_err(|_| {
                InventoryError::Internal("download registry lock poisoned".to_owned())
            })?;
            let mut downloads = self.downloads.write().map_err(|_| {
                InventoryError::Internal("model download registry lock poisoned".to_owned())
            })?;
            let record = downloads
                .get(&id)
                .cloned()
                .ok_or_else(|| InventoryError::NotFound(id.0.clone()))?;
            if !matches!(
                model_download(&record, &attempts).state,
                ModelDownloadState::Failed { .. }
            ) {
                return Err(InventoryError::InvalidRequest(format!(
                    "model download {} has not failed",
                    id.0
                )));
            }
            downloads
                .get_mut(&id)
                .expect("failed model download must remain retained")
                .failure_acknowledged = true;
            let download = model_download(
                downloads
                    .get(&id)
                    .expect("acknowledged model download must remain retained"),
                &attempts,
            );
            drop(downloads);
            drop(attempts);
            self.invalidate();
            Ok(download)
        })
    }

    fn watch(&self) -> BoxStream<'static, ModelDownloadsInvalidation> {
        let receiver = self.changes.subscribe();
        let revision = Arc::clone(&self.revision);
        let changes = futures_util::stream::unfold(receiver, |mut receiver| async move {
            loop {
                match receiver.recv().await {
                    Ok(event) => return Some((event, receiver)),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        Box::pin(
            futures_util::stream::once(async move {
                ModelDownloadsInvalidation {
                    revision: revision.load(Ordering::Acquire),
                }
            })
            .chain(changes),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_service_contracts::models::{
        ModelFile, ModelFileId, ModelFileRole, ModelPackageId, ModelPackageProperties,
        ModelPackageSource, SpeculativeDraftSource, SpeculativeMethod,
    };
    use std::path::PathBuf;

    fn test_model() -> ModelId {
        "hf:owner/repository/target.gguf".parse().unwrap()
    }

    fn package(id: &str, size_bytes: u64) -> ModelPackage {
        ModelPackage {
            id: ModelPackageId(id.to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: "owner/repository".to_owned(),
                revision: "a".repeat(40),
            },
            files: vec![ModelFile {
                id: ModelFileId(format!("file_{}", "b".repeat(64))),
                path: PathBuf::from("model.gguf"),
                role: ModelFileRole::Weights,
                size_bytes,
                tensor_storage_bytes: None,
                sha256: "b".repeat(64),
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "Q4".to_owned(),
                quantization_name: "4-bit".to_owned(),
                architecture: "test".to_owned(),
                maximum_context_length: Some(4096),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    fn paired_bundle(target: ModelPackage, draft: ModelPackage) -> ServableModelBundle {
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source: SpeculativeDraftSource::Separate { draft },
            method: SpeculativeMethod::DSpark,
            vision: magnitude_service_contracts::models::VisionChoice::Auto,
        }
    }

    #[test]
    fn bundle_rejects_two_revisions_of_one_repository() {
        let target = package("package_target", 10);
        let mut draft = package("package_draft", 20);
        draft.source = ModelPackageSource::HuggingFace {
            repository: "owner/repository".to_owned(),
            revision: "c".repeat(40),
        };

        assert!(matches!(
            validate_bundle_repository_revisions(&[target, draft]),
            Err(InventoryError::InvalidRequest(_))
        ));
    }

    #[test]
    fn bundle_progress_measures_only_the_admitted_change() {
        let target = package("package_target", 10);
        let draft = package("package_draft", 20);
        let attempt_id = DownloadAttemptId("attempt_draft".to_owned());
        let attempts = BTreeMap::from([(
            attempt_id.clone(),
            AttemptRecord {
                attempt: DownloadAttempt::Downloading {
                    id: attempt_id.clone(),
                    package_id: draft.id.clone(),
                    stage: DownloadStage::Downloading,
                    completed_bytes: 5,
                    total_bytes: 20,
                    bytes_per_second: Some(4),
                },
                package: draft.clone(),
            sequence: 1,
            },
        )]);
        let id = ModelDownloadId("model_download_test".to_owned());
        let record = DownloadRecord {
            id: id.clone(),
            bundle: paired_bundle(target, draft),
            for_model: test_model(),
            attempt_ids: vec![attempt_id],
            cancelled: false,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };

        let projected = model_download(&record, &attempts);
        assert_eq!(projected.id, id);
        assert_eq!(
            projected.state,
            ModelDownloadState::Downloading {
                stage: DownloadStage::Downloading,
                completed_bytes: 5,
                total_bytes: 20,
                bytes_per_second: Some(4),
            }
        );
    }

    #[test]
    fn model_download_preserves_structured_package_failure() {
        let package = package("package_test", 10);
        let attempt_id = DownloadAttemptId("attempt_test".to_owned());
        let attempts = BTreeMap::from([(
            attempt_id.clone(),
            AttemptRecord {
                attempt: DownloadAttempt::Failed {
                    id: attempt_id.clone(),
                    package_id: package.id.clone(),
                    completed_bytes: 0,
                    total_bytes: 10,
                    failure: DownloadFailure::InsufficientDiskSpace {
                        required_bytes: 12,
                        available_bytes: 8,
                    },
                },
                package: package.clone(),
            sequence: 1,
            },
        )]);
        let record = DownloadRecord {
            id: ModelDownloadId("model_download_test".to_owned()),
            bundle: ServableModelBundle::Standalone {
                package,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            for_model: test_model(),
            attempt_ids: vec![attempt_id],
            cancelled: false,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };

        assert!(matches!(
            model_download(&record, &attempts).state,
            ModelDownloadState::Failed {
                failure: DownloadFailure::InsufficientDiskSpace {
                    required_bytes: 12,
                    available_bytes: 8,
                },
                acknowledged: false,
                ..
            }
        ));
    }

    #[test]
    fn missing_package_attempt_state_fails_instead_of_implying_completion() {
        let record = DownloadRecord {
            id: ModelDownloadId("model_download_test".to_owned()),
            bundle: ServableModelBundle::Standalone {
                package: package("package_test", 10),
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            for_model: test_model(),
            attempt_ids: vec![DownloadAttemptId("attempt_missing".to_owned())],
            cancelled: false,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };

        assert!(matches!(
            model_download(&record, &BTreeMap::new()).state,
            ModelDownloadState::Failed {
                failure: DownloadFailure::Internal { message },
                ..
            } if message == "model download references missing package-attempt state"
        ));
    }

    #[test]
    fn shared_package_work_is_retained_only_for_another_live_bundle_download() {
        let package = package("package_test", 10);
        let attempt_id = DownloadAttemptId("attempt_test".to_owned());
        let attempts = BTreeMap::from([(
            attempt_id.clone(),
            AttemptRecord {
                attempt: DownloadAttempt::Pending {
                    id: attempt_id.clone(),
                    package_id: package.id.clone(),
                },
                package: package.clone(),
            sequence: 1,
            },
        )]);
        let first_id = ModelDownloadId("model_download_first".to_owned());
        let second_id = ModelDownloadId("model_download_second".to_owned());
        let record = |id: ModelDownloadId| DownloadRecord {
            id,
            bundle: ServableModelBundle::Standalone {
                package: package.clone(),
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            for_model: test_model(),
            attempt_ids: vec![attempt_id.clone()],
            cancelled: false,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };
        let mut downloads = BTreeMap::from([
            (first_id.clone(), record(first_id.clone())),
            (second_id.clone(), record(second_id.clone())),
        ]);

        assert!(attempt_has_other_live_download(
            &attempt_id,
            &first_id,
            &downloads,
            &attempts,
        ));
        downloads
            .get_mut(&second_id)
            .expect("second download")
            .cancelled = true;
        assert!(!attempt_has_other_live_download(
            &attempt_id,
            &first_id,
            &downloads,
            &attempts,
        ));
    }

    #[test]
    fn a_failed_bundle_stops_its_other_package_work_unless_another_live_download_needs_it() {
        let target = package("package_target", 40);
        let draft = package("package_draft", 10);
        let attempt = |id: &str, package: &ModelPackage, attempt: DownloadAttempt| {
            (
                DownloadAttemptId(id.to_owned()),
                AttemptRecord {
                    attempt,
                    package: package.clone(),
            sequence: 1,
                },
            )
        };
        let target_id = DownloadAttemptId("attempt_target".to_owned());
        let draft_id = DownloadAttemptId("attempt_draft".to_owned());
        let mut attempts = BTreeMap::from([
            attempt(
                "attempt_target",
                &target,
                DownloadAttempt::Downloading {
                    id: target_id.clone(),
                    package_id: target.id.clone(),
                    stage: DownloadStage::Downloading,
                    completed_bytes: 5,
                    total_bytes: 40,
                    bytes_per_second: None,
                },
            ),
            attempt(
                "attempt_draft",
                &draft,
                DownloadAttempt::Failed {
                    id: draft_id.clone(),
                    package_id: draft.id.clone(),
                    completed_bytes: 3,
                    total_bytes: 10,
                    failure: DownloadFailure::NetworkUnavailable,
                },
            ),
        ]);
        let bundle_id = ModelDownloadId("model_download_bundle".to_owned());
        let mut downloads = BTreeMap::from([(
            bundle_id.clone(),
            DownloadRecord {
                id: bundle_id.clone(),
                bundle: paired_bundle(target.clone(), draft.clone()),
                for_model: test_model(),
                attempt_ids: vec![target_id.clone(), draft_id.clone()],
                cancelled: false,
                failure_acknowledged: false,
                optimization: None,
                needs_optimization: false,
            sequence: 1,
            },
        )]);

        assert_eq!(
            unshared_live_siblings(&draft_id, &downloads, &attempts),
            vec![target_id.clone()]
        );

        let standalone_id = ModelDownloadId("model_download_standalone".to_owned());
        downloads.insert(
            standalone_id.clone(),
            DownloadRecord {
                id: standalone_id,
                bundle: ServableModelBundle::Standalone {
                    package: target.clone(),
                    vision: magnitude_service_contracts::models::VisionChoice::Auto,
                },
                for_model: test_model(),
                attempt_ids: vec![target_id.clone()],
                cancelled: false,
                failure_acknowledged: false,
                optimization: None,
                needs_optimization: false,
            sequence: 2,
            },
        );
        assert!(unshared_live_siblings(&draft_id, &downloads, &attempts).is_empty());

        downloads.retain(|id, _| *id == bundle_id);
        attempts.get_mut(&target_id).expect("target attempt").attempt = DownloadAttempt::Completed {
            id: target_id.clone(),
            package_id: target.id.clone(),
        };
        assert!(unshared_live_siblings(&draft_id, &downloads, &attempts).is_empty());
    }

    #[test]
    fn cancelled_bundle_preserves_progress_reached_before_cancellation() {
        let package = package("package_test", 20);
        let attempt_id = DownloadAttemptId("attempt_test".to_owned());
        let attempts = BTreeMap::from([(
            attempt_id.clone(),
            AttemptRecord {
                attempt: DownloadAttempt::Cancelled {
                    id: attempt_id.clone(),
                    package_id: package.id.clone(),
                    completed_bytes: 7,
                    total_bytes: 20,
                },
                package: package.clone(),
            sequence: 1,
            },
        )]);
        let record = DownloadRecord {
            id: ModelDownloadId("model_download_test".to_owned()),
            bundle: ServableModelBundle::Standalone {
                package,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            for_model: test_model(),
            attempt_ids: vec![attempt_id],
            cancelled: true,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };

        assert_eq!(
            model_download(&record, &attempts).state,
            ModelDownloadState::Cancelled {
                completed_bytes: 7,
                total_bytes: 20,
            }
        );
    }

    #[test]
    fn terminal_record_pruning_caps_terminal_downloads_and_drops_unreferenced_attempts() {
        let pkg = package("package_test", 10);
        let mut records = BTreeMap::new();
        let mut downloads = BTreeMap::new();
        for index in 0..135_u64 {
            let attempt_id = DownloadAttemptId(format!("attempt_{index:03}"));
            let download_id = ModelDownloadId(format!("download_{index:03}"));
            let attempt = if index == 0 || index == 134 {
                DownloadAttempt::Pending {
                    id: attempt_id.clone(),
                    package_id: pkg.id.clone(),
                }
            } else {
                DownloadAttempt::Completed {
                    id: attempt_id.clone(),
                    package_id: pkg.id.clone(),
                }
            };
            records.insert(
                attempt_id.clone(),
                AttemptRecord {
                    attempt,
                    package: pkg.clone(),
            sequence: index + 1,
                },
            );
            downloads.insert(
                download_id.clone(),
                DownloadRecord {
                    id: download_id,
                    bundle: ServableModelBundle::Standalone {
                        package: pkg.clone(),
                        vision: magnitude_service_contracts::models::VisionChoice::Auto,
                    },
                    for_model: test_model(),
                    attempt_ids: vec![attempt_id],
                    cancelled: false,
                    failure_acknowledged: false,
                    optimization: None,
                    needs_optimization: false,
            sequence: index + 1,
                },
            );
        }

        prune_terminal_maps(&mut records, &mut downloads, MAX_RETAINED_TERMINAL_DOWNLOADS);

        // 2 active (0, 134) + 128 newest terminal (6..=133) = 130 retained.
        assert_eq!(downloads.len(), MAX_RETAINED_TERMINAL_DOWNLOADS + 2);
        assert_eq!(records.len(), MAX_RETAINED_TERMINAL_DOWNLOADS + 2);
        assert!(downloads.contains_key(&ModelDownloadId("download_000".to_owned())));
        assert!(downloads.contains_key(&ModelDownloadId("download_134".to_owned())));
        assert!(!downloads.contains_key(&ModelDownloadId("download_001".to_owned())));
        assert!(!downloads.contains_key(&ModelDownloadId("download_005".to_owned())));
        assert!(downloads.contains_key(&ModelDownloadId("download_006".to_owned())));
        assert!(!records.contains_key(&DownloadAttemptId("attempt_005".to_owned())));
        assert!(records.contains_key(&DownloadAttemptId("attempt_006".to_owned())));
    }

    #[test]
    fn terminal_attempt_states_never_regress_or_overwrite() {
        let id = DownloadAttemptId("attempt_mono".to_owned());
        let package_id = ModelPackageId("package_mono".to_owned());
        let pending = DownloadAttempt::Pending {
            id: id.clone(),
            package_id: package_id.clone(),
        };
        let downloading = DownloadAttempt::Downloading {
            id: id.clone(),
            package_id: package_id.clone(),
            stage: DownloadStage::Downloading,
            completed_bytes: 5,
            total_bytes: 10,
            bytes_per_second: Some(100),
        };
        let cancelled = DownloadAttempt::Cancelled {
            id: id.clone(),
            package_id: package_id.clone(),
            completed_bytes: 5,
            total_bytes: 10,
        };
        let failed = DownloadAttempt::Failed {
            id: id.clone(),
            package_id: package_id.clone(),
            completed_bytes: 5,
            total_bytes: 10,
            failure: DownloadFailure::Interrupted,
        };
        let completed = DownloadAttempt::Completed {
            id: id.clone(),
            package_id,
        };

        let mut attempt = pending.clone();
        assert!(apply_attempt_transition(&mut attempt, downloading.clone()));
        assert_eq!(attempt, downloading);

        // Once cancelled, stale Downloading/Pending/Failed/Completed updates are ignored.
        assert!(apply_attempt_transition(&mut attempt, cancelled.clone()));
        assert_eq!(attempt, cancelled);
        assert!(!apply_attempt_transition(&mut attempt, downloading.clone()));
        assert!(!apply_attempt_transition(&mut attempt, pending.clone()));
        assert!(!apply_attempt_transition(&mut attempt, failed.clone()));
        assert!(!apply_attempt_transition(&mut attempt, completed.clone()));
        assert_eq!(attempt, cancelled);

        // Completed and Failed are also absorbing.
        let mut completed_attempt = completed.clone();
        assert!(!apply_attempt_transition(&mut completed_attempt, downloading.clone()));
        assert!(!apply_attempt_transition(&mut completed_attempt, failed.clone()));
        assert_eq!(completed_attempt, completed);

        let mut failed_attempt = failed.clone();
        assert!(!apply_attempt_transition(&mut failed_attempt, downloading));
        assert!(!apply_attempt_transition(&mut failed_attempt, cancelled));
        assert_eq!(failed_attempt, failed);
    }

    #[test]
    fn model_download_byte_totals_saturate_instead_of_overflowing() {
        let target = package("package_huge_a", u64::MAX - 10);
        let draft = package("package_huge_b", 100);
        let target_id = DownloadAttemptId("attempt_huge_a".to_owned());
        let draft_id = DownloadAttemptId("attempt_huge_b".to_owned());
        let attempts = BTreeMap::from([
            (
                target_id.clone(),
                AttemptRecord {
                    attempt: DownloadAttempt::Completed {
                        id: target_id.clone(),
                        package_id: target.id.clone(),
                    },
                    package: target.clone(),
            sequence: 1,
                },
            ),
            (
                draft_id.clone(),
                AttemptRecord {
                    attempt: DownloadAttempt::Downloading {
                        id: draft_id.clone(),
                        package_id: draft.id.clone(),
                        stage: DownloadStage::Downloading,
                        completed_bytes: 50,
                        total_bytes: 100,
                        bytes_per_second: None,
                    },
                    package: draft.clone(),
            sequence: 2,
                },
            ),
        ]);
        let record = DownloadRecord {
            id: ModelDownloadId("model_download_huge".to_owned()),
            bundle: paired_bundle(target, draft),
            for_model: test_model(),
            attempt_ids: vec![target_id, draft_id],
            cancelled: false,
            failure_acknowledged: false,
            optimization: None,
            needs_optimization: false,
            sequence: 1,
        };

        let projected = model_download(&record, &attempts);
        assert_eq!(
            projected.state,
            ModelDownloadState::Downloading {
                stage: DownloadStage::Downloading,
                completed_bytes: u64::MAX,
                total_bytes: u64::MAX,
                bytes_per_second: None,
            }
        );
    }

    async fn test_downloads() -> (tempfile::TempDir, tempfile::TempDir, ManagedModelDownloads) {
        let root = tempfile::tempdir().expect("store root");
        let cache = tempfile::tempdir().expect("cache root");
        let config = crate::inventory::InventoryConfig::with_roots(
            root.path().to_path_buf(),
            cache.path().to_path_buf(),
        )
        .expect("inventory config");
        let space: Arc<dyn crate::inventory::DownloadSpace> =
            Arc::new(|_| Ok::<_, std::convert::Infallible>(u64::MAX));
        let store = Arc::new(
            ManagedModelStore::open(config, space)
                .await
                .expect("open store"),
        );
        let downloads = ManagedModelDownloads::open(store)
            .await
            .expect("open downloads");
        (root, cache, downloads)
    }

    fn insert_active_download(
        downloads: &ManagedModelDownloads,
        download_id: &str,
        attempt_id: &str,
        pkg: &ModelPackage,
        completed_bytes: u64,
    ) -> (ModelDownloadId, DownloadAttemptId) {
        let download_id = ModelDownloadId(download_id.to_owned());
        let attempt_id = DownloadAttemptId(attempt_id.to_owned());
        let total_bytes = package_bytes(pkg);
        downloads
            .records
            .write()
            .expect("records")
            .insert(
                attempt_id.clone(),
                AttemptRecord {
                    attempt: DownloadAttempt::Downloading {
                        id: attempt_id.clone(),
                        package_id: pkg.id.clone(),
                        stage: DownloadStage::Downloading,
                        completed_bytes,
                        total_bytes,
                        bytes_per_second: Some(1_000_000),
                    },
                    package: pkg.clone(),
                    sequence: 1,
                },
            );
        downloads
            .downloads
            .write()
            .expect("downloads")
            .insert(
                download_id.clone(),
                DownloadRecord {
                    id: download_id.clone(),
                    bundle: ServableModelBundle::Standalone {
                        package: pkg.clone(),
                        vision: magnitude_service_contracts::models::VisionChoice::Auto,
                    },
                    for_model: test_model(),
                    attempt_ids: vec![attempt_id.clone()],
                    optimization: None,
                    needs_optimization: true,
                    cancelled: false,
                    failure_acknowledged: false,
                    sequence: 1,
                },
            );
        (download_id, attempt_id)
    }

    struct RecordingOptimizer {
        started: Arc<tokio::sync::Notify>,
        release: Option<Arc<tokio::sync::Notify>>,
        invocations: Arc<std::sync::atomic::AtomicUsize>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    impl ModelOptimizer for RecordingOptimizer {
        fn optimize_model(
            &self,
            _model_id: ModelId,
            progress: Box<dyn Fn(ModelOptimizationProgress) + Send + Sync>,
        ) -> BoxFuture<'static, ()> {
            let started = Arc::clone(&self.started);
            let release = self.release.clone();
            let invocations = Arc::clone(&self.invocations);
            let dropped = Arc::clone(&self.dropped);
            Box::pin(async move {
                let _drop_flag = DropFlag(dropped);
                invocations.fetch_add(1, Ordering::SeqCst);
                progress(ModelOptimizationProgress::preparing(None));
                started.notify_waiters();
                if let Some(release) = release {
                    release.notified().await;
                }
            })
        }
    }

    #[tokio::test]
    async fn pause_optimizations_preserves_live_download_progress_and_reattaches_next_optimizer() {
        let (_root, _cache, downloads) = test_downloads().await;
        let pkg = package("package_live", 100);
        let (download_id, attempt_id) =
            insert_active_download(&downloads, "model_download_live", "attempt_live", &pkg, 40);

        let opt_a_invocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opt_a = Arc::new(RecordingOptimizer {
            started: Arc::new(tokio::sync::Notify::new()),
            release: None,
            invocations: Arc::clone(&opt_a_invocations),
            dropped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        downloads.set_optimizer(opt_a);

        // Simulate incremental progress before a device swap.
        let mut watch = downloads.watch();
        let _initial = watch.next().await.expect("initial invalidation");
        assert!(downloads.update(
            &attempt_id,
            DownloadAttempt::Downloading {
                id: attempt_id.clone(),
                package_id: pkg.id.clone(),
                stage: DownloadStage::Downloading,
                completed_bytes: 60,
                total_bytes: 100,
                bytes_per_second: Some(2_000_000),
            },
        ));
        let _ = watch.next().await.expect("60-byte invalidation");

        // Swap out optimizer as `set_devices` does; live download progress must stay intact.
        downloads.pause_optimizations().await;
        let listed = downloads.list().await.expect("list during swap");
        assert_eq!(listed.downloads.len(), 1);
        assert_eq!(
            listed.downloads[0].state,
            ModelDownloadState::Downloading {
                stage: DownloadStage::Downloading,
                completed_bytes: 60,
                total_bytes: 100,
                bytes_per_second: Some(2_000_000),
            }
        );

        // Incremental progress keeps advancing uninterrupted across the swap window.
        assert!(downloads.update(
            &attempt_id,
            DownloadAttempt::Downloading {
                id: attempt_id.clone(),
                package_id: pkg.id.clone(),
                stage: DownloadStage::Downloading,
                completed_bytes: 85,
                total_bytes: 100,
                bytes_per_second: Some(3_000_000),
            },
        ));
        let _ = watch.next().await.expect("85-byte invalidation");
        let listed = downloads.list().await.expect("list after progress");
        assert_eq!(
            listed.downloads[0].state,
            ModelDownloadState::Downloading {
                stage: DownloadStage::Downloading,
                completed_bytes: 85,
                total_bytes: 100,
                bytes_per_second: Some(3_000_000),
            }
        );

        // Install replacement optimizer (new GPU selection) and complete the download.
        let opt_b_started = Arc::new(tokio::sync::Notify::new());
        let opt_b_invocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opt_b = Arc::new(RecordingOptimizer {
            started: Arc::clone(&opt_b_started),
            release: None,
            invocations: Arc::clone(&opt_b_invocations),
            dropped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        downloads.set_optimizer(opt_b);
        assert!(downloads.update(
            &attempt_id,
            DownloadAttempt::Completed {
                id: attempt_id.clone(),
                package_id: pkg.id,
            },
        ));
        tokio::time::timeout(std::time::Duration::from_secs(2), opt_b_started.notified())
            .await
            .expect("replacement optimizer must run after active download completes");
        assert_eq!(opt_a_invocations.load(Ordering::SeqCst), 0);
        assert_eq!(opt_b_invocations.load(Ordering::SeqCst), 1);
        assert_eq!(downloads.list().await.expect("list").downloads[0].id, download_id);
    }

    #[tokio::test]
    async fn pause_optimizations_restarts_in_flight_optimization_on_replacement_optimizer() {
        let (_root, _cache, downloads) = test_downloads().await;
        let pkg = package("package_opt", 100);
        let (download_id, attempt_id) =
            insert_active_download(&downloads, "model_download_opt", "attempt_opt", &pkg, 100);
        assert!(downloads.update(
            &attempt_id,
            DownloadAttempt::Completed {
                id: attempt_id.clone(),
                package_id: pkg.id,
            },
        ));

        let opt_a_started = Arc::new(tokio::sync::Notify::new());
        let opt_a_release = Arc::new(tokio::sync::Notify::new());
        let opt_a_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let opt_a_invocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        downloads.set_optimizer(Arc::new(RecordingOptimizer {
            started: Arc::clone(&opt_a_started),
            release: Some(Arc::clone(&opt_a_release)),
            invocations: Arc::clone(&opt_a_invocations),
            dropped: Arc::clone(&opt_a_dropped),
        }));
        tokio::time::timeout(std::time::Duration::from_secs(2), opt_a_started.notified())
            .await
            .expect("initial optimizer starts");
        assert!(matches!(
            downloads.list().await.expect("list").downloads[0].state,
            ModelDownloadState::Optimizing { .. }
        ));

        // Device swap aborts old optimization and clears optimizing state without dropping intent.
        downloads.pause_optimizations().await;
        assert!(opt_a_dropped.load(Ordering::SeqCst));
        assert_eq!(
            downloads.list().await.expect("list after pause").downloads[0].state,
            ModelDownloadState::Completed
        );

        // Replacement optimizer automatically re-runs optimization for the new device selection.
        let opt_b_started = Arc::new(tokio::sync::Notify::new());
        let opt_b_invocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        downloads.set_optimizer(Arc::new(RecordingOptimizer {
            started: Arc::clone(&opt_b_started),
            release: None,
            invocations: Arc::clone(&opt_b_invocations),
            dropped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }));
        tokio::time::timeout(std::time::Duration::from_secs(2), opt_b_started.notified())
            .await
            .expect("replacement optimizer restarts interrupted optimization");
        assert_eq!(opt_a_invocations.load(Ordering::SeqCst), 1);
        assert_eq!(opt_b_invocations.load(Ordering::SeqCst), 1);
        assert_eq!(downloads.list().await.expect("list").downloads[0].id, download_id);
    }

    #[tokio::test]
    async fn shutdown_preserves_requested_downloads_and_refuses_new_starts() {
        let (root, _cache, downloads) = test_downloads().await;
        let pkg = package("package_shutdown", 100);
        let (download_id, _attempt_id) = insert_active_download(
            &downloads,
            "model_download_shutdown",
            "attempt_shutdown",
            &pkg,
            25,
        );
        let requested = RequestedDownload {
            model: test_model(),
            part: None,
        };
        downloads.change_requests(|requests| {
            requests.admitted(requested.clone(), download_id);
            true
        });

        downloads.shutdown().await;

        // Persisted request must survive teardown so the next startup resumes it.
        let reloaded = crate::requested_downloads::RequestedDownloads::load(root.path());
        assert_eq!(reloaded.unresumed(), vec![requested]);

        // Subsequent start attempts on the shut-down manager are refused cleanly.
        assert!(matches!(
            downloads.start_model(test_model(), None).await,
            Err(InventoryError::NotReady(_))
        ));
    }

    struct Refusing(fn() -> InventoryError);

    impl ModelAcquisition for Refusing {
        fn bundle(
            &self,
            _model_id: ModelId,
            _part: Option<LocalModelPart>,
        ) -> BoxFuture<'_, Result<Option<ServableModelBundle>, InventoryError>> {
            Box::pin(async move { Err((self.0)()) })
        }
    }

    /// A download interrupted by a restart outlives a startup that could not resolve it, such as
    /// one without a network (#674), and ends once its model is no longer added.
    #[tokio::test]
    async fn an_interrupted_download_outlives_a_failure_that_can_pass() {
        let upstream: fn() -> InventoryError =
            || InventoryError::Upstream("dns error".to_owned());
        let assessment: fn() -> InventoryError = || InventoryError::ModelOperation {
            code: "assessment_failed".to_owned(),
            message: "no certified layout".to_owned(),
            retryable: true,
        };
        let removed: fn() -> InventoryError =
            || InventoryError::NotFound("not a model added from Hugging Face".to_owned());
        for (failure, kept) in [(upstream, true), (assessment, true), (removed, false)] {
            let (root, _cache, downloads) = test_downloads().await;
            let requested = RequestedDownload {
                model: test_model(),
                part: None,
            };
            downloads.change_requests(|requests| {
                requests.admitted(requested.clone(), ModelDownloadId("model_download".to_owned()));
                true
            });

            let restarted = ManagedModelDownloads::open(Arc::clone(&downloads.manager))
                .await
                .expect("reopen downloads");
            restarted.set_model_acquisition(Arc::new(Refusing(failure)));
            restarted.resume_requested_downloads().await;

            let stored = crate::requested_downloads::RequestedDownloads::load(root.path());
            let expected = if kept { vec![requested] } else { Vec::new() };
            assert_eq!(stored.unresumed(), expected, "{}", failure());
        }
    }
}

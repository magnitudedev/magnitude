use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use std::time::Instant;

use futures_util::future::BoxFuture;
use futures_util::{StreamExt, stream};
use getrandom::fill;
use hf_hub::HFError;
use magnitude_service_contracts::models::ModelPackage;
use magnitude_service_contracts::{
    ContentIdentity, DownloadEventStream, DownloadFailure, DownloadFileProgress, DownloadStage,
    HuggingFaceAccess,
    Integrity, InventoryError, InventoryModel, InventoryProperties, ModelAvailability,
    ModelComponent, ModelDownloadEvent, ModelLocation, ModelSource,
};
use seismic_io::Privacy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha2_state::digest::common::hazmat::{SerializableState, SerializedState};
use sha2_state::{Digest as StateDigest, Sha256 as StatefulSha256};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::watch;

use crate::hugging_face::{
    HubAccessRefusal, HubCredential, PROXY_AUTH_REQUIRED_MESSAGE, classify_hub_access_refusal,
    classify_hub_response_refusal, error_chain, hub_forbidden_message, is_proxy_auth_error,
    is_proxy_auth_reqwest_error, require_requested_revision, revision_metadata_url,
};
use crate::identity::{content_id, inventory_entry_id};
use crate::inventory::{DownloadSpace, ManagedModelStore, build_model, hf_repo_dir, now};
use crate::store_fs::{ensure_owned_directory as ensure_store_directory, try_lock_repository};
use crate::validation::ValidatedDownloadPackage;

const MAX_ATTEMPTS: usize = 5;
const INTEGRITY_CHECKPOINT_INTERVAL: u64 = 256 * 1024 * 1024;
const MAX_INTEGRITY_RECORD_BYTES: u64 = 4 * 1024;
/// Buffer size for coalescing streamed HTTP chunks before writing to the partial file:
/// matches XNU's 1 MiB `MAX_UPL_SIZE` cluster size so `F_NOCACHE` writes land cleanly
/// without per-chunk partial-cluster overhead.
const DOWNLOAD_WRITE_BUFFER_BYTES: usize = 1024 * 1024;
/// Longest a source request may go without delivering bytes before the attempt is abandoned as a
/// retryable network interruption.
const SOURCE_STALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Initial and maximum backoff when another process holds a repository's filesystem lock.
const REPOSITORY_LOCK_INITIAL_BACKOFF: Duration = Duration::from_millis(25);
const REPOSITORY_LOCK_MAX_BACKOFF: Duration = Duration::from_millis(250);

/// The store's writes to its volume, their one owner: the space the
/// volume's reserve leaves them ([`DownloadSpace`]), every byte the store's
/// downloads wrote there (beside which that space judges what other
/// programs write), and what every live download has left to write.
pub(crate) struct VolumeWrites {
    space: Arc<dyn DownloadSpace>,
    ledger: std::sync::Mutex<WriteLedger>,
}

#[derive(Default)]
struct WriteLedger {
    written: u64,
    /// The bytes every live download has left to write.
    committed: u64,
}

impl VolumeWrites {
    pub(crate) fn new(space: Arc<dyn DownloadSpace>) -> Self {
        Self {
            space,
            ledger: std::sync::Mutex::new(WriteLedger::default()),
        }
    }

    fn ledger(&self) -> std::sync::MutexGuard<'_, WriteLedger> {
        self.ledger
            .lock()
            .expect("a volume's write ledger is never left mid-update")
    }

    /// The bytes the volume lets the store's downloads still write.
    fn space(&self, ledger: &WriteLedger) -> Result<u64, DownloadError> {
        self.space
            .available_bytes(ledger.written)
            .map_err(|error| DownloadError {
                kind: DownloadErrorKind::FileSystem,
                message: error.to_string(),
                retryable: true,
                resumable: true,
            })
    }

    /// A download of `required_bytes`, beside the bytes the volume leaves
    /// it after every live download's: admitted, its bytes then reserved
    /// until it writes them or ends, where they fit; refused otherwise.
    #[cfg(test)]
    fn admit(
        self: &Arc<Self>,
        required_bytes: u64,
    ) -> Result<(u64, Result<DownloadWrites, DownloadError>), DownloadError> {
        let (available_bytes, result) = self.admit_batch(&[required_bytes])?;
        Ok((
            available_bytes,
            result.map(|mut writes| writes.pop().expect("one size yields one handle")),
        ))
    }

    /// A batch of downloads whose individual byte needs are `sizes`, admitted
    /// atomically under one ledger lock: checks `sum(sizes) <= available`, then
    /// commits each package's own size to its own [`DownloadWrites`] handle so
    /// companions never double-count each other.
    fn admit_batch(
        self: &Arc<Self>,
        sizes: &[u64],
    ) -> Result<(u64, Result<Vec<DownloadWrites>, DownloadError>), DownloadError> {
        let mut ledger = self.ledger();
        let available_bytes = self.space(&ledger)?.saturating_sub(ledger.committed);
        let total_required = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        if total_required > available_bytes {
            return Ok((
                available_bytes,
                Err(insufficient_space(total_required, available_bytes)),
            ));
        }
        ledger.committed = ledger.committed.saturating_add(total_required);
        let handles = sizes
            .iter()
            .copied()
            .map(|size| DownloadWrites {
                volume: Arc::clone(self),
                remaining: AtomicU64::new(size),
            })
            .collect();
        Ok((available_bytes, Ok(handles)))
    }
}

fn insufficient_space(required_bytes: u64, available_bytes: u64) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::InsufficientDiskSpace {
            required_bytes,
            available_bytes,
        },
        message: "insufficient disk space".to_owned(),
        retryable: false,
        resumable: true,
    }
}

/// One admitted download's writes to the store's volume
/// ([`VolumeWrites::admit`]). Before each write, the space the volume leaves
/// must still hold what every live download has left to write; a download
/// refused writes nothing more, its partial files kept to resume.
struct DownloadWrites {
    volume: Arc<VolumeWrites>,
    /// Changed only under the volume's ledger.
    remaining: AtomicU64,
}

impl DownloadWrites {
    /// Writes to a volume without bound, for tests of what a download
    /// fetches.
    #[cfg(test)]
    fn unbounded() -> Self {
        let space: Arc<dyn DownloadSpace> = Arc::new(|_| Ok::<_, std::convert::Infallible>(u64::MAX));
        let (_, writes) = Arc::new(VolumeWrites::new(space)).admit(0).expect("unbounded space");
        writes.expect("unbounded space")
    }

    /// Refused where the volume no longer holds what every live download
    /// has left to write.
    fn admit(&self) -> Result<(), DownloadError> {
        let ledger = self.volume.ledger();
        let space = self.volume.space(&ledger)?;
        if ledger.committed > space {
            let remaining = self.remaining.load(Ordering::Acquire);
            let others = ledger.committed - remaining;
            return Err(insufficient_space(remaining, space.saturating_sub(others)));
        }
        Ok(())
    }

    fn wrote(&self, bytes: u64) {
        let mut ledger = self.volume.ledger();
        let remaining = self.remaining.load(Ordering::Acquire);
        let settled = bytes.min(remaining);
        self.remaining.store(remaining - settled, Ordering::Release);
        ledger.written += bytes;
        ledger.committed -= settled;
    }
}

impl Drop for DownloadWrites {
    fn drop(&mut self) {
        let mut ledger = self.volume.ledger();
        ledger.committed -= *self.remaining.get_mut();
    }
}

pub(crate) struct DownloadOperation {
    sender: watch::Sender<ModelDownloadEvent>,
    control: TransferControl,
    discard_partial: AtomicBool,
    finished: watch::Sender<bool>,
}

struct FinishOnDrop(watch::Sender<bool>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

impl DownloadOperation {
    fn new(initial: ModelDownloadEvent) -> Self {
        Self {
            sender: watch::channel(initial).0,
            control: TransferControl::new(SOURCE_STALL_TIMEOUT),
            discard_partial: AtomicBool::new(false),
            finished: watch::channel(false).0,
        }
    }

    fn subscribe(&self) -> DownloadEventStream {
        watch_stream(self.sender.subscribe())
    }

    fn cancel(&self) {
        self.control.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.control.is_cancelled()
    }

    async fn wait_finished(&self) {
        let mut receiver = self.finished.subscribe();
        let _ = receiver.wait_for(|done| *done).await;
    }

    fn ensure_active(&self) -> Result<(), DownloadError> {
        if self.is_cancelled() {
            Err(cancelled_error())
        } else {
            Ok(())
        }
    }
}

/// Bounds every wait on the model source. Cancellation ends a wait immediately, so a stalled
/// request or a retry backoff never delays settling a cancelled operation, and a wait that
/// receives nothing for `stall_timeout` becomes a retryable network interruption.
struct TransferControl {
    cancelled: watch::Sender<bool>,
    stall_timeout: Duration,
}

impl TransferControl {
    fn new(stall_timeout: Duration) -> Self {
        Self {
            cancelled: watch::channel(false).0,
            stall_timeout,
        }
    }

    fn cancel(&self) {
        self.cancelled.send_replace(true);
    }

    fn is_cancelled(&self) -> bool {
        *self.cancelled.borrow()
    }

    async fn cancellation(&self) {
        let mut receiver = self.cancelled.subscribe();
        let _ = receiver.wait_for(|cancelled| *cancelled).await;
    }

    async fn source_wait<T>(&self, future: impl Future<Output = T>) -> Result<T, DownloadError> {
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            result = tokio::time::timeout(self.stall_timeout, future) => {
                result.map_err(|_| source_stalled(self.stall_timeout))
            }
        }
    }

    async fn backoff(&self, delay: Duration) -> Result<(), DownloadError> {
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            () = tokio::time::sleep(delay) => Ok(()),
        }
    }
}

#[derive(Debug, serde::Deserialize)]
struct HubApiModel {
    sha: Option<String>,
    #[serde(default)]
    siblings: Vec<HubApiSibling>,
}

#[derive(Debug, serde::Deserialize)]
struct HubApiSibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<HubApiLfs>,
}

#[derive(Debug, serde::Deserialize)]
struct HubApiLfs {
    sha256: String,
    size: u64,
}

#[derive(Debug)]
struct ResolvedRemoteMetadata {
    size: u64,
    sha256: Option<String>,
}

struct DownloadComponentPaths {
    partial: PathBuf,
    blob: PathBuf,
    checkpoint: PathBuf,
}

#[derive(Clone)]
struct DownloadIntegrity {
    digest: Option<StatefulSha256>,
    bytes: u64,
    checkpointed_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DownloadIntegrityRecord {
    content: ContentIdentity,
    expected_size: u64,
    completed_bytes: u64,
    sha256_state: Option<Vec<u8>>,
}

impl DownloadComponentPaths {
    fn new(blobs: &Path, content_key: &str) -> Self {
        Self {
            blob: blobs.join(content_key),
            partial: blobs.join(format!("{content_key}.incomplete")),
            checkpoint: blobs.join(format!("{content_key}.integrity")),
        }
    }
}

impl DownloadIntegrityRecord {
    fn restore(self, content: &ContentIdentity, expected_size: u64) -> Option<DownloadIntegrity> {
        if &self.content != content
            || self.expected_size != expected_size
            || self.completed_bytes > expected_size
        {
            return None;
        }
        let digest = match (content, self.sha256_state) {
            (ContentIdentity::Sha256 { .. }, Some(bytes)) => {
                let serialized =
                    SerializedState::<StatefulSha256>::try_from(bytes.as_slice()).ok()?;
                Some(StatefulSha256::deserialize(&serialized).ok()?)
            }
            (ContentIdentity::Sha256 { .. }, None) | (_, Some(_)) => return None,
            (_, None) => None,
        };
        Some(DownloadIntegrity {
            digest,
            bytes: self.completed_bytes,
            checkpointed_bytes: self.completed_bytes,
        })
    }
}

impl DownloadIntegrity {
    fn empty(component: &ModelComponent) -> Self {
        Self {
            digest: matches!(&component.content, ContentIdentity::Sha256 { .. })
                .then(StatefulSha256::new),
            bytes: 0,
            checkpointed_bytes: 0,
        }
    }

    fn restore(
        component: &ModelComponent,
        record: DownloadIntegrityRecord,
    ) -> Result<Self, DownloadError> {
        record
            .restore(&component.content, component.size_bytes)
            .ok_or_else(|| invalid_checkpoint(component))
    }

    fn update(&mut self, bytes: &[u8]) -> Result<(), DownloadError> {
        let count = u64::try_from(bytes.len()).map_err(|_| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download chunk size overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        self.bytes = self.bytes.checked_add(count).ok_or_else(|| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download byte count overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        if let Some(digest) = self.digest.as_mut() {
            digest.update(bytes);
        }
        Ok(())
    }

    fn record(&self, component: &ModelComponent) -> DownloadIntegrityRecord {
        DownloadIntegrityRecord {
            content: component.content.clone(),
            expected_size: component.size_bytes,
            completed_bytes: self.bytes,
            sha256_state: self
                .digest
                .as_ref()
                .map(|digest| digest.serialize().as_slice().to_vec()),
        }
    }

    fn needs_checkpoint(&self) -> bool {
        self.bytes.saturating_sub(self.checkpointed_bytes) >= INTEGRITY_CHECKPOINT_INTERVAL
    }

    fn mark_checkpointed(&mut self) {
        self.checkpointed_bytes = self.bytes;
    }

    fn verify(&self, component: &ModelComponent) -> Result<(), DownloadError> {
        if self.bytes != component.size_bytes {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("unexpected size for {}", component.path.display()),
                retryable: true,
                resumable: true,
            });
        }
        let ContentIdentity::Sha256 { value: expected } = &component.content else {
            return Ok(());
        };
        let actual = self
            .digest
            .clone()
            .expect("SHA-256 content has an integrity digest")
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if &actual != expected {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("SHA-256 mismatch for {}", component.path.display()),
                retryable: false,
                resumable: false,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum DownloadErrorKind {
    Cancelled,
    InsufficientDiskSpace {
        required_bytes: u64,
        available_bytes: u64,
    },
    SourceUnavailable,
    CredentialRejected,
    GatedAccessDenied {
        credentialed: bool,
    },
    SourceAccessRefused {
        reason: Option<String>,
    },
    MissingSource,
    Network,
    ProxyAuthenticationRequired,
    Integrity,
    FileSystem,
    InvalidRequest,
    Internal,
}

#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
struct DownloadError {
    kind: DownloadErrorKind,
    message: String,
    retryable: bool,
    resumable: bool,
}

impl DownloadError {
    /// Records that the request the Hub refused with `GatedRepo` 403 presented the configured
    /// token. Non-gated 403 refusals (`SourceAccessRefused`) are unaffected.
    fn presented_credential(mut self, credentialed: bool) -> Self {
        if let DownloadErrorKind::GatedAccessDenied { credentialed: denied } = &mut self.kind {
            *denied |= credentialed;
        }
        self
    }

    fn resumable(&self) -> bool {
        self.resumable
    }

    fn retryable(&self) -> bool {
        self.retryable
    }

    fn to_failure(&self) -> Option<DownloadFailure> {
        Some(match &self.kind {
            DownloadErrorKind::Cancelled => return None,
            DownloadErrorKind::InsufficientDiskSpace {
                required_bytes,
                available_bytes,
            } => DownloadFailure::InsufficientDiskSpace {
                required_bytes: *required_bytes,
                available_bytes: *available_bytes,
            },
            DownloadErrorKind::CredentialRejected
            | DownloadErrorKind::GatedAccessDenied {
                credentialed: false,
            } => DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::SignIn,
            },
            DownloadErrorKind::GatedAccessDenied { credentialed: true } => {
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::AcceptTerms,
                }
            }
            DownloadErrorKind::SourceAccessRefused { reason } => {
                DownloadFailure::SourceAccessRefused {
                    message: hub_forbidden_message(reason.as_deref()),
                }
            }
            DownloadErrorKind::SourceUnavailable | DownloadErrorKind::MissingSource => {
                DownloadFailure::SourceUnavailable
            }
            DownloadErrorKind::Network => DownloadFailure::NetworkUnavailable,
            DownloadErrorKind::ProxyAuthenticationRequired => {
                DownloadFailure::ProxyAuthenticationRequired
            }
            DownloadErrorKind::Integrity => DownloadFailure::CorruptDownload,
            DownloadErrorKind::FileSystem => DownloadFailure::LocalStorageFailure,
            DownloadErrorKind::InvalidRequest => DownloadFailure::Internal {
                message: self.message.clone(),
            },
            DownloadErrorKind::Internal => DownloadFailure::Internal {
                message: self.message.clone(),
            },
        })
    }
}

enum SpaceAdmission {
    Checked {
        required_bytes: u64,
        available_bytes: u64,
        writes: Result<DownloadWrites, DownloadError>,
    },
    Failed(DownloadError),
}

impl ManagedModelStore {
    pub(crate) async fn start_target_downloads(
        &self,
        packages: Vec<ModelPackage>,
    ) -> Result<Vec<DownloadEventStream>, InventoryError> {
        let packages = packages
            .into_iter()
            .map(|package| {
                let package_id = package.id.clone();
                let key = package_download_key(&package);
                ValidatedDownloadPackage::new(package).map(|package| (package_id, key, package))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut resolved_packages = Vec::with_capacity(packages.len());
        for (package_id, key, package) in packages {
            let installed = match self.acquired_package_from_snapshot(&package_id) {
                Ok((_package, resolved)) => Some(resolved.model),
                Err(InventoryError::NotFound(_)) | Err(InventoryError::NotReady(_)) => None,
                Err(error) => return Err(error),
            };
            resolved_packages.push((key, package, installed));
        }
        // What each package to admit would write, known before any operation is admitted: a
        // failed probe of its sources admits none. The probes run without the operations lock,
        // so cancellations and releases are not held up behind them; a package whose operation
        // ended in the meantime is probed on the next round.
        let mut owns = std::collections::BTreeMap::new();
        let mut operations = loop {
            let operations = self.operations.lock().await;
            let unprobed = resolved_packages
                .iter()
                .filter(|(key, _, installed)| {
                    installed.is_none()
                        && !owns.contains_key(key)
                        && !operations
                            .get(key)
                            .is_some_and(|operation| !operation.is_cancelled())
                })
                .map(|(key, package, _)| (key, package))
                .collect::<Vec<_>>();
            if unprobed.is_empty() {
                break operations;
            }
            drop(operations);
            for (key, package) in unprobed {
                let own = self
                    .outstanding_bytes(package)
                    .await
                    .map_err(|error| InventoryError::Io(error.to_string()))?;
                owns.insert(key.clone(), own);
            }
        };
        let mut streams = Vec::with_capacity(resolved_packages.len());
        let mut admitted: Vec<(String, String, ValidatedDownloadPackage, Arc<DownloadOperation>, u64)> =
            Vec::new();
        for (key, package, installed) in resolved_packages {
            // A package admitted earlier in this request is joined. A cancelled operation is
            // still settling; joining it would end the new request as cancelled. A fresh
            // operation replaces it and waits on the repository lock.
            let joined = admitted
                .iter()
                .find(|(admitted_key, ..)| *admitted_key == key)
                .map(|(.., operation, _)| operation)
                .or_else(|| {
                    operations
                        .get(&key)
                        .filter(|operation| !operation.is_cancelled())
                });
            if let Some(operation) = joined {
                streams.push(operation.subscribe());
                continue;
            }
            let operation_id = random_id("download")?;
            if let Some(model) = installed {
                let (_sender, receiver) = watch::channel(ModelDownloadEvent::Ready {
                    operation_id,
                    model: Box::new(model),
                });
                streams.push(watch_stream(receiver));
                continue;
            }
            // Probed above: under this lock, a package neither joined nor installed was.
            let own = owns[&key];
            let (repository, revision) = package.repository_revision();
            let initial = ModelDownloadEvent::Resolving {
                operation_id: operation_id.clone(),
                repository: repository.to_owned(),
                revision: revision.to_owned(),
            };
            let operation = Arc::new(DownloadOperation::new(initial));
            streams.push(operation.subscribe());
            admitted.push((key, operation_id, package, operation, own));
        }
        for (key, _, _, operation, _) in &admitted {
            operations.insert(key.clone(), Arc::clone(operation));
        }
        drop(operations);
        // Packages admitted together, such as a model and its separate draft, need disk space
        // together. Admit the whole batch atomically under one ledger lock so each package
        // reserves only its own bytes and never double-counts its companions.
        if !admitted.is_empty() {
            let sizes = admitted
                .iter()
                .map(|(.., own)| *own)
                .collect::<Vec<_>>();
            let total_required = sizes.iter().copied().fold(0_u64, u64::saturating_add);
            let admissions: Vec<SpaceAdmission> = match self.volume.admit_batch(&sizes) {
                Ok((available_bytes, Ok(handles))) => handles
                    .into_iter()
                    .map(|writes| SpaceAdmission::Checked {
                        required_bytes: total_required,
                        available_bytes,
                        writes: Ok(writes),
                    })
                    .collect(),
                Ok((available_bytes, Err(error))) => (0..admitted.len())
                    .map(|_| SpaceAdmission::Checked {
                        required_bytes: total_required,
                        available_bytes,
                        writes: Err(error.clone()),
                    })
                    .collect(),
                Err(error) => (0..admitted.len())
                    .map(|_| SpaceAdmission::Failed(error.clone()))
                    .collect(),
            };
            for ((key, operation_id, package, operation, _own), admitted_space) in
                admitted.into_iter().zip(admissions)
            {
                let manager = self.clone();
                magnitude_service_utils::owner::spawn("a download", async move {
                    manager
                        .run_download(key, operation_id, package, operation, admitted_space)
                        .await;
                });
            }
        }
        Ok(streams)
    }

    /// Stops a package download. A user's cancellation also discards its partial files; work
    /// stopped because a sibling package failed keeps them so a retry resumes.
    pub(crate) async fn cancel_package_download(
        &self,
        package: &ModelPackage,
        discard_partial: bool,
    ) -> Result<(), InventoryError> {
        ValidatedDownloadPackage::new(package.clone())?;
        let key = package_download_key(package);
        let operation = self
            .operations
            .lock()
            .await
            .get(&key)
            .cloned()
            .ok_or_else(|| InventoryError::NotFound("active download".to_owned()))?;
        if discard_partial {
            operation.discard_partial.store(true, Ordering::Release);
        }
        operation.cancel();
        Ok(())
    }

    /// Stops every active package download without discarding partial files and waits for every
    /// task to flush its checkpoint and release its repository lock.
    pub(crate) async fn cancel_all_downloads_and_wait(&self) {
        let operations: Vec<Arc<DownloadOperation>> = {
            let operations = self.operations.lock().await;
            operations.values().cloned().collect()
        };
        for operation in &operations {
            operation.cancel();
        }
        for operation in operations {
            operation.wait_finished().await;
        }
    }

    /// Bytes a package still has to write into this store's volume, from each component's source.
    async fn outstanding_bytes(&self, package: &ValidatedDownloadPackage) -> std::io::Result<u64> {
        let (repository, _) = package.repository_revision();
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(repository));
        let components = package.components();
        Ok(space_bytes(components, &self.component_sources(&repo_root, components).await?))
    }

    /// Where each of `components` of the repository at `repo_root` comes from: a file on this
    /// computer holding its content (`local_sources`), cloned where the volume of the
    /// repository's blobs clones it and copied otherwise, or the Hub, after what the store
    /// already holds of it. The download takes each component exactly as decided here.
    async fn component_sources(
        &self,
        repo_root: &Path,
        components: &[ModelComponent],
    ) -> std::io::Result<Vec<ComponentSource>> {
        let mut sources = Vec::with_capacity(components.len());
        for (component, local) in components.iter().zip(self.local_sources(components)) {
            if let Some(relocated) = relocated_source(repo_root, component) {
                sources.push(ComponentSource::Local(relocated));
                continue;
            }
            let resumed = component_partial_len(repo_root, component).await;
            let local = match local {
                Some(path) if resumed < component.size_bytes => {
                    // The copy names the file itself: a Hugging Face snapshot entry is a
                    // symbolic link.
                    tokio::fs::canonicalize(&path).await.ok()
                }
                _ => None,
            };
            sources.push(match local {
                None => ComponentSource::Hub { resumed },
                Some(path) => {
                    let (blobs, root) = (repo_root.join("blobs"), self.config.root.clone());
                    let local = magnitude_service_utils::blocking::run(move || {
                        LocalSource::probe(path, &blobs, &root)
                    })
                    .await?;
                    ComponentSource::Local(local)
                }
            });
        }
        Ok(sources)
    }

    async fn run_download(
        &self,
        operation_key: String,
        operation_id: String,
        package: ValidatedDownloadPackage,
        operation: Arc<DownloadOperation>,
        admitted_space: SpaceAdmission,
    ) {
        let _finished = FinishOnDrop(operation.finished.clone());
        let result = self
            .run_download_locked(&operation_id, package, &operation, admitted_space)
            .await;
        if let Err(failure) = result {
            let model_id = current_model_id(&operation.sender.borrow());
            let (completed_bytes, total_bytes) = progress_totals(&operation.sender.borrow());
            let Some(download_failure) = failure.to_failure() else {
                if let Some(model_id) = model_id.as_ref()
                    && let Ok(mut models) = self.models.write()
                    && models.get(model_id).is_none_or(|model| {
                        !downloading_by_another(&model.availability, &operation_id)
                    })
                {
                    models.remove(model_id);
                }
                operation
                    .sender
                    .send_replace(ModelDownloadEvent::Cancelled {
                        operation_id,
                        model_id,
                        completed_bytes,
                        total_bytes,
                    });
                self.release_operation(&operation_key, &operation).await;
                return;
            };
            tracing::warn!(%operation_id, kind = ?failure.kind, error = %failure.message, "model download failed");
            let resumable = failure.resumable();
            if let Some(model_id) = model_id.as_ref()
                && let Ok(mut models) = self.models.write()
                && let Some(model) = models.get_mut(model_id)
                && !downloading_by_another(&model.availability, &operation_id)
            {
                let (completed_bytes, total_bytes) = progress_totals(&operation.sender.borrow());
                model.availability = ModelAvailability::Interrupted {
                    completed_bytes,
                    total_bytes,
                    resumable,
                    failure: download_failure.clone(),
                    updated_at: now(),
                };
                model.updated_at = now();
            }
            operation.sender.send_replace(ModelDownloadEvent::Failed {
                operation_id,
                model_id,
                error: download_failure,
                completed_bytes,
                total_bytes,
                resumable,
            });
        }
        self.release_operation(&operation_key, &operation).await;
    }

    /// Removes the admission entry only while it still names this operation; a request admitted
    /// after cancellation may already have replaced it.
    /// For each component, a file on this computer outside Magnitude's store holding exactly its
    /// content (an installation in a Hugging Face cache), which the download copies instead of
    /// fetching.
    fn local_sources(&self, components: &[ModelComponent]) -> Vec<Option<PathBuf>> {
        let external = self
            .models
            .read()
            .map(|models| {
                models
                    .values()
                    .filter(|model| {
                        !matches!(model.location, ModelLocation::MagnitudeCache { .. })
                            && matches!(model.availability, ModelAvailability::Available { .. })
                    })
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut by_content = std::collections::BTreeMap::new();
        for model in &external {
            let Ok(resolved) = crate::service::resolve_components(&self.config.root, model) else {
                continue;
            };
            for (declared, resolved) in model.location.components().iter().zip(resolved) {
                if let ContentIdentity::Sha256 { value } = &declared.content {
                    by_content
                        .entry((value.clone(), declared.size_bytes))
                        .or_insert(resolved.path);
                }
            }
        }
        components
            .iter()
            .map(|component| match &component.content {
                ContentIdentity::Sha256 { value } => by_content
                    .get(&(value.clone(), component.size_bytes))
                    .cloned()
                    .or_else(|| self.external_copy_by_header(value, component.size_bytes)),
                _ => None,
            })
            .collect()
    }

    /// A file outside Magnitude's store whose header and size are a release-catalog file's (a
    /// folder's file, which has no Hub SHA-256): the copy found models use for those bytes. It is
    /// verified in full when copied, so a file that only shares the header is downloaded instead.
    fn external_copy_by_header(&self, sha256: &str, size_bytes: u64) -> Option<PathBuf> {
        use magnitude_service_contracts::models::ModelPackageInstallationOrigin;
        let content = self.catalog_file_content(sha256, size_bytes);
        content.header_digest.as_ref()?;
        let records = self.installed_packages.read().ok()?;
        records
            .records
            .values()
            .filter(|record| {
                record.installed.origin != ModelPackageInstallationOrigin::Magnitude
                    && content.held_by(record)
            })
            .find_map(|record| {
                let declared = record.model.location.components();
                let resolved =
                    crate::service::resolve_components(&self.config.root, &record.model).ok()?;
                declared
                    .iter()
                    .zip(resolved)
                    .find(|(declared, _)| declared.size_bytes == size_bytes)
                    .map(|(_, resolved)| resolved.path)
            })
    }

    async fn release_operation(&self, key: &str, operation: &Arc<DownloadOperation>) {
        let mut operations = self.operations.lock().await;
        if operations
            .get(key)
            .is_some_and(|current| Arc::ptr_eq(current, operation))
        {
            operations.remove(key);
        }
    }

    /// Runs one package download under its repository lock, and discards a cancelled download's
    /// partial files while still holding it, so no other download can be resuming from them.
    ///
    /// Enforces the 3-layer lock order `repo_gate -> download_slots -> non-blocking
    /// try_lock_repository`:
    /// 1. Same-repository siblings serialize on the per-repository in-process gate without
    ///    consuming global `download_slots` and wake immediately on cancellation.
    /// 2. Global `download_slots` are acquired only by the single in-process owner for a repo.
    /// 3. Cross-process filesystem lock contention (`try_lock_repository -> Ok(None)`) drops the
    ///    download slot immediately and backs off cancellably so unrelated repositories are never
    ///    starved and cancellation completes promptly.
    async fn run_download_locked(
        &self,
        operation_id: &str,
        package: ValidatedDownloadPackage,
        operation: &DownloadOperation,
        admitted_space: SpaceAdmission,
    ) -> Result<(), DownloadError> {
        operation.ensure_active()?;
        let (repository, _) = package.repository_revision();
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(repository));
        let components = package.components().to_vec();

        let gate = self.repository_gate(repository);
        let _repo_gate = acquire_repository_gate(gate, &operation.control).await?;

        let mut backoff = REPOSITORY_LOCK_INITIAL_BACKOFF;
        let (_slot, repository_lock) = loop {
            let slot = match acquire_download_slot(&self.download_slots, &operation.control).await {
                Ok(slot) => slot,
                Err(error) => {
                    if matches!(error.kind, DownloadErrorKind::Cancelled)
                        && operation.discard_partial.load(Ordering::Acquire)
                        && let Ok(Some(_lock)) =
                            try_lock_repository(&self.config.root, repository).await
                    {
                        discard_partial_components(&repo_root, &components).await;
                    }
                    return Err(error);
                }
            };
            match try_lock_repository(&self.config.root, repository)
                .await
                .map_err(inventory_download_error)?
            {
                Some(lock) => break (slot, lock),
                None => {
                    drop(slot);
                    operation.control.backoff(backoff).await?;
                    backoff = backoff.saturating_mul(2).min(REPOSITORY_LOCK_MAX_BACKOFF);
                }
            }
        };

        let result = self
            .run_download_inner(operation_id, package, operation, admitted_space)
            .await;
        if result
            .as_ref()
            .is_err_and(|error| matches!(error.kind, DownloadErrorKind::Cancelled))
            && operation.discard_partial.load(Ordering::Acquire)
        {
            discard_partial_components(&repo_root, &components).await;
        }
        if result.is_err() {
            let pruned = repo_root.clone();
            magnitude_service_utils::blocking::run(move || {
                crate::store_fs::prune_empty_repository(&pruned);
            })
            .await;
        }
        drop(repository_lock);
        drop(_slot);
        drop(_repo_gate);
        result
    }

    async fn run_download_inner(
        &self,
        operation_id: &str,
        package: ValidatedDownloadPackage,
        operation: &DownloadOperation,
        admitted_space: SpaceAdmission,
    ) -> Result<(), DownloadError> {
        operation.ensure_active()?;
        let (repository, revision) = package.repository_revision();
        let (owner, name) = repository.split_once('/').ok_or_else(|| DownloadError {
            kind: DownloadErrorKind::InvalidRequest,
            message: "repository must be owner/name".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        let required = package.components();
        ensure_files_fit(&self.config.root, required).await?;
        let control = &operation.control;
        let ((repo, commit), credentialed) = resolve_with_credential_fallback(
            self.hub_credential(),
            &self.client,
            |client, token| async move {
                resolve_package(
                    &client,
                    token.as_deref(),
                    owner,
                    name,
                    repository,
                    revision,
                    required,
                    control,
                )
                .await
            },
        )
        .await?;
        let (repository, revision, components) = package.into_parts();
        let content_id = content_id(&components);
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(&repository));
        let snapshot = repo_root.join("snapshots").join(&commit);
        let model_id = inventory_entry_id("magnitude-cache", &snapshot, &content_id);
        let total_bytes: u64 = components
            .iter()
            .map(|component| component.size_bytes)
            .fold(0_u64, u64::saturating_add);
        let existing = self.models.read().ok().and_then(|models| {
            models
                .get(&model_id)
                .filter(|model| matches!(model.availability, ModelAvailability::Available { .. }))
                .cloned()
        });
        if let Some(model) = existing {
            operation.sender.send_replace(ModelDownloadEvent::Ready {
                operation_id: operation_id.to_owned(),
                model: Box::new(model),
            });
            return Ok(());
        }

        let completed_bytes = resumable_bytes(&repo_root, &components).await;
        let sources = self
            .component_sources(&repo_root, &components)
            .await
            .map_err(download_io)?;
        let writes = match admitted_space {
            SpaceAdmission::Checked {
                required_bytes,
                available_bytes,
                writes,
            } => {
                operation
                    .sender
                    .send_replace(ModelDownloadEvent::CheckingSpace {
                        operation_id: operation_id.to_owned(),
                        model_id: model_id.clone(),
                        required_bytes,
                        available_bytes,
                        completed_bytes,
                        total_bytes,
                    });
                writes?
            }
            SpaceAdmission::Failed(error) => return Err(error),
        };

        let started_at = now();
        let planned = InventoryModel {
            id: model_id.clone(),
            content_id: content_id.clone(),
            created: started_at,
            name: repository.clone(),
            supported_parameters: Vec::new(),
            availability: ModelAvailability::Downloading {
                operation_id: operation_id.to_owned(),
                stage: DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                current_component: None,
                started_at,
                updated_at: started_at,
            },
            source: ModelSource::HuggingFace {
                repository: repository.clone(),
                requested_revision: revision.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                components: components.clone(),
                total_bytes,
                integrity: Integrity::Unverified {
                    reason: "download_in_progress".to_owned(),
                },
            },
            properties: InventoryProperties::Pending,
            operations: Vec::new(),
            updated_at: started_at,
        };
        self.models
            .write()
            .map_err(|_| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: "inventory lock poisoned".to_owned(),
                retryable: false,
                resumable: true,
            })?
            .insert(model_id.clone(), planned);

        if let Some(first) = components.first() {
            operation.sender.send_replace(ModelDownloadEvent::Progress {
                operation_id: operation_id.to_owned(),
                model_id: model_id.clone(),
                stage: DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                file: DownloadFileProgress {
                    path: first.path.clone(),
                    completed_bytes: component_partial_len(&repo_root, first).await,
                    total_bytes: first.size_bytes,
                },
                bytes_per_second: None,
                resumed_from_bytes: completed_bytes,
            });
        }

        ensure_owned_directory(&repo_root).await?;
        ensure_owned_directory(&repo_root.join("blobs")).await?;
        let started = Instant::now();
        let mut resumed_by_component = Vec::with_capacity(components.len());
        for component in &components {
            resumed_by_component.push(component_partial_len(&repo_root, component).await);
        }
        for (index, component) in components.iter().enumerate() {
            operation.ensure_active()?;
            let resumed_from = resumed_by_component[index];
            let mut last_progress_emit = Instant::now()
                .checked_sub(Duration::from_millis(100))
                .unwrap_or_else(Instant::now);
            download_component_with_retry(
                &repo,
                &self.config.root,
                &commit,
                component,
                sources[index].local(),
                |file_completed, stage| {
                    let timestamp = Instant::now();
                    if file_completed != component.size_bytes
                        && timestamp.duration_since(last_progress_emit) < Duration::from_millis(100)
                    {
                        return;
                    }
                    last_progress_emit = timestamp;
                    let previous_files = components[..index]
                        .iter()
                        .map(|item| item.size_bytes)
                        .fold(0_u64, u64::saturating_add);
                    let future_resumed = resumed_by_component[index + 1..]
                        .iter()
                        .copied()
                        .fold(0_u64, u64::saturating_add);
                    let completed = previous_files
                        .saturating_add(file_completed)
                        .saturating_add(future_resumed);
                    let elapsed = started.elapsed().as_secs_f64();
                    let previous_transferred = components[..index]
                        .iter()
                        .zip(&resumed_by_component[..index])
                        .map(|(item, resumed)| item.size_bytes.saturating_sub(*resumed))
                        .fold(0_u64, u64::saturating_add);
                    let transferred = previous_transferred
                        .saturating_add(file_completed.saturating_sub(resumed_from));
                    let rate =
                        (elapsed > 0.0 && transferred > 0).then(|| transferred as f64 / elapsed);
                    operation.sender.send_replace(ModelDownloadEvent::Progress {
                        operation_id: operation_id.to_owned(),
                        model_id: model_id.clone(),
                        stage,
                        completed_bytes: completed,
                        total_bytes,
                        file: DownloadFileProgress {
                            path: component.path.clone(),
                            completed_bytes: file_completed,
                            total_bytes: component.size_bytes,
                        },
                        bytes_per_second: rate,
                        resumed_from_bytes: resumed_from,
                    });
                    if let Ok(mut models) = self.models.write()
                        && let Some(model) = models.get_mut(&model_id)
                    {
                        let updated_at = now();
                        model.availability = ModelAvailability::Downloading {
                            operation_id: operation_id.to_owned(),
                            stage,
                            completed_bytes: completed,
                            total_bytes,
                            current_component: Some(component.path.clone()),
                            started_at,
                            updated_at,
                        };
                        model.updated_at = updated_at;
                    }
                },
                &operation.control,
                &writes,
            )
            .await
            .map_err(|error| error.presented_credential(credentialed))?;
        }

        if let Some(last) = components.last() {
            operation.sender.send_replace(ModelDownloadEvent::Progress {
                operation_id: operation_id.to_owned(),
                model_id: model_id.clone(),
                stage: DownloadStage::Verifying,
                completed_bytes: total_bytes,
                total_bytes,
                file: DownloadFileProgress {
                    path: last.path.clone(),
                    completed_bytes: last.size_bytes,
                    total_bytes: last.size_bytes,
                },
                bytes_per_second: None,
                resumed_from_bytes: 0,
            });
        }

        operation.ensure_active()?;
        publish_package_snapshot(&repo_root, &snapshot, &components).await?;
        let ready_at = now();
        let primary = components
            .iter()
            .filter(|component| {
                matches!(
                    component.role,
                    magnitude_service_contracts::ComponentRole::Weights
                        | magnitude_service_contracts::ComponentRole::Shard
                )
            })
            .min_by_key(|component| component.shard_index.unwrap_or(0))
            .map(|component| snapshot.join(&component.path))
            .or_else(|| crate::inventory::package_primary_path(&snapshot, &components))
            .ok_or_else(|| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: "published model has no runnable weight component".to_owned(),
                retryable: false,
                resumable: false,
            })?;
        let model = build_model(
            model_id.clone(),
            content_id,
            started_at,
            ready_at,
            ModelSource::HuggingFace {
                repository: repository.clone(),
                requested_revision: revision.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes,
                components,
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &primary,
            true,
            &self.cache,
        )
        .map_err(|error| DownloadError {
            kind: DownloadErrorKind::Internal,
            message: error.to_string(),
            retryable: true,
            resumable: true,
        })?;
        let ready = self
            .reconcile_managed_snapshot(&repository, &commit, &model_id, model)
            .await
            .map_err(|error| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: error.to_string(),
                retryable: true,
                resumable: true,
            })?;
        operation.sender.send_replace(ModelDownloadEvent::Ready {
            operation_id: operation_id.to_owned(),
            model: Box::new(ready),
        });
        Ok(())
    }
}

async fn publish_package_snapshot(
    repo_root: &Path,
    snapshot: &Path,
    components: &[ModelComponent],
) -> Result<(), DownloadError> {
    ensure_owned_directory(&repo_root.join("snapshots")).await?;

    match tokio::fs::symlink_metadata(snapshot).await {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {
            let mut directories = std::collections::BTreeSet::new();
            for component in components {
                publish_snapshot_link(repo_root, snapshot, snapshot, component).await?;
                directories.extend(entry_directories(snapshot, &component.path));
            }
            return sync_directories(&directories).await;
        }
        Ok(_) => quarantine(snapshot).await?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(download_io(error)),
    }

    // Staged beside the snapshot under a name of its own (`seismic_io::Store::stage`) and
    // published whole: a reader finds the snapshot whole or absent, and a stage a dead writer
    // left is the store's sweep's. Every writer of this repository's snapshots holds its record's
    // lock (`store_fs::repository_record`), a download and a removal alike.
    //
    // A volume without hard links stores a blob's bytes in its entry, moved there like a link
    // into the stage, so that snapshot too is published whole. A stage that is not published is
    // discarded with what it holds: a failure first takes each blob back out of it, and a dead
    // writer's stage keeps them until the next download does (`snapshot_blobs::restore_staged`).
    let staged = crate::store_fs::stage(snapshot).map_err(download_io)?;
    let stage = staged.path().to_owned();
    let mut moved = Vec::new();
    let mut directories = std::collections::BTreeSet::new();
    let mut filled = Ok(());
    for component in components {
        match publish_snapshot_link(repo_root, staged.path(), snapshot, component).await {
            Ok(published) => {
                if published == Published::Moved {
                    moved.push(component);
                }
                directories.extend(entry_directories(staged.path(), &component.path));
            }
            Err(error) => {
                filled = Err(error);
                break;
            }
        }
    }
    // `Staged` syncs nothing: what it holds is synced before the rename that publishes it.
    if filled.is_ok() {
        filled = sync_directories(&directories).await;
    }
    let published: Result<(), (seismic_io::Staged, DownloadError)> = match filled {
        Ok(()) => {
            crate::snapshot_blobs::crash_point("publish:before_stage");
            magnitude_service_utils::blocking::run(move || staged.try_publish())
                .await
                .map_err(|(staged, error)| (staged, download_io(std::io::Error::other(error))))
        }
        Err(error) => Err((staged, error)),
    };
    let repository = repo_root.to_owned();
    let entries = moved
        .iter()
        .map(|component| {
            let blob = repo_root.join("blobs").join(blob_key(&component.content));
            (blob, stage.join(&component.path), snapshot.join(&component.path))
        })
        .collect::<Vec<_>>();
    if let Err((staged, error)) = published {
        let back = magnitude_service_utils::blocking::run(move || {
            entries.iter().all(|(blob, staged_entry, published_entry)| {
                std::fs::rename(staged_entry, blob).is_ok()
                    && crate::snapshot_blobs::edit_record(&repository, blob, &[], &[staged_entry, published_entry]).is_ok()
            })
        })
        .await;
        if !back {
            // A blob still in the stage stays there for the next download to take back.
            std::mem::forget(staged);
        }
        return Err(error);
    }
    // The record no longer names the stage's entries, gone with its name.
    magnitude_service_utils::blocking::run(move || -> std::io::Result<()> {
        for (blob, staged_entry, _) in &entries {
            crate::snapshot_blobs::edit_record(&repository, blob, &[], &[staged_entry])?;
        }
        Ok(())
    })
    .await
    .map_err(download_io)?;
    sync_parent(snapshot).await
}

/// The directories of `snapshot` that hold the entry at `path` within it: the snapshot and each
/// folder of the path.
fn entry_directories(snapshot: &Path, path: &Path) -> Vec<PathBuf> {
    snapshot
        .join(path)
        .ancestors()
        .skip(1)
        .take_while(|directory| directory.starts_with(snapshot))
        .map(Path::to_owned)
        .collect()
}

async fn ensure_owned_directory(path: &Path) -> Result<(), DownloadError> {
    ensure_store_directory(path)
        .await
        .map_err(inventory_download_error)
}

async fn download_component_with_retry(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    root: &Path,
    commit: &str,
    component: &ModelComponent,
    local_source: Option<&LocalSource>,
    mut progress: impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let blobs = root
        .join("hub")
        .join(hf_repo_dir(&repo.repo_path()))
        .join("blobs");
    let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
    // On a volume without links the snapshot's own entry may hold the blob's bytes already.
    let entry = blobs.with_file_name("snapshots").join(commit).join(&component.path);
    if let Some(repo_root) = blobs.parent()
        && regular_file_len(&paths.blob).await.is_none()
        && crate::snapshot_blobs::publishes(repo_root, &paths.blob, &entry)
    {
        progress(component.size_bytes, DownloadStage::Verifying);
        return Ok(());
    }
    if recover_completed_blob(&paths, component).await? {
        progress(component.size_bytes, DownloadStage::Verifying);
        return Ok(());
    }
    if let Some(source) = local_source {
        match copy_local_component(source, component, &paths, &mut progress, control, writes).await {
            Ok(()) => return Ok(()),
            Err(error) if matches!(error.kind, DownloadErrorKind::Cancelled) => return Err(error),
            Err(error) => tracing::warn!(
                path = %component.path.display(),
                source = %source.path().display(),
                %error,
                "copying the component from this computer failed; downloading it instead"
            ),
        }
    }
    for attempt in 0..MAX_ATTEMPTS {
        // Each attempt resumes from the durable checkpoint: streamed bytes
        // past it may have been counted without reaching the file (a
        // buffered write fails later, e.g. on a full disk).
        let mut integrity = recover_partial(&paths, component).await?;
        progress(integrity.bytes, DownloadStage::Downloading);
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        match download_component_once(
            repo,
            commit,
            component,
            &paths,
            &mut integrity,
            &mut progress,
            control,
            writes,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(error) if error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                tracing::warn!(
                    path = %component.path.display(),
                    attempt = attempt + 1,
                    completed_bytes = integrity.checkpointed_bytes,
                    error = %error,
                    "model download attempt interrupted; resuming from the durable checkpoint"
                );
                control
                    .backoff(Duration::from_secs(1_u64 << attempt.min(4)))
                    .await?;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("bounded retry loop returns on its final attempt")
}

async fn download_component_once(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    commit: &str,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    integrity: &mut DownloadIntegrity,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let mut offset = integrity.bytes;
    if offset == component.size_bytes {
        progress(component.size_bytes, DownloadStage::Verifying);
        if let Err(error) = integrity.verify(component) {
            discard_component_files(paths).await?;
            return Err(error);
        }
        publish_verified_blob(paths).await?;
        return Ok(());
    }

    let request = repo
        .download_file_stream()
        .filename(component.path.to_string_lossy().into_owned())
        .revision(commit.to_owned())
        .range(offset..component.size_bytes)
        .send();
    let (_reported_length, mut stream) =
        control.source_wait(request).await?.map_err(map_hf_error)?;
    let std_file = open_partial(&paths.partial)?;
    let mut file = tokio::fs::File::from_std(std_file);
    file.seek(std::io::SeekFrom::Start(offset))
        .await
        .map_err(download_io)?;
    let mut file = tokio::io::BufWriter::with_capacity(DOWNLOAD_WRITE_BUFFER_BYTES, file);
    loop {
        let chunk = match control
            .source_wait(stream.next())
            .await
            .and_then(|chunk| chunk.transpose().map_err(map_hf_error))
        {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(error) => {
                persist_integrity_checkpoint_best_effort(
                    paths,
                    component,
                    integrity,
                    Some(&mut file),
                    &error,
                )
                .await;
                return Err(error);
            }
        };
        let chunk_len = u64::try_from(chunk.len()).map_err(|_| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download chunk size overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        if offset
            .checked_add(chunk_len)
            .is_none_or(|next| next > component.size_bytes)
        {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!(
                    "download exceeded expected size for {}",
                    component.path.display()
                ),
                retryable: true,
                resumable: true,
            });
        }
        if let Err(error) = writes.admit() {
            persist_integrity_checkpoint_best_effort(
                paths,
                component,
                integrity,
                Some(&mut file),
                &error,
            )
            .await;
            return Err(error);
        }
        file.write_all(&chunk).await.map_err(download_io)?;
        writes.wrote(chunk_len);
        integrity.update(&chunk)?;
        offset += chunk_len;
        progress(offset, DownloadStage::Downloading);
        if integrity.needs_checkpoint() {
            persist_integrity_checkpoint(paths, component, integrity, Some(&mut file)).await?;
        }
    }
    if offset != component.size_bytes {
        let error = DownloadError {
            kind: DownloadErrorKind::Network,
            message: format!(
                "download ended at {offset} bytes; expected {} for {}",
                component.size_bytes,
                component.path.display()
            ),
            retryable: true,
            resumable: true,
        };
        persist_integrity_checkpoint_best_effort(
            paths,
            component,
            integrity,
            Some(&mut file),
            &error,
        )
        .await;
        return Err(error);
    }
    persist_integrity_checkpoint(paths, component, integrity, Some(&mut file)).await?;
    drop(file);
    progress(component.size_bytes, DownloadStage::Verifying);
    if let Err(error) = integrity.verify(component) {
        discard_component_files(paths).await?;
        return Err(error);
    }
    publish_verified_blob(paths).await?;
    Ok(())
}

/// A component taken from a file already on this computer with the same content (the exact file
/// in a Hugging Face cache) instead of fetched. The blob is always Magnitude's own file, never a
/// link to the other one: a copy-on-write clone where the source was admitted as one, so the
/// bytes stay shared on disk until either file changes, otherwise a streamed copy, which a clone
/// that fails also falls back to. A copy, like a fetch, checks each write against the volume, so
/// a clone admitted as writing nothing still writes only what the volume admits. Either way it is
/// verified in full like a download before it becomes the blob, and the other file is only read.
async fn copy_local_component(
    source: &LocalSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    if !matches!(component.content, ContentIdentity::Sha256 { .. }) {
        return Err(DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "only content with a SHA-256 identity is copied from this computer".to_owned(),
            retryable: false,
            resumable: false,
        });
    }
    discard_component_files(paths).await?;
    progress(0, DownloadStage::Verifying);
    let result = async {
        let cloned = match source {
            LocalSource::Clone(path) => {
                let (from, partial) = (path.clone(), paths.partial.clone());
                magnitude_service_utils::blocking::run(move || clone_file(&from, &partial)).await
            }
            LocalSource::Copy(_) => false,
        };
        let integrity = if cloned {
            verified_integrity(&paths.partial, component, progress, control).await?
        } else {
            streamed_copy(source.path(), &paths.partial, component, progress, control, writes).await?
        };
        atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
        publish_verified_blob(paths).await
    }
    .await;
    if result.is_err() {
        discard_component_files(paths).await?;
    }
    result
}

/// Where a component's bytes come from ([`ManagedModelStore::component_sources`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum ComponentSource {
    /// The Hub, after the `resumed` bytes the store already holds of it (all of them for a
    /// completed blob).
    Hub { resumed: u64 },
    /// A file on this computer.
    Local(LocalSource),
}

/// A file on this computer holding a component's content: the file itself, never a link to it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LocalSource {
    /// The volume of the repository's blobs clones it: the blob shares its extents.
    Clone(PathBuf),
    /// The volume of the repository's blobs cannot clone it: copied whole.
    Copy(PathBuf),
}

impl ComponentSource {
    /// What it writes to the store's volume for a component of `size_bytes`.
    fn space_bytes(&self, size_bytes: u64) -> u64 {
        match self {
            Self::Hub { resumed } => size_bytes.saturating_sub(*resumed),
            Self::Local(LocalSource::Clone(_)) => 0,
            Self::Local(LocalSource::Copy(_)) => size_bytes,
        }
    }

    /// The file on this computer it takes, if any.
    fn local(&self) -> Option<&LocalSource> {
        match self {
            Self::Hub { .. } => None,
            Self::Local(local) => Some(local),
        }
    }
}

impl LocalSource {
    /// `path`, cloned where the file system that holds (or will hold) `blobs`, in the store at
    /// `root`, clones it, and copied otherwise. The probe runs in `blobs`, or before the download
    /// creates it in its nearest existing ancestor within the store, the directory it is created
    /// in and so on its volume; never outside the store.
    fn probe(path: PathBuf, blobs: &Path, root: &Path) -> std::io::Result<Self> {
        let directory = blobs
            .ancestors()
            .take_while(|directory| directory.starts_with(root))
            .find(|directory| directory.is_dir())
            .ok_or_else(|| {
                let message = format!("the model store {} does not exist", root.display());
                std::io::Error::new(std::io::ErrorKind::NotFound, message)
            })?;
        Ok(if clones_into(&path, directory)? {
            Self::Clone(path)
        } else {
            Self::Copy(path)
        })
    }

    fn path(&self) -> &Path {
        match self {
            Self::Clone(path) | Self::Copy(path) => path,
        }
    }
}

/// What `components`, from `sources`, write to the store's volume.
fn space_bytes(components: &[ModelComponent], sources: &[ComponentSource]) -> u64 {
    components
        .iter()
        .zip(sources)
        .fold(0_u64, |sum, (component, source)| {
            sum.saturating_add(source.space_bytes(component.size_bytes))
        })
}

/// Whether the file system holding `directory` clones `source` into it: a clone made in
/// `directory` and removed again (a clone it cannot remove is an error, never left behind unnamed).
fn clones_into(source: &Path, directory: &Path) -> std::io::Result<bool> {
    // A name the store's sweep removes, should this process die before it does.
    let probe = seismic_io::Temporary::reserve(directory, std::ffi::OsStr::new("clone-probe"));
    let cloned = clone_file(source, probe.path());
    if cloned {
        std::fs::remove_file(probe.path()).map_err(|error| {
            let message = format!("removing the clone probe {}: {error}", probe.path().display());
            std::io::Error::new(error.kind(), message)
        })?;
    }
    Ok(cloned)
}

/// Creates `destination` as a copy-on-write clone of `source` (APFS `clonefile`), sharing its
/// extents until either file changes. False where the file system cannot clone, leaving nothing
/// at `destination`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn clone_file(source: &Path, destination: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    let (Ok(source), Ok(destination)) = (
        std::ffi::CString::new(source.as_os_str().as_bytes()),
        std::ffi::CString::new(destination.as_os_str().as_bytes()),
    ) else {
        return false;
    };
    // SAFETY: both pointers are NUL-terminated paths that outlive the call. `clonefile` creates
    // the destination atomically, so a failure leaves nothing behind.
    unsafe { libc::clonefile(source.as_ptr(), destination.as_ptr(), CLONE_NOFOLLOW) == 0 }
}

/// Creates `destination` as a copy-on-write clone of `source` (the `FICLONE` reflink of btrfs,
/// XFS and bcachefs), sharing its extents until either file changes. False where the file system
/// cannot clone, leaving nothing at `destination`.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn clone_file(source: &Path, destination: &Path) -> bool {
    use std::os::fd::AsRawFd as _;
    let Ok(input) = File::open(source) else {
        return false;
    };
    let Ok(output) = Privacy::Owner
        .options()
        .write(true)
        .create_new(true)
        .open(destination)
    else {
        return false;
    };
    // SAFETY: both descriptors are open for the duration of the call.
    let cloned = unsafe { libc::ioctl(output.as_raw_fd(), libc::FICLONE, input.as_raw_fd()) } == 0;
    if !cloned {
        drop(output);
        let _ = std::fs::remove_file(destination);
    }
    cloned
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
fn clone_file(_source: &Path, _destination: &Path) -> bool {
    false
}

/// Copies `source` to the new partial file `destination`, hashing the bytes as they are written,
/// and checks the copy is exactly `component`'s content.
async fn streamed_copy(
    source: &Path,
    destination: &Path,
    component: &ModelComponent,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<DownloadIntegrity, DownloadError> {
    use tokio::io::AsyncReadExt as _;
    let mut input = open_uncached_read(source).await?;
    let mut output = tokio::fs::File::from_std(open_partial(destination)?);
    let mut integrity = DownloadIntegrity::empty(component);
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    let mut input_offset = 0_u64;
    let mut output_dropped = 0_u64;
    loop {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let read = input.read(&mut buffer).await.map_err(download_io)?;
        if read == 0 {
            break;
        }
        let next_input_offset = input_offset.saturating_add(read as u64);
        release_cached_range(&input, input_offset, Some(next_input_offset)).await;
        input_offset = next_input_offset;
        writes.admit()?;
        output
            .write_all(&buffer[..read])
            .await
            .map_err(download_io)?;
        writes.wrote(read as u64);
        integrity.update(&buffer[..read])?;
        if integrity.bytes > component.size_bytes {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("unexpected size for {}", source.display()),
                retryable: false,
                resumable: false,
            });
        }
        if seismic_io::STREAM_CACHE_NEEDS_RELEASE
            && integrity.bytes.saturating_sub(output_dropped) >= INTEGRITY_CHECKPOINT_INTERVAL
        {
            output.flush().await.map_err(download_io)?;
            output.sync_data().await.map_err(download_io)?;
            release_cached_range(&output, output_dropped, Some(integrity.bytes)).await;
            output_dropped = integrity.bytes;
        }
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    release_cached_range(&input, 0, None).await;
    output.flush().await.map_err(download_io)?;
    output.sync_data().await.map_err(download_io)?;
    release_cached_range(&output, 0, None).await;
    integrity.verify(component)?;
    Ok(integrity)
}

/// Reads `path` in full and checks it is exactly `component`'s content.
async fn verified_integrity(
    path: &Path,
    component: &ModelComponent,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
) -> Result<DownloadIntegrity, DownloadError> {
    use tokio::io::AsyncReadExt as _;
    let mut file = open_uncached_read(path).await?;
    let mut integrity = DownloadIntegrity::empty(component);
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let read = file.read(&mut buffer).await.map_err(download_io)?;
        if read == 0 {
            break;
        }
        let prev_bytes = integrity.bytes;
        integrity.update(&buffer[..read])?;
        release_cached_range(&file, prev_bytes, Some(integrity.bytes)).await;
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    release_cached_range(&file, 0, None).await;
    integrity.verify(component)?;
    Ok(integrity)
}

async fn recover_partial(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<DownloadIntegrity, DownloadError> {
    let partial_len = regular_file_len(&paths.partial).await;
    let record = read_integrity_record(&paths.checkpoint).await;
    let Some((partial_len, record)) = partial_len.zip(record) else {
        // Whatever is there of the two, a checkpoint found only as the version a replacement set
        // aside of it among them, goes: nothing is left that the store's sweep would put back.
        discard_component_files(paths).await?;
        return Ok(DownloadIntegrity::empty(component));
    };
    let integrity = match DownloadIntegrity::restore(component, record) {
        Ok(integrity) if partial_len >= integrity.bytes => integrity,
        _ => {
            discard_component_files(paths).await?;
            return Ok(DownloadIntegrity::empty(component));
        }
    };
    if partial_len > integrity.bytes {
        tokio::fs::OpenOptions::new()
            .write(true)
            .open(&paths.partial)
            .await
            .map_err(download_io)?
            .set_len(integrity.bytes)
            .await
            .map_err(download_io)?;
    }
    Ok(integrity)
}

async fn recover_completed_blob(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<bool, DownloadError> {
    let mut blob_len = regular_file_len(&paths.blob).await;
    // On a volume without links a dead publisher may have left the blob in its snapshot's stage
    // (`snapshot_blobs::restore_staged`): taken back, it is recovered like any other.
    if blob_len.is_none() && restore_staged_blob(paths, component).await? {
        blob_len = regular_file_len(&paths.blob).await;
    }
    let Some(blob_len) = blob_len else {
        return Ok(false);
    };
    let checkpoint = read_integrity_record(&paths.checkpoint)
        .await
        .and_then(|record| DownloadIntegrity::restore(component, record).ok());
    if blob_len == component.size_bytes
        && let Some(integrity) = checkpoint
        && integrity.bytes == component.size_bytes
        && integrity.verify(component).is_ok()
    {
        return Ok(true);
    }
    if blob_len == component.size_bytes
        && matches!(component.content, ContentIdentity::Sha256 { .. })
    {
        let control = TransferControl::new(SOURCE_STALL_TIMEOUT);
        if let Ok(integrity) =
            verified_integrity(&paths.blob, component, &mut |_, _| {}, &control).await
        {
            atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
            return Ok(true);
        }
    }

    discard_component_files(paths).await?;
    Ok(false)
}

/// [`crate::snapshot_blobs::restore_staged`] for `component`'s blob: whether it was taken back.
async fn restore_staged_blob(paths: &DownloadComponentPaths, component: &ModelComponent) -> Result<bool, DownloadError> {
    let Some(repo_root) = paths.blob.parent().and_then(Path::parent).map(Path::to_owned) else {
        return Ok(false);
    };
    let (blob, size) = (paths.blob.clone(), component.size_bytes);
    magnitude_service_utils::blocking::run(move || crate::snapshot_blobs::restore_staged(&repo_root, &blob, size))
        .await
        .map_err(download_io)
}

/// The entry of another snapshot of the repository at `repo_root` that holds `component`'s bytes
/// on a volume without links, its blob moved there ([`crate::snapshot_blobs::relocate`]), when
/// the repository holds no blob of it: copied as a file of this computer is
/// ([`copy_local_component`]), admitted, cancellable and verified, never downloaded again.
fn relocated_source(repo_root: &Path, component: &ModelComponent) -> Option<LocalSource> {
    let blob = repo_root.join("blobs").join(blob_key(&component.content));
    if blob.symlink_metadata().is_ok() {
        return None;
    }
    crate::snapshot_blobs::relocated_holder(repo_root, &blob, component.size_bytes).map(LocalSource::Copy)
}

async fn acquire_repository_gate(
    gate: Arc<tokio::sync::Semaphore>,
    control: &TransferControl,
) -> Result<tokio::sync::OwnedSemaphorePermit, DownloadError> {
    tokio::select! {
        biased;
        () = control.cancellation() => Err(cancelled_error()),
        permit = gate.acquire_owned() => permit.map_err(|error| DownloadError {
            kind: DownloadErrorKind::Internal,
            message: error.to_string(),
            retryable: false,
            resumable: true,
        }),
    }
}

async fn acquire_download_slot<'a>(
    slots: &'a tokio::sync::Semaphore,
    control: &TransferControl,
) -> Result<tokio::sync::SemaphorePermit<'a>, DownloadError> {
    tokio::select! {
        biased;
        () = control.cancellation() => Err(cancelled_error()),
        slot = slots.acquire() => slot.map_err(|error| DownloadError {
            kind: DownloadErrorKind::Internal,
            message: error.to_string(),
            retryable: false,
            resumable: true,
        }),
    }
}

async fn persist_integrity_checkpoint_best_effort(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    integrity: &mut DownloadIntegrity,
    file: Option<&mut tokio::io::BufWriter<tokio::fs::File>>,
    original_error: &DownloadError,
) {
    if matches!(original_error.kind, DownloadErrorKind::Cancelled) {
        return;
    }
    if let Err(checkpoint_error) =
        persist_integrity_checkpoint(paths, component, integrity, file).await
    {
        tracing::warn!(
            path = %component.path.display(),
            original_kind = ?original_error.kind,
            checkpoint_error = %checkpoint_error.message,
            "failed to persist download integrity checkpoint on error path"
        );
    }
}

async fn persist_integrity_checkpoint(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    integrity: &mut DownloadIntegrity,
    file: Option<&mut tokio::io::BufWriter<tokio::fs::File>>,
) -> Result<(), DownloadError> {
    if integrity.bytes == integrity.checkpointed_bytes {
        return Ok(());
    }
    if let Some(file) = file {
        file.flush().await.map_err(download_io)?;
        file.get_mut().sync_data().await.map_err(download_io)?;
        release_cached_range(file.get_ref(), 0, Some(integrity.bytes)).await;
    } else {
        let opened = tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&paths.partial)
            .await
            .map_err(download_io)?;
        opened.sync_data().await.map_err(download_io)?;
        release_cached_range(&opened, 0, Some(integrity.bytes)).await;
    }
    atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
    integrity.mark_checkpointed();
    Ok(())
}

/// Rename the verified partial blob onto the blob, its content address, which it then holds
/// unchanged until it is removed. The partial is no temporary file of the store: a download
/// resumes it in place, across restarts, so it is named `<key>.incomplete`, which the store's
/// sweep keeps. The repository's record lock (`store_fs::repository_record`), which
/// `run_download_locked` holds across processes for the whole download, makes this download the
/// only writer of both paths; the rename shows a reader the blob whole or absent.
async fn publish_verified_blob(paths: &DownloadComponentPaths) -> Result<(), DownloadError> {
    tokio::fs::rename(&paths.partial, &paths.blob)
        .await
        .map_err(download_io)?;
    sync_parent(&paths.blob).await
}

/// The integrity checkpoint at `path`, none if none is there or it does not read. It is a file of
/// the model store, read through the store ([`crate::store_fs::read_file`]): on a volume that sets
/// a replaced file aside, one a replacement's crash cut off is read as the version set aside. A
/// link, or anything larger than a checkpoint, is none.
async fn read_integrity_record(path: &Path) -> Option<DownloadIntegrityRecord> {
    let path = path.to_owned();
    let bytes = magnitude_service_utils::blocking::run(move || {
        crate::store_fs::read_file(&path, MAX_INTEGRITY_RECORD_BYTES)
    })
    .await
    .ok()??;
    serde_json::from_slice(&bytes).ok()
}

async fn regular_file_len(path: &Path) -> Option<u64> {
    let metadata = tokio::fs::symlink_metadata(path).await.ok()?;
    (metadata.is_file() && !metadata.file_type().is_symlink()).then_some(metadata.len())
}

/// Removes a component's in-progress partial file and integrity checkpoint. Published blobs
/// (`paths.blob`) are immutable and may be live-shared by other snapshots or active readers, so
/// downloads never unlink them.
async fn discard_component_files(paths: &DownloadComponentPaths) -> Result<(), DownloadError> {
    for path in [&paths.partial, &paths.checkpoint] {
        match tokio::fs::symlink_metadata(path).await {
            Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
                remove_store_file(path).await.map_err(download_io)?;
            }
            // The store only ever writes regular files at these paths; anything
            // else is foreign and is preserved by rename instead of deleted.
            Ok(_) => quarantine(path).await?,
            // A checkpoint absent may still be set aside by a replacement a crash cut off,
            // which the store's sweep would put back: removing it takes that version along.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                remove_store_file(path).await.map_err(download_io)?;
            }
            Err(error) => return Err(download_io(error)),
        }
    }
    Ok(())
}

/// Remove a file of the model store, and what a replacement set aside of it, which the store's
/// sweep would otherwise put back ([seismic_io::remove_published]), on the blocking pool.
async fn remove_store_file(path: &Path) -> std::io::Result<()> {
    let path = path.to_owned();
    magnitude_service_utils::blocking::run(move || seismic_io::remove_published(&path)).await
}

/// Removes the partial file and checkpoint of every component whose blob is not complete. A
/// complete blob may already be published by another snapshot, so it is kept.
async fn discard_partial_components(repo_root: &Path, components: &[ModelComponent]) {
    let blobs = repo_root.join("blobs");
    for component in components {
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        if regular_file_len(&paths.blob).await.is_some() {
            continue;
        }
        for path in [&paths.partial, &paths.checkpoint] {
            // A regular file, or none, whose version a replacement set aside goes along.
            let removable = match tokio::fs::symlink_metadata(path).await {
                Ok(metadata) => metadata.is_file() && !metadata.file_type().is_symlink(),
                Err(error) => error.kind() == std::io::ErrorKind::NotFound,
            };
            if removable && let Err(error) = remove_store_file(path).await {
                tracing::warn!(path = %path.display(), %error, "cancelled download file was not removed");
            }
        }
    }
}

fn invalid_checkpoint(component: &ModelComponent) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Integrity,
        message: format!(
            "download integrity checkpoint does not match {}",
            component.path.display()
        ),
        retryable: true,
        resumable: false,
    }
}

fn source_stalled(stall_timeout: Duration) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Network,
        message: format!(
            "the model source sent no data for {} seconds",
            stall_timeout.as_secs()
        ),
        retryable: true,
        resumable: true,
    }
}

fn cancelled_error() -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Cancelled,
        message: "download was cancelled".to_owned(),
        retryable: false,
        resumable: true,
    }
}

/// How a component's entry was published.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Published {
    /// A link to its blob, or already in place.
    Placed,
    /// Its blob moved into it, on a volume without hard links.
    Moved,
}

/// Publish `component`'s verified blob at its entry of `snapshot`, which is the snapshot
/// `published` or the stage renamed onto it: a link to the blob, or, on a volume without hard
/// links, the blob itself moved into the entry ([`crate::snapshot_blobs::relocate`]).
async fn publish_snapshot_link(
    repo_root: &Path,
    snapshot: &Path,
    published: &Path,
    component: &ModelComponent,
) -> Result<Published, DownloadError> {
    let destination = snapshot.join(&component.path);
    // A validated component path is relative, without `..`: its directories are the snapshot's.
    let mut current = snapshot.to_path_buf();
    for directory in component.path.parent().into_iter().flat_map(Path::components) {
        current.push(directory);
        ensure_owned_directory(&current).await?;
    }
    let blob = repo_root.join("blobs").join(blob_key(&component.content));
    let (repo_root, entry) = (repo_root.to_owned(), published.join(&component.path));
    magnitude_service_utils::blocking::run(move || -> Result<Published, DownloadError> {
        match destination.symlink_metadata() {
            Ok(_) => {
                let matching = same_file::is_same_file(&destination, &blob).unwrap_or(false)
                    || crate::snapshot_blobs::publishes(&repo_root, &blob, &destination);
                if matching {
                    return Ok(Published::Placed);
                }
                crate::store_fs::quarantine_sync(&destination).map_err(download_io)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(download_io(error)),
        }
        let blob_metadata = blob.symlink_metadata().map_err(download_io)?;
        if !blob_metadata.is_file() || blob_metadata.file_type().is_symlink() {
            return Err(DownloadError {
                kind: DownloadErrorKind::FileSystem,
                message: format!("verified blob is not a regular file: {}", blob.display()),
                retryable: true,
                resumable: true,
            });
        }
        match link_entry(&blob, &destination) {
            Err(error) if crate::snapshot_blobs::links_unsupported(&error) => {
                crate::snapshot_blobs::relocate(&repo_root, &blob, &destination, &entry).map_err(download_io)?;
                Ok(Published::Moved)
            }
            linked => linked.map(|()| Published::Placed).map_err(download_io),
        }
    })
    .await
}

/// Link the snapshot entry at `destination` to the blob at `blob`: a relative symlink on Unix,
/// a hard link on Windows. A volume that supports neither (exFAT, FAT32) refuses it
/// ([`crate::snapshot_blobs::links_unsupported`]).
fn link_entry(blob: &Path, destination: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    if crate::snapshot_blobs::without_links::covers(destination) {
        return Err(std::io::Error::from_raw_os_error(1));
    }
    #[cfg(unix)]
    {
        let relative = pathdiff(blob, destination.parent().unwrap_or(Path::new(".")));
        std::os::unix::fs::symlink(relative, destination)
    }
    #[cfg(not(unix))]
    {
        std::fs::hard_link(blob, destination)
    }
}

fn pathdiff(path: &Path, base: &Path) -> PathBuf {
    let path_components = path.components().collect::<Vec<_>>();
    let base_components = base.components().collect::<Vec<_>>();
    let shared = path_components
        .iter()
        .zip(&base_components)
        .take_while(|(left, right)| left == right)
        .count();
    let mut result = PathBuf::new();
    for _ in shared..base_components.len() {
        result.push("..");
    }
    for component in &path_components[shared..] {
        result.push(component.as_os_str());
    }
    result
}

async fn atomic_json(path: &Path, value: &impl serde::Serialize) -> Result<(), DownloadError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|error| DownloadError {
        kind: DownloadErrorKind::Internal,
        message: error.to_string(),
        retryable: false,
        resumable: true,
    })?;
    let path = path.to_owned();
    magnitude_service_utils::blocking::run(move || crate::store_fs::publish_file(&path, &bytes))
        .await
        .map_err(download_io)
}

async fn sync_parent(path: &Path) -> Result<(), DownloadError> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    sync_directory(parent).await
}

async fn sync_directories(directories: &std::collections::BTreeSet<PathBuf>) -> Result<(), DownloadError> {
    for directory in directories {
        sync_directory(directory).await?;
    }
    Ok(())
}

/// The largest file the volume of the model store at `root` holds, where it is smaller than a
/// model's files may be ([`seismic_io::largest_file`]).
fn largest_file(root: &Path) -> std::io::Result<Option<u64>> {
    #[cfg(test)]
    if fat_volumes::covers(root) {
        return Ok(Some(u64::from(u32::MAX)));
    }
    seismic_io::largest_file(root)
}

/// Test volumes that keep files of at most 4 GiB: a model store under a root registered here is
/// FAT32's, whatever volume the test runs on.
#[cfg(test)]
pub(crate) mod fat_volumes {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static ROOTS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

    pub(crate) fn register(root: &Path) {
        ROOTS.lock().unwrap().push(root.to_owned());
    }

    pub(crate) fn covers(path: &Path) -> bool {
        ROOTS.lock().unwrap().iter().any(|root| path.starts_with(root))
    }
}

/// Refuse a download of `components` into the model store at `root` before it starts when one of
/// them is larger than a file the store's volume holds: FAT32 keeps at most 4 GiB less a byte in
/// a file. A volume whose kind cannot be read refuses nothing.
async fn ensure_files_fit(root: &Path, components: &[ModelComponent]) -> Result<(), DownloadError> {
    let probed = root.to_owned();
    let largest = match magnitude_service_utils::blocking::run(move || largest_file(&probed)).await {
        Ok(largest) => largest,
        Err(error) => {
            tracing::warn!(root = %root.display(), %error, "the model store's file system is not known");
            None
        }
    };
    let Some(largest) = largest else {
        return Ok(());
    };
    match components.iter().find(|component| component.size_bytes > largest) {
        None => Ok(()),
        // Shown as it is written (`DownloadFailure::Internal`): no other failure says why.
        Some(component) => Err(DownloadError {
            kind: DownloadErrorKind::InvalidRequest,
            message: format!(
                "{} is {:.1} GiB, but the model folder {} is on a FAT32 drive, which can't hold a file over 4 GiB. Choose a model folder on an exFAT, NTFS, APFS or ext4 drive.",
                component.path.display(),
                component.size_bytes as f64 / f64::from(1_u32 << 30),
                root.display(),
            ),
            retryable: false,
            resumable: false,
        }),
    }
}

async fn sync_directory(path: &Path) -> Result<(), DownloadError> {
    #[cfg(unix)]
    {
        let directory = tokio::fs::File::open(path).await.map_err(download_io)?;
        directory.sync_all().await.map_err(download_io)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

async fn resumable_bytes(repo_root: &Path, components: &[ModelComponent]) -> u64 {
    let mut total = 0_u64;
    for component in components {
        total = total.saturating_add(component_partial_len(repo_root, component).await);
    }
    total
}

async fn component_partial_len(repo_root: &Path, component: &ModelComponent) -> u64 {
    let paths =
        DownloadComponentPaths::new(&repo_root.join("blobs"), &blob_key(&component.content));
    recoverable_download_bytes(&paths, &component.content, component.size_bytes).await
}

async fn recoverable_download_bytes(
    paths: &DownloadComponentPaths,
    content: &ContentIdentity,
    expected_size: u64,
) -> u64 {
    if regular_file_len(&paths.blob).await == Some(expected_size)
        && read_integrity_record(&paths.checkpoint)
            .await
            .and_then(|record| record.restore(content, expected_size))
            .is_some_and(|integrity| integrity.bytes == expected_size)
    {
        return expected_size;
    }
    let Some(partial_len) = regular_file_len(&paths.partial).await else {
        return 0;
    };
    read_integrity_record(&paths.checkpoint)
        .await
        .and_then(|record| record.restore(content, expected_size))
        .map(|integrity| integrity.bytes)
        .filter(|completed| *completed <= partial_len)
        .unwrap_or(0)
}

/// Set what is at `path` aside, for the store's sweep ([`crate::store_fs::quarantine`]).
async fn quarantine(path: &Path) -> Result<(), DownloadError> {
    crate::store_fs::quarantine(path).await.map_err(download_io)
}

/// Best-effort open-time OS file-cache bypass so multi-GiB model downloads,
/// copies, and integrity checks never flood XNU's Unified Buffer Cache.
fn configure_uncached_file(file: &File, path: &Path) {
    if let Err(error) = seismic_io::bypass_file_cache(file) {
        tracing::warn!(
            path = %path.display(),
            %error,
            "failed to bypass OS file cache for model transfer; continuing cached"
        );
    }
}

/// Opens `path` for bulk sequential reads (integrity verification or local
/// copy) with OS file-cache bypass enabled where supported.
async fn open_uncached_read(path: &Path) -> Result<tokio::fs::File, DownloadError> {
    let owned = path.to_owned();
    let file = magnitude_service_utils::blocking::run(move || -> std::io::Result<File> {
        let file = File::open(&owned)?;
        configure_uncached_file(&file, &owned);
        Ok(file)
    })
    .await
    .map_err(download_io)?;
    Ok(tokio::fs::File::from_std(file))
}

/// Best-effort post-I/O page-cache eviction on platforms that do not bypass
/// the file cache at open time (Linux `POSIX_FADV_DONTNEED`).
async fn release_cached_range(file: &tokio::fs::File, start: u64, end: Option<u64>) {
    if !seismic_io::STREAM_CACHE_NEEDS_RELEASE {
        return;
    }
    let Ok(cloned) = file.try_clone().await else {
        return;
    };
    let std_file = cloned.into_std().await;
    magnitude_service_utils::blocking::run(move || {
        let _ = seismic_io::release_file_cache(&std_file, start, end);
    })
    .await;
}

fn open_partial(path: &Path) -> Result<File, DownloadError> {
    if path
        .symlink_metadata()
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        return Err(DownloadError {
            kind: DownloadErrorKind::FileSystem,
            message: format!("partial path is a symlink: {}", path.display()),
            retryable: false,
            resumable: false,
        });
    }
    let file = Privacy::Owner
        .options()
        .create(true)
        .read(true)
        .write(true)
        .open(path)
        .map_err(download_io)?;
    configure_uncached_file(&file, path);
    Ok(file)
}

/// Whether a newer operation has taken over this inventory entry, so a settling operation must
/// leave it alone.
fn downloading_by_another(availability: &ModelAvailability, operation_id: &str) -> bool {
    matches!(
        availability,
        ModelAvailability::Downloading { operation_id: current, .. } if current != operation_id
    )
}

fn package_download_key(package: &ModelPackage) -> String {
    let bytes = serde_json::to_vec(package).expect("validated model packages serialize");
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) fn blob_key(content: &ContentIdentity) -> String {
    match content {
        ContentIdentity::Sha256 { value } => format!("lfs-sha256-{value}"),
        ContentIdentity::Xet { value } => format!("xet-{value}"),
        ContentIdentity::GitOid { value } => format!("git-oid-{value}"),
        ContentIdentity::FileIdentity { value } => format!("file-{value}"),
        ContentIdentity::Unknown => "unknown".to_owned(),
    }
}

fn random_id(prefix: &str) -> Result<String, InventoryError> {
    let mut bytes = [0_u8; 16];
    fill(&mut bytes).map_err(|error| InventoryError::Internal(error.to_string()))?;
    Ok(format!(
        "{prefix}_{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

fn inventory_download_error(error: InventoryError) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Internal,
        message: error.to_string(),
        retryable: false,
        resumable: true,
    }
}

/// A configured Hub credential is presented first. Hugging Face rejects an expired or revoked token
/// outright, even for public repositories, so a rejected credential falls back to anonymous access
/// rather than making every public package unavailable. Also returns whether the resolution that
/// succeeded presented the credential.
async fn resolve_with_credential_fallback<T, F, Fut>(
    credential: Option<HubCredential>,
    anonymous: &hf_hub::HFClient,
    resolve: F,
) -> Result<(T, bool), DownloadError>
where
    F: Fn(hf_hub::HFClient, Option<String>) -> Fut,
    Fut: std::future::Future<Output = Result<T, DownloadError>>,
{
    let Some(credential) = credential else {
        return resolve(anonymous.clone(), None)
            .await
            .map(|resolved| (resolved, false));
    };
    match resolve(credential.client, Some(credential.token)).await {
        Ok(resolved) => Ok((resolved, true)),
        Err(error) if matches!(error.kind, DownloadErrorKind::CredentialRejected) => {
            tracing::warn!(
                reason = %error,
                "Hugging Face rejected the configured token; retrying anonymously"
            );
            resolve(anonymous.clone(), None)
                .await
                .map(|resolved| (resolved, false))
        }
        Err(error) => Err(error.presented_credential(true)),
    }
}

/// A repository revision as the Hub reports it: the commit it resolves to and the content of each
/// file there, the LFS SHA-256 where the file is stored in LFS.
pub(crate) struct HubRevisionFiles {
    pub(crate) commit: String,
    pub(crate) files: std::collections::BTreeMap<String, HubFileContent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HubFileContent {
    pub(crate) size: Option<u64>,
    pub(crate) sha256: Option<String>,
}

impl ManagedModelStore {
    /// Reads `revision` of `repository` through the same metadata request as acquisition, with
    /// the configured Hub credential when there is one and anonymously when the Hub rejects it.
    pub(crate) async fn hub_revision_files(
        &self,
        repository: &str,
        revision: &str,
    ) -> Result<HubRevisionFiles, String> {
        let (api, _) = resolve_with_credential_fallback(
            self.hub_credential(),
            &self.client,
            |client, token| async move {
                hub_api_metadata(&client, token.as_deref(), repository, revision).await
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        let commit = api
            .sha
            .filter(|commit| is_immutable_commit(commit))
            .ok_or_else(|| {
                format!("Hugging Face did not resolve {repository}@{revision} to a commit")
            })?;
        let files = api
            .siblings
            .into_iter()
            .map(|sibling| {
                let content = match sibling.lfs {
                    Some(lfs) => HubFileContent {
                        size: Some(lfs.size),
                        sha256: Some(lfs.sha256.to_ascii_lowercase()),
                    },
                    None => HubFileContent {
                        size: sibling.size,
                        sha256: None,
                    },
                };
                (sibling.rfilename, content)
            })
            .collect();
        Ok(HubRevisionFiles { commit, files })
    }
}

/// `resolve_package_once`, retried like a component's transfer while its failure is retryable: a
/// connection dropped while the Hub resolves the revision would otherwise fail the download at once.
fn resolve_package<'a>(
    client: &'a hf_hub::HFClient,
    token: Option<&'a str>,
    owner: &'a str,
    name: &'a str,
    repository: &'a str,
    revision: &'a str,
    components: &'a [ModelComponent],
    control: &'a TransferControl,
) -> BoxFuture<'a, Result<(hf_hub::HFRepository<hf_hub::RepoTypeModel>, String), DownloadError>> {
    Box::pin(async move {
        for attempt in 0..MAX_ATTEMPTS {
            match resolve_package_once(
                client, token, owner, name, repository, revision, components, control,
            )
            .await
            {
                Err(error) if error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                    tracing::warn!(
                        repository,
                        revision,
                        attempt = attempt + 1,
                        error = %error,
                        "resolving the model's revision failed; retrying"
                    );
                    control
                        .backoff(Duration::from_secs(1_u64 << attempt.min(4)))
                        .await?;
                }
                result => return result,
            }
        }
        unreachable!("bounded retry loop returns on its final attempt")
    })
}

async fn resolve_package_once(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    owner: &str,
    name: &str,
    repository: &str,
    revision: &str,
    components: &[ModelComponent],
    control: &TransferControl,
) -> Result<(hf_hub::HFRepository<hf_hub::RepoTypeModel>, String), DownloadError> {
    let repo = client.model(owner.to_owned(), name.to_owned());
    let pinned = resolve_download_revision(
        client, token, &repo, repository, revision, components, None, control,
    )
    .await;
    let commit = match pinned {
        Ok(resolved) => resolved,
        Err(error) if missing_upstream_content(&error) => {
            let resolved = resolve_download_revision(
                client,
                token,
                &repo,
                repository,
                "main",
                components,
                Some(revision),
                control,
            )
            .await?;
            tracing::info!(
                repository,
                pinned_revision = revision,
                resolved_revision = resolved,
                "using content-equivalent current revision for model acquisition"
            );
            resolved
        }
        Err(error) => return Err(error),
    };
    Ok((repo, commit))
}

fn missing_upstream_content(error: &DownloadError) -> bool {
    matches!(error.kind, DownloadErrorKind::MissingSource)
}

async fn resolve_download_revision(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    repository: &str,
    revision: &str,
    components: &[ModelComponent],
    equivalent_to_revision: Option<&str>,
    control: &TransferControl,
) -> Result<String, DownloadError> {
    let api = match control
        .source_wait(hub_api_metadata(client, token, repository, revision))
        .await
        .and_then(|api| api)
    {
        Ok(api) => api,
        Err(error) if equivalent_to_revision.is_some() && missing_upstream_content(&error) => {
            let pinned = equivalent_to_revision.expect("checked equivalent package");
            return Err(package_unavailable(
                repository,
                pinned,
                None,
                None,
                "current main is unavailable",
            ));
        }
        Err(error) => return Err(error),
    };
    let commit = api.sha.clone().ok_or_else(|| DownloadError {
        kind: DownloadErrorKind::Network,
        message: "Hugging Face repository response did not include a commit".to_owned(),
        retryable: true,
        resumable: false,
    })?;
    if revision == "main" {
        if !is_immutable_commit(&commit) {
            return Err(DownloadError {
                kind: DownloadErrorKind::Network,
                message: "Hugging Face main did not resolve to an immutable commit".to_owned(),
                retryable: true,
                resumable: false,
            });
        }
    } else {
        require_requested_revision(revision, Some(&commit)).map_err(|message| DownloadError {
            kind: DownloadErrorKind::SourceUnavailable,
            message,
            retryable: false,
            resumable: false,
        })?;
    }

    for component in components {
        let metadata = match control
            .source_wait(resolve_remote_metadata(
                repo,
                &api,
                &commit,
                &component.path,
            ))
            .await
            .and_then(|metadata| metadata)
        {
            Ok(metadata) => metadata,
            Err(error) if equivalent_to_revision.is_some() && missing_upstream_content(&error) => {
                let pinned = equivalent_to_revision.expect("checked equivalent package");
                return Err(package_unavailable(
                    repository,
                    pinned,
                    Some(&commit),
                    Some(&component.path),
                    "required file is absent from current main",
                ));
            }
            Err(error) => return Err(error),
        };
        if metadata.size == 0 {
            return Err(DownloadError {
                kind: DownloadErrorKind::SourceUnavailable,
                message: format!(
                    "Hugging Face did not report a non-zero size for {}",
                    component.path.display()
                ),
                retryable: false,
                resumable: false,
            });
        }
        if let Some(pinned) = equivalent_to_revision {
            validate_equivalent_file(repository, pinned, &commit, component, &metadata)?;
        }
    }
    Ok(commit)
}

fn is_immutable_commit(value: &str) -> bool {
    (40..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_equivalent_file(
    repository: &str,
    pinned: &str,
    observed: &str,
    expected: &ModelComponent,
    metadata: &ResolvedRemoteMetadata,
) -> Result<(), DownloadError> {
    if metadata.size != expected.size_bytes {
        return Err(package_unavailable(
            repository,
            pinned,
            Some(observed),
            Some(&expected.path),
            "current main reports a different file size",
        ));
    }
    if metadata
        .sha256
        .as_deref()
        .is_none_or(|digest| match &expected.content {
            ContentIdentity::Sha256 { value } => !digest.eq_ignore_ascii_case(value),
            _ => true,
        })
    {
        return Err(package_unavailable(
            repository,
            pinned,
            Some(observed),
            Some(&expected.path),
            "current main reports different file content",
        ));
    }
    Ok(())
}

fn package_unavailable(
    repository: &str,
    pinned: &str,
    observed: Option<&str>,
    path: Option<&Path>,
    reason: &'static str,
) -> DownloadError {
    tracing::warn!(
        repository,
        pinned_revision = pinned,
        observed_revision = observed.unwrap_or("unresolved"),
        path = %path.map_or_else(|| "unknown".to_owned(), |path| path.display().to_string()),
        reason,
        "pinned model package is unavailable and current main is not equivalent"
    );
    DownloadError {
        kind: DownloadErrorKind::SourceUnavailable,
        message: match path {
            Some(path) => format!(
                "the publisher no longer provides the catalog package at {}: {reason}",
                path.display()
            ),
            None => format!("the publisher no longer provides the catalog package: {reason}"),
        },
        retryable: true,
        resumable: false,
    }
}

async fn hub_api_metadata(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    repository: &str,
    revision: &str,
) -> Result<HubApiModel, DownloadError> {
    let url =
        revision_metadata_url(client.endpoint(), repository, revision).map_err(|message| {
            DownloadError {
                kind: DownloadErrorKind::InvalidRequest,
                message,
                retryable: false,
                resumable: false,
            }
        })?;
    let http = crate::inventory::build_metadata_http_client().map_err(download_io)?;
    let mut request = http.get(url).query(&[("blobs", "true")]);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.map_err(reqwest_download_error)?;
    let status = response.status();
    if status == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED {
        return Err(DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: PROXY_AUTH_REQUIRED_MESSAGE.to_owned(),
            retryable: false,
            resumable: false,
        });
    }
    if status == reqwest::StatusCode::UNAUTHORIZED {
        return Err(DownloadError {
            kind: DownloadErrorKind::CredentialRejected,
            message: format!("Hugging Face repository metadata returned HTTP {status}"),
            retryable: false,
            resumable: false,
        });
    }
    if let Some(refusal) = classify_hub_response_refusal(&response, token.is_some()) {
        return Err(download_refusal_error(
            refusal,
            format!("Hugging Face repository metadata returned HTTP {status}"),
        ));
    }
    if !status.is_success() {
        let retryable = status.as_u16() == 429 || status.is_server_error();
        return Err(DownloadError {
            kind: match status.as_u16() {
                404 => DownloadErrorKind::MissingSource,
                _ if retryable => DownloadErrorKind::Network,
                _ => DownloadErrorKind::InvalidRequest,
            },
            message: format!("Hugging Face repository metadata returned HTTP {status}"),
            retryable,
            resumable: false,
        });
    }
    response.json().await.map_err(reqwest_download_error)
}

fn download_refusal_error(refusal: HubAccessRefusal, default_message: String) -> DownloadError {
    let (kind, message) = match refusal {
        HubAccessRefusal::SignInRequired => (
            DownloadErrorKind::GatedAccessDenied {
                credentialed: false,
            },
            default_message,
        ),
        HubAccessRefusal::TermsRequired => (
            DownloadErrorKind::GatedAccessDenied { credentialed: true },
            default_message,
        ),
        HubAccessRefusal::Forbidden { reason } => {
            let message = hub_forbidden_message(reason.as_deref());
            (DownloadErrorKind::SourceAccessRefused { reason }, message)
        }
    };
    DownloadError {
        kind,
        message,
        retryable: false,
        resumable: false,
    }
}

async fn resolve_remote_metadata(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    api: &HubApiModel,
    commit: &str,
    path: &Path,
) -> Result<ResolvedRemoteMetadata, DownloadError> {
    let filename = path.to_string_lossy().into_owned();
    match repo
        .get_file_metadata()
        .filepath(filename.clone())
        .revision(commit)
        .send()
        .await
    {
        Ok(metadata) => {
            if metadata.commit_hash != commit {
                return Err(DownloadError {
                    kind: DownloadErrorKind::SourceUnavailable,
                    message: format!("{} resolved outside pinned commit", path.display()),
                    retryable: true,
                    resumable: false,
                });
            }
            let sha256 = (metadata.etag.len() == 64
                && metadata.etag.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .then(|| metadata.etag.to_ascii_lowercase())
            .or_else(|| {
                api.siblings
                    .iter()
                    .find(|sibling| sibling.rfilename == filename)
                    .and_then(|sibling| sibling.lfs.as_ref())
                    .map(|lfs| lfs.sha256.to_ascii_lowercase())
            });
            Ok(ResolvedRemoteMetadata {
                size: metadata.file_size,
                sha256,
            })
        }
        // hf-hub 1.0 follows the HEAD redirect before reading resolver headers. The repository
        // API with `blobs=true` is the narrow fallback when those headers are lost at the CDN.
        Err(HFError::MalformedResponse { .. }) => {
            let sibling = api
                .siblings
                .iter()
                .find(|candidate| candidate.rfilename == filename)
                .ok_or_else(|| DownloadError {
                    kind: DownloadErrorKind::MissingSource,
                    message: format!("Hugging Face repository has no {}", path.display()),
                    retryable: false,
                    resumable: false,
                })?;
            let (size, sha256) = match sibling.lfs.as_ref() {
                Some(lfs) => (lfs.size, Some(lfs.sha256.to_ascii_lowercase())),
                None => (sibling.size.unwrap_or(0), None),
            };
            Ok(ResolvedRemoteMetadata { size, sha256 })
        }
        Err(error) => Err(map_hf_error(error)),
    }
}

fn reqwest_download_error(error: reqwest::Error) -> DownloadError {
    if is_proxy_auth_reqwest_error(&error) {
        return DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: format!("{PROXY_AUTH_REQUIRED_MESSAGE} ({})", error_chain(&error)),
            retryable: false,
            resumable: false,
        };
    }
    DownloadError {
        kind: DownloadErrorKind::Network,
        message: error_chain(&error),
        retryable: error.is_timeout() || error.is_connect() || error.is_request(),
        resumable: false,
    }
}

fn map_hf_error(error: HFError) -> DownloadError {
    if is_proxy_auth_error(&error)
        || matches!(
            &error,
            HFError::Http { context }
                if context.status == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED
        )
    {
        return DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: format!("{PROXY_AUTH_REQUIRED_MESSAGE} ({})", error_chain(&error)),
            retryable: false,
            resumable: false,
        };
    }
    let (kind, retryable) = match &error {
        HFError::AuthRequired { .. } => (DownloadErrorKind::CredentialRejected, false),
        HFError::Forbidden { context } => {
            let kind = match classify_hub_access_refusal(
                context.status,
                context.error_code.as_deref(),
                context.server_message.as_deref(),
                false,
            ) {
                Some(HubAccessRefusal::SignInRequired) => DownloadErrorKind::GatedAccessDenied {
                    credentialed: false,
                },
                Some(HubAccessRefusal::TermsRequired) => DownloadErrorKind::GatedAccessDenied {
                    credentialed: true,
                },
                Some(HubAccessRefusal::Forbidden { reason }) => {
                    DownloadErrorKind::SourceAccessRefused { reason }
                }
                None => DownloadErrorKind::SourceAccessRefused { reason: None },
            };
            (kind, false)
        }
        HFError::RepoNotFound { .. }
        | HFError::RevisionNotFound { .. }
        | HFError::EntryNotFound { .. } => (DownloadErrorKind::MissingSource, false),
        HFError::RateLimited { .. } | HFError::Request { .. } | HFError::Xet { .. } => {
            (DownloadErrorKind::Network, true)
        }
        HFError::Http { context } => {
            let retryable = context.status.as_u16() == 408 || context.status.is_server_error();
            (
                if retryable {
                    DownloadErrorKind::Network
                } else {
                    DownloadErrorKind::SourceUnavailable
                },
                retryable,
            )
        }
        HFError::Io(_) => (DownloadErrorKind::FileSystem, true),
        HFError::MalformedResponse { .. } => (DownloadErrorKind::Network, true),
        _ => (DownloadErrorKind::SourceUnavailable, false),
    };
    DownloadError {
        kind,
        message: error_chain(&error),
        retryable,
        resumable: retryable,
    }
}

fn download_io(error: impl std::fmt::Display) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::FileSystem,
        message: error.to_string(),
        retryable: true,
        resumable: true,
    }
}

fn watch_stream(receiver: watch::Receiver<ModelDownloadEvent>) -> DownloadEventStream {
    stream::unfold(
        (receiver, false, false),
        |(mut receiver, started, terminal)| async move {
            if terminal {
                return None;
            }
            if started && receiver.changed().await.is_err() {
                return None;
            }
            let event = receiver.borrow_and_update().clone();
            let terminal = matches!(
                event,
                ModelDownloadEvent::Ready { .. }
                    | ModelDownloadEvent::Cancelled { .. }
                    | ModelDownloadEvent::Failed { .. }
            );
            Some((event, (receiver, true, terminal)))
        },
    )
    .boxed()
}

fn current_model_id(
    event: &ModelDownloadEvent,
) -> Option<magnitude_service_contracts::InventoryEntryId> {
    match event {
        ModelDownloadEvent::CheckingSpace { model_id, .. }
        | ModelDownloadEvent::Progress { model_id, .. } => Some(model_id.clone()),
        ModelDownloadEvent::Ready { model, .. } => Some(model.id.clone()),
        ModelDownloadEvent::Cancelled { model_id, .. } => model_id.clone(),
        ModelDownloadEvent::Failed { model_id, .. } => model_id.clone(),
        ModelDownloadEvent::Resolving { .. } => None,
    }
}

fn progress_totals(event: &ModelDownloadEvent) -> (u64, u64) {
    match event {
        ModelDownloadEvent::CheckingSpace {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Progress {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Failed {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Cancelled {
            completed_bytes,
            total_bytes,
            ..
        } => (*completed_bytes, *total_bytes),
        ModelDownloadEvent::Ready { model, .. } => {
            let total = model
                .location
                .components()
                .iter()
                .map(|item| item.size_bytes)
                .fold(0_u64, u64::saturating_add);
            (total, total)
        }
        ModelDownloadEvent::Resolving { .. } => (0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store_fs::repository_record;
    use crate::inventory::InventoryConfig;
    use crate::package_service::validated_package_from_resolved;
    use magnitude_service_contracts::models::{
        ModelFile, ModelFileId, ModelFileRelationship, ModelFileRole, ModelPackageId,
        ModelPackageProperties, ModelPackageSource,
    };
    use magnitude_service_contracts::{ComponentRelationship, ComponentRole, ResolvedModel};

    fn model_component(contents: &[u8]) -> ModelComponent {
        let digest = format!("{:x}", Sha256::digest(contents));
        ModelComponent {
            path: PathBuf::from("model.gguf"),
            role: ComponentRole::Weights,
            size_bytes: contents.len() as u64,
            content: ContentIdentity::Sha256 { value: digest },
            shard_index: None,
            relationship: None,
        }
    }

    /// A component cloned from this computer writes nothing to the store's volume; one copied
    /// writes all of it, and one from the Hub what the store does not yet hold.
    #[test]
    fn space_counts_each_component_from_its_source() {
        let components = [
            model_component(b"cloned"),
            model_component(b"copied!"),
            model_component(b"resumed from the hub"),
        ];
        let sources = [
            ComponentSource::Local(LocalSource::Clone(PathBuf::from("/volume/cloned.gguf"))),
            ComponentSource::Local(LocalSource::Copy(PathBuf::from("/other/copied.gguf"))),
            ComponentSource::Hub { resumed: 5 },
        ];
        assert_eq!(sources[0].space_bytes(components[0].size_bytes), 0);
        assert_eq!(space_bytes(&components, &sources), 7 + (20 - 5));
    }

    /// The store's volume clones a file of its own into itself exactly where its file system
    /// clones, and the probe leaves nothing behind.
    #[test]
    fn clone_probe_leaves_nothing() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.gguf");
        std::fs::write(&source, b"weights").unwrap();
        let probe = tempfile::tempdir_in(directory.path()).unwrap();
        let cloned = clones_into(&source, probe.path()).unwrap();
        assert_eq!(cloned, clone_file(&source, &directory.path().join("direct.gguf")));
        assert_eq!(std::fs::read_dir(probe.path()).unwrap().count(), 0);
    }

    /// The clone probe stays within the store: without a store directory it probes nowhere,
    /// leaving nothing in the directory around it.
    #[test]
    fn clone_probe_stays_within_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.gguf");
        std::fs::write(&source, b"weights").unwrap();
        let root = directory.path().join("store");
        let blobs = root.join("hub").join("models--owner--repository").join("blobs");
        let error = LocalSource::probe(source, &blobs, &root).expect_err("no store to probe in");
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    fn exact_package(path: &str, contents: &[u8]) -> ModelPackage {
        let sha256 = format!("{:x}", Sha256::digest(contents));
        ModelPackage {
            id: ModelPackageId("package_test".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: "owner/repository".to_owned(),
                revision: "a".repeat(40),
            },
            files: vec![ModelFile {
                id: ModelFileId(format!("file_{sha256}")),
                path: PathBuf::from(path),
                role: ModelFileRole::Weights,
                size_bytes: contents.len() as u64,
                tensor_storage_bytes: None,
                sha256,
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "test".to_owned(),
                quantization_name: "test".to_owned(),
                architecture: "test".to_owned(),
                maximum_context_length: Some(1),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    #[tokio::test]
    async fn publishing_a_revision_retains_other_snapshots_and_blobs() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let repository = directory.path().join("repository");
        tokio::fs::create_dir_all(repository.join("snapshots/old"))
            .await
            .expect("old snapshot");
        tokio::fs::create_dir_all(repository.join("snapshots/current"))
            .await
            .expect("current snapshot");
        tokio::fs::create_dir_all(repository.join("blobs"))
            .await
            .expect("blobs");
        tokio::fs::write(repository.join("blobs/model"), b"verified")
            .await
            .expect("blob");

        let component = model_component(b"current");
        let paths =
            DownloadComponentPaths::new(&repository.join("blobs"), &blob_key(&component.content));
        tokio::fs::write(&paths.blob, b"current")
            .await
            .expect("current blob");
        publish_package_snapshot(&repository, &repository.join("snapshots/current"), &[component])
            .await
            .expect("additive snapshot publication");

        assert!(repository.join("snapshots/old").is_dir());
        assert!(repository.join("snapshots/current").is_dir());
        assert!(repository.join("blobs/model").is_file());
    }

    #[tokio::test]
    async fn publishing_the_first_revision_creates_the_snapshot_directory() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let repository = directory.path().join("repository");
        let published = repository.join("snapshots/current");

        let component = model_component(b"verified");
        let paths =
            DownloadComponentPaths::new(&repository.join("blobs"), &blob_key(&component.content));
        tokio::fs::create_dir_all(repository.join("blobs"))
            .await
            .expect("blob directory");
        tokio::fs::write(&paths.blob, b"verified")
            .await
            .expect("verified blob");

        publish_package_snapshot(&repository, &published, &[component])
            .await
            .expect("first snapshot publication");

        let snapshots = std::fs::read_dir(repository.join("snapshots"))
            .expect("snapshots")
            .map(|entry| entry.expect("snapshot").file_name())
            .collect::<Vec<_>>();
        assert_eq!(snapshots, ["current"], "the stage is published, not left beside it");
        assert_eq!(
            tokio::fs::read(published.join("model.gguf"))
                .await
                .expect("published model"),
            b"verified"
        );
    }

    #[tokio::test]
    async fn publishing_another_package_into_the_same_revision_is_additive() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let repository = directory.path().join("repository");
        let snapshot = repository.join("snapshots/current");

        let mut target = model_component(b"target");
        target.path = PathBuf::from("target.gguf");
        let mut draft = model_component(b"draft");
        draft.path = PathBuf::from("draft.gguf");
        for (component, contents) in [
            (&target, b"target".as_slice()),
            (&draft, b"draft".as_slice()),
        ] {
            let paths = DownloadComponentPaths::new(
                &repository.join("blobs"),
                &blob_key(&component.content),
            );
            tokio::fs::create_dir_all(repository.join("blobs"))
                .await
                .expect("blob directory");
            tokio::fs::write(paths.blob, contents)
                .await
                .expect("verified blob");
        }

        publish_package_snapshot(&repository, &snapshot, &[target])
            .await
            .expect("target publication");
        publish_package_snapshot(&repository, &snapshot, &[draft])
            .await
            .expect("draft publication");

        assert_eq!(
            tokio::fs::read(snapshot.join("target.gguf")).await.unwrap(),
            b"target"
        );
        assert_eq!(
            tokio::fs::read(snapshot.join("draft.gguf")).await.unwrap(),
            b"draft"
        );
    }

    /// Without links (exFAT, FAT32) a blob's bytes move into its entry, but never into the stage:
    /// a snapshot whose publication fails part way keeps every verified blob, and the retry
    /// publishes the snapshot with each blob's bytes stored once, in its entry.
    #[tokio::test]
    async fn without_links_a_failed_snapshot_keeps_its_blobs_and_the_retry_stores_them_once() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let repository = directory.path().join("repository");
        crate::snapshot_blobs::without_links::register(&repository);
        let snapshot = repository.join("snapshots/current");
        let blobs = repository.join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blob directory");
        let mut first = model_component(b"first shard");
        first.path = PathBuf::from("model-00001-of-00002.gguf");
        let mut second = model_component(b"second shard");
        second.path = PathBuf::from("model-00002-of-00002.gguf");
        let blob = |component: &ModelComponent| blobs.join(blob_key(&component.content));
        tokio::fs::write(blob(&first), b"first shard").await.expect("first blob");

        publish_package_snapshot(&repository, &snapshot, &[first.clone(), second.clone()])
            .await
            .expect_err("the second blob is not there yet");
        assert_eq!(tokio::fs::read(blob(&first)).await.expect("first blob kept"), b"first shard");
        assert!(!snapshot.exists(), "nothing is published");

        tokio::fs::write(blob(&second), b"second shard").await.expect("second blob");
        publish_package_snapshot(&repository, &snapshot, &[first.clone(), second.clone()])
            .await
            .expect("retried publication");
        for (component, contents) in [(&first, b"first shard".as_slice()), (&second, b"second shard".as_slice())] {
            assert_eq!(tokio::fs::read(snapshot.join(&component.path)).await.unwrap(), contents);
            assert!(!blob(component).exists(), "the bytes are stored once, in the entry");
        }
        assert!(crate::inventory::catalog_components_present(&snapshot, &repository, &[first, second]));
    }

    /// Every file under the snapshots of the repository at `repo_root`, whatever its name.
    fn snapshot_files(repo_root: &Path) -> std::collections::BTreeSet<PathBuf> {
        fn walk(path: &Path, files: &mut std::collections::BTreeSet<PathBuf>) {
            for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
                if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    walk(&entry.path(), files);
                } else {
                    files.insert(entry.path());
                }
            }
        }
        let mut files = std::collections::BTreeSet::new();
        walk(&repo_root.join("snapshots"), &mut files);
        files
    }

    /// A repository of a volume without links in the store at `root`, whose snapshot `old` holds
    /// the bytes of `contents` in its entry, the blob moved there.
    async fn linkless_snapshot(root: &Path, contents: &[u8]) -> (PathBuf, ModelComponent, PathBuf) {
        let repo_root = root.join("hub").join(hf_repo_dir("owner/repository"));
        crate::snapshot_blobs::without_links::register(&repo_root);
        let component = model_component(contents);
        let blob = repo_root.join("blobs").join(blob_key(&component.content));
        let old = repo_root.join("snapshots").join("b".repeat(40));
        if !old.exists() {
            tokio::fs::create_dir_all(repo_root.join("blobs")).await.expect("blob directory");
            tokio::fs::write(&blob, contents).await.expect("verified blob");
            publish_package_snapshot(&repo_root, &old, std::slice::from_ref(&component)).await.expect("first snapshot");
        }
        (repo_root, component, old)
    }

    /// Without links another snapshot that keeps the same content needs bytes of its own. They are
    /// copied from the entry that holds them as a file of this computer is: admitted against the
    /// volume for every byte, verified, never downloaded again. The copy becomes the blob, which
    /// moves into the new entry, and nothing but entries is ever written under `snapshots/`.
    #[tokio::test]
    async fn without_links_another_snapshot_copies_the_bytes_as_a_verified_local_file() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path();
        let (repo_root, component, old) = linkless_snapshot(root, b"weights").await;
        let paths = DownloadComponentPaths::new(&repo_root.join("blobs"), &blob_key(&component.content));
        assert!(!paths.blob.exists(), "the first snapshot holds the bytes");

        let source = relocated_source(&repo_root, &component).expect("the old entry holds the bytes");
        assert_eq!(source, LocalSource::Copy(old.join("model.gguf")));
        assert_eq!(
            space_bytes(std::slice::from_ref(&component), &[ComponentSource::Local(source.clone())]),
            component.size_bytes,
            "admitted for every byte it writes"
        );
        let (endpoint, ranges) = serve_source(b"weights".to_vec(), usize::MAX, 0);
        let repo = source_repository(&endpoint, root);
        let commit = "a".repeat(40);
        download_component_with_retry(
            &repo,
            root,
            &commit,
            &component,
            Some(&source),
            |_, _| {},
            &TransferControl::new(Duration::from_secs(60)),
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("local copy");
        assert!(ranges.lock().expect("ranges").is_empty(), "nothing is downloaded");
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("copied blob"), b"weights");

        let new = repo_root.join("snapshots").join(&commit);
        publish_package_snapshot(&repo_root, &new, std::slice::from_ref(&component)).await.expect("second snapshot");
        assert!(!paths.blob.exists(), "the copy moved into the new entry");
        assert_eq!(tokio::fs::read(old.join("model.gguf")).await.unwrap(), b"weights", "the first keeps its bytes");
        assert_eq!(tokio::fs::read(new.join("model.gguf")).await.unwrap(), b"weights");
        assert_eq!(snapshot_files(&repo_root), [old.join("model.gguf"), new.join("model.gguf")].into());
        for snapshot in [&old, &new] {
            assert!(crate::inventory::catalog_components_present(snapshot, &repo_root, std::slice::from_ref(&component)));
        }
    }

    /// The copy is a download's, and leaves what a download leaves. A process that dies part way
    /// through it, a real abort in a child process, leaves a partial download in `blobs/` and
    /// nothing under `snapshots/`; cancelled, it stops and leaves nothing; and from an entry whose
    /// bytes no longer match, it is refused and the component downloaded instead. Every entry
    /// left still resolves to its blob, so the repository's snapshots can be deleted.
    #[tokio::test]
    async fn without_links_a_crashed_cancelled_or_corrupt_copy_leaves_nothing_in_snapshots() {
        let name = "without_links_a_crashed_cancelled_or_corrupt_copy_leaves_nothing_in_snapshots";
        // More than one buffer of the copy (8 MiB), so it reports progress part way.
        let contents = (0..9 * 1024 * 1024_u32).map(|index| (index % 251) as u8).collect::<Vec<_>>();
        let commit = "a".repeat(40);
        if let Some(root) = crash_child() {
            let (repo_root, component, _) = linkless_snapshot(&root, &contents).await;
            let source = relocated_source(&repo_root, &component).expect("the old entry holds the bytes");
            let (endpoint, _) = serve_source(contents.clone(), usize::MAX, 0);
            let size = component.size_bytes;
            let _ = download_component_with_retry(
                &source_repository(&endpoint, &root),
                &root,
                &commit,
                &component,
                Some(&source),
                |completed, _| {
                    if completed > 0 && completed < size {
                        std::process::abort();
                    }
                },
                &TransferControl::new(Duration::from_secs(60)),
                &DownloadWrites::unbounded(),
            )
            .await;
            unreachable!("the process dies part way through the copy");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path();
        let (repo_root, component, old) = linkless_snapshot(root, &contents).await;
        let paths = DownloadComponentPaths::new(&repo_root.join("blobs"), &blob_key(&component.content));
        let only_the_old_entry = |when: &str| {
            assert_eq!(snapshot_files(&repo_root), [old.join("model.gguf")].into(), "{when}");
            let blobs = crate::snapshot_blobs::RepositoryBlobs::open(&repo_root).expect("repository blobs");
            assert!(blobs.resolve(&old.join("model.gguf")).expect("entry").is_some(), "{when}");
        };

        crashed(name, "none: the progress callback aborts", root);
        only_the_old_entry("after a crash part way");
        assert!(!paths.blob.exists());

        let source = relocated_source(&repo_root, &component).expect("the old entry holds the bytes");
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let repo = source_repository(&endpoint, root);
        let cancelled = TransferControl::new(Duration::from_secs(60));
        cancelled.cancel();
        let error = download_component_with_retry(&repo, root, &commit, &component, Some(&source), |_, _| {}, &cancelled, &DownloadWrites::unbounded())
            .await
            .expect_err("a cancelled copy");
        assert!(matches!(error.kind, DownloadErrorKind::Cancelled));
        only_the_old_entry("after a cancelled copy");
        assert!(!paths.blob.exists() && !paths.partial.exists(), "a cancelled copy leaves nothing");

        let mut corrupt = contents.clone();
        corrupt[0] ^= 1;
        tokio::fs::write(old.join("model.gguf"), &corrupt).await.expect("damaged entry");
        download_component_with_retry(
            &repo,
            root,
            &commit,
            &component,
            Some(&source),
            |_, _| {},
            &TransferControl::new(Duration::from_secs(60)),
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("downloaded instead");
        assert!(!ranges.lock().expect("ranges").is_empty(), "a copy that fails its check is downloaded");
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("verified blob"), contents);
        only_the_old_entry("after a refused copy");
    }

    /// The root a crashing child process of a test works in, when this process is that child.
    fn crash_child() -> Option<PathBuf> {
        std::env::var_os("MAGNITUDE_CRASH_ROOT").map(PathBuf::from)
    }

    /// The test `name` of this module run again in a child process working in `root`, with
    /// `point` as its crash point (`snapshot_blobs::crash_point`), or none.
    fn child(name: &str, point: Option<&str>, root: &Path) -> std::process::Command {
        let module = module_path!().split_once("::").map_or(module_path!(), |(_, path)| path);
        let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
        command
            .args([format!("{module}::{name}").as_str(), "--exact", "--nocapture", "--test-threads=1"])
            .env("MAGNITUDE_CRASH_ROOT", root);
        if let Some(point) = point {
            command.env("MAGNITUDE_CRASH_AT", point);
        }
        command
    }

    /// Run the test `name` in a child process that dies at `point`, as a crash there would. A
    /// panic or a clean exit of the child fails the test: it must die there.
    fn crashed(name: &str, point: &str, root: &Path) {
        let status = child(name, Some(point), root).status().expect("child process");
        assert!(
            !matches!(status.code(), Some(0 | 101)),
            "the child must die at {point}, not end or panic: {status}"
        );
    }

    /// A repository of a volume without links under `root`, holding the verified blob of
    /// `contents` as the component at `path`.
    async fn linkless_repository(root: &Path, path: &str, contents: &[u8]) -> (PathBuf, ModelComponent) {
        let repository = root.join("repository");
        crate::snapshot_blobs::without_links::register(&repository);
        let mut component = model_component(contents);
        component.path = PathBuf::from(path);
        let blobs = repository.join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blob directory");
        let blob = blobs.join(blob_key(&component.content));
        if !blob.exists() {
            tokio::fs::write(&blob, contents).await.expect("verified blob");
        }
        (repository, component)
    }

    /// A snapshot is published whole without links too: a process that dies with the blob moved
    /// into the snapshot's stage, but before the stage is renamed into place (a real abort in a
    /// child process), leaves no snapshot. The next download takes the blob back out of the
    /// stage, nothing downloaded or copied, and publishes the snapshot whole, stored once.
    #[tokio::test]
    async fn without_links_a_crash_before_the_stage_is_published_leaves_no_snapshot() {
        let name = "without_links_a_crash_before_the_stage_is_published_leaves_no_snapshot";
        if let Some(root) = crash_child() {
            let (repository, component) = linkless_repository(&root, "model.gguf", b"weights").await;
            let _ = publish_package_snapshot(&repository, &repository.join("snapshots/current"), &[component]).await;
            unreachable!("the crash point ends the process");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let (repository, component) = linkless_repository(directory.path(), "model.gguf", b"weights").await;
        let snapshot = repository.join("snapshots/current");
        let paths = DownloadComponentPaths::new(&repository.join("blobs"), &blob_key(&component.content));

        crashed(name, "publish:before_stage", directory.path());
        assert!(!snapshot.exists(), "no snapshot, not even an empty one");
        assert!(!paths.blob.exists(), "the blob was in the stage");
        let staged = snapshot_files(&repository);
        assert_eq!(staged.len(), 1, "the stage holds the bytes: {staged:?}");

        assert!(recover_completed_blob(&paths, &component).await.expect("recovery"), "taken back, not downloaded");
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob taken back"), b"weights");
        assert!(snapshot_files(&repository).is_empty(), "the stage holds nothing now");
        publish_package_snapshot(&repository, &snapshot, std::slice::from_ref(&component))
            .await
            .expect("retried publication");
        assert_eq!(tokio::fs::read(snapshot.join("model.gguf")).await.unwrap(), b"weights");
        assert!(!paths.blob.exists(), "stored once");
        assert_eq!(crate::snapshot_blobs::relocated_entries(&repository, &paths.blob), [snapshot.join("model.gguf")]);
        assert!(crate::inventory::catalog_components_present(&snapshot, &repository, &[component]));
    }

    /// A process that dies after the relocation record names an entry but before the blob moves
    /// into it leaves the blob where it was and the snapshot not present; the next publication
    /// moves it, and the record names the entry once.
    #[tokio::test]
    async fn without_links_a_crash_between_the_record_and_the_move_keeps_the_blob() {
        let name = "without_links_a_crash_between_the_record_and_the_move_keeps_the_blob";
        if let Some(root) = crash_child() {
            let (repository, component) = linkless_repository(&root, "model.gguf", b"weights").await;
            let _ = publish_package_snapshot(&repository, &repository.join("snapshots/current"), &[component]).await;
            unreachable!("the crash point ends the process");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let (repository, component) = linkless_repository(directory.path(), "model.gguf", b"weights").await;
        let snapshot = repository.join("snapshots/current");
        let blob = repository.join("blobs").join(blob_key(&component.content));

        crashed(name, "relocate:after_record", directory.path());
        assert!(
            crate::snapshot_blobs::relocated_entries(&repository, &blob).contains(&snapshot.join("model.gguf")),
            "the record was written first"
        );
        assert!(!snapshot.exists());
        assert_eq!(tokio::fs::read(&blob).await.expect("blob kept"), b"weights");
        assert!(!crate::inventory::catalog_components_present(&snapshot, &repository, std::slice::from_ref(&component)));

        publish_package_snapshot(&repository, &snapshot, std::slice::from_ref(&component))
            .await
            .expect("retried publication");
        assert_eq!(tokio::fs::read(snapshot.join("model.gguf")).await.unwrap(), b"weights");
        assert!(!blob.exists(), "stored once");
        assert_eq!(
            crate::snapshot_blobs::relocated_entries(&repository, &blob),
            [snapshot.join("model.gguf")],
            "the record names the entry once, and no stage"
        );
        assert!(crate::inventory::catalog_components_present(&snapshot, &repository, &[component]));
    }

    /// A process that dies after moving the first of a model's two blobs into the snapshot's stage
    /// leaves no snapshot, half published or otherwise; the next attempt takes the first blob
    /// back out of the stage, recovers both without copying or downloading any bytes, and
    /// publishes the snapshot whole, every blob stored once.
    #[tokio::test]
    async fn without_links_a_crash_between_two_moves_finishes_without_a_copy() {
        let name = "without_links_a_crash_between_two_moves_finishes_without_a_copy";
        let shards = |root: &Path| {
            let repository = root.join("repository");
            let mut first = model_component(b"first shard");
            first.path = PathBuf::from("model-00001-of-00002.gguf");
            let mut second = model_component(b"second shard");
            second.path = PathBuf::from("model-00002-of-00002.gguf");
            (repository, [first, second])
        };
        if let Some(root) = crash_child() {
            let (repository, components) = shards(&root);
            crate::snapshot_blobs::without_links::register(&repository);
            let _ = publish_package_snapshot(&repository, &repository.join("snapshots/current"), &components).await;
            unreachable!("the crash point ends the process");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let (repository, components) = shards(directory.path());
        crate::snapshot_blobs::without_links::register(&repository);
        let blobs = repository.join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blob directory");
        for (component, contents) in components.iter().zip([b"first shard".as_slice(), b"second shard".as_slice()]) {
            tokio::fs::write(blobs.join(blob_key(&component.content)), contents).await.expect("verified blob");
        }
        let snapshot = repository.join("snapshots/current");

        crashed(name, "relocate:after_move", directory.path());
        assert!(!snapshot.exists(), "no snapshot is half published");
        let in_blobs = components.iter().filter(|component| blobs.join(blob_key(&component.content)).exists()).count();
        assert_eq!(in_blobs, 1, "the crash came after the first move");

        for component in &components {
            let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
            assert!(recover_completed_blob(&paths, component).await.expect("recovery"), "nothing is downloaded again");
        }
        publish_package_snapshot(&repository, &snapshot, &components).await.expect("retried publication");
        for (component, contents) in components.iter().zip([b"first shard".as_slice(), b"second shard".as_slice()]) {
            assert_eq!(tokio::fs::read(snapshot.join(&component.path)).await.unwrap(), contents);
            let blob = blobs.join(blob_key(&component.content));
            assert!(!blob.exists(), "no copy is left behind");
            assert_eq!(crate::snapshot_blobs::relocated_entries(&repository, &blob), [snapshot.join(&component.path)]);
        }
        assert!(crate::inventory::catalog_components_present(&snapshot, &repository, &components));
    }

    /// A process that dies deleting a snapshot without links, after its entry is gone but before
    /// the relocation record stops naming it (a real abort in a child process), leaves a line
    /// naming nothing, never an entry the record does not name. The repository's next holder
    /// finishes the removal: the record then names the other snapshot's entry alone, which still
    /// resolves to its blob, and the removal is no longer committed.
    #[tokio::test]
    async fn without_links_a_crash_deleting_a_snapshot_leaves_every_entry_named() {
        let name = "without_links_a_crash_deleting_a_snapshot_leaves_every_entry_named";
        let record = crate::store_fs::repository_record("owner/repository");
        if let Some(root) = crash_child() {
            let store = crate::store_fs::model_store(&root).expect("store");
            let _ = crate::store_fs::finish(&store, &record);
            unreachable!("the crash point ends the process");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path();
        let (repo_root, component, old) = linkless_snapshot(root, b"weights").await;
        let blob = repo_root.join("blobs").join(blob_key(&component.content));
        let new = repo_root.join("snapshots").join("a".repeat(40));
        tokio::fs::write(&blob, b"weights").await.expect("the copy's verified blob");
        publish_package_snapshot(&repo_root, &new, std::slice::from_ref(&component)).await.expect("second snapshot");
        let store = crate::store_fs::model_store(root).expect("store");
        let mut garbage = crate::store_fs::Garbage::default();
        let removed = record.join("snapshots").join("b".repeat(40)).join("model.gguf");
        garbage.0.insert(
            record.clone(),
            crate::store_fs::RepositoryGarbage { entries: [removed].into(), blobs: Default::default() },
        );
        garbage.commit(&store).expect("committed removal");

        crashed(name, "garbage:after_entries", root);
        assert!(!old.join("model.gguf").exists(), "the entry was deleted");
        let named = crate::snapshot_blobs::relocated_entries(&repo_root, &blob);
        assert!(named.contains(&new.join("model.gguf")), "{named:?}");

        let held = crate::store_fs::hold_repository(&store, &record, true).expect("hold").expect("a waiting hold");
        drop(held);
        assert_eq!(crate::snapshot_blobs::relocated_entries(&repo_root, &blob), [new.join("model.gguf")]);
        assert!(crate::store_fs::committed_entries(&store).expect("committed").is_empty());
        let blobs = crate::snapshot_blobs::RepositoryBlobs::open(&repo_root).expect("repository blobs");
        assert!(blobs.resolve(&new.join("model.gguf")).expect("entry").is_some());
    }

    /// A relocation record is a file of the store. On a volume that sets a replaced file aside
    /// (exFAT, FAT32, SMB on Windows), a record a crash cut off between a replacement's renames
    /// is still read, so the entries it names still resolve to their blob, and the next snapshot
    /// puts it back before replacing it, losing none of them. Elsewhere a replacement sets
    /// nothing aside.
    #[tokio::test]
    async fn set_aside_relocation_record_cut_off_by_a_crash_still_names_its_entries() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path();
        if crate::store_fs::model_store(root).expect("store").replacement() != seismic_io::Replacement::SetAside {
            return;
        }
        let (repo_root, component, old) = linkless_snapshot(root, b"weights").await;
        let blob = repo_root.join("blobs").join(blob_key(&component.content));
        let snapshot = |commit: char| repo_root.join("snapshots").join(commit.to_string().repeat(40));
        // A second snapshot replaces the record, which sets its first version aside.
        tokio::fs::write(&blob, b"weights").await.expect("the copy's verified blob");
        publish_package_snapshot(&repo_root, &snapshot('c'), std::slice::from_ref(&component)).await.expect("second snapshot");
        let record = blob.with_file_name(format!("{}.relocated", blob_key(&component.content)));
        let aside = record.with_file_name(format!(".{}.aside.tmp", record.file_name().unwrap().to_string_lossy()));
        assert!(aside.exists(), "the replacement set the first version aside");
        // Cut between the renames of a replacement: the record is absent, its last version aside.
        std::fs::remove_file(&aside).expect("older version");
        std::fs::rename(&record, &aside).expect("cut between the renames");

        let both = [old.join("model.gguf"), snapshot('c').join("model.gguf")];
        assert_eq!(crate::snapshot_blobs::relocated_entries(&repo_root, &blob), both);
        let blobs = crate::snapshot_blobs::RepositoryBlobs::open(&repo_root).expect("repository blobs");
        for entry in &both {
            assert!(blobs.resolve(entry).expect("entry").is_some(), "{}", entry.display());
        }

        tokio::fs::write(&blob, b"weights").await.expect("the copy's verified blob");
        publish_package_snapshot(&repo_root, &snapshot('d'), std::slice::from_ref(&component)).await.expect("third snapshot");
        assert_eq!(
            crate::snapshot_blobs::relocated_entries(&repo_root, &blob),
            [both[0].clone(), both[1].clone(), snapshot('d').join("model.gguf")]
        );
    }

    /// A model folder on FAT32 holds no file over 4 GiB less a byte: a download with a larger file
    /// is refused before it starts, with an error that says why, and writes nothing.
    #[tokio::test]
    async fn a_fat32_model_folder_refuses_a_file_over_4_gib_before_the_download() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path().join("models");
        fat_volumes::register(directory.path());
        let config = InventoryConfig::with_roots(root.clone(), directory.path().join("cache")).expect("inventory config");
        let manager = ManagedModelStore::open_unbounded(config).await.expect("model manager");
        let mut package = exact_package("model.gguf", b"model");
        package.files[0].size_bytes = 5 << 30;

        let mut stream = manager
            .start_target_downloads(vec![package])
            .await
            .expect("admission")
            .pop()
            .expect("download stream");
        let failure = loop {
            match stream.next().await.expect("a final event") {
                ModelDownloadEvent::Failed { error, .. } => break format!("{error:?}"),
                event @ (ModelDownloadEvent::Ready { .. } | ModelDownloadEvent::Cancelled { .. }) => {
                    panic!("the download must be refused: {event:?}")
                }
                _ => {}
            }
        };
        assert!(failure.contains("FAT32") && failure.contains("model.gguf"), "{failure}");
        assert!(!root.join("hub").join(hf_repo_dir("owner/repository")).exists(), "nothing is written");

        let sized = |size_bytes: u64| ModelComponent { size_bytes, ..model_component(b"model") };
        assert!(ensure_files_fit(&root, &[sized(u64::from(u32::MAX))]).await.is_ok(), "4 GiB less a byte fits");
        assert!(ensure_files_fit(&root, &[sized(u64::from(u32::MAX) + 1)]).await.is_err());
    }

    /// A download killed part way, a child process killed while its source stalls, resumes in
    /// the next process: the blob is whole and verified, and on a volume without links it is
    /// published stored once.
    #[tokio::test]
    async fn a_download_killed_part_way_resumes_and_publishes_whole() {
        let name = "a_download_killed_part_way_resumes_and_publishes_whole";
        let contents = (0..256 * 1024_u32).map(|index| (index % 251) as u8).collect::<Vec<_>>();
        let component = model_component(&contents);
        if let Some(root) = crash_child() {
            let (endpoint, _) = serve_source(contents.clone(), 96 * 1024, usize::MAX);
            let repo = source_repository(&endpoint, &root);
            let blobs = root.join("hub").join(hf_repo_dir(&repo.repo_path())).join("blobs");
            tokio::fs::create_dir_all(&blobs).await.expect("blobs");
            let receiving = root.join("receiving");
            let ended = download_component_with_retry(
                &repo,
                &root,
                &"a".repeat(40),
                &component,
                None,
                |completed, _| {
                    if completed > 0 {
                        let _ = std::fs::write(&receiving, completed.to_string());
                    }
                },
                &TransferControl::new(Duration::from_secs(600)),
                &DownloadWrites::unbounded(),
            )
            .await;
            unreachable!("the process is killed while its source stalls, but the download ended: {ended:?}");
        }
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo_root = directory.path().join("hub").join(hf_repo_dir("owner/repository"));
        let paths = DownloadComponentPaths::new(&repo_root.join("blobs"), &blob_key(&component.content));

        let mut downloading = child(name, None, directory.path()).spawn().expect("child process");
        let started = Instant::now();
        while !directory.path().join("receiving").exists() {
            assert!(started.elapsed() < Duration::from_secs(120), "the child never received a byte");
            assert!(downloading.try_wait().expect("child state").is_none(), "the child ended on its own");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        downloading.kill().expect("kill the download mid-transfer");
        downloading.wait().expect("killed child");
        assert!(!paths.blob.exists(), "nothing was published by the killed download");

        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let repo = source_repository(&endpoint, directory.path());
        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            None,
            |_, _| {},
            &TransferControl::new(Duration::from_secs(60)),
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("resumed download");
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("whole blob"), contents);
        assert!(!ranges.lock().expect("ranges").is_empty(), "the rest was fetched");

        crate::snapshot_blobs::without_links::register(&repo_root);
        let snapshot = repo_root.join("snapshots").join("a".repeat(40));
        publish_package_snapshot(&repo_root, &snapshot, std::slice::from_ref(&component))
            .await
            .expect("publication");
        assert_eq!(tokio::fs::read(snapshot.join("model.gguf")).await.unwrap(), contents);
        assert!(!paths.blob.exists(), "stored once");
        assert!(crate::inventory::catalog_components_present(&snapshot, &repo_root, &[component]));
    }

    #[tokio::test]
    async fn exact_package_admission_reuses_current_files_and_reacquires_stale_evidence() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let root = directory.path().join("models");
        let cache_root = directory.path().join("cache");
        let hf_cache = directory.path().join("hugging-face");
        let snapshot = hf_cache
            .join("models--owner--repository")
            .join("snapshots")
            .join("a".repeat(40));
        tokio::fs::create_dir_all(&snapshot)
            .await
            .expect("snapshot directory");
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3_u32.to_le_bytes());
        gguf.extend_from_slice(&0_u64.to_le_bytes());
        gguf.extend_from_slice(&0_u64.to_le_bytes());
        gguf.resize(32, 0);
        tokio::fs::write(snapshot.join("model.gguf"), gguf)
            .await
            .expect("installed model");
        let mut config = InventoryConfig::with_roots(root, cache_root).expect("inventory config");
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config)
            .await
            .expect("model manager");
        manager
            .ensure_installed_model_inventory()
            .await
            .expect("initial inventory");
        let model = manager
            .models
            .read()
            .expect("inventory lock")
            .values()
            .next()
            .cloned()
            .expect("installed inventory model");
        let resolved = ResolvedModel {
            components: crate::service::resolve_components(manager.root(), &model)
                .expect("resolved components"),
            model: model.clone(),
        };
        let package = validated_package_from_resolved(&resolved)
            .expect("installed package")
            .package;

        let mut streams = manager
            .start_target_downloads(vec![package.clone()])
            .await
            .expect("admission");
        let event = streams
            .pop()
            .expect("download stream")
            .next()
            .await
            .expect("ready event");

        assert!(matches!(
            event,
            ModelDownloadEvent::Ready { model: ready, .. } if ready.id == model.id
        ));
        assert!(manager.operations.lock().await.is_empty());

        tokio::fs::remove_file(snapshot.join("model.gguf"))
            .await
            .expect("remove installed model after observation");
        assert!(matches!(
            manager.installed_package_from_snapshot(&package.id),
            Err(InventoryError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn a_drafter_for_an_installed_target_fetches_only_the_drafter_and_cancels() {
        use crate::download_service::ManagedModelDownloads;
        use crate::requested_downloads::RequestedDownload;
        use magnitude_service_contracts::models::{
            LocalModelPart, ModelDownloadState, ModelDownloads, ModelId, ServableModelBundle,
            SpeculativeDraftSource, SpeculativeMethod,
        };
        let directory = tempfile::tempdir().expect("temporary directory");
        let hf_cache = directory.path().join("hugging-face");
        let snapshot = hf_cache
            .join("models--owner--repository")
            .join("snapshots")
            .join("a".repeat(40));
        tokio::fs::create_dir_all(&snapshot)
            .await
            .expect("snapshot directory");
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3_u32.to_le_bytes());
        gguf.extend_from_slice(&0_u64.to_le_bytes());
        gguf.extend_from_slice(&0_u64.to_le_bytes());
        gguf.resize(32, 0);
        tokio::fs::write(snapshot.join("model.gguf"), gguf)
            .await
            .expect("installed target");
        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        config.add_hugging_face_caches([hf_cache]);
        let manager = Arc::new(
            ManagedModelStore::open_unbounded(config)
                .await
                .expect("model manager"),
        );
        manager
            .ensure_installed_model_inventory()
            .await
            .expect("initial inventory");
        let model = manager
            .models
            .read()
            .expect("inventory lock")
            .values()
            .next()
            .cloned()
            .expect("installed target model");
        let target = validated_package_from_resolved(&ResolvedModel {
            components: crate::service::resolve_components(manager.root(), &model)
                .expect("resolved components"),
            model,
        })
        .expect("installed package")
        .package;
        let mut draft = exact_package("draft.gguf", b"draft");
        draft.id = ModelPackageId("package_draft".to_owned());
        // The drafter's package work is live so nothing reaches the network.
        let draft_work = Arc::new(DownloadOperation::new(ModelDownloadEvent::Resolving {
            operation_id: "download_package_draft".to_owned(),
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
        }));
        manager
            .operations
            .lock()
            .await
            .insert(package_download_key(&draft), Arc::clone(&draft_work));
        let downloads = ManagedModelDownloads::open(Arc::clone(&manager))
            .await
            .expect("model downloads");
        let model: ModelId = "local:model:aaaaaaaaaaaa".parse().unwrap();
        let started = downloads
            .start_requested(
                ServableModelBundle::SpeculativeDecoding {
                    target,
                    draft_source: SpeculativeDraftSource::Separate { draft },
                    method: SpeculativeMethod::DFlash,
                    vision: magnitude_service_contracts::models::VisionChoice::Auto,
                },
                model.clone(),
                RequestedDownload {
                    model: model.clone(),
                    part: Some(LocalModelPart::Drafter),
                },
            )
            .await
            .expect("drafter-only download")
            .download
            .expect("the drafter is missing");
        assert!(matches!(
            started.state,
            ModelDownloadState::Pending { total_bytes: 5, .. }
        ));
        let listed = downloads.list().await.unwrap().downloads;
        assert_eq!(listed.len(), 1);
        assert_eq!(
            listed[0].for_model, model,
            "the model a drafter is fetched for is echoed in its download"
        );
        let cancelled = downloads.cancel(&started.id).await.expect("cancellation");
        assert!(matches!(
            cancelled.state,
            ModelDownloadState::Cancelled { .. }
        ));
        assert!(draft_work.is_cancelled());
    }

    #[tokio::test]
    async fn a_failed_bundle_stops_its_other_package_and_a_retry_admits_fresh_work() {
        use crate::download_service::ManagedModelDownloads;
        use crate::requested_downloads::RequestedDownload;
        use magnitude_service_contracts::models::{
            ModelId, ServableModelBundle, SpeculativeDraftSource, SpeculativeMethod,
        };
        let directory = tempfile::tempdir().expect("temporary directory");
        let config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        let manager = Arc::new(
            ManagedModelStore::open_unbounded(config)
                .await
                .expect("model manager"),
        );
        let mut target = exact_package("target.gguf", b"target");
        target.id = ModelPackageId("package_target".to_owned());
        let mut draft = exact_package("draft.gguf", b"draft");
        draft.id = ModelPackageId("package_draft".to_owned());
        // Live package work for both packages, as while a bundle download is retrying: the
        // bundle joins it, so nothing reaches the network.
        let live = |package: &ModelPackage| {
            Arc::new(DownloadOperation::new(ModelDownloadEvent::Resolving {
                operation_id: format!("download_{}", package.id.0),
                repository: "owner/repository".to_owned(),
                revision: "a".repeat(40),
            }))
        };
        let (target_work, draft_work) = (live(&target), live(&draft));
        {
            let mut operations = manager.operations.lock().await;
            operations.insert(package_download_key(&target), Arc::clone(&target_work));
            operations.insert(package_download_key(&draft), Arc::clone(&draft_work));
        }
        let downloads = ManagedModelDownloads::open(Arc::clone(&manager))
            .await
            .expect("model downloads");
        let model: ModelId = "hf:owner/repository/target.gguf".parse().unwrap();
        let start = || {
            downloads.start_requested(
                ServableModelBundle::SpeculativeDecoding {
                    target: target.clone(),
                    draft_source: SpeculativeDraftSource::Separate {
                        draft: draft.clone(),
                    },
                    method: SpeculativeMethod::DSpark,
                    vision: magnitude_service_contracts::models::VisionChoice::Auto,
                },
                model.clone(),
                RequestedDownload {
                    model: model.clone(),
                    part: None,
                },
            )
        };
        start().await.expect("download");

        // The drafter exhausts its retries first; the target is still retrying.
        draft_work.sender.send_replace(ModelDownloadEvent::Failed {
            operation_id: "download_package_draft".to_owned(),
            model_id: None,
            error: DownloadFailure::NetworkUnavailable,
            completed_bytes: 0,
            total_bytes: 5,
            resumable: true,
        });
        manager
            .operations
            .lock()
            .await
            .remove(&package_download_key(&draft));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !target_work.is_cancelled() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            target_work.is_cancelled(),
            "the failed download's other package work keeps running"
        );

        // Holding the repository lock keeps fresh work from reaching the network.
        let repository_lock = crate::store_fs::model_store(&manager.config.root)
            .unwrap()
            .lock_owned(&repository_record("owner/repository"))
            .expect("repository lock");
        start().await.expect("retry");
        let retried = Arc::clone(
            manager
                .operations
                .lock()
                .await
                .get(&package_download_key(&target))
                .expect("target work"),
        );
        assert!(
            !Arc::ptr_eq(&retried, &target_work),
            "the retry joined the failed download's package work"
        );
        assert!(!retried.is_cancelled());
        drop(repository_lock);
    }

    #[tokio::test]
    async fn a_user_cancellation_discards_partial_files_and_a_stopped_sibling_keeps_them() {
        for discard_partial in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind stalled hub");
            let addr = listener.local_addr().expect("hub addr");
            let accepted = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let server_accepted = Arc::clone(&accepted);
            let server_release = Arc::clone(&release);
            let server = tokio::spawn(async move {
                if let Ok((_socket, _)) = listener.accept().await {
                    server_accepted.notify_one();
                    server_release.notified().await;
                }
            });

            let directory = tempfile::tempdir().expect("temporary directory");
            let mut config = InventoryConfig::with_roots(
                directory.path().join("models"),
                directory.path().join("cache"),
            )
            .expect("inventory config");
            config.hub_endpoint = Some(format!("http://{addr}"));
            let manager = ManagedModelStore::open_unbounded(config)
                .await
                .expect("model manager");
            let package = exact_package("model.gguf", b"model");
            let blobs = manager
                .config
                .root
                .join("hub")
                .join(hf_repo_dir("owner/repository"))
                .join("blobs");
            let paths =
                DownloadComponentPaths::new(&blobs, &blob_key(&model_component(b"model").content));
            tokio::fs::create_dir_all(&blobs).await.expect("blobs");
            tokio::fs::write(&paths.partial, b"mo")
                .await
                .expect("partial");
            tokio::fs::write(&paths.checkpoint, b"{}")
                .await
                .expect("checkpoint");
            // Wait until the download holds the repository lock and hits the stalled Hub endpoint.
            let mut stream = manager
                .start_target_downloads(vec![package.clone()])
                .await
                .expect("admission")
                .pop()
                .expect("download stream");
            tokio::time::timeout(Duration::from_secs(5), accepted.notified())
                .await
                .expect("download reached stalled hub endpoint");
            manager
                .cancel_package_download(&package, discard_partial)
                .await
                .expect("cancel");
            while let Some(event) = stream.next().await {
                if matches!(event, ModelDownloadEvent::Cancelled { .. }) {
                    break;
                }
            }
            assert_eq!(paths.partial.exists(), !discard_partial);
            assert_eq!(paths.checkpoint.exists(), !discard_partial);
            release.notify_waiters();
            server.abort();
        }
    }

    #[tokio::test]
    async fn admission_after_cancellation_starts_a_new_operation_instead_of_joining_it() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        let manager = ManagedModelStore::open_unbounded(config)
            .await
            .expect("model manager");
        let package = exact_package("model.gguf", b"model");
        let key = package_download_key(&package);
        let settling = Arc::new(DownloadOperation::new(ModelDownloadEvent::Resolving {
            operation_id: "download_settling".to_owned(),
            repository: "owner/repository".to_owned(),
            revision: "a".repeat(40),
        }));
        settling.cancel();
        manager
            .operations
            .lock()
            .await
            .insert(key.clone(), Arc::clone(&settling));
        // Holding the repository lock keeps the new operation from reaching the network.
        let repository_lock = crate::store_fs::model_store(&manager.config.root)
            .unwrap()
            .lock_owned(&repository_record("owner/repository"))
            .expect("repository lock");

        let mut streams = manager
            .start_target_downloads(vec![package])
            .await
            .expect("admission");
        let event = streams
            .pop()
            .expect("download stream")
            .next()
            .await
            .expect("first event");

        assert!(matches!(
            &event,
            ModelDownloadEvent::Resolving { operation_id, .. } if operation_id != "download_settling"
        ));
        let admitted = Arc::clone(
            manager
                .operations
                .lock()
                .await
                .get(&key)
                .expect("admitted operation"),
        );
        assert!(!Arc::ptr_eq(&admitted, &settling));
        assert!(!admitted.is_cancelled());

        manager.release_operation(&key, &settling).await;
        assert!(
            manager
                .operations
                .lock()
                .await
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, &admitted)),
            "the settling operation must not remove its replacement"
        );
        drop(repository_lock);
    }

    #[test]
    fn settling_operations_leave_inventory_owned_by_a_newer_operation() {
        let downloading = |operation_id: &str| ModelAvailability::Downloading {
            operation_id: operation_id.to_owned(),
            stage: DownloadStage::Downloading,
            completed_bytes: 0,
            total_bytes: 1,
            current_component: None,
            started_at: 0,
            updated_at: 0,
        };
        assert!(downloading_by_another(
            &downloading("download_new"),
            "download_old"
        ));
        assert!(!downloading_by_another(
            &downloading("download_old"),
            "download_old"
        ));
    }

    #[test]
    fn an_error_message_names_every_cause_beneath_it() {
        #[derive(Debug)]
        struct Layer(&'static str, Option<Box<Layer>>);
        impl std::fmt::Display for Layer {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.0)
            }
        }
        impl std::error::Error for Layer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                self.1.as_deref().map(|cause| cause as &(dyn std::error::Error + 'static))
            }
        }
        let error = Layer(
            "error sending request",
            Some(Box::new(Layer("client error (Connect)", Some(Box::new(Layer("connection reset by peer", None)))))),
        );
        assert_eq!(
            error_chain(&error),
            "error sending request: client error (Connect): connection reset by peer"
        );
    }

    /// Serves one file over HTTP the way the Hub resolve endpoint does. The first `stalled_gets`
    /// GETs send `stall_after` body bytes and then go silent with the connection still open, like
    /// a path whose packets are being dropped.
    fn serve_source(
        contents: Vec<u8>,
        stall_after: usize,
        stalled_gets: usize,
    ) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("source listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("source address"));
        let ranges = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = Arc::clone(&ranges);
        std::thread::spawn(move || {
            let mut gets = 0_usize;
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().expect("source stream"));
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    continue;
                }
                let mut range = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("range")
                    {
                        range = Some(value.trim().to_owned());
                    }
                }
                if request_line.starts_with("HEAD ") {
                    let _ = write!(
                        connection,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        contents.len()
                    );
                    continue;
                }
                let range = range.expect("ranged source request");
                observed.lock().expect("ranges").push(range.clone());
                let (start, end) = range
                    .trim_start_matches("bytes=")
                    .split_once('-')
                    .map(|(start, end)| {
                        (
                            start.parse::<usize>().expect("range start"),
                            end.parse::<usize>().expect("range end"),
                        )
                    })
                    .expect("byte range");
                let body = &contents[start..=end];
                let _ = write!(
                    connection,
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                    body.len(),
                    contents.len()
                );
                let stalled = gets < stalled_gets;
                gets += 1;
                if stalled {
                    let _ = connection.write_all(&body[..stall_after.min(body.len())]);
                    let _ = connection.flush();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_secs(120));
                        drop(connection);
                    });
                } else {
                    let _ = connection.write_all(body);
                }
            }
        });
        (endpoint, ranges)
    }

    fn source_repository(
        endpoint: &str,
        directory: &Path,
    ) -> hf_hub::HFRepository<hf_hub::RepoTypeModel> {
        hf_hub::HFClient::builder()
            .endpoint(endpoint)
            .cache_dir(directory.join("hf-hub"))
            .retry_max_attempts(0)
            .build()
            .expect("source client")
            .model("owner".to_owned(), "repository".to_owned())
    }

    #[tokio::test]
    async fn a_stalled_source_interrupts_the_attempt_and_the_retry_resumes_saved_bytes() {
        let contents = (0..64 * 1024_u32)
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), 16 * 1024, 1);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        let control = TransferControl::new(Duration::from_millis(300));

        let mut integrity = DownloadIntegrity::empty(&component);
        let started = Instant::now();
        let error = download_component_once(
            &repo,
            &"a".repeat(40),
            &component,
            &paths,
            &mut integrity,
            &mut |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect_err("stalled source");
        assert!(matches!(error.kind, DownloadErrorKind::Network));
        assert!(error.retryable() && error.resumable());
        assert!(matches!(
            error.to_failure(),
            Some(DownloadFailure::NetworkUnavailable)
        ));
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(
            recover_partial(&paths, &component)
                .await
                .expect("saved bytes")
                .bytes,
            16 * 1024
        );

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            None,
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("resumed download");
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert_eq!(
            *ranges.lock().expect("ranges"),
            vec!["bytes=0-65535".to_owned(), "bytes=16384-65535".to_owned()]
        );
    }

    #[tokio::test]
    async fn a_component_already_on_this_computer_is_copied_and_verified_without_fetching() {
        let contents = vec![9_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found-blob");
        tokio::fs::write(&found, &contents)
            .await
            .expect("found file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            Some(&LocalSource::probe(found.clone(), &blobs, directory.path()).expect("probe")),
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("copied component");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert!(
            ranges.lock().expect("ranges").is_empty(),
            "nothing was fetched"
        );
        assert!(
            recover_completed_blob(&paths, &component)
                .await
                .expect("recovery")
        );
        assert_eq!(tokio::fs::read(&found).await.expect("found file"), contents);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_hugging_face_cache_blob_is_the_local_source_of_its_content() {
        let temporary = tempfile::tempdir().expect("temporary directory");
        let contents = crate::test_gguf::gguf_bytes(
            &[("general.architecture", crate::test_gguf::Meta::Str("llama"))],
            &["token_embd.weight"],
        );
        let digest = format!("{:x}", Sha256::digest(&contents));
        let repository = temporary
            .path()
            .join("hf-cache")
            .join("models--owner--repository");
        let blob = repository.join("blobs").join(&digest);
        let snapshot = repository.join("snapshots").join("a".repeat(40));
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(&blob, &contents).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{digest}"), snapshot.join("model.gguf"))
            .unwrap();
        let mut config = InventoryConfig::with_roots(
            temporary.path().join("store"),
            temporary.path().join("cache"),
        )
        .unwrap();
        config.add_hugging_face_caches([temporary.path().join("hf-cache")]);
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();

        let present = model_component(&contents);
        let absent = model_component(b"other contents");
        let sources = manager.local_sources(&[present, absent]);
        let found = sources[0]
            .as_ref()
            .expect("the cached blob is a local source");
        assert_eq!(std::fs::read(found).unwrap(), contents);
        assert!(sources[1].is_none());
    }

    /// A local copy the store's volume cannot clone (here on tmpfs, another volume that clones
    /// nothing) is an ordinary copy, never a refusal: the probe answers "no", the component counts
    /// at its full size, and the package's admission count is that size.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_copy_on_another_volume_counts_at_full_size_and_is_admitted() {
        let store = tempfile::tempdir().expect("store directory");
        let other = tempfile::tempdir_in("/dev/shm").expect("a directory on tmpfs");
        let contents = crate::test_gguf::gguf_bytes(
            &[("general.architecture", crate::test_gguf::Meta::Str("llama"))],
            &["token_embd.weight"],
        );
        let digest = format!("{:x}", Sha256::digest(&contents));
        let repository = other.path().join("models--owner--repository");
        let blob = repository.join("blobs").join(&digest);
        let snapshot = repository.join("snapshots").join("a".repeat(40));
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(&blob, &contents).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{digest}"), snapshot.join("model.gguf"))
            .unwrap();
        let mut config =
            InventoryConfig::with_roots(store.path().join("store"), store.path().join("cache"))
                .unwrap();
        config.add_hugging_face_caches([other.path().to_path_buf()]);
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();

        assert!(!clones_into(&blob, &manager.config.root).unwrap(), "tmpfs clones nothing");
        let component = model_component(&contents);
        let repo_root = manager.config.root.join("hub").join("models--owner--repository");
        let sources = manager
            .component_sources(&repo_root, std::slice::from_ref(&component))
            .await
            .expect("a copy that cannot be cloned is a source, not an error");
        assert_eq!(
            sources,
            [ComponentSource::Local(LocalSource::Copy(blob.canonicalize().unwrap()))]
        );
        let package = ValidatedDownloadPackage::new(exact_package("model.gguf", &contents)).unwrap();
        assert_eq!(
            manager.outstanding_bytes(&package).await.expect("admitted"),
            component.size_bytes
        );
    }

    #[tokio::test]
    async fn a_local_copy_that_does_not_verify_is_downloaded_instead() {
        let contents = vec![9_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = TransferControl::new(Duration::from_secs(60));
        let changed = directory.path().join("changed.gguf");
        tokio::fs::write(&changed, vec![8_u8; 64 * 1024])
            .await
            .expect("changed file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            Some(&LocalSource::probe(changed.clone(), &blobs, directory.path()).expect("probe")),
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("downloaded component");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert_eq!(ranges.lock().expect("ranges").len(), 1);
        assert_eq!(
            tokio::fs::read(&changed).await.expect("changed file"),
            vec![8_u8; 64 * 1024],
            "the other file is never written"
        );
    }

    /// An exact copy elsewhere on this computer becomes Magnitude's own blob, a clone or a copy but
    /// never a link to the other file, which is only read: its size, modification time and link
    /// count stay as they were, and changing the blob leaves it alone.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_exact_local_copy_becomes_a_separate_blob_and_the_other_file_is_untouched() {
        use std::os::unix::fs::MetadataExt as _;
        let contents = vec![5_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found-blob");
        tokio::fs::write(&found, &contents)
            .await
            .expect("found file");
        let past = std::time::SystemTime::now() - Duration::from_secs(3600);
        std::fs::File::options()
            .write(true)
            .open(&found)
            .and_then(|file| file.set_modified(past))
            .expect("found file time");
        let before = std::fs::metadata(&found).expect("found file");
        let snapshot_entry = directory.path().join("found.gguf");
        std::os::unix::fs::symlink(&found, &snapshot_entry).expect("snapshot entry");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            Some(
                &LocalSource::probe(snapshot_entry.canonicalize().expect("entry"), &blobs, directory.path())
                    .expect("probe"),
            ),
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("component from the local copy");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert!(
            std::fs::symlink_metadata(&paths.blob)
                .expect("blob")
                .is_file()
        );
        let blob = std::fs::metadata(&paths.blob).expect("blob");
        let after = std::fs::metadata(&found).expect("found file");
        assert_ne!((blob.dev(), blob.ino()), (after.dev(), after.ino()));
        assert_eq!(blob.nlink(), 1);
        assert_eq!(
            (
                after.ino(),
                after.len(),
                after.nlink(),
                after.modified().unwrap()
            ),
            (
                before.ino(),
                before.len(),
                before.nlink(),
                before.modified().unwrap()
            )
        );
        assert!(
            ranges.lock().expect("ranges").is_empty(),
            "nothing is fetched"
        );
        assert!(
            recover_completed_blob(&paths, &component)
                .await
                .expect("recovery"),
            "the copied blob is a complete, verified blob"
        );

        std::fs::write(&paths.blob, b"changed").expect("blob write");
        assert_eq!(tokio::fs::read(&found).await.expect("found file"), contents);
    }

    /// Where the file system cannot clone, the blob is a streamed copy verified as it is written,
    /// and a source with other bytes is refused without publishing anything.
    #[tokio::test]
    async fn a_streamed_copy_is_verified_and_a_mismatch_publishes_nothing() {
        let contents = (0..3 * 1024 * 1024_u32)
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found.gguf");
        tokio::fs::write(&found, &contents)
            .await
            .expect("found file");
        let blobs = directory.path().join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));

        let mut reported = 0;
        let integrity = streamed_copy(
            &found,
            &paths.partial,
            &component,
            &mut |bytes, _| reported = bytes,
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("streamed copy");
        assert_eq!(integrity.bytes, component.size_bytes);
        assert_eq!(reported, component.size_bytes);
        assert_eq!(
            tokio::fs::read(&paths.partial).await.expect("copy"),
            contents
        );
        discard_component_files(&paths).await.expect("discard");

        let other = directory.path().join("other.gguf");
        let mut changed = contents.clone();
        changed[17] ^= 1;
        tokio::fs::write(&other, &changed)
            .await
            .expect("other file");
        let error = copy_local_component(&LocalSource::Copy(other.clone()), &component, &paths, &mut |_, _| {}, &control, &DownloadWrites::unbounded())
            .await
            .expect_err("mismatched source");
        assert!(matches!(error.kind, DownloadErrorKind::Integrity));
        for path in [&paths.partial, &paths.blob, &paths.checkpoint] {
            assert!(!path.exists(), "{} was left behind", path.display());
        }
        assert_eq!(tokio::fs::read(&other).await.expect("other file"), changed);
    }

    /// A source admitted as a clone is taken from this computer whether or not the clone
    /// succeeds: where the store's volume clones nothing (most file systems but APFS, btrfs, XFS
    /// and bcachefs), the failed clone is copied instead, never fetched.
    #[tokio::test]
    async fn an_admitted_clone_that_fails_is_copied() {
        let contents = vec![4_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found.gguf");
        std::fs::write(&found, &contents).expect("found file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        std::fs::create_dir_all(&blobs).expect("blobs");

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            Some(&LocalSource::Clone(found)),
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("a clone, or a copy where it fails");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(std::fs::read(&paths.blob).expect("blob"), contents);
        assert!(ranges.lock().expect("ranges").is_empty(), "nothing is fetched");
    }

    /// A source admitted as a clone that can be neither cloned nor copied (it vanished) is
    /// fetched, after both fail.
    #[tokio::test]
    async fn an_admitted_clone_that_cannot_be_copied_is_fetched() {
        let contents = vec![5_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), usize::MAX, 0);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = TransferControl::new(Duration::from_secs(60));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&repo.repo_path()))
            .join("blobs");
        std::fs::create_dir_all(&blobs).expect("blobs");

        download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            Some(&LocalSource::Clone(directory.path().join("vanished.gguf"))),
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect("a vanished source is fetched instead");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(std::fs::read(&paths.blob).expect("blob"), contents);
        assert!(!ranges.lock().expect("ranges").is_empty(), "the component is fetched");
    }

    #[tokio::test]
    async fn cancellation_ends_a_stalled_transfer_without_waiting_for_the_stall_timeout() {
        let contents = vec![7_u8; 64 * 1024];
        let component = model_component(&contents);
        let (endpoint, _ranges) = serve_source(contents, 1024, usize::MAX);
        let directory = tempfile::tempdir().expect("temporary directory");
        let repo = source_repository(&endpoint, directory.path());
        let control = Arc::new(TransferControl::new(Duration::from_secs(60)));
        let cancel = Arc::clone(&control);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            cancel.cancel();
        });

        let started = Instant::now();
        let error = download_component_with_retry(
            &repo,
            directory.path(),
            &"a".repeat(40),
            &component,
            None,
            |_, _| {},
            &control,
            &DownloadWrites::unbounded(),
        )
        .await
        .expect_err("cancelled download");
        assert!(matches!(error.kind, DownloadErrorKind::Cancelled));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn streamed_integrity_matches_the_complete_source_digest() {
        let contents = b"streamed model contents";
        let component = model_component(contents);
        let mut integrity = DownloadIntegrity::empty(&component);

        integrity.update(&contents[..8]).expect("first chunk");
        integrity.update(&contents[8..]).expect("second chunk");

        integrity.verify(&component).expect("matching digest");
    }

    #[tokio::test]
    async fn resumed_integrity_restores_the_existing_prefix_without_reading_it() {
        let contents = b"resumed model contents";
        let split = 9;
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.partial, &contents[..split])
            .await
            .expect("partial contents");
        let mut original = DownloadIntegrity::empty(&component);
        original
            .update(&contents[..split])
            .expect("downloaded prefix");
        atomic_json(&paths.checkpoint, &original.record(&component))
            .await
            .expect("integrity checkpoint");

        let mut integrity = recover_partial(&paths, &component)
            .await
            .expect("resume integrity");
        integrity
            .update(&contents[split..])
            .expect("remaining bytes");

        integrity.verify(&component).expect("matching digest");
    }

    #[tokio::test]
    async fn resume_truncates_bytes_beyond_the_durable_checkpoint() {
        let contents = b"checkpoint plus uncommitted tail";
        let split = 10;
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.partial, contents)
            .await
            .expect("partial contents");
        let mut original = DownloadIntegrity::empty(&component);
        original
            .update(&contents[..split])
            .expect("checkpointed prefix");
        atomic_json(&paths.checkpoint, &original.record(&component))
            .await
            .expect("integrity checkpoint");

        let integrity = recover_partial(&paths, &component)
            .await
            .expect("resume integrity");

        assert_eq!(integrity.bytes, split as u64);
        assert_eq!(
            tokio::fs::metadata(&paths.partial)
                .await
                .expect("partial metadata")
                .len(),
            split as u64
        );
    }

    #[tokio::test]
    async fn completed_blob_uses_the_final_checkpoint_without_rehashing() {
        let contents = b"completed model contents";
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.blob, contents)
            .await
            .expect("completed blob");
        let mut integrity = DownloadIntegrity::empty(&component);
        integrity.update(contents).expect("downloaded contents");
        atomic_json(&paths.checkpoint, &integrity.record(&component))
            .await
            .expect("final integrity checkpoint");

        assert!(
            recover_completed_blob(&paths, &component)
                .await
                .expect("completed blob recovery")
        );
        assert!(paths.checkpoint.is_file());
    }

    /// On a volume that sets a replaced file aside (exFAT, FAT32, SMB), a checkpoint a crash cut
    /// off between a replacement's renames is found only as the version set aside, as the store
    /// names it. A resumed download reads it through the store and keeps the bytes it covers; a
    /// discarded one takes it along, so the store's sweep puts nothing back. Elsewhere a
    /// replacement sets nothing aside.
    #[tokio::test]
    async fn set_aside_checkpoint_cut_off_by_a_crash_is_resumed_and_discarded() {
        let contents = b"resumed model contents";
        let split = 9;
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let store = crate::store_fs::model_store(directory.path()).expect("store");
        if store.replacement() != seismic_io::Replacement::SetAside {
            return;
        }
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.partial, &contents[..split])
            .await
            .expect("partial contents");
        let mut original = DownloadIntegrity::empty(&component);
        original
            .update(&contents[..split])
            .expect("downloaded prefix");
        for _ in 0..2 {
            atomic_json(&paths.checkpoint, &original.record(&component))
                .await
                .expect("integrity checkpoint");
        }
        let name = paths.checkpoint.file_name().unwrap().to_string_lossy();
        let aside = directory.path().join(format!(".{name}.aside.tmp"));
        std::fs::remove_file(&aside).expect("the last version set aside");
        std::fs::rename(&paths.checkpoint, &aside).expect("the crash between the renames");

        let integrity = recover_partial(&paths, &component)
            .await
            .expect("resume integrity");
        assert_eq!(integrity.bytes, split as u64, "the cut-off checkpoint covers the partial");
        assert!(paths.partial.exists());
        assert!(aside.exists(), "read without a lock, it is still cut off");

        discard_component_files(&paths)
            .await
            .expect("discarded download");
        assert!(
            store.list(Path::new("")).expect("listing").is_empty(),
            "nothing of the download is left for the sweep to put back"
        );
    }

    #[tokio::test]
    async fn partial_without_a_valid_checkpoint_restarts_cleanly() {
        let contents = b"untrusted partial model contents";
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.partial, contents)
            .await
            .expect("partial contents");
        tokio::fs::write(&paths.checkpoint, b"not a checkpoint")
            .await
            .expect("invalid checkpoint");

        let integrity = recover_partial(&paths, &component)
            .await
            .expect("clean restart");

        assert_eq!(integrity.bytes, 0);
        assert!(!paths.partial.exists());
        assert!(!paths.checkpoint.exists());
    }

    #[test]
    fn streamed_integrity_rejects_mismatched_content() {
        let expected = b"expected model contents";
        let component = model_component(expected);
        let mut different = expected.to_vec();
        different[0] ^= 1;
        let mut integrity = DownloadIntegrity::empty(&component);
        integrity.update(&different).expect("streamed bytes");

        let error = integrity.verify(&component).expect_err("digest mismatch");

        assert!(matches!(error.kind, DownloadErrorKind::Integrity));
        assert!(!error.retryable());
        assert!(!error.resumable());
    }

    #[test]
    fn concurrent_downloads_are_admitted_only_together_within_the_volume() {
        let volume = Arc::new(VolumeWrites::new(Arc::new(|written: u64| {
            Ok::<_, std::convert::Infallible>(100_u64.saturating_sub(written))
        })));
        let refused = |admitted: Result<DownloadWrites, DownloadError>| match admitted {
            Err(DownloadError {
                kind:
                    DownloadErrorKind::InsufficientDiskSpace {
                        required_bytes,
                        available_bytes,
                    },
                ..
            }) => (required_bytes, available_bytes),
            _ => panic!("admitted beyond the volume"),
        };
        let (_, first) = volume.admit(60).expect("space");
        let first = first.expect("the first fits");
        let (available, second) = volume.admit(60).expect("space");
        assert_eq!(available, 40);
        assert_eq!(refused(second), (60, 40));
        // Written bytes leave what the first has left reserved.
        first.wrote(30);
        assert_eq!(refused(volume.admit(60).expect("space").1), (60, 40));
        // Its end releases the rest.
        drop(first);
        assert!(volume.admit(60).expect("space").1.is_ok());
    }

    #[test]
    fn admit_batch_admits_multi_package_bundle_without_double_counting() {
        const GB: u64 = 1024 * 1024 * 1024;
        let twenty_gb = Arc::new(VolumeWrites::new(Arc::new(|written: u64| {
            Ok::<_, std::convert::Infallible>((20 * GB).saturating_sub(written))
        })));
        let (available, admitted) = twenty_gb.admit_batch(&[10 * GB, 5 * GB]).expect("space");
        assert_eq!(available, 20 * GB);
        let handles = admitted.expect("15 GB bundle fits in 20 GB");
        assert_eq!(handles.len(), 2);
        // Both handles can admit and write their own bytes without double-counting each other.
        handles[0].admit().expect("first package write admitted");
        handles[1].admit().expect("second package write admitted");
        handles[0].wrote(10 * GB);
        handles[1].wrote(5 * GB);
        handles[0].admit().expect("volume still holds remaining");
        drop(handles);

        let ten_gb = Arc::new(VolumeWrites::new(Arc::new(|written: u64| {
            Ok::<_, std::convert::Infallible>((10 * GB).saturating_sub(written))
        })));
        let (available, refused) = ten_gb.admit_batch(&[10 * GB, 5 * GB]).expect("space");
        assert_eq!(available, 10 * GB);
        assert!(matches!(
            refused,
            Err(DownloadError {
                kind: DownloadErrorKind::InsufficientDiskSpace {
                    required_bytes,
                    available_bytes,
                },
                ..
            }) if required_bytes == 15 * GB && available_bytes == 10 * GB
        ));
    }

    #[tokio::test]
    async fn recover_completed_blob_verifies_on_disk_without_checkpoint_and_preserves_published_blob() {
        let contents = b"verified published model blob";
        let component = model_component(contents);
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = DownloadComponentPaths::new(directory.path(), &blob_key(&component.content));
        tokio::fs::write(&paths.blob, contents)
            .await
            .expect("published blob");

        assert!(
            recover_completed_blob(&paths, &component)
                .await
                .expect("stream verification without checkpoint"),
            "valid published blob is recovered by stream-verifying SHA-256 on disk"
        );
        assert!(paths.blob.is_file());
        assert!(paths.checkpoint.is_file());

        tokio::fs::write(&paths.partial, b"stale partial")
            .await
            .expect("partial");
        discard_component_files(&paths).await.expect("discard");
        assert!(
            paths.blob.is_file(),
            "discard_component_files must never unlink a published blob"
        );
        assert!(!paths.partial.exists());
        assert!(!paths.checkpoint.exists());
    }

    #[test]
    fn insufficient_disk_failure_preserves_required_and_available_bytes() {
        let failure = DownloadError {
            kind: DownloadErrorKind::InsufficientDiskSpace {
                required_bytes: 37_923_968_128,
                available_bytes: 33_440_665_600,
            },
            message: "insufficient disk space".to_owned(),
            retryable: false,
            resumable: true,
        };

        assert_eq!(
            failure
                .to_failure()
                .expect("test failure is not cancellation"),
            DownloadFailure::InsufficientDiskSpace {
                required_bytes: 37_923_968_128,
                available_bytes: 33_440_665_600,
            }
        );
    }

    #[test]
    fn equivalent_revision_requires_matching_path_size_and_sha256() {
        let expected = model_component(b"model contents");
        let ContentIdentity::Sha256 { value: sha256 } = &expected.content else {
            unreachable!("test component uses SHA-256")
        };
        let metadata = ResolvedRemoteMetadata {
            size: expected.size_bytes,
            sha256: Some(sha256.clone()),
        };
        validate_equivalent_file(
            "owner/repository",
            &"a".repeat(40),
            &"b".repeat(40),
            &expected,
            &metadata,
        )
        .expect("equivalent file");

        let different_size = ResolvedRemoteMetadata {
            size: expected.size_bytes + 1,
            sha256: Some(sha256.clone()),
        };
        assert!(matches!(
            validate_equivalent_file(
                "owner/repository",
                &"a".repeat(40),
                &"b".repeat(40),
                &expected,
                &different_size,
            )
            .expect_err("changed size")
            .kind,
            DownloadErrorKind::SourceUnavailable
        ));

        let changed = ResolvedRemoteMetadata {
            size: expected.size_bytes,
            sha256: Some("0".repeat(64)),
        };
        let failure = validate_equivalent_file(
            "owner/repository",
            &"a".repeat(40),
            &"b".repeat(40),
            &expected,
            &changed,
        )
        .expect_err("changed file");
        assert!(matches!(failure.kind, DownloadErrorKind::SourceUnavailable));
    }

    #[test]
    fn package_components_preserve_roles_and_relationships() {
        let mut package = exact_package("model.gguf", b"model contents");
        let projector_sha = format!("{:x}", Sha256::digest(b"projector contents"));
        let projector_id = ModelFileId(format!("file_{projector_sha}"));
        package.files.push(ModelFile {
            id: projector_id.clone(),
            path: PathBuf::from("projector.gguf"),
            role: ModelFileRole::Projector,
            size_bytes: 18,
            tensor_storage_bytes: None,
            sha256: projector_sha,
        });
        package
            .relationships
            .push(ModelFileRelationship::ProjectorFor {
                projector_file_id: projector_id,
                weights_file_id: package.files[0].id.clone(),
            });

        let package = ValidatedDownloadPackage::new(package).expect("valid package");
        let components = package.components();
        let projector = &components[1];

        assert_eq!(projector.role, ComponentRole::Projector);
        assert_eq!(projector.shard_index, None);
        assert_eq!(
            projector.relationship,
            Some(ComponentRelationship::ProjectorFor {
                projector: PathBuf::from("projector.gguf"),
                model: PathBuf::from("model.gguf"),
            })
        );
    }

    #[test]
    fn fallback_is_limited_to_definitive_missing_content() {
        let failure = |kind| DownloadError {
            kind,
            message: String::new(),
            retryable: false,
            resumable: false,
        };
        assert!(missing_upstream_content(&failure(
            DownloadErrorKind::MissingSource
        )));
        assert!(!missing_upstream_content(&failure(
            DownloadErrorKind::SourceUnavailable
        )));
        assert!(!missing_upstream_content(&failure(
            DownloadErrorKind::Network
        )));
    }

    fn hub_client() -> hf_hub::HFClient {
        hf_hub::HFClient::builder().build().expect("hub client")
    }

    #[tokio::test]
    async fn rejected_credential_falls_back_to_anonymous_resolution() {
        let credential = HubCredential {
            client: hub_client(),
            token: "expired".to_owned(),
        };
        let attempts = std::sync::Mutex::new(Vec::new());
        let resolved =
            resolve_with_credential_fallback(Some(credential), &hub_client(), |_client, token| {
                attempts.lock().expect("attempts").push(token.clone());
                async move {
                    match token {
                        Some(_) => Err(DownloadError {
                            kind: DownloadErrorKind::CredentialRejected,
                            message: "OAuth token has expired".to_owned(),
                            retryable: false,
                            resumable: false,
                        }),
                        None => Ok("resolved"),
                    }
                }
            })
            .await
            .expect("anonymous resolution");

        assert_eq!(resolved, ("resolved", false));
        assert_eq!(
            *attempts.lock().expect("attempts"),
            vec![Some("expired".to_owned()), None]
        );
    }

    #[tokio::test]
    async fn other_failures_with_a_credential_are_not_retried_anonymously() {
        let credential = HubCredential {
            client: hub_client(),
            token: "valid".to_owned(),
        };
        let attempts = std::sync::Mutex::new(Vec::new());
        let error =
            resolve_with_credential_fallback(Some(credential), &hub_client(), |_client, token| {
                attempts.lock().expect("attempts").push(token);
                async {
                    Err::<(), _>(DownloadError {
                        kind: DownloadErrorKind::GatedAccessDenied {
                            credentialed: false,
                        },
                        message: String::new(),
                        retryable: false,
                        resumable: false,
                    })
                }
            })
            .await
            .expect_err("forbidden content");

        assert!(matches!(
            error.kind,
            DownloadErrorKind::GatedAccessDenied { credentialed: true }
        ));
        assert_eq!(
            error.to_failure(),
            Some(DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::AcceptTerms
            })
        );
        assert_eq!(
            *attempts.lock().expect("attempts"),
            vec![Some("valid".to_owned())]
        );
    }

    #[tokio::test]
    async fn resolution_without_a_credential_is_anonymous() {
        let attempts = std::sync::Mutex::new(Vec::new());
        resolve_with_credential_fallback(None, &hub_client(), |_client, token| {
            attempts.lock().expect("attempts").push(token);
            async { Ok(()) }
        })
        .await
        .expect("anonymous resolution");

        assert_eq!(*attempts.lock().expect("attempts"), vec![None]);
    }

    #[test]
    fn refused_hub_files_distinguish_gated_access_from_non_gated_403_refusals() {
        let failure = |kind| {
            DownloadError {
                kind,
                message: String::new(),
                retryable: false,
                resumable: false,
            }
            .to_failure()
        };
        let sign_in = Some(DownloadFailure::HuggingFaceAccessRequired {
            access: HuggingFaceAccess::SignIn,
        });
        assert_eq!(failure(DownloadErrorKind::CredentialRejected), sign_in);
        assert_eq!(
            failure(DownloadErrorKind::GatedAccessDenied {
                credentialed: false
            }),
            sign_in
        );
        assert_eq!(
            failure(DownloadErrorKind::GatedAccessDenied { credentialed: true }),
            Some(DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::AcceptTerms
            })
        );
        assert_eq!(
            failure(DownloadErrorKind::SourceAccessRefused {
                reason: Some("This model is not available in your region.".to_owned()),
            }),
            Some(DownloadFailure::SourceAccessRefused {
                message: "This model is not available in your region.".to_owned(),
            })
        );
        assert_eq!(
            failure(DownloadErrorKind::SourceAccessRefused { reason: None }),
            Some(DownloadFailure::SourceAccessRefused {
                message: "Hugging Face refused access to this model (HTTP 403).".to_owned(),
            })
        );

        // Presenting a credential must not convert a non-gated refusal into AcceptTerms.
        let refused_with_token = DownloadError {
            kind: DownloadErrorKind::SourceAccessRefused {
                reason: Some("This model is not available in your region.".to_owned()),
            },
            message: String::new(),
            retryable: false,
            resumable: false,
        }
        .presented_credential(true);
        assert_eq!(
            refused_with_token.to_failure(),
            Some(DownloadFailure::SourceAccessRefused {
                message: "This model is not available in your region.".to_owned(),
            })
        );
    }

    #[tokio::test]
    async fn download_resolution_distinguishes_gated_repos_from_region_blocked_403() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn spawn_fixed_response(
            status: &'static str,
            extra_headers: &'static str,
        ) -> (String, tokio::task::JoinHandle<()>) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let endpoint = format!("http://{}", listener.local_addr().expect("addr"));
            let task = tokio::spawn(async move {
                while let Ok((mut stream, _)) = listener.accept().await {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let response = format!(
                        "HTTP/1.1 {status}\r\n{extra_headers}Content-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.shutdown().await;
                }
            });
            (endpoint, task)
        }

        let commit = "a".repeat(40);
        let api_model = HubApiModel {
            sha: Some(commit.clone()),
            siblings: Vec::new(),
        };

        for (status, extra_headers, token, expected) in [
            (
                "401 Unauthorized",
                "X-Error-Code: GatedRepo\r\n",
                None,
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::SignIn,
                },
            ),
            (
                "401 Unauthorized",
                "",
                None,
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::SignIn,
                },
            ),
            (
                "403 Forbidden",
                "X-Error-Code: GatedRepo\r\n",
                Some("hf_test"),
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::AcceptTerms,
                },
            ),
            (
                "403 Forbidden",
                "X-Error-Code: GatedRepo\r\n",
                None,
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::SignIn,
                },
            ),
            (
                "403 Forbidden",
                "x-error-message: This model is not available in your region.\r\n",
                None,
                DownloadFailure::SourceAccessRefused {
                    message: "This model is not available in your region.".to_owned(),
                },
            ),
            (
                "403 Forbidden",
                "x-error-message: This model is not available in your region.\r\n",
                Some("hf_test"),
                DownloadFailure::SourceAccessRefused {
                    message: "This model is not available in your region.".to_owned(),
                },
            ),
            (
                "403 Forbidden",
                "",
                None,
                DownloadFailure::SourceAccessRefused {
                    message: "Hugging Face refused access to this model (HTTP 403).".to_owned(),
                },
            ),
            (
                "403 Forbidden",
                "",
                Some("hf_test"),
                DownloadFailure::SourceAccessRefused {
                    message: "Hugging Face refused access to this model (HTTP 403).".to_owned(),
                },
            ),
            (
                "404 Not Found",
                "",
                Some("hf_test"),
                DownloadFailure::SourceUnavailable,
            ),
        ] {
            let (endpoint, server) = spawn_fixed_response(status, extra_headers).await;
            let anonymous = hf_hub::HFClient::builder()
                .endpoint(endpoint.clone())
                .build()
                .expect("anonymous client");
            let credential = token.map(|value| HubCredential {
                client: hf_hub::HFClient::builder()
                    .endpoint(endpoint.clone())
                    .token(value.to_owned())
                    .build()
                    .expect("token client"),
                token: value.to_owned(),
            });

            // 1. Metadata path (`hub_api_metadata`)
            let metadata_error = resolve_with_credential_fallback(
                credential.clone(),
                &anonymous,
                |client, tok| async move {
                    hub_api_metadata(&client, tok.as_deref(), "meta-models/Muse-Glimmer", "main")
                        .await
                },
            )
            .await
            .expect_err("metadata refusal");
            assert_eq!(
                metadata_error.to_failure(),
                Some(expected.clone()),
                "metadata {status} {extra_headers:?} token={token:?}"
            );

            // 2. File metadata path (`hf_hub::HFRepository::get_file_metadata` -> `map_hf_error`)
            let file_error = resolve_with_credential_fallback(
                credential,
                &anonymous,
                |client, _tok| {
                    let api = &api_model;
                    let rev = &commit;
                    async move {
                        let repo = client.model("meta-models", "Muse-Glimmer");
                        resolve_remote_metadata(&repo, api, rev, Path::new("model.gguf")).await
                    }
                },
            )
            .await
            .expect_err("file metadata refusal");
            assert_eq!(
                file_error.to_failure(),
                Some(expected),
                "file metadata {status} {extra_headers:?} token={token:?}"
            );

            server.abort();
        }
    }

    #[tokio::test]
    async fn download_slot_wait_returns_cancelled_immediately_when_cancelled() {
        let slots = Arc::new(tokio::sync::Semaphore::new(0));
        let control = Arc::new(TransferControl::new(SOURCE_STALL_TIMEOUT));
        let cancel_control = Arc::clone(&control);
        let cancel_task = tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel_control.cancel();
        });
        let result = acquire_download_slot(&slots, &control).await;
        cancel_task.await.expect("cancel task");
        let error = result.expect_err("slot wait must abort on cancellation");
        assert!(matches!(error.kind, DownloadErrorKind::Cancelled));
    }

    fn exact_package_for(
        repository: &str,
        id: &str,
        path: &str,
        contents: &[u8],
    ) -> ModelPackage {
        let mut package = exact_package(path, contents);
        package.id = ModelPackageId(id.to_owned());
        package.source = ModelPackageSource::HuggingFace {
            repository: repository.to_owned(),
            revision: "a".repeat(40),
        };
        package
    }

    async fn spawn_repo_routing_stalled_hub(
        repo_a: &'static str,
        repo_b: &'static str,
    ) -> (
        String,
        Arc<tokio::sync::Notify>,
        Arc<tokio::sync::Notify>,
        Arc<tokio::sync::Notify>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock hub");
        let addr = listener.local_addr().expect("mock hub addr");
        let repo_a_reached = Arc::new(tokio::sync::Notify::new());
        let repo_b_reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());

        let a_notify = Arc::clone(&repo_a_reached);
        let b_notify = Arc::clone(&repo_b_reached);
        let server_release = Arc::clone(&release);
        let handle = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let a = Arc::clone(&a_notify);
                let b = Arc::clone(&b_notify);
                let rel = Arc::clone(&server_release);
                tokio::spawn(async move {
                    let mut buf = [0_u8; 2048];
                    if let Ok(n) = socket.read(&mut buf).await {
                        let req = String::from_utf8_lossy(&buf[..n]);
                        if req.contains(repo_a) {
                            a.notify_waiters();
                        } else if req.contains(repo_b) {
                            b.notify_waiters();
                        }
                    }
                    rel.notified().await;
                });
            }
        });
        (
            format!("http://{addr}"),
            repo_a_reached,
            repo_b_reached,
            release,
            handle,
        )
    }

    #[tokio::test]
    async fn same_repo_concurrent_downloads_never_starve_unrelated_repo() {
        let (endpoint, repo_a_reached, repo_b_reached, release, server) =
            spawn_repo_routing_stalled_hub("owner/repo-a", "owner/repo-b").await;

        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("config");
        config.max_concurrent_downloads = 2;
        config.hub_endpoint = Some(endpoint);
        let manager = ManagedModelStore::open_unbounded(config)
            .await
            .expect("store");

        let pkg_a1 = exact_package_for("owner/repo-a", "pkg_a1", "a1.gguf", b"weights-a1");
        let pkg_a2 = exact_package_for("owner/repo-a", "pkg_a2", "a2.gguf", b"weights-a2");
        let pkg_b = exact_package_for("owner/repo-b", "pkg_b", "b.gguf", b"weights-b");

        let _s1 = manager
            .start_target_downloads(vec![pkg_a1])
            .await
            .expect("start dl1");
        tokio::time::timeout(Duration::from_secs(5), repo_a_reached.notified())
            .await
            .expect("dl1 reached hub");

        // DL2 targets the same repo as DL1; it must queue on repo_gate without taking the 2nd slot.
        let _s2 = manager
            .start_target_downloads(vec![pkg_a2])
            .await
            .expect("start dl2");
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(
            manager.download_slots.available_permits(),
            1,
            "queued same-repo DL2 must not consume a global download slot"
        );

        // DL3 targets an unrelated repo and must reach the hub immediately using the remaining slot.
        let _s3 = manager
            .start_target_downloads(vec![pkg_b])
            .await
            .expect("start dl3");
        tokio::time::timeout(Duration::from_secs(2), repo_b_reached.notified())
            .await
            .expect("dl3 must not be starved by same-repo dl1 + dl2");

        manager.cancel_all_downloads_and_wait().await;
        release.notify_waiters();
        server.abort();
    }

    #[tokio::test]
    async fn cancelling_queued_same_repo_download_completes_immediately_and_releases_resources() {
        let (endpoint, repo_a_reached, _repo_b_reached, release, server) =
            spawn_repo_routing_stalled_hub("owner/repo-a", "owner/repo-b").await;

        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("config");
        config.max_concurrent_downloads = 2;
        config.hub_endpoint = Some(endpoint);
        let manager = ManagedModelStore::open_unbounded(config)
            .await
            .expect("store");

        let pkg_a1 = exact_package_for("owner/repo-a", "pkg_a1", "a1.gguf", &[1_u8; 100]);
        let pkg_a2 = exact_package_for("owner/repo-a", "pkg_a2", "a2.gguf", &[2_u8; 250]);
        let key_a1 = package_download_key(&pkg_a1);
        let key_a2 = package_download_key(&pkg_a2);

        let _s1 = manager
            .start_target_downloads(vec![pkg_a1])
            .await
            .expect("start dl1");
        tokio::time::timeout(Duration::from_secs(5), repo_a_reached.notified())
            .await
            .expect("dl1 reached hub");
        let committed_after_dl1 = manager.volume.ledger().committed;
        assert_eq!(committed_after_dl1, 100);

        let mut s2 = manager
            .start_target_downloads(vec![pkg_a2.clone()])
            .await
            .expect("start dl2")
            .pop()
            .expect("dl2 stream");
        let dl2_op = Arc::clone(
            manager
                .operations
                .lock()
                .await
                .get(&key_a2)
                .expect("dl2 operation registered"),
        );
        assert_eq!(manager.volume.ledger().committed, 350);
        tokio::time::sleep(Duration::from_millis(30)).await;

        let started = Instant::now();
        manager
            .cancel_package_download(&pkg_a2, false)
            .await
            .expect("cancel dl2");
        tokio::time::timeout(Duration::from_millis(100), async {
            while let Some(event) = s2.next().await {
                if matches!(event, ModelDownloadEvent::Cancelled { .. }) {
                    break;
                }
            }
            dl2_op.wait_finished().await;
        })
        .await
        .expect("cancelling queued DL2 must complete within 100ms");
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "queued DL2 cancellation took {:?}",
            started.elapsed()
        );

        assert!(
            manager.operations.lock().await.get(&key_a2).is_none(),
            "cancelled DL2 must be removed from operations"
        );
        assert_eq!(
            manager.volume.ledger().committed,
            committed_after_dl1,
            "cancelled DL2 must release its VolumeWrites committed bytes"
        );
        assert!(
            manager
                .operations
                .lock()
                .await
                .get(&key_a1)
                .is_some_and(|op| !op.is_cancelled()),
            "DL1 must continue running unaffected"
        );

        manager.cancel_all_downloads_and_wait().await;
        release.notify_waiters();
        server.abort();
    }

    #[tokio::test]
    async fn cross_process_repository_lock_contention_drops_slot_and_honours_cancellation() {
        let (endpoint, _repo_a_reached, repo_b_reached, release, server) =
            spawn_repo_routing_stalled_hub("owner/repo-a", "owner/repo-b").await;

        let directory = tempfile::tempdir().expect("tempdir");
        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("config");
        config.max_concurrent_downloads = 1;
        config.hub_endpoint = Some(endpoint);
        let manager = ManagedModelStore::open_unbounded(config)
            .await
            .expect("store");

        // Simulate an external process holding the repository flock on owner/repo-a.
        let external_lock = crate::store_fs::model_store(&manager.config.root)
            .expect("store")
            .lock_owned(&repository_record("owner/repo-a"))
            .expect("external flock");

        let pkg_a = exact_package_for("owner/repo-a", "pkg_a", "a.gguf", &[3_u8; 128]);
        let pkg_b = exact_package_for("owner/repo-b", "pkg_b", "b.gguf", &[4_u8; 64]);
        let key_a = package_download_key(&pkg_a);

        let mut s_a = manager
            .start_target_downloads(vec![pkg_a.clone()])
            .await
            .expect("start dl_a")
            .pop()
            .expect("dl_a stream");
        let dl_a_op = Arc::clone(
            manager
                .operations
                .lock()
                .await
                .get(&key_a)
                .expect("dl_a registered"),
        );

        // Give DL_a a moment to hit try_lock_repository -> None, drop its sole slot, and back off.
        tokio::time::sleep(Duration::from_millis(20)).await;

        // With only 1 global download slot, unrelated DL_b must still reach the hub while DL_a
        // backs off on cross-process flock contention.
        let _s_b = manager
            .start_target_downloads(vec![pkg_b])
            .await
            .expect("start dl_b");
        tokio::time::timeout(Duration::from_secs(2), repo_b_reached.notified())
            .await
            .expect("dl_b must acquire the sole slot while dl_a backs off on external flock");

        // Cancelling DL_a while external_lock is STILL held must wake immediately out of backoff.
        let started = Instant::now();
        manager
            .cancel_package_download(&pkg_a, false)
            .await
            .expect("cancel dl_a");
        tokio::time::timeout(Duration::from_millis(100), async {
            while let Some(event) = s_a.next().await {
                if matches!(event, ModelDownloadEvent::Cancelled { .. }) {
                    break;
                }
            }
            dl_a_op.wait_finished().await;
        })
        .await
        .expect("dl_a cancellation must not block on external flock");
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "dl_a cancellation took {:?}",
            started.elapsed()
        );
        assert!(
            manager.operations.lock().await.get(&key_a).is_none(),
            "cancelled dl_a must be removed from operations"
        );
        assert_eq!(
            manager.volume.ledger().committed,
            64,
            "dl_a committed bytes must be released while dl_b remains active"
        );

        drop(external_lock);
        manager.cancel_all_downloads_and_wait().await;
        release.notify_waiters();
        server.abort();
    }

    #[tokio::test]
    async fn recover_partial_quarantines_foreign_directory_and_broken_checkpoint_symlink() {
        let temp = tempfile::tempdir().expect("tempdir");
        let blobs = temp.path().join("blobs");
        std::fs::create_dir_all(&blobs).expect("blobs dir");
        let component = model_component(b"hello world");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));

        // Foreign directory at paths.partial with no checkpoint present.
        std::fs::create_dir_all(&paths.partial).expect("foreign partial dir");
        let recovered = recover_partial(&paths, &component)
            .await
            .expect("recover_partial must quarantine foreign directory");
        assert_eq!(recovered.bytes, 0);
        assert!(
            std::fs::symlink_metadata(&paths.partial).is_err(),
            "foreign directory at partial path must be quarantined"
        );

        // Broken symlink at paths.checkpoint with no partial present.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(temp.path().join("does-not-exist"), &paths.checkpoint)
                .expect("broken checkpoint symlink");
            assert!(
                !paths.checkpoint.exists(),
                "precondition: Path::exists is false for broken symlink"
            );
            assert!(
                std::fs::symlink_metadata(&paths.checkpoint).is_ok(),
                "precondition: symlink_metadata sees broken symlink"
            );
            let recovered = recover_partial(&paths, &component)
                .await
                .expect("recover_partial must quarantine broken checkpoint symlink");
            assert_eq!(recovered.bytes, 0);
            assert!(
                std::fs::symlink_metadata(&paths.checkpoint).is_err(),
                "broken symlink at checkpoint path must be quarantined"
            );
        }
    }

    #[tokio::test]
    async fn persist_integrity_checkpoint_best_effort_skips_on_cancel_and_absorbs_checkpoint_io_error()
    {
        let temp = tempfile::tempdir().expect("tempdir");
        let missing_dir = temp.path().join("nonexistent-dir");
        let component = model_component(b"checkpoint-payload");
        let paths = DownloadComponentPaths::new(&missing_dir, &blob_key(&component.content));
        let mut integrity = DownloadIntegrity::empty(&component);
        integrity.update(b"check").expect("update integrity");

        // On Cancelled: must skip without touching disk or updating checkpointed_bytes.
        let cancelled = cancelled_error();
        persist_integrity_checkpoint_best_effort(&paths, &component, &mut integrity, None, &cancelled)
            .await;
        assert_eq!(integrity.checkpointed_bytes, 0);

        // On InsufficientDiskSpace (where checkpoint persistence fails because missing_dir doesn't
        // exist): must absorb the checkpoint I/O error instead of propagating it.
        let out_of_space = DownloadError {
            kind: DownloadErrorKind::InsufficientDiskSpace {
                required_bytes: 100,
                available_bytes: 0,
            },
            message: "disk full".to_owned(),
            retryable: false,
            resumable: true,
        };
        persist_integrity_checkpoint_best_effort(
            &paths,
            &component,
            &mut integrity,
            None,
            &out_of_space,
        )
        .await;
        assert_eq!(integrity.checkpointed_bytes, 0);
    }

    #[test]
    fn progress_totals_saturates_large_component_sizes() {
        let mut first = model_component(b"a");
        first.size_bytes = u64::MAX - 5;
        let mut second = model_component(b"b");
        second.size_bytes = 100;
        let components = vec![first, second];
        let content = content_id(&components);
        let id = inventory_entry_id("magnitude-cache", Path::new("huge"), &content);
        let model = InventoryModel {
            id,
            content_id: content,
            created: 0,
            name: "huge".to_owned(),
            supported_parameters: Vec::new(),
            availability: ModelAvailability::Available { ready_at: 0 },
            source: ModelSource::HuggingFace {
                repository: "owner/repo".to_owned(),
                requested_revision: "main".to_owned(),
                commit: "abc".to_owned(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                components,
                total_bytes: u64::MAX,
                integrity: Integrity::Unverified {
                    reason: "test".to_owned(),
                },
            },
            properties: InventoryProperties::Pending,
            operations: Vec::new(),
            updated_at: 0,
        };
        let event = ModelDownloadEvent::Ready {
            operation_id: "op".to_owned(),
            model: Box::new(model),
        };
        assert_eq!(progress_totals(&event), (u64::MAX, u64::MAX));
    }

    #[tokio::test]
    async fn proxy_407_tunnel_error_fails_fast_without_retrying() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
        let addr = listener.local_addr().expect("proxy addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let server_hits = Arc::clone(&hits);
        let server = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                server_hits.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0_u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"test\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            }
        });

        let proxy_url = format!("http://{addr}");
        let http = reqwest::Client::builder()
            .proxy(reqwest::Proxy::all(&proxy_url).expect("proxy config"))
            .build()
            .expect("reqwest client");

        // HTTPS CONNECT tunnel rejected with 407 -> non-retryable ProxyAuthenticationRequired.
        let reqwest_err = http
            .get("https://huggingface.co/api/models/owner/repo/revision/main")
            .send()
            .await
            .expect_err("expected 407 tunnel error");
        let mapped = reqwest_download_error(reqwest_err);
        assert!(matches!(
            mapped.kind,
            DownloadErrorKind::ProxyAuthenticationRequired
        ));
        assert!(!mapped.retryable());
        assert!(!mapped.resumable());
        assert_eq!(
            mapped.to_failure(),
            Some(DownloadFailure::ProxyAuthenticationRequired)
        );
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Plain HTTP 407 status response -> non-retryable ProxyAuthenticationRequired.
        let plain_client = hf_hub::HFClient::builder()
            .endpoint(format!("http://{addr}"))
            .build()
            .expect("hf client");
        let control = TransferControl::new(Duration::from_secs(5));
        let plain_err = resolve_package(
            &plain_client,
            None,
            "owner",
            "repo",
            "owner/repo",
            "main",
            &[],
            &control,
        )
        .await
        .expect_err("expected 407 response error");
        assert!(matches!(
            plain_err.kind,
            DownloadErrorKind::ProxyAuthenticationRequired
        ));
        assert!(!plain_err.retryable());
        assert_eq!(
            plain_err.to_failure(),
            Some(DownloadFailure::ProxyAuthenticationRequired)
        );
        // Must have been attempted once (not retried 5 times): 1 HTTPS + 1 plain HTTP = 2 total hits.
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        server.abort();
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn download_write_copy_and_verify_bypass_macos_ubc() {
        let directory = tempfile::tempdir().expect("tempdir");
        let payload = vec![0x3Cu8; 4 * 1024 * 1024];
        let component = model_component(&payload);
        let partial = directory.path().join("written.incomplete");
        {
            let file = tokio::fs::File::from_std(open_partial(&partial).expect("open partial"));
            let mut writer = tokio::io::BufWriter::with_capacity(DOWNLOAD_WRITE_BUFFER_BYTES, file);
            for chunk in payload.chunks(32 * 1024) {
                writer.write_all(chunk).await.expect("write chunk");
            }
            writer.flush().await.expect("flush partial");
            writer.get_mut().sync_data().await.expect("sync partial");
        }
        let (cached_written, total_pages) =
            seismic_io::cached_pages(&partial, 0, payload.len() as u64).expect("mincore partial");
        assert!(total_pages > 0);
        assert_eq!(
            cached_written, 0,
            "open_partial writes must bypass macOS UBC ({cached_written}/{total_pages} cached)"
        );

        let control = TransferControl::new(Duration::from_secs(5));
        let verified = verified_integrity(&partial, &component, &mut |_, _| {}, &control)
            .await
            .expect("verify partial");
        assert_eq!(verified.bytes, payload.len() as u64);
        let (cached_verified, _) =
            seismic_io::cached_pages(&partial, 0, payload.len() as u64).expect("mincore verified");
        assert_eq!(
            cached_verified, 0,
            "verified_integrity reads must bypass macOS UBC ({cached_verified}/{total_pages} cached)"
        );

        let copied = directory.path().join("copied.incomplete");
        let writes = DownloadWrites::unbounded();
        let copy_integrity = streamed_copy(
            &partial,
            &copied,
            &component,
            &mut |_, _| {},
            &control,
            &writes,
        )
        .await
        .expect("streamed copy");
        assert_eq!(copy_integrity.bytes, payload.len() as u64);
        let (cached_src, _) =
            seismic_io::cached_pages(&partial, 0, payload.len() as u64).expect("mincore copy src");
        let (cached_dst, _) =
            seismic_io::cached_pages(&copied, 0, payload.len() as u64).expect("mincore copy dst");
        assert_eq!(cached_src, 0, "streamed_copy input must bypass macOS UBC");
        assert_eq!(cached_dst, 0, "streamed_copy output must bypass macOS UBC");
    }
}

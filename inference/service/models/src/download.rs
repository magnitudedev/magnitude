use std::collections::VecDeque;
use std::fs::File;
use std::ops::Range;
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
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, RANGE, RETRY_AFTER};
use seismic_io::Privacy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha2_state::digest::common::hazmat::{SerializableState, SerializedState};
use sha2_state::{Digest as StateDigest, Sha256 as StatefulSha256};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::watch;

use crate::hugging_face::{
    HubCredential, PROXY_AUTH_REQUIRED_MESSAGE, error_chain, is_proxy_auth_error,
    is_proxy_auth_reqwest_error, require_requested_revision, revision_metadata_url,
};
use crate::identity::{content_id, inventory_entry_id};
use crate::inventory::{DownloadSpace, ManagedModelStore, build_model, hf_repo_dir, now};
use crate::store_fs::{ensure_owned_directory as ensure_store_directory, lock_repository};
use crate::validation::ValidatedDownloadPackage;

const MAX_ATTEMPTS: usize = 5;
const INTEGRITY_CHECKPOINT_INTERVAL: u64 = 256 * 1024 * 1024;
const MAX_INTEGRITY_RECORD_BYTES: u64 = 64 * 1024;
/// Default byte range size for parallel chunked downloads of large components.
const PARALLEL_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum concurrent HTTP/1.1 range streams per component download.
const MAX_PARALLEL_STREAMS: usize = 12;
/// Per-worker write coalescing buffer flushed via positional writes (`pwrite` / `seek_write`).
const CHUNK_WRITE_BUFFER_BYTES: usize = 1024 * 1024;
/// Upper bound on server-supplied `Retry-After` delays.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
/// Default base delay for exponential retry backoff.
const RETRY_BASE_DELAY: Duration = Duration::from_secs(1);
/// Longest a source request may go without delivering bytes before the attempt is abandoned as a
/// retryable network interruption.
const SOURCE_STALL_TIMEOUT: Duration = Duration::from_secs(30);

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
#[derive(Clone)]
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

    async fn source_wait_or_abort<T>(
        &self,
        abort: &mut watch::Receiver<bool>,
        future: impl Future<Output = T>,
    ) -> Result<T, DownloadError> {
        if *abort.borrow() {
            return Err(cancelled_error());
        }
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            _ = abort.wait_for(|aborted| *aborted) => Err(cancelled_error()),
            result = tokio::time::timeout(self.stall_timeout, future) => {
                result.map_err(|_| source_stalled(self.stall_timeout))
            }
        }
    }

    async fn backoff_or_abort(
        &self,
        abort: &mut watch::Receiver<bool>,
        delay: Duration,
    ) -> Result<(), DownloadError> {
        if *abort.borrow() {
            return Err(cancelled_error());
        }
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            _ = abort.wait_for(|aborted| *aborted) => Err(cancelled_error()),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    chunks: Option<ChunkCheckpoint>,
}

/// Durable chunk-completion bitmap for a parallel range download whose partial file is sized to
/// `expected_size`. Every set bit corresponds to a chunk whose bytes were synced to disk before
/// this record was published.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChunkCheckpoint {
    chunk_size: u64,
    /// Lowercase hex-encoded LSB-first bitset of durably written chunks.
    completed_bitmap: String,
}

#[derive(Clone, Debug)]
struct ChunkedDownloadState {
    total_size: u64,
    chunk_size: u64,
    chunk_count: usize,
    completed: Vec<u8>,
    completed_bytes: u64,
    checkpointed_bytes: u64,
}

enum PartialState {
    /// Sequential prefix `[0..integrity.bytes)` with an incremental SHA-256 state.
    Sequential(DownloadIntegrity),
    /// Pre-sized file of length `expected_size` with a durable chunk-completion bitmap.
    Chunked(ChunkedDownloadState),
}

impl ChunkedDownloadState {
    fn new(total_size: u64, chunk_size: u64) -> Option<Self> {
        if chunk_size == 0 || total_size <= chunk_size {
            return None;
        }
        let chunk_count = usize::try_from(total_size.div_ceil(chunk_size)).ok()?;
        Some(Self {
            total_size,
            chunk_size,
            chunk_count,
            completed: vec![0_u8; chunk_count.div_ceil(8)],
            completed_bytes: 0,
            checkpointed_bytes: 0,
        })
    }

    fn restore(
        total_size: u64,
        checkpoint: &ChunkCheckpoint,
        recorded_completed_bytes: u64,
    ) -> Option<Self> {
        if checkpoint.chunk_size == 0 || total_size <= checkpoint.chunk_size {
            return None;
        }
        let chunk_count = usize::try_from(total_size.div_ceil(checkpoint.chunk_size)).ok()?;
        let expected_bitmap_bytes = chunk_count.div_ceil(8);
        let completed = decode_hex_exact(&checkpoint.completed_bitmap, expected_bitmap_bytes)?;
        let trailing_bits = chunk_count % 8;
        if trailing_bits != 0 {
            let last = *completed.last()?;
            if (last >> trailing_bits) != 0 {
                return None;
            }
        }
        let mut state = Self {
            total_size,
            chunk_size: checkpoint.chunk_size,
            chunk_count,
            completed,
            completed_bytes: 0,
            checkpointed_bytes: 0,
        };
        let mut summed = 0_u64;
        for index in 0..chunk_count {
            if state.is_complete(index) {
                let range = state.chunk_range(index);
                summed = summed.checked_add(range.end - range.start)?;
            }
        }
        if summed != recorded_completed_bytes {
            return None;
        }
        state.completed_bytes = summed;
        state.checkpointed_bytes = summed;
        Some(state)
    }

    fn chunk_range(&self, index: usize) -> Range<u64> {
        debug_assert!(index < self.chunk_count);
        let start = (index as u64) * self.chunk_size;
        let end = start.saturating_add(self.chunk_size).min(self.total_size);
        start..end
    }

    fn is_complete(&self, index: usize) -> bool {
        (self.completed[index / 8] & (1_u8 << (index % 8))) != 0
    }

    fn mark_complete(&mut self, index: usize) {
        if !self.is_complete(index) {
            self.completed[index / 8] |= 1_u8 << (index % 8);
            let range = self.chunk_range(index);
            self.completed_bytes += range.end - range.start;
        }
    }

    fn missing_chunks(&self) -> Vec<usize> {
        (0..self.chunk_count)
            .filter(|&index| !self.is_complete(index))
            .collect()
    }

    fn is_all_complete(&self) -> bool {
        self.completed_bytes == self.total_size
    }

    fn needs_checkpoint(&self, interval: u64) -> bool {
        self.completed_bytes.saturating_sub(self.checkpointed_bytes) >= interval
    }

    fn mark_checkpointed(&mut self) {
        self.checkpointed_bytes = self.completed_bytes;
    }

    fn record(&self, component: &ModelComponent) -> DownloadIntegrityRecord {
        DownloadIntegrityRecord {
            content: component.content.clone(),
            expected_size: component.size_bytes,
            completed_bytes: self.completed_bytes,
            sha256_state: None,
            chunks: Some(ChunkCheckpoint {
                chunk_size: self.chunk_size,
                completed_bitmap: encode_hex(&self.completed),
            }),
        }
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_exact(encoded: &str, expected_len: usize) -> Option<Vec<u8>> {
    let raw = encoded.as_bytes();
    if raw.len() != expected_len.checked_mul(2)? {
        return None;
    }
    let nibble = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    };
    let mut out = Vec::with_capacity(expected_len);
    for pair in raw.chunks_exact(2) {
        out.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
    }
    Some(out)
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
        if self.chunks.is_some() {
            return None;
        }
        match self.restore_partial(content, expected_size)? {
            PartialState::Sequential(integrity) => Some(integrity),
            PartialState::Chunked(_) => None,
        }
    }

    fn restore_partial(
        self,
        content: &ContentIdentity,
        expected_size: u64,
    ) -> Option<PartialState> {
        if &self.content != content
            || self.expected_size != expected_size
            || self.completed_bytes > expected_size
        {
            return None;
        }
        if let Some(chunk_checkpoint) = self.chunks {
            if self.sha256_state.is_some() {
                return None;
            }
            let state = ChunkedDownloadState::restore(
                expected_size,
                &chunk_checkpoint,
                self.completed_bytes,
            )?;
            return Some(PartialState::Chunked(state));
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
        Some(PartialState::Sequential(DownloadIntegrity {
            digest,
            bytes: self.completed_bytes,
            checkpointed_bytes: self.completed_bytes,
        }))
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
            chunks: None,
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
    SourceAccessDenied {
        credentialed: bool,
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
    /// Records that the request the Hub refused with 403 presented the configured token.
    fn presented_credential(mut self, credentialed: bool) -> Self {
        if let DownloadErrorKind::SourceAccessDenied { credentialed: denied } = &mut self.kind {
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
            | DownloadErrorKind::SourceAccessDenied {
                credentialed: false,
            } => DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::SignIn,
            },
            DownloadErrorKind::SourceAccessDenied { credentialed: true } => {
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::AcceptTerms,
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
    /// Acquires a concurrency slot before locking the repository so queued downloads never hold
    /// `repository_lock` while waiting for a slot, and cancellation while queued settles
    /// immediately without blocking on active transfers.
    async fn run_download_locked(
        &self,
        operation_id: &str,
        package: ValidatedDownloadPackage,
        operation: &DownloadOperation,
        admitted_space: SpaceAdmission,
    ) -> Result<(), DownloadError> {
        operation.ensure_active()?;
        let _slot = acquire_download_slot(&self.download_slots, &operation.control).await?;
        let (repository, _) = package.repository_revision();
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(repository));
        let repository_lock = lock_repository(&self.config.root, repository)
            .await
            .map_err(inventory_download_error)?;
        let components = package.components().to_vec();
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
        let control = &operation.control;
        let ((repo, commit, token), credentialed) = resolve_with_credential_fallback(
            self.hub_credential(),
            &self.client,
            |client, token| async move {
                let (repo, commit) = resolve_package(
                    &client,
                    token.as_deref(),
                    owner,
                    name,
                    repository,
                    revision,
                    required,
                    control,
                )
                .await?;
                Ok((repo, commit, token))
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
        let writes = Arc::new(match admitted_space {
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
        });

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
        let remote = RemoteComponentSource::new(
            build_download_http_client(TransferTuning::DEFAULT.max_concurrency)?,
            repo.client().endpoint().to_owned(),
            repo.repo_path(),
            commit.clone(),
            token,
            TransferTuning::DEFAULT,
        );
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
                &remote,
                &self.config.root,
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
                commit,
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
            .complete_and_publish_model(model)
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
            for component in components {
                publish_snapshot_link(repo_root, snapshot, component).await?;
            }
            return sync_directory(snapshot).await;
        }
        Ok(_) => quarantine(snapshot).await?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(download_io(error)),
    }

    // Staged beside the snapshot under a name of its own (`seismic_io::Store::stage`) and
    // published whole: a reader finds the snapshot whole or absent, and a stage a dead writer
    // left is the store's sweep's. Every writer of this repository's snapshots holds its record's
    // lock (`store_fs::repository_record`), a download and a removal alike.
    let staged = crate::store_fs::stage(snapshot).map_err(download_io)?;
    for component in components {
        publish_snapshot_link(repo_root, staged.path(), component).await?;
    }
    magnitude_service_utils::blocking::run(move || staged.publish().map_err(std::io::Error::other))
        .await
        .map_err(download_io)?;
    sync_parent(snapshot).await
}

async fn ensure_owned_directory(path: &Path) -> Result<(), DownloadError> {
    ensure_store_directory(path)
        .await
        .map_err(inventory_download_error)
}

/// Chunking and concurrency settings for a component download.
#[derive(Clone, Copy, Debug)]
struct TransferTuning {
    chunk_size: u64,
    max_concurrency: usize,
    checkpoint_interval: u64,
    retry_base_delay: Duration,
}

impl TransferTuning {
    const DEFAULT: Self = Self {
        chunk_size: PARALLEL_CHUNK_BYTES,
        max_concurrency: MAX_PARALLEL_STREAMS,
        checkpoint_interval: INTEGRITY_CHECKPOINT_INTERVAL,
        retry_base_delay: RETRY_BASE_DELAY,
    };

    fn backoff(&self, attempt: usize, retry_after: Option<Duration>) -> Duration {
        retry_after.unwrap_or_else(|| {
            let factor = 1_u32 << attempt.min(4);
            self.retry_base_delay.saturating_mul(factor)
        })
    }
}

/// Shared HTTP transport, Hub coordinates, and transfer tuning for downloading components of one
/// resolved revision.
#[derive(Clone)]
struct RemoteComponentSource {
    http: reqwest::Client,
    endpoint: String,
    repository: String,
    commit: String,
    token: Option<String>,
    tuning: TransferTuning,
}

impl RemoteComponentSource {
    fn new(
        http: reqwest::Client,
        endpoint: String,
        repository: String,
        commit: String,
        token: Option<String>,
        tuning: TransferTuning,
    ) -> Self {
        Self {
            http,
            endpoint,
            repository,
            commit,
            token,
            tuning,
        }
    }

    #[cfg(test)]
    fn with_tuning(mut self, tuning: TransferTuning) -> Self {
        self.tuning = tuning;
        self
    }

    fn component_url(&self, path: &Path) -> Result<reqwest::Url, DownloadError> {
        crate::preview::resolve_url(&self.endpoint, &self.repository, &self.commit, path).map_err(
            |error| DownloadError {
                kind: DownloadErrorKind::InvalidRequest,
                message: error.to_string(),
                retryable: false,
                resumable: false,
            },
        )
    }
}

/// Builds the streaming HTTP/1.1 client for bulk model downloads.
///
/// Using HTTP/1.1 guarantees each concurrent range worker uses its own TCP connection instead of
/// multiplexing over a single HTTP/2 connection, while `pool_max_idle_per_host` reuses established
/// keep-alive TLS sockets across sequential chunks and shards. No total request timeout is set;
/// stall detection is enforced per read through [`TransferControl`].
fn build_download_http_client(max_concurrency: usize) -> Result<reqwest::Client, DownloadError> {
    crate::http_tls::with_extra_ca_certificates(reqwest::Client::builder())
        .user_agent(format!(
            "magnitude-inference/{}",
            env!("CARGO_PKG_VERSION")
        ))
        .http1_only()
        .connect_timeout(crate::inventory::HUB_HTTP_CONNECT_TIMEOUT)
        .pool_max_idle_per_host(max_concurrency.max(1))
        .build()
        .map_err(download_io)
}

/// Shared file handle supporting concurrent positional writes to disjoint byte ranges.
#[derive(Clone)]
struct PositionalFile {
    #[cfg(unix)]
    file: Arc<File>,
    #[cfg(not(unix))]
    file: Arc<std::sync::Mutex<File>>,
}

impl PositionalFile {
    fn new(file: File) -> Self {
        Self {
            #[cfg(unix)]
            file: Arc::new(file),
            #[cfg(not(unix))]
            file: Arc::new(std::sync::Mutex::new(file)),
        }
    }

    async fn write_all_at(&self, offset: u64, data: Vec<u8>) -> Result<(), DownloadError> {
        let handle = self.clone();
        magnitude_service_utils::blocking::run(move || handle.write_all_at_sync(offset, &data))
            .await
    }

    fn write_all_at_sync(&self, offset: u64, data: &[u8]) -> Result<(), DownloadError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt as _;
            self.file.write_all_at(data, offset).map_err(download_io)
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt as _;
            let file = self
                .file
                .lock()
                .expect("positional file lock is never poisoned");
            let mut written = 0_usize;
            while written < data.len() {
                let count = file
                    .seek_write(&data[written..], offset + written as u64)
                    .map_err(download_io)?;
                if count == 0 {
                    return Err(download_io(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "failed to write whole chunk buffer",
                    )));
                }
                written += count;
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek as _, SeekFrom, Write as _};
            let mut file = self
                .file
                .lock()
                .expect("positional file lock is never poisoned");
            file.seek(SeekFrom::Start(offset)).map_err(download_io)?;
            file.write_all(data).map_err(download_io)
        }
    }

    async fn sync_data(&self) -> Result<(), DownloadError> {
        let handle = self.clone();
        magnitude_service_utils::blocking::run(move || {
            #[cfg(unix)]
            {
                handle.file.sync_data().map_err(download_io)
            }
            #[cfg(not(unix))]
            {
                handle
                    .file
                    .lock()
                    .expect("positional file lock is never poisoned")
                    .sync_data()
                    .map_err(download_io)
            }
        })
        .await
    }
}

/// Tracks the active resolved URL (typically a presigned CDN URL after Hub redirect) so parallel
/// chunk workers skip per-chunk redirects and refresh from `origin_url` if a presigned URL expires.
struct ResolvedSourceUrl {
    origin_url: reqwest::Url,
    token: Option<String>,
    current: tokio::sync::RwLock<(reqwest::Url, u64)>,
}

impl ResolvedSourceUrl {
    fn new(origin_url: reqwest::Url, resolved_url: reqwest::Url, token: Option<String>) -> Self {
        Self {
            origin_url,
            token,
            current: tokio::sync::RwLock::new((resolved_url, 1)),
        }
    }

    async fn snapshot(&self) -> (reqwest::Url, u64) {
        self.current.read().await.clone()
    }

    fn is_redirected(&self, url: &reqwest::Url) -> bool {
        url != &self.origin_url
    }

    fn token_for(&self, url: &reqwest::Url) -> Option<&str> {
        self.token
            .as_deref()
            .filter(|_| url.origin() == self.origin_url.origin())
    }

    async fn update_redirected(&self, expected_gen: u64, final_url: reqwest::Url) {
        let mut guard = self.current.write().await;
        if guard.1 == expected_gen && guard.0 != final_url {
            guard.0 = final_url;
        }
    }

    /// Resets the cached URL back to `origin_url` so the next attempt re-resolves a fresh CDN URL.
    async fn invalidate(&self, failed_gen: u64) {
        let mut guard = self.current.write().await;
        if guard.1 == failed_gen && guard.0 != self.origin_url {
            guard.0 = self.origin_url.clone();
            guard.1 = guard.1.saturating_add(1);
        }
    }
}

struct ChunkWorkerContext {
    http: reqwest::Client,
    url_state: ResolvedSourceUrl,
    file: PositionalFile,
    component_path: PathBuf,
    total_size: u64,
    control: TransferControl,
    writes: Arc<DownloadWrites>,
    progress_tx: tokio::sync::mpsc::UnboundedSender<u64>,
    tuning: TransferTuning,
}

struct InitialChunkProbe {
    origin_url: reqwest::Url,
    resolved_url: reqwest::Url,
    chunk_index: usize,
    response: reqwest::Response,
    fresh_partial: bool,
}

#[derive(Debug)]
struct ChunkTransferFailure {
    error: DownloadError,
    retry_after: Option<Duration>,
}

async fn download_component_with_retry(
    source: &RemoteComponentSource,
    root: &Path,
    component: &ModelComponent,
    local_source: Option<&LocalSource>,
    mut progress: impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &Arc<DownloadWrites>,
) -> Result<(), DownloadError> {
    let blobs = root
        .join("hub")
        .join(hf_repo_dir(&source.repository))
        .join("blobs");
    let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
    if recover_completed_blob(&paths, component).await? {
        progress(component.size_bytes, DownloadStage::Verifying);
        return Ok(());
    }
    if let Some(local) = local_source {
        match copy_local_component(local, component, &paths, &mut progress, control, writes).await {
            Ok(()) => return Ok(()),
            Err(error) if matches!(error.kind, DownloadErrorKind::Cancelled) => return Err(error),
            Err(error) => tracing::warn!(
                path = %component.path.display(),
                source = %local.path().display(),
                %error,
                "copying the component from this computer failed; downloading it instead"
            ),
        }
    }
    if control.is_cancelled() {
        return Err(cancelled_error());
    }
    match recover_partial_state(&paths, component).await? {
        PartialState::Chunked(chunked) => {
            if chunked.is_all_complete() {
                verify_and_publish_chunked(&paths, component, &mut progress, control).await
            } else {
                download_component_chunked_or_fallback(
                    source,
                    component,
                    &paths,
                    chunked,
                    false,
                    &mut progress,
                    control,
                    writes,
                )
                .await
            }
        }
        PartialState::Sequential(integrity) => {
            if integrity.bytes == 0
                && source.tuning.max_concurrency > 1
                && let Some(chunked) =
                    ChunkedDownloadState::new(component.size_bytes, source.tuning.chunk_size)
            {
                download_component_chunked_or_fallback(
                    source,
                    component,
                    &paths,
                    chunked,
                    true,
                    &mut progress,
                    control,
                    writes,
                )
                .await
            } else {
                download_component_sequential_with_retry(
                    source,
                    component,
                    &paths,
                    0,
                    &mut progress,
                    control,
                    writes,
                )
                .await
            }
        }
    }
}

async fn download_component_sequential_with_retry(
    source: &RemoteComponentSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    first_attempt: usize,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    for attempt in first_attempt..MAX_ATTEMPTS {
        // Each attempt resumes from the durable checkpoint: streamed bytes
        // past it may have been counted without reaching the file (a
        // buffered write fails later, e.g. on a full disk).
        let mut integrity = recover_partial(paths, component).await?;
        progress(integrity.bytes, DownloadStage::Downloading);
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        match download_component_once(
            source,
            component,
            paths,
            &mut integrity,
            progress,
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
                control.backoff(source.tuning.backoff(attempt, None)).await?;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("bounded retry loop returns on its final attempt")
}

/// Probes byte-range support using the first missing chunk request itself so zero round-trips are
/// wasted: a `206 Partial Content` response immediately enters the parallel chunked worker pool
/// with that response already streaming, while a `200 OK` response falls back cleanly to
/// single-stream sequential transfer using the same open HTTP response.
#[allow(clippy::too_many_arguments)]
async fn download_component_chunked_or_fallback(
    source: &RemoteComponentSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    mut state: ChunkedDownloadState,
    fresh_partial: bool,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &Arc<DownloadWrites>,
) -> Result<(), DownloadError> {
    progress(state.completed_bytes, DownloadStage::Downloading);
    let origin_url = source.component_url(&component.path)?;
    let missing = state.missing_chunks();
    let first_chunk = *missing
        .first()
        .expect("chunked download is only entered with at least one missing chunk");
    let first_range = state.chunk_range(first_chunk);

    enum ProbeOutcome {
        Parallel {
            response: reqwest::Response,
            resolved_url: reqwest::Url,
        },
        FullStream(reqwest::Response),
    }

    let mut outcome = None;
    for attempt in 0..MAX_ATTEMPTS {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let range_header = format!("bytes={}-{}", first_range.start, first_range.end - 1);
        let mut request = source
            .http
            .get(origin_url.clone())
            .header(RANGE, &range_header);
        if let Some(token) = source.token.as_deref() {
            request = request.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        let sent = control
            .source_wait(request.send())
            .await
            .and_then(|res| res.map_err(transfer_reqwest_error));
        let probe = match sent {
            Ok(response) => {
                let status = response.status();
                if status == StatusCode::PARTIAL_CONTENT {
                    match validate_partial_response(
                        &response,
                        &first_range,
                        component.size_bytes,
                        &component.path,
                    ) {
                        Ok(()) => {
                            let resolved_url = response.url().clone();
                            Ok(ProbeOutcome::Parallel {
                                response,
                                resolved_url,
                            })
                        }
                        Err(error) => Err(ChunkTransferFailure {
                            error,
                            retry_after: None,
                        }),
                    }
                } else if status == StatusCode::OK {
                    if response
                        .content_length()
                        .is_some_and(|len| len != component.size_bytes)
                    {
                        Err(ChunkTransferFailure {
                            error: DownloadError {
                                kind: DownloadErrorKind::Integrity,
                                message: format!(
                                    "unexpected Content-Length for {}",
                                    component.path.display()
                                ),
                                retryable: true,
                                resumable: true,
                            },
                            retry_after: None,
                        })
                    } else {
                        Ok(ProbeOutcome::FullStream(response))
                    }
                } else {
                    let retry_after = parse_retry_after(&response);
                    Err(ChunkTransferFailure {
                        error: http_response_error(
                            status,
                            &component.path,
                            source.token.is_some(),
                        ),
                        retry_after,
                    })
                }
            }
            Err(error) => Err(ChunkTransferFailure {
                error,
                retry_after: None,
            }),
        };
        match probe {
            Ok(resolved) => {
                outcome = Some(resolved);
                break;
            }
            Err(failure) if failure.error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                tracing::warn!(
                    path = %component.path.display(),
                    attempt = attempt + 1,
                    error = %failure.error,
                    "initial range request interrupted; retrying"
                );
                control
                    .backoff(source.tuning.backoff(attempt, failure.retry_after))
                    .await?;
            }
            Err(failure) => return Err(failure.error),
        }
    }

    match outcome.expect("probe loop either breaks with outcome or returns error") {
        ProbeOutcome::FullStream(response) => {
            if !fresh_partial {
                discard_component_files(paths).await?;
            }
            let mut integrity = DownloadIntegrity::empty(component);
            progress(0, DownloadStage::Downloading);
            match stream_sequential_response(
                response,
                component,
                paths,
                &mut integrity,
                progress,
                control,
                writes,
            )
            .await
            {
                Ok(()) => Ok(()),
                Err(error) if error.retryable() && MAX_ATTEMPTS > 1 => {
                    tracing::warn!(
                        path = %component.path.display(),
                        attempt = 1,
                        completed_bytes = integrity.checkpointed_bytes,
                        error = %error,
                        "single-stream fallback interrupted; retrying"
                    );
                    control.backoff(source.tuning.backoff(0, None)).await?;
                    download_component_sequential_with_retry(
                        source,
                        component,
                        paths,
                        1,
                        progress,
                        control,
                        writes,
                    )
                    .await
                }
                Err(error) => Err(error),
            }
        }
        ProbeOutcome::Parallel {
            response,
            resolved_url,
        } => {
            download_component_chunked(
                source,
                component,
                paths,
                &mut state,
                InitialChunkProbe {
                    origin_url,
                    resolved_url,
                    chunk_index: first_chunk,
                    response,
                    fresh_partial,
                },
                progress,
                writes,
                control,
            )
            .await?;
            verify_and_publish_chunked(paths, component, progress, control).await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_component_chunked(
    source: &RemoteComponentSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    state: &mut ChunkedDownloadState,
    initial: InitialChunkProbe,
    progress: &mut impl FnMut(u64, DownloadStage),
    writes: &Arc<DownloadWrites>,
    control: &TransferControl,
) -> Result<(), DownloadError> {
    let std_file = open_partial(&paths.partial)?;
    if initial.fresh_partial {
        std_file.set_len(component.size_bytes).map_err(download_io)?;
    }
    let file = PositionalFile::new(std_file);
    let (abort_tx, _) = watch::channel(false);
    let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel::<u64>();
    let ctx = Arc::new(ChunkWorkerContext {
        http: source.http.clone(),
        url_state: ResolvedSourceUrl::new(
            initial.origin_url,
            initial.resolved_url,
            source.token.clone(),
        ),
        file: file.clone(),
        component_path: component.path.clone(),
        total_size: component.size_bytes,
        control: control.clone(),
        writes: Arc::clone(writes),
        progress_tx,
        tuning: source.tuning,
    });

    let mut pending: VecDeque<usize> = state
        .missing_chunks()
        .into_iter()
        .filter(|&index| index != initial.chunk_index)
        .collect();
    let mut join_set: tokio::task::JoinSet<Result<usize, DownloadError>> =
        tokio::task::JoinSet::new();

    let spawn_worker = |join_set: &mut tokio::task::JoinSet<Result<usize, DownloadError>>,
                        chunk_index: usize,
                        chunk_range: Range<u64>,
                        initial_response: Option<reqwest::Response>| {
        let ctx = Arc::clone(&ctx);
        let abort_rx = abort_tx.subscribe();
        join_set.spawn(async move {
            download_chunk_with_retry(ctx, chunk_index, chunk_range, initial_response, abort_rx)
                .await?;
            Ok(chunk_index)
        });
    };

    let worker_limit = source.tuning.max_concurrency.max(1);
    spawn_worker(
        &mut join_set,
        initial.chunk_index,
        state.chunk_range(initial.chunk_index),
        Some(initial.response),
    );
    while join_set.len() < worker_limit
        && let Some(next_chunk) = pending.pop_front()
    {
        spawn_worker(&mut join_set, next_chunk, state.chunk_range(next_chunk), None);
    }

    let mut reported_bytes = state.completed_bytes;
    while !join_set.is_empty() {
        tokio::select! {
            biased;
            () = control.cancellation() => {
                abort_tx.send_replace(true);
                join_set.abort_all();
                while join_set.join_next().await.is_some() {}
                return Err(cancelled_error());
            }
            Some(delta) = progress_rx.recv() => {
                reported_bytes = reported_bytes.saturating_add(delta).min(component.size_bytes);
                progress(reported_bytes, DownloadStage::Downloading);
            }
            Some(joined) = join_set.join_next() => {
                match joined {
                    Ok(Ok(chunk_index)) => {
                        state.mark_complete(chunk_index);
                        while let Ok(delta) = progress_rx.try_recv() {
                            reported_bytes =
                                reported_bytes.saturating_add(delta).min(component.size_bytes);
                        }
                        reported_bytes = reported_bytes.max(state.completed_bytes);
                        progress(reported_bytes, DownloadStage::Downloading);
                        if state.needs_checkpoint(source.tuning.checkpoint_interval)
                            && let Err(error) =
                                persist_chunk_checkpoint(paths, component, state, &file).await
                        {
                            abort_tx.send_replace(true);
                            join_set.abort_all();
                            while join_set.join_next().await.is_some() {}
                            return Err(error);
                        }
                        if let Some(next_chunk) = pending.pop_front() {
                            spawn_worker(
                                &mut join_set,
                                next_chunk,
                                state.chunk_range(next_chunk),
                                None,
                            );
                        }
                    }
                    Ok(Err(error)) => {
                        abort_tx.send_replace(true);
                        join_set.abort_all();
                        while join_set.join_next().await.is_some() {}
                        persist_chunk_checkpoint_best_effort(
                            paths,
                            component,
                            state,
                            &file,
                            &error,
                        )
                        .await;
                        return Err(error);
                    }
                    Err(join_error) => {
                        abort_tx.send_replace(true);
                        join_set.abort_all();
                        while join_set.join_next().await.is_some() {}
                        let error = DownloadError {
                            kind: DownloadErrorKind::Internal,
                            message: format!("download worker failed: {join_error}"),
                            retryable: true,
                            resumable: true,
                        };
                        persist_chunk_checkpoint_best_effort(
                            paths,
                            component,
                            state,
                            &file,
                            &error,
                        )
                        .await;
                        return Err(error);
                    }
                }
            }
        }
    }

    while let Ok(delta) = progress_rx.try_recv() {
        reported_bytes = reported_bytes.saturating_add(delta).min(component.size_bytes);
    }
    debug_assert!(state.is_all_complete());
    progress(component.size_bytes, DownloadStage::Downloading);
    persist_chunk_checkpoint(paths, component, state, &file).await?;
    Ok(())
}

async fn download_chunk_with_retry(
    ctx: Arc<ChunkWorkerContext>,
    chunk_index: usize,
    range: Range<u64>,
    mut initial_response: Option<reqwest::Response>,
    mut abort_rx: watch::Receiver<bool>,
) -> Result<(), DownloadError> {
    let mut chunk_high_water = 0_u64;
    let mut refreshed_for_expiry = false;

    for attempt in 0..MAX_ATTEMPTS {
        if ctx.control.is_cancelled() || *abort_rx.borrow() {
            return Err(cancelled_error());
        }
        let response = if let Some(response) = initial_response.take() {
            Ok(response)
        } else {
            fetch_chunk_response(&ctx, &range, &mut abort_rx, &mut refreshed_for_expiry).await
        };
        let stream_result = match response {
            Ok(response) => {
                stream_chunk_to_file(&ctx, response, &range, &mut abort_rx, &mut chunk_high_water)
                    .await
                    .map_err(|error| ChunkTransferFailure {
                        error,
                        retry_after: None,
                    })
            }
            Err(failure) => Err(failure),
        };
        match stream_result {
            Ok(()) => return Ok(()),
            Err(failure) if failure.error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                tracing::warn!(
                    path = %ctx.component_path.display(),
                    chunk = chunk_index,
                    range_start = range.start,
                    range_end = range.end,
                    attempt = attempt + 1,
                    error = %failure.error,
                    "chunk download interrupted; retrying chunk"
                );
                ctx.control
                    .backoff_or_abort(
                        &mut abort_rx,
                        ctx.tuning.backoff(attempt, failure.retry_after),
                    )
                    .await?;
            }
            Err(failure) => return Err(failure.error),
        }
    }
    unreachable!("bounded retry loop returns on its final attempt")
}

async fn fetch_chunk_response(
    ctx: &ChunkWorkerContext,
    range: &Range<u64>,
    abort_rx: &mut watch::Receiver<bool>,
    refreshed_for_expiry: &mut bool,
) -> Result<reqwest::Response, ChunkTransferFailure> {
    let range_header = format!("bytes={}-{}", range.start, range.end - 1);
    loop {
        let (target_url, generation) = ctx.url_state.snapshot().await;
        let redirected = ctx.url_state.is_redirected(&target_url);
        let token = ctx.url_state.token_for(&target_url);
        let mut request = ctx.http.get(target_url.clone()).header(RANGE, &range_header);
        if let Some(token) = token {
            request = request.header(AUTHORIZATION, format!("Bearer {token}"));
        }
        let response = ctx
            .control
            .source_wait_or_abort(abort_rx, request.send())
            .await
            .and_then(|res| res.map_err(transfer_reqwest_error))
            .map_err(|error| ChunkTransferFailure {
                error,
                retry_after: None,
            })?;
        let status = response.status();
        if status == StatusCode::PARTIAL_CONTENT {
            validate_partial_response(&response, range, ctx.total_size, &ctx.component_path)
                .map_err(|error| ChunkTransferFailure {
                    error,
                    retry_after: None,
                })?;
            let final_url = response.url().clone();
            if !redirected && final_url != target_url {
                ctx.url_state.update_redirected(generation, final_url).await;
            }
            return Ok(response);
        }
        // A redirected presigned CDN URL can expire during a long download (typically 400, 401,
        // 403, 404 or 410). Re-resolve through the Hub origin URL once before surfacing the error.
        if redirected
            && !*refreshed_for_expiry
            && matches!(
                status,
                StatusCode::BAD_REQUEST
                    | StatusCode::UNAUTHORIZED
                    | StatusCode::FORBIDDEN
                    | StatusCode::NOT_FOUND
                    | StatusCode::GONE
            )
        {
            *refreshed_for_expiry = true;
            ctx.url_state.invalidate(generation).await;
            continue;
        }
        if status.is_success() {
            if redirected && !*refreshed_for_expiry {
                *refreshed_for_expiry = true;
                ctx.url_state.invalidate(generation).await;
                continue;
            }
            return Err(ChunkTransferFailure {
                error: DownloadError {
                    kind: DownloadErrorKind::Network,
                    message: format!(
                        "expected HTTP 206 Partial Content for {} range {}-{}, got HTTP {status}",
                        ctx.component_path.display(),
                        range.start,
                        range.end - 1
                    ),
                    retryable: true,
                    resumable: true,
                },
                retry_after: None,
            });
        }
        let retry_after = parse_retry_after(&response);
        return Err(ChunkTransferFailure {
            error: http_response_error(status, &ctx.component_path, token.is_some()),
            retry_after,
        });
    }
}

async fn stream_chunk_to_file(
    ctx: &ChunkWorkerContext,
    mut response: reqwest::Response,
    range: &Range<u64>,
    abort_rx: &mut watch::Receiver<bool>,
    chunk_high_water: &mut u64,
) -> Result<(), DownloadError> {
    let expected_len = range.end - range.start;
    let flush_threshold = usize::try_from(expected_len)
        .unwrap_or(CHUNK_WRITE_BUFFER_BYTES)
        .min(CHUNK_WRITE_BUFFER_BYTES);
    let mut buffer = Vec::with_capacity(flush_threshold);
    let mut written_in_chunk = 0_u64;
    let mut received_in_chunk = 0_u64;

    loop {
        let next = ctx
            .control
            .source_wait_or_abort(abort_rx, response.chunk())
            .await?
            .map_err(transfer_reqwest_error)?;
        let Some(bytes) = next else {
            break;
        };
        let bytes_len = u64::try_from(bytes.len()).map_err(|_| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download chunk size overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        if received_in_chunk
            .checked_add(bytes_len)
            .is_none_or(|next| next > expected_len)
        {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!(
                    "chunk exceeded expected range length for {}",
                    ctx.component_path.display()
                ),
                retryable: true,
                resumable: true,
            });
        }
        buffer.extend_from_slice(&bytes);
        received_in_chunk += bytes_len;
        if buffer.len() >= flush_threshold {
            ctx.writes.admit()?;
            let to_write = std::mem::replace(&mut buffer, Vec::with_capacity(flush_threshold));
            let flush_len = to_write.len() as u64;
            ctx.file
                .write_all_at(range.start + written_in_chunk, to_write)
                .await?;
            written_in_chunk += flush_len;
            record_chunk_progress(
                written_in_chunk,
                chunk_high_water,
                &ctx.writes,
                &ctx.progress_tx,
            );
        }
    }

    if !buffer.is_empty() {
        ctx.writes.admit()?;
        let flush_len = buffer.len() as u64;
        ctx.file
            .write_all_at(range.start + written_in_chunk, buffer)
            .await?;
        written_in_chunk += flush_len;
        record_chunk_progress(
            written_in_chunk,
            chunk_high_water,
            &ctx.writes,
            &ctx.progress_tx,
        );
    }

    if written_in_chunk != expected_len {
        return Err(DownloadError {
            kind: DownloadErrorKind::Network,
            message: format!(
                "chunk ended at {written_in_chunk} bytes; expected {expected_len} for {}",
                ctx.component_path.display()
            ),
            retryable: true,
            resumable: true,
        });
    }
    Ok(())
}

fn record_chunk_progress(
    written_in_chunk: u64,
    chunk_high_water: &mut u64,
    writes: &DownloadWrites,
    progress_tx: &tokio::sync::mpsc::UnboundedSender<u64>,
) {
    let delta = written_in_chunk.saturating_sub(*chunk_high_water);
    if delta > 0 {
        *chunk_high_water = written_in_chunk;
        writes.wrote(delta);
        let _ = progress_tx.send(delta);
    }
}

/// Verifies the completed partial file's exact size and SHA-256 before writing the final verified
/// integrity record and atomically renaming it into the published content-addressed blob.
async fn verify_and_publish_chunked(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
) -> Result<(), DownloadError> {
    progress(component.size_bytes, DownloadStage::Verifying);
    let integrity = match verified_integrity(&paths.partial, component, &mut |_, _| {}, control)
        .await
    {
        Ok(integrity) => integrity,
        Err(error) if matches!(error.kind, DownloadErrorKind::Cancelled) => return Err(error),
        Err(error) => {
            if matches!(error.kind, DownloadErrorKind::Integrity) {
                discard_component_files(paths).await?;
            }
            return Err(error);
        }
    };
    atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
    publish_verified_blob(paths).await
}

async fn download_component_once(
    source: &RemoteComponentSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    integrity: &mut DownloadIntegrity,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let offset = integrity.bytes;
    if offset == component.size_bytes {
        progress(component.size_bytes, DownloadStage::Verifying);
        if let Err(error) = integrity.verify(component) {
            discard_component_files(paths).await?;
            return Err(error);
        }
        publish_verified_blob(paths).await?;
        return Ok(());
    }

    let url = source.component_url(&component.path)?;
    let range_header = format!("bytes={offset}-{}", component.size_bytes - 1);
    let mut request = source.http.get(url).header(RANGE, &range_header);
    if let Some(token) = source.token.as_deref() {
        request = request.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let response = control
        .source_wait(request.send())
        .await?
        .map_err(transfer_reqwest_error)?;
    let status = response.status();
    if status == StatusCode::PARTIAL_CONTENT {
        validate_partial_response(
            &response,
            &(offset..component.size_bytes),
            component.size_bytes,
            &component.path,
        )?;
    } else if status == StatusCode::OK {
        if response
            .content_length()
            .is_some_and(|len| len != component.size_bytes)
        {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("unexpected Content-Length for {}", component.path.display()),
                retryable: true,
                resumable: true,
            });
        }
        if offset > 0 {
            // The server ignored our Range header and returned the entire file from byte 0.
            discard_component_files(paths).await?;
            *integrity = DownloadIntegrity::empty(component);
            progress(0, DownloadStage::Downloading);
        }
    } else {
        return Err(http_response_error(
            status,
            &component.path,
            source.token.is_some(),
        ));
    }

    stream_sequential_response(
        response,
        component,
        paths,
        integrity,
        progress,
        control,
        writes,
    )
    .await
}

async fn stream_sequential_response(
    mut response: reqwest::Response,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    integrity: &mut DownloadIntegrity,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let mut offset = integrity.bytes;
    let std_file = open_partial(&paths.partial)?;
    let mut file = tokio::fs::File::from_std(std_file);
    file.seek(std::io::SeekFrom::Start(offset))
        .await
        .map_err(download_io)?;
    loop {
        let chunk = match control
            .source_wait(response.chunk())
            .await
            .and_then(|chunk| chunk.map_err(transfer_reqwest_error))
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

fn validate_partial_response(
    response: &reqwest::Response,
    expected_range: &Range<u64>,
    expected_total: u64,
    component_path: &Path,
) -> Result<(), DownloadError> {
    let expected_len = expected_range.end - expected_range.start;
    let content_range = response
        .headers()
        .get(CONTENT_RANGE)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_content_range);
    let valid_range = matches!(
        content_range,
        Some((start, end, total))
            if start == expected_range.start
                && end == expected_range.end - 1
                && total.is_none_or(|total| total == expected_total)
    );
    if !valid_range {
        return Err(DownloadError {
            kind: DownloadErrorKind::Network,
            message: format!(
                "unexpected Content-Range for {} range {}-{}",
                component_path.display(),
                expected_range.start,
                expected_range.end - 1
            ),
            retryable: true,
            resumable: true,
        });
    }
    if response
        .content_length()
        .is_some_and(|length| length != expected_len)
    {
        return Err(DownloadError {
            kind: DownloadErrorKind::Network,
            message: format!(
                "unexpected Content-Length for {} range {}-{}",
                component_path.display(),
                expected_range.start,
                expected_range.end - 1
            ),
            retryable: true,
            resumable: true,
        });
    }
    Ok(())
}

fn parse_content_range(header: &str) -> Option<(u64, u64, Option<u64>)> {
    let prefix = header.get(..6)?;
    if !prefix.eq_ignore_ascii_case("bytes ") {
        return None;
    }
    let (span, total_str) = header[6..].trim().split_once('/')?;
    let (start_str, end_str) = span.split_once('-')?;
    let start = start_str.parse::<u64>().ok()?;
    let end = end_str.parse::<u64>().ok()?;
    if start > end {
        return None;
    }
    let total = if total_str == "*" {
        None
    } else {
        let total = total_str.parse::<u64>().ok()?;
        if end >= total {
            return None;
        }
        Some(total)
    };
    Some((start, end, total))
}

fn parse_retry_after(response: &reqwest::Response) -> Option<Duration> {
    if response.status() != StatusCode::TOO_MANY_REQUESTS
        && response.status() != StatusCode::SERVICE_UNAVAILABLE
    {
        return None;
    }
    let seconds = response
        .headers()
        .get(RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(Duration::from_secs(seconds).min(MAX_RETRY_AFTER))
}

fn http_response_error(
    status: StatusCode,
    component_path: &Path,
    credentialed: bool,
) -> DownloadError {
    if status == StatusCode::PROXY_AUTHENTICATION_REQUIRED {
        return DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: PROXY_AUTH_REQUIRED_MESSAGE.to_owned(),
            retryable: false,
            resumable: false,
        };
    }
    let retryable =
        status == StatusCode::REQUEST_TIMEOUT || status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
    let kind = match status.as_u16() {
        401 => DownloadErrorKind::CredentialRejected,
        403 => DownloadErrorKind::SourceAccessDenied { credentialed },
        404 => DownloadErrorKind::MissingSource,
        _ if retryable => DownloadErrorKind::Network,
        _ => DownloadErrorKind::SourceUnavailable,
    };
    DownloadError {
        kind,
        message: format!(
            "Hugging Face returned HTTP {status} for {}",
            component_path.display()
        ),
        retryable,
        resumable: retryable,
    }
}

fn transfer_reqwest_error(error: reqwest::Error) -> DownloadError {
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
        retryable: true,
        resumable: true,
    }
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
    let mut input = tokio::fs::File::open(source).await.map_err(download_io)?;
    let mut output = tokio::fs::File::from_std(open_partial(destination)?);
    let mut integrity = DownloadIntegrity::empty(component);
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let read = input.read(&mut buffer).await.map_err(download_io)?;
        if read == 0 {
            break;
        }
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
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    output.flush().await.map_err(download_io)?;
    output.sync_data().await.map_err(download_io)?;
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
    let mut file = tokio::fs::File::open(path).await.map_err(download_io)?;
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
        integrity.update(&buffer[..read])?;
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    integrity.verify(component)?;
    Ok(integrity)
}

async fn recover_partial_state(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<PartialState, DownloadError> {
    let partial_len = regular_file_len(&paths.partial).await;
    let record = read_integrity_record(&paths.checkpoint).await;
    let Some((partial_len, record)) = partial_len.zip(record) else {
        if tokio::fs::symlink_metadata(&paths.partial).await.is_ok()
            || tokio::fs::symlink_metadata(&paths.checkpoint).await.is_ok()
        {
            discard_component_files(paths).await?;
        }
        return Ok(PartialState::Sequential(DownloadIntegrity::empty(component)));
    };
    let Some(state) = record.restore_partial(&component.content, component.size_bytes) else {
        discard_component_files(paths).await?;
        return Ok(PartialState::Sequential(DownloadIntegrity::empty(component)));
    };
    match state {
        PartialState::Sequential(integrity) => {
            if partial_len < integrity.bytes {
                discard_component_files(paths).await?;
                return Ok(PartialState::Sequential(DownloadIntegrity::empty(component)));
            }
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
            Ok(PartialState::Sequential(integrity))
        }
        PartialState::Chunked(chunked) => {
            if partial_len != component.size_bytes {
                discard_component_files(paths).await?;
                return Ok(PartialState::Sequential(DownloadIntegrity::empty(component)));
            }
            Ok(PartialState::Chunked(chunked))
        }
    }
}

async fn recover_partial(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<DownloadIntegrity, DownloadError> {
    match recover_partial_state(paths, component).await? {
        PartialState::Sequential(integrity) => Ok(integrity),
        PartialState::Chunked(_) => {
            discard_component_files(paths).await?;
            Ok(DownloadIntegrity::empty(component))
        }
    }
}

async fn recover_completed_blob(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<bool, DownloadError> {
    let Some(blob_len) = regular_file_len(&paths.blob).await else {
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
    file: Option<&mut tokio::fs::File>,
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
    file: Option<&mut tokio::fs::File>,
) -> Result<(), DownloadError> {
    if integrity.bytes == integrity.checkpointed_bytes {
        return Ok(());
    }
    if let Some(file) = file {
        file.flush().await.map_err(download_io)?;
        file.sync_data().await.map_err(download_io)?;
    } else {
        tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&paths.partial)
            .await
            .map_err(download_io)?
            .sync_data()
            .await
            .map_err(download_io)?;
    }
    atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
    integrity.mark_checkpointed();
    Ok(())
}

async fn persist_chunk_checkpoint_best_effort(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    state: &mut ChunkedDownloadState,
    file: &PositionalFile,
    original_error: &DownloadError,
) {
    if matches!(original_error.kind, DownloadErrorKind::Cancelled) {
        return;
    }
    if let Err(checkpoint_error) = persist_chunk_checkpoint(paths, component, state, file).await {
        tracing::warn!(
            path = %component.path.display(),
            original_kind = ?original_error.kind,
            checkpoint_error = %checkpoint_error.message,
            "failed to persist chunk download checkpoint on error path"
        );
    }
}

async fn persist_chunk_checkpoint(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    state: &mut ChunkedDownloadState,
    file: &PositionalFile,
) -> Result<(), DownloadError> {
    if state.completed_bytes == state.checkpointed_bytes {
        return Ok(());
    }
    file.sync_data().await?;
    atomic_json(&paths.checkpoint, &state.record(component)).await?;
    state.mark_checkpointed();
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

async fn read_integrity_record(path: &Path) -> Option<DownloadIntegrityRecord> {
    read_bounded_json(path).await
}

async fn read_bounded_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    let metadata = tokio::fs::symlink_metadata(path).await.ok()?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return None;
    }
    if metadata.len() > MAX_INTEGRITY_RECORD_BYTES {
        return None;
    }
    let bytes = tokio::fs::read(path).await.ok()?;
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
                tokio::fs::remove_file(path).await.map_err(download_io)?;
            }
            // The store only ever writes regular files at these paths; anything
            // else is foreign and is preserved by rename instead of deleted.
            Ok(_) => quarantine(path).await?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(download_io(error)),
        }
    }
    Ok(())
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
            if regular_file_len(path).await.is_some()
                && let Err(error) = tokio::fs::remove_file(path).await
            {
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

async fn publish_snapshot_link(
    repo_root: &Path,
    snapshot: &Path,
    component: &ModelComponent,
) -> Result<(), DownloadError> {
    let destination = snapshot.join(&component.path);
    // A validated component path is relative, without `..`: its directories are the snapshot's.
    let mut current = snapshot.to_path_buf();
    for directory in component.path.parent().into_iter().flat_map(Path::components) {
        current.push(directory);
        ensure_owned_directory(&current).await?;
    }
    let blob = repo_root.join("blobs").join(blob_key(&component.content));
    let blob_metadata = tokio::fs::symlink_metadata(&blob)
        .await
        .map_err(download_io)?;
    if !blob_metadata.is_file() || blob_metadata.file_type().is_symlink() {
        return Err(DownloadError {
            kind: DownloadErrorKind::FileSystem,
            message: format!("verified blob is not a regular file: {}", blob.display()),
            retryable: true,
            resumable: true,
        });
    }
    let destination_clone = destination.clone();
    magnitude_service_utils::blocking::run(move || -> Result<(), DownloadError> {
        match destination_clone.symlink_metadata() {
            Ok(_) => {
                let matching = same_file::is_same_file(&destination_clone, &blob).unwrap_or(false);
                if matching {
                    return Ok(());
                }
                crate::store_fs::quarantine_sync(&destination_clone).map_err(download_io)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(download_io(error)),
        }
        #[cfg(unix)]
        {
            let relative = pathdiff(&blob, destination_clone.parent().unwrap_or(Path::new(".")));
            std::os::unix::fs::symlink(relative, &destination_clone).map_err(download_io)?;
        }
        #[cfg(not(unix))]
        {
            std::fs::hard_link(&blob, &destination_clone).map_err(download_io)?;
        }
        Ok(())
    })
    .await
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
    match read_integrity_record(&paths.checkpoint)
        .await
        .and_then(|record| record.restore_partial(content, expected_size))
    {
        Some(PartialState::Sequential(integrity)) if integrity.bytes <= partial_len => {
            integrity.bytes
        }
        Some(PartialState::Chunked(state)) if partial_len == expected_size => state.completed_bytes,
        _ => 0,
    }
}

/// Set what is at `path` aside, for the store's sweep ([`crate::store_fs::quarantine`]).
async fn quarantine(path: &Path) -> Result<(), DownloadError> {
    crate::store_fs::quarantine(path).await.map_err(download_io)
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
    Privacy::Owner
        .options()
        .create(true)
        .read(true)
        .write(true)
        .open(path)
        .map_err(download_io)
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
    if !status.is_success() {
        let retryable = status.as_u16() == 429 || status.is_server_error();
        return Err(DownloadError {
            kind: match status.as_u16() {
                401 => DownloadErrorKind::CredentialRejected,
                403 => DownloadErrorKind::SourceAccessDenied {
                    credentialed: token.is_some(),
                },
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
        HFError::Forbidden { .. } => (
            DownloadErrorKind::SourceAccessDenied {
                credentialed: false,
            },
            false,
        ),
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
            // The operation waits on the repository lock, so it is cancelled before any transfer.
            let repository_lock = crate::store_fs::model_store(&manager.config.root)
            .unwrap()
                .lock_owned(&repository_record("owner/repository"))
                .expect("repository lock");
            let mut stream = manager
                .start_target_downloads(vec![package.clone()])
                .await
                .expect("admission")
                .pop()
                .expect("download stream");
            tokio::time::sleep(Duration::from_millis(50)).await;
            manager
                .cancel_package_download(&package, discard_partial)
                .await
                .expect("cancel");
            drop(repository_lock);
            while let Some(event) = stream.next().await {
                if matches!(event, ModelDownloadEvent::Cancelled { .. }) {
                    break;
                }
            }
            assert_eq!(paths.partial.exists(), !discard_partial);
            assert_eq!(paths.checkpoint.exists(), !discard_partial);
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

    fn source_remote(endpoint: &str) -> RemoteComponentSource {
        source_remote_with_token(endpoint, None)
    }

    fn source_remote_with_token(endpoint: &str, token: Option<String>) -> RemoteComponentSource {
        RemoteComponentSource::new(
            build_download_http_client(MAX_PARALLEL_STREAMS).expect("source client"),
            endpoint.to_owned(),
            "owner/repository".to_owned(),
            "a".repeat(40),
            token,
            TransferTuning::DEFAULT,
        )
    }

    #[tokio::test]
    async fn a_stalled_source_interrupts_the_attempt_and_the_retry_resumes_saved_bytes() {
        let contents = (0..64 * 1024_u32)
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let (endpoint, ranges) = serve_source(contents.clone(), 16 * 1024, 1);
        let directory = tempfile::tempdir().expect("temporary directory");
        let remote = source_remote(&endpoint);
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        let control = TransferControl::new(Duration::from_millis(300));
        let writes = Arc::new(DownloadWrites::unbounded());

        let mut integrity = DownloadIntegrity::empty(&component);
        let started = Instant::now();
        let error = download_component_once(
            &remote,
            &component,
            &paths,
            &mut integrity,
            &mut |_, _| {},
            &control,
            &writes,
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
            &remote,
            directory.path(),
            &component,
            None,
            |_, _| {},
            &control,
            &writes,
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
        let remote = source_remote(&endpoint);
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found-blob");
        tokio::fs::write(&found, &contents)
            .await
            .expect("found file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            Some(&LocalSource::probe(found.clone(), &blobs, directory.path()).expect("probe")),
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
        let remote = source_remote(&endpoint);
        let control = TransferControl::new(Duration::from_secs(60));
        let changed = directory.path().join("changed.gguf");
        tokio::fs::write(&changed, vec![8_u8; 64 * 1024])
            .await
            .expect("changed file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            Some(&LocalSource::probe(changed.clone(), &blobs, directory.path()).expect("probe")),
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
        let remote = source_remote(&endpoint);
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
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            Some(
                &LocalSource::probe(snapshot_entry.canonicalize().expect("entry"), &blobs, directory.path())
                    .expect("probe"),
            ),
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
        let remote = source_remote(&endpoint);
        let control = TransferControl::new(Duration::from_secs(60));
        let found = directory.path().join("found.gguf");
        std::fs::write(&found, &contents).expect("found file");
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        std::fs::create_dir_all(&blobs).expect("blobs");

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            Some(&LocalSource::Clone(found)),
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
        let remote = source_remote(&endpoint);
        let control = TransferControl::new(Duration::from_secs(60));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        std::fs::create_dir_all(&blobs).expect("blobs");

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            Some(&LocalSource::Clone(directory.path().join("vanished.gguf"))),
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
        let remote = source_remote(&endpoint);
        let control = Arc::new(TransferControl::new(Duration::from_secs(60)));
        let cancel = Arc::clone(&control);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            cancel.cancel();
        });

        let started = Instant::now();
        let error = download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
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
                        kind: DownloadErrorKind::SourceAccessDenied {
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
            DownloadErrorKind::SourceAccessDenied { credentialed: true }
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
    fn refused_hub_files_ask_to_sign_in_unless_a_token_was_presented() {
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
            failure(DownloadErrorKind::SourceAccessDenied {
                credentialed: false
            }),
            sign_in
        );
        assert_eq!(
            failure(DownloadErrorKind::SourceAccessDenied { credentialed: true }),
            Some(DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::AcceptTerms
            })
        );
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

    #[derive(Clone, Default)]
    struct MockRangeServerOptions {
        support_ranges: bool,
        delay_per_chunk: Duration,
        /// Per-range-start failure plans: `"503"`, `"truncate"`, `"stall"`.
        failures: std::collections::BTreeMap<u64, VecDeque<&'static str>>,
        corrupt_byte_at: Option<usize>,
        stall_all_after: Option<usize>,
    }

    #[derive(Default)]
    struct MockRangeServerStats {
        requests: Vec<(String, Option<String>, Option<String>)>,
        in_flight: usize,
        peak_in_flight: usize,
    }

    /// Async in-process HTTP server for testing parallel range downloads, retries, fallbacks,
    /// redirects, and cancellation with concurrent connections.
    async fn spawn_mock_range_server(
        contents: Vec<u8>,
        options: MockRangeServerOptions,
    ) -> (
        String,
        Arc<std::sync::Mutex<MockRangeServerStats>>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
        let endpoint = format!("http://{}", listener.local_addr().expect("server addr"));
        let contents = Arc::new(contents);
        let failures = Arc::new(std::sync::Mutex::new(options.failures));
        let stats = Arc::new(std::sync::Mutex::new(MockRangeServerStats::default()));
        let server_stats = Arc::clone(&stats);
        let handle = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let contents = Arc::clone(&contents);
                let failures = Arc::clone(&failures);
                let stats = Arc::clone(&server_stats);
                let support_ranges = options.support_ranges;
                let delay = options.delay_per_chunk;
                let corrupt_byte_at = options.corrupt_byte_at;
                let stall_all_after = options.stall_all_after;
                tokio::spawn(async move {
                    let (read_half, mut write_half) = socket.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut request_line = String::new();
                    if reader.read_line(&mut request_line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let path = request_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .to_owned();
                    let mut range_header = None;
                    let mut auth_header = None;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':') {
                            if name.eq_ignore_ascii_case("range") {
                                range_header = Some(value.trim().to_owned());
                            } else if name.eq_ignore_ascii_case("authorization") {
                                auth_header = Some(value.trim().to_owned());
                            }
                        }
                    }

                    {
                        let mut guard = stats.lock().expect("stats");
                        guard
                            .requests
                            .push((path, range_header.clone(), auth_header));
                        guard.in_flight += 1;
                        guard.peak_in_flight = guard.peak_in_flight.max(guard.in_flight);
                    }
                    struct InFlightGuard(Arc<std::sync::Mutex<MockRangeServerStats>>);
                    impl Drop for InFlightGuard {
                        fn drop(&mut self) {
                            let mut guard = self.0.lock().expect("stats");
                            guard.in_flight = guard.in_flight.saturating_sub(1);
                        }
                    }
                    let _guard = InFlightGuard(Arc::clone(&stats));

                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }

                    if !support_ranges {
                        let mut body = (*contents).clone();
                        if let Some(idx) = corrupt_byte_at
                            && idx < body.len()
                        {
                            body[idx] ^= 0xff;
                        }
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = write_half.write_all(header.as_bytes()).await;
                        let _ = write_half.write_all(&body).await;
                        return;
                    }

                    let parsed = range_header
                        .as_deref()
                        .and_then(|value| value.strip_prefix("bytes="))
                        .and_then(|span| span.split_once('-'))
                        .and_then(|(s, e)| Some((s.parse::<usize>().ok()?, e.parse::<usize>().ok()?)));
                    let Some((start, end)) = parsed else {
                        let _ = write_half
                            .write_all(
                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                        return;
                    };

                    let injected = failures
                        .lock()
                        .expect("failures")
                        .get_mut(&(start as u64))
                        .and_then(VecDeque::pop_front);

                    if injected == Some("503") {
                        let _ = write_half
                            .write_all(
                                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                        return;
                    }

                    let mut body = contents[start..=end].to_vec();
                    if let Some(idx) = corrupt_byte_at
                        && idx >= start
                        && idx <= end
                    {
                        body[idx - start] ^= 0xff;
                    }
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        contents.len()
                    );
                    let _ = write_half.write_all(header.as_bytes()).await;

                    if let Some(stall_at) = stall_all_after {
                        let prefix = stall_at.min(body.len());
                        let _ = write_half.write_all(&body[..prefix]).await;
                        let _ = write_half.flush().await;
                        tokio::time::sleep(Duration::from_secs(120)).await;
                        return;
                    }
                    if injected == Some("truncate") {
                        let half = body.len() / 2;
                        let _ = write_half.write_all(&body[..half]).await;
                        let _ = write_half.flush().await;
                        return;
                    }
                    if injected == Some("stall") {
                        let quarter = body.len() / 4;
                        let _ = write_half.write_all(&body[..quarter]).await;
                        let _ = write_half.flush().await;
                        tokio::time::sleep(Duration::from_secs(120)).await;
                        return;
                    }
                    let _ = write_half.write_all(&body).await;
                });
            }
        });
        (endpoint, stats, handle)
    }

    fn test_parallel_tuning(chunk_size: u64, max_concurrency: usize) -> TransferTuning {
        TransferTuning {
            chunk_size,
            max_concurrency,
            checkpoint_interval: chunk_size * 2,
            retry_base_delay: Duration::from_millis(10),
        }
    }

    #[test]
    fn parse_content_range_validates_bounds_and_total() {
        assert_eq!(
            parse_content_range("bytes 0-1023/4096"),
            Some((0, 1023, Some(4096)))
        );
        assert_eq!(
            parse_content_range("BYTES 1024-2047/*"),
            Some((1024, 2047, None))
        );
        assert_eq!(parse_content_range("bytes 2048-1024/4096"), None);
        assert_eq!(parse_content_range("bytes 0-4096/4096"), None);
        assert_eq!(parse_content_range("items 0-10/20"), None);
    }

    #[test]
    fn chunked_checkpoint_rejects_mismatched_counts_and_trailing_bits() {
        let contents = vec![3_u8; 100_000];
        let component = model_component(&contents);
        let mut state = ChunkedDownloadState::new(component.size_bytes, 32_768).expect("4 chunks");
        state.mark_complete(0);
        state.mark_complete(3); // tail chunk: 100_000 - 3*32_768 = 1_696 bytes
        let record = state.record(&component);
        assert_eq!(record.completed_bytes, 32_768 + 1_696);

        let restored = record
            .restore_partial(&component.content, component.size_bytes)
            .expect("valid chunked record");
        let PartialState::Chunked(restored) = restored else {
            panic!("expected chunked state");
        };
        assert_eq!(restored.missing_chunks(), vec![1, 2]);
        assert_eq!(restored.completed_bytes, 32_768 + 1_696);

        // Trailing bit outside 4-chunk count (bit 4 set -> 0x10) must be rejected.
        let mut bad_bits = state.record(&component);
        bad_bits.chunks.as_mut().unwrap().completed_bitmap = "19".to_owned();
        assert!(
            bad_bits
                .restore_partial(&component.content, component.size_bytes)
                .is_none()
        );

        // Mismatched completed_bytes must be rejected.
        let mut bad_bytes = state.record(&component);
        bad_bytes.completed_bytes += 1;
        assert!(
            bad_bytes
                .restore_partial(&component.content, component.size_bytes)
                .is_none()
        );
    }

    #[tokio::test]
    async fn parallel_chunked_download_runs_concurrently_and_verifies_sha256() {
        // Non-multiple of chunk_size (250_000 = 7 * 32_768 + 20_624 -> 8 chunks).
        let contents = (0..250_000_u32)
            .map(|i| ((i * 31 + 17) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let (endpoint, stats, server) = spawn_mock_range_server(
            contents.clone(),
            MockRangeServerOptions {
                support_ranges: true,
                delay_per_chunk: Duration::from_millis(40),
                ..Default::default()
            },
        )
        .await;

        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(32_768, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_secs(10));
        let writes = Arc::new(DownloadWrites::unbounded());
        let mut progress_log = Vec::new();

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |completed, stage| progress_log.push((completed, stage)),
            &control,
            &writes,
        )
        .await
        .expect("parallel download succeeds");

        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert!(!paths.partial.exists(), "partial file renamed onto blob");
        assert!(
            recover_completed_blob(&paths, &component)
                .await
                .expect("recover completed"),
            "final verified checkpoint allows instant recovery without rehashing"
        );

        let observed = stats.lock().expect("stats");
        assert_eq!(observed.requests.len(), 8, "all 8 chunks fetched once");
        assert!(
            observed.peak_in_flight >= 2,
            "expected parallel range requests, peak_in_flight was {}",
            observed.peak_in_flight
        );

        // Progress must be monotonic, never exceed total_bytes, and end with Verifying at total.
        assert!(!progress_log.is_empty());
        let mut prev = 0_u64;
        for &(completed, _) in &progress_log {
            assert!(completed >= prev, "progress decreased: {completed} < {prev}");
            assert!(
                completed <= component.size_bytes,
                "progress exceeded total: {completed} > {}",
                component.size_bytes
            );
            prev = completed;
        }
        assert_eq!(
            *progress_log.last().unwrap(),
            (component.size_bytes, DownloadStage::Verifying)
        );
        server.abort();
    }

    #[tokio::test]
    async fn parallel_chunked_resume_fetches_only_missing_chunks_and_verifies_sha256() {
        let contents = (0..250_000_u32)
            .map(|i| ((i * 19 + 7) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let chunk_size = 32_768_u64;
        let directory = tempfile::tempdir().expect("tempdir");
        let remote_blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir("owner/repository"))
            .join("blobs");
        tokio::fs::create_dir_all(&remote_blobs)
            .await
            .expect("blobs");
        let paths = DownloadComponentPaths::new(&remote_blobs, &blob_key(&component.content));

        // Simulate a crashed partial download with non-contiguous completed chunks {0, 2, 5}.
        let mut partial_bytes = vec![0_u8; contents.len()];
        let mut state = ChunkedDownloadState::new(component.size_bytes, chunk_size).unwrap();
        for completed_index in [0_usize, 2, 5] {
            let range = state.chunk_range(completed_index);
            let (s, e) = (range.start as usize, range.end as usize);
            partial_bytes[s..e].copy_from_slice(&contents[s..e]);
            state.mark_complete(completed_index);
        }
        tokio::fs::write(&paths.partial, &partial_bytes)
            .await
            .expect("seed partial");
        atomic_json(&paths.checkpoint, &state.record(&component))
            .await
            .expect("seed checkpoint");

        // Recoverable bytes must report exact completed chunk sum (3 * 32_768), not file len.
        assert_eq!(
            recoverable_download_bytes(&paths, &component.content, component.size_bytes).await,
            3 * chunk_size
        );

        let (endpoint, stats, server) = spawn_mock_range_server(
            contents.clone(),
            MockRangeServerOptions {
                support_ranges: true,
                ..Default::default()
            },
        )
        .await;
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(chunk_size, 4));
        let control = TransferControl::new(Duration::from_secs(10));
        let writes = Arc::new(DownloadWrites::unbounded());
        let mut progress_log = Vec::new();

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |completed, stage| progress_log.push((completed, stage)),
            &control,
            &writes,
        )
        .await
        .expect("resumed parallel download");

        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        let requested_ranges: std::collections::BTreeSet<String> = stats
            .lock()
            .expect("stats")
            .requests
            .iter()
            .filter_map(|(_, range, _)| range.clone())
            .collect();
        // Only missing chunks {1, 3, 4, 6, 7} should have been requested.
        let expected_ranges: std::collections::BTreeSet<String> = [1_usize, 3, 4, 6, 7]
            .into_iter()
            .map(|idx| {
                let r = state.chunk_range(idx);
                format!("bytes={}-{}", r.start, r.end - 1)
            })
            .collect();
        assert_eq!(requested_ranges, expected_ranges);
        assert_eq!(progress_log[0], (3 * chunk_size, DownloadStage::Downloading));
        assert_eq!(
            *progress_log.last().unwrap(),
            (component.size_bytes, DownloadStage::Verifying)
        );
        server.abort();
    }

    #[tokio::test]
    async fn transient_chunk_failures_retry_without_corrupting_other_chunks_or_double_counting() {
        let contents = (0..256 * 1024_u32)
            .map(|i| ((i * 29 + 3) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let chunk_size = 32 * 1024_u64;
        let mut failures = std::collections::BTreeMap::new();
        // Chunk 1 fails with 503 twice, then succeeds.
        failures.insert(chunk_size, VecDeque::from(["503", "503"]));
        // Chunk 3 truncates mid-body once, then succeeds.
        failures.insert(3 * chunk_size, VecDeque::from(["truncate"]));
        // Chunk 5 stalls once (tripping stall_timeout), then succeeds.
        failures.insert(5 * chunk_size, VecDeque::from(["stall"]));

        let (endpoint, _stats, server) = spawn_mock_range_server(
            contents.clone(),
            MockRangeServerOptions {
                support_ranges: true,
                failures,
                ..Default::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(chunk_size, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_millis(250));
        let writes = Arc::new(DownloadWrites::unbounded());
        let mut progress_log = Vec::new();

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |completed, stage| progress_log.push((completed, stage)),
            &control,
            &writes,
        )
        .await
        .expect("transient chunk failures recover cleanly");

        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);

        // Verify strictly monotonic progress with zero double-counting past total_bytes.
        let mut prev = 0_u64;
        for &(completed, _) in &progress_log {
            assert!(completed >= prev, "progress regressed: {completed} < {prev}");
            assert!(
                completed <= component.size_bytes,
                "progress double-counted past total: {completed} > {}",
                component.size_bytes
            );
            prev = completed;
        }
        assert_eq!(prev, component.size_bytes);
        server.abort();
    }

    #[tokio::test]
    async fn non_range_server_falls_back_cleanly_to_single_stream_download() {
        let contents = (0..180_000_u32)
            .map(|i| ((i * 13 + 5) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let (endpoint, stats, server) = spawn_mock_range_server(
            contents.clone(),
            MockRangeServerOptions {
                support_ranges: false,
                ..Default::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(32_768, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_secs(10));
        let writes = Arc::new(DownloadWrites::unbounded());
        let mut progress_log = Vec::new();

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |completed, stage| progress_log.push((completed, stage)),
            &control,
            &writes,
        )
        .await
        .expect("200 OK fallback succeeds");

        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert_eq!(
            stats.lock().expect("stats").requests.len(),
            1,
            "200 OK fallback must stream the initial response without a redundant request"
        );
        let mut prev = 0_u64;
        for &(completed, _) in &progress_log {
            assert!(completed >= prev);
            assert!(completed <= component.size_bytes);
            prev = completed;
        }
        assert_eq!(
            *progress_log.last().unwrap(),
            (component.size_bytes, DownloadStage::Verifying)
        );
        server.abort();
    }

    #[tokio::test]
    async fn parallel_cancellation_stops_all_in_flight_workers_promptly() {
        let contents = vec![42_u8; 256 * 1024];
        let component = model_component(&contents);
        let (endpoint, stats, server) = spawn_mock_range_server(
            contents,
            MockRangeServerOptions {
                support_ranges: true,
                stall_all_after: Some(1024),
                ..Default::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(32 * 1024, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_secs(60));
        let cancel = control.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            cancel.cancel();
        });

        let started = Instant::now();
        let error = download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
        )
        .await
        .expect_err("cancelled parallel download");

        assert!(matches!(error.kind, DownloadErrorKind::Cancelled));
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "parallel cancellation took {:?}",
            started.elapsed()
        );
        assert!(
            stats.lock().expect("stats").peak_in_flight >= 2,
            "multiple workers were in flight before cancellation"
        );
        server.abort();
    }

    #[tokio::test]
    async fn parallel_chunked_download_rejects_corrupted_chunk_before_publishing_blob() {
        let contents = (0..160_000_u32)
            .map(|i| ((i * 41 + 11) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);
        let (endpoint, _stats, server) = spawn_mock_range_server(
            contents,
            MockRangeServerOptions {
                support_ranges: true,
                corrupt_byte_at: Some(90_000),
                ..Default::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote(&endpoint).with_tuning(test_parallel_tuning(32_768, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_secs(10));

        let error = download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
        )
        .await
        .expect_err("corrupted chunk must fail SHA-256 verification");

        assert!(matches!(error.kind, DownloadErrorKind::Integrity));
        assert!(!error.retryable());
        assert!(!error.resumable());
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert!(!paths.blob.exists(), "corrupted blob must never be published");
        assert!(!paths.partial.exists(), "corrupted partial must be discarded");
        assert!(
            !paths.checkpoint.exists(),
            "corrupted checkpoint must be discarded"
        );
        server.abort();
    }

    #[tokio::test]
    async fn parallel_download_reuses_redirected_cdn_without_token_and_refreshes_expired_url() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let contents = (0..160_000_u32)
            .map(|i| ((i * 23 + 9) % 251) as u8)
            .collect::<Vec<_>>();
        let component = model_component(&contents);

        // CDN server: serves `/v1` (expires with 403 after 2 requests) and `/v2` (always succeeds).
        // Must NEVER receive the Hub Bearer token.
        let cdn_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cdn");
        let cdn_addr = cdn_listener.local_addr().expect("cdn addr");
        let cdn_contents = Arc::new(contents.clone());
        let cdn_v1_hits = Arc::new(AtomicUsize::new(0));
        let cdn_saw_auth = Arc::new(AtomicBool::new(false));
        let cdn_server = {
            let cdn_contents = Arc::clone(&cdn_contents);
            let cdn_v1_hits = Arc::clone(&cdn_v1_hits);
            let cdn_saw_auth = Arc::clone(&cdn_saw_auth);
            tokio::spawn(async move {
                while let Ok((socket, _)) = cdn_listener.accept().await {
                    let cdn_contents = Arc::clone(&cdn_contents);
                    let cdn_v1_hits = Arc::clone(&cdn_v1_hits);
                    let cdn_saw_auth = Arc::clone(&cdn_saw_auth);
                    tokio::spawn(async move {
                        let (r, mut w) = socket.into_split();
                        let mut reader = BufReader::new(r);
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let path = req_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
                        let mut range_header = None;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).await.unwrap_or(0) == 0 || line == "\r\n"
                            {
                                break;
                            }
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("range") {
                                    range_header = Some(v.trim().to_owned());
                                } else if k.eq_ignore_ascii_case("authorization") {
                                    cdn_saw_auth.store(true, Ordering::SeqCst);
                                }
                            }
                        }
                        if path == "/v1" && cdn_v1_hits.fetch_add(1, Ordering::SeqCst) >= 2 {
                            let _ = w
                                .write_all(
                                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                            return;
                        }
                        let (start, end) = range_header
                            .as_deref()
                            .and_then(|v| v.strip_prefix("bytes="))
                            .and_then(|s| s.split_once('-'))
                            .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
                            .expect("range header");
                        let body = &cdn_contents[start..=end];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                            body.len(),
                            cdn_contents.len()
                        );
                        let _ = w.write_all(header.as_bytes()).await;
                        let _ = w.write_all(body).await;
                    });
                }
            })
        };

        // Hub server: requires Bearer token; 1st hit redirects to `/v1`, later hits redirect to `/v2`.
        let hub_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind hub");
        let hub_addr = hub_listener.local_addr().expect("hub addr");
        let hub_hits = Arc::new(AtomicUsize::new(0));
        let hub_server = {
            let hub_hits = Arc::clone(&hub_hits);
            tokio::spawn(async move {
                while let Ok((socket, _)) = hub_listener.accept().await {
                    let hub_hits = Arc::clone(&hub_hits);
                    tokio::spawn(async move {
                        let (r, mut w) = socket.into_split();
                        let mut reader = BufReader::new(r);
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let mut auth = None;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).await.unwrap_or(0) == 0 || line == "\r\n"
                            {
                                break;
                            }
                            if let Some((k, v)) = line.split_once(':')
                                && k.eq_ignore_ascii_case("authorization")
                            {
                                auth = Some(v.trim().to_owned());
                            }
                        }
                        if auth.as_deref() != Some("Bearer hf_secret") {
                            let _ = w
                                .write_all(
                                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                            return;
                        }
                        let hit = hub_hits.fetch_add(1, Ordering::SeqCst);
                        let target = if hit == 0 {
                            format!("http://{cdn_addr}/v1")
                        } else {
                            format!("http://{cdn_addr}/v2")
                        };
                        let resp = format!(
                            "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = w.write_all(resp.as_bytes()).await;
                    });
                }
            })
        };

        let directory = tempfile::tempdir().expect("tempdir");
        let remote = source_remote_with_token(
            &format!("http://{hub_addr}"),
            Some("hf_secret".to_owned()),
        )
        .with_tuning(test_parallel_tuning(32_768, 4));
        let blobs = directory
            .path()
            .join("hub")
            .join(hf_repo_dir(&remote.repository))
            .join("blobs");
        tokio::fs::create_dir_all(&blobs).await.expect("blobs");
        let control = TransferControl::new(Duration::from_secs(10));

        download_component_with_retry(
            &remote,
            directory.path(),
            &component,
            None,
            |_, _| {},
            &control,
            &Arc::new(DownloadWrites::unbounded()),
        )
        .await
        .expect("redirected download with presigned URL expiry refresh succeeds");

        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        assert_eq!(tokio::fs::read(&paths.blob).await.expect("blob"), contents);
        assert!(
            !cdn_saw_auth.load(Ordering::SeqCst),
            "Hub Bearer token must never be forwarded to a redirected CDN origin"
        );
        assert!(
            hub_hits.load(Ordering::SeqCst) >= 2,
            "expired CDN URL must trigger re-resolution through Hub origin"
        );
        hub_server.abort();
        cdn_server.abort();
    }
}

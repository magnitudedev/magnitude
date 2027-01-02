//! Wave 2 MongrelKV caching, zero-copy `Arc<[u8]>` page transport, batched pinned staging
//! uploads (`seismic::Transfer`), bounded device hydrated cache, and startup warmup.

use crate::HistoryDomainId;
use crate::mongrelkv::{
    FORMAT_TAG_CHSP, FORMAT_TAG_MHSP, MongrelKvConfig, MongrelKvError, PageLoadRequest,
    VerifiedMongrelKvPayload,
};
use mongrelkv::{
    MemoryPageManifest, PageFormat, constant_time_eq, sha256_hex,
    try_compute_prefix_cache_isolation_salt,
};
use seismic::{Contract, DType, Device, Element, Tensor, Transfer, TransferError, TransferItem, TransferRun};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, VecDeque};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default max entries in the TOCTOU-safe verification digest LRU cache.
pub const DEFAULT_DIGEST_CACHE_MAX_ENTRIES: usize = 64;
/// Default max host bytes in the TOCTOU-safe verification digest LRU cache (`512 MiB`).
pub const DEFAULT_DIGEST_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Default max entries in the opt-in immutable path LRU cache.
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES: usize = 256;
/// Default max metadata bytes in the opt-in immutable path LRU cache (`64 MiB`).
pub const DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Default max entries in the TOCTOU-safe stat-verified path-metadata LRU cache.
/// Stores ONLY lightweight file stat identities and digest summaries (never raw page blobs).
pub const DEFAULT_PATH_META_CACHE_MAX_ENTRIES: usize = 1024;
/// Default max metadata bytes in the TOCTOU-safe stat-verified path-metadata LRU cache (`16 MiB`).
pub const DEFAULT_PATH_META_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Default max entries in the worker-side bounded device hydrated LRU cache.
pub const DEFAULT_DEVICE_HYDRATED_CACHE_MAX_ENTRIES: usize = 8;
/// Default max device bytes in the bounded device hydrated LRU cache (`2 GiB`).
pub const DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Default max bytes for the reusable pinned host staging slab (`64 MiB`).
pub const DEFAULT_STAGING_SLAB_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Timeout waiting on a batched `seismic::Transfer` DMA submission.
const TRANSFER_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

/// Zero-copy shared binary page buffer (`Arc<[u8]>`) transported inside
/// [`VerifiedMongrelKvPayload`], avoiding 50 MB host clones across scheduler/worker hops while
/// serializing positionally over binary `postcard` IPC (zero `is_human_readable`/`deserialize_any`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SharedPageBytes(pub Arc<[u8]>);

impl SharedPageBytes {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    pub fn into_arc(self) -> Arc<[u8]> {
        self.0
    }
}

impl Deref for SharedPageBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl AsRef<[u8]> for SharedPageBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for SharedPageBytes {
    fn from(v: Vec<u8>) -> Self {
        Self(Arc::from(v))
    }
}

impl From<Arc<[u8]>> for SharedPageBytes {
    fn from(a: Arc<[u8]>) -> Self {
        Self(a)
    }
}

impl From<&[u8]> for SharedPageBytes {
    fn from(s: &[u8]) -> Self {
        Self(Arc::from(s))
    }
}

impl Serialize for SharedPageBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for SharedPageBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;
        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = SharedPageBytes;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a byte buffer")
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(SharedPageBytes(Arc::from(v)))
            }

            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(SharedPageBytes(Arc::from(v)))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(SharedPageBytes(Arc::from(out)))
            }
        }
        deserializer.deserialize_byte_buf(BytesVisitor)
    }
}

/// POSIX file identity captured via `fstatat(AT_SYMLINK_NOFOLLOW)` / `fstat(fd)`.
/// Includes `ctime` alongside `mtime` so same-size in-place overwrites with restored `mtime`
/// still invalidate cached metadata fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileStatIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BundleStatIdentity {
    pub(crate) page: FileStatIdentity,
    pub(crate) manifest: Option<FileStatIdentity>,
    pub(crate) raw: Option<FileStatIdentity>,
}

/// Live telemetry counters for [`MongrelKvConfig`] verification caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelKvCacheStats {
    pub digest_hits: u64,
    pub digest_misses: u64,
    pub immutable_path_hits: u64,
    pub immutable_path_misses: u64,
    pub stat_path_hits: u64,
    pub stat_path_misses: u64,
    pub stat_path_stale_evictions: u64,
    pub disk_reads: u64,
    pub digest_entries: usize,
    pub digest_bytes: usize,
    pub immutable_path_entries: usize,
    pub path_meta_entries: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PathMetaKey {
    pub(crate) allowed_dirs_digest: String,
    pub(crate) tenant_id: String,
    pub(crate) page_path: String,
    pub(crate) manifest_path: Option<String>,
    pub(crate) raw_path: Option<String>,
    pub(crate) policy_static_digest: String,
}

/// Lightweight path-metadata entry for TOCTOU-safe stat-verified fast paths.
/// Intentionally stores ZERO raw page bytes (`SharedPageBytes` is never retained here).
#[derive(Clone, Debug)]
pub(crate) struct PathMetaCacheEntry {
    pub(crate) bundle_id: BundleStatIdentity,
    pub(crate) digest_key: VerificationDigestKey,
    pub(crate) pinned_sha256: String,
    pub(crate) pinned_crc32: u32,
    pub(crate) n_tokens: u32,
    pub(crate) format_tag: u8,
    pub(crate) manifest: Option<MemoryPageManifest>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VerificationDigestKey {
    pub(crate) blob_sha256: String,
    pub(crate) blob_crc32: u32,
    pub(crate) manifest_sha256: Option<String>,
    pub(crate) raw_sha256: Option<String>,
    pub(crate) policy_static_digest: String,
}

#[derive(Clone, Debug)]
pub(crate) struct VerifiedPageCacheEntry {
    pub(crate) page_bytes: SharedPageBytes,
    pub(crate) pinned_sha256: String,
    pub(crate) pinned_crc32: u32,
    pub(crate) n_tokens: u32,
    pub(crate) format_tag: u8,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImmutablePathKey {
    pub(crate) allowed_dirs_digest: String,
    pub(crate) generation: u64,
    pub(crate) page_path: String,
    pub(crate) manifest_path: Option<String>,
    pub(crate) raw_path: Option<String>,
    pub(crate) policy_static_digest: String,
}

#[derive(Debug)]
struct BoundedLru<K, V> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    evictions: u64,
    entries: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K, V> BoundedLru<K, V>
where
    K: Eq + std::hash::Hash + Clone,
{
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            evictions: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get_cloned(&mut self, key: &K) -> Option<V>
    where
        V: Clone,
    {
        let val = self.entries.get(key).map(|(v, _)| v.clone())?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if self.max_entries == 0 || self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some((_, prev_bytes)) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
                self.evictions += 1;
            }
        }
        self.entries.insert(key.clone(), (val, bytes));
        self.order.push_back(key);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    fn remove(&mut self, key: &K) -> Option<V> {
        let (val, prev_bytes) = self.entries.remove(key)?;
        self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
        self.order.retain(|k| k != key);
        Some(val)
    }

    fn retain<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&K, &V) -> bool,
    {
        let mut total_bytes = 0usize;
        self.entries.retain(|k, (v, bytes)| {
            let keep = predicate(k, v);
            if keep {
                total_bytes = total_bytes.saturating_add(*bytes);
            }
            keep
        });
        let entries = &self.entries;
        self.order.retain(|k| entries.contains_key(k));
        self.total_bytes = total_bytes;
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Thread-safe bounded true-LRU verification caches held by [`MongrelKvConfig`].
#[derive(Debug)]
pub(crate) struct MongrelKvVerificationCaches {
    digest: Mutex<BoundedLru<VerificationDigestKey, VerifiedPageCacheEntry>>,
    immutable_paths: Mutex<BoundedLru<ImmutablePathKey, VerificationDigestKey>>,
    path_meta: Mutex<BoundedLru<PathMetaKey, PathMetaCacheEntry>>,
    immutable_generation: AtomicU64,
    digest_hits: AtomicU64,
    digest_misses: AtomicU64,
    immutable_path_hits: AtomicU64,
    immutable_path_misses: AtomicU64,
    stat_path_hits: AtomicU64,
    stat_path_misses: AtomicU64,
    stat_path_stale_evictions: AtomicU64,
    disk_reads: AtomicU64,
}

impl Default for MongrelKvVerificationCaches {
    fn default() -> Self {
        Self {
            digest: Mutex::new(BoundedLru::new(
                DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
                DEFAULT_DIGEST_CACHE_MAX_BYTES,
            )),
            immutable_paths: Mutex::new(BoundedLru::new(
                DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES,
                DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES,
            )),
            path_meta: Mutex::new(BoundedLru::new(
                DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
                DEFAULT_PATH_META_CACHE_MAX_BYTES,
            )),
            immutable_generation: AtomicU64::new(1),
            digest_hits: AtomicU64::new(0),
            digest_misses: AtomicU64::new(0),
            immutable_path_hits: AtomicU64::new(0),
            immutable_path_misses: AtomicU64::new(0),
            stat_path_hits: AtomicU64::new(0),
            stat_path_misses: AtomicU64::new(0),
            stat_path_stale_evictions: AtomicU64::new(0),
            disk_reads: AtomicU64::new(0),
        }
    }
}

impl MongrelKvVerificationCaches {
    pub(crate) fn immutable_generation(&self) -> u64 {
        self.immutable_generation.load(Ordering::Acquire)
    }

    pub(crate) fn invalidate_immutable_paths(&self) {
        self.immutable_generation.fetch_add(1, Ordering::AcqRel);
        let mut guard = self
            .immutable_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
        drop(guard);
        self.invalidate_path_meta();
    }

    pub(crate) fn invalidate_digest_cache(&self) {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn invalidate_path_meta(&self) {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    pub(crate) fn invalidate_path_meta_for_path(&self, page_path: &str) {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|k, _| {
            k.page_path != page_path
                && k.manifest_path.as_deref() != Some(page_path)
                && k.raw_path.as_deref() != Some(page_path)
        });
    }

    pub(crate) fn invalidate_path_meta_for_tenant(&self, tenant_id: &str) {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|k, _| k.tenant_id != tenant_id);
    }

    pub(crate) fn get_path_meta(&self, key: &PathMetaKey) -> Option<PathMetaCacheEntry> {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get_cloned(key)
    }

    pub(crate) fn insert_path_meta(&self, key: PathMetaKey, entry: PathMetaCacheEntry) {
        let est_bytes = 512
            + key.tenant_id.len()
            + key.page_path.len()
            + key.manifest_path.as_ref().map_or(0, String::len)
            + key.raw_path.as_ref().map_or(0, String::len)
            + if entry.manifest.is_some() { 1024 } else { 0 };
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, entry, est_bytes);
    }

    pub(crate) fn remove_path_meta(&self, key: &PathMetaKey) -> bool {
        let mut guard = self
            .path_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(key).is_some()
    }

    pub(crate) fn evict_stale_path_meta(&self, key: &PathMetaKey) {
        let removed = self.remove_path_meta(key);
        if removed {
            self.stat_path_stale_evictions
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_stat_path_hit(&self) {
        self.stat_path_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_stat_path_miss(&self) {
        self.stat_path_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_disk_read(&self) {
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn get_digest_hit_only(
        &self,
        key: &VerificationDigestKey,
    ) -> Option<VerifiedPageCacheEntry> {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.get_cloned(key);
        drop(guard);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn get_by_digest(
        &self,
        key: &VerificationDigestKey,
    ) -> Option<VerifiedPageCacheEntry> {
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = guard.get_cloned(key);
        drop(guard);
        if hit.is_some() {
            self.digest_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.digest_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    pub(crate) fn insert_digest(
        &self,
        key: VerificationDigestKey,
        entry: VerifiedPageCacheEntry,
    ) {
        let bytes = entry.bytes;
        let mut guard = self
            .digest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, entry, bytes);
    }

    pub(crate) fn get_immutable_path(
        &self,
        key: &ImmutablePathKey,
    ) -> Option<VerifiedPageCacheEntry> {
        let digest_key = {
            let mut guard = self
                .immutable_paths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get_cloned(key)
        };
        let Some(dkey) = digest_key else {
            self.immutable_path_misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let entry = {
            let mut guard = self
                .digest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get_cloned(&dkey)
        };
        if entry.is_some() {
            self.immutable_path_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.immutable_path_misses.fetch_add(1, Ordering::Relaxed);
        }
        entry
    }

    pub(crate) fn insert_immutable_path(
        &self,
        key: ImmutablePathKey,
        digest_key: VerificationDigestKey,
    ) {
        let est_bytes = 512
            + key.page_path.len()
            + key.manifest_path.as_ref().map_or(0, String::len)
            + key.raw_path.as_ref().map_or(0, String::len);
        let mut guard = self
            .immutable_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key, digest_key, est_bytes);
    }

    pub(crate) fn stats(&self) -> MongrelKvCacheStats {
        let (digest_entries, digest_bytes) = {
            let guard = self
                .digest
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (guard.len(), guard.total_bytes)
        };
        let immutable_path_entries = {
            let guard = self
                .immutable_paths
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.len()
        };
        let path_meta_entries = {
            let guard = self
                .path_meta
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.len()
        };
        MongrelKvCacheStats {
            digest_hits: self.digest_hits.load(Ordering::Relaxed),
            digest_misses: self.digest_misses.load(Ordering::Relaxed),
            immutable_path_hits: self.immutable_path_hits.load(Ordering::Relaxed),
            immutable_path_misses: self.immutable_path_misses.load(Ordering::Relaxed),
            stat_path_hits: self.stat_path_hits.load(Ordering::Relaxed),
            stat_path_misses: self.stat_path_misses.load(Ordering::Relaxed),
            stat_path_stale_evictions: self.stat_path_stale_evictions.load(Ordering::Relaxed),
            disk_reads: self.disk_reads.load(Ordering::Relaxed),
            digest_entries,
            digest_bytes,
            immutable_path_entries,
            path_meta_entries,
        }
    }
}

/// Deterministic SHA-256 over all static server policy knobs (including `sha256(hmac_key)`)
/// so cloned/mutated `MongrelKvConfig` instances never share stale cache entries.
pub(crate) fn compute_policy_static_digest(config: &MongrelKvConfig) -> String {
    let pol = &config.security_policy;
    let mut buf = Vec::with_capacity(256);
    let push_opt = |b: &mut Vec<u8>, s: Option<&str>| match s {
        Some(v) => {
            b.push(1);
            b.extend_from_slice(v.trim().to_ascii_lowercase().as_bytes());
            b.push(0);
        }
        None => b.push(0),
    };
    match pol.expected_crc32 {
        Some(c) => {
            buf.push(1);
            buf.extend_from_slice(&c.to_le_bytes());
        }
        None => buf.push(0),
    }
    push_opt(&mut buf, pol.expected_sha256.as_deref());
    push_opt(&mut buf, pol.expected_system_prompt_sha256.as_deref());
    push_opt(&mut buf, pol.expected_base_fingerprint.as_deref());
    buf.push(match pol.expected_is_oscar_rv_folded {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    });
    push_opt(&mut buf, pol.expected_model_fingerprint.as_deref());
    push_opt(&mut buf, pol.expected_tokenizer_fingerprint.as_deref());
    push_opt(&mut buf, pol.expected_adapter_fingerprint.as_deref());
    push_opt(&mut buf, pol.expected_prefix_token_sha256.as_deref());
    match pol.manifest_hmac_key.as_deref() {
        Some(k) => {
            buf.push(1);
            buf.extend_from_slice(sha256_hex(k).as_bytes());
            buf.push(0);
        }
        None => buf.push(0),
    }
    for flag in [
        pol.require_manifest,
        pol.require_system_prompt_sha256,
        pol.require_base_fingerprint,
        pol.require_checksum,
        pol.require_complete_hybrid_contract,
        config.allow_sparse_swa_compaction,
    ] {
        buf.push(u8::from(flag));
    }
    match pol.expected_principal_scope {
        Some((t, p)) => {
            buf.push(1);
            buf.extend_from_slice(&t.to_le_bytes());
            buf.extend_from_slice(&p.to_le_bytes());
        }
        None => buf.push(0),
    }
    for opt_u64 in [pol.min_policy_generation, pol.min_transaction_generation] {
        match opt_u64 {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&v.to_le_bytes());
            }
            None => buf.push(0),
        }
    }
    match pol.current_unix_ts {
        Some(ts) => {
            buf.push(1);
            buf.extend_from_slice(&ts.to_le_bytes());
        }
        None => buf.push(0),
    }
    sha256_hex(&buf)
}

pub(crate) fn compute_allowed_dirs_digest(dirs: &[std::path::PathBuf]) -> String {
    let mut buf = Vec::new();
    for d in dirs {
        buf.extend_from_slice(d.to_string_lossy().as_bytes());
        buf.push(0);
    }
    sha256_hex(&buf)
}

/// Shared fail-closed per-request constraint enforcement & isolation-salt derivation for
/// cached verification entries and lightweight stat-verified path-metadata entries.
pub(crate) fn validate_cached_meta_for_request(
    config: &MongrelKvConfig,
    request: &PageLoadRequest<'_>,
    format_tag: u8,
    pinned_sha256: &str,
    pinned_crc32: u32,
    manifest: Option<&MemoryPageManifest>,
) -> Result<(u32, String), MongrelKvError> {
    if request.enable_thinking {
        return Err(MongrelKvError::Security(
            "enable_thinking=true is forbidden with MongrelKV injection (fail-closed)".into(),
        ));
    }
    if matches!(format_tag, FORMAT_TAG_MHSP | FORMAT_TAG_CHSP) && request.pos_offset != 0 {
        let label = if format_tag == FORMAT_TAG_MHSP {
            "MHSP"
        } else {
            "CHSP"
        };
        return Err(MongrelKvError::Validation(format!(
            "{label} hybrid state pages require pos_offset=0, got {}",
            request.pos_offset
        )));
    }
    let pol = &config.security_policy;
    if let Some(req_crc) = request.expected_crc32 {
        if let Some(pol_crc) = pol.expected_crc32 {
            if pol_crc != req_crc {
                return Err(MongrelKvError::Security(
                    "request expected_crc32 conflicts with server policy".into(),
                ));
            }
        }
        if pinned_crc32 != req_crc {
            return Err(MongrelKvError::Security(format!(
                "page CRC32 mismatch: actual 0x{pinned_crc32:08x} != expected 0x{req_crc:08x}"
            )));
        }
    }
    if let Some(req_sha) = request.expected_sha256 {
        let req_norm = req_sha.trim().to_ascii_lowercase();
        if let Some(ref pol_sha) = pol.expected_sha256 {
            if !constant_time_eq(
                pol_sha.trim().to_ascii_lowercase().as_bytes(),
                req_norm.as_bytes(),
            ) {
                return Err(MongrelKvError::Security(
                    "request expected_sha256 conflicts with server policy".into(),
                ));
            }
        }
        if !constant_time_eq(pinned_sha256.as_bytes(), req_norm.as_bytes()) {
            return Err(MongrelKvError::Security(
                "page SHA-256 digest mismatch".into(),
            ));
        }
    }

    // Re-check manifest validity window against live/configured timestamp.
    if let Some(m) = manifest {
        let check_ts = pol.current_unix_ts.or_else(|| {
            if m.valid_from_ts > 0 || m.valid_to_ts > 0 {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .ok()
                    .and_then(|d| i64::try_from(d.as_secs()).ok())
            } else {
                None
            }
        });
        if let Some(now_ts) = check_ts {
            if pol.current_unix_ts.is_some()
                && (now_ts < m.valid_from_ts || (m.valid_to_ts > 0 && now_ts > m.valid_to_ts))
            {
                return Err(MongrelKvError::Security(format!(
                    "manifest validity window [{}, {}] excludes timestamp {now_ts}",
                    m.valid_from_ts, m.valid_to_ts
                )));
            }
        }

        // Re-check request system_prompt_sha256 against manifest provenance.
        if let Some(req_sys) = request.request_system_prompt_sha256 {
            if let Some(m_sys) = m.system_prompt_sha256.as_deref() {
                if !constant_time_eq(
                    req_sys.trim().to_ascii_lowercase().as_bytes(),
                    m_sys.trim().to_ascii_lowercase().as_bytes(),
                ) {
                    return Err(MongrelKvError::Security(
                        "request system_prompt_sha256 does not match manifest".into(),
                    ));
                }
            }
        }
        // Re-check request base_fingerprint against manifest provenance.
        if let Some(req_bfp) = request.request_base_fingerprint {
            if let Some(vo) = m
                .base_fingerprint
                .as_ref()
                .and_then(|b| b.vo_basis_sha256.as_deref())
            {
                if !constant_time_eq(
                    req_bfp.trim().to_ascii_lowercase().as_bytes(),
                    vo.trim().to_ascii_lowercase().as_bytes(),
                ) {
                    return Err(MongrelKvError::Security(
                        "request base_fingerprint does not match manifest vo_basis_sha256".into(),
                    ));
                }
            }
        }
    }

    let captured_token_origin = match (
        request.captured_token_origin,
        manifest.and_then(|m| m.captured_token_origin),
    ) {
        (Some(req_origin), Some(man_origin)) if req_origin != man_origin => {
            return Err(MongrelKvError::Security(format!(
                "request captured_token_origin ({req_origin}) disagrees with manifest ({man_origin})"
            )));
        }
        (Some(origin), _) | (None, Some(origin)) => origin,
        (None, None) => 0,
    };
    if matches!(format_tag, FORMAT_TAG_MHSP | FORMAT_TAG_CHSP) && captured_token_origin != 0 {
        let label = if format_tag == FORMAT_TAG_MHSP {
            "MHSP"
        } else {
            "CHSP"
        };
        return Err(MongrelKvError::Validation(format!(
            "{label} pages require captured_token_origin=0, got {captured_token_origin}"
        )));
    }

    let effective_sys = manifest
        .and_then(|m| m.system_prompt_sha256.as_deref())
        .or(request.request_system_prompt_sha256)
        .or(pol.expected_system_prompt_sha256.as_deref());
    let effective_bfp = manifest
        .and_then(|m| m.base_fingerprint.as_ref())
        .and_then(|b| b.vo_basis_sha256.as_deref())
        .or(request.request_base_fingerprint)
        .or(pol.expected_base_fingerprint.as_deref());

    let isolation_salt = try_compute_prefix_cache_isolation_salt(
        request.tenant_id,
        &[pinned_sha256],
        effective_sys,
        effective_bfp,
        request.pos_offset,
    )?;

    Ok((captured_token_origin, isolation_salt))
}

/// Re-enforces every per-request security constraint on a cache hit and derives a fresh
/// tenant/offset-bound `isolation_salt` without re-parsing or copying page bytes.
pub(crate) fn materialize_verified_payload_from_cache(
    config: &MongrelKvConfig,
    request: &PageLoadRequest<'_>,
    cached: VerifiedPageCacheEntry,
) -> Result<VerifiedMongrelKvPayload, MongrelKvError> {
    let (captured_token_origin, isolation_salt) = validate_cached_meta_for_request(
        config,
        request,
        cached.format_tag,
        &cached.pinned_sha256,
        cached.pinned_crc32,
        cached.manifest.as_ref(),
    )?;

    Ok(VerifiedMongrelKvPayload {
        page_bytes: cached.page_bytes,
        pinned_sha256: cached.pinned_sha256,
        pinned_crc32: cached.pinned_crc32,
        pos_offset: request.pos_offset,
        captured_token_origin,
        allow_sparse_swa_compaction: config.allow_sparse_swa_compaction,
        isolation_salt,
        n_tokens: cached.n_tokens,
        format_tag: cached.format_tag,
    })
}

pub(crate) struct ConfinedBundleWithIds {
    pub(crate) page_bytes: Vec<u8>,
    pub(crate) manifest_bytes: Option<Vec<u8>>,
    pub(crate) raw_bytes: Option<Vec<u8>>,
    /// Present only when EVERY file in the bundle passed pre-read == post-read `fstat(fd)`
    /// identity verification (so torn mid-read writes can never poison `path_meta`).
    pub(crate) stable_bundle_id: Option<BundleStatIdentity>,
}

fn validate_confined_path_str<'a>(raw_path: &'a Path) -> Result<&'a str, MongrelKvError> {
    let path_str = raw_path
        .to_str()
        .ok_or_else(|| MongrelKvError::Security("path is not valid UTF-8".into()))?;
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.contains('\\')
        || path_str.starts_with('~')
        || path_str.ends_with('/')
    {
        return Err(MongrelKvError::Security(format!(
            "invalid confined path '{path_str}'"
        )));
    }
    Ok(path_str)
}

fn validate_relative_components<'a>(
    rel_str: &'a str,
    label: &str,
) -> Result<Vec<&'a str>, MongrelKvError> {
    if rel_str.is_empty()
        || rel_str.contains('\0')
        || rel_str.contains('\\')
        || rel_str.starts_with('/')
        || rel_str.ends_with('/')
    {
        return Err(MongrelKvError::Security(format!(
            "invalid confined relative path '{label}'"
        )));
    }
    let mut parts = Vec::new();
    for seg in rel_str.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(MongrelKvError::Security(format!(
                "disallowed path segment '{seg}' in '{label}'"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(MongrelKvError::Security(format!(
            "confined path '{label}' has no filename"
        )));
    }
    Ok(parts)
}

#[cfg(unix)]
mod confined_unix {
    use super::{
        BundleStatIdentity, ConfinedBundleWithIds, FileStatIdentity, MongrelKvError,
        validate_confined_path_str, validate_relative_components,
    };
    use mongrelkv::MAX_MANIFEST_BYTES;
    use std::ffi::CString;
    use std::fs::File;
    use std::io::Read as _;
    use std::os::unix::ffi::OsStrExt as _;
    use std::os::unix::io::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::path::{Path, PathBuf};

    fn stat_to_identity(st: &libc::stat, max_bytes: usize, label: &str) -> Result<FileStatIdentity, MongrelKvError> {
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return Err(MongrelKvError::Security(format!(
                "confined leaf '{label}' is not a regular file"
            )));
        }
        if st.st_size < 0 || (st.st_size as u64) > (max_bytes as u64) {
            return Err(MongrelKvError::Security(format!(
                "file '{label}' size {} exceeds max_bytes={max_bytes}",
                st.st_size
            )));
        }
        Ok(FileStatIdentity {
            dev: st.st_dev as u64,
            ino: st.st_ino as u64,
            size: st.st_size as u64,
            mtime_sec: st.st_mtime as i64,
            mtime_nsec: st.st_mtime_nsec as i64,
            ctime_sec: st.st_ctime as i64,
            ctime_nsec: st.st_ctime_nsec as i64,
        })
    }

    fn open_confined_parent_in_root(
        root: &Path,
        parts: &[&str],
    ) -> Result<Option<(OwnedFd, String)>, MongrelKvError> {
        if parts.is_empty() {
            return Ok(None);
        }
        let c_root = CString::new(root.as_os_str().as_bytes())
            .map_err(|_| MongrelKvError::Security("allowed_dir contains NUL byte".into()))?;
        let dir_flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
        // SAFETY: `c_root` is NUL-terminated; flags contain no O_CREAT.
        let root_fd = unsafe { libc::open(c_root.as_ptr(), dir_flags) };
        if root_fd < 0 {
            return Ok(None);
        }
        // SAFETY: `root_fd >= 0` is a newly opened valid file descriptor.
        let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_fd) };

        for &part in &parts[..parts.len() - 1] {
            let c_part = CString::new(part.as_bytes())
                .map_err(|_| MongrelKvError::Security("path component contains NUL byte".into()))?;
            // SAFETY: `cur_fd` is a valid directory fd and `c_part` is NUL-terminated.
            let next_fd = unsafe {
                libc::openat(
                    cur_fd.as_raw_fd(),
                    c_part.as_ptr(),
                    dir_flags | libc::O_NOFOLLOW,
                )
            };
            if next_fd < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOENT) {
                    return Ok(None);
                }
                return Err(MongrelKvError::Security(format!(
                    "confined traversal failed at component '{part}': {err}"
                )));
            }
            // SAFETY: `next_fd >= 0` is a newly opened valid file descriptor.
            cur_fd = unsafe { OwnedFd::from_raw_fd(next_fd) };
        }
        Ok(Some((cur_fd, parts[parts.len() - 1].to_string())))
    }

    fn stat_leaf_in_dirfd(
        parent_fd: &OwnedFd,
        leaf: &str,
        max_bytes: usize,
    ) -> Result<Option<FileStatIdentity>, MongrelKvError> {
        let c_leaf = CString::new(leaf.as_bytes())
            .map_err(|_| MongrelKvError::Security("leaf filename contains NUL byte".into()))?;
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `parent_fd` is a valid dirfd, `c_leaf` is NUL-terminated, `st` is valid.
        let rc = unsafe {
            libc::fstatat(
                parent_fd.as_raw_fd(),
                c_leaf.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(MongrelKvError::Security(format!(
                "confined stat failed at leaf '{leaf}': {err}"
            )));
        }
        stat_to_identity(&st, max_bytes, leaf).map(Some)
    }

    fn read_leaf_in_dirfd_with_id(
        parent_fd: &OwnedFd,
        leaf: &str,
        max_bytes: usize,
    ) -> Result<Option<(Vec<u8>, Option<FileStatIdentity>)>, MongrelKvError> {
        let c_leaf = CString::new(leaf.as_bytes())
            .map_err(|_| MongrelKvError::Security("leaf filename contains NUL byte".into()))?;
        let leaf_flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
        // SAFETY: `parent_fd` is a valid dirfd and `c_leaf` is NUL-terminated.
        let leaf_fd = unsafe { libc::openat(parent_fd.as_raw_fd(), c_leaf.as_ptr(), leaf_flags) };
        if leaf_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(MongrelKvError::Security(format!(
                "confined open failed at leaf '{leaf}': {err}"
            )));
        }
        // SAFETY: `leaf_fd >= 0` is a newly opened valid file descriptor.
        let file = unsafe { File::from_raw_fd(leaf_fd) };
        let mut st_pre: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `file.as_raw_fd()` is valid and `st_pre` is writable.
        if unsafe { libc::fstat(file.as_raw_fd(), &mut st_pre) } < 0 {
            let err = std::io::Error::last_os_error();
            return Err(MongrelKvError::Security(format!(
                "pre-read fstat failed at leaf '{leaf}': {err}"
            )));
        }
        let id_pre = stat_to_identity(&st_pre, max_bytes, leaf)?;
        let limit = (max_bytes as u64).saturating_add(1);
        let mut buf = Vec::with_capacity(id_pre.size.min(max_bytes as u64) as usize);
        (&file)
            .take(limit)
            .read_to_end(&mut buf)
            .map_err(|e| MongrelKvError::Security(format!("I/O error reading '{leaf}': {e}")))?;
        if buf.len() > max_bytes {
            return Err(MongrelKvError::Security(format!(
                "file '{leaf}' exceeded max_bytes={max_bytes} while reading"
            )));
        }
        let mut st_post: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `file.as_raw_fd()` is still open and `st_post` is writable.
        if unsafe { libc::fstat(file.as_raw_fd(), &mut st_post) } < 0 {
            let err = std::io::Error::last_os_error();
            return Err(MongrelKvError::Security(format!(
                "post-read fstat failed at leaf '{leaf}': {err}"
            )));
        }
        let stable_id = match stat_to_identity(&st_post, max_bytes, leaf) {
            Ok(id_post) if id_post == id_pre && (buf.len() as u64) == id_post.size => Some(id_post),
            _ => None,
        };
        Ok(Some((buf, stable_id)))
    }

    fn resolve_confined_parent(
        raw_path: &Path,
        allowed_dirs: &[PathBuf],
    ) -> Result<(OwnedFd, String), MongrelKvError> {
        if allowed_dirs.is_empty() {
            return Err(MongrelKvError::Security(
                "disk page loading disabled: allowed_dirs is empty".into(),
            ));
        }
        let path_str = validate_confined_path_str(raw_path)?;
        if raw_path.is_absolute() {
            for allowed in allowed_dirs {
                let mut candidates = vec![allowed.clone()];
                if let Ok(c) = std::fs::canonicalize(allowed) {
                    if c != *allowed {
                        candidates.push(c);
                    }
                }
                for root in &candidates {
                    if let Ok(rel) = raw_path.strip_prefix(root) {
                        let rel_s = rel.to_str().ok_or_else(|| {
                            MongrelKvError::Security("relative path is not valid UTF-8".into())
                        })?;
                        let parts = validate_relative_components(rel_s, path_str)?;
                        if let Some(found) = open_confined_parent_in_root(allowed, &parts)? {
                            // Ensure the leaf actually exists in this allowed root before picking it
                            // when multiple allowed_dirs share a prefix or hierarchy.
                            let c_leaf = CString::new(found.1.as_bytes()).map_err(|_| {
                                MongrelKvError::Security("leaf filename contains NUL byte".into())
                            })?;
                            let mut st: libc::stat = unsafe { std::mem::zeroed() };
                            let rc = unsafe {
                                libc::fstatat(
                                    found.0.as_raw_fd(),
                                    c_leaf.as_ptr(),
                                    &mut st,
                                    libc::AT_SYMLINK_NOFOLLOW,
                                )
                            };
                            if rc == 0 {
                                return Ok(found);
                            }
                            let err = std::io::Error::last_os_error();
                            if err.raw_os_error() != Some(libc::ENOENT) {
                                return Err(MongrelKvError::Security(format!(
                                    "confined stat failed at leaf '{}': {err}",
                                    found.1
                                )));
                            }
                        }
                    }
                }
            }
            return Err(MongrelKvError::Security(format!(
                "path '{path_str}' escapes or is not found inside allowed_dirs"
            )));
        }

        let parts = validate_relative_components(path_str, path_str)?;
        for allowed in allowed_dirs {
            if let Some(found) = open_confined_parent_in_root(allowed, &parts)? {
                let c_leaf = CString::new(found.1.as_bytes()).map_err(|_| {
                    MongrelKvError::Security("leaf filename contains NUL byte".into())
                })?;
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                let rc = unsafe {
                    libc::fstatat(
                        found.0.as_raw_fd(),
                        c_leaf.as_ptr(),
                        &mut st,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if rc == 0 {
                    return Ok(found);
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::ENOENT) {
                    return Err(MongrelKvError::Security(format!(
                        "confined stat failed at leaf '{}': {err}",
                        found.1
                    )));
                }
            }
        }
        Err(MongrelKvError::Security(format!(
            "path '{path_str}' not found inside allowed_dirs"
        )))
    }

    pub(crate) fn stat_confined_page_bundle_with_explicit(
        page_path: &Path,
        manifest_path: Option<&Path>,
        raw_path: Option<&Path>,
        allowed_dirs: &[PathBuf],
        max_page_bytes: usize,
    ) -> Result<BundleStatIdentity, MongrelKvError> {
        let (parent_fd, leaf) = resolve_confined_parent(page_path, allowed_dirs)?;
        let page = stat_leaf_in_dirfd(&parent_fd, &leaf, max_page_bytes)?.ok_or_else(|| {
            MongrelKvError::Security(format!(
                "path '{}' not found inside allowed_dirs",
                page_path.display()
            ))
        })?;

        let stem = Path::new(&leaf)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&leaf);

        let raw = match raw_path {
            Some(explicit) => {
                let (r_parent, r_leaf) = resolve_confined_parent(explicit, allowed_dirs)?;
                Some(
                    stat_leaf_in_dirfd(&r_parent, &r_leaf, max_page_bytes)?.ok_or_else(|| {
                        MongrelKvError::Security(format!(
                            "raw path '{}' not found inside allowed_dirs",
                            explicit.display()
                        ))
                    })?,
                )
            }
            None => stat_leaf_in_dirfd(&parent_fd, &format!("{stem}.raw"), max_page_bytes)?,
        };

        let manifest = match manifest_path {
            Some(explicit) => {
                let (m_parent, m_leaf) = resolve_confined_parent(explicit, allowed_dirs)?;
                Some(
                    stat_leaf_in_dirfd(&m_parent, &m_leaf, MAX_MANIFEST_BYTES)?.ok_or_else(
                        || {
                            MongrelKvError::Security(format!(
                                "manifest path '{}' not found inside allowed_dirs",
                                explicit.display()
                            ))
                        },
                    )?,
                )
            }
            None => {
                let primary = format!("{stem}.manifest.json");
                let fallback = format!("{leaf}.manifest.json");
                match stat_leaf_in_dirfd(&parent_fd, &primary, MAX_MANIFEST_BYTES)? {
                    Some(id) => Some(id),
                    None => stat_leaf_in_dirfd(&parent_fd, &fallback, MAX_MANIFEST_BYTES)?,
                }
            }
        };

        Ok(BundleStatIdentity {
            page,
            manifest,
            raw,
        })
    }

    pub(crate) fn read_confined_page_bundle_with_ids(
        page_path: &Path,
        manifest_path: Option<&Path>,
        raw_path: Option<&Path>,
        allowed_dirs: &[PathBuf],
        max_page_bytes: usize,
    ) -> Result<ConfinedBundleWithIds, MongrelKvError> {
        let (parent_fd, leaf) = resolve_confined_parent(page_path, allowed_dirs)?;
        let (page_bytes, page_id) =
            read_leaf_in_dirfd_with_id(&parent_fd, &leaf, max_page_bytes)?.ok_or_else(|| {
                MongrelKvError::Security(format!(
                    "path '{}' not found inside allowed_dirs",
                    page_path.display()
                ))
            })?;

        let stem = Path::new(&leaf)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&leaf);

        let mut all_stable = page_id.is_some();

        let (raw_bytes, raw_id) = match raw_path {
            Some(explicit) => {
                let (r_parent, r_leaf) = resolve_confined_parent(explicit, allowed_dirs)?;
                let (bytes, id) = read_leaf_in_dirfd_with_id(&r_parent, &r_leaf, max_page_bytes)?
                    .ok_or_else(|| {
                        MongrelKvError::Security(format!(
                            "raw path '{}' not found inside allowed_dirs",
                            explicit.display()
                        ))
                    })?;
                if id.is_none() {
                    all_stable = false;
                }
                (Some(bytes), id)
            }
            None => match read_leaf_in_dirfd_with_id(
                &parent_fd,
                &format!("{stem}.raw"),
                max_page_bytes,
            )? {
                Some((bytes, id)) => {
                    if id.is_none() {
                        all_stable = false;
                    }
                    (Some(bytes), id)
                }
                None => (None, None),
            },
        };

        let (manifest_bytes, manifest_id) = match manifest_path {
            Some(explicit) => {
                let (m_parent, m_leaf) = resolve_confined_parent(explicit, allowed_dirs)?;
                let (bytes, id) =
                    read_leaf_in_dirfd_with_id(&m_parent, &m_leaf, MAX_MANIFEST_BYTES)?
                        .ok_or_else(|| {
                            MongrelKvError::Security(format!(
                                "manifest path '{}' not found inside allowed_dirs",
                                explicit.display()
                            ))
                        })?;
                if id.is_none() {
                    all_stable = false;
                }
                (Some(bytes), id)
            }
            None => {
                let primary = format!("{stem}.manifest.json");
                let fallback = format!("{leaf}.manifest.json");
                match read_leaf_in_dirfd_with_id(&parent_fd, &primary, MAX_MANIFEST_BYTES)? {
                    Some((bytes, id)) => {
                        if id.is_none() {
                            all_stable = false;
                        }
                        (Some(bytes), id)
                    }
                    None => match read_leaf_in_dirfd_with_id(
                        &parent_fd,
                        &fallback,
                        MAX_MANIFEST_BYTES,
                    )? {
                        Some((bytes, id)) => {
                            if id.is_none() {
                                all_stable = false;
                            }
                            (Some(bytes), id)
                        }
                        None => (None, None),
                    },
                }
            }
        };

        let stable_bundle_id = if all_stable {
            page_id.map(|page| BundleStatIdentity {
                page,
                manifest: manifest_id,
                raw: raw_id,
            })
        } else {
            None
        };

        Ok(ConfinedBundleWithIds {
            page_bytes,
            manifest_bytes,
            raw_bytes,
            stable_bundle_id,
        })
    }
}

pub(crate) fn stat_confined_page_bundle_with_explicit(
    page_path: &Path,
    manifest_path: Option<&Path>,
    raw_path: Option<&Path>,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
) -> Result<BundleStatIdentity, MongrelKvError> {
    #[cfg(unix)]
    {
        confined_unix::stat_confined_page_bundle_with_explicit(
            page_path,
            manifest_path,
            raw_path,
            allowed_dirs,
            max_page_bytes,
        )
    }
    #[cfg(not(unix))]
    {
        let _ = (page_path, manifest_path, raw_path, allowed_dirs, max_page_bytes);
        Err(MongrelKvError::Security(
            "descriptor-pinned O_NOFOLLOW confinement requires a POSIX platform".into(),
        ))
    }
}

pub(crate) fn read_confined_page_bundle_with_ids(
    page_path: &Path,
    manifest_path: Option<&Path>,
    raw_path: Option<&Path>,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
) -> Result<ConfinedBundleWithIds, MongrelKvError> {
    #[cfg(unix)]
    {
        confined_unix::read_confined_page_bundle_with_ids(
            page_path,
            manifest_path,
            raw_path,
            allowed_dirs,
            max_page_bytes,
        )
    }
    #[cfg(not(unix))]
    {
        let _ = (page_path, manifest_path, raw_path, allowed_dirs, max_page_bytes);
        Err(MongrelKvError::Security(
            "descriptor-pinned O_NOFOLLOW confinement requires a POSIX platform".into(),
        ))
    }
}

/// Telemetry for `StateStore`'s pinned staging transfer batcher and bounded device hydrated cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MongrelKvDeviceCacheStats {
    pub device_cache_hits: u64,
    pub device_cache_misses: u64,
    pub device_cache_evictions: u64,
    pub device_cache_entries: usize,
    pub device_cache_bytes: usize,
    pub batched_transfer_batches: u64,
    pub batched_transfer_runs: u64,
    pub fallback_host_writes: u64,
    pub warmed_up: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HydratedDeviceCacheKey {
    pub(crate) pinned_sha256: String,
    pub(crate) pinned_crc32: u32,
    pub(crate) format_tag: u8,
    pub(crate) delta_pos: i128,
    pub(crate) allow_sparse_swa_compaction: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedPlaneSlice {
    pub(crate) domain: HistoryDomainId,
    pub(crate) region: usize,
    pub(crate) row_bytes: usize,
    pub(crate) rows: usize,
    pub(crate) byte_offset: u64,
    #[allow(dead_code)]
    pub(crate) byte_len: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedRecurrentSlice {
    pub(crate) component_index: usize,
    pub(crate) byte_offset: u64,
    pub(crate) byte_len: usize,
}

#[derive(Clone)]
pub(crate) enum HydratedDeviceBacking {
    /// Device-resident packed buffer copied straight into private target slabs via D2D `Transfer`.
    DeviceTensor(Tensor),
    /// Host fallback when `Transfer` is unavailable (`InPlace` on Metal or confined charges).
    HostBytes(Arc<[u8]>),
}

#[derive(Clone)]
pub(crate) struct CachedHydratedDevicePage {
    pub(crate) format: PageFormat,
    pub(crate) total_tokens: usize,
    pub(crate) hydrated_layers: Vec<u16>,
    pub(crate) domain_row_counts: Vec<usize>,
    pub(crate) skipped_swa_domains: Vec<HistoryDomainId>,
    pub(crate) needs_recurrent_bank: bool,
    pub(crate) prefix_tokens: Option<Vec<u32>>,
    pub(crate) is_pure_global_mkkv: bool,
    pub(crate) plane_slices: Vec<CachedPlaneSlice>,
    pub(crate) recurrent_slices: Vec<CachedRecurrentSlice>,
    pub(crate) backing: HydratedDeviceBacking,
    pub(crate) total_bytes: usize,
}

/// Per-`StateStore` lazy runtime holding the `seismic::Transfer` queue, reusable pinned host
/// staging slab (`<= 64 MiB`), and bounded true-LRU device hydrated cache (`<= 2 GiB`).
///
/// Allocates **0 bytes** on `StateStore::new` so standard non-MongrelKV stores and memory
/// ledger tallies are 100% unaffected.
pub(crate) struct MongrelKvDeviceRuntime {
    transfer: Option<Result<Transfer, ()>>,
    staging_slab: Option<(Tensor, usize)>,
    device_cache: BoundedLru<HydratedDeviceCacheKey, CachedHydratedDevicePage>,
    device_cache_hits: u64,
    device_cache_misses: u64,
    batched_transfer_batches: u64,
    batched_transfer_runs: u64,
    fallback_host_writes: u64,
    warmed_up: bool,
}

impl MongrelKvDeviceRuntime {
    pub(crate) fn new() -> Self {
        Self {
            transfer: None,
            staging_slab: None,
            device_cache: BoundedLru::new(
                DEFAULT_DEVICE_HYDRATED_CACHE_MAX_ENTRIES,
                DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES,
            ),
            device_cache_hits: 0,
            device_cache_misses: 0,
            batched_transfer_batches: 0,
            batched_transfer_runs: 0,
            fallback_host_writes: 0,
            warmed_up: false,
        }
    }

    pub(crate) fn stats(&self) -> MongrelKvDeviceCacheStats {
        MongrelKvDeviceCacheStats {
            device_cache_hits: self.device_cache_hits,
            device_cache_misses: self.device_cache_misses,
            device_cache_evictions: self.device_cache.evictions,
            device_cache_entries: self.device_cache.len(),
            device_cache_bytes: self.device_cache.total_bytes,
            batched_transfer_batches: self.batched_transfer_batches,
            batched_transfer_runs: self.batched_transfer_runs,
            fallback_host_writes: self.fallback_host_writes,
            warmed_up: self.warmed_up,
        }
    }

    pub(crate) fn clear_caches(&mut self) {
        self.device_cache.clear();
        self.staging_slab = None;
    }

    pub(crate) fn contains_cached(&self, key: &HydratedDeviceCacheKey) -> bool {
        self.device_cache.contains_key(key)
    }

    pub(crate) fn lookup_hit_only(
        &mut self,
        key: &HydratedDeviceCacheKey,
    ) -> Option<CachedHydratedDevicePage> {
        let hit = self.device_cache.get_cloned(key);
        if hit.is_some() {
            self.device_cache_hits += 1;
        }
        hit
    }

    pub(crate) fn get_cached(
        &mut self,
        key: &HydratedDeviceCacheKey,
    ) -> Option<CachedHydratedDevicePage> {
        let hit = self.device_cache.get_cloned(key);
        if hit.is_some() {
            self.device_cache_hits += 1;
        } else {
            self.device_cache_misses += 1;
        }
        hit
    }

    pub(crate) fn insert_cached(
        &mut self,
        key: HydratedDeviceCacheKey,
        entry: CachedHydratedDevicePage,
    ) {
        let bytes = entry.total_bytes;
        self.device_cache.insert(key, entry, bytes);
    }

    fn ensure_transfer(&mut self, device: &Device) -> Option<Transfer> {
        if self.transfer.is_none() {
            self.transfer = Some(match Transfer::new(device) {
                Ok(t) => Ok(t),
                Err(TransferError::InPlace) | Err(_) => Err(()),
            });
        }
        self.transfer.as_ref().and_then(|res| res.as_ref().ok()).cloned()
    }

    fn ensure_staging_slab(
        &mut self,
        charges: &seismic::Charges,
        needed_bytes: usize,
    ) -> Option<Tensor> {
        let target = needed_bytes.max(4096).next_multiple_of(4096);
        if target > DEFAULT_STAGING_SLAB_MAX_BYTES {
            return None;
        }
        if let Some((ref slab, cap)) = self.staging_slab {
            if cap >= target {
                return Some(slab.clone());
            }
        }
        if charges.entry(Contract::Shared).is_none() {
            return None;
        }
        // Drop previous smaller slab before allocating a larger one so peak pinned RAM stays bounded.
        self.staging_slab = None;
        let words = (target / 4) as u64;
        let slab = Tensor::shared(charges, Element::dense(DType::U32), &[words]).ok()?;
        self.staging_slab = Some((slab.clone(), target));
        Some(slab)
    }

    /// Startup warmup hook (Issue 11): eagerly initializes the `seismic::Transfer` queue and
    /// exercises a transient 4 KiB pinned -> device copy so Request 0 never pays cold
    /// transfer-stream, pinned-allocator, or driver setup latency while leaving net live
    /// memory allocations at 0 bytes after warmup returns.
    pub(crate) fn warmup(&mut self, device: &Device, charges: &seismic::Charges) {
        if self.warmed_up {
            return;
        }
        if let Some(transfer) = self.ensure_transfer(device) {
            if charges.entry(Contract::Shared).is_some()
                && charges.entry(Contract::DeviceOnly).is_some()
            {
                if let (Ok(slab), Ok(dst)) = (
                    Tensor::shared(charges, Element::dense(DType::U32), &[1024u64]),
                    Tensor::zeros(charges, Element::dense(DType::U32), &[1024u64]),
                ) {
                    let zeros = [0u8; 4096];
                    // SAFETY: `slab` was created via `Tensor::shared` and has no in-flight DMA.
                    if unsafe { slab.write_shared(0, &zeros) }.is_ok() {
                        let items = [TransferItem::Run(TransferRun {
                            source: &slab,
                            source_offset: 0,
                            destination: &dst,
                            destination_offset: 0,
                            bytes: 4096,
                        })];
                        if let Ok(batch) = transfer.copy(&items) {
                            let _ = transfer.wait(batch, TRANSFER_WAIT_TIMEOUT);
                        }
                    }
                }
            }
        }
        self.warmed_up = true;
    }

    /// Uploads all `(dst_view, host_bytes)` chunks in bounded `<= 64 MiB` batches using the
    /// reusable pinned staging slab and a single `seismic::Transfer::copy` + `wait` per batch
    /// (collapsing 100-170 synchronous `write_from_host` calls into 1 batched DMA submission).
    ///
    /// Optionally also populates `extra_device_dst` (a packed device cache buffer) from the same
    /// pinned slab writes with zero extra host copies when `extra_device_dst` is `Some`.
    pub(crate) fn upload_chunks_batched(
        &mut self,
        device: &Device,
        charges: &seismic::Charges,
        chunks: &[(Tensor, &[u8])],
        extra_device_writes: Option<&[(Tensor, u64, &[u8])]>,
    ) -> Result<(), MongrelKvError> {
        let total_primary: usize = chunks
            .iter()
            .map(|(_, b)| b.len().next_multiple_of(16))
            .sum();
        let total_extra: usize = extra_device_writes.map_or(0, |list| {
            list.iter().map(|(_, _, b)| b.len().next_multiple_of(16)).sum()
        });
        let total_needed = total_primary.saturating_add(total_extra);
        if total_needed == 0 {
            return Ok(());
        }

        let transfer = self.ensure_transfer(device);
        let max_single_chunk = chunks
            .iter()
            .map(|(_, b)| b.len())
            .chain(
                extra_device_writes
                    .into_iter()
                    .flat_map(|list| list.iter().map(|(_, _, b)| b.len())),
            )
            .max()
            .unwrap_or(0);

        if let Some(transfer) = transfer {
            let slab_want = total_needed.min(DEFAULT_STAGING_SLAB_MAX_BYTES);
            if max_single_chunk <= DEFAULT_STAGING_SLAB_MAX_BYTES {
                if let Some(slab) = self.ensure_staging_slab(charges, slab_want) {
                    let mut staged_ops: Vec<(u64, &Tensor, u64, u64)> =
                        Vec::with_capacity(chunks.len() + extra_device_writes.map_or(0, |e| e.len()));
                    let mut cursor = 0usize;

                    let flush_batch = |ops: &mut Vec<(u64, &Tensor, u64, u64)>,
                                       cursor: &mut usize,
                                       batches: &mut u64,
                                       runs: &mut u64|
                     -> Result<(), MongrelKvError> {
                        if ops.is_empty() {
                            return Ok(());
                        }
                        let items: Vec<TransferItem<'_>> = ops
                            .iter()
                            .map(|&(src_off, dst, dst_off, bytes)| {
                                TransferItem::Run(TransferRun {
                                    source: &slab,
                                    source_offset: src_off,
                                    destination: dst,
                                    destination_offset: dst_off,
                                    bytes,
                                })
                            })
                            .collect();
                        let batch = transfer.copy(&items).map_err(|e| {
                            MongrelKvError::Validation(format!("batched transfer copy failed: {e}"))
                        })?;
                        let done = transfer
                            .wait(batch, TRANSFER_WAIT_TIMEOUT)
                            .map_err(|e| {
                                MongrelKvError::Validation(format!(
                                    "batched transfer wait failed: {e}"
                                ))
                            })?;
                        if !done {
                            return Err(MongrelKvError::Validation(
                                "batched transfer timed out waiting for DMA completion".into(),
                            ));
                        }
                        *batches += 1;
                        *runs += ops.len() as u64;
                        ops.clear();
                        *cursor = 0;
                        Ok(())
                    };

                    for (dst, bytes) in chunks {
                        if bytes.is_empty() {
                            continue;
                        }
                        let aligned = bytes.len().next_multiple_of(16);
                        if cursor + aligned > slab_want {
                            flush_batch(
                                &mut staged_ops,
                                &mut cursor,
                                &mut self.batched_transfer_batches,
                                &mut self.batched_transfer_runs,
                            )?;
                        }
                        // SAFETY: `slab` is `Tensor::shared` and previous batch completed via `wait`.
                        unsafe { slab.write_shared(cursor as u64, bytes) }
                            .map_err(crate::Error::from)?;
                        staged_ops.push((cursor as u64, dst, 0, bytes.len() as u64));
                        cursor += aligned;
                    }
                    if let Some(extras) = extra_device_writes {
                        for (dst, dst_off, bytes) in extras {
                            if bytes.is_empty() {
                                continue;
                            }
                            let aligned = bytes.len().next_multiple_of(16);
                            if cursor + aligned > slab_want {
                                flush_batch(
                                    &mut staged_ops,
                                    &mut cursor,
                                    &mut self.batched_transfer_batches,
                                    &mut self.batched_transfer_runs,
                                )?;
                            }
                            // SAFETY: `slab` is `Tensor::shared` and previous batch completed via `wait`.
                            unsafe { slab.write_shared(cursor as u64, bytes) }
                                .map_err(crate::Error::from)?;
                            staged_ops.push((cursor as u64, dst, *dst_off, bytes.len() as u64));
                            cursor += aligned;
                        }
                    }
                    flush_batch(
                        &mut staged_ops,
                        &mut cursor,
                        &mut self.batched_transfer_batches,
                        &mut self.batched_transfer_runs,
                    )?;
                    return Ok(());
                }
            }
        }

        // Safe fallback (Metal `InPlace` or tightly confined single-store charges).
        for (dst, bytes) in chunks {
            if !bytes.is_empty() {
                let mut dst = dst.clone();
                dst.write_from_host(bytes).map_err(crate::Error::from)?;
                self.fallback_host_writes += 1;
            }
        }
        Ok(())
    }

    /// Executes 1 batched D2D `Transfer::copy` from a cached `DeviceTensor` directly into
    /// fresh private destination slab views (zero CPU staging, zero H2D DMA).
    pub(crate) fn copy_device_slices_batched(
        &mut self,
        device: &Device,
        source: &Tensor,
        runs: &[(u64, Tensor, u64)],
    ) -> Result<(), MongrelKvError> {
        if runs.is_empty() {
            return Ok(());
        }
        let Some(transfer) = self.ensure_transfer(device) else {
            return Err(MongrelKvError::Validation(
                "device transfer queue unavailable for D2D cached hydration".into(),
            ));
        };
        let items: Vec<TransferItem<'_>> = runs
            .iter()
            .filter(|(_, _, bytes)| *bytes > 0)
            .map(|(src_off, dst, bytes)| {
                TransferItem::Run(TransferRun {
                    source,
                    source_offset: *src_off,
                    destination: dst,
                    destination_offset: 0,
                    bytes: *bytes,
                })
            })
            .collect();
        if items.is_empty() {
            return Ok(());
        }
        let batch = transfer.copy(&items).map_err(|e| {
            MongrelKvError::Validation(format!("cached D2D transfer copy failed: {e}"))
        })?;
        let done = transfer
            .wait(batch, TRANSFER_WAIT_TIMEOUT)
            .map_err(|e| {
                MongrelKvError::Validation(format!("cached D2D transfer wait failed: {e}"))
            })?;
        if !done {
            return Err(MongrelKvError::Validation(
                "cached D2D transfer timed out waiting for completion".into(),
            ));
        }
        self.batched_transfer_batches += 1;
        self.batched_transfer_runs += items.len() as u64;
        Ok(())
    }

    /// Allocates a contiguous device-local backing tensor for caching a hydrated page if
    /// `charges` permits `Contract::DeviceOnly` and the page fits within the device cache budget.
    pub(crate) fn try_alloc_device_cache_tensor(
        &mut self,
        device: &Device,
        charges: &seismic::Charges,
        packed_bytes: usize,
    ) -> Option<Tensor> {
        if packed_bytes == 0 || packed_bytes > DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES {
            return None;
        }
        if self.ensure_transfer(device).is_none() {
            return None;
        }
        if charges.entry(Contract::DeviceOnly).is_none() {
            return None;
        }
        let words = packed_bytes.next_multiple_of(4) / 4;
        Tensor::zeros(charges, Element::dense(DType::U32), &[words as u64]).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_hydrated_cache_2gib_default_and_eviction_counter() {
        assert_eq!(
            DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES,
            2 * 1024 * 1024 * 1024
        );
        let rt = MongrelKvDeviceRuntime::new();
        assert_eq!(rt.device_cache.max_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(
            rt.device_cache.max_entries,
            DEFAULT_DEVICE_HYDRATED_CACHE_MAX_ENTRIES
        );
        let st = rt.stats();
        assert_eq!(st.device_cache_hits, 0);
        assert_eq!(st.device_cache_misses, 0);
        assert_eq!(st.device_cache_evictions, 0);

        let mut lru: BoundedLru<&'static str, u32> = BoundedLru::new(2, 100);
        lru.insert("a", 1, 60);
        assert_eq!(lru.get_cloned(&"a"), Some(1));
        lru.insert("b", 2, 60);
        assert_eq!(lru.get_cloned(&"a"), None);
        assert_eq!(lru.get_cloned(&"b"), Some(2));
        assert_eq!(lru.len(), 1);
        assert_eq!(lru.total_bytes, 60);
        assert_eq!(lru.evictions, 1);
    }
}

//! Fail-closed MongrelKV (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2) page loading,
//! cryptographic verification, RoPE rebasing, prefix-cache isolation, and atomic
//! two-phase hydration into Magnitude's [`StateStore`] slabs and recurrent banks.
//!
//! All binary wire decoding, quantization/dequantization, FP64 RoPE rebasing,
//! CRC32/SHA-256/HMAC-SHA256 verification, manifest provenance enforcement, and
//! `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` confined file loading are delegated
//! directly to the canonical [`mongrelkv`] crate (zero duplicated wire codec code).

use crate::mongrelkv_cache::{
    CachedHydratedDevicePage, CachedPlaneSlice, CachedRecurrentSlice, HydratedDeviceBacking,
    HydratedDeviceCacheKey, ImmutablePathKey, MongrelKvVerificationCaches, PathMetaCacheEntry,
    PathMetaKey, VerificationDigestKey, VerifiedPageCacheEntry, compute_allowed_dirs_digest,
    compute_policy_static_digest, materialize_verified_payload_from_cache,
    read_confined_page_bundle_with_ids, stat_confined_page_bundle_with_explicit,
    validate_cached_meta_for_request,
};
use crate::{
    BankComponent, Claims, Codec, ComponentDescriptor, ComponentSpec, DomainHistory,
    HistoryDomainId, HistoryDomainKind, HistoryValue, LayerRef, PlaneName, RowDemand,
    SequenceState, StateStore, StoreBindings, Tail, VectorKind,
};
use magnitude_family_contracts::{
    Attention, Decoder, HistoryRows, Operator, ProjectedRows, Rotary, RotaryPairing,
    RotaryPlacement,
};
use mongrelkv::{
    BaseFingerprint, CascadeHeader, CascadeKvType, HYBRID_ENVELOPE_BYTES,
    HYBRID_RECURRENT_GROUP_SIZE, HybridEnvelope, HybridFamily, HybridRecurrentQuant,
    MHSP_FIXED_HEADER_BYTES, MHSP_INDEXER_RING_ENTRIES, MHSP_LAYER_ROW_BYTES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MKKV_HEADER_BYTES, MKKV_MAGIC, MKKV_QUANT_MIXED_V2,
    MKKV_V1_LAYER_DESC_BYTES, MKKV_V2_LAYER_DESC_BYTES, MKKV_VERSION_V1, MKKV_VERSION_V2,
    MemoryPageManifest, PageFormat, PageSecurityPolicy, PartialRopeDeltaTable, Qwen4Header,
    Qwen4KvType, Qwen4LayerRow, RopeStyle, bf16_is_non_finite, bf16_to_f32, checked_byte_len,
    crc32_ieee, detect_hybrid_family, encode_mkkv_v2, escape_standard_cache_salt,
    f16_is_non_finite, f16_to_f32, f32_to_bf16, f32_to_f16, parse_manifest_json,
    quantize_mkkv_tensor, read_base_fingerprint_file, sha256_bytes,
    try_compute_prefix_cache_isolation_salt, validate_hybrid_kv_bytes, verify_page_security,
};
use seismic::DType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

/// Minimum payload/staging byte volume before fanning out across the persistent work pool.
const PARALLEL_WORK_THRESHOLD_BYTES: usize = 32 * 1024;
/// Q8_0 block byte width (`2 B FP16 scale + 32 i8`).
const Q8_0_BLOCK_BYTES: usize = mongrelkv::hybrid::Q8_0_BLOCK_BYTES;

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
/// Maximum layer count permitted for `scope_id = 8` (`"generic_global"`).
const MKKV_GENERIC_GLOBAL_MAX_LAYERS: usize = 64;

/// Format tag carried on the postcard-safe [`VerifiedMongrelKvPayload`] wire struct.
pub const FORMAT_TAG_MKKV: u8 = 1;
pub const FORMAT_TAG_MHSP: u8 = 2;
pub const FORMAT_TAG_CHSP: u8 = 3;

pub use crate::mongrelkv_cache::{
    DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES, DEFAULT_DEVICE_HYDRATED_CACHE_MAX_ENTRIES,
    DEFAULT_DIGEST_CACHE_MAX_BYTES, DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
    DEFAULT_IMMUTABLE_PATH_CACHE_MAX_BYTES, DEFAULT_IMMUTABLE_PATH_CACHE_MAX_ENTRIES,
    DEFAULT_PATH_META_CACHE_MAX_BYTES, DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
    DEFAULT_STAGING_SLAB_MAX_BYTES, FileStatIdentity, MongrelKvCacheStats,
    MongrelKvDeviceCacheStats, SharedPageBytes,
};
pub use mongrelkv::{
    KvQuantKind, MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES, MkkvLayer,
    MkkvPage, MongrelKvScope, constant_time_eq, encode_mkkv_v1, encode_mkkv_v1_with_options,
    sha256_hex,
};

/// Typed fail-closed error taxonomy for MongrelKV operations inside Magnitude.
#[derive(Debug, thiserror::Error)]
pub enum MongrelKvError {
    #[error("MongrelKV disabled: {0}")]
    Disabled(String),
    #[error("MongrelKV security error: {0}")]
    Security(String),
    #[error("MongrelKV validation error: {0}")]
    Validation(String),
    #[error("MongrelKV unsupported architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error("MongrelKV state store error: {0}")]
    State(#[from] crate::Error),
}

impl From<mongrelkv::Error> for MongrelKvError {
    fn from(error: mongrelkv::Error) -> Self {
        match error {
            mongrelkv::Error::Security(msg) => Self::Security(msg),
            mongrelkv::Error::Validation(msg) => Self::Validation(msg),
            mongrelkv::Error::Io(err) => Self::Security(format!("I/O error: {err}")),
            mongrelkv::Error::Json(err) => Self::Validation(format!("JSON error: {err}")),
        }
    }
}

/// Process-level fail-closed MongrelKV configuration.
///
/// Disabled by default (`allowed_page_dirs` empty and `allow_inline_pages = false`),
/// incurring zero overhead on standard inference requests.
#[derive(Clone, Debug)]
pub struct MongrelKvConfig {
    /// Explicit `--enable-mongrel-kv-dir` directory allowlist for confined disk loading.
    pub allowed_page_dirs: Vec<PathBuf>,
    /// Opt-in flag enabling inline base64/raw page submission (default: `false`).
    pub allow_inline_pages: bool,
    /// Hard upper bound on inline page payload bytes (capped at 256 MiB).
    pub max_inline_bytes: usize,
    /// Cryptographic integrity and manifest provenance requirements.
    pub security_policy: PageSecurityPolicy,
    /// Permit sparse global-only `MKKV` injection with empty-SWA compaction (no zero-key dilution).
    pub allow_sparse_swa_compaction: bool,
    /// Opt-in immutable path cache (`false` by default = TOCTOU-safe stat-verified
    /// hydrated-first fast path using `O_NOFOLLOW` + `(dev, ino, size, mtime, ctime)`).
    /// Enable only when allowlisted directories store immutable/content-addressed snapshots,
    /// or call [`Self::invalidate_immutable_page_cache`] upon rotation.
    pub immutable_page_cache: bool,
    /// Opt-in escape hatch (`false` by default) that bypasses the stat-verified path-metadata
    /// fast path and forces a full confined disk re-read + CRC32/SHA-256 re-hash on every hit.
    /// Also enabled when `MAGNITUDE_MONGREL_KV_STRICT_DISK_REVERIFY` or
    /// `MONGRELKV_STRICT_DISK_REVERIFY` is set to a truthy value (`1`/`true`/`yes`/`on`).
    pub strict_disk_reverify: bool,
    /// Bounded true-LRU TOCTOU-safe digest, stat-verified path-metadata, and immutable path caches.
    caches: Arc<MongrelKvVerificationCaches>,
}

impl Default for MongrelKvConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

fn env_flag_truthy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

impl MongrelKvConfig {
    /// Disabled configuration (the default): rejects all MongrelKV requests fail-closed
    /// with zero overhead on standard requests.
    pub fn disabled() -> Self {
        Self {
            allowed_page_dirs: Vec::new(),
            allow_inline_pages: false,
            max_inline_bytes: MAX_MKKV_BLOB_BYTES,
            security_policy: PageSecurityPolicy::default(),
            allow_sparse_swa_compaction: true,
            immutable_page_cache: false,
            strict_disk_reverify: false,
            caches: Arc::new(MongrelKvVerificationCaches::default()),
        }
    }

    /// Returns `true` when strict full-disk re-read + re-hash verification is requested via
    /// config or the `MAGNITUDE_MONGREL_KV_STRICT_DISK_REVERIFY` /
    /// `MONGRELKV_STRICT_DISK_REVERIFY` environment escape hatch.
    pub fn effective_strict_disk_reverify(&self) -> bool {
        self.strict_disk_reverify
            || env_flag_truthy("MAGNITUDE_MONGREL_KV_STRICT_DISK_REVERIFY")
            || env_flag_truthy("MONGRELKV_STRICT_DISK_REVERIFY")
    }

    /// Atomically bumps the immutable path cache generation and clears all cached path entries
    /// (both immutable path links and stat-verified path metadata).
    pub fn invalidate_immutable_page_cache(&self) {
        self.caches.invalidate_immutable_paths();
    }

    /// Clears all entries in the TOCTOU-safe digest-keyed verification cache.
    pub fn invalidate_digest_cache(&self) {
        self.caches.invalidate_digest_cache();
    }

    /// Clears all entries in the bounded stat-verified path-metadata cache.
    pub fn invalidate_path_meta_cache(&self) {
        self.caches.invalidate_path_meta();
    }

    /// Evicts stat-verified path-metadata entries referencing `path` (e.g. on page publish/delete).
    pub fn invalidate_path_meta_for_path(&self, path: &Path) {
        self.caches
            .invalidate_path_meta_for_path(&path.to_string_lossy());
    }

    /// Evicts stat-verified path-metadata entries belonging to `tenant_id`, keeping other tenants warm.
    pub fn invalidate_path_meta_for_tenant(&self, tenant_id: &str) {
        self.caches.invalidate_path_meta_for_tenant(tenant_id);
    }

    /// Clears digest, immutable path, and stat-verified path-metadata caches together.
    pub fn invalidate_all_caches(&self) {
        self.caches.invalidate_immutable_paths();
        self.caches.invalidate_digest_cache();
    }

    /// Returns live hit/miss counters and occupancy for digest and immutable path caches.
    pub fn cache_stats(&self) -> MongrelKvCacheStats {
        self.caches.stats()
    }

    /// Returns `true` when either confined disk directories or inline page payloads are enabled.
    pub fn is_enabled(&self) -> bool {
        !self.allowed_page_dirs.is_empty() || self.allow_inline_pages
    }

    /// Pin base-model V/O projection basis provenance from a `mindfall_base_fingerprint.json`
    /// file (or directory containing one).
    pub fn with_base_fingerprint_file(mut self, path: &Path) -> Result<Self, MongrelKvError> {
        let fp: BaseFingerprint = read_base_fingerprint_file(path)?;
        let vo = fp.vo_basis_sha256.ok_or_else(|| {
            MongrelKvError::Security(
                "mindfall_base_fingerprint.json is missing required vo_basis_sha256".into(),
            )
        })?;
        self.security_policy.expected_base_fingerprint = Some(vo);
        self.security_policy.expected_is_oscar_rv_folded = fp.is_oscar_rv_folded;
        self.security_policy.require_base_fingerprint = true;
        Ok(self)
    }

    /// Read an operator-configured `--mongrel-kv-hmac-key-file` using hardened file semantics:
    /// `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` (Unix), `S_ISREG` regular-file check, bounded read,
    /// and rejection of group/world-readable permissions (`mode & 0o077 != 0` on Unix).
    pub fn read_hmac_key_file(path: &Path) -> Result<Vec<u8>, MongrelKvError> {
        use std::io::Read as _;
        const MAX_HMAC_KEY_BYTES: usize = 64 * 1024;
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
        }
        let file = opts.open(path).map_err(|e| {
            MongrelKvError::Security(format!(
                "failed to open --mongrel-kv-hmac-key-file '{}': {e}",
                path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            MongrelKvError::Security(format!(
                "failed to stat --mongrel-kv-hmac-key-file '{}': {e}",
                path.display()
            ))
        })?;
        if !meta.file_type().is_file() {
            return Err(MongrelKvError::Security(format!(
                "--mongrel-kv-hmac-key-file '{}' must be a regular file",
                path.display()
            )));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = meta.permissions().mode();
            if (mode & 0o077) != 0 {
                return Err(MongrelKvError::Security(format!(
                    "--mongrel-kv-hmac-key-file '{}' has overly permissive mode {:04o} (must not be group/world-accessible; expected 0600 or 0400)",
                    path.display(),
                    mode & 0o7777
                )));
            }
        }
        if meta.len() > MAX_HMAC_KEY_BYTES as u64 {
            return Err(MongrelKvError::Security(format!(
                "--mongrel-kv-hmac-key-file '{}' exceeds {MAX_HMAC_KEY_BYTES}-byte limit",
                path.display()
            )));
        }
        let mut buf = Vec::with_capacity(meta.len().min(MAX_HMAC_KEY_BYTES as u64) as usize);
        file.take((MAX_HMAC_KEY_BYTES as u64) + 1)
            .read_to_end(&mut buf)
            .map_err(|e| {
                MongrelKvError::Security(format!(
                    "failed to read --mongrel-kv-hmac-key-file '{}': {e}",
                    path.display()
                ))
            })?;
        if buf.len() > MAX_HMAC_KEY_BYTES {
            return Err(MongrelKvError::Security(format!(
                "--mongrel-kv-hmac-key-file '{}' exceeded {MAX_HMAC_KEY_BYTES}-byte limit while reading",
                path.display()
            )));
        }
        while matches!(buf.last(), Some(b'\r' | b'\n')) {
            buf.pop();
        }
        if buf.is_empty() {
            return Err(MongrelKvError::Security(
                "--mongrel-kv-hmac-key-file must not be empty".into(),
            ));
        }
        Ok(buf)
    }

    /// Fail closed at server/CLI startup if any `--mongrel-kv-*` policy flag was provided
    /// without enabling either `--enable-mongrel-kv-dir` or `--allow-mongrel-kv-inline`.
    pub fn validate_startup_policy(&self) -> Result<(), MongrelKvError> {
        let has_policy = self.security_policy.manifest_hmac_key.is_some()
            || self.security_policy.expected_base_fingerprint.is_some()
            || self.security_policy.expected_system_prompt_sha256.is_some()
            || self.security_policy.expected_is_oscar_rv_folded.is_some()
            || self.security_policy.require_manifest
            || self.security_policy.require_checksum
            || self.security_policy.require_system_prompt_sha256
            || self.security_policy.require_base_fingerprint
            || self.immutable_page_cache
            || self.strict_disk_reverify;
        if has_policy && !self.is_enabled() {
            return Err(MongrelKvError::Disabled(
                "MongrelKV policy flags (--mongrel-kv-*) require --enable-mongrel-kv-dir or --allow-mongrel-kv-inline"
                    .into(),
            ));
        }
        if self
            .security_policy
            .expected_system_prompt_sha256
            .as_deref()
            .is_some_and(|s| s.as_bytes().contains(&0))
            || self
                .security_policy
                .expected_base_fingerprint
                .as_deref()
                .is_some_and(|s| s.as_bytes().contains(&0))
        {
            return Err(MongrelKvError::Security(
                "MongrelKV startup policy strings must not contain NUL bytes".into(),
            ));
        }
        for dir in &self.allowed_page_dirs {
            let meta = std::fs::symlink_metadata(dir).map_err(|e| {
                MongrelKvError::Security(format!(
                    "--enable-mongrel-kv-dir '{}' is unavailable: {e}",
                    dir.display()
                ))
            })?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(MongrelKvError::Security(format!(
                    "--enable-mongrel-kv-dir '{}' must be a real non-symlink directory",
                    dir.display()
                )));
            }
        }
        Ok(())
    }
}

/// Source of an untrusted page submitted in an API or library request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageSourceInput<'a> {
    /// Disk file path resolved strictly inside `MongrelKvConfig::allowed_page_dirs`.
    DiskPath {
        page_path: &'a Path,
        manifest_path: Option<&'a Path>,
        raw_path: Option<&'a Path>,
    },
    /// Inline raw page bytes (allowed only when `MongrelKvConfig::allow_inline_pages == true`).
    InlineBytes {
        page_bytes: &'a [u8],
        manifest_json: Option<&'a [u8]>,
        raw_bytes: Option<&'a [u8]>,
    },
}

/// Untrusted per-request MongrelKV verification inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageLoadRequest<'a> {
    pub source: PageSourceInput<'a>,
    pub tenant_id: &'a str,
    pub pos_offset: u32,
    pub captured_token_origin: Option<u32>,
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<&'a str>,
    pub request_system_prompt_sha256: Option<&'a str>,
    pub request_base_fingerprint: Option<&'a str>,
    pub enable_thinking: bool,
}

/// Postcard-safe, verified, integrity-pinned MongrelKV injection payload transported
/// from the host/serving layer into the execution worker.
///
/// NOTE: Intentionally uses NO `skip_serializing_if` or `default` serde attributes so
/// it satisfies Magnitude's strict positional postcard wire invariant (`tests/postcard_wires.rs`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedMongrelKvPayload {
    /// Complete raw binary page bytes (`MKKV`, `MHSP`, or `CHSP`) stored behind an `Arc<[u8]>`
    /// so scheduler/worker cloning never copies 50 MB blobs, re-verified on the worker before
    /// mutating any live GPU/CPU slab (TOCTOU guard).
    pub page_bytes: SharedPageBytes,
    /// Lowercase 64-hex SHA-256 digest pinned during host verification.
    pub pinned_sha256: String,
    /// IEEE-802.3 CRC32 pinned during host verification.
    pub pinned_crc32: u32,
    /// Logical token offset at which the page is injected (`0` required for `MHSP`/`CHSP`).
    pub pos_offset: u32,
    /// Token position at which an `MKKV` page was originally captured (used for `delta_pos`).
    pub captured_token_origin: u32,
    /// Whether sparse global-only `MKKV` pages compact/skip SWA window domains.
    pub allow_sparse_swa_compaction: bool,
    /// Cryptographic prefix-cache isolation salt (`mongrelkv:<sha256>`).
    pub isolation_salt: String,
    /// Validated token count carried by the page (`n_tokens` for `MKKV`, `n_pos` for `MHSP`/`CHSP`).
    pub n_tokens: u32,
    /// Discriminator tag (`1 = MKKV`, `2 = MHSP`, `3 = CHSP`).
    pub format_tag: u8,
}

impl VerifiedMongrelKvPayload {
    pub fn format(&self) -> Result<PageFormat, MongrelKvError> {
        match self.format_tag {
            FORMAT_TAG_MKKV => Ok(PageFormat::Mkkv),
            FORMAT_TAG_MHSP => Ok(PageFormat::Mhsp),
            FORMAT_TAG_CHSP => Ok(PageFormat::Chsp),
            other => Err(MongrelKvError::Validation(format!(
                "unknown verified MongrelKV format tag {other}"
            ))),
        }
    }

    /// Fast CRC32-only integrity check over `self.page_bytes`.
    pub fn verify_pinned_crc32(&self) -> Result<(), MongrelKvError> {
        let actual_crc = crc32_ieee(&self.page_bytes);
        if actual_crc != self.pinned_crc32 {
            return Err(MongrelKvError::Security(format!(
                "TOCTOU CRC32 mismatch: actual 0x{actual_crc:08x} != pinned 0x{:08x}",
                self.pinned_crc32
            )));
        }
        Ok(())
    }

    /// Worker-side TOCTOU re-verification of `pinned_crc32` and `pinned_sha256` before
    /// any live KV/recurrent tensor mutation.
    pub fn verify_pinned_integrity(&self) -> Result<(), MongrelKvError> {
        self.verify_pinned_crc32()?;
        let actual_sha = sha256_hex(&self.page_bytes);
        if !constant_time_eq(actual_sha.as_bytes(), self.pinned_sha256.as_bytes()) {
            return Err(MongrelKvError::Security(
                "TOCTOU SHA-256 digest mismatch".into(),
            ));
        }
        Ok(())
    }
}

/// Escape any standard (non-MongrelKV) caller `cache_salt` attempting to spoof the
/// reserved `"mongrelkv:"` namespace, returning `Some(escaped)` if present.
pub fn sanitize_standard_cache_salt(salt: Option<String>) -> Option<String> {
    salt.map(|s| escape_standard_cache_salt(&s))
}

/// Load, decode, cryptographically verify, and pin a MongrelKV page (`MKKV`, `MHSP`, or `CHSP`)
/// according to `config` and `spec/SECURITY.md`.
///
/// Fails closed on disabled configuration, path traversal/symlink/FIFO/escape, oversized blobs,
/// invalid magic/framing/quantization/NaN/Inf, `enable_thinking=true`, CRC32/SHA-256/HMAC
/// mismatch, missing `.raw` sidecar, or missing manifest provenance for `system_prompt_sha256`
/// or `base_fingerprint` (`vo_basis_sha256` / `is_oscar_rv_folded`).
pub fn load_and_verify_page(
    config: &MongrelKvConfig,
    request: &PageLoadRequest<'_>,
) -> Result<VerifiedMongrelKvPayload, MongrelKvError> {
    if !config.is_enabled() {
        return Err(MongrelKvError::Disabled(
            "no --enable-mongrel-kv-dir allowlist or inline page support configured".into(),
        ));
    }
    if request.enable_thinking {
        return Err(MongrelKvError::Security(
            "enable_thinking=true is forbidden with MongrelKV injection (fail-closed)".into(),
        ));
    }

    let policy_static_digest = compute_policy_static_digest(config);
    let strict_disk_reverify = config.effective_strict_disk_reverify();
    let max_disk_page_bytes = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let allowed_dirs_digest = if matches!(request.source, PageSourceInput::DiskPath { .. })
        && !config.allowed_page_dirs.is_empty()
    {
        Some(compute_allowed_dirs_digest(&config.allowed_page_dirs))
    } else {
        None
    };

    let immutable_key = match request.source {
        PageSourceInput::DiskPath {
            page_path,
            manifest_path,
            raw_path,
        } if config.immutable_page_cache && !config.allowed_page_dirs.is_empty() => {
            let key = ImmutablePathKey {
                allowed_dirs_digest: allowed_dirs_digest.clone().unwrap_or_default(),
                generation: config.caches.immutable_generation(),
                page_path: page_path.to_string_lossy().into_owned(),
                manifest_path: manifest_path.map(|p| p.to_string_lossy().into_owned()),
                raw_path: raw_path.map(|p| p.to_string_lossy().into_owned()),
                policy_static_digest: policy_static_digest.clone(),
            };
            if let Some(cached) = config.caches.get_immutable_path(&key) {
                return materialize_verified_payload_from_cache(config, request, cached);
            }
            Some(key)
        }
        _ => None,
    };

    let path_meta_key = match request.source {
        PageSourceInput::DiskPath {
            page_path,
            manifest_path,
            raw_path,
        } if !config.immutable_page_cache
            && !strict_disk_reverify
            && !config.allowed_page_dirs.is_empty() =>
        {
            let key = PathMetaKey {
                allowed_dirs_digest: allowed_dirs_digest.clone().unwrap_or_default(),
                tenant_id: request.tenant_id.to_owned(),
                page_path: page_path.to_string_lossy().into_owned(),
                manifest_path: manifest_path.map(|p| p.to_string_lossy().into_owned()),
                raw_path: raw_path.map(|p| p.to_string_lossy().into_owned()),
                policy_static_digest: policy_static_digest.clone(),
            };
            // Confine & stat via `O_NOFOLLOW` / `fstatat(AT_SYMLINK_NOFOLLOW)` (`S_ISREG`,
            // bounded size) BEFORE reading any page bytes from disk.
            let current_bundle_id = stat_confined_page_bundle_with_explicit(
                page_path,
                manifest_path,
                raw_path,
                &config.allowed_page_dirs,
                max_disk_page_bytes,
            )?;
            match config.caches.get_path_meta(&key) {
                Some(meta) if meta.bundle_id == current_bundle_id => {
                    // Fail closed immediately on caller digest-pin / provenance mismatch without
                    // reading the disk blob.
                    validate_cached_meta_for_request(
                        config,
                        request,
                        meta.format_tag,
                        &meta.pinned_sha256,
                        meta.pinned_crc32,
                        meta.manifest.as_ref(),
                    )?;
                    if let Some(cached) = config.caches.get_digest_hit_only(&meta.digest_key) {
                        config.caches.record_stat_path_hit();
                        return materialize_verified_payload_from_cache(config, request, cached);
                    }
                    // Verified blob was evicted from the digest cache -> fall back to full read.
                    config.caches.record_stat_path_miss();
                    config.caches.remove_path_meta(&key);
                }
                Some(_) => {
                    // Stat identity changed (including same-size overwrite + mtime restore where
                    // ctime changes) -> evict stale metadata fail-closed and fall back to disk.
                    config.caches.evict_stale_path_meta(&key);
                }
                None => {
                    config.caches.record_stat_path_miss();
                }
            }
            Some(key)
        }
        _ => None,
    };

    let (page_bytes, manifest_bytes, raw_bytes, stable_bundle_id) = match request.source {
        PageSourceInput::DiskPath {
            page_path,
            manifest_path,
            raw_path,
        } => {
            if config.allowed_page_dirs.is_empty() {
                return Err(MongrelKvError::Disabled(
                    "disk page loading disabled: configure --enable-mongrel-kv-dir".into(),
                ));
            }
            // Single pinned parent `dirfd` (`openat(O_NOFOLLOW | O_DIRECTORY | O_CLOEXEC)`)
            // loads page + sibling/explicit `.manifest.json` + `.raw` with pre/post `fstat(fd)`
            // verification so torn mid-read writes can never poison `path_meta`.
            let bundle = read_confined_page_bundle_with_ids(
                page_path,
                manifest_path,
                raw_path,
                &config.allowed_page_dirs,
                max_disk_page_bytes,
            )?;
            config.caches.record_disk_read();
            (
                bundle.page_bytes,
                bundle.manifest_bytes,
                bundle.raw_bytes,
                bundle.stable_bundle_id,
            )
        }
        PageSourceInput::InlineBytes {
            page_bytes,
            manifest_json,
            raw_bytes,
        } => {
            if !config.allow_inline_pages {
                return Err(MongrelKvError::Disabled(
                    "inline MongrelKV payloads are disabled by policy".into(),
                ));
            }
            let limit = config.max_inline_bytes.min(MAX_MKKV_BLOB_BYTES);
            if page_bytes.len() > limit {
                return Err(MongrelKvError::Security(format!(
                    "inline page size {} exceeds max_inline_bytes={limit}",
                    page_bytes.len()
                )));
            }
            if let Some(m) = manifest_json {
                if config.security_policy.manifest_hmac_key.is_none() {
                    return Err(MongrelKvError::Security(
                        "inline manifest_json requires a server-configured manifest_hmac_key; unsigned client manifests cannot establish provenance"
                            .into(),
                    ));
                }
                if m.len() > MAX_MANIFEST_BYTES {
                    return Err(MongrelKvError::Security(format!(
                        "inline manifest size {} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}",
                        m.len()
                    )));
                }
            }
            if let Some(r) = raw_bytes {
                if r.len() > MAX_HYBRID_PAGE_BYTES {
                    return Err(MongrelKvError::Security(format!(
                        "inline raw sidecar size {} exceeds {MAX_HYBRID_PAGE_BYTES}",
                        r.len()
                    )));
                }
            }
            (
                page_bytes.to_vec(),
                manifest_json.map(|b| b.to_vec()),
                raw_bytes.map(|b| b.to_vec()),
                None,
            )
        }
    };

    // Compute fresh cryptographic digests of the read bundle BEFORE consulting the TOCTOU-safe
    // digest cache so any in-place file overwrite misses and undergoes full re-verification.
    let manifest_sha256 = manifest_bytes.as_deref().map(sha256_hex);
    let raw_sha256 = raw_bytes.as_deref().map(sha256_hex);

    // Merge policy with per-request integrity pins (policy constraints are never weakened).
    let mut effective_policy = config.security_policy.clone();
    if let Some(req_crc) = request.expected_crc32 {
        if let Some(pol_crc) = effective_policy.expected_crc32 {
            if pol_crc != req_crc {
                return Err(MongrelKvError::Security(
                    "request expected_crc32 conflicts with server policy".into(),
                ));
            }
        } else {
            effective_policy.expected_crc32 = Some(req_crc);
        }
    }
    if let Some(req_sha) = request.expected_sha256 {
        if let Some(ref pol_sha) = effective_policy.expected_sha256 {
            if !constant_time_eq(
                pol_sha.trim().to_ascii_lowercase().as_bytes(),
                req_sha.trim().to_ascii_lowercase().as_bytes(),
            ) {
                return Err(MongrelKvError::Security(
                    "request expected_sha256 conflicts with server policy".into(),
                ));
            }
        } else {
            effective_policy.expected_sha256 = Some(req_sha.to_owned());
        }
    }

    // Compute fresh CRC32 + SHA-256 (overlapped across worker threads when >= 32 KiB) so the
    // TOCTOU-safe digest cache can skip wire parsing, 50 MB numeric validation, and HMAC checks
    // on identical content without ever trusting mutable filesystem metadata.
    let (pre_crc32, pre_sha256) = if let Some(exp_crc) = effective_policy.expected_crc32 {
        let actual_crc = crc32_ieee(&page_bytes);
        if actual_crc != exp_crc {
            return Err(MongrelKvError::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            )));
        }
        (actual_crc, sha256_hex(&page_bytes))
    } else if page_bytes.len() >= PARALLEL_WORK_THRESHOLD_BYTES {
        seismic_threads::pool::join(|| crc32_ieee(&page_bytes), || sha256_hex(&page_bytes))
    } else {
        (crc32_ieee(&page_bytes), sha256_hex(&page_bytes))
    };
    if let Some(ref exp_sha) = effective_policy.expected_sha256 {
        if !constant_time_eq(
            pre_sha256.as_bytes(),
            exp_sha.trim().to_ascii_lowercase().as_bytes(),
        ) {
            return Err(MongrelKvError::Security(
                "page SHA-256 digest mismatch".into(),
            ));
        }
    }

    let digest_key = VerificationDigestKey {
        blob_sha256: pre_sha256.clone(),
        blob_crc32: pre_crc32,
        manifest_sha256,
        raw_sha256,
        policy_static_digest,
    };
    if let Some(cached) = config.caches.get_by_digest(&digest_key) {
        let meta_entry = PathMetaCacheEntry {
            bundle_id: stable_bundle_id.unwrap_or(crate::mongrelkv_cache::BundleStatIdentity {
                page: FileStatIdentity {
                    dev: 0,
                    ino: 0,
                    size: 0,
                    mtime_sec: 0,
                    mtime_nsec: 0,
                    ctime_sec: 0,
                    ctime_nsec: 0,
                },
                manifest: None,
                raw: None,
            }),
            digest_key: digest_key.clone(),
            pinned_sha256: cached.pinned_sha256.clone(),
            pinned_crc32: cached.pinned_crc32,
            n_tokens: cached.n_tokens,
            format_tag: cached.format_tag,
            manifest: cached.manifest.clone(),
        };
        let verified = materialize_verified_payload_from_cache(config, request, cached)?;
        if let Some(imm_key) = immutable_key {
            config.caches.insert_immutable_path(imm_key, digest_key);
        }
        if let (Some(pm_key), Some(bundle_id)) = (path_meta_key, stable_bundle_id) {
            let mut meta_entry = meta_entry;
            meta_entry.bundle_id = bundle_id;
            config.caches.insert_path_meta(pm_key, meta_entry);
        }
        return Ok(verified);
    }

    let manifest: Option<MemoryPageManifest> = match manifest_bytes {
        Some(ref bytes) => {
            // Strict closed-schema manifest parser: rejects duplicate JSON keys,
            // unknown top-level/nested fields, and non-boolean `is_oscar_rv_folded`/`enable_thinking`.
            let parsed = parse_manifest_json(bytes)?;
            Some(parsed)
        }
        None => None,
    };

    let format = PageFormat::detect(&page_bytes)?;
    let (n_tokens, format_tag, mkkv_meta, hybrid_envelope, pinned_crc32, pinned_sha256): (
        u32,
        u8,
        Option<MkkvPage>,
        Option<HybridEnvelope>,
        u32,
        String,
    ) = match format {
        PageFormat::Mkkv => {
            let view = MkkvWireView::parse(&page_bytes)?;
            view.validate_all_numeric()?;
            view.verify_manifest_for_generic_global(manifest.as_ref())?;
            let meta = view.metadata_page();
            (
                view.n_tokens,
                FORMAT_TAG_MKKV,
                meta,
                None,
                pre_crc32,
                pre_sha256,
            )
        }
        PageFormat::Mhsp => {
            if request.pos_offset != 0 {
                return Err(MongrelKvError::Validation(format!(
                    "MHSP hybrid state pages require pos_offset=0, got {}",
                    request.pos_offset
                )));
            }
            let view = MhspWireView::parse(&page_bytes)?;
            if view.header.enable_thinking != 0 {
                return Err(MongrelKvError::Security(
                    "MHSP header enable_thinking != 0 is forbidden (fail-closed)".into(),
                ));
            }
            view.validate_all_numeric()?;
            (
                view.envelope.n_pos,
                FORMAT_TAG_MHSP,
                None,
                Some(view.envelope),
                pre_crc32,
                pre_sha256,
            )
        }
        PageFormat::Chsp => {
            if request.pos_offset != 0 {
                return Err(MongrelKvError::Validation(format!(
                    "CHSP hybrid state pages require pos_offset=0, got {}",
                    request.pos_offset
                )));
            }
            let view = ChspWireView::parse(&page_bytes)?;
            view.validate_all_numeric()?;
            (
                view.envelope.n_pos,
                FORMAT_TAG_CHSP,
                None,
                Some(view.envelope),
                pre_crc32,
                pre_sha256,
            )
        }
    };

    if effective_policy.require_checksum && manifest.as_ref().is_some_and(|m| m.checksum.is_empty())
    {
        return Err(MongrelKvError::Security(
            "security policy requires manifest checksum binding but manifest.checksum is empty"
                .into(),
        ));
    }

    // Clear already-verified CRC32 and SHA-256 before delegating manifest/provenance checks
    // so `verify_page_security` never re-hashes `page_bytes`.
    effective_policy.expected_crc32 = None;
    effective_policy.expected_sha256 = None;

    verify_page_security(
        &page_bytes,
        &effective_policy,
        manifest.as_ref(),
        raw_bytes.as_deref(),
        mkkv_meta.as_ref(),
        hybrid_envelope.as_ref(),
        request.request_system_prompt_sha256,
        request.request_base_fingerprint,
    )?;

    let captured_token_origin = match (
        request.captured_token_origin,
        manifest.as_ref().and_then(|m| m.captured_token_origin),
    ) {
        (Some(req_origin), Some(man_origin)) if req_origin != man_origin => {
            return Err(MongrelKvError::Security(format!(
                "request captured_token_origin ({req_origin}) disagrees with manifest ({man_origin})"
            )));
        }
        (Some(origin), _) | (None, Some(origin)) => origin,
        (None, None) => 0,
    };

    if matches!(format, PageFormat::Mhsp | PageFormat::Chsp) && captured_token_origin != 0 {
        return Err(MongrelKvError::Validation(format!(
            "{} pages require captured_token_origin=0, got {captured_token_origin}",
            format.as_str()
        )));
    }

    let effective_sys = manifest
        .as_ref()
        .and_then(|m| m.system_prompt_sha256.as_deref())
        .or(request.request_system_prompt_sha256)
        .or(config
            .security_policy
            .expected_system_prompt_sha256
            .as_deref());
    let effective_bfp = manifest
        .as_ref()
        .and_then(|m| m.base_fingerprint.as_ref())
        .and_then(|b| b.vo_basis_sha256.as_deref())
        .or(request.request_base_fingerprint)
        .or(config.security_policy.expected_base_fingerprint.as_deref());

    let isolation_salt = try_compute_prefix_cache_isolation_salt(
        request.tenant_id,
        &[pinned_sha256.as_str()],
        effective_sys,
        effective_bfp,
        request.pos_offset,
    )?;

    let shared_bytes = SharedPageBytes::from(page_bytes);
    let cache_entry = VerifiedPageCacheEntry {
        bytes: shared_bytes.len().saturating_add(1024),
        page_bytes: shared_bytes.clone(),
        pinned_sha256: pinned_sha256.clone(),
        pinned_crc32,
        n_tokens,
        format_tag,
        manifest: manifest.clone(),
    };
    config.caches.insert_digest(digest_key.clone(), cache_entry);
    if let Some(imm_key) = immutable_key {
        config
            .caches
            .insert_immutable_path(imm_key, digest_key.clone());
    }
    if let (Some(pm_key), Some(bundle_id)) = (path_meta_key, stable_bundle_id) {
        config.caches.insert_path_meta(
            pm_key,
            PathMetaCacheEntry {
                bundle_id,
                digest_key,
                pinned_sha256: pinned_sha256.clone(),
                pinned_crc32,
                n_tokens,
                format_tag,
                manifest,
            },
        );
    }

    Ok(VerifiedMongrelKvPayload {
        page_bytes: shared_bytes,
        pinned_sha256,
        pinned_crc32,
        pos_offset: request.pos_offset,
        captured_token_origin,
        allow_sparse_swa_compaction: config.allow_sparse_swa_compaction,
        isolation_salt,
        n_tokens,
        format_tag,
    })
}

/// RoPE rebasing parameters for one attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerRopeContract {
    pub rope_dim: usize,
    pub rope_base: f64,
    pub style: RopeStyle,
    pub freq_scale: f64,
    pub freq_factors: Option<Vec<f64>>,
    pub has_k_norm_after_rope: bool,
    pub ext_factor: f64,
}

impl LayerRopeContract {
    /// Bolt E4B / Gemma 4 global layer contract (`head_dim=512`, `rope_dim=128`,
    /// `rope_base=1_000_000.0`, `Gemma4Proportional`).
    pub fn gemma4_global() -> Self {
        Self {
            rope_dim: mongrelkv::BOLT_GLOBAL_ROPE_DIM,
            rope_base: mongrelkv::BOLT_GLOBAL_ROPE_BASE,
            style: RopeStyle::Gemma4Proportional,
            freq_scale: 1.0,
            freq_factors: None,
            has_k_norm_after_rope: false,
            ext_factor: 0.0,
        }
    }

    /// Pure NoPE contract (`rope_dim = 0`, e.g., Cascade 3 / Nemotron-H).
    pub fn pure_nope() -> Self {
        Self {
            rope_dim: 0,
            rope_base: 10_000.0,
            style: RopeStyle::NeoX,
            freq_scale: 1.0,
            freq_factors: None,
            has_k_norm_after_rope: false,
            ext_factor: 0.0,
        }
    }

    /// Derive exact RoPE rebasing parameters from a Magnitude [`Attention`] sublayer.
    pub fn from_attention(attention: &Attention) -> Result<Self, MongrelKvError> {
        let head_dim = usize::try_from(attention.width)
            .map_err(|_| MongrelKvError::Validation("attention width exceeds usize".into()))?;
        match &attention.rotary {
            Rotary::None => Ok(Self::pure_nope()),
            Rotary::Interleaved { width, base, .. } => Ok(Self {
                rope_dim: usize::try_from(*width).map_err(|_| {
                    MongrelKvError::Validation("interleaved rope width exceeds usize".into())
                })?,
                rope_base: *base,
                style: RopeStyle::Norm,
                freq_scale: 1.0,
                freq_factors: None,
                has_k_norm_after_rope: false,
                ext_factor: 0.0,
            }),
            Rotary::Table { pairs, layout, .. } => {
                if layout.placement == RotaryPlacement::Trailing {
                    // Fail closed if non-zero delta_pos is requested on trailing placement.
                    return Ok(Self {
                        rope_dim: pairs.len() * 2,
                        rope_base: 10_000.0,
                        style: RopeStyle::NeoX,
                        freq_scale: 1.0,
                        freq_factors: None,
                        has_k_norm_after_rope: false,
                        ext_factor: 1.0,
                    });
                }
                // Count leading active (non-zero frequency) pairs.
                let active = pairs.iter().take_while(|p| p.frequency != 0.0).count();
                if pairs[active..].iter().any(|p| p.frequency != 0.0) {
                    return Err(MongrelKvError::UnsupportedArchitecture(
                        "non-contiguous rotary frequency table is unsupported for RoPE rebasing"
                            .into(),
                    ));
                }
                if active == 0 {
                    return Ok(Self::pure_nope());
                }
                let has_yarn_amplitude = pairs[..active]
                    .iter()
                    .any(|p| !p.amplitude.is_finite() || (p.amplitude - 1.0).abs() > 1e-6);
                let style = match layout.pairs {
                    RotaryPairing::Adjacent => RopeStyle::Norm,
                    RotaryPairing::HalfSplit => {
                        if pairs.len() * 2 == head_dim && active < pairs.len() {
                            RopeStyle::Gemma4Proportional
                        } else {
                            RopeStyle::NeoX
                        }
                    }
                };
                let rope_dim = active * 2;
                let denom = match style {
                    RopeStyle::Gemma4Proportional => head_dim as f64,
                    RopeStyle::NeoX | RopeStyle::Norm => rope_dim as f64,
                };
                // Infer nominal base from f_0 and f_1 when active >= 2, else 10_000.0.
                let f0 = pairs[0].frequency;
                let rope_base = if active >= 2 && f0 > 0.0 && pairs[1].frequency > 0.0 {
                    let ratio = f0 / pairs[1].frequency;
                    let candidate = ratio.powf(denom / 2.0);
                    if candidate.is_finite() && candidate > 1.0 {
                        candidate
                    } else {
                        10_000.0
                    }
                } else {
                    10_000.0
                };
                // Build exact per-pair frequency factors if the table deviates from pure base^(-2j/denom).
                let mut exact_match = true;
                let mut factors = Vec::with_capacity(active);
                for (j, pair) in pairs[..active].iter().enumerate() {
                    if !pair.frequency.is_finite() || pair.frequency <= 0.0 {
                        return Err(MongrelKvError::Validation(format!(
                            "rotary pair {j} has invalid frequency {}",
                            pair.frequency
                        )));
                    }
                    let nominal = rope_base.powf(-(2.0 * (j as f64)) / denom);
                    let factor = nominal / pair.frequency;
                    if (factor - 1.0).abs() > 1e-7 {
                        exact_match = false;
                    }
                    factors.push(factor);
                }
                Ok(Self {
                    rope_dim,
                    rope_base,
                    style,
                    freq_scale: 1.0,
                    freq_factors: if exact_match { None } else { Some(factors) },
                    has_k_norm_after_rope: false,
                    ext_factor: if has_yarn_amplitude { 1.0 } else { 0.0 },
                })
            }
        }
    }
}

/// Architecture contract describing the target model loaded in a [`StateStore`].
#[derive(Clone, Debug)]
pub struct HydrationTargetContract {
    /// Per owning attention layer (`LayerRef::Target(layer_id)`), its RoPE contract.
    pub layer_rope: BTreeMap<u32, LayerRopeContract>,
    /// Ordered recurrent bank component semantics matching `StateStore::component_specs()`.
    pub bank_components: Vec<BankComponent>,
    /// Whether the target model uses Qwen4-style GDN + QSA + PLE hybrid recurrence.
    pub supports_mhsp: bool,
    /// Whether the target model uses Cascade 3 / Nemotron-H Mamba-2 + Attention recurrence.
    pub supports_chsp: bool,
}

impl HydrationTargetContract {
    /// Derive the exact target contract directly from a Magnitude [`Decoder`] and its
    /// [`crate::ModelStateLayout`].
    pub fn from_decoder(
        decoder: &Decoder,
        layout: &crate::ModelStateLayout,
    ) -> Result<Self, MongrelKvError> {
        let mut layer_rope = BTreeMap::new();
        let mut has_gdn = false;
        let mut has_ssm = false;
        for (block_idx, block) in decoder.blocks.iter().enumerate() {
            let block_u32 = u32::try_from(block_idx).map_err(|_| {
                MongrelKvError::Validation("decoder block index exceeds u32".into())
            })?;
            for sublayer in &block.sublayers {
                match &sublayer.op {
                    Operator::Attention(attn) => {
                        if matches!(
                            attn.fresh().rows,
                            HistoryRows::Own(magnitude_family_contracts::RowProducer::Projected(
                                ProjectedRows { .. }
                            ))
                        ) {
                            layer_rope.insert(block_u32, LayerRopeContract::from_attention(attn)?);
                        }
                    }
                    Operator::GatedDelta(_) => has_gdn = true,
                    Operator::StateSpace(_) => has_ssm = true,
                    _ => {}
                }
            }
        }
        Ok(Self {
            layer_rope,
            bank_components: layout.target_banks.clone(),
            supports_mhsp: has_gdn && !has_ssm,
            supports_chsp: has_ssm && !has_gdn,
        })
    }
}

/// Summary of an atomic MongrelKV hydration into a [`SequenceState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HydrationReport {
    pub format: PageFormat,
    pub previous_position: usize,
    pub new_position: usize,
    pub hydrated_tokens: usize,
    pub hydrated_layers: Vec<u16>,
    pub skipped_swa_domains: Vec<HistoryDomainId>,
    pub hydrated_recurrent_bank: Option<usize>,
    pub isolation_salt: String,
    /// Exact hydrated prefix tokens when provided by the binary page (`MHSP` `tok_hist`),
    /// allowing host-side n-gram prefetch to match device PLE token windows.
    pub prefix_tokens: Option<Vec<u32>>,
}

/// Result of atomic MongrelKV hydration: the updated [`SequenceState`] and audit report.
pub struct HydratedSequence {
    pub state: SequenceState,
    pub report: HydrationReport,
}

/// Encode a single `[width]` head vector into pre-allocated affine code and coefficient slices,
/// reusing `words` across vectors (zero per-vector heap allocations).
#[allow(clippy::too_many_arguments)]
fn encode_affine_vec_into(
    vec_slice: &[f32],
    width: usize,
    bits: u8,
    divisor: usize,
    per_word: usize,
    levels: u32,
    words: &mut [u32],
    codes_dst: &mut [u8],
    coeff_dst: &mut [u8],
) -> Result<(), MongrelKvError> {
    let groups_per_vec = width / divisor;
    let bits_u32 = u32::from(bits);
    let levels_f32 = levels as f32;
    let direct_word_pack = divisor.is_multiple_of(per_word);
    if !direct_word_pack {
        words.fill(0);
    }
    let per_word_shift = per_word.trailing_zeros();
    let per_word_mask = per_word - 1;
    let mut code_byte_cursor = 0usize;

    for g in 0..groups_per_vec {
        let g_start = g * divisor;
        let g_slice = &vec_slice[g_start..g_start + divisor];
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &x in g_slice {
            if !x.is_finite() {
                return Err(MongrelKvError::Validation(
                    "non-finite value encountered during affine KV encoding".into(),
                ));
            }
            low = low.min(x);
            high = high.max(x);
        }
        let clow = low.clamp(-65504.0, 65504.0);
        let chigh = high.clamp(-65504.0, 65504.0);
        let zero_bits = f32_to_f16(clow);
        let zero = f16_to_f32(zero_bits);
        let mut scale_bits = f32_to_f16((chigh - clow) / levels_f32);
        let mut scale = f16_to_f32(scale_bits);
        if levels_f32.mul_add(scale, zero) > 65504.0 {
            scale_bits = f32_to_f16((65504.0 - zero) / levels_f32);
            scale = f16_to_f32(scale_bits);
            if levels_f32.mul_add(scale, zero) > 65504.0 {
                let u = scale.to_bits();
                let exp = (u >> 23) & 0xFF;
                let ulp_exp = if (u & 0x007F_FFFF) != 0 {
                    exp.saturating_sub(10)
                } else {
                    exp.saturating_sub(11)
                };
                let ulp = f32::from_bits(ulp_exp << 23);
                scale_bits = f32_to_f16(scale - ulp);
                scale = f16_to_f32(scale_bits);
            }
        }
        if f16_is_non_finite(zero_bits) || f16_is_non_finite(scale_bits) {
            return Err(MongrelKvError::Validation(
                "affine KV coefficient overflowed FP16".into(),
            ));
        }
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        if direct_word_pack {
            let group_code_bytes = (divisor / per_word) * 4;
            let dst_words = &mut codes_dst[code_byte_cursor..code_byte_cursor + group_code_bytes];
            if per_word == 4 {
                for (c, dst) in g_slice
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_words.as_chunks_mut::<4>().0)
                {
                    let q = |x: f32| -> u32 {
                        let raw = (x - zero).mul_add(inv, 0.5);
                        if raw <= 0.0 {
                            0u32
                        } else {
                            (raw as u32).min(levels)
                        }
                    };
                    let acc = q(c[0]) | (q(c[1]) << 8) | (q(c[2]) << 16) | (q(c[3]) << 24);
                    *dst = acc.to_le_bytes();
                }
            } else if per_word == 8 {
                for (c, dst) in g_slice
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(dst_words.as_chunks_mut::<4>().0)
                {
                    let q = |x: f32| -> u32 {
                        let raw = (x - zero).mul_add(inv, 0.5);
                        if raw <= 0.0 {
                            0u32
                        } else {
                            (raw as u32).min(levels)
                        }
                    };
                    let acc = q(c[0])
                        | (q(c[1]) << 4)
                        | (q(c[2]) << 8)
                        | (q(c[3]) << 12)
                        | (q(c[4]) << 16)
                        | (q(c[5]) << 20)
                        | (q(c[6]) << 24)
                        | (q(c[7]) << 28);
                    *dst = acc.to_le_bytes();
                }
            } else {
                for (chunk, dst) in g_slice
                    .chunks_exact(per_word)
                    .zip(dst_words.as_chunks_mut::<4>().0)
                {
                    let mut acc = 0u32;
                    let mut shift = 0u32;
                    for &x in chunk {
                        let raw = (x - zero).mul_add(inv, 0.5);
                        let code = if raw <= 0.0 {
                            0u32
                        } else {
                            (raw as u32).min(levels)
                        };
                        acc |= code << shift;
                        shift += bits_u32;
                    }
                    *dst = acc.to_le_bytes();
                }
            }
            code_byte_cursor += group_code_bytes;
        } else {
            for (offset, &x) in g_slice.iter().enumerate() {
                let i = g_start + offset;
                let word = i >> per_word_shift;
                let lane = i & per_word_mask;
                let raw = (x - zero).mul_add(inv, 0.5);
                let code = if raw <= 0.0 {
                    0u32
                } else {
                    (raw as u32).min(levels)
                };
                words[word] |= code << ((lane as u32) * bits_u32);
            }
        }
        let c_off = g * 4;
        coeff_dst[c_off..c_off + 2].copy_from_slice(&scale_bits.to_le_bytes());
        coeff_dst[c_off + 2..c_off + 4].copy_from_slice(&zero_bits.to_le_bytes());
    }
    if !direct_word_pack {
        for (w, dst) in words.iter().zip(codes_dst.as_chunks_mut::<4>().0) {
            *dst = w.to_le_bytes();
        }
    }
    Ok(())
}

/// Exact Rust equivalent of Magnitude's `affine_encode` (`attention.seismic` lines 40-77).
///
/// Encodes `[rows, heads, width]` finite FP32 values into:
/// - `codes_bytes`: `[rows, heads, words]` little-endian `u32` packed `bits`-bit codes
/// - `coeff_bytes`: `[rows, heads, 2 * groups]` little-endian IEEE-754 `f16` `(scale, zero)` pairs
pub fn encode_affine_kv_planes(
    values: &[f32],
    rows: usize,
    heads: usize,
    width: usize,
    bits: u8,
    group: usize,
) -> Result<(Vec<u8>, Vec<u8>), MongrelKvError> {
    if bits == 0 || bits > 32 || !32usize.is_multiple_of(usize::from(bits)) {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "unsupported affine KV bit width {bits}"
        )));
    }
    let divisor = if group == 0 { width } else { group };
    if width == 0 || divisor == 0 || !width.is_multiple_of(divisor) {
        return Err(MongrelKvError::Validation(format!(
            "affine KV width {width} is not divisible by group {divisor}"
        )));
    }
    let total_vecs = rows
        .checked_mul(heads)
        .ok_or_else(|| MongrelKvError::Validation("affine KV vector count overflow".into()))?;
    let expected_el = total_vecs
        .checked_mul(width)
        .ok_or_else(|| MongrelKvError::Validation("affine KV element count overflow".into()))?;
    if values.len() != expected_el {
        return Err(MongrelKvError::Validation(format!(
            "affine KV value slice len {} != expected {expected_el}",
            values.len()
        )));
    }
    let per_word = 32usize / usize::from(bits);
    let words_per_vec = width / per_word;
    let groups_per_vec = width / divisor;
    let levels = (1u32 << u32::from(bits)) - 1;

    let codes_stride = words_per_vec * 4;
    let coeff_stride = groups_per_vec * 4;
    let mut codes_bytes = vec![0u8; total_vecs * codes_stride];
    let mut coeff_bytes = vec![0u8; total_vecs * coeff_stride];
    let mut words = vec![0u32; words_per_vec];

    for vec_idx in 0..total_vecs {
        let base = vec_idx * width;
        encode_affine_vec_into(
            &values[base..base + width],
            width,
            bits,
            divisor,
            per_word,
            levels,
            &mut words,
            &mut codes_bytes[vec_idx * codes_stride..(vec_idx + 1) * codes_stride],
            &mut coeff_bytes[vec_idx * coeff_stride..(vec_idx + 1) * coeff_stride],
        )?;
    }

    Ok((codes_bytes, coeff_bytes))
}

/// Exact inverse of [`encode_affine_kv_planes`] (`attention.seismic` `affine_decode`).
pub fn decode_affine_kv_planes(
    codes_bytes: &[u8],
    coeff_bytes: &[u8],
    rows: usize,
    heads: usize,
    width: usize,
    bits: u8,
    group: usize,
) -> Result<Vec<f32>, MongrelKvError> {
    if bits == 0 || bits > 32 || !32usize.is_multiple_of(usize::from(bits)) {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "unsupported affine KV bit width {bits}"
        )));
    }
    let divisor = if group == 0 { width } else { group };
    if width == 0 || divisor == 0 || !width.is_multiple_of(divisor) {
        return Err(MongrelKvError::Validation(format!(
            "affine KV width {width} is not divisible by group {divisor}"
        )));
    }
    let per_word = 32usize / usize::from(bits);
    let words_per_vec = width / per_word;
    let groups_per_vec = width / divisor;
    let total_vecs = rows * heads;
    if codes_bytes.len() != total_vecs * words_per_vec * 4
        || coeff_bytes.len() != total_vecs * groups_per_vec * 4
    {
        return Err(MongrelKvError::Validation(
            "affine KV plane byte lengths do not match geometry".into(),
        ));
    }
    let mask = (1u32 << u32::from(bits)) - 1;
    let mut out = Vec::with_capacity(total_vecs * width);
    for vec_idx in 0..total_vecs {
        let c_base = vec_idx * words_per_vec * 4;
        let k_base = vec_idx * groups_per_vec * 4;
        for i in 0..width {
            let word_idx = i / per_word;
            let lane = i % per_word;
            let w_off = c_base + word_idx * 4;
            let word = u32::from_le_bytes([
                codes_bytes[w_off],
                codes_bytes[w_off + 1],
                codes_bytes[w_off + 2],
                codes_bytes[w_off + 3],
            ]);
            let code = (word >> ((lane as u32) * u32::from(bits))) & mask;
            let g = i / divisor;
            let g_off = k_base + g * 4;
            let scale_bits = u16::from_le_bytes([coeff_bytes[g_off], coeff_bytes[g_off + 1]]);
            let zero_bits = u16::from_le_bytes([coeff_bytes[g_off + 2], coeff_bytes[g_off + 3]]);
            if f16_is_non_finite(scale_bits) || f16_is_non_finite(zero_bits) {
                return Err(MongrelKvError::Validation(
                    "affine KV coefficient plane contains non-finite FP16".into(),
                ));
            }
            let val = (code as f32).mul_add(f16_to_f32(scale_bits), f16_to_f32(zero_bits));
            if !val.is_finite() {
                return Err(MongrelKvError::Validation(
                    "affine KV decode produced non-finite value".into(),
                ));
            }
            out.push(val);
        }
    }
    Ok(out)
}

/// Validate that every 4-byte LE float in `bytes` is finite.
#[inline]
fn validate_f32_le_bytes(bytes: &[u8], label: &str) -> Result<(), MongrelKvError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(MongrelKvError::Validation(format!(
            "{label} F32 byte length {} not divisible by 4",
            bytes.len()
        )));
    }
    for chunk in bytes.as_chunks::<4>().0 {
        if !f32::from_le_bytes(*chunk).is_finite() {
            return Err(MongrelKvError::Validation(format!(
                "{label} contains a non-finite FP32 value"
            )));
        }
    }
    Ok(())
}

/// Validate that every 2-byte LE BF16 value in `bytes` is finite.
#[inline]
fn validate_bf16_le_bytes(bytes: &[u8], label: &str) -> Result<(), MongrelKvError> {
    for chunk in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*chunk);
        if bf16_is_non_finite(bits) {
            return Err(MongrelKvError::Validation(format!(
                "{label} contains non-finite BF16 value (0x{bits:04x})"
            )));
        }
    }
    Ok(())
}

/// Validate that every 2-byte LE FP16 value in `bytes` is finite.
#[inline]
fn validate_f16_le_bytes(bytes: &[u8], label: &str) -> Result<(), MongrelKvError> {
    for chunk in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*chunk);
        if f16_is_non_finite(bits) {
            return Err(MongrelKvError::Validation(format!(
                "{label} contains non-finite FP16 value (0x{bits:04x})"
            )));
        }
    }
    Ok(())
}

/// Zero-copy numeric validation of an MKKV tensor slice matching `mongrelkv::mkkv::validate_tensor_numeric`.
fn validate_mkkv_tensor_numeric(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    label: &str,
) -> Result<(), MongrelKvError> {
    match quant {
        KvQuantKind::Bf16 => validate_bf16_le_bytes(data, label),
        KvQuantKind::Int8Group32 => {
            for (grp, sb) in data
                .as_chunks::<32>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0)
            {
                let s_bits = u16::from_le_bytes(*sb);
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 contains negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 contains non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if grp.contains(&0x80u8) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 contains non-canonical quantized value -128"
                    )));
                }
                if s_bits == 0 && grp.iter().any(|&b| b != 0) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 has zero scale with non-zero quantized element"
                    )));
                }
            }
            Ok(())
        }
        KvQuantKind::Int4Group32 => validate_f16_le_bytes(scales_f16, label),
    }
}

/// Zero-copy numeric validation of hybrid recurrent wire bytes (`Fp32`, `Bf16`, or `Int8Group32`).
fn validate_recurrent_wire_bytes(
    bytes: &[u8],
    n_elements: usize,
    quant: HybridRecurrentQuant,
    label: &str,
) -> Result<(), MongrelKvError> {
    match quant {
        HybridRecurrentQuant::Fp32 => validate_f32_le_bytes(bytes, label),
        HybridRecurrentQuant::Bf16 => validate_bf16_le_bytes(bytes, label),
        HybridRecurrentQuant::Int8Group32 => {
            let mut cursor = 0usize;
            let mut remaining = n_elements;
            while remaining > 0 {
                let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                let s_bits = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
                cursor += 2;
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                let grp = &bytes[cursor..cursor + group_len];
                if grp.contains(&0x80u8) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains non-canonical quantized value -128"
                    )));
                }
                if s_bits == 0 && grp.iter().any(|&b| b != 0) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 has zero scale with non-zero quantized element"
                    )));
                }
                cursor += group_len;
                remaining -= group_len;
            }
            debug_assert_eq!(cursor, bytes.len());
            Ok(())
        }
    }
}

/// Zero-copy slice view of one layer inside an `MKKV` v1 or v2 binary page.
struct MkkvLayerView<'a> {
    layer_id: u16,
    head_dim: u16,
    is_global: bool,
    quant: KvQuantKind,
    k_data: &'a [u8],
    v_data: &'a [u8],
    k_scales_f16: &'a [u8],
    v_scales_f16: &'a [u8],
}

/// Zero-copy parsed structural view of an `MKKV` v1 or v2 binary page.
struct MkkvWireView<'a> {
    scope: Option<MongrelKvScope>,
    #[allow(dead_code)]
    scope_id: u8,
    quant: KvQuantKind,
    group_size: u16,
    n_tokens: u32,
    n_kv_heads: u16,
    is_mixed_v2: bool,
    layers: Vec<MkkvLayerView<'a>>,
}

impl<'a> MkkvWireView<'a> {
    fn resolve_limit_env(
        var_name: &str,
        default_bytes: usize,
        hard_max: usize,
    ) -> Result<usize, MongrelKvError> {
        match std::env::var(var_name) {
            Ok(raw) => {
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(MongrelKvError::Validation(format!(
                        "{var_name} must be a positive base-10 integer byte count"
                    )));
                }
                let parsed = raw.parse::<usize>().map_err(|_| {
                    MongrelKvError::Validation(format!(
                        "{var_name} value '{raw}' exceeds supported integer range"
                    ))
                })?;
                if parsed == 0 || parsed > hard_max {
                    return Err(MongrelKvError::Validation(format!(
                        "{var_name} ({parsed}) must be in 1..={hard_max}"
                    )));
                }
                Ok(parsed)
            }
            Err(std::env::VarError::NotPresent) => Ok(default_bytes),
            Err(std::env::VarError::NotUnicode(_)) => Err(MongrelKvError::Validation(format!(
                "{var_name} must be valid UTF-8 ASCII digits"
            ))),
        }
    }

    fn parse(bytes: &'a [u8]) -> Result<Self, MongrelKvError> {
        let default_blob = (1024usize * 1024 * 1024).max(MAX_MKKV_BLOB_BYTES);
        #[cfg(target_pointer_width = "64")]
        let (default_decoded, hard_blob, hard_decoded) = (
            4usize * 1024 * 1024 * 1024,
            4usize * 1024 * 1024 * 1024,
            16usize * 1024 * 1024 * 1024,
        );
        #[cfg(not(target_pointer_width = "64"))]
        let (default_decoded, hard_blob, hard_decoded) = (usize::MAX, usize::MAX, usize::MAX);
        let max_blob_bytes =
            Self::resolve_limit_env("MONGRELKV_MAX_BLOB_BYTES", default_blob, hard_blob)?;
        let max_decoded_bytes =
            Self::resolve_limit_env("MONGRELKV_MAX_DECODED_BYTES", default_decoded, hard_decoded)?;
        let format_cap_hint = |var_name: &str, required: usize, hard_max: usize| -> String {
            if required > hard_max {
                format!("exceeds hard maximum {hard_max} bytes")
            } else {
                format!("set {var_name} to at least {required} to override")
            }
        };
        if bytes.len() > max_blob_bytes {
            let hint = format_cap_hint("MONGRELKV_MAX_BLOB_BYTES", bytes.len(), hard_blob);
            return Err(MongrelKvError::Validation(format!(
                "MKKV blob length {} exceeds limit {max_blob_bytes} ({hint})",
                bytes.len()
            )));
        }
        if bytes.len() < MKKV_HEADER_BYTES {
            return Err(MongrelKvError::Validation(format!(
                "MKKV blob truncated: {} bytes < {MKKV_HEADER_BYTES}-byte header",
                bytes.len()
            )));
        }
        if bytes[0..4] != MKKV_MAGIC {
            return Err(MongrelKvError::Validation(
                "MKKV magic mismatch (expected 'MKKV')".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let scope_id = bytes[6];
        let is_generic_global = scope_id == MKKV_SCOPE_ID_GENERIC_GLOBAL;
        let scope = if is_generic_global {
            None
        } else {
            Some(MongrelKvScope::from_wire_id(scope_id)?)
        };
        let quant_byte = bytes[7];
        let group_size = u16::from_le_bytes([bytes[8], bytes[9]]);
        let n_kv_heads = u16::from_le_bytes([bytes[10], bytes[11]]);
        let n_tokens = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let n_layers = u16::from_le_bytes([bytes[16], bytes[17]]) as usize;
        let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
        if flags != 0 {
            return Err(MongrelKvError::Validation(format!(
                "unsupported non-zero MKKV flags 0x{flags:04x}"
            )));
        }
        if n_tokens == 0 || n_kv_heads == 0 {
            return Err(MongrelKvError::Validation(
                "MKKV n_tokens and n_kv_heads must be >= 1".into(),
            ));
        }
        if is_generic_global {
            if n_layers == 0 || n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
                return Err(MongrelKvError::Validation(format!(
                    "MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
                )));
            }
        } else {
            let s = scope.expect("legacy scope checked above");
            let expected_layers = s.layer_ids();
            if n_layers != expected_layers.len() {
                return Err(MongrelKvError::Validation(format!(
                    "MKKV header n_layers ({n_layers}) != expected {} for scope {}",
                    expected_layers.len(),
                    s.as_str()
                )));
            }
        }

        let advance_slice =
            |cursor: &mut usize, len: usize, label: &str| -> Result<&'a [u8], MongrelKvError> {
                let start = *cursor;
                let end = start.checked_add(len).ok_or_else(|| {
                    MongrelKvError::Validation("MKKV slice offset overflow".into())
                })?;
                let slice = bytes.get(start..end).ok_or_else(|| {
                    MongrelKvError::Validation(format!(
                        "MKKV truncated {label}: need {len} bytes at offset {start}"
                    ))
                })?;
                *cursor = end;
                Ok(slice)
            };

        let accumulate_expanded_budget = |expanded_fp32_bytes: &mut usize,
                                          head_dim: u16|
         -> Result<(), MongrelKvError> {
            let n_el = (n_tokens as usize)
                .checked_mul(n_kv_heads as usize)
                .and_then(|v| v.checked_mul(head_dim as usize))
                .ok_or_else(|| MongrelKvError::Validation("MKKV element count overflow".into()))?;
            let layer_fp32 = n_el.checked_mul(8).ok_or_else(|| {
                MongrelKvError::Validation("MKKV expanded FP32 byte size overflow".into())
            })?;
            *expanded_fp32_bytes =
                expanded_fp32_bytes.checked_add(layer_fp32).ok_or_else(|| {
                    MongrelKvError::Validation("MKKV total expanded FP32 overflow".into())
                })?;
            Ok(())
        };

        match version {
            MKKV_VERSION_V1 => {
                let quant = KvQuantKind::from_v1_u8(quant_byte).ok_or_else(|| {
                    MongrelKvError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}"))
                })?;
                if group_size != quant.group_size() {
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV group_size ({group_size}) does not match {} (expected {})",
                        quant.as_str(),
                        quant.group_size()
                    )));
                }
                let mut pos = MKKV_HEADER_BYTES;
                let mut expanded_fp32_bytes = 0usize;
                let mut layers = Vec::with_capacity(n_layers);
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let desc_end = pos
                        .checked_add(MKKV_V1_LAYER_DESC_BYTES)
                        .ok_or_else(|| MongrelKvError::Validation("MKKV offset overflow".into()))?;
                    let d = bytes.get(pos..desc_end).ok_or_else(|| {
                        MongrelKvError::Validation("MKKV truncated v1 layer descriptor".into())
                    })?;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    let is_global_byte = d[4];
                    if head_dim == 0 {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    if is_global_byte > 1 {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV invalid is_global byte {is_global_byte}"
                        )));
                    }
                    let exp_global = if is_generic_global {
                        if let Some(prev) = prev_lid {
                            if layer_id <= prev {
                                return Err(MongrelKvError::Validation(format!(
                                    "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
                                )));
                            }
                        }
                        prev_lid = Some(layer_id);
                        if is_global_byte != 1 {
                            return Err(MongrelKvError::Validation(format!(
                                "MKKV v1 generic_global layer {layer_id} requires is_global=1"
                            )));
                        }
                        true
                    } else {
                        let s = scope.expect("legacy scope checked above");
                        let exp_id = s.layer_ids()[idx];
                        if layer_id != exp_id {
                            return Err(MongrelKvError::Validation(format!(
                                "MKKV layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                                s.as_str()
                            )));
                        }
                        let g = MongrelKvScope::is_global_layer(exp_id);
                        if (is_global_byte == 1) != g {
                            return Err(MongrelKvError::Validation(format!(
                                "MKKV layer {exp_id} is_global={} does not match expected {g}",
                                is_global_byte == 1
                            )));
                        }
                        g
                    };
                    if d[5] != 0 {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV non-zero reserved descriptor byte 0x{:02x}",
                            d[5]
                        )));
                    }
                    let k_len = u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize;
                    let v_len = u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize;
                    let ks_len = u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize;
                    let vs_len = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
                    let (exp_dlen, exp_slen) = mongrelkv::mkkv::expected_layer_lengths(
                        quant, n_tokens, n_kv_heads, head_dim,
                    )?;
                    if k_len != exp_dlen
                        || v_len != exp_dlen
                        || ks_len != exp_slen
                        || vs_len != exp_slen
                    {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV layer {layer_id} descriptor lengths ({k_len}/{v_len}/{ks_len}/{vs_len}) != expected ({exp_dlen}/{exp_dlen}/{exp_slen}/{exp_slen})"
                        )));
                    }
                    accumulate_expanded_budget(&mut expanded_fp32_bytes, head_dim)?;
                    pos = desc_end;
                    let k_data = advance_slice(&mut pos, k_len, "k_data")?;
                    let v_data = advance_slice(&mut pos, v_len, "v_data")?;
                    let k_scales_f16 = advance_slice(&mut pos, ks_len, "k_scales_f16")?;
                    let v_scales_f16 = advance_slice(&mut pos, vs_len, "v_scales_f16")?;
                    layers.push(MkkvLayerView {
                        layer_id,
                        head_dim,
                        is_global: exp_global,
                        quant,
                        k_data,
                        v_data,
                        k_scales_f16,
                        v_scales_f16,
                    });
                }
                if pos != bytes.len() {
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV trailing bytes after payload: {} unexpected byte(s)",
                        bytes.len() - pos
                    )));
                }
                if expanded_fp32_bytes > max_decoded_bytes {
                    let hint = format_cap_hint(
                        "MONGRELKV_MAX_DECODED_BYTES",
                        expanded_fp32_bytes,
                        hard_decoded,
                    );
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
                    )));
                }
                Ok(Self {
                    scope,
                    scope_id,
                    quant,
                    group_size,
                    n_tokens,
                    n_kv_heads,
                    is_mixed_v2: false,
                    layers,
                })
            }
            MKKV_VERSION_V2 => {
                if quant_byte != MKKV_QUANT_MIXED_V2 {
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0x{MKKV_QUANT_MIXED_V2:02x}"
                    )));
                }
                if group_size != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV v2 header group_size ({group_size}) must be 0"
                    )));
                }
                let mut pos = MKKV_HEADER_BYTES;
                let mut expanded_fp32_bytes = 0usize;
                let mut layers = Vec::with_capacity(n_layers);
                let mut prev_lid: Option<u16> = None;
                for idx in 0..n_layers {
                    let desc_end = pos.checked_add(MKKV_V2_LAYER_DESC_BYTES).ok_or_else(|| {
                        MongrelKvError::Validation("MKKV v2 offset overflow".into())
                    })?;
                    let d = bytes.get(pos..desc_end).ok_or_else(|| {
                        MongrelKvError::Validation("MKKV v2 truncated layer descriptor".into())
                    })?;
                    let layer_id = u16::from_le_bytes([d[0], d[1]]);
                    let head_dim = u16::from_le_bytes([d[2], d[3]]);
                    if head_dim == 0 {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} head_dim must be >= 1"
                        )));
                    }
                    let exp_global = if is_generic_global {
                        if let Some(prev) = prev_lid {
                            if layer_id <= prev {
                                return Err(MongrelKvError::Validation(format!(
                                    "MKKV v2 generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
                                )));
                            }
                        }
                        prev_lid = Some(layer_id);
                        true
                    } else {
                        let s = scope.expect("legacy scope checked above");
                        let exp_id = s.layer_ids()[idx];
                        if layer_id != exp_id {
                            return Err(MongrelKvError::Validation(format!(
                                "MKKV v2 layer id ({layer_id}) does not match expected {exp_id} for scope {}",
                                s.as_str()
                            )));
                        }
                        MongrelKvScope::is_global_layer(exp_id)
                    };
                    let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                        MongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} invalid layer_quant_id {} (expected 1=bf16, 2=int8_g32, 3=int4_g32)",
                            d[4]
                        ))
                    })?;
                    let layer_gs = d[5];
                    let exp_gs = lq.group_size() as u8;
                    if layer_gs != exp_gs {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} layer_group_size ({layer_gs}) != expected {exp_gs} for {}",
                            lq.as_str()
                        )));
                    }
                    if d[6] != 0 || d[7] != 0 {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} non-zero reserved bytes (0x{:02x}, 0x{:02x})",
                            d[6], d[7]
                        )));
                    }
                    let k_len = u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize;
                    let v_len = u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize;
                    let ks_len = u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize;
                    let vs_len = u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize;
                    let (exp_dlen, exp_slen) = mongrelkv::mkkv::expected_layer_lengths(
                        lq, n_tokens, n_kv_heads, head_dim,
                    )?;
                    if k_len != exp_dlen
                        || v_len != exp_dlen
                        || ks_len != exp_slen
                        || vs_len != exp_slen
                    {
                        return Err(MongrelKvError::Validation(format!(
                            "MKKV v2 layer {layer_id} descriptor lengths ({k_len}/{v_len}/{ks_len}/{vs_len}) != expected ({exp_dlen}/{exp_dlen}/{exp_slen}/{exp_slen})"
                        )));
                    }
                    accumulate_expanded_budget(&mut expanded_fp32_bytes, head_dim)?;
                    pos = desc_end;
                    let k_data = advance_slice(&mut pos, k_len, "k_data")?;
                    let v_data = advance_slice(&mut pos, v_len, "v_data")?;
                    let k_scales_f16 = advance_slice(&mut pos, ks_len, "k_scales_f16")?;
                    let v_scales_f16 = advance_slice(&mut pos, vs_len, "v_scales_f16")?;
                    layers.push(MkkvLayerView {
                        layer_id,
                        head_dim,
                        is_global: exp_global,
                        quant: lq,
                        k_data,
                        v_data,
                        k_scales_f16,
                        v_scales_f16,
                    });
                }
                if pos != bytes.len() {
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV v2 trailing bytes after payload: {} unexpected byte(s)",
                        bytes.len() - pos
                    )));
                }
                if expanded_fp32_bytes > max_decoded_bytes {
                    let hint = format_cap_hint(
                        "MONGRELKV_MAX_DECODED_BYTES",
                        expanded_fp32_bytes,
                        hard_decoded,
                    );
                    return Err(MongrelKvError::Validation(format!(
                        "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
                    )));
                }
                Ok(Self {
                    scope,
                    scope_id,
                    quant: KvQuantKind::Bf16,
                    group_size: 0,
                    n_tokens,
                    n_kv_heads,
                    is_mixed_v2: true,
                    layers,
                })
            }
            other => Err(MongrelKvError::Validation(format!(
                "unsupported MKKV version {other} (expected {MKKV_VERSION_V1} or {MKKV_VERSION_V2})"
            ))),
        }
    }

    fn has_local_layers(&self) -> bool {
        self.layers.iter().any(|l| !l.is_global)
    }

    /// Zero-layer metadata facade for `verify_page_security` (which inspects only scope/quant).
    /// Returns `None` for `scope_id = 8` (`"generic_global"`), verified by
    /// [`Self::verify_manifest_for_generic_global`].
    fn metadata_page(&self) -> Option<MkkvPage> {
        self.scope.map(|scope| MkkvPage {
            scope,
            quant: self.quant,
            group_size: self.group_size,
            n_tokens: self.n_tokens,
            n_kv_heads: self.n_kv_heads,
            is_mixed_v2: self.is_mixed_v2,
            layers: Vec::new(),
        })
    }

    fn verify_manifest_for_generic_global(
        &self,
        manifest: Option<&MemoryPageManifest>,
    ) -> Result<(), MongrelKvError> {
        if self.scope.is_some() {
            return Ok(());
        }
        let Some(m) = manifest else {
            return Ok(());
        };
        if !m.layer_set.is_empty() {
            let expected: Vec<u16> = self.layers.iter().map(|l| l.layer_id).collect();
            if m.layer_set != expected {
                return Err(MongrelKvError::Security(format!(
                    "manifest layer_set {:?} does not match generic_global MKKV layers {:?}",
                    m.layer_set, expected
                )));
            }
        }
        if !m.quantization.is_empty() {
            let exp_q = if self.is_mixed_v2 {
                "mixed_v2"
            } else {
                self.quant.as_str()
            };
            let quant_matches = m.quantization == exp_q
                || (m.quantization == "none"
                    && !self.is_mixed_v2
                    && self.quant == KvQuantKind::Bf16);
            if !quant_matches {
                return Err(MongrelKvError::Security(format!(
                    "manifest quantization '{}' does not match MKKV '{}'",
                    m.quantization, exp_q
                )));
            }
        }
        Ok(())
    }

    fn validate_all_numeric(&self) -> Result<(), MongrelKvError> {
        let total_bytes: usize = self
            .layers
            .iter()
            .map(|l| l.k_data.len() + l.v_data.len())
            .sum();
        let check_layer = |l: &MkkvLayerView<'_>| -> Result<(), MongrelKvError> {
            validate_mkkv_tensor_numeric(l.k_data, l.k_scales_f16, l.quant, "MKKV K")?;
            validate_mkkv_tensor_numeric(l.v_data, l.v_scales_f16, l.quant, "MKKV V")?;
            Ok(())
        };
        if total_bytes >= PARALLEL_WORK_THRESHOLD_BYTES && self.layers.len() > 1 {
            seismic_threads::pool::par_for_results(&self.layers, check_layer)?;
        } else {
            for l in &self.layers {
                check_layer(l)?;
            }
        }
        Ok(())
    }
}

/// Zero-copy slice view of one layer inside an `MHSP` v1/v2 page.
struct MhspLayerView<'a> {
    row: Qwen4LayerRow,
    k_bytes: Option<&'a [u8]>,
    v_bytes: Option<&'a [u8]>,
    indexer_ring_bytes: Option<&'a [u8]>,
    indexer_pooled_bytes: Option<&'a [u8]>,
    gdn_conv_bytes: Option<&'a [u8]>,
    gdn_state_bytes: Option<&'a [u8]>,
}

/// Zero-copy parsed structural view of an `MHSP` v1/v2 page.
struct MhspWireView<'a> {
    envelope: HybridEnvelope,
    recurrent_quant: HybridRecurrentQuant,
    header: Qwen4Header,
    layers: Vec<MhspLayerView<'a>>,
    ple_conv_bytes: &'a [u8],
    tok_hist_bytes: &'a [u8],
    last_h_nextn_bytes: &'a [u8],
    gdn_state_elements: usize,
}

fn split_hybrid_header_payload<'a>(
    bytes: &'a [u8],
    env: &HybridEnvelope,
) -> Result<(&'a [u8], &'a [u8]), MongrelKvError> {
    let header_end = env.header_bytes as usize;
    let header = bytes
        .get(HYBRID_ENVELOPE_BYTES..header_end)
        .ok_or_else(|| {
            MongrelKvError::Validation("hybrid-state family header is out of bounds".into())
        })?;
    let payload_end = header_end
        .checked_add(env.payload_bytes as usize)
        .ok_or_else(|| MongrelKvError::Validation("hybrid-state payload offset overflow".into()))?;
    let payload = bytes.get(header_end..payload_end).ok_or_else(|| {
        MongrelKvError::Validation("hybrid-state payload is out of bounds".into())
    })?;
    Ok((header, payload))
}

impl<'a> MhspWireView<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, MongrelKvError> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Qwen4 {
            return Err(MongrelKvError::Validation(format!(
                "expected an MHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_hybrid_header_payload(bytes, &envelope)?;
        if header_bytes.len() != MHSP_FIXED_HEADER_BYTES {
            return Err(MongrelKvError::Validation(format!(
                "MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {}",
                header_bytes.len()
            )));
        }
        let mut u32s = [0u32; 18];
        for (i, slot) in u32s.iter_mut().enumerate() {
            let off = i * 4;
            *slot = u32::from_le_bytes([
                header_bytes[off],
                header_bytes[off + 1],
                header_bytes[off + 2],
                header_bytes[off + 3],
            ]);
        }
        let header = Qwen4Header {
            hidden: u32s[0],
            n_layers: u32s[1],
            n_qsa: u32s[2],
            n_gdn: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            idx_hd: u32s[6],
            idx_kpool: u32s[7],
            ple_index: u32s[8],
            hc: u32s[9],
            gdn_nk: u32s[10],
            gdn_nv: u32s[11],
            gdn_dk: u32s[12],
            gdn_dv: u32s[13],
            gdn_dconv: u32s[14],
            ple_conv_k: u32s[15],
            ple_ngram: u32s[16],
            vocab: u32s[17],
            kv_type: Qwen4KvType::from_u8(header_bytes[72])?,
            has_mtp: header_bytes[73],
            enable_thinking: header_bytes[74],
            reserved: header_bytes[75],
        };
        header.validate()?;

        let n_pos = envelope.n_pos;
        let kv_bytes = header.kv_tensor_bytes(n_pos)?;
        let ring_el = header.indexer_ring_elements()?;
        let conv_el = header.gdn_conv_elements()?;
        let state_el = header.gdn_state_elements()?;

        let expected_rows = (header.n_layers as usize)
            .checked_add(header.has_mtp as usize)
            .ok_or_else(|| MongrelKvError::Validation("MHSP n_layers + has_mtp overflow".into()))?;
        let max_rows = payload_bytes.len() / MHSP_LAYER_ROW_BYTES;
        if expected_rows > max_rows {
            return Err(MongrelKvError::Validation(format!(
                "MHSP per-layer table declares {expected_rows} rows but only {max_rows} fit"
            )));
        }
        let mut cursor = 0usize;
        let mut rows = Vec::with_capacity(expected_rows);
        for _ in 0..expected_rows {
            let d = &payload_bytes[cursor..cursor + MHSP_LAYER_ROW_BYTES];
            cursor += MHSP_LAYER_ROW_BYTES;
            let row = Qwen4LayerRow {
                layer_id: u16::from_le_bytes([d[0], d[1]]),
                layer_type: d[2],
                presence: d[3],
                pool_stride: u32::from_le_bytes([d[4], d[5], d[6], d[7]]),
                n_pool: u32::from_le_bytes([d[8], d[9], d[10], d[11]]),
                reserved: u32::from_le_bytes([d[12], d[13], d[14], d[15]]),
            };
            row.validate(n_pos)?;
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                if header.idx_hd == 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP layer {} has PRESENCE_INDEXER set but header idx_hd == 0",
                        row.layer_id
                    )));
                }
                if row.pool_stride != header.idx_kpool {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP layer {} indexer pool_stride {} != header idx_kpool {}",
                        row.layer_id, row.pool_stride, header.idx_kpool
                    )));
                }
            }
            rows.push(row);
        }

        // Validate layer-type counts, uniqueness, and MTP layer_id.
        let mut qsa_rows = 0u32;
        let mut gdn_rows = 0u32;
        let mut mtp_rows = 0u32;
        let mut seen_ids = BTreeSet::new();
        for row in &rows {
            match row.layer_type {
                MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_GDN => {
                    if row.layer_type == MHSP_LAYER_TYPE_QSA {
                        qsa_rows += 1;
                    } else {
                        gdn_rows += 1;
                    }
                    if u32::from(row.layer_id) >= header.n_layers {
                        return Err(MongrelKvError::Validation(format!(
                            "MHSP layer {} must have layer_id < n_layers {}",
                            row.layer_id, header.n_layers
                        )));
                    }
                    if !seen_ids.insert(row.layer_id) {
                        return Err(MongrelKvError::Validation(format!(
                            "MHSP duplicate layer_id {}",
                            row.layer_id
                        )));
                    }
                }
                MHSP_LAYER_TYPE_MTP => {
                    mtp_rows += 1;
                    if u32::from(row.layer_id) != header.n_layers {
                        return Err(MongrelKvError::Validation(format!(
                            "MHSP MTP layer_id {} != n_layers {}",
                            row.layer_id, header.n_layers
                        )));
                    }
                }
                other => {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP layer {} unknown layer_type {other}",
                        row.layer_id
                    )));
                }
            }
        }
        if qsa_rows != header.n_qsa
            || gdn_rows != header.n_gdn
            || mtp_rows != u32::from(header.has_mtp)
        {
            return Err(MongrelKvError::Validation(
                "MHSP layer-type row counts disagree with header".into(),
            ));
        }

        let ple_bytes = checked_byte_len(
            &[header.ple_conv_elements()? as u64, 4],
            "MHSP PLE conv bytes",
        )?;
        let tok_hist_bytes_len = checked_byte_len(&[n_pos as u64, 4], "MHSP tok_hist bytes")?;
        let nextn_bytes = checked_byte_len(
            &[header.nextn_elements()? as u64, 4],
            "MHSP last_h_nextn bytes",
        )?;
        let kv_f32_tensor_bytes = header.kv_f32_bytes(n_pos)?;
        let ring_bytes = checked_byte_len(&[ring_el as u64, 4], "MHSP indexer ring bytes")?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "MHSP GDN conv bytes")?;
        let state_wire_bytes =
            recurrent_quant.encoded_byte_len(state_el, "MHSP GDN state bytes")?;
        let state_fp32_bytes =
            checked_byte_len(&[state_el as u64, 4], "MHSP expanded FP32 GDN state bytes")?;

        let mut expected_body_bytes = 0usize;
        let mut expanded_body_bytes = 0usize;
        for row in &rows {
            if row.presence & MHSP_PRESENCE_KV != 0 {
                let kv_pair = checked_byte_len(&[2, kv_bytes as u64], "MHSP KV pair bytes")?;
                let kv_f32_pair =
                    checked_byte_len(&[2, kv_f32_tensor_bytes as u64], "MHSP KV FP32 pair bytes")?;
                expected_body_bytes =
                    expected_body_bytes.checked_add(kv_pair).ok_or_else(|| {
                        MongrelKvError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes =
                    expanded_body_bytes
                        .checked_add(kv_f32_pair)
                        .ok_or_else(|| {
                            MongrelKvError::Validation("MHSP expanded size overflow".into())
                        })?;
            }
            if row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let pooled_bytes = checked_byte_len(
                    &[row.n_pool as u64, header.idx_hd as u64, 4],
                    "MHSP pooled indexer bytes",
                )?;
                expected_body_bytes = expected_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(ring_bytes)
                    .and_then(|v| v.checked_add(pooled_bytes))
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_CONV != 0 {
                expected_body_bytes =
                    expected_body_bytes.checked_add(conv_bytes).ok_or_else(|| {
                        MongrelKvError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes =
                    expanded_body_bytes.checked_add(conv_bytes).ok_or_else(|| {
                        MongrelKvError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
            if row.presence & MHSP_PRESENCE_GDN != 0 {
                expected_body_bytes = expected_body_bytes
                    .checked_add(state_wire_bytes)
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP payload size overflow".into())
                    })?;
                expanded_body_bytes = expanded_body_bytes
                    .checked_add(state_fp32_bytes)
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP expanded size overflow".into())
                    })?;
            }
        }
        expected_body_bytes = expected_body_bytes
            .checked_add(ple_bytes)
            .and_then(|v| v.checked_add(tok_hist_bytes_len))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| MongrelKvError::Validation("MHSP payload size overflow".into()))?;
        if expected_body_bytes != payload_bytes.len() - cursor {
            return Err(MongrelKvError::Validation(format!(
                "MHSP payload body length {} != expected {expected_body_bytes}",
                payload_bytes.len() - cursor
            )));
        }
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(expected_rows * MHSP_LAYER_ROW_BYTES)
            .and_then(|v| v.checked_add(expanded_body_bytes))
            .and_then(|v| v.checked_add(ple_bytes))
            .and_then(|v| v.checked_add(tok_hist_bytes_len))
            .and_then(|v| v.checked_add(nextn_bytes))
            .ok_or_else(|| MongrelKvError::Validation("MHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MongrelKvError::Validation(format!(
                "MHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut layers: Vec<MhspLayerView<'a>> = rows
            .into_iter()
            .map(|row| MhspLayerView {
                row,
                k_bytes: None,
                v_bytes: None,
                indexer_ring_bytes: None,
                indexer_pooled_bytes: None,
                gdn_conv_bytes: None,
                gdn_state_bytes: None,
            })
            .collect();

        let take = |cur: &mut usize, len: usize| -> &'a [u8] {
            let s = &payload_bytes[*cur..*cur + len];
            *cur += len;
            s
        };
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_KV != 0 {
                l.k_bytes = Some(take(&mut cursor, kv_bytes));
                l.v_bytes = Some(take(&mut cursor, kv_bytes));
            }
        }
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_INDEXER != 0 {
                let pooled_bytes = (l.row.n_pool as usize) * (header.idx_hd as usize) * 4;
                l.indexer_ring_bytes = Some(take(&mut cursor, ring_bytes));
                l.indexer_pooled_bytes = Some(take(&mut cursor, pooled_bytes));
            }
        }
        for l in &mut layers {
            if l.row.presence & MHSP_PRESENCE_CONV != 0 {
                l.gdn_conv_bytes = Some(take(&mut cursor, conv_bytes));
            }
            if l.row.presence & MHSP_PRESENCE_GDN != 0 {
                l.gdn_state_bytes = Some(take(&mut cursor, state_wire_bytes));
            }
        }
        let ple_conv_bytes = take(&mut cursor, ple_bytes);
        let tok_hist_bytes = take(&mut cursor, tok_hist_bytes_len);
        let last_h_nextn_bytes = take(&mut cursor, nextn_bytes);
        debug_assert_eq!(cursor, payload_bytes.len());

        // Validate `tok_hist` bounds and envelope `prefix_token_sha256` directly on LE wire bytes.
        for (idx, chunk) in tok_hist_bytes.as_chunks::<4>().0.iter().enumerate() {
            let tok = i32::from_le_bytes(*chunk);
            if tok < 0 || (tok as u64) >= header.vocab as u64 {
                return Err(MongrelKvError::Validation(format!(
                    "MHSP tok_hist[{idx}] = {tok} outside [0, vocab={})",
                    header.vocab
                )));
            }
        }
        if !constant_time_eq(&sha256_bytes(tok_hist_bytes), &envelope.prefix_token_sha256) {
            return Err(MongrelKvError::Validation(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))".into(),
            ));
        }

        Ok(Self {
            envelope,
            recurrent_quant,
            header,
            layers,
            ple_conv_bytes,
            tok_hist_bytes,
            last_h_nextn_bytes,
            gdn_state_elements: state_el,
        })
    }

    fn validate_all_numeric(&self) -> Result<(), MongrelKvError> {
        validate_f32_le_bytes(self.ple_conv_bytes, "MHSP PLE conv")?;
        validate_f32_le_bytes(self.last_h_nextn_bytes, "MHSP last_h_nextn")?;
        let is_q8 = self.header.kv_type.is_q8_0();
        let n_pos = self.envelope.n_pos;
        let n_kv_heads = self.header.n_kv_heads;
        let head_dim = self.header.head_dim;
        let rquant = self.recurrent_quant;
        let state_el = self.gdn_state_elements;

        let check_layer = |l: &MhspLayerView<'_>| -> Result<(), MongrelKvError> {
            if let (Some(k), Some(v)) = (l.k_bytes, l.v_bytes) {
                validate_hybrid_kv_bytes(k, is_q8, n_pos, n_kv_heads, head_dim, "MHSP K")?;
                validate_hybrid_kv_bytes(v, is_q8, n_pos, n_kv_heads, head_dim, "MHSP V")?;
            }
            if let (Some(ring), Some(pooled)) = (l.indexer_ring_bytes, l.indexer_pooled_bytes) {
                validate_f32_le_bytes(ring, "MHSP indexer ring")?;
                validate_f32_le_bytes(pooled, "MHSP indexer pooled")?;
            }
            if let Some(conv) = l.gdn_conv_bytes {
                validate_f32_le_bytes(conv, "MHSP GDN conv")?;
            }
            if let Some(st) = l.gdn_state_bytes {
                validate_recurrent_wire_bytes(st, state_el, rquant, "MHSP GDN state")?;
            }
            Ok(())
        };
        if self.envelope.payload_bytes as usize >= PARALLEL_WORK_THRESHOLD_BYTES
            && self.layers.len() > 1
        {
            seismic_threads::pool::par_for_results(&self.layers, check_layer)?;
        } else {
            for l in &self.layers {
                check_layer(l)?;
            }
        }
        Ok(())
    }
}

/// Zero-copy slice view of one Mamba-2 layer inside a `CHSP` v1/v2 page.
struct ChspMambaView<'a> {
    conv_bytes: &'a [u8],
    ssm_bytes: &'a [u8],
}

/// Zero-copy slice view of one attention layer inside a `CHSP` v1/v2 page.
struct ChspAttnView<'a> {
    k_bytes: &'a [u8],
    v_bytes: &'a [u8],
}

/// Zero-copy parsed structural view of a `CHSP` v1/v2 page.
struct ChspWireView<'a> {
    envelope: HybridEnvelope,
    recurrent_quant: HybridRecurrentQuant,
    header: CascadeHeader,
    mamba_layers: Vec<ChspMambaView<'a>>,
    attn_layers: Vec<ChspAttnView<'a>>,
    last_hidden_bytes: &'a [u8],
    ssm_elements: usize,
}

impl<'a> ChspWireView<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, MongrelKvError> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(MongrelKvError::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_hybrid_header_payload(bytes, &envelope)?;
        if header_bytes.len() < mongrelkv::CHSP_FIXED_HEADER_BYTES {
            return Err(MongrelKvError::Validation(
                "CHSP family header truncated".into(),
            ));
        }
        let mut u32s = [0u32; 13];
        for (i, slot) in u32s.iter_mut().enumerate() {
            let off = i * 4;
            *slot = u32::from_le_bytes([
                header_bytes[off],
                header_bytes[off + 1],
                header_bytes[off + 2],
                header_bytes[off + 3],
            ]);
        }
        let kv_type = CascadeKvType::from_u8(header_bytes[52])?;
        let last_hidden_valid = header_bytes[53];
        let contract_len = u16::from_le_bytes([header_bytes[54], header_bytes[55]]) as usize;
        let pattern_len = u16::from_le_bytes([header_bytes[56], header_bytes[57]]) as usize;
        let var_end = mongrelkv::CHSP_FIXED_HEADER_BYTES
            .checked_add(contract_len)
            .and_then(|v| v.checked_add(pattern_len))
            .ok_or_else(|| MongrelKvError::Validation("CHSP header length overflow".into()))?;
        if var_end != header_bytes.len() {
            return Err(MongrelKvError::Validation(format!(
                "CHSP family header length {} != expected {var_end}",
                header_bytes.len()
            )));
        }
        let c_start = mongrelkv::CHSP_FIXED_HEADER_BYTES;
        let p_start = c_start + contract_len;
        let header = CascadeHeader {
            hidden: u32s[0],
            n_mamba: u32s[1],
            n_attn: u32s[2],
            n_heads: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            rope_dim: u32s[6],
            ssm_conv_kernel: u32s[7],
            ssm_inner_size: u32s[8],
            ssm_n_groups: u32s[9],
            ssm_state_size: u32s[10],
            ssm_n_heads: u32s[11],
            ssm_head_dim: u32s[12],
            kv_type,
            last_hidden_valid,
            position_contract: header_bytes[c_start..p_start].to_vec(),
            layer_pattern: header_bytes[p_start..var_end].to_vec(),
        };
        header.validate()?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = recurrent_quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_bytes = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| MongrelKvError::Validation("CHSP mamba layer byte overflow".into()))?;
        let total_mamba_bytes = checked_byte_len(
            &[header.n_mamba as u64, mamba_layer_bytes as u64],
            "CHSP total mamba payload bytes",
        )?;
        let total_attn_bytes = checked_byte_len(
            &[header.n_attn as u64, 2, tensor_bytes as u64],
            "CHSP total attention payload bytes",
        )?;
        let last_hidden_bytes_len =
            checked_byte_len(&[header.hidden as u64, 4], "CHSP last_hidden bytes")?;
        let expected_payload_bytes = total_mamba_bytes
            .checked_add(total_attn_bytes)
            .and_then(|v| v.checked_add(last_hidden_bytes_len))
            .ok_or_else(|| MongrelKvError::Validation("CHSP total payload size overflow".into()))?;
        if expected_payload_bytes != payload_bytes.len() {
            return Err(MongrelKvError::Validation(format!(
                "CHSP payload length {} does not match header geometry ({expected_payload_bytes} bytes expected)",
                payload_bytes.len()
            )));
        }

        let expanded_mamba_layer = checked_byte_len(
            &[
                (conv_el as u64).checked_add(ssm_el as u64).ok_or_else(|| {
                    MongrelKvError::Validation("CHSP expanded mamba overflow".into())
                })?,
                4,
            ],
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_attn_bytes = checked_byte_len(
            &[
                header.n_attn as u64,
                2,
                header.attn_f32_tensor_bytes(envelope.n_pos)? as u64,
            ],
            "CHSP materialized FP32 attention payload",
        )?;
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(checked_byte_len(
                &[header.n_mamba as u64, expanded_mamba_layer as u64],
                "CHSP expanded FP32 mamba payload",
            )?)
            .and_then(|v| v.checked_add(expanded_attn_bytes))
            .and_then(|v| v.checked_add(last_hidden_bytes_len))
            .ok_or_else(|| MongrelKvError::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_PAGE_BYTES {
            return Err(MongrelKvError::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let mut cursor = 0usize;
        let mut take = |len: usize| -> &'a [u8] {
            let s = &payload_bytes[cursor..cursor + len];
            cursor += len;
            s
        };
        let mut mamba_layers = Vec::with_capacity(header.n_mamba as usize);
        for _ in 0..header.n_mamba {
            let c = take(conv_bytes);
            let s = take(ssm_bytes);
            mamba_layers.push(ChspMambaView {
                conv_bytes: c,
                ssm_bytes: s,
            });
        }
        let mut attn_layers = Vec::with_capacity(header.n_attn as usize);
        for _ in 0..header.n_attn {
            let k = take(tensor_bytes);
            let v = take(tensor_bytes);
            attn_layers.push(ChspAttnView {
                k_bytes: k,
                v_bytes: v,
            });
        }
        let last_hidden_bytes = take(last_hidden_bytes_len);
        debug_assert_eq!(cursor, payload_bytes.len());

        Ok(Self {
            envelope,
            recurrent_quant,
            header,
            mamba_layers,
            attn_layers,
            last_hidden_bytes,
            ssm_elements: ssm_el,
        })
    }

    fn validate_all_numeric(&self) -> Result<(), MongrelKvError> {
        validate_f32_le_bytes(self.last_hidden_bytes, "CHSP last_hidden")?;
        let rquant = self.recurrent_quant;
        let ssm_el = self.ssm_elements;
        let is_q8 = self.header.kv_type.is_q8_0();
        let n_pos = self.envelope.n_pos;
        let n_kv_heads = self.header.n_kv_heads;
        let head_dim = self.header.head_dim;

        let check_mamba = |m: &ChspMambaView<'_>| -> Result<(), MongrelKvError> {
            validate_f32_le_bytes(m.conv_bytes, "CHSP conv")?;
            validate_recurrent_wire_bytes(m.ssm_bytes, ssm_el, rquant, "CHSP SSM")?;
            Ok(())
        };
        let check_attn = |a: &ChspAttnView<'_>| -> Result<(), MongrelKvError> {
            validate_hybrid_kv_bytes(a.k_bytes, is_q8, n_pos, n_kv_heads, head_dim, "CHSP K")?;
            validate_hybrid_kv_bytes(a.v_bytes, is_q8, n_pos, n_kv_heads, head_dim, "CHSP V")?;
            Ok(())
        };
        if self.envelope.payload_bytes as usize >= PARALLEL_WORK_THRESHOLD_BYTES {
            let (r1, r2) = seismic_threads::pool::join(
                || seismic_threads::pool::par_for_results(&self.mamba_layers, check_mamba),
                || seismic_threads::pool::par_for_results(&self.attn_layers, check_attn),
            );
            r1?;
            r2?;
        } else {
            for m in &self.mamba_layers {
                check_mamba(m)?;
            }
            for a in &self.attn_layers {
                check_attn(a)?;
            }
        }
        Ok(())
    }
}

/// Convert validated LE F32 wire bytes directly into dense target `dtype` (`F32`, `BF16`, or `F16`)
/// without an intermediate `Vec<f32>`.
fn stage_f32_le_bytes_as_dtype(
    wire_f32: &[u8],
    dtype: DType,
    label: &str,
) -> Result<Vec<u8>, MongrelKvError> {
    if !wire_f32.len().is_multiple_of(4) {
        return Err(MongrelKvError::Validation(format!(
            "{label} F32 byte length {} not divisible by 4",
            wire_f32.len()
        )));
    }
    let n = wire_f32.len() / 4;
    match dtype {
        DType::F32 => {
            validate_f32_le_bytes(wire_f32, label)?;
            Ok(wire_f32.to_vec())
        }
        DType::BF16 => {
            let mut out = vec![0u8; n * 2];
            for (c, d) in wire_f32
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<2>().0)
            {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} contains non-finite FP32 value"
                    )));
                }
                let bits = f32_to_bf16(v);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed BF16 during encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
            Ok(out)
        }
        DType::F16 => {
            let mut out = vec![0u8; n * 2];
            for (c, d) in wire_f32
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<2>().0)
            {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} contains non-finite FP32 value"
                    )));
                }
                let bits = f32_to_f16(v);
                if f16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed FP16 during encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
            Ok(out)
        }
        other => Err(MongrelKvError::UnsupportedArchitecture(format!(
            "unsupported dense tensor dtype {other:?}"
        ))),
    }
}

/// Fused single-pass recurrent state staging directly from wire bytes (`Fp32`, `Bf16`, or `Int8Group32`)
/// into target LE F32 bank bytes (direct `memcpy` for `v1 Fp32`, zero intermediate `Vec<f32>` for `v2`).
fn stage_recurrent_state_to_f32_le_bytes(
    wire_bytes: &[u8],
    n_elements: usize,
    quant: HybridRecurrentQuant,
    label: &str,
) -> Result<Vec<u8>, MongrelKvError> {
    match quant {
        HybridRecurrentQuant::Fp32 => {
            validate_f32_le_bytes(wire_bytes, label)?;
            Ok(wire_bytes.to_vec())
        }
        HybridRecurrentQuant::Bf16 => {
            let mut out = vec![0u8; n_elements * 4];
            for (c, d) in wire_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<4>().0)
            {
                let bits = u16::from_le_bytes(*c);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} contains a non-finite BF16 value (0x{bits:04x})"
                    )));
                }
                *d = bf16_to_f32(bits).to_le_bytes();
            }
            Ok(out)
        }
        HybridRecurrentQuant::Int8Group32 => {
            let mut out = vec![0u8; n_elements * 4];
            let dst_chunks = out.as_chunks_mut::<4>().0;
            let mut cursor = 0usize;
            let mut dst_pos = 0usize;
            let mut remaining = n_elements;
            while remaining > 0 {
                let group_len = remaining.min(HYBRID_RECURRENT_GROUP_SIZE);
                let s_bits = u16::from_le_bytes([wire_bytes[cursor], wire_bytes[cursor + 1]]);
                cursor += 2;
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains a negative FP16 scale (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains a non-finite FP16 scale (0x{s_bits:04x})"
                    )));
                }
                let grp = &wire_bytes[cursor..cursor + group_len];
                if grp.contains(&0x80u8) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} Int8Group32 contains non-canonical quantized value -128"
                    )));
                }
                if s_bits == 0 {
                    if grp.iter().any(|&b| b != 0) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} Int8Group32 has zero scale with non-zero quantized element"
                        )));
                    }
                    // `out` is already zero-initialized.
                } else {
                    let scale = f16_to_f32(s_bits);
                    for (&raw_q, d) in grp
                        .iter()
                        .zip(&mut dst_chunks[dst_pos..dst_pos + group_len])
                    {
                        *d = ((raw_q as i8 as f32) * scale).to_le_bytes();
                    }
                }
                cursor += group_len;
                dst_pos += group_len;
                remaining -= group_len;
            }
            debug_assert_eq!(cursor, wire_bytes.len());
            Ok(out)
        }
    }
}

/// Fused single-pass `ConvWindow` staging directly from wire LE F32 bytes into a full zero-padded
/// bank component buffer (zero intermediate `Vec<f32>`, single allocation, direct `memcpy` for F32).
fn stage_conv_window_wire_bytes(
    wire_f32: &[u8],
    spec: &ComponentSpec,
    expected_history_rows: usize,
    channels: usize,
) -> Result<Vec<u8>, MongrelKvError> {
    if spec.shape.len() != 2 {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "expected 2D ConvWindow shape, got {:?}",
            spec.shape
        )));
    }
    let total_rows = spec.shape[0];
    if spec.shape[1] != channels || total_rows < expected_history_rows {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "ConvWindow shape {:?} incompatible with [{expected_history_rows}, {channels}]",
            spec.shape
        )));
    }
    let expected_el = expected_history_rows
        .checked_mul(channels)
        .ok_or_else(|| MongrelKvError::Validation("conv element count overflow".into()))?;
    if wire_f32.len() != expected_el * 4 {
        return Err(MongrelKvError::Validation(format!(
            "conv_state byte length {} != expected {}",
            wire_f32.len(),
            expected_el * 4
        )));
    }
    let full_bytes = spec
        .bytes()
        .map_err(|e| MongrelKvError::Validation(format!("ConvWindow bytes: {e}")))?;
    let mut out = vec![0u8; full_bytes];
    match spec.dtype {
        DType::F32 => {
            validate_f32_le_bytes(wire_f32, "conv_state")?;
            out[..wire_f32.len()].copy_from_slice(wire_f32);
        }
        DType::BF16 => {
            for (c, d) in wire_f32
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out[..expected_el * 2].as_chunks_mut::<2>().0)
            {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite FP32 value in conv_state".into(),
                    ));
                }
                let bits = f32_to_bf16(v);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed BF16 during conv_state encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
        }
        DType::F16 => {
            for (c, d) in wire_f32
                .as_chunks::<4>()
                .0
                .iter()
                .zip(out[..expected_el * 2].as_chunks_mut::<2>().0)
            {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite FP32 value in conv_state".into(),
                    ));
                }
                let bits = f32_to_f16(v);
                if f16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed FP16 during conv_state encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
        }
        other => {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported ConvWindow dtype {other:?}"
            )));
        }
    }
    Ok(out)
}

/// Decode dense tensor bytes (`F32`, `BF16`, or `F16`) back into finite FP32 values.
fn decode_dense_to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>, MongrelKvError> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(MongrelKvError::Validation(
                    "F32 buffer byte length not divisible by 4".into(),
                ));
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite F32 value in state store".into(),
                    ));
                }
                out.push(v);
            }
            Ok(out)
        }
        DType::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(MongrelKvError::Validation(
                    "BF16 buffer byte length not divisible by 2".into(),
                ));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if mongrelkv::bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "non-finite BF16 value in state store".into(),
                    ));
                }
                out.push(bf16_to_f32(bits));
            }
            Ok(out)
        }
        DType::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(MongrelKvError::Validation(
                    "F16 buffer byte length not divisible by 2".into(),
                ));
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if f16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "non-finite F16 value in state store".into(),
                    ));
                }
                out.push(f16_to_f32(bits));
            }
            Ok(out)
        }
        other => Err(MongrelKvError::UnsupportedArchitecture(format!(
            "unsupported dense tensor dtype {other:?}"
        ))),
    }
}

/// Staged host bytes for one physical region of one history domain.
struct StagedPlaneWrite {
    domain: HistoryDomainId,
    region: usize,
    row_bytes: usize,
    bytes: Vec<u8>,
}

/// Staged host bytes for one physical component of a recurrent bank.
struct StagedRecurrentWrite {
    component_index: usize,
    bytes: Vec<u8>,
}

/// Pre-resolved plane layout descriptor for one Key or Value tensor (100% `Send + Sync`).
#[derive(Clone, Copy)]
enum PlaneTarget {
    Dense {
        region: usize,
        row_bytes: usize,
        dtype: DType,
    },
    Affine {
        codes_region: usize,
        codes_row_bytes: usize,
        coeff_region: usize,
        coeff_row_bytes: usize,
        bits: u8,
        group: usize,
    },
}

fn resolve_component_kv_targets(
    component: &ComponentDescriptor,
) -> Result<(PlaneTarget, Option<PlaneTarget>), MongrelKvError> {
    let planes = component.planes();
    let mut cursor = 0usize;
    let key_target = match component.codec.key {
        Codec::Dense { dtype } => {
            let desc = &planes[cursor];
            debug_assert_eq!(desc.vector, VectorKind::Key);
            debug_assert_eq!(desc.name, PlaneName::Dense);
            cursor += 1;
            PlaneTarget::Dense {
                region: 0,
                row_bytes: desc.row_bytes,
                dtype,
            }
        }
        Codec::Affine {
            bits,
            group,
            scale_dtype: DType::F16,
        } => {
            let codes_desc = &planes[cursor];
            let coeff_desc = &planes[cursor + 1];
            debug_assert_eq!(codes_desc.vector, VectorKind::Key);
            debug_assert_eq!(codes_desc.name, PlaneName::Codes);
            debug_assert_eq!(coeff_desc.name, PlaneName::Coefficients);
            cursor += 2;
            PlaneTarget::Affine {
                codes_region: 0,
                codes_row_bytes: codes_desc.row_bytes,
                coeff_region: 1,
                coeff_row_bytes: coeff_desc.row_bytes,
                bits,
                group,
            }
        }
        other => {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported KV key codec {other:?} for MongrelKV hydration"
            )));
        }
    };

    let value_target = match component.codec.value {
        HistoryValue::Own { codec, width: _ } => match codec {
            Codec::Dense { dtype } => {
                let desc = &planes[cursor];
                debug_assert_eq!(desc.vector, VectorKind::Value);
                debug_assert_eq!(desc.name, PlaneName::Dense);
                Some(PlaneTarget::Dense {
                    region: cursor,
                    row_bytes: desc.row_bytes,
                    dtype,
                })
            }
            Codec::Affine {
                bits,
                group,
                scale_dtype: DType::F16,
            } => {
                let codes_desc = &planes[cursor];
                let coeff_desc = &planes[cursor + 1];
                debug_assert_eq!(codes_desc.vector, VectorKind::Value);
                debug_assert_eq!(codes_desc.name, PlaneName::Codes);
                debug_assert_eq!(coeff_desc.name, PlaneName::Coefficients);
                Some(PlaneTarget::Affine {
                    codes_region: cursor,
                    codes_row_bytes: codes_desc.row_bytes,
                    coeff_region: cursor + 1,
                    coeff_row_bytes: coeff_desc.row_bytes,
                    bits,
                    group,
                })
            }
            other => {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "unsupported KV value codec {other:?} for MongrelKV hydration"
                )));
            }
        },
        HistoryValue::Key => None,
        HistoryValue::None => {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "cannot hydrate attention KV into a value-less component".into(),
            ));
        }
    };
    Ok((key_target, value_target))
}

fn offset_plane_target(target: PlaneTarget, region_base: usize) -> PlaneTarget {
    match target {
        PlaneTarget::Dense {
            region,
            row_bytes,
            dtype,
        } => PlaneTarget::Dense {
            region: region_base + region,
            row_bytes,
            dtype,
        },
        PlaneTarget::Affine {
            codes_region,
            codes_row_bytes,
            coeff_region,
            coeff_row_bytes,
            bits,
            group,
        } => PlaneTarget::Affine {
            codes_region: region_base + codes_region,
            codes_row_bytes,
            coeff_region: region_base + coeff_region,
            coeff_row_bytes,
            bits,
            group,
        },
    }
}

/// Dequantize a single `[width]` head vector from an MKKV slice into `dst` (L1-hot scratch).
fn dequant_mkkv_vec_into_f32(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    elem_start: usize,
    dst: &mut [f32],
    label: &str,
) -> Result<(), MongrelKvError> {
    let width = dst.len();
    match quant {
        KvQuantKind::Bf16 => {
            let src = &data[elem_start * 2..(elem_start + width) * 2];
            for (c, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                let bits = u16::from_le_bytes(*c);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} BF16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
                *d = bf16_to_f32(bits);
            }
        }
        KvQuantKind::Int8Group32 => {
            let g_start = elem_start / 32;
            let g_count = width / 32;
            let src_q = &data[elem_start..elem_start + width];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for ((grp, sb), dst_grp) in src_q
                .as_chunks::<32>()
                .0
                .iter()
                .zip(src_s.as_chunks::<2>().0)
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(*sb);
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                if grp.contains(&0x80u8) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int8_g32 contains non-canonical quantized value -128"
                    )));
                }
                if s_bits == 0 {
                    if grp.iter().any(|&b| b != 0) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 has zero scale with non-zero quantized element"
                        )));
                    }
                    dst_grp.fill(0.0);
                } else {
                    let scale = f16_to_f32(s_bits);
                    for (&b, d) in grp.iter().zip(dst_grp.iter_mut()) {
                        *d = (b as i8 as f32) * scale;
                    }
                }
            }
        }
        KvQuantKind::Int4Group32 => {
            let g_start = elem_start / 32;
            let g_count = width / 32;
            let src_p = &data[elem_start / 2..(elem_start + width) / 2];
            let src_s = &scales_f16[g_start * 2..(g_start + g_count) * 2];
            for ((grp, sb), dst_grp) in src_p
                .as_chunks::<16>()
                .0
                .iter()
                .zip(src_s.as_chunks::<2>().0)
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(*sb);
                if f16_is_non_finite(s_bits) {
                    return Err(MongrelKvError::Validation(format!(
                        "{label} int4_g32 scale contains non-finite FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_to_f32(s_bits);
                for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                    let lo = ((packed as i8) << 4) >> 4;
                    let hi = (packed as i8) >> 4;
                    pair_dst[0] = (lo as f32) * scale;
                    pair_dst[1] = (hi as f32) * scale;
                }
            }
        }
    }
    Ok(())
}

/// Dequantize a single `[width]` head vector from hybrid F16 or Q8_0 wire bytes into `dst`.
fn dequant_hybrid_vec_into_f32(
    raw: &[u8],
    is_q8: bool,
    elem_start: usize,
    dst: &mut [f32],
    label: &str,
) -> Result<(), MongrelKvError> {
    let width = dst.len();
    if !is_q8 {
        let src = &raw[elem_start * 2..(elem_start + width) * 2];
        for (c, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            let bits = u16::from_le_bytes(*c);
            if f16_is_non_finite(bits) {
                return Err(MongrelKvError::Validation(format!(
                    "{label} contains non-finite FP16 value (0x{bits:04x})"
                )));
            }
            *d = f16_to_f32(bits);
        }
    } else {
        let blk_start = elem_start / 32;
        let blk_count = width / 32;
        let src = &raw[blk_start * Q8_0_BLOCK_BYTES..(blk_start + blk_count) * Q8_0_BLOCK_BYTES];
        for (blk, dst_grp) in src
            .as_chunks::<Q8_0_BLOCK_BYTES>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<32>().0)
        {
            let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
            if f16_is_non_finite(s_bits) {
                return Err(MongrelKvError::Validation(format!(
                    "{label} contains non-finite FP16 scale (0x{s_bits:04x})"
                )));
            }
            let scale = f16_to_f32(s_bits);
            for (&raw_q, d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                *d = (raw_q as i8 as f32) * scale;
            }
        }
    }
    Ok(())
}

/// Fused single-pass MKKV (`Bf16`/`Int8Group32`/`Int4Group32`) -> `Codec::Dense { dtype }` when `delta_pos == 0`.
fn encode_mkkv_direct_dense(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
    dtype: DType,
    label: &str,
) -> Result<Vec<u8>, MongrelKvError> {
    match quant {
        KvQuantKind::Bf16 => match dtype {
            DType::BF16 => {
                validate_bf16_le_bytes(data, label)?;
                Ok(data.to_vec())
            }
            DType::F32 => {
                let mut out = vec![0u8; n_elements * 4];
                for (c, d) in data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<4>().0)
                {
                    let bits = u16::from_le_bytes(*c);
                    if bf16_is_non_finite(bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite BF16 value (0x{bits:04x})"
                        )));
                    }
                    *d = bf16_to_f32(bits).to_le_bytes();
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = vec![0u8; n_elements * 2];
                for (c, d) in data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<2>().0)
                {
                    let bits = u16::from_le_bytes(*c);
                    if bf16_is_non_finite(bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite BF16 value (0x{bits:04x})"
                        )));
                    }
                    let h = f32_to_f16(bf16_to_f32(bits));
                    if f16_is_non_finite(h) {
                        return Err(MongrelKvError::Validation(
                            "FP32 value overflowed FP16 during encoding".into(),
                        ));
                    }
                    *d = h.to_le_bytes();
                }
                Ok(out)
            }
            other => Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            ))),
        },
        KvQuantKind::Int8Group32 => match dtype {
            DType::F32 => {
                let mut out = vec![0u8; n_elements * 4];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if (s_bits & 0x8000) != 0 || f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 scale invalid (0x{s_bits:04x})"
                        )));
                    }
                    if grp.contains(&0x80u8) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 {
                        if grp.iter().any(|&b| b != 0) {
                            return Err(MongrelKvError::Validation(format!(
                                "{label} int8_g32 has zero scale with non-zero quantized element"
                            )));
                        }
                        continue;
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&b, d) in grp.iter().zip(dst_grp.iter_mut()) {
                        *d = ((b as i8 as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut out = vec![0u8; n_elements * 2];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if (s_bits & 0x8000) != 0 || f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 scale invalid (0x{s_bits:04x})"
                        )));
                    }
                    if grp.contains(&0x80u8) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 {
                        if grp.iter().any(|&b| b != 0) {
                            return Err(MongrelKvError::Validation(format!(
                                "{label} int8_g32 has zero scale with non-zero quantized element"
                            )));
                        }
                        continue;
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&b, d) in grp.iter().zip(dst_grp.iter_mut()) {
                        *d = f32_to_bf16((b as i8 as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = vec![0u8; n_elements * 2];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if (s_bits & 0x8000) != 0 || f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 scale invalid (0x{s_bits:04x})"
                        )));
                    }
                    if grp.contains(&0x80u8) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int8_g32 contains non-canonical quantized value -128"
                        )));
                    }
                    if s_bits == 0 {
                        if grp.iter().any(|&b| b != 0) {
                            return Err(MongrelKvError::Validation(format!(
                                "{label} int8_g32 has zero scale with non-zero quantized element"
                            )));
                        }
                        continue;
                    }
                    let scale = f16_to_f32(s_bits);
                    let check_ovf = scale > 515.0;
                    for (&b, d) in grp.iter().zip(dst_grp.iter_mut()) {
                        let h = f32_to_f16((b as i8 as f32) * scale);
                        if check_ovf && f16_is_non_finite(h) {
                            return Err(MongrelKvError::Validation(
                                "FP32 value overflowed FP16 during encoding".into(),
                            ));
                        }
                        *d = h.to_le_bytes();
                    }
                }
                Ok(out)
            }
            other => Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            ))),
        },
        KvQuantKind::Int4Group32 => match dtype {
            DType::F32 => {
                let mut out = vec![0u8; n_elements * 4];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int4_g32 scale non-finite (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                        let lo = ((packed as i8) << 4) >> 4;
                        let hi = (packed as i8) >> 4;
                        pair_dst[0] = ((lo as f32) * scale).to_le_bytes();
                        pair_dst[1] = ((hi as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut out = vec![0u8; n_elements * 2];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int4_g32 scale non-finite (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                        let lo = ((packed as i8) << 4) >> 4;
                        let hi = (packed as i8) >> 4;
                        pair_dst[0] = f32_to_bf16((lo as f32) * scale).to_le_bytes();
                        pair_dst[1] = f32_to_bf16((hi as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = vec![0u8; n_elements * 2];
                for ((grp, sb), dst_grp) in data
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(scales_f16.as_chunks::<2>().0)
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes(*sb);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} int4_g32 scale non-finite (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    let check_ovf = scale.abs() > 8188.0;
                    for (&packed, pair_dst) in grp.iter().zip(dst_grp.as_chunks_mut::<2>().0) {
                        let lo = ((packed as i8) << 4) >> 4;
                        let hi = (packed as i8) >> 4;
                        let h0 = f32_to_f16((lo as f32) * scale);
                        let h1 = f32_to_f16((hi as f32) * scale);
                        if check_ovf && (f16_is_non_finite(h0) || f16_is_non_finite(h1)) {
                            return Err(MongrelKvError::Validation(
                                "FP32 value overflowed FP16 during encoding".into(),
                            ));
                        }
                        pair_dst[0] = h0.to_le_bytes();
                        pair_dst[1] = h1.to_le_bytes();
                    }
                }
                Ok(out)
            }
            other => Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            ))),
        },
    }
}

/// Fused single-pass hybrid (`F16` / `Q8_0`) -> `Codec::Dense { dtype }` (direct `memcpy` for `F16 -> F16`).
fn encode_hybrid_direct_dense(
    raw: &[u8],
    is_q8: bool,
    n_elements: usize,
    dtype: DType,
    label: &str,
) -> Result<Vec<u8>, MongrelKvError> {
    if !is_q8 {
        match dtype {
            DType::F16 => {
                validate_f16_le_bytes(raw, label)?;
                Ok(raw.to_vec())
            }
            DType::F32 => {
                let mut out = vec![0u8; n_elements * 4];
                for (c, d) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<4>().0)
                {
                    let bits = u16::from_le_bytes(*c);
                    if f16_is_non_finite(bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite FP16 value (0x{bits:04x})"
                        )));
                    }
                    *d = f16_to_f32(bits).to_le_bytes();
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut out = vec![0u8; n_elements * 2];
                for (c, d) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<2>().0)
                {
                    let bits = u16::from_le_bytes(*c);
                    if f16_is_non_finite(bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite FP16 value (0x{bits:04x})"
                        )));
                    }
                    *d = f32_to_bf16(f16_to_f32(bits)).to_le_bytes();
                }
                Ok(out)
            }
            other => Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            ))),
        }
    } else {
        match dtype {
            DType::F32 => {
                let mut out = vec![0u8; n_elements * 4];
                for (blk, dst_grp) in raw
                    .as_chunks::<Q8_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<4>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&raw_q, d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                        *d = ((raw_q as i8 as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut out = vec![0u8; n_elements * 2];
                for (blk, dst_grp) in raw
                    .as_chunks::<Q8_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    for (&raw_q, d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                        *d = f32_to_bf16((raw_q as i8 as f32) * scale).to_le_bytes();
                    }
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = vec![0u8; n_elements * 2];
                for (blk, dst_grp) in raw
                    .as_chunks::<Q8_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<2>().0.as_chunks_mut::<32>().0)
                {
                    let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    if f16_is_non_finite(s_bits) {
                        return Err(MongrelKvError::Validation(format!(
                            "{label} contains non-finite FP16 scale (0x{s_bits:04x})"
                        )));
                    }
                    let scale = f16_to_f32(s_bits);
                    let check_ovf = scale.abs() > 511.75;
                    for (&raw_q, d) in blk[2..].iter().zip(dst_grp.iter_mut()) {
                        let h = f32_to_f16((raw_q as i8 as f32) * scale);
                        if check_ovf && f16_is_non_finite(h) {
                            return Err(MongrelKvError::Validation(
                                "FP32 value overflowed FP16 during encoding".into(),
                            ));
                        }
                        *d = h.to_le_bytes();
                    }
                }
                Ok(out)
            }
            other => Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            ))),
        }
    }
}

/// Encode one L1-hot `[head_dim]` FP32 vector directly into dense target bytes.
fn encode_vec_into_dense(
    head_buf: &[f32],
    dtype: DType,
    dst: &mut [u8],
) -> Result<(), MongrelKvError> {
    match dtype {
        DType::F32 => {
            for (&v, d) in head_buf.iter().zip(dst.as_chunks_mut::<4>().0) {
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite FP32 value in dense tensor encoding".into(),
                    ));
                }
                *d = v.to_le_bytes();
            }
        }
        DType::BF16 => {
            for (&v, d) in head_buf.iter().zip(dst.as_chunks_mut::<2>().0) {
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite FP32 value in dense tensor encoding".into(),
                    ));
                }
                let bits = f32_to_bf16(v);
                if bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed BF16 during encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
        }
        DType::F16 => {
            for (&v, d) in head_buf.iter().zip(dst.as_chunks_mut::<2>().0) {
                if !v.is_finite() {
                    return Err(MongrelKvError::Validation(
                        "non-finite FP32 value in dense tensor encoding".into(),
                    ));
                }
                let bits = f32_to_f16(v);
                if f16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed FP16 during encoding".into(),
                    ));
                }
                *d = bits.to_le_bytes();
            }
        }
        other => {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported dense tensor dtype {other:?}"
            )));
        }
    }
    Ok(())
}

/// Stage one MKKV K or V tensor (or a `[source_token_start .. source_token_start + load_rows)`
/// partial-overlap slice thereof) directly into target `PlaneTarget` buffers (zero full-layer
/// `Vec<f32>`). When slicing a sub-range, validates the full wire tensor numerics so out-of-slice
/// non-finite/non-canonical values still fail closed (`spec/SECURITY.md §3.3`).
#[allow(clippy::too_many_arguments)]
fn stage_mkkv_plane_direct(
    domain: HistoryDomainId,
    target: PlaneTarget,
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    source_token_start: usize,
    load_rows: usize,
    total_rows: usize,
    heads: usize,
    head_dim: usize,
    rope_table: Option<&PartialRopeDeltaTable>,
    label: &str,
) -> Result<Vec<StagedPlaneWrite>, MongrelKvError> {
    if source_token_start
        .checked_add(load_rows)
        .is_none_or(|end| end > total_rows)
    {
        return Err(MongrelKvError::Validation(format!(
            "{label} slice [{source_token_start}..+{load_rows}) exceeds total_rows {total_rows}"
        )));
    }
    let is_partial = source_token_start > 0 || load_rows < total_rows;
    if is_partial {
        validate_mkkv_tensor_numeric(data, scales_f16, quant, label)?;
    }
    if load_rows == 0 {
        return Ok(Vec::new());
    }
    let elems_per_row = heads
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKvError::Validation("KV elements-per-row overflow".into()))?;
    let elem_start = source_token_start
        .checked_mul(elems_per_row)
        .ok_or_else(|| MongrelKvError::Validation("KV slice start overflow".into()))?;
    let total_vecs = load_rows
        .checked_mul(heads)
        .ok_or_else(|| MongrelKvError::Validation("KV vector count overflow".into()))?;
    let n_elements = total_vecs
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKvError::Validation("KV element count overflow".into()))?;
    let elem_end = elem_start
        .checked_add(n_elements)
        .ok_or_else(|| MongrelKvError::Validation("KV slice end overflow".into()))?;
    let (slice_data, slice_scales): (&[u8], &[u8]) = if !is_partial {
        (data, scales_f16)
    } else {
        match quant {
            KvQuantKind::Bf16 => (&data[elem_start * 2..elem_end * 2], &[]),
            KvQuantKind::Int8Group32 => (
                &data[elem_start..elem_end],
                &scales_f16[(elem_start / 32) * 2..(elem_end / 32) * 2],
            ),
            KvQuantKind::Int4Group32 => (
                &data[elem_start / 2..elem_end / 2],
                &scales_f16[(elem_start / 32) * 2..(elem_end / 32) * 2],
            ),
        }
    };

    match target {
        PlaneTarget::Dense {
            region,
            row_bytes,
            dtype,
        } => {
            let bytes = if let Some(tbl) = rope_table {
                let elem_bytes = match dtype {
                    DType::F32 => 4usize,
                    DType::BF16 | DType::F16 => 2usize,
                    other => {
                        return Err(MongrelKvError::UnsupportedArchitecture(format!(
                            "unsupported dense tensor dtype {other:?}"
                        )));
                    }
                };
                let vec_stride = head_dim * elem_bytes;
                let mut out = vec![0u8; total_vecs * vec_stride];
                let mut head_buf = vec![0.0f32; head_dim];
                for v_idx in 0..total_vecs {
                    dequant_mkkv_vec_into_f32(
                        slice_data,
                        slice_scales,
                        quant,
                        v_idx * head_dim,
                        &mut head_buf,
                        label,
                    )?;
                    tbl.apply_in_place(&mut head_buf)?;
                    encode_vec_into_dense(
                        &head_buf,
                        dtype,
                        &mut out[v_idx * vec_stride..(v_idx + 1) * vec_stride],
                    )?;
                }
                out
            } else {
                encode_mkkv_direct_dense(slice_data, slice_scales, quant, n_elements, dtype, label)?
            };
            if bytes.len() != load_rows * row_bytes {
                return Err(MongrelKvError::Validation(
                    "encoded dense KV byte length mismatch".into(),
                ));
            }
            Ok(vec![StagedPlaneWrite {
                domain,
                region,
                row_bytes,
                bytes,
            }])
        }
        PlaneTarget::Affine {
            codes_region,
            codes_row_bytes,
            coeff_region,
            coeff_row_bytes,
            bits,
            group,
        } => {
            if bits == 0 || bits > 32 || !32usize.is_multiple_of(usize::from(bits)) {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "unsupported affine KV bit width {bits}"
                )));
            }
            let divisor = if group == 0 { head_dim } else { group };
            if head_dim == 0 || divisor == 0 || !head_dim.is_multiple_of(divisor) {
                return Err(MongrelKvError::Validation(format!(
                    "affine KV width {head_dim} is not divisible by group {divisor}"
                )));
            }
            let per_word = 32usize / usize::from(bits);
            let words_per_vec = head_dim / per_word;
            let groups_per_vec = head_dim / divisor;
            let levels = (1u32 << u32::from(bits)) - 1;
            let codes_stride = words_per_vec * 4;
            let coeff_stride = groups_per_vec * 4;
            let mut codes = vec![0u8; total_vecs * codes_stride];
            let mut coeffs = vec![0u8; total_vecs * coeff_stride];
            let mut head_buf = vec![0.0f32; head_dim];
            let mut words = vec![0u32; words_per_vec];
            for v_idx in 0..total_vecs {
                dequant_mkkv_vec_into_f32(
                    slice_data,
                    slice_scales,
                    quant,
                    v_idx * head_dim,
                    &mut head_buf,
                    label,
                )?;
                if let Some(tbl) = rope_table {
                    tbl.apply_in_place(&mut head_buf)?;
                }
                encode_affine_vec_into(
                    &head_buf,
                    head_dim,
                    bits,
                    divisor,
                    per_word,
                    levels,
                    &mut words,
                    &mut codes[v_idx * codes_stride..(v_idx + 1) * codes_stride],
                    &mut coeffs[v_idx * coeff_stride..(v_idx + 1) * coeff_stride],
                )?;
            }
            if codes.len() != load_rows * codes_row_bytes
                || coeffs.len() != load_rows * coeff_row_bytes
            {
                return Err(MongrelKvError::Validation(
                    "encoded affine KV byte length mismatch".into(),
                ));
            }
            Ok(vec![
                StagedPlaneWrite {
                    domain,
                    region: codes_region,
                    row_bytes: codes_row_bytes,
                    bytes: codes,
                },
                StagedPlaneWrite {
                    domain,
                    region: coeff_region,
                    row_bytes: coeff_row_bytes,
                    bytes: coeffs,
                },
            ])
        }
    }
}

/// Stage one hybrid (`F16` / `Q8_0`) K or V tensor directly into `PlaneTarget` buffers (zero full-layer `Vec<f32>`).
#[allow(clippy::too_many_arguments)]
fn stage_hybrid_plane_direct(
    domain: HistoryDomainId,
    target: PlaneTarget,
    raw: &[u8],
    is_q8: bool,
    rows: usize,
    heads: usize,
    head_dim: usize,
    label: &str,
) -> Result<Vec<StagedPlaneWrite>, MongrelKvError> {
    let total_vecs = rows
        .checked_mul(heads)
        .ok_or_else(|| MongrelKvError::Validation("hybrid KV vector count overflow".into()))?;
    let n_elements = total_vecs
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKvError::Validation("hybrid KV element count overflow".into()))?;

    match target {
        PlaneTarget::Dense {
            region,
            row_bytes,
            dtype,
        } => {
            let bytes = encode_hybrid_direct_dense(raw, is_q8, n_elements, dtype, label)?;
            if bytes.len() != rows * row_bytes {
                return Err(MongrelKvError::Validation(
                    "encoded dense hybrid KV byte length mismatch".into(),
                ));
            }
            Ok(vec![StagedPlaneWrite {
                domain,
                region,
                row_bytes,
                bytes,
            }])
        }
        PlaneTarget::Affine {
            codes_region,
            codes_row_bytes,
            coeff_region,
            coeff_row_bytes,
            bits,
            group,
        } => {
            if bits == 0 || bits > 32 || !32usize.is_multiple_of(usize::from(bits)) {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "unsupported affine KV bit width {bits}"
                )));
            }
            let divisor = if group == 0 { head_dim } else { group };
            if head_dim == 0 || divisor == 0 || !head_dim.is_multiple_of(divisor) {
                return Err(MongrelKvError::Validation(format!(
                    "affine KV width {head_dim} is not divisible by group {divisor}"
                )));
            }
            let per_word = 32usize / usize::from(bits);
            let words_per_vec = head_dim / per_word;
            let groups_per_vec = head_dim / divisor;
            let levels = (1u32 << u32::from(bits)) - 1;
            let codes_stride = words_per_vec * 4;
            let coeff_stride = groups_per_vec * 4;
            let mut codes = vec![0u8; total_vecs * codes_stride];
            let mut coeffs = vec![0u8; total_vecs * coeff_stride];
            let mut head_buf = vec![0.0f32; head_dim];
            let mut words = vec![0u32; words_per_vec];
            for v_idx in 0..total_vecs {
                dequant_hybrid_vec_into_f32(raw, is_q8, v_idx * head_dim, &mut head_buf, label)?;
                encode_affine_vec_into(
                    &head_buf,
                    head_dim,
                    bits,
                    divisor,
                    per_word,
                    levels,
                    &mut words,
                    &mut codes[v_idx * codes_stride..(v_idx + 1) * codes_stride],
                    &mut coeffs[v_idx * coeff_stride..(v_idx + 1) * coeff_stride],
                )?;
            }
            if codes.len() != rows * codes_row_bytes || coeffs.len() != rows * coeff_row_bytes {
                return Err(MongrelKvError::Validation(
                    "encoded affine hybrid KV byte length mismatch".into(),
                ));
            }
            Ok(vec![
                StagedPlaneWrite {
                    domain,
                    region: codes_region,
                    row_bytes: codes_row_bytes,
                    bytes: codes,
                },
                StagedPlaneWrite {
                    domain,
                    region: coeff_region,
                    row_bytes: coeff_row_bytes,
                    bytes: coeffs,
                },
            ])
        }
    }
}

/// Pure `Send + Sync` per-layer staging task executed across `seismic_threads::pool`.
enum StageJob<'a> {
    MkkvTensor {
        domain: HistoryDomainId,
        target: PlaneTarget,
        data: &'a [u8],
        scales: &'a [u8],
        quant: KvQuantKind,
        source_token_start: usize,
        load_rows: usize,
        total_rows: usize,
        heads: usize,
        head_dim: usize,
        rope_table: Option<Box<PartialRopeDeltaTable>>,
        label: &'static str,
    },
    MkkvValidateOnly {
        data: &'a [u8],
        scales: &'a [u8],
        quant: KvQuantKind,
        label: &'static str,
    },
    HybridKv {
        domain: HistoryDomainId,
        target: PlaneTarget,
        raw: &'a [u8],
        is_q8: bool,
        rows: usize,
        heads: usize,
        head_dim: usize,
        label: &'static str,
    },
    HybridValidateOnly {
        raw: &'a [u8],
        is_q8: bool,
        n_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        label: &'static str,
    },
    DenseF32Plane {
        domain: HistoryDomainId,
        region: usize,
        row_bytes: usize,
        wire_f32: &'a [u8],
        dtype: DType,
        label: &'static str,
    },
    IndexerPending {
        domain: HistoryDomainId,
        region_base: usize,
        key_row_bytes: usize,
        coord_row_bytes: Option<usize>,
        ring_bytes: &'a [u8],
        key_dtype: DType,
        hd: usize,
        n_pos: usize,
        stride: usize,
    },
    RecurrentConv {
        component_index: usize,
        wire_f32: &'a [u8],
        spec: ComponentSpec,
        expected_history_rows: usize,
        channels: usize,
    },
    RecurrentState {
        component_index: usize,
        wire_bytes: &'a [u8],
        n_elements: usize,
        quant: HybridRecurrentQuant,
        expected_bytes: usize,
        label: &'static str,
    },
    ValidateF32 {
        wire_bytes: &'a [u8],
        label: &'static str,
    },
    ValidateRecurrent {
        wire_bytes: &'a [u8],
        n_elements: usize,
        quant: HybridRecurrentQuant,
        label: &'static str,
    },
}

enum StageJobOutput {
    Planes(Vec<StagedPlaneWrite>),
    Recurrent(StagedRecurrentWrite),
    None,
}

fn run_stage_job(job: &StageJob<'_>) -> Result<StageJobOutput, MongrelKvError> {
    match job {
        StageJob::MkkvTensor {
            domain,
            target,
            data,
            scales,
            quant,
            source_token_start,
            load_rows,
            total_rows,
            heads,
            head_dim,
            rope_table,
            label,
        } => Ok(StageJobOutput::Planes(stage_mkkv_plane_direct(
            *domain,
            *target,
            data,
            scales,
            *quant,
            *source_token_start,
            *load_rows,
            *total_rows,
            *heads,
            *head_dim,
            rope_table.as_deref(),
            label,
        )?)),
        StageJob::MkkvValidateOnly {
            data,
            scales,
            quant,
            label,
        } => {
            validate_mkkv_tensor_numeric(data, scales, *quant, label)?;
            Ok(StageJobOutput::None)
        }
        StageJob::HybridKv {
            domain,
            target,
            raw,
            is_q8,
            rows,
            heads,
            head_dim,
            label,
        } => Ok(StageJobOutput::Planes(stage_hybrid_plane_direct(
            *domain, *target, raw, *is_q8, *rows, *heads, *head_dim, label,
        )?)),
        StageJob::HybridValidateOnly {
            raw,
            is_q8,
            n_pos,
            n_kv_heads,
            head_dim,
            label,
        } => {
            validate_hybrid_kv_bytes(raw, *is_q8, *n_pos, *n_kv_heads, *head_dim, label)?;
            Ok(StageJobOutput::None)
        }
        StageJob::DenseF32Plane {
            domain,
            region,
            row_bytes,
            wire_f32,
            dtype,
            label,
        } => {
            let bytes = stage_f32_le_bytes_as_dtype(wire_f32, *dtype, label)?;
            Ok(StageJobOutput::Planes(vec![StagedPlaneWrite {
                domain: *domain,
                region: *region,
                row_bytes: *row_bytes,
                bytes,
            }]))
        }
        StageJob::IndexerPending {
            domain,
            region_base,
            key_row_bytes,
            coord_row_bytes,
            ring_bytes,
            key_dtype,
            hd,
            n_pos,
            stride,
        } => {
            // Validate all 64 ring entries up front to match `Qwen4StatePage::decode` fail-closed semantics.
            validate_f32_le_bytes(ring_bytes, "MHSP indexer ring")?;
            let rem = *n_pos % *stride;
            if rem == 0 {
                return Ok(StageJobOutput::None);
            }
            if rem > MHSP_INDEXER_RING_ENTRIES {
                return Err(MongrelKvError::Validation(
                    "MHSP pending indexer rows exceed ring entries".into(),
                ));
            }
            let first_pos = *n_pos - rem;
            let row_f32_bytes = *hd * 4;
            let mut pending_wire = Vec::with_capacity(rem * row_f32_bytes);
            for m in 0..rem {
                let pos = first_pos + m;
                let ring_slot = pos & (MHSP_INDEXER_RING_ENTRIES - 1);
                let start = ring_slot * row_f32_bytes;
                pending_wire.extend_from_slice(&ring_bytes[start..start + row_f32_bytes]);
            }
            let k_bytes =
                stage_f32_le_bytes_as_dtype(&pending_wire, *key_dtype, "MHSP indexer pending")?;
            let mut out = vec![StagedPlaneWrite {
                domain: *domain,
                region: *region_base,
                row_bytes: *key_row_bytes,
                bytes: k_bytes,
            }];
            if let Some(c_rb) = *coord_row_bytes {
                let mut coord_bytes = Vec::with_capacity(rem * 16);
                for m in 0..rem {
                    let pos = first_pos + m;
                    let pos_i32 = i32::try_from(pos).map_err(|_| {
                        MongrelKvError::Validation("indexer coordinate exceeds i32".into())
                    })?;
                    for axis in [pos_i32, pos_i32, pos_i32, 0i32] {
                        coord_bytes.extend_from_slice(&axis.to_le_bytes());
                    }
                }
                out.push(StagedPlaneWrite {
                    domain: *domain,
                    region: *region_base + 1,
                    row_bytes: c_rb,
                    bytes: coord_bytes,
                });
            }
            Ok(StageJobOutput::Planes(out))
        }
        StageJob::RecurrentConv {
            component_index,
            wire_f32,
            spec,
            expected_history_rows,
            channels,
        } => {
            let bytes =
                stage_conv_window_wire_bytes(wire_f32, spec, *expected_history_rows, *channels)?;
            Ok(StageJobOutput::Recurrent(StagedRecurrentWrite {
                component_index: *component_index,
                bytes,
            }))
        }
        StageJob::RecurrentState {
            component_index,
            wire_bytes,
            n_elements,
            quant,
            expected_bytes,
            label,
        } => {
            let bytes =
                stage_recurrent_state_to_f32_le_bytes(wire_bytes, *n_elements, *quant, label)?;
            if bytes.len() != *expected_bytes {
                return Err(MongrelKvError::Validation(format!(
                    "{label} byte length mismatch"
                )));
            }
            Ok(StageJobOutput::Recurrent(StagedRecurrentWrite {
                component_index: *component_index,
                bytes,
            }))
        }
        StageJob::ValidateF32 { wire_bytes, label } => {
            validate_f32_le_bytes(wire_bytes, label)?;
            Ok(StageJobOutput::None)
        }
        StageJob::ValidateRecurrent {
            wire_bytes,
            n_elements,
            quant,
            label,
        } => {
            validate_recurrent_wire_bytes(wire_bytes, *n_elements, *quant, label)?;
            Ok(StageJobOutput::None)
        }
    }
}

fn execute_staging_jobs(
    jobs: &[StageJob<'_>],
    work_bytes: usize,
) -> Result<(Vec<StagedPlaneWrite>, Vec<StagedRecurrentWrite>), MongrelKvError> {
    let outputs = if work_bytes >= PARALLEL_WORK_THRESHOLD_BYTES && jobs.len() > 1 {
        seismic_threads::pool::par_for_results(jobs, run_stage_job)?
    } else {
        jobs.iter()
            .map(run_stage_job)
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut plane_writes = Vec::new();
    let mut recurrent_writes = Vec::new();
    for item in outputs {
        match item {
            StageJobOutput::Planes(ps) => plane_writes.extend(ps),
            StageJobOutput::Recurrent(r) => recurrent_writes.push(r),
            StageJobOutput::None => {}
        }
    }
    Ok((plane_writes, recurrent_writes))
}

/// Locate `(domain_id, component_index, region_base)` for every stored component in `store`.
fn index_store_components(
    store: &StateStore,
) -> BTreeMap<(LayerRef, HistoryDomainId), (usize, usize)> {
    let mut map = BTreeMap::new();
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        let dom_id = HistoryDomainId(dom_idx);
        let mut region_cursor = 0usize;
        for (comp_idx, comp) in domain.components.iter().enumerate() {
            map.insert((comp.layer, dom_id), (comp_idx, region_cursor));
            region_cursor += comp.planes().len();
        }
    }
    map
}

/// Locate the single stored `(domain_id, comp_idx, region_base)` for `layer` (for Target layers).
fn find_target_layer(
    store: &StateStore,
    layer: LayerRef,
) -> Option<(HistoryDomainId, usize, usize)> {
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        let mut region_cursor = 0usize;
        for (comp_idx, comp) in domain.components.iter().enumerate() {
            if comp.layer == layer {
                return Some((HistoryDomainId(dom_idx), comp_idx, region_cursor));
            }
            region_cursor += comp.planes().len();
        }
    }
    None
}

/// Phase-1 prepared hydration plan whose `jobs` are 100% `Send + Sync` for parallel execution.
struct PreparedHydration<'a> {
    format: PageFormat,
    previous_position: usize,
    new_position: usize,
    hydrated_tokens: usize,
    total_page_tokens: usize,
    source_token_start: usize,
    is_pure_global_mkkv: bool,
    hydrated_layers: Vec<u16>,
    /// Per stored domain: rows to append (`0` for skipped SWA and `Shared` domains).
    domain_row_counts: Vec<usize>,
    /// SWA `Window` domains left empty/compacted (no phantom zero-key slots).
    skipped_swa_domains: Vec<HistoryDomainId>,
    needs_recurrent_bank: bool,
    prefix_tokens: Option<Vec<u32>>,
    fixed_recurrent_writes: Vec<StagedRecurrentWrite>,
    jobs: Vec<StageJob<'a>>,
    work_bytes: usize,
}

fn prepare_mkkv_hydration<'a>(
    store: &StateStore,
    base_position: usize,
    payload: &'a VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<PreparedHydration<'a>, MongrelKvError> {
    if store.has_recurrent_components() {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "MKKV sparse KV pages cannot hydrate a recurrent/hybrid model (use MHSP or CHSP)"
                .into(),
        ));
    }
    let page = MkkvWireView::parse(&payload.page_bytes)?;
    if page.n_tokens != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU MKKV n_tokens mismatch: {} != {}",
            page.n_tokens, payload.n_tokens
        )));
    }
    let pos_offset = payload.pos_offset as usize;
    let n_tokens = page.n_tokens as usize;
    let end_position = pos_offset
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelKvError::Validation("pos_offset + n_tokens overflow".into()))?;
    if base_position < pos_offset {
        return Err(MongrelKvError::Validation(format!(
            "base SequenceState position ({base_position}) is behind MongrelKV pos_offset ({pos_offset}); missing left gap forbidden"
        )));
    }
    let is_pure_global_mkkv = !page.has_local_layers()
        && store.domains.iter().all(|d| {
            matches!(
                d.kind,
                HistoryDomainKind::Token | HistoryDomainKind::Shared { .. }
            )
        });
    let (source_token_start, load_tokens, new_position) = if base_position == pos_offset {
        (0usize, n_tokens, end_position)
    } else {
        if !is_pure_global_mkkv {
            return Err(MongrelKvError::Validation(format!(
                "partial-overlap slice-injection (base_position={base_position} > pos_offset={pos_offset}) is only permitted for complete pure-GQA global MKKV pages"
            )));
        }
        if base_position >= end_position {
            (n_tokens, 0usize, base_position)
        } else {
            let src_start = base_position - pos_offset;
            let remaining = end_position - base_position;
            (src_start, remaining, end_position)
        }
    };
    if new_position > store.context_capacity {
        return Err(MongrelKvError::Validation(format!(
            "hydrated position {new_position} exceeds store context_capacity {}",
            store.context_capacity
        )));
    }

    // Critical RoPE invariant (Issue 4): keep `delta_pos = pos_offset - captured_token_origin`
    // even during partial-overlap slice-injection (`source_token_start > 0`) so token `t`
    // landing at `base_position + (t - src_start) == pos_offset + t` is NEVER double-shifted.
    let delta_pos = (payload.pos_offset as i128) - (payload.captured_token_origin as i128);
    if delta_pos != 0 && page.has_local_layers() {
        return Err(MongrelKvError::Validation(
            "non-zero RoPE delta_pos is forbidden for MKKV pages containing local SWA layers"
                .into(),
        ));
    }

    let mut covered_by_domain: Vec<BTreeSet<LayerRef>> = vec![BTreeSet::new(); store.domains.len()];
    let mut jobs = Vec::with_capacity(page.layers.len() * 2);
    let mut hydrated_layers = Vec::with_capacity(page.layers.len());
    let mut work_bytes = 0usize;

    for layer in &page.layers {
        let layer_ref = LayerRef::Target(u32::from(layer.layer_id));
        let Some((dom_id, comp_idx, region_base)) = find_target_layer(store, layer_ref) else {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "MKKV layer {} is not an owning attention layer in this model",
                layer.layer_id
            )));
        };
        let domain = &store.domains[dom_id.0];
        let comp = &domain.components[comp_idx];

        match (layer.is_global, domain.kind) {
            (true, HistoryDomainKind::Token) => {}
            (false, HistoryDomainKind::Window { .. }) => {}
            (is_global, kind) => {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV layer {} (is_global={is_global}) does not match store domain kind {kind:?}",
                    layer.layer_id
                )));
            }
        }
        if comp.heads != usize::from(page.n_kv_heads) {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "MKKV layer {} n_kv_heads={} != model heads={}",
                layer.layer_id, page.n_kv_heads, comp.heads
            )));
        }
        let head_dim = usize::from(layer.head_dim);
        if comp.codec.key_width != head_dim || comp.codec.value_width() != Some(head_dim) {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "MKKV layer {} head_dim={head_dim} != model width={}",
                layer.layer_id, comp.codec.key_width
            )));
        }

        let rope = contract
            .layer_rope
            .get(&u32::from(layer.layer_id))
            .ok_or_else(|| {
                MongrelKvError::UnsupportedArchitecture(format!(
                    "missing RoPE contract for attention layer {}",
                    layer.layer_id
                ))
            })?;
        if !rope.ext_factor.is_finite() {
            return Err(MongrelKvError::Validation(
                "ext_factor must be finite".into(),
            ));
        }

        // Gate RoPE rebasing strictly on `delta_pos != 0` so `delta_pos == 0` never clones or
        // rotates K; when `delta_pos != 0`, enforce fail-closed K-norm / YaRN guards and build
        // one delta table per layer.
        let rope_table = if delta_pos != 0 {
            if rope.has_k_norm_after_rope {
                return Err(MongrelKvError::Validation(
                    "non-zero RoPE delta is unsupported when K-norm is applied after RoPE".into(),
                ));
            }
            if rope.ext_factor != 0.0 {
                return Err(MongrelKvError::Validation(
                    "non-zero RoPE delta is unsupported when YaRN ext_factor != 0".into(),
                ));
            }
            let tbl = PartialRopeDeltaTable::new_with_options(
                delta_pos,
                head_dim,
                rope.rope_dim,
                rope.rope_base,
                rope.style,
                rope.freq_scale,
                rope.freq_factors.as_deref(),
            )?;
            (rope.rope_dim > 0).then(|| Box::new(tbl))
        } else {
            None
        };

        let (k_rel, v_rel) = resolve_component_kv_targets(comp)?;
        let k_target = offset_plane_target(k_rel, region_base);
        work_bytes = work_bytes.saturating_add(layer.k_data.len() + layer.v_data.len());
        jobs.push(StageJob::MkkvTensor {
            domain: dom_id,
            target: k_target,
            data: layer.k_data,
            scales: layer.k_scales_f16,
            quant: layer.quant,
            source_token_start,
            load_rows: load_tokens,
            total_rows: n_tokens,
            heads: comp.heads,
            head_dim,
            rope_table,
            label: "MKKV K",
        });
        if let Some(v_rel_t) = v_rel {
            jobs.push(StageJob::MkkvTensor {
                domain: dom_id,
                target: offset_plane_target(v_rel_t, region_base),
                data: layer.v_data,
                scales: layer.v_scales_f16,
                quant: layer.quant,
                source_token_start,
                load_rows: load_tokens,
                total_rows: n_tokens,
                heads: comp.heads,
                head_dim,
                rope_table: None,
                label: "MKKV V",
            });
        } else {
            // HistoryValue::Key shares K plane; still fail closed if V payload is non-finite/invalid.
            jobs.push(StageJob::MkkvValidateOnly {
                data: layer.v_data,
                scales: layer.v_scales_f16,
                quant: layer.quant,
                label: "MKKV V",
            });
        }

        covered_by_domain[dom_id.0].insert(layer_ref);
        hydrated_layers.push(layer.layer_id);
    }

    let mut domain_row_counts = vec![0usize; store.domains.len()];
    let mut skipped_swa_domains = Vec::new();
    let mut covered_layers = BTreeSet::new();
    let mut skipped_swa_layers = BTreeSet::new();
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        let dom_id = HistoryDomainId(dom_idx);
        let covered = &covered_by_domain[dom_idx];
        let total_components = domain.components.len();
        match domain.kind {
            HistoryDomainKind::Token => {
                if covered.len() != total_components {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MKKV page covered {}/{total_components} owning global Token layers (partial global coverage forbidden)",
                        covered.len()
                    )));
                }
                covered_layers.extend(covered.iter().copied());
                domain_row_counts[dom_idx] = load_tokens;
            }
            HistoryDomainKind::Window { .. } => {
                if covered.is_empty() {
                    if !payload.allow_sparse_swa_compaction {
                        return Err(MongrelKvError::Validation(
                            "sparse global-only MKKV page rejected because sparse SWA compaction is disabled"
                                .into(),
                        ));
                    }
                    skipped_swa_domains.push(dom_id);
                    for comp in &domain.components {
                        skipped_swa_layers.insert(comp.layer);
                    }
                    domain_row_counts[dom_idx] = 0;
                } else if covered.len() == total_components {
                    covered_layers.extend(covered.iter().copied());
                    domain_row_counts[dom_idx] = n_tokens;
                } else {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MKKV page covered {}/{total_components} local SWA layers in domain {dom_idx} (must cover all or none to prevent uninitialized SWA reads)",
                        covered.len()
                    )));
                }
            }
            HistoryDomainKind::Shared { .. } => {
                domain_row_counts[dom_idx] = 0;
            }
            HistoryDomainKind::Block { .. } => {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV hydration does not support domain kind {:?}",
                    domain.kind
                )));
            }
        }
    }
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        if let HistoryDomainKind::Shared { source } = domain.kind {
            if !covered_by_domain[dom_idx].is_empty() {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "MKKV page attempted to write directly into KV-shared domain {dom_idx}"
                )));
            }
            if !covered_layers.contains(&source) && !skipped_swa_layers.contains(&source) {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "KV-shared domain {dom_idx} references uncovered source layer {source:?}"
                )));
            }
            domain_row_counts[dom_idx] = 0;
        }
    }

    Ok(PreparedHydration {
        format: PageFormat::Mkkv,
        previous_position: base_position,
        new_position,
        hydrated_tokens: load_tokens,
        total_page_tokens: n_tokens,
        source_token_start,
        is_pure_global_mkkv,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains,
        needs_recurrent_bank: false,
        prefix_tokens: None,
        fixed_recurrent_writes: Vec::new(),
        jobs,
        work_bytes,
    })
}

fn prepare_mhsp_hydration<'a>(
    store: &StateStore,
    base_position: usize,
    payload: &'a VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<PreparedHydration<'a>, MongrelKvError> {
    if !contract.supports_mhsp {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "loaded model architecture does not support Qwen4 MHSP hybrid state pages".into(),
        ));
    }
    if payload.pos_offset != 0 || base_position != 0 {
        return Err(MongrelKvError::Validation(
            "MHSP hybrid state pages must be hydrated at pos_offset=0 on a fresh sequence".into(),
        ));
    }
    let view = MhspWireView::parse(&payload.page_bytes)?;
    if view.header.enable_thinking != 0 {
        return Err(MongrelKvError::Security(
            "MHSP header enable_thinking != 0 is forbidden (fail-closed)".into(),
        ));
    }
    let n_pos = view.envelope.n_pos as usize;
    if view.envelope.n_pos != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU MHSP n_pos mismatch: {} != {}",
            view.envelope.n_pos, payload.n_tokens
        )));
    }
    if n_pos > store.context_capacity {
        return Err(MongrelKvError::Validation(format!(
            "MHSP n_pos ({n_pos}) exceeds store context_capacity ({})",
            store.context_capacity
        )));
    }
    if contract.bank_components.len() != store.component_specs.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "target contract bank_components count does not match StateStore".into(),
        ));
    }

    // `MhspWireView::parse` already validated every token id is in `0..header.vocab` and
    // matches `envelope.prefix_token_sha256`.
    let validated_prefix_tokens: Vec<u32> = view
        .tok_hist_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();

    let comp_index = index_store_components(store);
    let mut domain_row_counts = vec![0usize; store.domains.len()];
    let mut jobs = Vec::with_capacity(view.layers.len() * 3 + store.component_specs.len());
    let mut fixed_recurrent_writes = Vec::with_capacity(store.component_specs.len());
    let mut work_bytes = 0usize;
    let mut hydrated_layers = Vec::new();
    let mut seen_layer_ids = BTreeSet::new();
    let mut seen_mtp = false;

    if !view.last_h_nextn_bytes.is_empty() {
        work_bytes = work_bytes.saturating_add(view.last_h_nextn_bytes.len());
        jobs.push(StageJob::ValidateF32 {
            wire_bytes: view.last_h_nextn_bytes,
            label: "MHSP last_h_nextn",
        });
    }

    // Prepare QSA attention KV and optional indexer state jobs, tracking per-domain Token coverage.
    let mut qsa_covered_by_domain: Vec<BTreeSet<LayerRef>> =
        vec![BTreeSet::new(); store.domains.len()];
    let is_q8 = view.header.kv_type.is_q8_0();
    for layer_state in &view.layers {
        let row = &layer_state.row;
        if !seen_layer_ids.insert(row.layer_id) {
            return Err(MongrelKvError::Validation(format!(
                "duplicate layer_id {} in MHSP page",
                row.layer_id
            )));
        }
        match row.layer_type {
            MHSP_LAYER_TYPE_QSA => {
                let layer_ref = LayerRef::Target(u32::from(row.layer_id));
                let Some((dom_id, comp_idx, region_base)) = find_target_layer(store, layer_ref)
                else {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} is missing from StateStore",
                        row.layer_id
                    )));
                };
                if store.domains[dom_id.0].kind != HistoryDomainKind::Token {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} is not in a Token domain",
                        row.layer_id
                    )));
                }
                let comp = &store.domains[dom_id.0].components[comp_idx];
                if comp.heads != view.header.n_kv_heads as usize
                    || comp.codec.key_width != view.header.head_dim as usize
                {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} geometry mismatch: page=({}, {}) vs model=({}, {})",
                        row.layer_id,
                        view.header.n_kv_heads,
                        view.header.head_dim,
                        comp.heads,
                        comp.codec.key_width
                    )));
                }
                if (row.presence & MHSP_PRESENCE_KV) == 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP QSA layer {} is missing required KV payload",
                        row.layer_id
                    )));
                }
                let k_raw = layer_state.k_bytes.ok_or_else(|| {
                    MongrelKvError::Validation("MHSP QSA layer missing k_bytes".into())
                })?;
                let v_raw = layer_state.v_bytes.ok_or_else(|| {
                    MongrelKvError::Validation("MHSP QSA layer missing v_bytes".into())
                })?;
                let (k_rel, v_rel) = resolve_component_kv_targets(comp)?;
                work_bytes = work_bytes.saturating_add(k_raw.len() + v_raw.len());
                jobs.push(StageJob::HybridKv {
                    domain: dom_id,
                    target: offset_plane_target(k_rel, region_base),
                    raw: k_raw,
                    is_q8,
                    rows: n_pos,
                    heads: comp.heads,
                    head_dim: comp.codec.key_width,
                    label: "mhsp_qsa_k",
                });
                if let Some(v_rel_t) = v_rel {
                    jobs.push(StageJob::HybridKv {
                        domain: dom_id,
                        target: offset_plane_target(v_rel_t, region_base),
                        raw: v_raw,
                        is_q8,
                        rows: n_pos,
                        heads: comp.heads,
                        head_dim: comp.codec.key_width,
                        label: "mhsp_qsa_v",
                    });
                } else {
                    jobs.push(StageJob::HybridValidateOnly {
                        raw: v_raw,
                        is_q8,
                        n_pos: view.envelope.n_pos,
                        n_kv_heads: view.header.n_kv_heads,
                        head_dim: view.header.head_dim,
                        label: "mhsp_qsa_v",
                    });
                }
                domain_row_counts[dom_id.0] = n_pos;
                qsa_covered_by_domain[dom_id.0].insert(layer_ref);
                hydrated_layers.push(row.layer_id);

                // Prepare optional indexer pooled keys & pending window when present in the store.
                if (row.presence & MHSP_PRESENCE_INDEXER) != 0 {
                    if let (Some(ring_bytes), Some(pooled_bytes)) = (
                        layer_state.indexer_ring_bytes,
                        layer_state.indexer_pooled_bytes,
                    ) {
                        let idx_layer = LayerRef::IndexKeys {
                            block: u32::from(row.layer_id),
                            part: 0,
                        };
                        let stride = row.pool_stride as usize;
                        if stride == 0 {
                            return Err(MongrelKvError::Validation(format!(
                                "MHSP indexer layer {} has pool_stride=0",
                                row.layer_id
                            )));
                        }
                        let mut ring_validated = false;
                        let mut pooled_validated = false;
                        for (dom_idx, domain) in store.domains.iter().enumerate() {
                            let d_id = HistoryDomainId(dom_idx);
                            let Some(&(c_idx, reg_base)) = comp_index.get(&(idx_layer, d_id))
                            else {
                                continue;
                            };
                            let idx_comp = &domain.components[c_idx];
                            if idx_comp.codec.key_width != view.header.idx_hd as usize {
                                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                                    "MHSP indexer layer {} width {} != store {}",
                                    row.layer_id, view.header.idx_hd, idx_comp.codec.key_width
                                )));
                            }
                            let key_dtype = match idx_comp.codec.key {
                                Codec::Dense { dtype } => dtype,
                                other => {
                                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                                        "MHSP indexer layer {} uses unsupported non-dense codec {other:?}",
                                        row.layer_id
                                    )));
                                }
                            };
                            match domain.kind {
                                HistoryDomainKind::Block { rate } => {
                                    if rate != stride {
                                        return Err(MongrelKvError::UnsupportedArchitecture(
                                            format!(
                                                "MHSP indexer layer {} pool_stride {stride} != store block rate {rate}",
                                                row.layer_id
                                            ),
                                        ));
                                    }
                                    let n_pool = row.n_pool as usize;
                                    if n_pool > 0 {
                                        work_bytes = work_bytes.saturating_add(pooled_bytes.len());
                                        jobs.push(StageJob::DenseF32Plane {
                                            domain: d_id,
                                            region: reg_base,
                                            row_bytes: idx_comp.planes()[0].row_bytes,
                                            wire_f32: pooled_bytes,
                                            dtype: key_dtype,
                                            label: "MHSP indexer pooled",
                                        });
                                        pooled_validated = true;
                                    }
                                    domain_row_counts[dom_idx] = n_pool;
                                }
                                HistoryDomainKind::Window { rows: win_rows } => {
                                    if win_rows + 1 != stride {
                                        return Err(MongrelKvError::UnsupportedArchitecture(
                                            format!(
                                                "MHSP indexer pending window {} != pool_stride - 1 ({})",
                                                win_rows,
                                                stride.saturating_sub(1)
                                            ),
                                        ));
                                    }
                                    let rem = n_pos % stride;
                                    if rem > MHSP_INDEXER_RING_ENTRIES {
                                        return Err(MongrelKvError::Validation(
                                            "MHSP pending indexer rows exceed ring entries".into(),
                                        ));
                                    }
                                    work_bytes = work_bytes.saturating_add(ring_bytes.len());
                                    jobs.push(StageJob::IndexerPending {
                                        domain: d_id,
                                        region_base: reg_base,
                                        key_row_bytes: idx_comp.planes()[0].row_bytes,
                                        coord_row_bytes: idx_comp
                                            .planes()
                                            .get(1)
                                            .map(|p| p.row_bytes),
                                        ring_bytes,
                                        key_dtype,
                                        hd: view.header.idx_hd as usize,
                                        n_pos,
                                        stride,
                                    });
                                    ring_validated = true;
                                    domain_row_counts[dom_idx] = rem;
                                }
                                _ => {}
                            }
                        }
                        if !ring_validated && !ring_bytes.is_empty() {
                            work_bytes = work_bytes.saturating_add(ring_bytes.len());
                            jobs.push(StageJob::ValidateF32 {
                                wire_bytes: ring_bytes,
                                label: "MHSP indexer ring",
                            });
                        }
                        if !pooled_validated && !pooled_bytes.is_empty() {
                            work_bytes = work_bytes.saturating_add(pooled_bytes.len());
                            jobs.push(StageJob::ValidateF32 {
                                wire_bytes: pooled_bytes,
                                label: "MHSP indexer pooled",
                            });
                        }
                    }
                }
            }
            MHSP_LAYER_TYPE_GDN => {
                hydrated_layers.push(row.layer_id);
            }
            MHSP_LAYER_TYPE_MTP => {
                if seen_mtp {
                    return Err(MongrelKvError::Validation(
                        "duplicate MTP layer row in MHSP page".into(),
                    ));
                }
                seen_mtp = true;
                // Validate any MTP tensors fail-closed even though the store holds decoder layers only.
                if let (Some(k_raw), Some(v_raw)) = (layer_state.k_bytes, layer_state.v_bytes) {
                    work_bytes = work_bytes.saturating_add(k_raw.len() + v_raw.len());
                    jobs.push(StageJob::HybridValidateOnly {
                        raw: k_raw,
                        is_q8,
                        n_pos: view.envelope.n_pos,
                        n_kv_heads: view.header.n_kv_heads,
                        head_dim: view.header.head_dim,
                        label: "mhsp_mtp_k",
                    });
                    jobs.push(StageJob::HybridValidateOnly {
                        raw: v_raw,
                        is_q8,
                        n_pos: view.envelope.n_pos,
                        n_kv_heads: view.header.n_kv_heads,
                        head_dim: view.header.head_dim,
                        label: "mhsp_mtp_v",
                    });
                }
                if let (Some(ring), Some(pooled)) = (
                    layer_state.indexer_ring_bytes,
                    layer_state.indexer_pooled_bytes,
                ) {
                    if !ring.is_empty() {
                        work_bytes = work_bytes.saturating_add(ring.len());
                        jobs.push(StageJob::ValidateF32 {
                            wire_bytes: ring,
                            label: "MHSP MTP indexer ring",
                        });
                    }
                    if !pooled.is_empty() {
                        work_bytes = work_bytes.saturating_add(pooled.len());
                        jobs.push(StageJob::ValidateF32 {
                            wire_bytes: pooled,
                            label: "MHSP MTP indexer pooled",
                        });
                    }
                }
                if let Some(conv) = layer_state.gdn_conv_bytes {
                    work_bytes = work_bytes.saturating_add(conv.len());
                    jobs.push(StageJob::ValidateF32 {
                        wire_bytes: conv,
                        label: "MHSP MTP GDN conv",
                    });
                }
                if let Some(st) = layer_state.gdn_state_bytes {
                    work_bytes = work_bytes.saturating_add(st.len());
                    jobs.push(StageJob::ValidateRecurrent {
                        wire_bytes: st,
                        n_elements: view.gdn_state_elements,
                        quant: view.recurrent_quant,
                        label: "MHSP MTP GDN state",
                    });
                }
            }
            other => {
                return Err(MongrelKvError::Validation(format!(
                    "unexpected MHSP layer_type {other}"
                )));
            }
        }
    }

    // Verify every Token domain had all of its own components covered by QSA layers.
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        if domain.kind == HistoryDomainKind::Token
            && qsa_covered_by_domain[dom_idx].len() != domain.components.len()
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "MHSP covered {}/{} Token attention layers in domain {dom_idx}",
                qsa_covered_by_domain[dom_idx].len(),
                domain.components.len()
            )));
        }
    }

    // Prepare GDN recurrent bank jobs in canonical ascending `row.layer_id` order (never wire
    // order) + optional PLE conv & n-gram token windows.
    let mut gdn_layers: Vec<&MhspLayerView<'a>> = view
        .layers
        .iter()
        .filter(|l| l.row.layer_type == MHSP_LAYER_TYPE_GDN)
        .collect();
    gdn_layers.sort_by_key(|l| l.row.layer_id);
    let gdn_c = usize::try_from(view.header.gdn_c()?)
        .map_err(|_| MongrelKvError::Validation("MHSP gdn_c exceeds usize".into()))?;
    let gdn_conv_rows = (view.header.gdn_dconv as usize).saturating_sub(1);

    let mut comp_cursor = 0usize;
    let mut gdn_idx = 0usize;
    let mut ple_conv_consumed = false;

    while comp_cursor < contract.bank_components.len() {
        match contract.bank_components[comp_cursor] {
            BankComponent::ConvWindow {
                width,
                channels,
                dtype,
            } if comp_cursor + 2 < contract.bank_components.len()
                && matches!(
                    contract.bank_components[comp_cursor + 1],
                    BankComponent::DeltaState { .. }
                ) =>
            {
                let gdn_layer = gdn_layers.get(gdn_idx).ok_or_else(|| {
                    MongrelKvError::UnsupportedArchitecture(
                        "model has more GDN layers than MHSP page".into(),
                    )
                })?;
                gdn_idx += 1;
                if (gdn_layer.row.presence & MHSP_PRESENCE_CONV) == 0
                    || (gdn_layer.row.presence & MHSP_PRESENCE_GDN) == 0
                {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP GDN layer {} missing conv or state presence bit",
                        gdn_layer.row.layer_id
                    )));
                }
                if width != view.header.gdn_dconv as usize || channels != gdn_c {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP GDN conv geometry ({}, {}) != model ({width}, {channels})",
                        view.header.gdn_dconv, gdn_c
                    )));
                }
                let BankComponent::DeltaState {
                    heads,
                    value_width,
                    width: dk,
                } = contract.bank_components[comp_cursor + 1]
                else {
                    unreachable!();
                };
                if heads != view.header.gdn_nv as usize
                    || value_width != view.header.gdn_dv as usize
                    || dk != view.header.gdn_dk as usize
                {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP GDN state [{}, {}, {}] != model [{heads}, {value_width}, {dk}]",
                        view.header.gdn_nv, view.header.gdn_dv, view.header.gdn_dk
                    )));
                }
                let _ = dtype;
                let gdn_conv = gdn_layer.gdn_conv_bytes.ok_or_else(|| {
                    MongrelKvError::Validation("MHSP GDN layer missing conv_state".into())
                })?;
                let gdn_state = gdn_layer.gdn_state_bytes.ok_or_else(|| {
                    MongrelKvError::Validation("MHSP GDN layer missing state".into())
                })?;
                let expected_state_bytes = store.component_specs[comp_cursor + 1]
                    .bytes()
                    .map_err(MongrelKvError::Validation)?;
                let tape_bytes = vec![
                    0u8;
                    store.component_specs[comp_cursor + 2]
                        .bytes()
                        .map_err(MongrelKvError::Validation)?
                ];
                work_bytes = work_bytes.saturating_add(gdn_conv.len() + gdn_state.len());
                jobs.push(StageJob::RecurrentConv {
                    component_index: comp_cursor,
                    wire_f32: gdn_conv,
                    spec: store.component_specs[comp_cursor].clone(),
                    expected_history_rows: gdn_conv_rows,
                    channels: gdn_c,
                });
                jobs.push(StageJob::RecurrentState {
                    component_index: comp_cursor + 1,
                    wire_bytes: gdn_state,
                    n_elements: view.gdn_state_elements,
                    quant: view.recurrent_quant,
                    expected_bytes: expected_state_bytes,
                    label: "MHSP GDN state",
                });
                fixed_recurrent_writes.push(StagedRecurrentWrite {
                    component_index: comp_cursor + 2,
                    bytes: tape_bytes,
                });
                comp_cursor += 3;
            }
            BankComponent::ConvWindow {
                width,
                channels,
                dtype: DType::F32,
            } => {
                // PLE short convolution window: `[ple_conv_rows + tape, hc * hidden]` F32.
                let expected_channels = (view.header.hc as usize)
                    .checked_mul(view.header.hidden as usize)
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP PLE channels overflow".into())
                    })?;
                let ple_rows = (view.header.ple_conv_k as usize)
                    .saturating_sub(1)
                    .checked_mul(view.header.ple_ngram as usize)
                    .ok_or_else(|| MongrelKvError::Validation("MHSP PLE rows overflow".into()))?;
                if channels != expected_channels || width != ple_rows + 1 {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP PLE conv geometry ({ple_rows}+1, {expected_channels}) != model ({width}, {channels})"
                    )));
                }
                work_bytes = work_bytes.saturating_add(view.ple_conv_bytes.len());
                jobs.push(StageJob::RecurrentConv {
                    component_index: comp_cursor,
                    wire_f32: view.ple_conv_bytes,
                    spec: store.component_specs[comp_cursor].clone(),
                    expected_history_rows: ple_rows,
                    channels: expected_channels,
                });
                ple_conv_consumed = true;
                comp_cursor += 1;
            }
            BankComponent::ConvWindow {
                width,
                channels: 1,
                dtype: DType::U32,
            } => {
                // PLE n-gram token window: last `context = width - 1` tokens stored as `tok + 1`.
                let context = width.saturating_sub(1);
                let full_bytes = store.component_specs[comp_cursor]
                    .bytes()
                    .map_err(MongrelKvError::Validation)?;
                let mut tok_bytes = vec![0u8; full_bytes];
                let take = context.min(validated_prefix_tokens.len());
                let src_start = validated_prefix_tokens.len() - take;
                let dst_start = context - take;
                for i in 0..take {
                    let tok = validated_prefix_tokens[src_start + i];
                    let encoded = tok.checked_add(1).ok_or_else(|| {
                        MongrelKvError::Validation("MHSP tok_hist token out of u32 range".into())
                    })?;
                    let off = (dst_start + i) * 4;
                    tok_bytes[off..off + 4].copy_from_slice(&encoded.to_le_bytes());
                }
                fixed_recurrent_writes.push(StagedRecurrentWrite {
                    component_index: comp_cursor,
                    bytes: tok_bytes,
                });
                comp_cursor += 1;
            }
            other => {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "unexpected recurrent bank component {other:?} for MHSP hydration"
                )));
            }
        }
    }

    if gdn_idx != gdn_layers.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "MHSP has {} GDN layers but model only matched {gdn_idx}",
            gdn_layers.len()
        )));
    }
    if !ple_conv_consumed && !view.ple_conv_bytes.is_empty() {
        work_bytes = work_bytes.saturating_add(view.ple_conv_bytes.len());
        jobs.push(StageJob::ValidateF32 {
            wire_bytes: view.ple_conv_bytes,
            label: "MHSP PLE conv",
        });
    }

    Ok(PreparedHydration {
        format: PageFormat::Mhsp,
        previous_position: 0,
        new_position: n_pos,
        hydrated_tokens: n_pos,
        total_page_tokens: n_pos,
        source_token_start: 0,
        is_pure_global_mkkv: false,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains: Vec::new(),
        needs_recurrent_bank: !store.component_specs.is_empty(),
        prefix_tokens: (!validated_prefix_tokens.is_empty()).then_some(validated_prefix_tokens),
        fixed_recurrent_writes,
        jobs,
        work_bytes,
    })
}

fn prepare_chsp_hydration<'a>(
    store: &StateStore,
    base_position: usize,
    payload: &'a VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<PreparedHydration<'a>, MongrelKvError> {
    if !contract.supports_chsp {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "loaded model architecture does not support Cascade 3 CHSP hybrid state pages".into(),
        ));
    }
    if payload.pos_offset != 0 || base_position != 0 {
        return Err(MongrelKvError::Validation(
            "CHSP hybrid state pages must be hydrated at pos_offset=0 on a fresh sequence".into(),
        ));
    }
    let view = ChspWireView::parse(&payload.page_bytes)?;
    let n_pos = view.envelope.n_pos as usize;
    if view.envelope.n_pos != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU CHSP n_pos mismatch: {} != {}",
            view.envelope.n_pos, payload.n_tokens
        )));
    }
    if n_pos > store.context_capacity {
        return Err(MongrelKvError::Validation(format!(
            "CHSP n_pos ({n_pos}) exceeds store context_capacity ({})",
            store.context_capacity
        )));
    }
    if contract.bank_components.len() != store.component_specs.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "target contract bank_components count does not match StateStore".into(),
        ));
    }

    // Collect Token attention components in layer order and verify exact count, geometry,
    // and pure-NoPE (`rope_dim = 0`) preservation.
    let mut token_components = Vec::new();
    for (dom_idx, domain) in store.domains.iter().enumerate() {
        if domain.kind == HistoryDomainKind::Token {
            let mut region_cursor = 0usize;
            for (comp_idx, comp) in domain.components.iter().enumerate() {
                token_components.push((HistoryDomainId(dom_idx), comp_idx, region_cursor, comp));
                region_cursor += comp.planes().len();
            }
        }
    }
    if token_components.len() != view.attn_layers.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "CHSP n_attn={} != model Token attention layer count={}",
            view.attn_layers.len(),
            token_components.len()
        )));
    }

    let mut domain_row_counts = vec![0usize; store.domains.len()];
    let mut jobs = Vec::with_capacity(token_components.len() * 2 + store.component_specs.len() + 1);
    let mut fixed_recurrent_writes = Vec::with_capacity(store.component_specs.len());
    let mut work_bytes = 0usize;
    let mut hydrated_layers = Vec::with_capacity(token_components.len());
    let is_q8 = view.header.kv_type.is_q8_0();

    if !view.last_hidden_bytes.is_empty() {
        work_bytes = work_bytes.saturating_add(view.last_hidden_bytes.len());
        jobs.push(StageJob::ValidateF32 {
            wire_bytes: view.last_hidden_bytes,
            label: "CHSP last_hidden",
        });
    }

    for ((dom_id, _comp_idx, region_base, comp), attn_layer) in
        token_components.iter().zip(&view.attn_layers)
    {
        let LayerRef::Target(layer_id) = comp.layer else {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "CHSP expected Target attention component in Token domain".into(),
            ));
        };
        if comp.heads != view.header.n_kv_heads as usize
            || comp.codec.key_width != view.header.head_dim as usize
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP attention layer {layer_id} geometry ({}, {}) != model ({}, {})",
                view.header.n_kv_heads, view.header.head_dim, comp.heads, comp.codec.key_width
            )));
        }
        // Preserve pure-NoPE (`rope_dim = 0`) contract explicitly — never coalesce with defaults!
        let rope = contract.layer_rope.get(&layer_id).ok_or_else(|| {
            MongrelKvError::UnsupportedArchitecture(format!(
                "missing RoPE/NoPE contract for CHSP attention layer {layer_id}"
            ))
        })?;
        if rope.rope_dim != view.header.rope_dim as usize {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP rope_dim={} disagrees with model layer {layer_id} rope_dim={}",
                view.header.rope_dim, rope.rope_dim
            )));
        }
        let (k_rel, v_rel) = resolve_component_kv_targets(comp)?;
        work_bytes = work_bytes.saturating_add(attn_layer.k_bytes.len() + attn_layer.v_bytes.len());
        jobs.push(StageJob::HybridKv {
            domain: *dom_id,
            target: offset_plane_target(k_rel, *region_base),
            raw: attn_layer.k_bytes,
            is_q8,
            rows: n_pos,
            heads: comp.heads,
            head_dim: comp.codec.key_width,
            label: "chsp_attn_k",
        });
        if let Some(v_rel_t) = v_rel {
            jobs.push(StageJob::HybridKv {
                domain: *dom_id,
                target: offset_plane_target(v_rel_t, *region_base),
                raw: attn_layer.v_bytes,
                is_q8,
                rows: n_pos,
                heads: comp.heads,
                head_dim: comp.codec.key_width,
                label: "chsp_attn_v",
            });
        } else {
            jobs.push(StageJob::HybridValidateOnly {
                raw: attn_layer.v_bytes,
                is_q8,
                n_pos: view.envelope.n_pos,
                n_kv_heads: view.header.n_kv_heads,
                head_dim: view.header.head_dim,
                label: "chsp_attn_v",
            });
        }
        domain_row_counts[dom_id.0] = n_pos;
        hydrated_layers.push(
            u16::try_from(layer_id)
                .map_err(|_| MongrelKvError::Validation("layer_id exceeds u16".into()))?,
        );
    }

    // Prepare Mamba-2 recurrent bank jobs (ConvWindow + SsmState + SsmTape).
    let conv_dim = usize::try_from(view.header.conv_dim()?)
        .map_err(|_| MongrelKvError::Validation("CHSP conv_dim exceeds usize".into()))?;
    let conv_rows = (view.header.ssm_conv_kernel as usize).saturating_sub(1);
    let mut comp_cursor = 0usize;
    let mut mamba_idx = 0usize;

    while comp_cursor < contract.bank_components.len() {
        if comp_cursor + 2 >= contract.bank_components.len() {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "incomplete Mamba-2 bank component triple in StateStore".into(),
            ));
        }
        let (
            BankComponent::ConvWindow {
                width, channels, ..
            },
            BankComponent::SsmState {
                heads,
                head_width,
                state_width,
            },
            BankComponent::SsmTape { .. },
        ) = (
            contract.bank_components[comp_cursor],
            contract.bank_components[comp_cursor + 1],
            contract.bank_components[comp_cursor + 2],
        )
        else {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "CHSP requires [ConvWindow, SsmState, SsmTape] Mamba-2 bank triples".into(),
            ));
        };
        let mamba = view.mamba_layers.get(mamba_idx).ok_or_else(|| {
            MongrelKvError::UnsupportedArchitecture(
                "model has more Mamba-2 layers than CHSP page".into(),
            )
        })?;
        mamba_idx += 1;

        if width != view.header.ssm_conv_kernel as usize || channels != conv_dim {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP Mamba-2 conv ({}, {}) != model ({width}, {channels})",
                view.header.ssm_conv_kernel, conv_dim
            )));
        }
        if heads != view.header.ssm_n_heads as usize
            || head_width != view.header.ssm_head_dim as usize
            || state_width != view.header.ssm_state_size as usize
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP SSM state [{}, {}, {}] != model [{heads}, {head_width}, {state_width}]",
                view.header.ssm_n_heads, view.header.ssm_head_dim, view.header.ssm_state_size
            )));
        }

        let expected_ssm_bytes = store.component_specs[comp_cursor + 1]
            .bytes()
            .map_err(MongrelKvError::Validation)?;
        let tape_bytes = vec![
            0u8;
            store.component_specs[comp_cursor + 2]
                .bytes()
                .map_err(MongrelKvError::Validation)?
        ];
        work_bytes = work_bytes.saturating_add(mamba.conv_bytes.len() + mamba.ssm_bytes.len());
        jobs.push(StageJob::RecurrentConv {
            component_index: comp_cursor,
            wire_f32: mamba.conv_bytes,
            spec: store.component_specs[comp_cursor].clone(),
            expected_history_rows: conv_rows,
            channels: conv_dim,
        });
        jobs.push(StageJob::RecurrentState {
            component_index: comp_cursor + 1,
            wire_bytes: mamba.ssm_bytes,
            n_elements: view.ssm_elements,
            quant: view.recurrent_quant,
            expected_bytes: expected_ssm_bytes,
            label: "CHSP SSM state",
        });
        fixed_recurrent_writes.push(StagedRecurrentWrite {
            component_index: comp_cursor + 2,
            bytes: tape_bytes,
        });
        comp_cursor += 3;
    }

    if mamba_idx != view.mamba_layers.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "CHSP has {} Mamba-2 layers but model only matched {mamba_idx}",
            view.mamba_layers.len()
        )));
    }

    Ok(PreparedHydration {
        format: PageFormat::Chsp,
        previous_position: 0,
        new_position: n_pos,
        hydrated_tokens: n_pos,
        total_page_tokens: n_pos,
        source_token_start: 0,
        is_pure_global_mkkv: false,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains: Vec::new(),
        needs_recurrent_bank: !store.component_specs.is_empty(),
        prefix_tokens: None,
        fixed_recurrent_writes,
        jobs,
        work_bytes,
    })
}

/// Collect `(dst_slab_view, byte_slice)` chunks for `write` across physical slab `ranges`,
/// splitting cleanly at slab boundaries so all planes & recurrent banks can be uploaded in one
/// batched pinned `seismic::Transfer::copy` submission.
fn collect_plane_write_chunks<'a>(
    store: &StateStore,
    write: &'a StagedPlaneWrite,
    ranges: &[(usize, usize)],
    out: &mut Vec<(seismic::Tensor, &'a [u8])>,
) -> Result<(), MongrelKvError> {
    let backing = store.backing.borrow();
    let slabs = &backing.history.slabs()[write.domain.0].slabs;
    let slab_rows = store.domains[write.domain.0].slab_rows;
    let mut byte_offset = 0usize;
    for &(start, count) in ranges {
        let mut cursor = start;
        let mut remaining = count;
        while remaining > 0 {
            let chunk = remaining.min(slab_rows - (cursor % slab_rows));
            let chunk_bytes = chunk * write.row_bytes;
            let end_offset = byte_offset + chunk_bytes;
            if end_offset > write.bytes.len() {
                return Err(MongrelKvError::Validation(
                    "staged plane write exceeded buffer bounds".into(),
                ));
            }
            let view = slabs
                .region_rows(write.region, cursor as u64, chunk as u64)
                .map_err(crate::Error::from)?;
            out.push((view, &write.bytes[byte_offset..end_offset]));
            byte_offset = end_offset;
            cursor += chunk;
            remaining -= chunk;
        }
    }
    if byte_offset != write.bytes.len() {
        return Err(MongrelKvError::Validation(format!(
            "staged plane wrote {byte_offset} bytes != expected {}",
            write.bytes.len()
        )));
    }
    Ok(())
}

/// Collect `(src_byte_offset, dst_slab_view, byte_len)` D2D runs for a cached plane slice
/// `[source_token_start .. source_token_start + load_rows)`.
fn collect_cached_plane_runs(
    store: &StateStore,
    slice: &CachedPlaneSlice,
    source_token_start: usize,
    load_rows: usize,
    ranges: &[(usize, usize)],
    out: &mut Vec<(u64, seismic::Tensor, u64)>,
) -> Result<(), MongrelKvError> {
    let expected_bytes = load_rows * slice.row_bytes;
    let base_off = slice.byte_offset + (source_token_start * slice.row_bytes) as u64;
    let backing = store.backing.borrow();
    let slabs = &backing.history.slabs()[slice.domain.0].slabs;
    let slab_rows = store.domains[slice.domain.0].slab_rows;
    let mut byte_offset = 0usize;
    for &(start, count) in ranges {
        let mut cursor = start;
        let mut remaining = count;
        while remaining > 0 {
            let chunk = remaining.min(slab_rows - (cursor % slab_rows));
            let chunk_bytes = chunk * slice.row_bytes;
            let end_offset = byte_offset + chunk_bytes;
            if end_offset > expected_bytes {
                return Err(MongrelKvError::Validation(
                    "cached plane slice exceeded expected bounds".into(),
                ));
            }
            let view = slabs
                .region_rows(slice.region, cursor as u64, chunk as u64)
                .map_err(crate::Error::from)?;
            out.push((base_off + byte_offset as u64, view, chunk_bytes as u64));
            byte_offset = end_offset;
            cursor += chunk;
            remaining -= chunk;
        }
    }
    if byte_offset != expected_bytes {
        return Err(MongrelKvError::Validation(format!(
            "cached plane wrote {byte_offset} bytes != expected {expected_bytes}"
        )));
    }
    Ok(())
}

/// Read all logical rows covered by `ranges` from `(domain, region)` back to host memory.
fn read_plane_ranges(
    store: &StateStore,
    domain: HistoryDomainId,
    region: usize,
    row_bytes: usize,
    ranges: &[(usize, usize)],
) -> Result<Vec<u8>, MongrelKvError> {
    let backing = store.backing.borrow();
    let slabs = &backing.history.slabs()[domain.0].slabs;
    let slab_rows = store.domains[domain.0].slab_rows;
    let total_rows: usize = ranges.iter().map(|&(_, c)| c).sum();
    let mut out = Vec::with_capacity(total_rows * row_bytes);
    for &(start, count) in ranges {
        let mut cursor = start;
        let mut remaining = count;
        while remaining > 0 {
            let chunk = remaining.min(slab_rows - (cursor % slab_rows));
            let view = slabs
                .region_rows(region, cursor as u64, chunk as u64)
                .map_err(crate::Error::from)?;
            let bytes = view.read_to_host().map_err(crate::Error::from)?;
            out.extend_from_slice(&bytes);
            cursor += chunk;
            remaining -= chunk;
        }
    }
    Ok(out)
}

impl StateStore {
    /// Eagerly warms up the `seismic::Transfer` queue and pinned staging slab on startup
    /// (Issue 11) so Request 0 never pays cold transfer-stream / pinned-allocator latency.
    pub fn warmup_mongrelkv(&self) {
        self.mongrelkv_runtime
            .borrow_mut()
            .warmup(&self.device, &self.charges);
    }

    /// Drops all cached hydrated pages and staging slabs in this store's MongrelKV device cache.
    pub fn invalidate_mongrelkv_device_cache(&self) {
        self.mongrelkv_runtime.borrow_mut().clear_caches();
    }

    /// Returns telemetry counters for this store's pinned transfer batcher and device cache.
    pub fn mongrelkv_device_cache_stats(&self) -> MongrelKvDeviceCacheStats {
        self.mongrelkv_runtime.borrow().stats()
    }

    /// Returns `true` when the bounded device hydrated cache currently holds a hydrated page
    /// matching `(pinned_sha256, pinned_crc32, format_tag, delta_pos, allow_sparse_swa_compaction)`
    /// without mutating hit/miss telemetry counters.
    pub fn contains_hydrated_mongrelkv(
        &self,
        pinned_sha256: &str,
        pinned_crc32: u32,
        format_tag: u8,
        delta_pos: i128,
        allow_sparse_swa_compaction: bool,
    ) -> bool {
        let key = HydratedDeviceCacheKey {
            pinned_sha256: pinned_sha256.to_owned(),
            pinned_crc32,
            format_tag,
            delta_pos,
            allow_sparse_swa_compaction,
        };
        self.mongrelkv_runtime.borrow().contains_cached(&key)
    }

    /// TOCTOU-safe stat-verified hydrated-first path loader + hydrator.
    ///
    /// Under the shipped default (`immutable_page_cache == false` and
    /// `strict_disk_reverify == false`), confines & stats the requested disk bundle via
    /// `O_NOFOLLOW` / `fstatat(AT_SYMLINK_NOFOLLOW)`, checks `(dev, ino, size, mtime, ctime)`
    /// against `config`'s lightweight bounded LRU path-metadata cache (zero raw blob retention),
    /// validates caller digest pins & provenance in constant time, and checks this store's
    /// bounded device hydrated cache (`lookup_hit_only`) BEFORE reading any page bytes from disk.
    /// On a hydrated hit, performs zero disk blob reads and zero SHA-256 re-hashing — even when
    /// the host digest cache has been cleared/evicted. On any stat mismatch (including same-size
    /// in-place overwrites with restored `mtime` where `ctime` changes) or hydrated miss, evicts
    /// stale metadata fail-closed and falls back to full disk read + pre/post `fstat(fd)` +
    /// SHA-256/CRC32 verification + hydration.
    pub fn hydrate_mongrelkv_from_path(
        self: &Rc<Self>,
        config: &MongrelKvConfig,
        bindings: &mut StoreBindings,
        base_state: SequenceState,
        request: &PageLoadRequest<'_>,
        contract: &HydrationTargetContract,
    ) -> Result<HydratedSequence, MongrelKvError> {
        if !config.is_enabled() {
            return Err(MongrelKvError::Disabled(
                "no --enable-mongrel-kv-dir allowlist or inline page support configured".into(),
            ));
        }
        if request.enable_thinking {
            return Err(MongrelKvError::Security(
                "enable_thinking=true is forbidden with MongrelKV injection (fail-closed)".into(),
            ));
        }
        if !base_state.belongs_to(self) || !Rc::ptr_eq(&bindings.store, self) {
            return Err(MongrelKvError::Validation(
                "SequenceState or StoreBindings does not belong to this StateStore".into(),
            ));
        }

        if let PageSourceInput::DiskPath {
            page_path,
            manifest_path,
            raw_path,
        } = request.source
        {
            if config.allowed_page_dirs.is_empty() {
                return Err(MongrelKvError::Disabled(
                    "disk page loading disabled: configure --enable-mongrel-kv-dir".into(),
                ));
            }
            if !config.immutable_page_cache && !config.effective_strict_disk_reverify() {
                let max_disk_page_bytes = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
                let current_bundle_id = stat_confined_page_bundle_with_explicit(
                    page_path,
                    manifest_path,
                    raw_path,
                    &config.allowed_page_dirs,
                    max_disk_page_bytes,
                )?;
                let pm_key = PathMetaKey {
                    allowed_dirs_digest: compute_allowed_dirs_digest(&config.allowed_page_dirs),
                    tenant_id: request.tenant_id.to_owned(),
                    page_path: page_path.to_string_lossy().into_owned(),
                    manifest_path: manifest_path.map(|p| p.to_string_lossy().into_owned()),
                    raw_path: raw_path.map(|p| p.to_string_lossy().into_owned()),
                    policy_static_digest: compute_policy_static_digest(config),
                };
                match config.caches.get_path_meta(&pm_key) {
                    Some(meta) if meta.bundle_id == current_bundle_id => {
                        let (captured_token_origin, isolation_salt) =
                            validate_cached_meta_for_request(
                                config,
                                request,
                                meta.format_tag,
                                &meta.pinned_sha256,
                                meta.pinned_crc32,
                                meta.manifest.as_ref(),
                            )?;
                        let delta_pos =
                            (request.pos_offset as i128) - (captured_token_origin as i128);
                        let cache_key = HydratedDeviceCacheKey {
                            pinned_sha256: meta.pinned_sha256,
                            pinned_crc32: meta.pinned_crc32,
                            format_tag: meta.format_tag,
                            delta_pos,
                            allow_sparse_swa_compaction: config.allow_sparse_swa_compaction,
                        };
                        let cached_hit =
                            self.mongrelkv_runtime.borrow_mut().lookup_hit_only(&cache_key);
                        if let Some(cached) = cached_hit {
                            config.caches.record_stat_path_hit();
                            return self.hydrate_from_cached_device_page(
                                bindings,
                                base_state,
                                cached,
                                meta.n_tokens,
                                request.pos_offset,
                                &isolation_salt,
                            );
                        }
                    }
                    Some(_) => {
                        config.caches.evict_stale_path_meta(&pm_key);
                    }
                    None => {}
                }
            }
        }

        let payload = load_and_verify_page(config, request)?;
        self.hydrate_mongrelkv_preverified(bindings, base_state, &payload, contract)
    }

    fn hydrate_from_cached_device_page(
        self: &Rc<Self>,
        bindings: &mut StoreBindings,
        base_state: SequenceState,
        cached: CachedHydratedDevicePage,
        expected_n_tokens: u32,
        pos_offset_u32: u32,
        isolation_salt: &str,
    ) -> Result<HydratedSequence, MongrelKvError> {
        if cached.total_tokens != expected_n_tokens as usize {
            return Err(MongrelKvError::Security(format!(
                "TOCTOU cached n_tokens mismatch: {} != {}",
                cached.total_tokens, expected_n_tokens
            )));
        }
        let base_position = base_state.position();
        let pos_offset = pos_offset_u32 as usize;
        let end_position = pos_offset
            .checked_add(cached.total_tokens)
            .ok_or_else(|| MongrelKvError::Validation("pos_offset + n_tokens overflow".into()))?;
        let (src_start, load_tokens, new_position) = match cached.format {
            PageFormat::Mkkv => {
                if base_position < pos_offset {
                    return Err(MongrelKvError::Validation(format!(
                        "base SequenceState position ({base_position}) is behind MongrelKV pos_offset ({pos_offset}); missing left gap forbidden"
                    )));
                }
                if base_position == pos_offset {
                    (0usize, cached.total_tokens, end_position)
                } else {
                    if !cached.is_pure_global_mkkv {
                        return Err(MongrelKvError::Validation(format!(
                            "partial-overlap slice-injection (base_position={base_position} > pos_offset={pos_offset}) is only permitted for complete pure-GQA global MKKV pages"
                        )));
                    }
                    if base_position >= end_position {
                        (cached.total_tokens, 0usize, base_position)
                    } else {
                        (
                            base_position - pos_offset,
                            end_position - base_position,
                            end_position,
                        )
                    }
                }
            }
            PageFormat::Mhsp | PageFormat::Chsp => {
                if pos_offset_u32 != 0 || base_position != 0 {
                    return Err(MongrelKvError::Validation(format!(
                        "{} hybrid state pages must be hydrated at pos_offset=0 on a fresh sequence",
                        cached.format.as_str()
                    )));
                }
                (0usize, cached.total_tokens, cached.total_tokens)
            }
        };
        if new_position > self.context_capacity {
            return Err(MongrelKvError::Validation(format!(
                "hydrated position {new_position} exceeds store context_capacity {}",
                self.context_capacity
            )));
        }
        if load_tokens == 0 && !cached.needs_recurrent_bank {
            return Ok(HydratedSequence {
                state: base_state,
                report: HydrationReport {
                    format: cached.format,
                    previous_position: base_position,
                    new_position,
                    hydrated_tokens: 0,
                    hydrated_layers: cached.hydrated_layers,
                    skipped_swa_domains: cached.skipped_swa_domains,
                    hydrated_recurrent_bank: None,
                    isolation_salt: isolation_salt.to_owned(),
                    prefix_tokens: cached.prefix_tokens,
                },
            });
        }

        let domain_row_counts: Vec<usize> =
            if cached.format == PageFormat::Mkkv && cached.is_pure_global_mkkv {
                cached
                    .domain_row_counts
                    .iter()
                    .map(|&r| if r > 0 { load_tokens } else { 0 })
                    .collect()
            } else {
                cached.domain_row_counts.clone()
            };

        let mut base_state =
            self.relocate_blocked_tails_for_hydration(bindings, base_state, &domain_row_counts)?;
        let tails: Vec<Tail> = base_state
            .snapshot
            .domains
            .iter()
            .map(|d| d.claims.tail())
            .collect();
        let demands: Vec<RowDemand> = self
            .history_domains()
            .map(|dom| RowDemand {
                domain: dom,
                rows: self.page_demand(dom, tails[dom.0].end(), domain_row_counts[dom.0]),
            })
            .collect();
        let bank_demand = usize::from(cached.needs_recurrent_bank);
        bindings.provision(&demands, bank_demand)?;

        let claims = self.reserve_rows(&tails, &domain_row_counts)?;
        let mut following = if cached.needs_recurrent_bank {
            Some(self.successor_bank()?)
        } else {
            None
        };

        let mut d2d_runs: Vec<(u64, seismic::Tensor, u64)> =
            Vec::with_capacity(cached.plane_slices.len() + cached.recurrent_slices.len());
        if load_tokens > 0 {
            for slice in &cached.plane_slices {
                let ranges = claims[slice.domain.0].ranges();
                let slice_rows =
                    if cached.format == PageFormat::Mkkv && cached.is_pure_global_mkkv {
                        load_tokens
                    } else {
                        slice.rows
                    };
                let slice_src = if cached.format == PageFormat::Mkkv && cached.is_pure_global_mkkv
                {
                    src_start
                } else {
                    0
                };
                collect_cached_plane_runs(
                    self,
                    slice,
                    slice_src,
                    slice_rows,
                    &ranges,
                    &mut d2d_runs,
                )?;
            }
        }
        let hydrated_recurrent_bank = if let Some(ref bank) = following {
            let bank_idx = bank.index();
            let backing = self.backing.borrow();
            let recurrent = backing.recurrent.as_ref().ok_or_else(|| {
                MongrelKvError::UnsupportedArchitecture(
                    "StateStore has no recurrent backing for hybrid page".into(),
                )
            })?;
            for rec in &cached.recurrent_slices {
                let view = recurrent
                    .slabs()
                    .region_rows(rec.component_index, bank_idx as u64, 1)
                    .map_err(crate::Error::from)?;
                d2d_runs.push((rec.byte_offset, view, rec.byte_len as u64));
            }
            Some(bank_idx)
        } else {
            None
        };

        match &cached.backing {
            HydratedDeviceBacking::DeviceTensor(dev_buf) => {
                self.mongrelkv_runtime
                    .borrow_mut()
                    .copy_device_slices_batched(&self.device, dev_buf, &d2d_runs)?;
            }
            HydratedDeviceBacking::HostBytes(host_buf) => {
                let host_chunks: Vec<(seismic::Tensor, &[u8])> = d2d_runs
                    .into_iter()
                    .map(|(off, dst, len)| {
                        let s = off as usize;
                        let e = s + (len as usize);
                        (dst, &host_buf[s..e])
                    })
                    .collect();
                self.mongrelkv_runtime.borrow_mut().upload_chunks_batched(
                    &self.device,
                    &self.charges,
                    &host_chunks,
                    None,
                )?;
            }
        }

        // Phase 2e: Atomic commit into `base_state` (infallible from here).
        for (dom_idx, (history, dom_claims)) in base_state
            .snapshot
            .domains
            .iter_mut()
            .zip(claims)
            .enumerate()
        {
            let dom_id = HistoryDomainId(dom_idx);
            if cached.skipped_swa_domains.contains(&dom_id) {
                let empty = Claims::new(&self.domains[dom_idx].arena, Vec::new());
                empty.set_live(true);
                *history = DomainHistory {
                    start: new_position,
                    claims: empty,
                };
            } else {
                history.claims.append(dom_claims);
                let total_rows = history.claims.rows();
                if matches!(self.domains[dom_idx].kind, HistoryDomainKind::Window { .. })
                    && total_rows < new_position
                {
                    history.start = new_position - total_rows;
                }
            }
        }
        if let Some(ref mut bank) = following {
            std::mem::swap(&mut base_state.snapshot.bank, bank);
        }
        base_state.snapshot.tape = 0;
        base_state.snapshot.position = new_position;
        base_state.expected_end = base_state.expected_end.max(new_position);
        base_state.trim();

        Ok(HydratedSequence {
            state: base_state,
            report: HydrationReport {
                format: cached.format,
                previous_position: base_position,
                new_position,
                hydrated_tokens: load_tokens,
                hydrated_layers: cached.hydrated_layers,
                skipped_swa_domains: cached.skipped_swa_domains,
                hydrated_recurrent_bank,
                isolation_salt: isolation_salt.to_owned(),
                prefix_tokens: cached.prefix_tokens,
            },
        })
    }

    /// Atomically hydrate a verified MongrelKV page (`MKKV` v1/v2, `MHSP` v1/v2, or `CHSP` v1/v2)
    /// into `base_state` using strict two-phase staging, batched pinned `seismic::Transfer`
    /// uploads, bounded device hydrated caching, and pure-GQA partial-overlap slice-injection:
    ///
    /// 1. **Phase 1:** Re-verify pinned CRC32 & SHA-256 (TOCTOU protection), consult the bounded
    ///    device hydrated cache (or decode/validate/dequant/RoPE-rebase on miss) without mutating
    ///    any live slab or `base_state`.
    /// 2. **Phase 2:** Provision required slabs/banks, reserve private destination rows/banks,
    ///    batch-upload all plane & recurrent chunks in one pinned `Transfer::copy` submission
    ///    (or one D2D `Transfer::copy` on device cache hit), and atomically commit `base_state`
    ///    (with empty-SWA compaction for sparse global-only `MKKV`).
    pub fn hydrate_mongrelkv(
        self: &Rc<Self>,
        bindings: &mut StoreBindings,
        base_state: SequenceState,
        payload: &VerifiedMongrelKvPayload,
        contract: &HydrationTargetContract,
    ) -> Result<HydratedSequence, MongrelKvError> {
        self.hydrate_mongrelkv_inner(bindings, base_state, payload, contract, true)
    }

    /// Same as [`Self::hydrate_mongrelkv`] when the caller has ALREADY verified
    /// [`VerifiedMongrelKvPayload::verify_pinned_integrity`] on this immutable `Arc<[u8]>`
    /// payload in the same open path, eliminating redundant 50 MB SHA-256/CRC32 hashing.
    pub fn hydrate_mongrelkv_preverified(
        self: &Rc<Self>,
        bindings: &mut StoreBindings,
        base_state: SequenceState,
        payload: &VerifiedMongrelKvPayload,
        contract: &HydrationTargetContract,
    ) -> Result<HydratedSequence, MongrelKvError> {
        self.hydrate_mongrelkv_inner(bindings, base_state, payload, contract, false)
    }

    /// Relocates any blocked partial last pages of `base_state` on domains that are about to
    /// grow during hydration (for example, after an interior `StateCheckpoint::fork_at` for
    /// partial-overlap slice-injection while another history still extends that page).
    fn relocate_blocked_tails_for_hydration(
        &self,
        bindings: &mut StoreBindings,
        mut base_state: SequenceState,
        domain_row_counts: &[usize],
    ) -> Result<SequenceState, MongrelKvError> {
        let blocked: Vec<HistoryDomainId> = base_state
            .blocked_tails()
            .into_iter()
            .filter(|dom| domain_row_counts.get(dom.0).copied().unwrap_or(0) > 0)
            .collect();
        if blocked.is_empty() {
            return Ok(base_state);
        }
        let demands: Vec<RowDemand> = blocked
            .iter()
            .map(|&dom| RowDemand {
                domain: dom,
                rows: self.history_page_rows(dom),
            })
            .collect();
        bindings.provision(&demands, 0)?;
        for dom in blocked {
            let relocation = crate::OwnedTailRelocation::prepare(base_state, dom)
                .map_err(|(_state, err)| MongrelKvError::State(err))?;
            let copy = relocation.copy();
            for plane_copy in copy.copies() {
                if plane_copy.from.is_empty() {
                    continue;
                }
                let plane = &copy.planes()[plane_copy.plane_index];
                let from_start = plane_copy.from[0] as u64;
                let from_end = (plane_copy.from[0] + plane_copy.from.len()) as u64;
                let to_start = plane_copy.to[0] as u64;
                let to_end = (plane_copy.to[0] + plane_copy.to.len()) as u64;
                let src_view = plane
                    .slice_leading(from_start, from_end)
                    .map_err(crate::Error::from)?;
                let mut dst_view = plane
                    .slice_leading(to_start, to_end)
                    .map_err(crate::Error::from)?;
                let bytes = src_view.read_to_host().map_err(crate::Error::from)?;
                dst_view
                    .write_from_host(&bytes)
                    .map_err(crate::Error::from)?;
            }
            base_state = relocation.commit();
        }
        Ok(base_state)
    }

    fn hydrate_mongrelkv_inner(
        self: &Rc<Self>,
        bindings: &mut StoreBindings,
        base_state: SequenceState,
        payload: &VerifiedMongrelKvPayload,
        contract: &HydrationTargetContract,
        verify_integrity: bool,
    ) -> Result<HydratedSequence, MongrelKvError> {
        if !base_state.belongs_to(self) || !Rc::ptr_eq(&bindings.store, self) {
            return Err(MongrelKvError::Validation(
                "SequenceState or StoreBindings does not belong to this StateStore".into(),
            ));
        }

        // Phase 1a: Fast synchronous CRC32 TOCTOU check when not already pre-verified.
        if verify_integrity {
            payload.verify_pinned_crc32()?;
        }

        let delta_pos = (payload.pos_offset as i128) - (payload.captured_token_origin as i128);
        let cache_key = HydratedDeviceCacheKey {
            pinned_sha256: payload.pinned_sha256.clone(),
            pinned_crc32: payload.pinned_crc32,
            format_tag: payload.format_tag,
            delta_pos,
            allow_sparse_swa_compaction: payload.allow_sparse_swa_compaction,
        };

        // Fast path: bounded device hydrated cache hit (skips wire parse, CPU dequant, and RoPE).
        let cached_hit = self.mongrelkv_runtime.borrow_mut().get_cached(&cache_key);
        if let Some(cached) = cached_hit {
            if verify_integrity {
                let actual_sha = sha256_hex(&payload.page_bytes);
                if !constant_time_eq(actual_sha.as_bytes(), payload.pinned_sha256.as_bytes()) {
                    return Err(MongrelKvError::Security(
                        "TOCTOU page SHA-256 mismatch against pinned verification digest".into(),
                    ));
                }
            }
            return self.hydrate_from_cached_device_page(
                bindings,
                base_state,
                cached,
                payload.n_tokens,
                payload.pos_offset,
                &payload.isolation_salt,
            );
        }

        // Phase 1b (Cache Miss): Zero-copy structural parse, contract/geometry enforcement, and
        // parallel staging job preparation.
        let prepared_res = match payload.format() {
            Ok(PageFormat::Mkkv) => {
                prepare_mkkv_hydration(self, base_state.position(), payload, contract)
            }
            Ok(PageFormat::Mhsp) => {
                prepare_mhsp_hydration(self, base_state.position(), payload, contract)
            }
            Ok(PageFormat::Chsp) => {
                prepare_chsp_hydration(self, base_state.position(), payload, contract)
            }
            Err(err) => Err(err),
        };
        let prepared = match prepared_res {
            Ok(p) => p,
            Err(err) => {
                if verify_integrity {
                    // Verify SHA-256 even when structural parsing fails so a CRC32-colliding
                    // tamper still surfaces as `MongrelKvError::Security`.
                    let actual_sha = sha256_hex(&payload.page_bytes);
                    if !constant_time_eq(actual_sha.as_bytes(), payload.pinned_sha256.as_bytes()) {
                        return Err(MongrelKvError::Security(
                            "TOCTOU page SHA-256 mismatch against pinned verification digest"
                                .into(),
                        ));
                    }
                }
                return Err(err);
            }
        };

        // Phase 1c: Overlap pinned SHA-256 verification (when needed) with parallel staging.
        let staged_res = if verify_integrity {
            let (actual_sha, res) = if prepared.work_bytes >= PARALLEL_WORK_THRESHOLD_BYTES
                || payload.page_bytes.len() >= PARALLEL_WORK_THRESHOLD_BYTES
            {
                seismic_threads::pool::join(
                    || sha256_hex(&payload.page_bytes),
                    || execute_staging_jobs(&prepared.jobs, prepared.work_bytes),
                )
            } else {
                (
                    sha256_hex(&payload.page_bytes),
                    execute_staging_jobs(&prepared.jobs, prepared.work_bytes),
                )
            };
            if !constant_time_eq(actual_sha.as_bytes(), payload.pinned_sha256.as_bytes()) {
                return Err(MongrelKvError::Security(
                    "TOCTOU page SHA-256 mismatch against pinned verification digest".into(),
                ));
            }
            res
        } else {
            execute_staging_jobs(&prepared.jobs, prepared.work_bytes)
        };
        let (plane_writes, mut recurrent_writes) = staged_res?;
        recurrent_writes.extend(prepared.fixed_recurrent_writes);

        if prepared.hydrated_tokens == 0 && !prepared.needs_recurrent_bank {
            let previous_position = base_state.position();
            return Ok(HydratedSequence {
                state: base_state,
                report: HydrationReport {
                    format: prepared.format,
                    previous_position,
                    new_position: prepared.new_position,
                    hydrated_tokens: 0,
                    hydrated_layers: prepared.hydrated_layers,
                    skipped_swa_domains: prepared.skipped_swa_domains,
                    hydrated_recurrent_bank: None,
                    isolation_salt: payload.isolation_salt.clone(),
                    prefix_tokens: prepared.prefix_tokens,
                },
            });
        }

        // Phase 2a: Relocate any blocked partial last page (e.g. partial-overlap interior fork
        // whose page is still continued by another resident/cached sequence), then provision
        // required slabs and recurrent bank capacity.
        let mut base_state = self.relocate_blocked_tails_for_hydration(
            bindings,
            base_state,
            &prepared.domain_row_counts,
        )?;
        let tails: Vec<Tail> = base_state
            .snapshot
            .domains
            .iter()
            .map(|d| d.claims.tail())
            .collect();
        let demands: Vec<RowDemand> = self
            .history_domains()
            .map(|dom| RowDemand {
                domain: dom,
                rows: self.page_demand(dom, tails[dom.0].end(), prepared.domain_row_counts[dom.0]),
            })
            .collect();
        let bank_demand = usize::from(prepared.needs_recurrent_bank);
        bindings.provision(&demands, bank_demand)?;

        // Phase 2b: Reserve private tentative claims and optional successor bank.
        let claims = self.reserve_rows(&tails, &prepared.domain_row_counts)?;
        let mut following = if prepared.needs_recurrent_bank {
            Some(self.successor_bank()?)
        } else {
            None
        };

        // Phase 2c+2d: Collect ALL plane slab runs and recurrent bank runs into ONE batched
        // pinned `seismic::Transfer` upload (replacing 100-170 synchronous `write_from_host` calls).
        let mut upload_chunks: Vec<(seismic::Tensor, &[u8])> =
            Vec::with_capacity(plane_writes.len() * 2 + recurrent_writes.len());
        for write in &plane_writes {
            let ranges = claims[write.domain.0].ranges();
            collect_plane_write_chunks(self, write, &ranges, &mut upload_chunks)?;
        }
        let hydrated_recurrent_bank = if let Some(ref bank) = following {
            let bank_idx = bank.index();
            let backing = self.backing.borrow();
            let recurrent = backing.recurrent.as_ref().ok_or_else(|| {
                MongrelKvError::UnsupportedArchitecture(
                    "StateStore has no recurrent backing for hybrid page".into(),
                )
            })?;
            for write in &recurrent_writes {
                let view = recurrent
                    .slabs()
                    .region_rows(write.component_index, bank_idx as u64, 1)
                    .map_err(crate::Error::from)?;
                upload_chunks.push((view, &write.bytes));
            }
            Some(bank_idx)
        } else {
            None
        };

        // When hydrating a full page, also populate the bounded device hydrated cache in the same
        // pinned transfer pass so subsequent requests copy straight D2D (or from packed cache).
        let is_full_page = prepared.source_token_start == 0
            && prepared.hydrated_tokens == prepared.total_page_tokens;
        let mut packed_layout = None;
        if is_full_page {
            let mut offset = 0usize;
            let mut plane_slices = Vec::with_capacity(plane_writes.len());
            for w in &plane_writes {
                let aligned = offset.next_multiple_of(16);
                let rows = if w.row_bytes > 0 {
                    w.bytes.len() / w.row_bytes
                } else {
                    0
                };
                plane_slices.push(CachedPlaneSlice {
                    domain: w.domain,
                    region: w.region,
                    row_bytes: w.row_bytes,
                    rows,
                    byte_offset: aligned as u64,
                    byte_len: w.bytes.len(),
                });
                offset = aligned.saturating_add(w.bytes.len());
            }
            let mut recurrent_slices = Vec::with_capacity(recurrent_writes.len());
            for w in &recurrent_writes {
                let aligned = offset.next_multiple_of(16);
                recurrent_slices.push(CachedRecurrentSlice {
                    component_index: w.component_index,
                    byte_offset: aligned as u64,
                    byte_len: w.bytes.len(),
                });
                offset = aligned.saturating_add(w.bytes.len());
            }
            let total_packed = offset.next_multiple_of(16);
            if total_packed > 0 && total_packed <= DEFAULT_DEVICE_HYDRATED_CACHE_MAX_BYTES {
                let dev_opt = self
                    .mongrelkv_runtime
                    .borrow_mut()
                    .try_alloc_device_cache_tensor(&self.device, &self.charges, total_packed);
                packed_layout = Some((total_packed, plane_slices, recurrent_slices, dev_opt));
            }
        }

        if let Some((total_packed, plane_slices, recurrent_slices, Some(dev_buf))) = packed_layout {
            let mut extra_writes: Vec<(seismic::Tensor, u64, &[u8])> =
                Vec::with_capacity(plane_slices.len() + recurrent_slices.len());
            for (s, w) in plane_slices.iter().zip(plane_writes.iter()) {
                extra_writes.push((dev_buf.clone(), s.byte_offset, &w.bytes));
            }
            for (s, w) in recurrent_slices.iter().zip(recurrent_writes.iter()) {
                extra_writes.push((dev_buf.clone(), s.byte_offset, &w.bytes));
            }
            self.mongrelkv_runtime.borrow_mut().upload_chunks_batched(
                &self.device,
                &self.charges,
                &upload_chunks,
                Some(&extra_writes),
            )?;
            self.mongrelkv_runtime.borrow_mut().insert_cached(
                cache_key,
                CachedHydratedDevicePage {
                    format: prepared.format,
                    total_tokens: prepared.total_page_tokens,
                    hydrated_layers: prepared.hydrated_layers.clone(),
                    domain_row_counts: prepared.domain_row_counts.clone(),
                    skipped_swa_domains: prepared.skipped_swa_domains.clone(),
                    needs_recurrent_bank: prepared.needs_recurrent_bank,
                    prefix_tokens: prepared.prefix_tokens.clone(),
                    is_pure_global_mkkv: prepared.is_pure_global_mkkv,
                    plane_slices,
                    recurrent_slices,
                    backing: HydratedDeviceBacking::DeviceTensor(dev_buf),
                    total_bytes: total_packed,
                },
            );
        } else {
            self.mongrelkv_runtime.borrow_mut().upload_chunks_batched(
                &self.device,
                &self.charges,
                &upload_chunks,
                None,
            )?;
            if let Some((total_packed, plane_slices, recurrent_slices, None)) = packed_layout {
                let mut host_packed = vec![0u8; total_packed];
                for (s, w) in plane_slices.iter().zip(plane_writes.iter()) {
                    let off = s.byte_offset as usize;
                    host_packed[off..off + w.bytes.len()].copy_from_slice(&w.bytes);
                }
                for (s, w) in recurrent_slices.iter().zip(recurrent_writes.iter()) {
                    let off = s.byte_offset as usize;
                    host_packed[off..off + w.bytes.len()].copy_from_slice(&w.bytes);
                }
                self.mongrelkv_runtime.borrow_mut().insert_cached(
                    cache_key,
                    CachedHydratedDevicePage {
                        format: prepared.format,
                        total_tokens: prepared.total_page_tokens,
                        hydrated_layers: prepared.hydrated_layers.clone(),
                        domain_row_counts: prepared.domain_row_counts.clone(),
                        skipped_swa_domains: prepared.skipped_swa_domains.clone(),
                        needs_recurrent_bank: prepared.needs_recurrent_bank,
                        prefix_tokens: prepared.prefix_tokens.clone(),
                        is_pure_global_mkkv: prepared.is_pure_global_mkkv,
                        plane_slices,
                        recurrent_slices,
                        backing: HydratedDeviceBacking::HostBytes(Arc::from(host_packed)),
                        total_bytes: total_packed,
                    },
                );
            }
        }

        // Phase 2e: Atomic commit into `base_state` (infallible from here).
        for (dom_idx, (history, dom_claims)) in base_state
            .snapshot
            .domains
            .iter_mut()
            .zip(claims)
            .enumerate()
        {
            let dom_id = HistoryDomainId(dom_idx);
            if prepared.skipped_swa_domains.contains(&dom_id) {
                // Sparse global-only MKKV: leave SWA Window domain strictly empty at
                // `new_position` so continuation tokens never see phantom zero-key slots or
                // recycled prior-tenant KV data (spec/MKKV-v2.md §7).
                let empty = Claims::new(&self.domains[dom_idx].arena, Vec::new());
                empty.set_live(true);
                *history = DomainHistory {
                    start: prepared.new_position,
                    claims: empty,
                };
            } else {
                history.claims.append(dom_claims);
                let total_rows = history.claims.rows();
                if matches!(self.domains[dom_idx].kind, HistoryDomainKind::Window { .. })
                    && total_rows < prepared.new_position
                {
                    history.start = prepared.new_position - total_rows;
                }
            }
        }
        if let Some(ref mut bank) = following {
            std::mem::swap(&mut base_state.snapshot.bank, bank);
        }
        base_state.snapshot.tape = 0;
        base_state.snapshot.position = prepared.new_position;
        base_state.expected_end = base_state.expected_end.max(prepared.new_position);
        base_state.trim();

        Ok(HydratedSequence {
            state: base_state,
            report: HydrationReport {
                format: prepared.format,
                previous_position: prepared.previous_position,
                new_position: prepared.new_position,
                hydrated_tokens: prepared.hydrated_tokens,
                hydrated_layers: prepared.hydrated_layers,
                skipped_swa_domains: prepared.skipped_swa_domains,
                hydrated_recurrent_bank,
                isolation_salt: payload.isolation_salt.clone(),
                prefix_tokens: prepared.prefix_tokens,
            },
        })
    }

    /// Export a live [`SequenceState`]'s attention KV history from this [`StateStore`] into a
    /// canonical `MKKV` v1 or v2 binary page (supporting Magnitude GPU/RAM/SSD page tiering).
    pub fn export_mkkv_page(
        self: &Rc<Self>,
        state: &SequenceState,
        scope: MongrelKvScope,
        per_layer_quant: &BTreeMap<u16, KvQuantKind>,
        uniform_v1_quant: Option<KvQuantKind>,
    ) -> Result<Vec<u8>, MongrelKvError> {
        if !state.belongs_to(self) {
            return Err(MongrelKvError::Validation(
                "SequenceState does not belong to this StateStore".into(),
            ));
        }
        let n_tokens = u32::try_from(state.position())
            .map_err(|_| MongrelKvError::Validation("sequence position exceeds u32".into()))?;
        if n_tokens == 0 {
            return Err(MongrelKvError::Validation(
                "cannot export empty SequenceState as MKKV page".into(),
            ));
        }

        let mut layers = Vec::with_capacity(scope.layer_ids().len());
        let mut n_kv_heads: Option<u16> = None;

        for &layer_id in scope.layer_ids() {
            let layer_ref = LayerRef::Target(u32::from(layer_id));
            let Some((dom_id, comp_idx, region_base)) = find_target_layer(self, layer_ref) else {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "export scope layer {layer_id} is not present in StateStore"
                )));
            };
            let domain = &self.domains[dom_id.0];
            let comp = &domain.components[comp_idx];
            let heads_u16 = u16::try_from(comp.heads)
                .map_err(|_| MongrelKvError::Validation("head count exceeds u16".into()))?;
            if let Some(prev) = n_kv_heads {
                if prev != heads_u16 {
                    return Err(MongrelKvError::Validation(
                        "MKKV export requires uniform n_kv_heads across scope layers".into(),
                    ));
                }
            } else {
                n_kv_heads = Some(heads_u16);
            }
            let head_dim = u16::try_from(comp.codec.key_width)
                .map_err(|_| MongrelKvError::Validation("head_dim exceeds u16".into()))?;
            let is_global = domain.kind == HistoryDomainKind::Token;
            let ranges = state.history_ranges(dom_id);
            let row_count: usize = ranges.iter().map(|&(_, c)| c).sum();
            if row_count != n_tokens as usize {
                return Err(MongrelKvError::Validation(format!(
                    "layer {layer_id} has {row_count} stored rows != n_tokens {n_tokens}"
                )));
            }

            let planes = comp.planes();
            let mut cursor = 0usize;
            let k_f32 = match comp.codec.key {
                Codec::Dense { dtype } => {
                    let raw = read_plane_ranges(
                        self,
                        dom_id,
                        region_base + cursor,
                        planes[cursor].row_bytes,
                        &ranges,
                    )?;
                    cursor += 1;
                    decode_dense_to_f32(&raw, dtype)?
                }
                Codec::Affine {
                    bits,
                    group,
                    scale_dtype: DType::F16,
                } => {
                    let codes = read_plane_ranges(
                        self,
                        dom_id,
                        region_base + cursor,
                        planes[cursor].row_bytes,
                        &ranges,
                    )?;
                    let coeffs = read_plane_ranges(
                        self,
                        dom_id,
                        region_base + cursor + 1,
                        planes[cursor + 1].row_bytes,
                        &ranges,
                    )?;
                    cursor += 2;
                    decode_affine_kv_planes(
                        &codes,
                        &coeffs,
                        row_count,
                        comp.heads,
                        comp.codec.key_width,
                        bits,
                        group,
                    )?
                }
                other => {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "unsupported key codec {other:?} for MKKV export"
                    )));
                }
            };
            let v_f32 = match comp.codec.value {
                HistoryValue::Own { codec, width } => match codec {
                    Codec::Dense { dtype } => {
                        let raw = read_plane_ranges(
                            self,
                            dom_id,
                            region_base + cursor,
                            planes[cursor].row_bytes,
                            &ranges,
                        )?;
                        decode_dense_to_f32(&raw, dtype)?
                    }
                    Codec::Affine {
                        bits,
                        group,
                        scale_dtype: DType::F16,
                    } => {
                        let codes = read_plane_ranges(
                            self,
                            dom_id,
                            region_base + cursor,
                            planes[cursor].row_bytes,
                            &ranges,
                        )?;
                        let coeffs = read_plane_ranges(
                            self,
                            dom_id,
                            region_base + cursor + 1,
                            planes[cursor + 1].row_bytes,
                            &ranges,
                        )?;
                        decode_affine_kv_planes(
                            &codes, &coeffs, row_count, comp.heads, width, bits, group,
                        )?
                    }
                    other => {
                        return Err(MongrelKvError::UnsupportedArchitecture(format!(
                            "unsupported value codec {other:?} for MKKV export"
                        )));
                    }
                },
                HistoryValue::Key => k_f32.clone(),
                HistoryValue::None => {
                    return Err(MongrelKvError::UnsupportedArchitecture(
                        "cannot export value-less component to MKKV".into(),
                    ));
                }
            };

            let quant = uniform_v1_quant
                .or_else(|| per_layer_quant.get(&layer_id).copied())
                .unwrap_or(KvQuantKind::Bf16);
            let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k_f32, quant)?;
            let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v_f32, quant)?;
            layers.push(MkkvLayer {
                layer_id,
                head_dim,
                is_global,
                quant: if uniform_v1_quant.is_some() {
                    None
                } else {
                    Some(quant)
                },
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }

        let heads = n_kv_heads.ok_or_else(|| {
            MongrelKvError::Validation("MKKV export scope contained no layers".into())
        })?;
        let page = MkkvPage {
            scope,
            quant: uniform_v1_quant.unwrap_or(KvQuantKind::Bf16),
            group_size: uniform_v1_quant.map_or(0, KvQuantKind::group_size),
            n_tokens,
            n_kv_heads: heads,
            is_mixed_v2: uniform_v1_quant.is_none(),
            layers,
        };
        let bytes = if uniform_v1_quant.is_some() {
            encode_mkkv_v1(&page)?
        } else {
            encode_mkkv_v2(&page)?
        };
        Ok(bytes)
    }

    /// Read a single recurrent bank component back to host bytes (used for verification and tiering).
    pub fn read_recurrent_component_bytes(
        &self,
        bank_index: usize,
        component_index: usize,
    ) -> Result<Vec<u8>, MongrelKvError> {
        let backing = self.backing.borrow();
        let recurrent = backing.recurrent.as_ref().ok_or_else(|| {
            MongrelKvError::UnsupportedArchitecture("StateStore has no recurrent backing".into())
        })?;
        let view = recurrent
            .slabs()
            .region_rows(component_index, bank_index as u64, 1)
            .map_err(crate::Error::from)?;
        view.read_to_host()
            .map_err(crate::Error::from)
            .map_err(MongrelKvError::from)
    }
}

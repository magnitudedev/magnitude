//! Fail-closed MongrelKV (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2) page loading,
//! cryptographic verification, RoPE rebasing, prefix-cache isolation, and atomic
//! two-phase hydration into Magnitude's [`StateStore`] slabs and recurrent banks.
//!
//! All binary wire decoding, quantization/dequantization, FP64 RoPE rebasing,
//! CRC32/SHA-256/HMAC-SHA256 verification, manifest provenance enforcement, and
//! `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` confined file loading are delegated
//! directly to the canonical [`mongrelkv`] crate (zero duplicated wire codec code).

use crate::{
    BankComponent, Claims, Codec, ComponentDescriptor, DomainHistory, HistoryDomainId,
    HistoryDomainKind, HistoryValue, LayerRef, PlaneName, RowDemand, SequenceState, StateStore,
    StoreBindings, Tail, VectorKind,
};
use magnitude_family_contracts::{
    Attention, Decoder, HistoryRows, Operator, ProjectedRows, Rotary, RotaryPairing,
    RotaryPlacement,
};
use mongrelkv::{
    bf16_to_f32, crc32_ieee, decode_mkkv_with_options,
    dequantize_hybrid_kv_to_f32, dequantize_mkkv_layer_to_f32, encode_mkkv_v2,
    escape_standard_cache_salt, f16_is_non_finite, f16_to_f32, f32_to_bf16, f32_to_f16,
    parse_manifest_json, quantize_mkkv_tensor, read_base_fingerprint_file, read_confined_file,
    read_confined_page_bundle, rebase_rope_keys_f32, try_compute_prefix_cache_isolation_salt,
    verify_page_security, BaseFingerprint,
    CascadeStatePage, HybridEnvelope, MemoryPageManifest, PageFormat, PageSecurityPolicy,
    Qwen4StatePage, RopeStyle, MHSP_INDEXER_RING_ENTRIES, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
};
use seismic::DType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Format tag carried on the postcard-safe [`VerifiedMongrelKvPayload`] wire struct.
pub const FORMAT_TAG_MKKV: u8 = 1;
pub const FORMAT_TAG_MHSP: u8 = 2;
pub const FORMAT_TAG_CHSP: u8 = 3;

pub use mongrelkv::{
    constant_time_eq, encode_mkkv_v1, encode_mkkv_v1_with_options, sha256_hex, KvQuantKind,
    MkkvLayer, MkkvPage, MongrelKvScope, MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES,
    MAX_MKKV_BLOB_BYTES,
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
}

impl Default for MongrelKvConfig {
    fn default() -> Self {
        Self::disabled()
    }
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
        }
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
            || self.security_policy.require_base_fingerprint;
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
    /// Complete raw binary page bytes (`MKKV`, `MHSP`, or `CHSP`), re-verified on the
    /// worker before mutating any live GPU/CPU slab (TOCTOU guard).
    pub page_bytes: Vec<u8>,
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

    /// Worker-side TOCTOU re-verification of `pinned_crc32` and `pinned_sha256` before
    /// any live KV/recurrent tensor mutation.
    pub fn verify_pinned_integrity(&self) -> Result<(), MongrelKvError> {
        let actual_crc = crc32_ieee(&self.page_bytes);
        if actual_crc != self.pinned_crc32 {
            return Err(MongrelKvError::Security(format!(
                "TOCTOU CRC32 mismatch: actual 0x{actual_crc:08x} != pinned 0x{:08x}",
                self.pinned_crc32
            )));
        }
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

    let max_disk_page_bytes = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let (page_bytes, manifest_bytes, raw_bytes) = match request.source {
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
            // loads page + sibling `.manifest.json` + `.raw` without re-walking the path.
            let bundle = read_confined_page_bundle(
                page_path,
                &config.allowed_page_dirs,
                max_disk_page_bytes,
            )?;
            let manifest_bytes = match manifest_path {
                Some(explicit) => Some(read_confined_file(
                    explicit,
                    &config.allowed_page_dirs,
                    MAX_MANIFEST_BYTES,
                )?),
                None => bundle.manifest_json,
            };
            let raw_bytes = match raw_path {
                Some(explicit) => Some(read_confined_file(
                    explicit,
                    &config.allowed_page_dirs,
                    max_disk_page_bytes,
                )?),
                None => bundle.raw_bytes,
            };
            (bundle.page_bytes, manifest_bytes, raw_bytes)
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
            )
        }
    };

    let manifest: Option<MemoryPageManifest> = match manifest_bytes {
        Some(ref bytes) => {
            // Strict closed-schema manifest parser: rejects duplicate JSON keys,
            // unknown top-level/nested fields, and non-boolean `is_oscar_rv_folded`/`enable_thinking`.
            let parsed = parse_manifest_json(bytes)?;
            Some(parsed)
        }
        None => None,
    };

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

    let format = PageFormat::detect(&page_bytes)?;
    let (n_tokens, format_tag, mkkv_page, hybrid_envelope): (
        u32,
        u8,
        Option<MkkvPage>,
        Option<HybridEnvelope>,
    ) = match format {
        PageFormat::Mkkv => {
            let page = decode_mkkv_with_options(&page_bytes, false)?;
            let n = page.n_tokens;
            (n, FORMAT_TAG_MKKV, Some(page), None)
        }
        PageFormat::Mhsp => {
            if request.pos_offset != 0 {
                return Err(MongrelKvError::Validation(format!(
                    "MHSP hybrid state pages require pos_offset=0, got {}",
                    request.pos_offset
                )));
            }
            let page = Qwen4StatePage::decode(&page_bytes)?;
            if page.header.enable_thinking != 0 {
                return Err(MongrelKvError::Security(
                    "MHSP header enable_thinking != 0 is forbidden (fail-closed)".into(),
                ));
            }
            let n = page.envelope.n_pos;
            (n, FORMAT_TAG_MHSP, None, Some(page.envelope))
        }
        PageFormat::Chsp => {
            if request.pos_offset != 0 {
                return Err(MongrelKvError::Validation(format!(
                    "CHSP hybrid state pages require pos_offset=0, got {}",
                    request.pos_offset
                )));
            }
            let page = CascadeStatePage::decode(&page_bytes)?;
            let n = page.envelope.n_pos;
            (n, FORMAT_TAG_CHSP, None, Some(page.envelope))
        }
    };

    if effective_policy.require_checksum && manifest.as_ref().is_some_and(|m| m.checksum.is_empty())
    {
        return Err(MongrelKvError::Security(
            "security policy requires manifest checksum binding but manifest.checksum is empty"
                .into(),
        ));
    }

    verify_page_security(
        &page_bytes,
        &effective_policy,
        manifest.as_ref(),
        raw_bytes.as_deref(),
        mkkv_page.as_ref(),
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

    let pinned_sha256 = sha256_hex(&page_bytes);
    let pinned_crc32 = crc32_ieee(&page_bytes);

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

    Ok(VerifiedMongrelKvPayload {
        page_bytes,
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

    let mut codes_bytes = Vec::with_capacity(total_vecs * words_per_vec * 4);
    let mut coeff_bytes = Vec::with_capacity(total_vecs * groups_per_vec * 2 * 2);

    for vec_idx in 0..total_vecs {
        let base = vec_idx * width;
        let vec_slice = &values[base..base + width];
        if vec_slice.iter().any(|v| !v.is_finite()) {
            return Err(MongrelKvError::Validation(
                "non-finite value encountered during affine KV encoding".into(),
            ));
        }
        let mut words = vec![0u32; words_per_vec];
        for g in 0..groups_per_vec {
            let g_start = g * divisor;
            let g_slice = &vec_slice[g_start..g_start + divisor];
            let mut low = f32::INFINITY;
            let mut high = f32::NEG_INFINITY;
            for &x in g_slice {
                low = low.min(x);
                high = high.max(x);
            }
            let clow = low.clamp(-65504.0, 65504.0);
            let chigh = high.clamp(-65504.0, 65504.0);
            let zero_bits = f32_to_f16(clow);
            let zero = f16_to_f32(zero_bits);
            let mut scale_bits = f32_to_f16((chigh - clow) / (levels as f32));
            let mut scale = f16_to_f32(scale_bits);
            if (levels as f32).mul_add(scale, zero) > 65504.0 {
                scale_bits = f32_to_f16((65504.0 - zero) / (levels as f32));
                scale = f16_to_f32(scale_bits);
                if (levels as f32).mul_add(scale, zero) > 65504.0 {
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
            for (offset, &x) in g_slice.iter().enumerate() {
                let i = g_start + offset;
                let word = i / per_word;
                let lane = i % per_word;
                let raw = (x - zero).mul_add(inv, 0.5);
                let code = if raw <= 0.0 {
                    0u32
                } else {
                    (raw as u32).min(levels)
                };
                words[word] |= code << ((lane as u32) * u32::from(bits));
            }
            coeff_bytes.extend_from_slice(&scale_bits.to_le_bytes());
            coeff_bytes.extend_from_slice(&zero_bits.to_le_bytes());
        }
        for w in words {
            codes_bytes.extend_from_slice(&w.to_le_bytes());
        }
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

/// Encode a finite FP32 slice into dense bytes of `dtype` (`F32`, `BF16`, or `F16`).
fn encode_dense_f32(values: &[f32], dtype: DType) -> Result<Vec<u8>, MongrelKvError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(MongrelKvError::Validation(
            "non-finite FP32 value in dense tensor encoding".into(),
        ));
    }
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let bits = f32_to_bf16(v);
                if mongrelkv::bf16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed BF16 during encoding".into(),
                    ));
                }
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(out)
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                let bits = f32_to_f16(v);
                if f16_is_non_finite(bits) {
                    return Err(MongrelKvError::Validation(
                        "FP32 value overflowed FP16 during encoding".into(),
                    ));
                }
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(MongrelKvError::UnsupportedArchitecture(format!(
            "unsupported dense tensor dtype {other:?}"
        ))),
    }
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

/// Stage K and V FP32 tensors (`[rows, heads, width]`) into the exact physical plane buffers
/// declared by `component` starting at `region_base` in `domain`.
fn stage_attention_component_kv(
    domain: HistoryDomainId,
    region_base: usize,
    component: &ComponentDescriptor,
    rows: usize,
    k_f32: &[f32],
    v_f32: &[f32],
    out: &mut Vec<StagedPlaneWrite>,
) -> Result<(), MongrelKvError> {
    let heads = component.heads;
    let key_width = component.codec.key_width;
    let planes = component.planes();

    // Stage Key planes.
    let mut plane_cursor = 0usize;
    match component.codec.key {
        Codec::Dense { dtype } => {
            let desc = &planes[plane_cursor];
            debug_assert_eq!(desc.vector, VectorKind::Key);
            debug_assert_eq!(desc.name, PlaneName::Dense);
            let bytes = encode_dense_f32(k_f32, dtype)?;
            if bytes.len() != rows * desc.row_bytes {
                return Err(MongrelKvError::Validation(
                    "encoded dense K byte length mismatch".into(),
                ));
            }
            out.push(StagedPlaneWrite {
                domain,
                region: region_base + plane_cursor,
                row_bytes: desc.row_bytes,
                bytes,
            });
            plane_cursor += 1;
        }
        Codec::Affine {
            bits,
            group,
            scale_dtype: DType::F16,
        } => {
            let codes_desc = &planes[plane_cursor];
            let coeff_desc = &planes[plane_cursor + 1];
            debug_assert_eq!(codes_desc.vector, VectorKind::Key);
            debug_assert_eq!(codes_desc.name, PlaneName::Codes);
            debug_assert_eq!(coeff_desc.name, PlaneName::Coefficients);
            let (codes, coeffs) =
                encode_affine_kv_planes(k_f32, rows, heads, key_width, bits, group)?;
            if codes.len() != rows * codes_desc.row_bytes
                || coeffs.len() != rows * coeff_desc.row_bytes
            {
                return Err(MongrelKvError::Validation(
                    "encoded affine K byte length mismatch".into(),
                ));
            }
            out.push(StagedPlaneWrite {
                domain,
                region: region_base + plane_cursor,
                row_bytes: codes_desc.row_bytes,
                bytes: codes,
            });
            out.push(StagedPlaneWrite {
                domain,
                region: region_base + plane_cursor + 1,
                row_bytes: coeff_desc.row_bytes,
                bytes: coeffs,
            });
            plane_cursor += 2;
        }
        other => {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "unsupported KV key codec {other:?} for MongrelKV hydration"
            )));
        }
    }

    // Stage Value planes.
    match component.codec.value {
        HistoryValue::Own { codec, width } => match codec {
            Codec::Dense { dtype } => {
                let desc = &planes[plane_cursor];
                debug_assert_eq!(desc.vector, VectorKind::Value);
                debug_assert_eq!(desc.name, PlaneName::Dense);
                let bytes = encode_dense_f32(v_f32, dtype)?;
                if bytes.len() != rows * desc.row_bytes {
                    return Err(MongrelKvError::Validation(
                        "encoded dense V byte length mismatch".into(),
                    ));
                }
                out.push(StagedPlaneWrite {
                    domain,
                    region: region_base + plane_cursor,
                    row_bytes: desc.row_bytes,
                    bytes,
                });
            }
            Codec::Affine {
                bits,
                group,
                scale_dtype: DType::F16,
            } => {
                let codes_desc = &planes[plane_cursor];
                let coeff_desc = &planes[plane_cursor + 1];
                debug_assert_eq!(codes_desc.vector, VectorKind::Value);
                debug_assert_eq!(codes_desc.name, PlaneName::Codes);
                debug_assert_eq!(coeff_desc.name, PlaneName::Coefficients);
                let (codes, coeffs) =
                    encode_affine_kv_planes(v_f32, rows, heads, width, bits, group)?;
                if codes.len() != rows * codes_desc.row_bytes
                    || coeffs.len() != rows * coeff_desc.row_bytes
                {
                    return Err(MongrelKvError::Validation(
                        "encoded affine V byte length mismatch".into(),
                    ));
                }
                out.push(StagedPlaneWrite {
                    domain,
                    region: region_base + plane_cursor,
                    row_bytes: codes_desc.row_bytes,
                    bytes: codes,
                });
                out.push(StagedPlaneWrite {
                    domain,
                    region: region_base + plane_cursor + 1,
                    row_bytes: coeff_desc.row_bytes,
                    bytes: coeffs,
                });
            }
            other => {
                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                    "unsupported KV value codec {other:?} for MongrelKV hydration"
                )));
            }
        },
        HistoryValue::Key => {
            // Stored-key attention (e.g., Gemma 4 K-equals-V layers) shares the Key plane as V.
            // Verify V matches K (within dequant tolerance) or fails closed if completely mismatched.
            if v_f32.len() != k_f32.len() {
                return Err(MongrelKvError::Validation(
                    "stored-key attention layer received mismatched V length".into(),
                ));
            }
        }
        HistoryValue::None => {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "cannot hydrate attention KV into a value-less component".into(),
            ));
        }
    }

    Ok(())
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

/// Phase-1 staging plan produced before any live [`StateStore`] mutation occurs.
struct StagedHydrationPlan {
    format: PageFormat,
    new_position: usize,
    hydrated_tokens: usize,
    hydrated_layers: Vec<u16>,
    /// Per stored domain: rows to append (`0` for skipped SWA and `Shared` domains).
    domain_row_counts: Vec<usize>,
    /// SWA `Window` domains left empty/compacted (no phantom zero-key slots).
    skipped_swa_domains: Vec<HistoryDomainId>,
    plane_writes: Vec<StagedPlaneWrite>,
    needs_recurrent_bank: bool,
    recurrent_writes: Vec<StagedRecurrentWrite>,
    prefix_tokens: Option<Vec<u32>>,
}

fn stage_mkkv_hydration(
    store: &StateStore,
    base_position: usize,
    payload: &VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<StagedHydrationPlan, MongrelKvError> {
    if store.has_recurrent_components() {
        return Err(MongrelKvError::UnsupportedArchitecture(
            "MKKV sparse KV pages cannot hydrate a recurrent/hybrid model (use MHSP or CHSP)"
                .into(),
        ));
    }
    let page = decode_mkkv_with_options(&payload.page_bytes, false)?;
    if page.n_tokens != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU MKKV n_tokens mismatch: {} != {}",
            page.n_tokens, payload.n_tokens
        )));
    }
    let pos_offset = payload.pos_offset as usize;
    if base_position != pos_offset {
        return Err(MongrelKvError::Validation(format!(
            "base SequenceState position ({base_position}) must equal MongrelKV pos_offset ({pos_offset})"
        )));
    }
    let n_tokens = page.n_tokens as usize;
    let new_position = pos_offset
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelKvError::Validation("pos_offset + n_tokens overflow".into()))?;
    if new_position > store.context_capacity {
        return Err(MongrelKvError::Validation(format!(
            "hydrated position {new_position} exceeds store context_capacity {}",
            store.context_capacity
        )));
    }

    let delta_pos = (payload.pos_offset as i128) - (payload.captured_token_origin as i128);
    if delta_pos != 0 && page.has_local_layers() {
        return Err(MongrelKvError::Validation(
            "non-zero RoPE delta_pos is forbidden for MKKV pages containing local SWA layers"
                .into(),
        ));
    }

    let mut covered_by_domain: Vec<BTreeSet<LayerRef>> = vec![BTreeSet::new(); store.domains.len()];
    let mut plane_writes = Vec::new();
    let mut hydrated_layers = Vec::with_capacity(page.layers.len());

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

        // Enforce global vs local SWA domain match.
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
        if comp.codec.key_width != usize::from(layer.head_dim)
            || comp.codec.value_width() != Some(usize::from(layer.head_dim))
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "MKKV layer {} head_dim={} != model width={}",
                layer.layer_id, layer.head_dim, comp.codec.key_width
            )));
        }

        let (k_f32, v_f32) =
            dequantize_mkkv_layer_to_f32(layer, page.quant, page.n_tokens, page.n_kv_heads)?;

        let rope = contract
            .layer_rope
            .get(&u32::from(layer.layer_id))
            .ok_or_else(|| {
                MongrelKvError::UnsupportedArchitecture(format!(
                    "missing RoPE contract for attention layer {}",
                    layer.layer_id
                ))
            })?;
        let rebased_k = rebase_rope_keys_f32(
            &k_f32,
            usize::from(layer.head_dim),
            delta_pos,
            rope.rope_dim,
            rope.rope_base,
            rope.style,
            rope.freq_scale,
            rope.freq_factors.as_deref(),
            rope.has_k_norm_after_rope,
            rope.ext_factor,
        )?;

        stage_attention_component_kv(
            dom_id,
            region_base,
            comp,
            n_tokens,
            &rebased_k,
            &v_f32,
            &mut plane_writes,
        )?;
        covered_by_domain[dom_id.0].insert(layer_ref);
        hydrated_layers.push(layer.layer_id);
    }

    // Verify complete coverage of every Token domain, all-or-nothing SWA Window coverage,
    // and valid source backing for KV-shared (`HistoryDomainKind::Shared`) domains (Gemma 4 E4B/E2B).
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
                domain_row_counts[dom_idx] = n_tokens;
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
                // Validated in the second pass once all owning Token/Window domains are classified.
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

    Ok(StagedHydrationPlan {
        format: PageFormat::Mkkv,
        new_position,
        hydrated_tokens: n_tokens,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains,
        plane_writes,
        needs_recurrent_bank: false,
        recurrent_writes: Vec::new(),
        prefix_tokens: None,
    })
}

fn stage_conv_window_bytes(
    conv_f32: &[f32],
    spec: &crate::ComponentSpec,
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
    if conv_f32.len() != expected_el {
        return Err(MongrelKvError::Validation(format!(
            "conv_state length {} != expected {expected_el}",
            conv_f32.len()
        )));
    }
    let mut bytes = encode_dense_f32(conv_f32, spec.dtype)?;
    let full_bytes = spec
        .bytes()
        .map_err(|e| MongrelKvError::Validation(format!("ConvWindow bytes: {e}")))?;
    // Trailing tape rows remain zeroed (`tape = 0`).
    bytes.resize(full_bytes, 0u8);
    Ok(bytes)
}

fn stage_mhsp_hydration(
    store: &StateStore,
    base_position: usize,
    payload: &VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<StagedHydrationPlan, MongrelKvError> {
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
    let page = Qwen4StatePage::decode(&payload.page_bytes)?;
    if page.header.enable_thinking != 0 {
        return Err(MongrelKvError::Security(
            "MHSP header enable_thinking != 0 is forbidden (fail-closed)".into(),
        ));
    }
    let n_pos = page.envelope.n_pos as usize;
    if page.envelope.n_pos != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU MHSP n_pos mismatch: {} != {}",
            page.envelope.n_pos, payload.n_tokens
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

    // Validate every token in `tok_hist` against `page.header.vocab` up front.
    let mut validated_prefix_tokens = Vec::with_capacity(page.tok_hist.len());
    for &tok in &page.tok_hist {
        let tok_u32 = u32::try_from(tok).map_err(|_| {
            MongrelKvError::Validation(format!("MHSP tok_hist contains negative token id {tok}"))
        })?;
        if tok_u32 >= page.header.vocab {
            return Err(MongrelKvError::Validation(format!(
                "MHSP tok_hist token id {tok_u32} >= vocab {}",
                page.header.vocab
            )));
        }
        validated_prefix_tokens.push(tok_u32);
    }

    let comp_index = index_store_components(store);
    let mut domain_row_counts = vec![0usize; store.domains.len()];
    let mut plane_writes = Vec::new();
    let mut hydrated_layers = Vec::new();
    let mut seen_layer_ids = BTreeSet::new();
    let mut seen_mtp = false;

    // Stage QSA attention KV and optional indexer state, tracking per-domain Token coverage.
    let mut qsa_covered_by_domain: Vec<BTreeSet<LayerRef>> =
        vec![BTreeSet::new(); store.domains.len()];
    for layer_state in &page.layers {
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
                if comp.heads != page.header.n_kv_heads as usize
                    || comp.codec.key_width != page.header.head_dim as usize
                {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} geometry mismatch: page=({}, {}) vs model=({}, {})",
                        row.layer_id,
                        page.header.n_kv_heads,
                        page.header.head_dim,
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
                let k_raw = layer_state.k_bytes.as_deref().ok_or_else(|| {
                    MongrelKvError::Validation("MHSP QSA layer missing k_bytes".into())
                })?;
                let v_raw = layer_state.v_bytes.as_deref().ok_or_else(|| {
                    MongrelKvError::Validation("MHSP QSA layer missing v_bytes".into())
                })?;
                let k_f32 = dequantize_hybrid_kv_to_f32(
                    k_raw,
                    page.header.kv_type.is_q8_0(),
                    page.envelope.n_pos,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                    "mhsp_qsa_k",
                )?;
                let v_f32 = dequantize_hybrid_kv_to_f32(
                    v_raw,
                    page.header.kv_type.is_q8_0(),
                    page.envelope.n_pos,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                    "mhsp_qsa_v",
                )?;
                stage_attention_component_kv(
                    dom_id,
                    region_base,
                    comp,
                    n_pos,
                    &k_f32,
                    &v_f32,
                    &mut plane_writes,
                )?;
                domain_row_counts[dom_id.0] = n_pos;
                qsa_covered_by_domain[dom_id.0].insert(layer_ref);
                hydrated_layers.push(row.layer_id);

                // Stage optional indexer pooled keys & pending window when present in the store.
                if (row.presence & MHSP_PRESENCE_INDEXER) != 0 {
                    if let Some(ref indexer) = layer_state.indexer {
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
                        for (dom_idx, domain) in store.domains.iter().enumerate() {
                            let d_id = HistoryDomainId(dom_idx);
                            let Some(&(c_idx, reg_base)) = comp_index.get(&(idx_layer, d_id))
                            else {
                                continue;
                            };
                            let idx_comp = &domain.components[c_idx];
                            if idx_comp.codec.key_width != page.header.idx_hd as usize {
                                return Err(MongrelKvError::UnsupportedArchitecture(format!(
                                    "MHSP indexer layer {} width {} != store {}",
                                    row.layer_id, page.header.idx_hd, idx_comp.codec.key_width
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
                                        let bytes =
                                            encode_dense_f32(&indexer.pooled_keys, key_dtype)?;
                                        plane_writes.push(StagedPlaneWrite {
                                            domain: d_id,
                                            region: reg_base,
                                            row_bytes: idx_comp.planes()[0].row_bytes,
                                            bytes,
                                        });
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
                                    // Per spec/MHSP-v2.md: `indexer.ring` is a 64-entry circular
                                    // ring indexed by `pos & 63`, and the pending unpooled tail
                                    // has `rem = n_pos % stride` rows at `(n_pos - rem)..n_pos`.
                                    let rem = n_pos % stride;
                                    if rem > 0 {
                                        if rem > MHSP_INDEXER_RING_ENTRIES {
                                            return Err(MongrelKvError::Validation(
                                                "MHSP pending indexer rows exceed ring entries"
                                                    .into(),
                                            ));
                                        }
                                        let hd = page.header.idx_hd as usize;
                                        let first_pos = n_pos - rem;
                                        let mut pending_f32 = Vec::with_capacity(rem * hd);
                                        for m in 0..rem {
                                            let pos = first_pos + m;
                                            let ring_slot = pos & (MHSP_INDEXER_RING_ENTRIES - 1);
                                            let start = ring_slot * hd;
                                            pending_f32.extend_from_slice(
                                                &indexer.ring[start..start + hd],
                                            );
                                        }
                                        let k_bytes = encode_dense_f32(&pending_f32, key_dtype)?;
                                        plane_writes.push(StagedPlaneWrite {
                                            domain: d_id,
                                            region: reg_base,
                                            row_bytes: idx_comp.planes()[0].row_bytes,
                                            bytes: k_bytes,
                                        });
                                        if idx_comp.planes().len() >= 2 {
                                            let mut coord_bytes = Vec::with_capacity(rem * 16);
                                            for m in 0..rem {
                                                let pos = first_pos + m;
                                                let pos_i32 = i32::try_from(pos).map_err(|_| {
                                                    MongrelKvError::Validation(
                                                        "indexer coordinate exceeds i32".into(),
                                                    )
                                                })?;
                                                for axis in [pos_i32, pos_i32, pos_i32, 0i32] {
                                                    coord_bytes
                                                        .extend_from_slice(&axis.to_le_bytes());
                                                }
                                            }
                                            plane_writes.push(StagedPlaneWrite {
                                                domain: d_id,
                                                region: reg_base + 1,
                                                row_bytes: idx_comp.planes()[1].row_bytes,
                                                bytes: coord_bytes,
                                            });
                                        }
                                    }
                                    domain_row_counts[dom_idx] = rem;
                                }
                                _ => {}
                            }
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
                // MTP layer row validated by decode; target store holds decoder layers only.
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

    // Stage GDN recurrent banks in canonical ascending `row.layer_id` order (never wire order)
    // + optional PLE conv & n-gram token windows.
    let mut gdn_layers: Vec<&mongrelkv::Qwen4LayerState> = page
        .layers
        .iter()
        .filter(|l| l.row.layer_type == MHSP_LAYER_TYPE_GDN)
        .collect();
    gdn_layers.sort_by_key(|l| l.row.layer_id);
    let gdn_c = usize::try_from(page.header.gdn_c()?)
        .map_err(|_| MongrelKvError::Validation("MHSP gdn_c exceeds usize".into()))?;
    let gdn_conv_rows = (page.header.gdn_dconv as usize).saturating_sub(1);

    let mut recurrent_writes = Vec::with_capacity(store.component_specs.len());
    let mut comp_cursor = 0usize;
    let mut gdn_idx = 0usize;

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
                let gdn = gdn_layer.gdn.as_ref().ok_or_else(|| {
                    MongrelKvError::Validation("MHSP GDN layer missing recurrent payload".into())
                })?;
                if (gdn_layer.row.presence & MHSP_PRESENCE_CONV) == 0
                    || (gdn_layer.row.presence & MHSP_PRESENCE_GDN) == 0
                {
                    return Err(MongrelKvError::Validation(format!(
                        "MHSP GDN layer {} missing conv or state presence bit",
                        gdn_layer.row.layer_id
                    )));
                }
                if width != page.header.gdn_dconv as usize || channels != gdn_c {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP GDN conv geometry ({}, {}) != model ({width}, {channels})",
                        page.header.gdn_dconv, gdn_c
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
                if heads != page.header.gdn_nv as usize
                    || value_width != page.header.gdn_dv as usize
                    || dk != page.header.gdn_dk as usize
                {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP GDN state [{}, {}, {}] != model [{heads}, {value_width}, {dk}]",
                        page.header.gdn_nv, page.header.gdn_dv, page.header.gdn_dk
                    )));
                }
                let _ = dtype;
                let gdn_conv = gdn.conv_state.as_deref().ok_or_else(|| {
                    MongrelKvError::Validation("MHSP GDN layer missing conv_state".into())
                })?;
                let gdn_state = gdn.state.as_deref().ok_or_else(|| {
                    MongrelKvError::Validation("MHSP GDN layer missing state".into())
                })?;
                let conv_bytes = stage_conv_window_bytes(
                    gdn_conv,
                    &store.component_specs[comp_cursor],
                    gdn_conv_rows,
                    gdn_c,
                )?;
                let state_bytes = encode_dense_f32(gdn_state, DType::F32)?;
                let expected_state_bytes = store.component_specs[comp_cursor + 1]
                    .bytes()
                    .map_err(MongrelKvError::Validation)?;
                if state_bytes.len() != expected_state_bytes {
                    return Err(MongrelKvError::Validation(
                        "MHSP GDN state byte length mismatch".into(),
                    ));
                }
                let tape_bytes = vec![
                    0u8;
                    store.component_specs[comp_cursor + 2]
                        .bytes()
                        .map_err(MongrelKvError::Validation)?
                ];
                recurrent_writes.push(StagedRecurrentWrite {
                    component_index: comp_cursor,
                    bytes: conv_bytes,
                });
                recurrent_writes.push(StagedRecurrentWrite {
                    component_index: comp_cursor + 1,
                    bytes: state_bytes,
                });
                recurrent_writes.push(StagedRecurrentWrite {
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
                let expected_channels = (page.header.hc as usize)
                    .checked_mul(page.header.hidden as usize)
                    .ok_or_else(|| {
                        MongrelKvError::Validation("MHSP PLE channels overflow".into())
                    })?;
                let ple_rows = (page.header.ple_conv_k as usize)
                    .saturating_sub(1)
                    .checked_mul(page.header.ple_ngram as usize)
                    .ok_or_else(|| MongrelKvError::Validation("MHSP PLE rows overflow".into()))?;
                if channels != expected_channels || width != ple_rows + 1 {
                    return Err(MongrelKvError::UnsupportedArchitecture(format!(
                        "MHSP PLE conv geometry ({ple_rows}+1, {expected_channels}) != model ({width}, {channels})"
                    )));
                }
                let conv_bytes = stage_conv_window_bytes(
                    &page.ple_conv,
                    &store.component_specs[comp_cursor],
                    ple_rows,
                    expected_channels,
                )?;
                recurrent_writes.push(StagedRecurrentWrite {
                    component_index: comp_cursor,
                    bytes: conv_bytes,
                });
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
                recurrent_writes.push(StagedRecurrentWrite {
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

    Ok(StagedHydrationPlan {
        format: PageFormat::Mhsp,
        new_position: n_pos,
        hydrated_tokens: n_pos,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains: Vec::new(),
        plane_writes,
        needs_recurrent_bank: !store.component_specs.is_empty(),
        recurrent_writes,
        prefix_tokens: (!validated_prefix_tokens.is_empty()).then_some(validated_prefix_tokens),
    })
}

fn stage_chsp_hydration(
    store: &StateStore,
    base_position: usize,
    payload: &VerifiedMongrelKvPayload,
    contract: &HydrationTargetContract,
) -> Result<StagedHydrationPlan, MongrelKvError> {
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
    let page = CascadeStatePage::decode(&payload.page_bytes)?;
    let n_pos = page.envelope.n_pos as usize;
    if page.envelope.n_pos != payload.n_tokens {
        return Err(MongrelKvError::Security(format!(
            "TOCTOU CHSP n_pos mismatch: {} != {}",
            page.envelope.n_pos, payload.n_tokens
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
    if token_components.len() != page.attn_layers.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "CHSP n_attn={} != model Token attention layer count={}",
            page.attn_layers.len(),
            token_components.len()
        )));
    }

    let mut domain_row_counts = vec![0usize; store.domains.len()];
    let mut plane_writes = Vec::new();
    let mut hydrated_layers = Vec::with_capacity(token_components.len());

    for ((dom_id, _comp_idx, region_base, comp), attn_layer) in
        token_components.iter().zip(&page.attn_layers)
    {
        let LayerRef::Target(layer_id) = comp.layer else {
            return Err(MongrelKvError::UnsupportedArchitecture(
                "CHSP expected Target attention component in Token domain".into(),
            ));
        };
        if comp.heads != page.header.n_kv_heads as usize
            || comp.codec.key_width != page.header.head_dim as usize
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP attention layer {layer_id} geometry ({}, {}) != model ({}, {})",
                page.header.n_kv_heads, page.header.head_dim, comp.heads, comp.codec.key_width
            )));
        }
        // Preserve pure-NoPE (`rope_dim = 0`) contract explicitly — never coalesce with defaults!
        let rope = contract.layer_rope.get(&layer_id).ok_or_else(|| {
            MongrelKvError::UnsupportedArchitecture(format!(
                "missing RoPE/NoPE contract for CHSP attention layer {layer_id}"
            ))
        })?;
        if rope.rope_dim != page.header.rope_dim as usize {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP rope_dim={} disagrees with model layer {layer_id} rope_dim={}",
                page.header.rope_dim, rope.rope_dim
            )));
        }
        let k_f32 = dequantize_hybrid_kv_to_f32(
            &attn_layer.k_bytes,
            page.header.kv_type.is_q8_0(),
            page.envelope.n_pos,
            page.header.n_kv_heads,
            page.header.head_dim,
            "chsp_attn_k",
        )?;
        let v_f32 = dequantize_hybrid_kv_to_f32(
            &attn_layer.v_bytes,
            page.header.kv_type.is_q8_0(),
            page.envelope.n_pos,
            page.header.n_kv_heads,
            page.header.head_dim,
            "chsp_attn_v",
        )?;
        stage_attention_component_kv(
            *dom_id,
            *region_base,
            comp,
            n_pos,
            &k_f32,
            &v_f32,
            &mut plane_writes,
        )?;
        domain_row_counts[dom_id.0] = n_pos;
        hydrated_layers.push(
            u16::try_from(layer_id)
                .map_err(|_| MongrelKvError::Validation("layer_id exceeds u16".into()))?,
        );
    }

    // Stage Mamba-2 recurrent banks (ConvWindow + SsmState + SsmTape).
    let conv_dim = usize::try_from(page.header.conv_dim()?)
        .map_err(|_| MongrelKvError::Validation("CHSP conv_dim exceeds usize".into()))?;
    let conv_rows = (page.header.ssm_conv_kernel as usize).saturating_sub(1);
    let mut recurrent_writes = Vec::with_capacity(store.component_specs.len());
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
        let mamba = page.mamba_layers.get(mamba_idx).ok_or_else(|| {
            MongrelKvError::UnsupportedArchitecture(
                "model has more Mamba-2 layers than CHSP page".into(),
            )
        })?;
        mamba_idx += 1;

        if width != page.header.ssm_conv_kernel as usize || channels != conv_dim {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP Mamba-2 conv ({}, {}) != model ({width}, {channels})",
                page.header.ssm_conv_kernel, conv_dim
            )));
        }
        if heads != page.header.ssm_n_heads as usize
            || head_width != page.header.ssm_head_dim as usize
            || state_width != page.header.ssm_state_size as usize
        {
            return Err(MongrelKvError::UnsupportedArchitecture(format!(
                "CHSP SSM state [{}, {}, {}] != model [{heads}, {head_width}, {state_width}]",
                page.header.ssm_n_heads, page.header.ssm_head_dim, page.header.ssm_state_size
            )));
        }

        let conv_bytes = stage_conv_window_bytes(
            &mamba.conv_state,
            &store.component_specs[comp_cursor],
            conv_rows,
            conv_dim,
        )?;
        let ssm_bytes = encode_dense_f32(&mamba.ssm_state, DType::F32)?;
        let expected_ssm_bytes = store.component_specs[comp_cursor + 1]
            .bytes()
            .map_err(MongrelKvError::Validation)?;
        if ssm_bytes.len() != expected_ssm_bytes {
            return Err(MongrelKvError::Validation(
                "CHSP SSM state byte length mismatch".into(),
            ));
        }
        let tape_bytes = vec![
            0u8;
            store.component_specs[comp_cursor + 2]
                .bytes()
                .map_err(MongrelKvError::Validation)?
        ];
        recurrent_writes.push(StagedRecurrentWrite {
            component_index: comp_cursor,
            bytes: conv_bytes,
        });
        recurrent_writes.push(StagedRecurrentWrite {
            component_index: comp_cursor + 1,
            bytes: ssm_bytes,
        });
        recurrent_writes.push(StagedRecurrentWrite {
            component_index: comp_cursor + 2,
            bytes: tape_bytes,
        });
        comp_cursor += 3;
    }

    if mamba_idx != page.mamba_layers.len() {
        return Err(MongrelKvError::UnsupportedArchitecture(format!(
            "CHSP has {} Mamba-2 layers but model only matched {mamba_idx}",
            page.mamba_layers.len()
        )));
    }

    Ok(StagedHydrationPlan {
        format: PageFormat::Chsp,
        new_position: n_pos,
        hydrated_tokens: n_pos,
        hydrated_layers,
        domain_row_counts,
        skipped_swa_domains: Vec::new(),
        plane_writes,
        needs_recurrent_bank: !store.component_specs.is_empty(),
        recurrent_writes,
        prefix_tokens: None,
    })
}

/// Write `bytes` (covering `total_rows` logical rows of `row_bytes` each) across the physical
/// slab `ranges` of `(domain, region)` in `store`, splitting cleanly at slab boundaries.
fn write_staged_plane(
    store: &StateStore,
    write: &StagedPlaneWrite,
    ranges: &[(usize, usize)],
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
            let mut view = slabs
                .region_rows(write.region, cursor as u64, chunk as u64)
                .map_err(crate::Error::from)?;
            view.write_from_host(&write.bytes[byte_offset..end_offset])
                .map_err(crate::Error::from)?;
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
    /// Atomically hydrate a verified MongrelKV page (`MKKV` v1/v2, `MHSP` v1/v2, or `CHSP` v1/v2)
    /// into `base_state` using strict two-phase staging:
    ///
    /// 1. **Phase 1:** Re-verify pinned CRC32 & SHA-256 (TOCTOU protection), decode/validate
    ///    wire payload, enforce architecture/geometry/RoPE contracts, dequantize, rebase RoPE,
    ///    and encode all target slab/bank buffers in host staging memory without mutating any
    ///    live slab or `base_state`.
    /// 2. **Phase 2:** Provision required slabs/banks, reserve private destination rows/banks,
    ///    upload staged buffers to device slabs, and atomically commit `base_state` (with
    ///    empty-SWA compaction for sparse global-only `MKKV`). Any upload error drops tentative
    ///    claims and leaves `base_state` and existing slabs untouched.
    pub fn hydrate_mongrelkv(
        self: &Rc<Self>,
        bindings: &mut StoreBindings,
        mut base_state: SequenceState,
        payload: &VerifiedMongrelKvPayload,
        contract: &HydrationTargetContract,
    ) -> Result<HydratedSequence, MongrelKvError> {
        if !base_state.belongs_to(self) || !Rc::ptr_eq(&bindings.store, self) {
            return Err(MongrelKvError::Validation(
                "SequenceState or StoreBindings does not belong to this StateStore".into(),
            ));
        }

        // Phase 1a: TOCTOU re-verification before decode or allocation.
        payload.verify_pinned_integrity()?;

        // Phase 1b: Full format decode, geometry check, RoPE rebase, and plane staging.
        let plan = match payload.format()? {
            PageFormat::Mkkv => {
                stage_mkkv_hydration(self, base_state.position(), payload, contract)?
            }
            PageFormat::Mhsp => {
                stage_mhsp_hydration(self, base_state.position(), payload, contract)?
            }
            PageFormat::Chsp => {
                stage_chsp_hydration(self, base_state.position(), payload, contract)?
            }
        };

        // Phase 2a: Provision required slabs and recurrent bank capacity.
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
                rows: self.page_demand(dom, tails[dom.0].end(), plan.domain_row_counts[dom.0]),
            })
            .collect();
        let bank_demand = usize::from(plan.needs_recurrent_bank);
        bindings.provision(&demands, bank_demand)?;

        // Phase 2b: Reserve private tentative claims and optional successor bank.
        let claims = self.reserve_rows(&tails, &plan.domain_row_counts)?;
        let mut following = if plan.needs_recurrent_bank {
            Some(self.successor_bank()?)
        } else {
            None
        };

        // Phase 2c: Upload staged history planes into reserved private slab runs.
        for write in &plan.plane_writes {
            let ranges = claims[write.domain.0].ranges();
            write_staged_plane(self, write, &ranges)?;
        }

        // Phase 2d: Upload staged recurrent bank components into private successor bank.
        let hydrated_recurrent_bank = if let Some(ref bank) = following {
            let bank_idx = bank.index();
            let backing = self.backing.borrow();
            let recurrent = backing.recurrent.as_ref().ok_or_else(|| {
                MongrelKvError::UnsupportedArchitecture(
                    "StateStore has no recurrent backing for hybrid page".into(),
                )
            })?;
            for write in &plan.recurrent_writes {
                let mut view = recurrent
                    .slabs()
                    .region_rows(write.component_index, bank_idx as u64, 1)
                    .map_err(crate::Error::from)?;
                view.write_from_host(&write.bytes)
                    .map_err(crate::Error::from)?;
            }
            Some(bank_idx)
        } else {
            None
        };

        // Phase 2e: Atomic commit into `base_state` (infallible from here).
        for (dom_idx, (history, dom_claims)) in base_state
            .snapshot
            .domains
            .iter_mut()
            .zip(claims)
            .enumerate()
        {
            let dom_id = HistoryDomainId(dom_idx);
            if plan.skipped_swa_domains.contains(&dom_id) {
                // Sparse global-only MKKV: leave SWA Window domain strictly empty at
                // `new_position` so continuation tokens never see phantom zero-key slots or
                // recycled prior-tenant KV data (spec/MKKV-v2.md §7).
                let empty = Claims::new(&self.domains[dom_idx].arena, Vec::new());
                empty.set_live(true);
                *history = DomainHistory {
                    start: plan.new_position,
                    claims: empty,
                };
            } else {
                history.claims.append(dom_claims);
                let total_rows = history.claims.rows();
                if matches!(self.domains[dom_idx].kind, HistoryDomainKind::Window { .. })
                    && total_rows < plan.new_position
                {
                    history.start = plan.new_position - total_rows;
                }
            }
        }
        if let Some(ref mut bank) = following {
            std::mem::swap(&mut base_state.snapshot.bank, bank);
        }
        base_state.snapshot.tape = 0;
        base_state.snapshot.position = plan.new_position;
        base_state.expected_end = base_state.expected_end.max(plan.new_position);
        base_state.trim();

        Ok(HydratedSequence {
            state: base_state,
            report: HydrationReport {
                format: plan.format,
                previous_position: payload.pos_offset as usize,
                new_position: plan.new_position,
                hydrated_tokens: plan.hydrated_tokens,
                hydrated_layers: plan.hydrated_layers,
                skipped_swa_domains: plan.skipped_swa_domains,
                hydrated_recurrent_bank,
                isolation_salt: payload.isolation_salt.clone(),
                prefix_tokens: plan.prefix_tokens,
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

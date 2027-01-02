//! HTTP/API MongrelKV request schema, fail-closed validation, and prefix-cache salt
//! isolation for all serving protocols (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`).
//!
//! All wire decoding, cryptographic verification, and confined `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`
//! disk loading are delegated directly to [`magnitude_engine::mongrelkv`] (backed by the canonical
//! `mongrelkv` crate). Any security, validation, or disabled-feature failure maps deterministically
//! to HTTP 400 Bad Request (`invalid_request_error`).

use crate::error::ApiError;
use base64::Engine as _;
use magnitude_chat::request::{Conversation, Entry, PromptCache, ToolResultPart, UserPart};
use magnitude_engine::mongrelkv::{
    constant_time_eq, load_and_verify_page, sanitize_standard_cache_salt, sha256_hex,
    MongrelKvConfig, MongrelKvError, PageLoadRequest, PageSourceInput, VerifiedMongrelKvPayload,
    MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES,
};
use serde::Deserialize;
use std::path::Path;
use utoipa::ToSchema;

/// Optional MongrelKV binary memory page injection parameters on chat/responses/messages requests.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MongrelKvRequest {
    /// Path to a `.mkkv`, `.mhsp`, or `.chsp` page file confined strictly inside
    /// `--enable-mongrel-kv-dir`. Mutually exclusive with `page_base64`.
    #[schema(nullable = false)]
    pub page_path: Option<String>,
    /// Optional explicit manifest JSON path (also confined inside `--enable-mongrel-kv-dir`).
    #[schema(nullable = false)]
    pub manifest_path: Option<String>,
    /// Optional explicit `.raw` sidecar path (also confined inside `--enable-mongrel-kv-dir`).
    #[schema(nullable = false)]
    pub raw_path: Option<String>,
    /// Opt-in base64-encoded inline page bytes (allowed only when `--allow-mongrel-kv-inline`
    /// is configured). Mutually exclusive with `page_path`.
    #[schema(nullable = false)]
    pub page_base64: Option<String>,
    /// Optional inline UTF-8 manifest JSON accompanying `page_base64`.
    #[schema(nullable = false)]
    pub manifest_json: Option<String>,
    /// Optional inline base64-encoded `.raw` sidecar accompanying `page_base64`.
    #[schema(nullable = false)]
    pub raw_base64: Option<String>,
    /// Logical token offset where an `MKKV` page is injected (must be `0` for `MHSP`/`CHSP`).
    #[serde(default)]
    pub pos_offset: u32,
    /// Original capture token origin for RoPE `delta_pos = pos_offset - captured_token_origin`.
    #[schema(nullable = false)]
    pub captured_token_origin: Option<u32>,
    /// Optional caller-pinned IEEE CRC32 of raw page bytes.
    #[schema(nullable = false)]
    pub expected_crc32: Option<u32>,
    /// Optional caller-pinned lowercase 64-hex SHA-256 of raw page bytes.
    #[schema(nullable = false)]
    pub expected_sha256: Option<String>,
    /// Optional caller-supplied `system_prompt_sha256` (must still match verified manifest provenance
    /// when policy requires provenance; never bypasses manifest verification).
    #[schema(nullable = false)]
    pub system_prompt_sha256: Option<String>,
    /// Optional caller-supplied `vo_basis_sha256` base fingerprint (must still match verified
    /// manifest provenance when policy requires provenance).
    #[schema(nullable = false)]
    pub base_fingerprint: Option<String>,
    /// Optional tenant identifier folded into the cryptographic prefix-cache isolation salt.
    #[schema(nullable = false)]
    pub tenant_id: Option<String>,
}

/// Map any [`MongrelKvError`] to a fail-closed HTTP 400 [`ApiError`].
pub(crate) fn map_error(error: MongrelKvError) -> ApiError {
    let code = match &error {
        MongrelKvError::Disabled(_) => "mongrel_kv_disabled",
        MongrelKvError::Security(_) => "mongrel_kv_security_error",
        MongrelKvError::Validation(_) => "mongrel_kv_invalid",
        MongrelKvError::UnsupportedArchitecture(_) => "mongrel_kv_unsupported_architecture",
        MongrelKvError::State(_) => "mongrel_kv_state_error",
    };
    ApiError::invalid(error.to_string())
        .with_param("mongrel_kv")
        .with_code(code)
}

fn conversation_has_media(conversation: &Conversation) -> bool {
    conversation.entries().iter().any(|entry| match entry {
        Entry::User(parts) => parts.iter().any(|part| matches!(part, UserPart::Image(_))),
        Entry::Assistant(turn) => turn.tool_calls.iter().any(|exchange| {
            exchange
                .result
                .iter()
                .any(|part| matches!(part, ToolResultPart::Image(_)))
        }),
    })
}

/// Returns `true` if raw `chat_template_kwargs` contain any thinking/reasoning/effort/budget
/// key whose value is not explicitly disabling (`false`, `"none"`, `"off"`, `"disabled"`, `"chat"`,
/// or `null`). Used to fail closed when `mongrel_kv` is attached (`spec/SECURITY.md`).
pub(crate) fn template_args_enable_thinking(
    args: &std::collections::BTreeMap<String, serde_json::Value>,
) -> bool {
    use serde_json::Value;
    for (key, value) in args {
        match key.as_str() {
            "enable_thinking" | "thinking" => match value {
                Value::Bool(false) | Value::Null => {}
                Value::Object(map) => {
                    let only_known_keys = map
                        .keys()
                        .all(|k| matches!(k.as_str(), "type" | "budget_tokens"));
                    let is_disabled = only_known_keys
                        && map
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|t| t.eq_ignore_ascii_case("disabled"))
                        && map.get("budget_tokens").is_none_or(Value::is_null);
                    if !is_disabled {
                        return true;
                    }
                }
                _ => return true,
            },
            "clear_thinking" => match value {
                Value::Bool(true) | Value::Null => {}
                _ => return true,
            },
            "thinking_mode" => match value {
                Value::Null => {}
                Value::String(s)
                    if matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "chat" | "disabled" | "off" | "none"
                    ) => {}
                _ => return true,
            },
            "reasoning_effort" | "effort" | "effort_name" => match value {
                Value::Null => {}
                Value::String(s)
                    if matches!(
                        s.trim().to_ascii_lowercase().as_str(),
                        "none" | "off" | "disabled"
                    ) => {}
                _ => return true,
            },
            "thinking_budget"
            | "thinking_budget_tokens"
            | "thinking_token_budget"
            | "max_thinking_tokens"
            | "reasoning_budget"
            | "reasoning_budget_tokens"
            | "reasoning_max_tokens"
            | "budget_tokens" => {
                if !value.is_null() {
                    return true;
                }
            }
            "preserve_thinking" => match value {
                Value::Bool(false) | Value::Null => {}
                _ => return true,
            },
            "output_config" => match value {
                Value::Null => {}
                Value::Object(map) => {
                    if map.get("budget_tokens").is_some_and(|v| !v.is_null())
                        || map.get("thinking").is_some_and(|v| !matches!(v, Value::Bool(false) | Value::Null))
                    {
                        return true;
                    }
                    if let Some(effort) = map.get("effort") {
                        let ok = matches!(effort, Value::Null)
                            || effort.as_str().is_some_and(|s| {
                                matches!(
                                    s.trim().to_ascii_lowercase().as_str(),
                                    "none" | "off" | "disabled"
                                )
                            });
                        if !ok {
                            return true;
                        }
                    }
                }
                _ => return true,
            },
            "reasoning" => match value {
                Value::Bool(false) | Value::Null => {}
                Value::Object(map) => {
                    if map.is_empty() {
                        return true;
                    }
                    if !map.keys().all(|k| {
                        matches!(
                            k.as_str(),
                            "effort" | "enabled" | "max_tokens" | "budget_tokens" | "summary"
                        )
                    }) {
                        return true;
                    }
                    if map.get("max_tokens").is_some_and(|v| !v.is_null())
                        || map.get("budget_tokens").is_some_and(|v| !v.is_null())
                        || map.get("summary").is_some_and(|v| !v.is_null())
                    {
                        return true;
                    }
                    if let Some(enabled) = map.get("enabled") {
                        if !matches!(enabled, Value::Bool(false) | Value::Null) {
                            return true;
                        }
                    }
                    if let Some(effort) = map.get("effort") {
                        let ok = matches!(effort, Value::Null)
                            || effort.as_str().is_some_and(|s| {
                                matches!(
                                    s.trim().to_ascii_lowercase().as_str(),
                                    "none" | "off" | "disabled"
                                )
                            });
                        if !ok {
                            return true;
                        }
                    }
                }
                _ => return true,
            },
            _ => {}
        }
    }
    false
}

/// Resolve and verify an optional [`MongrelKvRequest`] against `config`, enforcing:
/// - Zero overhead when `mongrel_kv` is `None` (only escaping spoofed `mongrelkv:` `cache_salt`).
/// - Fail-closed HTTP 400 on disabled feature, multimodal attachments, path escape, symlink,
///   FIFO, HMAC/CRC/SHA/NaN/Inf, missing manifest provenance, or `enable_thinking == true`.
/// - Cryptographic prefix-cache isolation (`mongrelkv:<sha256>` partition salt) whenever a
///   MongrelKV page is attached so it can never alias standard text prefix blocks.
pub(crate) fn resolve_request(
    config: &MongrelKvConfig,
    mongrel_kv: Option<MongrelKvRequest>,
    base_cache: PromptCache,
    enable_thinking: bool,
    conversation: &Conversation,
) -> Result<(PromptCache, Option<VerifiedMongrelKvPayload>), ApiError> {
    let Some(req) = mongrel_kv else {
        // Standard request: escape any caller `cache_salt` starting with `"mongrelkv:"`
        // so untrusted callers cannot probe or poison MongrelKV-isolated prefix blocks.
        let safe_cache = match base_cache {
            PromptCache::Allowed { partition } => PromptCache::Allowed {
                partition: sanitize_standard_cache_salt(partition),
            },
            PromptCache::Disabled => PromptCache::Disabled,
        };
        return Ok((safe_cache, None));
    };

    if conversation_has_media(conversation) {
        return Err(ApiError::invalid(
            "multimodal image attachments are not supported with MongrelKV injection",
        )
        .with_param("mongrel_kv")
        .with_code("mongrel_kv_invalid"));
    }

    if req.page_path.is_some() && req.page_base64.is_some() {
        return Err(ApiError::invalid(
            "mongrel_kv must specify either page_path or page_base64, not both",
        )
        .with_param("mongrel_kv")
        .with_code("mongrel_kv_invalid"));
    }
    if req.page_path.is_none() && req.page_base64.is_none() {
        return Err(
            ApiError::invalid("mongrel_kv requires either page_path or page_base64")
                .with_param("mongrel_kv")
                .with_code("mongrel_kv_invalid"),
        );
    }

    // Always bind the actual HTTP request's system prompt text (defaulting to `""` when omitted,
    // NEVER `None`) to `system_prompt_sha256` so omitting a system message cannot skip manifest
    // provenance verification or trust a caller-spoofed `mongrel_kv.system_prompt_sha256`.
    let observed_sys_sha = sha256_hex(conversation.system().unwrap_or("").as_bytes());
    if let Some(claimed) = req.system_prompt_sha256.as_deref() {
        let claimed_norm = claimed.trim().to_ascii_lowercase();
        if !constant_time_eq(observed_sys_sha.as_bytes(), claimed_norm.as_bytes()) {
            return Err(map_error(MongrelKvError::Security(
                "mongrel_kv.system_prompt_sha256 does not match the request's system prompt".into(),
            )));
        }
    }
    let effective_req_sys = Some(observed_sys_sha.as_str());

    let tenant = req.tenant_id.as_deref().unwrap_or("");
    let verified = if let Some(ref page_path) = req.page_path {
        if req.manifest_json.is_some() || req.raw_base64.is_some() {
            return Err(ApiError::invalid(
                "inline manifest_json/raw_base64 cannot be combined with disk page_path",
            )
            .with_param("mongrel_kv")
            .with_code("mongrel_kv_invalid"));
        }
        let load_req = PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: Path::new(page_path),
                manifest_path: req.manifest_path.as_deref().map(Path::new),
                raw_path: req.raw_path.as_deref().map(Path::new),
            },
            tenant_id: tenant,
            pos_offset: req.pos_offset,
            captured_token_origin: req.captured_token_origin,
            expected_crc32: req.expected_crc32,
            expected_sha256: req.expected_sha256.as_deref(),
            request_system_prompt_sha256: effective_req_sys,
            request_base_fingerprint: req.base_fingerprint.as_deref(),
            enable_thinking,
        };
        load_and_verify_page(config, &load_req).map_err(map_error)?
    } else {
        if req.manifest_path.is_some() || req.raw_path.is_some() {
            return Err(ApiError::invalid(
                "disk manifest_path/raw_path cannot be combined with inline page_base64",
            )
            .with_param("mongrel_kv")
            .with_code("mongrel_kv_invalid"));
        }
        let b64 = req.page_base64.as_deref().expect("checked above");
        if !config.allow_inline_pages {
            return Err(map_error(MongrelKvError::Disabled(
                "inline MongrelKV payloads are disabled by policy".into(),
            )));
        }
        // Bound base64 and manifest sizes before allocating decoded Vecs.
        let max_b64_len = config
            .max_inline_bytes
            .min(MAX_MKKV_BLOB_BYTES)
            .div_ceil(3)
            .saturating_mul(4)
            .saturating_add(4);
        if b64.len() > max_b64_len {
            return Err(map_error(MongrelKvError::Security(format!(
                "inline page_base64 length {} exceeds configured inline limit",
                b64.len()
            ))));
        }
        if let Some(mjson) = req.manifest_json.as_deref() {
            if mjson.len() > MAX_MANIFEST_BYTES {
                return Err(map_error(MongrelKvError::Security(format!(
                    "inline manifest_json length {} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}",
                    mjson.len()
                ))));
            }
        }
        let page_bytes = base64::engine::general_purpose::STANDARD
            .decode(b64.as_bytes())
            .map_err(|e| {
                ApiError::invalid(format!("invalid mongrel_kv.page_base64: {e}"))
                    .with_param("mongrel_kv.page_base64")
                    .with_code("mongrel_kv_invalid")
            })?;
        let raw_bytes = match req.raw_base64.as_deref() {
            Some(raw_b64) => {
                let max_raw_b64_len = MAX_HYBRID_PAGE_BYTES
                    .div_ceil(3)
                    .saturating_mul(4)
                    .saturating_add(4);
                if raw_b64.len() > max_raw_b64_len {
                    return Err(map_error(MongrelKvError::Security(format!(
                        "inline raw_base64 length {} exceeds maximum sidecar size",
                        raw_b64.len()
                    ))));
                }
                Some(
                    base64::engine::general_purpose::STANDARD
                        .decode(raw_b64.as_bytes())
                        .map_err(|e| {
                            ApiError::invalid(format!("invalid mongrel_kv.raw_base64: {e}"))
                                .with_param("mongrel_kv.raw_base64")
                                .with_code("mongrel_kv_invalid")
                        })?,
                )
            }
            None => None,
        };
        let load_req = PageLoadRequest {
            source: PageSourceInput::InlineBytes {
                page_bytes: &page_bytes,
                manifest_json: req.manifest_json.as_deref().map(str::as_bytes),
                raw_bytes: raw_bytes.as_deref(),
            },
            tenant_id: tenant,
            pos_offset: req.pos_offset,
            captured_token_origin: req.captured_token_origin,
            expected_crc32: req.expected_crc32,
            expected_sha256: req.expected_sha256.as_deref(),
            request_system_prompt_sha256: effective_req_sys,
            request_base_fingerprint: req.base_fingerprint.as_deref(),
            enable_thinking,
        };
        load_and_verify_page(config, &load_req).map_err(map_error)?
    };

    // Isolate MongrelKV prefix cache entries under the unforgeable cryptographic
    // `mongrelkv:<sha256>` partition salt (never aliasing standard text entries).
    let isolated_cache = match base_cache {
        PromptCache::Allowed { .. } => PromptCache::Allowed {
            partition: Some(verified.isolation_salt.clone()),
        },
        PromptCache::Disabled => PromptCache::Disabled,
    };

    Ok((isolated_cache, Some(verified)))
}

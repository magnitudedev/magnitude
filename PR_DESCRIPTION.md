# Add MongrelKV (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2) Binary Memory Page Support

## Summary

Adds fail-closed, zero-copy-wire **MongrelKV** binary memory page hydration and tiering export support across the full Magnitude inference stack (`magnitude-state`, `magnitude-executor`, `magnitude-generation`, `magnitude-chat`, `magnitude-scheduler`, `magnitude-engine`, `magnitude-serving`, `magnitude-service-api`, `magnitude-engine-cli`, `magnitude-service-server`, and `magnitude-source-identity`).

All binary wire parsing, quantization/dequantization, FP64 RoPE rebasing, CRC32/SHA-256/RFC-2104 HMAC-SHA256 verification, closed-schema JSON manifest parsing, and single-pinned-`dirfd` POSIX `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` bundle confinement (`mongrelkv::read_confined_page_bundle`) are consumed directly from the canonical **`mongrelkv`** Rust crate (zero duplicated wire codec code).

## Formats & Architecture Mapping

- **`MKKV` v1/v2 (Sparse Global-Only Attention KV):**
  - Supports `BF16`, `Int8Group32`, `Int4Group32`, and v2 per-layer mixed quantization (`l23q8_restq4`), covering both `fa_5_11_17_23` and `fa_plus_22` scopes.
  - Hydrates global `Token` history domains into both `Dense` (`F32`/`BF16`/`F16`) and Magnitude's native `AffineK8V4` (`K8`/`V4`, `group=32`, FP16 `(scale, zero)`) slabs, and validates `HistoryDomainKind::Shared { source }` domains (Gemma 4 shared-KV layers) while keeping shared logical rows at `0`.
  - **Empty-SWA Compaction Semantics:** Unpopulated SWA `Window` domains advance `start = new_position` with empty `claims` so continuation tokens incur zero phantom zero-key softmax dilution and zero cross-tenant residue, while interior fork requests safely refuse.
  - **Hydrated Prefix Shift Decoupling:** `Generation::resume_hydrated(hydrated_end, hydrated_shift)` and `ExecutorDomain::open_state_with_mongrelkv` decouple hydrated prefix length from the user's continuation prompt length (`hydrated_shift`), running continuation suffix tokens at logical positions `[hydrated_end, hydrated_end + suffix_len)` with zero dropped user tokens and zero placeholder tokens (even when `n_tokens >= prompt_len`).
  - **FP64 RoPE Position Rebasing:** Computes signed `delta_pos = pos_offset - captured_token_origin` (`Gemma4Proportional`, `NeoX`, `Norm`) and fails closed on non-zero `delta_pos` with local SWA layers, post-RoPE K-norm, or YaRN (`ext_factor != 0`).
  - **Tiering Export (`StateStore::export_mkkv_page`):** Supports GPU/RAM/SSD `MKKV` v1/v2 round-trip export from live `StateStore` slabs.
- **`MHSP` v1/v2 (Hybrid Qwen4 GDN + QSA + Indexer + PLE):**
  - Hydrates QSA `Token` KV (`F16`/`Q8_0`), pooled/window `IndexKeys` (including exact circular 64-entry `indexer.ring` tail extraction `((n_pos - rem + m) & 63)` in the component's actual `Codec::Dense { dtype }`), GDN `ConvWindow` + FP32 `DeltaState` (`[NV, DV, DK]`) + zeroed `DeltaTape` (sorted by ascending `row.layer_id`, rejecting duplicate `layer_id`), and PLE `ple_conv` + `tok_hist` U32 window (validating every token `< page.header.vocab`); enforces `pos_offset == 0` and `captured_token_origin == 0`.
  - Fails closed with `MongrelKvError::UnsupportedArchitecture` on non-Qwen4 stores.
- **`CHSP` v1/v2 (Hybrid Cascade 3 / Nemotron-H Mamba-2 + Pure-NoPE Attention):**
  - Explicitly preserves `rope_dim = 0` pure-NoPE semantics, hydrates `Token` KV and Mamba-2 `ConvWindow` + FP32 `SsmState` + zeroed `SsmTape`; enforces `pos_offset == 0` and `captured_token_origin == 0`.
  - Fails closed with `MongrelKvError::UnsupportedArchitecture` on non-Mamba-2 stores or `rope_dim` mismatch.

## Security & Isolation (`spec/SECURITY.md`)

- **Disabled by Default / Zero Standard Overhead:** Both `magnitude-engine-cli` and `magnitude-service-server` start with `MongrelKvConfig::disabled()` and enforce `validate_startup_policy()` (rejecting orphan `--mongrel-kv-*` flags when disabled, and rejecting specifying both `--mongrel-kv-hmac-key` and `--mongrel-kv-hmac-key-file`). Standard requests without `mongrel_kv` take an O(1) fast path (only escaping spoofed `mongrelkv:` `cache_salt` values).
- **Opt-In Allowlist & Single-Pinned-`dirfd` Confinement:** Disk pages require explicit `--enable-mongrel-kv-dir` (repeatable). Untrusted paths are loaded via `mongrelkv::read_confined_page_bundle` (single pinned parent `dirfd` with `O_NOFOLLOW | O_DIRECTORY | O_NONBLOCK | O_CLOEXEC`, `fstat(S_ISREG)`, bounded streaming reads) rejecting `..`, escapes, symlinks (leaf, intermediate, directory, and sidecar), and FIFOs. `--mongrel-kv-hmac-key-file` is opened with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `S_ISREG`, bounded 64 KiB read, and strict `0600` (`mode & 0o077 == 0`) permission check (`libc` scoped to `[target.'cfg(unix)'.dependencies]`).
- **Closed-Schema Provenance & HMAC Binding:** Uses `mongrelkv::parse_manifest_json` (rejects duplicate JSON keys and unknown fields), enforces RFC 2104 HMAC-SHA256, `.raw` `content_hash` + combined checksum binding, mandatory manifest provenance for `system_prompt_sha256` (always observing `sha256(system.unwrap_or(""))` on chat endpoints so omitted system messages cannot bypass signed pages) and `mindfall_base_fingerprint.json` (`vo_basis_sha256` / strict boolean `is_oscar_rv_folded`), and rejects unsigned inline `manifest_json` when no server HMAC key is configured.
- **Pre-Stream HTTP 400 Fail-Closed Validation:** Wired across `/v1/chat/completions`, `/v1/responses`, and `/anthropic/v1/messages` (and registered in `IcnOpenApi` / `TYPED_REQUEST_SCHEMAS`). Rejects disabled feature, invalid/corrupt blobs, any active thinking/reasoning/effort/budget (`enable_thinking=true`, `Thinking::Adaptive`, `thinking_budget_tokens`, `reasoning.max_tokens`/`summary`, `output_config.effort`, `chat_template_kwargs` thinking/effort keys) while forcing `reasoning = ReasoningIntent::Disabled` and `reasoning_budget = None`, conflicting HTTP system prompts vs `system_prompt_sha256`, multimodal image attachments + `mongrel_kv`, and sharded multi-worker execution (`ShardedExecutionOwner` fails closed).
- **Two-Phase Atomic Hydration & Prefix-Cache Isolation:** `VerifiedMongrelKvPayload` pins `(pinned_sha256, pinned_crc32)` across the postcard worker IPC boundary and re-verifies integrity in Phase 1 before mutating any live slab; `HydrationTargetContract` is cached per `ExecutorDomain`; failed hydrations roll back cleanly to `Dormant`. Prefix cache entries are strictly isolated under the normative `mongrelkv:<sha256>` partition salt, and standard caller `cache_salt` values starting with `"mongrelkv:"` are escaped to `"standard:mongrelkv:..."` in both serving and scheduler layers.

## Dependency Note

In this local development branch, `inference/Cargo.toml` references the sibling canonical checkout `mongrelkv = { path = "../../mongrelkv/rust" }` (with `magnitude-source-identity` extended to hash out-of-workspace path dependencies under portable `external/<pkg>/...` keys). For upstream release, point this entry at the published crates.io version or `git = "https://github.com/VisorCraft/MongrelKV"`.

## Verification Scope

### Verified on Linux x86_64 (CPU host, `RUSTUP_TOOLCHAIN=stable`)
- `cargo test -p magnitude-state`: **124 passed, 0 failed** (116 existing `magnitude-state` unit tests + 8 comprehensive `mongrelkv_conformance` tests covering all 11 positive fixtures hydrated into live CPU `StateStore`s with bit-exact digest verification, all 33 adversarial negative fixtures, all 8 negative security fixtures + compact/pretty golden HMAC + golden binary cache salt + bound bundle, all 3 FP64 RoPE vectors + `pos_offset=64` rebase + fail-closed guards, Gemma 4 `Shared` domain hydration, MHSP circular `indexer.ring` tail (`n_pos = 4, 6, 66`, `BF16`), reversed GDN layer order & out-of-vocab `tok_hist` rejection, `AffineK8V4` + `MKKV` v2 export roundtrip, `UnsupportedArchitecture` + TOCTOU atomicity, and POSIX traversal/symlink/`mkfifo`/`0644`-vs-`0600` HMAC key file/orphan-policy/cache-salt confinement).
- `cargo test -p magnitude-generation`: **230 passed, 0 failed** (164 unit + 66 integration).
- `cargo test -p magnitude-executor mongrelkv_hydration_decouples_prefix_span_from_short_continuation_prompt`: **1 passed, 0 failed** (live 24-block sparse global-only `fa_5_11_17_23` + SWA `ExecutorDomain` hydration with short 2-token user continuation prompt after 4-token hydrated prefix, zero placeholder tokens, and cached `HydrationTargetContract`).
- `cargo test -p magnitude-scheduler prefix_cache::tests::mongrelkv`: **1 passed, 0 failed** (cross-tenant, unpartitioned, and spoofed-salt prefix-cache isolation).
- `cargo test -p magnitude-serving mongrel_kv`: **1 passed, 0 failed** (end-to-end Axum HTTP tests across `/v1/chat/completions`, `/v1/responses`, `/anthropic/v1/messages`: disabled HTTP 400, allowed disk/inline HTTP 200, traversal/bad-magic/corrupt-CRC32/thinking-bypass across all 3 endpoints/unsigned-inline-manifest/omitted-system-against-signed-page/spoofed-system-digest/multimodal HTTP 400, and `cache_salt` spoofing escape).
- `cargo test -p magnitude-serving every_protocol_partitions_the_prompt_cache_by_cache_salt`: **1 passed, 0 failed**.
- `cargo test -p magnitude-service-api`: **PASSED** (OpenAPI schema & `TYPED_REQUEST_SCHEMAS` verification).
- `cargo check -p magnitude-engine-cli -p magnitude-service-server`: **PASSED** (zero warnings in new MongrelKV files).
- `rustfmt --edition 2021 --check` on new MongrelKV files & `git diff --check`: **CLEAN**.

### Not Run on This Host
- **macOS Metal runtime & CUDA GPU end-to-end inference:** Not executed on this Linux CPU test host (GPU slab upload paths reuse Magnitude's existing `SlabTensor::region_rows().write_from_host()` and `Bank` upload abstractions, verified on CPU `StateStore` buffers here; Metal and CUDA device runs remain to be verified on Apple Silicon / NVIDIA GPU hosts).

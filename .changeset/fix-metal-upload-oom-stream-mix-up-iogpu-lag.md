---
"@magnitudedev/cli": patch
---

Fix three Apple Silicon Metal regressions:
- Route whole-bank expert stack staging in `ResidencyStore::open_expert_bank_with_placement` through the active `CommittedKind::Upload` window (falling back to bounded chunked import when a stack exceeds the upload window) and preserve typed `WeightImportError::Refused` capacity refusals instead of flattening them into `Invalid`/`Internal`, fixing the deterministic `-53.6 MiB` whole-bank import OOM on 32 GB M2 Pro (`inkling-2-mini:gguf:nvfp4`).
- Restrict Metal's scalar `stream_mix_up_collapsed*` launches to `M <= 2` (`collapsed` / `collapsed_pair`) and route `M >= 3` through `gemv_rows` / `simdgroup_matrix` `batch` + `stream_mix_up_collapse`, restoring `stream_mix_up` `m8` speed by 12× (`176.0 µs -> 14.7 µs`) and lifting M4 Pro `qwen4-35b-a3b:gguf:nvfp4` `code:4k` decode throughput from `86.8` to `110.3 tok/s`.
- Reconcile Apple Silicon `AGXAccelerator` `"In use system memory"` deferred-release lag in the memory ledger (`Journal` wired-release tracking + early-flush acknowledgment) and enforce physical RAM conservation (`wire_count <= live_wired_upper` in macOS discovery, `others_wired <= others` in `State::read`, `effective_wired <= host_used` in `MemoryBudget::live_status`), eliminating the `226 -> 89` self-shrink death spiral, M4 Pro echo-shrinks, and stale dead-process `budget_available = Some(0)` at startup.

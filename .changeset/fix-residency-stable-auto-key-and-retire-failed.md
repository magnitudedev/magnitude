---
"@magnitudedev/cli": patch
---

Fix spurious residency Replacement reloads and failed load worker cleanup:

- Exclude resolved `context_length` from `stable_auto_key` when `context_choice` is `ContextChoice::Auto` so Auto context refinements reuse the ready instance instead of triggering a spurious `Replacement` reload.
- Prove failed load workers retired via `EngineWorker::retire_failed` before sampling live memory or retrying after mid-load `InsufficientMemory`.
- Apply `hidden_serving_target` consistently when assessments are unavailable or `Unassessed` so user-pinned `ContextChoice::Fixed` is honored uniformly.

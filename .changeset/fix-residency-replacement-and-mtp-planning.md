---
"@magnitudedev/cli": patch
---

Fix spurious residency Replacement reloads and embedded MTP memory planning / bank settlement:

- Exclude resolved `context_length` from `stable_auto_key` when `context_choice` is `ContextChoice::Auto`, wait while `ModelAssessments::is_revalidating` or while a cached assessment's drafter verdict lags the active bundle, and preserve `requested_configuration_key` across live load adaptations so `POST /v1/chat/completions` after `magnitude models load` never triggers a spurious `Replacement` reload (`O2 BUG-3`).
- Use the target KV codec (e.g. `AffineK8V4`) instead of hardcoded `KvCodec::Dense` BF16 for causal embedded MTP head attention, retain streamed embedding fallback (`with_streamed_embedding`) on chained MTP loads across all layouts, and cap `max_drafting_slots` on streamed expert banks for all drafting methods including MTP—saving ~1.45 GB at 1M context and 327 MB–1 GB on tight/streamed fits so embedded MTP fits alongside DFlash2 and plain (`O2 BUG-1`, `O2 BUG-2`, `O4 BUG-O4-1`).
- Reject infeasible `settle_bank` floors immediately via `budget.fit(..., floor_charge)` instead of spinning across over-budget relaxation rungs when `floor_room` saturates to 0, and prove failed load workers retired (`EngineWorker::retire_failed`) with a hard retry cap (`MAX_MID_LOAD_MEMORY_RETRIES = 4`) during mid-load `InsufficientMemory` recovery (`O2 BUG-2`).

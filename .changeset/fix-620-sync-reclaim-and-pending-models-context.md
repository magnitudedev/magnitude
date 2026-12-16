---
"@magnitudedev/cli": patch
---

Fix two follow-up regressions surfaced on issue #620:
- Distinguish transiently pinned/in-flight expert bank slots (`ShrinkOutcome::Unavailable`) from permanently quarantined slots (`ShrinkOutcome::AtFloor`) during synchronous bank reclaim (`SyncReclaim`), adding bounded event-driven retries and reporting `ReclaimOutcome::Pending` (with timed scheduler reread wakeups when idle) instead of falsely returning `AtFloor` and permanently excluding the elastic expert bank from capacity relief.
- Wait for pending hardware measurement / model assessment before refusing a fixed context size in `magnitude models context <id> <size>` (and `addHuggingFaceModel` / `sync`), preventing false `"That context size needs more memory than this computer can provide."` errors under conservative unmeasured bounds.

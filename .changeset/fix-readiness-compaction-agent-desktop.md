---
"@magnitudedev/cli": patch
---

Fix cold-start readiness races so `/inference/*` returns `503 Retry-After: 1` until the inference router is live and `/api/*` never falls through to SPA HTML; reject truncated compaction summaries instead of leaking raw thinking tokens as completed; recover cleanly when staying on the same model after an oversized user message (#964); and prevent Desktop from becoming un-quittable if stop cleanup fails without an active window.

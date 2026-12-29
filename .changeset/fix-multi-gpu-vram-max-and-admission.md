---
"@magnitudedev/cli": patch
---

Fix multi-GPU (`P>=2`) `--vram-max` enforcement by embedding sharded ranks in the process memory ledger and accounting for live untracked device footprint, and wire sharded admission pressure relief so out-of-memory requests return retryable `503` responses.

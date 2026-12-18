---
"@magnitudedev/cli": patch
---

Prevent idle prefix KV caches and oversized prefill arenas from evicting live `RunStage::Resident` expert-bank slots to SSD: re-value caches after memory readings before following cache targets, publish genuine marginal eviction defense values instead of `Some(Value::NONE)` at ceiling, reclaim yielding `Prefix` (and unified-store `Table`) before shrinking `Bank` in `admit_units` and `reclaim_over_bank_ceiling`, price resident bank eviction defense over full serving-workload decode plus prefill SSD streaming and refill costs, trim unspared checkpoints when retaining them breaches bank headroom, and prefer wholly `Resident` context rungs (>= 64K) over larger elastic streamed rungs in `Auto` context selection.

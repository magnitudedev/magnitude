---
"@magnitudedev/cli": patch
---

Fix `no certified layout` assessment crashes on DeepSeek-V4.1-Flash across sparse-indexer context boundaries, label unassessed model versions accurately as "Not assessed" instead of "Doesn't fit", and allow `models pull --force` to fall back cleanly when automatic drafter selection fails (#808, #727)

---
"@magnitudedev/cli": patch
---

Score an indexer's few query heads on CUDA's tensor cores, 32 rows by 32 keys at a time, so Qwen4's block scoring no longer leaves 28 of 32 lanes idle or reads a key once a row.

---
"@magnitudedev/cli": patch
---

Spread an indexer's few query heads over whole warps on CUDA and read each key once for the eight rows that list it, so Qwen4's block scoring no longer leaves 28 of 32 lanes idle.

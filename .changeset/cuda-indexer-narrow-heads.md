---
"@magnitudedev/cli": patch
---

Spread an indexer's few query heads over whole warps on CUDA, so Qwen4's block scoring no longer leaves 28 of 32 lanes idle.

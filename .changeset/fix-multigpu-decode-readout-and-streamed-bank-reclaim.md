---
"@magnitudedev/cli": patch
---

Fix multi-GPU live serving decode throughput regression (`temperature: 0.0` greedy chat requests now use device-side sharded GPU argmax instead of full-vocab host readout, and sampled multi-GPU readout/selection eliminates per-token `O(V log V)` sorts and redundant full-vocab `exp()` passes, lifting 180B `Qwen3.8-Flash-Next` live `2× RTX 3090` decode from ~22 tok/s to 83.9 tok/s greedy / 63.4 tok/s sampled), and fix multi-GPU streamed expert-bank VRAM contention OOMs by reserving deferred runtime headroom during bank growth and synchronously reclaiming evictable bank slots via `DeviceLedgers::reclaim` under allocation refusal.

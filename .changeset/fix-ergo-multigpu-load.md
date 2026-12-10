---
"@magnitudedev/cli": patch
---

Fix multi-GPU loads of streamed-MoE models (Ergo on 4x 24 GB GPUs) that the fit admitted but the load then failed: a worker whose plan needs standing figures its preview did not request now settles them once and retries instead of failing with `prices_pending`, and the worker's mesh placement now reserves each rank's runtime overhead (as the assessment does) so it no longer picks a smaller GPU group that then fails with `InsufficientMemory` on GPU 0 (#412).

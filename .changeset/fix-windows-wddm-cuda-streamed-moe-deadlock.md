---
"@magnitudedev/cli": patch
---

Fix Windows WDDM CUDA streamed-MoE decode deadlocks by synchronizing the transfer stream directly with `cuStreamSynchronize` without holding `TransferInner::issuing`, removing `cuLaunchHostFunc` from host-gated CUDA graph replays, and pre-warming `EventPool` for multi-step 40+ layer overlap.

author: @thrgreenwald

---
"@magnitudedev/cli": patch
---

Fix Windows WDDM CUDA streamed-MoE decode deadlocks by detecting WDDM via `cuDeviceGetLuid` (`Executor::is_wddm`) and gating unified `decode_dma` (`BatchMemOp(WAIT_VALUE_32)` compute-stream parks) off on WDDM while keeping Linux, Windows TCC, and prefill `tier_copy_dma` intact.

author: @thrgreenwald

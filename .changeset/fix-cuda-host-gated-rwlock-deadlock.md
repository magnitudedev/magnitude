---
"@magnitudedev/cli": patch
---

Eliminate CUDA `libcuda` context rwlock deadlocks during host-gated streamed MoE decode by removing `cuLaunchHostFunc` from `TransferQueue` and pooling CUDA transfer events (#330).

author: @thrgreenwald

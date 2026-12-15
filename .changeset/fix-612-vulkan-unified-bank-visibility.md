---
"@magnitudedev/cli": patch
---

Fix host-to-device memory visibility races on boundary-parked Vulkan unified-memory MoE expert banks (`Placer::Bank`, `Contract::Upload`): clamp CPU-written `LandingMap::Bank` publications (`map_reached`, `map_from`) to `unbegun`, guard in-flight lent-record relocations, fence host-repointed `SlabTensor` growth at `next_unbegun` on `!parks_in_kernels` backends, and drain x86 write-combining store buffers (`SeqCst`) after mapped `Contract::Upload` writes (#612).

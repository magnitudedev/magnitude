---
"@magnitudedev/cli": patch
---

Reduce host memory use during multi-GPU prefill by keeping Vulkan host-slice reductions from growing every DMA staging slot.

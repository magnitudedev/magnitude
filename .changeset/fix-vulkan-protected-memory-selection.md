---
"@magnitudedev/cli": patch
---

Fix Vulkan memory-type and heap selection on Qualcomm Adreno X2-90 and other GPUs exposing protected, lazily allocated, or buffer-incompatible memory types: exclude `PROTECTED`, `LAZILY_ALLOCATED`, and unenabled `DEVICE_COHERENT_AMD`/`DEVICE_UNCACHED_AMD` types and their heaps from topology, discovery capacity/budget reporting, and allocator pools, and intersect multi-heap pool candidates and device heaps with `VkMemoryRequirements::memoryTypeBits`.

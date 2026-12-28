---
"@magnitudedev/cli": patch
---

Replace vector and dynamic-mask `subgroupShuffleXor` reductions in Vulkan projection GEMV kernels with scalar `float` `subgroupShuffleXor` using compile-time literal masks for Qualcomm Adreno QGLC compatibility ([#688](https://github.com/magnitudedev/magnitude/issues/688))

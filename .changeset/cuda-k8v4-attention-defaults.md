---
"@magnitudedev/cli": patch
---

Size the default CUDA attention kernels of quantized KV caches to the card: key partitions fill whole waves of its units, 512-column heads read keys through the matrix form, and mid-size cards keep warps that decode ahead.

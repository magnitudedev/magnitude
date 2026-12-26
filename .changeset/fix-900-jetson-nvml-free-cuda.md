---
"@magnitudedev/cli": patch
---

Support NVML-free unified-memory CUDA devices such as NVIDIA Jetson Orin by handling missing NVML gracefully, accounting for unified-memory graph costs without full-system OOM, and probing HOST_NUMA allocation granularity (#900).

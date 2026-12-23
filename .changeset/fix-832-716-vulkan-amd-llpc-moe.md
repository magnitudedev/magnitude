---
"@magnitudedev/cli": patch
---

Shrink AMD Vulkan Wave64 MoE shaders by pruning dead branches/GEMV paths and unifying routed expand, eliminate M=5..16 AMD LLPC ABI-spill/LDS/dynamic-vector/MergeReturn hazards causing nonfinite errors on RDNA1, and add slow/stalled Vulkan shader compile watchdog logging (#832, #716)

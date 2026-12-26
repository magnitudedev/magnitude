---
"@magnitudedev/cli": patch
---

Eliminate Vulkan `inline_calls` SPIR-V compilation blowup on Mesa ANV, RADV, and Adreno (cutting `vision_linear` and `dense_expand_gemm` word counts by ~78–80%), bound concurrent Vulkan shader-compile workers to prevent multi-GB compiler RAM spikes, and reconcile `UserStop` drain timeouts so slow GPU steps stop cleanly without triggering `SIGKILL` (#724).

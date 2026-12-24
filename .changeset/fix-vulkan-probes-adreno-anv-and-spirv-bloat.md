---
"@magnitudedev/cli": patch
---

Add Vulkan `denorm_preserve_32` and `wide_accumulators` driver probes, eliminate Adreno dynamic `vec4`/`ldexp` hazards, add Intel ANV watchdog/k2 staging, and shrink AMD RADV/ANV/Adreno routed projection SPIR-V modules by 50x to eliminate multi-minute cold shader compile stalls (#757, #749, #717, #688, #693, #724, #356).

---
"@magnitudedev/cli": patch
---

Eliminate remaining Windows AMDVLK / LLPC Vulkan compute shader compiler hazards across all 25 Qwen3.6/Qwen4 MoE, projection, routing, recurrent (DeltaNet), attention, speculative-drafting, and normalization kernel families (#716):

- Unify non-matrix Vulkan shared memory onto a single `Workgroup` block per entry point (eliminating all 59 multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing entries).
- Replace dynamic `Function`-class array indexing under `inline_calls = false` with zero-array register structs across projection (`M > 1` verify/prefill), routed selection, DeltaNet chunk/step, attention, draft, and norm shaders (2,319 → 0 dynamic `OpAccessChain` hazards).
- Inline barrier- and subgroup-bearing helpers into compute entry points while keeping pure arithmetic leaf functions out-of-line so SPIR-V word counts stay compact without `#469`/`#473` compile-time bloat (487 → 0 helper barriers, 397 → 0 helper subgroup ops).
- Expand offline SPIR-V hazard verification (`vulkan_streaming_formation`) to audit all functions (entry and helper) with strict SPIR-V size guards across `AMD_RDNA1_LLPC`, `RADV_RENOIR_WAVE64`, and `FLOOR_NO_MR`.

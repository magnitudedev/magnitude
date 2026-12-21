---
"@magnitudedev/cli": patch
---

Eliminate remaining Windows AMDVLK / LLPC Vulkan compute shader compiler hazards across all 25 Qwen3.6/Qwen4 MoE, projection, routing, recurrent (DeltaNet), attention, speculative-drafting, and normalization kernel families (#716):

- Unify non-matrix Vulkan shared memory onto a single `Workgroup` block per entry point (eliminating all 59 multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing entries).
- Replace dynamic `Function`-class array indexing under `inline_calls = false` with zero-array register structs across projection (`M > 1` verify/prefill), routed selection, DeltaNet chunk/step, attention, draft, and norm shaders (2,319 → 0 dynamic `OpAccessChain` hazards).
- Inline barrier- and subgroup-bearing helpers into compute entry points (including `packets_stage_tables()` for `IQ4_XS`/`IQ2_XS`/`IQ4_NL` staged-table quantizations) while keeping pure arithmetic leaf functions out-of-line so SPIR-V word counts stay compact without `#469`/`#473` compile-time bloat (487 → 0 helper barriers, 397 → 0 helper subgroup ops), and unify codebook staging and non-matrix GEMM shared memory onto the single `seismic_shared_u32` `Workgroup` block.
- Expand offline SPIR-V hazard verification (`vulkan_streaming_formation`) to audit all functions (entry and helper) with strict SPIR-V size guards across `AMD_RDNA1_LLPC`, `W32_RDNA3_LLPC`, `RADV_RENOIR_WAVE64`, and `FLOOR_NO_MR` for `Q4_K`, `NVFP4`, `IQ4_XS`, `IQ2_XS`, and `MXFP8` weights.
- Suppress `Demand::FEATURES` and `publishes_behind()` on runtime-yielded DFlash PLD verification rounds so yielded DFlash requests do not run tapped target graphs or `draft_fusion` readout only to discard their features.

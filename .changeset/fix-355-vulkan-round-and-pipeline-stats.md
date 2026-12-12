---
"@magnitudedev/cli": patch
---

Fix Windows AMD Vulkan RDNA1/RDNA2 hangs, LLPC crashes, and BSODs during streamed MoE qualification and assessment measurement (#355):
- Make `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` opt-in (`MAGNITUDE_PIPELINE_STATISTICS`) in Vulkan `DirectModule` (keeping explicit capture for register-file device probes) so normal loads and assessments never hit the AMDVLK/LLPC `0xC0000005` crash inside `vkCreateComputePipelines`.
- Gate `routed_round` bank qualification on single-owner `ExpertBankPlan::launches_routed_round()` so discrete Vulkan `tier_copy_dma` plans (which never launch `routed_round` at runtime) populate the qualification fixture from the host instead of dispatching a dead kernel, while CUDA `tier_copy_dma` keeps full qualification.
- Macro-inline `streaming_tier_wait` on boundary-parked Vulkan (`routed_land`) and inline `REPACK_TILE` stores in Vulkan `repack.glsl`, eliminating non-inlined helper `OpControlBarrier`s, by-value `words[C_WORDS]` array copies, and dynamic Function-array `OpAccessChain` indexing on `AMD_PROPRIETARY` LLPC.

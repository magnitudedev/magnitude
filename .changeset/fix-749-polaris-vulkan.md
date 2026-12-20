---
"@magnitudedev/cli": patch
---

Harden Vulkan extension and floor-compute probing and fix Wave64 `!maximal_reconvergence` attention staging (#749):

- Fix `vulkan/lib/attention/prefill.glsl` (`prefill_stage_positions`): remove an illegal `continue;` inside `seismic_strided` and add `seismic_rejoin()` after the lane-varying span walk before fresh-key subgroup operations so `attention_decode` and `attention_decode_k8v4` (`MATRIX = 1`) form cleanly without `VK_KHR_shader_maximal_reconvergence`.
- Gate `VK_KHR_shader_fma` (`fma_32` / `OpFmaKHR`) and `VK_KHR_shader_maximal_reconvergence` (`MaximallyReconvergesKHR`) behind runtime correctness probes (`shader_fma_32` and `maximal_reconvergence`) so drivers that advertise but miscompile either extension automatically degrade to GLSL `fma` and uniform-round `seismic_strided` + `barrier()` fallbacks.
- Add a floor-gating end-to-end `compute_numerics` Vulkan probe (bumping `probe::REVISION` to 8) covering `#pragma use_vulkan_memory_model`, 8/16/128-bit BDA loads/stores, aliased `GL_EXT_shared_memory_block` views, software FP16/BF16, GGUF `Q4_0` block repack, RMSNorm, helper inlining, and Wave32/Wave64 subgroup GEMV reductions so GPUs/drivers that silently miscompute core floor shaders are refused cleanly during device probing instead of streaming gibberish output.

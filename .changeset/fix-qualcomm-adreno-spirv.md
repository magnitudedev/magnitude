---
"@magnitudedev/cli": patch
---

Fix Vulkan compute pipeline creation internal assertion errors (`VK_ERROR_UNKNOWN`) on Qualcomm Adreno GPUs (Issue #688):
- Enable both `inline_calls` and `merge_maximal_reconvergence_returns` (when `VK_KHR_shader_maximal_reconvergence` is supported) for `vk::DriverId::QUALCOMM_PROPRIETARY` in `seismic-vulkan` so shipped SPIR-V eliminates un-inlined array-passing `OpFunctionCall` chains and unmerged early returns under `MaximallyReconvergesKHR`.
- Keep the `seismic_div_rn` SiLU loop in `recurrent.glsl` (`gated_delta_step`) and the output-gating loop (`gated_delta_step_gate`) rolled (`[[dont_unroll]]`) while keeping `inputs[]`/`weights[]` statically indexed in registers, avoiding 8x duplication of `seismic_div_rn` while `state` is live and avoiding wasted SiLU evaluations on single-token decode.
- Replace the duplicated `!out_.unrounded`/`out_.unrounded` `[[unroll]]` epilogue loops in `projection.glsl` (`projection_gemv`) with a single uniform rolled `[[dont_unroll]]` loop over the lane's assigned `(r, m)` outputs, factoring `projection_put_pair` out of `unrounded` duplication and avoiding `2 * r_rows * maxm` unrolled copies of `functions_activate` / `seismic_div_rn` in `dense_expand_gemv4/8` while keeping accumulator reads statically indexed in registers.

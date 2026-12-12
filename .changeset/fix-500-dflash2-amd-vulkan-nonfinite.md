---
"@magnitudedev/cli": patch
"@magnitudedev/desktop": patch
---

Fix DFlash2 `"draft sampling distribution is nonfinite"` failures on Windows AMD Vulkan (`AMD_PROPRIETARY` LLPC) by eliminating the remaining non-inlined barrier/subgroup helper calls, `inout` fixed-array calls, dynamic Function-array indexing, multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing, and `MaximallyReconvergesKHR` reliance across `vulkan/draft_top_k.comp`, `vulkan/draft_select_chain.comp`, `vulkan/draft_path_step.comp`, `vulkan/draft_convolve_residual_norm.comp`, `vulkan/draft_confidence.comp`, `vulkan/readout_features_rows.comp`, and `vulkan/select_compact_rows.comp` (#500).

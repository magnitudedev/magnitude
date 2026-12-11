---
"@magnitudedev/cli": patch
---

Fix DFlash2 `"head returned an out-of-vocabulary proposal"` errors on AMD Vulkan by replacing back-to-back non-inlined reduction helper calls and qNaN float-LDS token encoding (`0x7fffffffu - tok`) in `vulkan/draft_top_k.comp` with an inlined workgroup `(float score, uint token)` argmax over disjoint `seismic_shared_f32` and `seismic_shared_u32` slots without early returns, moving `reduce_group_max_u32` onto `seismic_shared_u32`, and guarding out-of-vocabulary candidate sentinels in `draft_select_chain` across Vulkan, CUDA, Metal, and CPU to emit `Selected::NonFinite` (`status = 2`) (#500).

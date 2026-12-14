---
"@magnitudedev/cli": patch
---

Add native vision projector (`deepseek41v`) support for DeepSeek V4.1 Flash across Metal, CUDA, Vulkan, and CPU, including `FramedTokenBudget` image preprocessing (`ImageOps.pad` centered on gray 127 with patch-raster BF16 normalization), zero-padded 3×3 `F.unfold` cell interleave in `vision_norm`, on-device learned feature framing (`vision_frame` for `img_start`, per-row `image_newline`, and `img_end`), and single-placeholder `<｜deepseek_image｜>` multimodal input preparation.

---
"@magnitudedev/cli": patch
---

Scale Vulkan vector `attention_prefill` (`MATRIX = 0`) partition scratch by `M * SLICES` (`VECTOR_PARTS`) so `deepseek41` and `glm5-next` no longer allocate 8.00 GiB of temporary partials and hit Linux RADV 4 GiB / Windows AMD 2 GiB single-allocation `DoesNotFit` limits, and detect body-matrix quantization for split-shard GGUFs (#425).

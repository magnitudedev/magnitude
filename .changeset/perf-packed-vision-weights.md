---
"@magnitudedev/cli": patch
---

Keep quantized vision projector linear weights packed in native backend memory layouts across CUDA (`Mma16`), Metal (`Rows32`), Vulkan (`Rows16`), and CPU (`Rows8`) instead of host-dequantizing them to dense BF16, cutting `mmproj-Muse-Glimmer-1.5-30B-INT4` VRAM placement from ~3.4–3.8 GiB to 1.55 GiB and fixing Metal dense-16 unaligned row loads in `projection::gemm_load_b`.

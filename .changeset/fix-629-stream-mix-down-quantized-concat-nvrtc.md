---
"@magnitudedev/cli": patch
---

Fix CUDA NVRTC compilation failure in `stream_mix_down` when `down_weight` or `inject_weight` is quantized (e.g. `q8g32s@mma16` on Qwen 3.8 / Qwen 4 models with CUDA 13 NVRTC on Blackwell `sm_121` / RTX N1X Spark) by making the `ConcatDense16` branch in `mix_gemm` template-dependent so it is not instantiated for non-matching or quantized weight types (#629).

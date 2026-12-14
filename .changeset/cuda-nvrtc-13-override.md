---
"@magnitudedev/cli": patch
---

Allow `SEISMIC_NVRTC_DIRECTORY` on Linux and Windows x64 to load CUDA 13 NVRTC (`libnvrtc.so.13` / `nvrtc64_130_0.dll` and matching builtins) in addition to CUDA 12 while preserving the strict bundled NVRTC contract for official installations (#605).

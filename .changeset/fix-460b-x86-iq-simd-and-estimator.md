---
"@magnitudedev/cli": patch
---

Accelerate x86 CPU IQ quantization dot paths (`iq4xs`, `iq2s`, `iq3xxs`, `iq3s`, `iq4g32s`) in `seismic-native-cpu` with bit-exact AVX2 and AVX-512 VNNI tile kernels, add per-quant CPU relative element timing and CPU library cache versioning to streaming site cost estimation, and calibrate the generic expert-bank miss model (`MissModel`) with scale-invariant Zipf-Mandelbrot locality so 8 GB streamed throughput estimates match real hardware without regressing high-VRAM estimates.

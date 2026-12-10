---
"@magnitudedev/cli": patch
---

Speed up NVFP4 CUDA decode on Ampere/Ada (SM 86/89) via `KBlockPipe` staging, unrolled `q=0..4` loops, k-block splitting, and `KSPLIT=8` for underfilled `stream_mix_down`, and prefer resident context rungs before falling back to streamed rungs when selecting `Auto` context.

---
"@magnitudedev/cli": patch
---

Speed up NVFP4 CUDA decode on Ampere/Ada (SM 86/89) via `KBlockPipe` staging, unrolled `q=0..4` loops, k-block splitting, and `KSPLIT=8` for underfilled `stream_mix_down`, and unify `Auto` context selection across engine assessment and the context picker to prefer the largest fully resident context rung down to 64K before falling back to streamed rungs.

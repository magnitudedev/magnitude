---
"@magnitudedev/cli": patch
---

Prefill on CUDA runs two int8 GEMM blocks per SM by default for weights with direct scales, such as `q4_0`, so layers the tuner has not reached are faster.

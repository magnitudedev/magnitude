---
"@magnitudedev/cli": patch
---

Sum the hyper-connection streams of Qwen4 inside the CUDA prefill GEMM instead of writing and re-reading per-stream partials.

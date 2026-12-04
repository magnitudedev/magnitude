---
"@magnitudedev/cli": patch
---

Fix Metal `MTLCompilerService` crash on Apple M5 / macOS 27 when loading MoE models with a shared expert (Qwen3.5, Qwen3.6, Qwen4, DeepSeek, GLM, Kimi, Nemotron, resident and streamed), and avoid a register-spill hazard in `gemv_prestaged_one` at `SIMDGROUPS=16, ROWS=4` on M5 Pro.

author: @anerli

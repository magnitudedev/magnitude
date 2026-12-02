---
"@magnitudedev/cli": patch
---

Fix Windows WDDM CUDA hangs and fallback throughput on streamed MoE models (including Inkling 2 Mini + DFlash2) by extending host-gated flight guards and stream flushes to in-kernel spinning parks, pooling blocking sync events, eliminating per-step `host_guesses` allocations in `BlockAttnRes`, and preserving CPU-site offload when decode DMA is disabled on WDDM. Also harden Windows startup stability by fixing a concurrent `filter_statement` AST data race and MSVC `<cctype>`/`strftime` hazards in `libtemplates`, and using `notify::PollWatcher` on Windows to avoid `ReadDirectoryChangesW` teardown races.

author: @thrgreenwald

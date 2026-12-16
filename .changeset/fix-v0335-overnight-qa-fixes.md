---
"@magnitudedev/cli": patch
---

Fix five stability and memory issues surfaced in `v0.3.35` pre-release verification:
- Fix Linux Bun 40-second shutdown hang by switching the Unix owned-control `fd 3` channel to `Bun.file(3)` stream/writer and explicit Effect teardown exit.
- Disable whole-model `startup_fallback` above live VRAM on discrete GPUs so external GPU allocations cleanly step down to elastic streaming instead of hitting `CUDA_ERROR_OUT_OF_MEMORY` on prefill.
- Scope `seismic-lang` thread-local polynomial and prover caches (`NORMAL`, `EXACT`, `WORLDS`) to `ExprArena` lifetime to eliminate the monotonic `+62 MiB/cycle` `magnitude-inference serve` parent RSS leak.
- Cap concurrent symbolic-planner model preparations process-wide across RPCs with a cancellation-safe permit semaphore and heap trim so opening `Models` / `Explore` on 8 GB systems no longer OOMs or livelocks.
- Poll CUDA `Front(L)` completion during streamed prefill sync waits and harden Windows WDDM streamed-MoE pool frees, host-gated batch events, and VidMm local cache headroom (`1024 MiB` on 6–8 GB GPUs) to prevent prefill deadlocks, GPU wedges, and VidMm paging stalls.

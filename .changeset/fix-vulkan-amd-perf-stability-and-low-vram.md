---
"@magnitudedev/cli": patch
---

Fix Vulkan stability, AMD RDNA2/Polaris performance and load timeouts, low-VRAM long-prompt 503s, and GPU discovery hangs:
- Eliminate AMD RDNA2/Polaris Vulkan GPU hangs and driver timeouts during model load tuning and long-context prefill (e.g. RX 6800 XT, RX 580) by keeping a 65K tuning witness instead of interpolating onto 256K+ contexts, keeping `device.matrix` and `SEISMIC_HAS_MATRIX` in sync on RDNA2, isolating single- vs multi-round launch cost keys, and scaling prefill watchdog rounds (#385, #393, #395).
- Accelerate non-matrix Vulkan GEMM and flash attention (up to 6.8x faster long-context prefill on RDNA2) via 2D outer-product blocking, Wave32 256-col windows, unrolled GEMM blocks, `unpackHalf2x16`, branchless RTE f16, and bounded attention VGPRs, and fix vision attention tail out-of-bounds reads (#385, #395).
- Break the Vulkan streamed-MoE decode-reactor/adopt deadlock, classify `vkQueueSubmit2` OOM as a recoverable capacity refusal instead of poisoning the queue, extend the worker watchdog to resize/reactor stalls with bounded shutdown drain, and invalidate retained prefix-cache entries after failed requests (#395, #396).
- Fix 503 capacity failures on prompts over ~1K tokens on low-VRAM Vulkan GPUs (e.g. GTX 1650 4 GB) by attributing non-device-local heap refusals to the host store and reserving prompt-group host headroom in the host expert bank (#402).
- Bound Vulkan `VK_INCOMPLETE` and Windows `ERROR_INSUFFICIENT_BUFFER` enumeration loops against legacy drivers, check Vulkan 1.3 support before chaining 1.1–1.3 `pNext` structs, and add debug breadcrumbs around startup device discovery (#408).

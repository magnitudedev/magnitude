---
"@magnitudedev/cli": patch
---

Fix a Vulkan long-context (`>=32K`) prefill slowdown on large streamed MoE models where host staging growth could evict pageable CPU overflow cache instead of pinned GPU-visible host bank slots, eliminating allocation-refusal storms and restoring full prefill throughput.

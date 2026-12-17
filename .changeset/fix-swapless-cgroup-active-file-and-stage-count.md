---
"@magnitudedev/cli": patch
---

Fix two Linux/CUDA streamed-MoE issues affecting tight-memory hosts and swapless containers:
- Credit clean `active_file` page cache uniformly across swapless Linux cgroups (v1 and v2) while keeping the swapless `oom_floor` reserve and non-LRU `file_mapped` invariance, recovering multi-GiB of unmapped GGUF/file cache that was previously trapped in `active_file`.
- Publish `READY_RING_STAGE_COUNT` directly from `routed_stage_host` (CUDA and Vulkan) instead of re-deriving SM-staged counts on CPU in `DecodeReactor`, fixing a `DECODE_STAGE_SLOTS_MAX (64)` panic on multi-row `direct_tier` speculative verify steps (such as Qwen 3.8 Flash Next) and eliminating a slot-reuse race and `self_gated_experts` telemetry miscount.

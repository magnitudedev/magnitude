---
"@magnitudedev/cli": patch
---

Improve tight-VRAM and older-GPU support across CUDA and Vulkan:
- Phase-accurate `Vision` XOR `Head` auxiliary residency and runtime `vision_idle` release so multimodal models with `mmproj` and `DFlash 2` fit together in 6 GB VRAM.
- Speed-aware drafter admission with `ModelAssessor::adopt` re-evaluation, plus CLI/ACN/OpenAPI single-source-of-truth wiring for `DrafterWithheldReason` and Explore storage sizing.
- `settle_bank` PCIe/chunk_div pricing and capacity-neutral conveyor widening on discrete GPUs to fix plain prefill regressions.
- Vulkan VRAM overcharge fixes (`recorded_graph_upload_bytes`, `VULKAN_BLOCK_SLACK`, driver-aware `VkDriverId` costs), `hard_least_object` allocator floor separation, Pascal SPIR-V workgroup reconvergence in `reduce_group_exclusive_add`, and Linux `KReclaimable` host-RAM accounting.

author: @thrgreenwald

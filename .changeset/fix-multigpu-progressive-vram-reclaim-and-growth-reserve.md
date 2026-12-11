---
"@magnitudedev/cli": patch
---

Fix multi-GPU (`P >= 2`) VRAM allocation refusals during prefix-cached multi-turn speculative decoding (`allocate output slot`, `provision sharded drafter head state`, and sibling runtime device allocations) on streamed MoE expert banks:
- Route all runtime sharded device allocations (`relocate_mesh_blocked_tails`, `mesh_state.provision`, `admit_row_class`, `ensure_verify_readout`, `extract_rank0_features`, `ensure_drafter_bound`, `step_drafter`, `ensure_vision_bound`, `encode_vision`, and pipelined bank setup) through a single-owner progressive VRAM reclaim loop that evicts idle caches/pools and synchronously reclaims streamed expert bank VRAM in escalating chunks until the allocation succeeds or evictable VRAM reaches floor.
- Release partially imported weights and avoid poisoning `ComponentLoader::load`'s cache on transient allocation, capacity, or submit refusals (`WeightImportError::Refused` / `Allocation` / `Submit`) so lazy drafter and vision imports succeed on retry after VRAM reclaim.
- Replace the 1-shot `reclaim_under_pressure()` retry in `ShardedExecutionOwner` with a shared bounded progressive pressure-relief loop covering target steps, verify steps, drafter head operations (rank-0-scoped), and vision encoding (rank-0-scoped).
- Preserve prefill row-class headroom in `rank_device_growth_reserve` whenever no non-decode graph is cached, keep a modest transient step cushion when one is cached, and include rank-0 drafter head-state slab headroom so background elastic bank growth does not drain free VRAM to single-digit MiB between turns.

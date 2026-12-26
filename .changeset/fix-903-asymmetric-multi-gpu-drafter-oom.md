---
"@magnitudedev/cli": patch
---

Fix asymmetric multi-GPU CUDA OOMs with speculative drafters by tie-breaking equal-score Rank-0 and shared-owner placements by minimum spare VRAM, preserving discrete CUDA safety reserves during Stage-2 rebalancing, sharing Rank-0's history pool between drafter and target, honoring device allocation granularity in sharded state planning, and counting drafter KV in static multi-GPU fit (#903).

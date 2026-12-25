---
"@magnitudedev/inference": patch
---

Fix multi-GPU mesh placement ordering, Rank-0 disjoint phase peak accounting, VRAM-headroom rebalancing, discrete `--vram-max` elastic headroom, and sharded rank tuning preparation (`O8-B4b`, `O8-B6`, `#868`, `#877`, `#883`):

- Order `AutoMesh`-selected devices and `solve_placement` multi-GPU groups by descending capability and effective stable VRAM so asymmetric configurations (e.g. `12+8 GiB`) always designate the larger-VRAM GPU as Rank 0 and primary single-GPU fallback instead of inverting splits or falling back to streamed execution on the smaller card.
- Add Stage-2 VRAM-headroom rebalancing in `solve_placement` for `ExpertOwned` routed experts, dense FFN columns, and `FeatureSplit` MoE ranges when Stage-1 speed-weighted placement plus KV-head shifting overflows a rank while aggregate VRAM has room (enabling asymmetric `12+8 GiB` resident fits and keeping Rank-0 drafters enabled on `2×12 GiB`).
- Derive multi-GPU per-rank overheads and Rank-0 auxiliary weight demand from `AssessmentMemoryCharge::mesh_rank_overhead` (single-owner `PhasePeaks`), eliminating Rank-0 `head + vision + vision_transient` double-counting and peer-rank (`1..P`) vision/drafter overhead inflation, and unify `MeshBudgetMode` across assessment and mesh planning with uniform streamed-bank promotion on mixed-rank staging.
- Apply discrete elastic-bank reserves below configured `user_cap` (`--vram-max`) in `StoreReservePolicy` and preserve opened device `MemoryLimits` in `ShardedMeshExecutor::cached_catalog()` so streamed multi-GPU and capped single-GPU loads stay within VRAM limits.
- Preserve `MemoryLimits` in `prepared_key`, `search_sharded_mesh_in`, and all `Devices::discover_with_limits` entry points, align search eligibility with `sharded_mesh_unsupported_feature`, and publish mandatory canonical tuning records for all sharded ranks even after optional search budget exhaustion (`unprepared=0`).

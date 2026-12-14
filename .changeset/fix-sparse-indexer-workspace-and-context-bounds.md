---
"@magnitudedev/cli": patch
---

Fix `DeepSeek-V4.1-Flash` (and all long-context sparse-indexer models) failing on devices with a `2 GiB` single-allocation ceiling such as Windows 11 Strix Halo AMD Vulkan (#568):
- Add zero-copy leading-axis `store_slice` and graph-local workspace ports in Seismic (`NativeGraph`, `NativeGraphMetadata`, `SizingDraft`) with alignment, bounds, disjointness, and liveness-interval enforcement across all backends (Vulkan, CUDA, Metal, CPU).
- Row-tile sparse-indexer selection (`indexer_score` -> `rows_topk` -> `candidate_blocks` / `candidate_rows` / `select_unit_segments` / `unit_reads`) in `operators::attention::{selection, pooled, graph}` from problem geometry alone (`128 MiB` score-tile budget, aligned to `BUFFER_ALIGNMENT`), dropping `DeepSeek-V4.1-Flash` `1M`-context `prefill_arena` from ~`2,337 MiB` to ~`146 MiB` while keeping decode and short-context graphs unchanged and bit-exact.
- Replace `prefill_arena_by_context` / `idle_class_demand_with_prefill_arena` with a single-owner `StructuralCharge::context_bounds` (`ContextBounds`) required unconditionally by `compose_charge`, eliminating stale `prepared_context` single-allocation ceilings on smaller served context rungs (`24K`, `32K`, `512K`).
- Govern `max_allocation_bytes` consistently across planning (`ExecutionPlanDraft::with_prefill_rows_cap` step-down on `single_allocation_shortfall`), admission (`ResourcePlan::largest_single_allocation` including `target_prefill_arena_bytes`), and runtime (`ExecutorDomain::fitting_prefill_rows_for_room`).

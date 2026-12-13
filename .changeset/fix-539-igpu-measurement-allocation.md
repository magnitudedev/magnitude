---
"@magnitudedev/cli": patch
---

Fix integrated Radeon APUs with small BIOS `DEVICE_LOCAL` carve-outs (e.g. 256 MiB on Windows 11 Ryzen 5 7530U) getting stuck in `"Measuring..."` forever due to refused 1 GiB measurement allocations (#539):
- Route unified multi-heap `Storage::Device` assessment measurements (`executor_costs::routes_of`) to the largest backing heap among kinds sharing the same access paths (preserving `DEVICE_LOCAL` on large-carve-out APUs while measuring on the shared heap instead of a 256 MiB carve-out).
- Sum additive `host_class_paths` grants in `rotation_room` (capped by each route's own heap) instead of taking `.min()`, bound rotated weight-rate sets by `route.capacity / 4`, and split rotated operand backings into exact `<= 256 MiB` chunks (`Backings::lay_out`).
- Exclude secondary 256 MiB BAR window heaps via single-owner `seismic_topology::is_secondary_window_heap` in both topology capacity accounting and Vulkan `Allocation::of` even when the primary carve-out heap is `<= 256 MiB`.
- Bound `measure.rs`'s transient-refusal check (`point_physical_capacity`) by the confined route's heap size, static path grant, and `max_allocation` so structurally oversized refusals settle after `ENDED_JOBS = 2` instead of looping indefinitely as `MeasureFailure::Busy`.

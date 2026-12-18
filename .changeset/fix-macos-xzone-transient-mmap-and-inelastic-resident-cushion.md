---
"@magnitudedev/cli": patch
---

Eliminate macOS 26/27 XZone `malloc` weight-import footprint retention and prevent tight streamable MoE loads from locking into inelastic `WholeForm::Resident` without an operating cushion:
- Add `seismic_memory::TransientBuffer` (backing temporary allocations above 256 KiB with direct anonymous `mmap`/`munmap` on Unix and `VirtualAlloc`/`VirtualFree` on Windows) and route large transient weight-import, dequantization, repack, transform, slice, progressive-plane, and shortlist scratch buffers through it so physical pages return to the OS immediately on drop instead of being retained in macOS XZone `malloc` magazines (dropping live `inkling-2-mini:gguf:nvfp4` post-import `rest - da` delta from +1.9–7.0 GB down to -1.7 MiB on macOS 26.7.3).
- Add `streamable_resident_cushion` (`(capacity / 24).clamp(512 MiB, 2 GiB)` floored at `2 * reclaim_band`, capped at `capacity / 16`) via `MemoryBudget::for_streamable_resident()`, applied in both `ExecutionPlanDraft::try_place_whole_streamable` and `assess_execution_fit_with_priced_bank` with startup-only fallback removed for streamable MoE resident fallback so tight loads select elastic `PlanForm::Streamed` instead of crashing with `FloorShort` on Request 1.

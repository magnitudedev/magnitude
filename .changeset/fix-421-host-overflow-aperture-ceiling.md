---
"@magnitudedev/cli": patch
---

Fix pageable `HostOverflow` activation, reclaim priority, and residency reporting on discrete GPUs with driver-capped host apertures (Linux Vulkan GTT and Windows WDDM `SharedSystemMemory`) (#421):

- Size pageable `HostOverflow` capacity in `ExpertBank::begin_host_backing_shared` via `overflow_host_slots_for_share` against `plan.host_ceiling()` instead of `plan.host_slots` (which `MemoryBudget::live_ledger` already bounded to the 50% GTT / WDDM aperture), and run `begin_host_backing_shared` even when pinned `plan.host_slots == 0` so remaining free pageable `HostRam` caches cold experts instead of leaving them on SSD.
- Reclaim pageable `HostOverflow` (`CacheKind::Table`) synchronously on discrete `HostRam` ledgers during `Ledger::backing_pinned` (when pinned `HostTier` expands into newly freed GTT/WDDM aperture) and `reclaim_over_bank_ceiling` (under external `HostRam` pressure, before pinned `HostTier` shrinks).
- Account for `HostOverflow` resident bytes and per-stack counts in `ExpertBank::residency()` so `magnitude hardware` reports overflow-cached experts in System RAM rather than on disk, and wake the watcher residency loop immediately upon enabling `HostOverflow`.

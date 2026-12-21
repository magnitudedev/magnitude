---
"@magnitudedev/cli": patch
---

Fix discrete Vulkan expert-bank and host-tier cache-coherency races that caused intermittent `nonfinite sampling distribution` errors during streamed MoE inference under bank reclaims and slot recycling (#716):

- Extend the `boundary_parked()` cache-coherency guard to discrete Vulkan VRAM promotions (`Unresolved::from`, `BankRecords::map_strict`, `LandingMap::Bank::map_covering`) and `HostTier` landings (`LandingMap::Tier` bound to `Steps` with `SeqCst` write-combining drain and deferred publication until earlier in-flight compute batches end), ensuring already-submitted Vulkan batches never resolve freshly recycled expert slots before a submission-boundary cache-invalidation barrier while preserving live scratch prompt-group planned hits.
- Acquire `hold_traffic()` and `wait_traffic_quiet()` before the first `return_freed_sync` during `SyncReclaim` so `Slots::adopt` never runs concurrently with active background traffic.
- Run `SlabStore::point_many` before mutating pool granule holders, slabs, and generation in `permute_slots_with_stop` so any error leaves pool state untouched.
- Add an explicit trailing `TRANSFER_WRITE -> ALL_COMMANDS | HOST` pipeline barrier in Vulkan `Inner::zero` before signaling its completion fence.

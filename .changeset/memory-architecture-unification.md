---
"@magnitudedev/cli": patch
---

Unify engine memory sensing, headroom, cache reclamation, and elastic bank management across macOS, Linux, and Windows (CUDA, Vulkan, and Metal):

- **Memory sensing & headroom:** Keep physical VRAM capacity with live DXGI/Vulkan budget tracking (#382), bound Windows WDDM CUDA free VRAM by live NVML with stale-reading refresh on idle admit, exclude macOS swap/compressed pages from elastic caches while eliminating 1s telemetry skew (#383), handle Linux PSI `EINVAL` / `RLIMIT_MEMLOCK` / shared-cgroup clean cache (#418), and consolidate all reserve/headroom formulas into a single-owner policy.
- **Pools, reclaim & resize reliability:** Split `PoolClass::State` into `HistoryState` and `RecurrentState` (#378), chunk oversized group buffers and pool slabs by `max_allocation` (#385), unify synchronous cache reclamation and the expert-bank resize state machine with a hard load-phase barrier, fix WDDM growth-refusal sawtooth and post-contention regrowth stalls, reconcile idle `PoolClass::Records` releasing bytes, and honor multi-granule state-pool block floors in `releasable_prefix`.
- **Multi-GPU & CUDA execution:** Share a process-wide `HostRam` ledger across mesh ranks with `PoolClass::Records(rank)`, add live per-rank streamed MoE bank shrink and regrowth for multi-GPU (`P>=2`) serving under VRAM contention, and retain waited CUDA `PooledEvent` handles across streams until waiting streams complete.

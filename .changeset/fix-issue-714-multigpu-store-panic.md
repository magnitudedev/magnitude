---
"@magnitudedev/cli": patch
---

Fix a multi-GPU Windows/CUDA worker crash (`store.rs` panic on transient `cuMemGetInfo` memory-pressure observation failure) and reduce multi-GPU WDDM host-tier pinning overhead (#714):
- Make `Status::grant_left` (`combine_grant_left`) fall back symmetrically to healthy DXGI local budget when `cuMemGetInfo` transiently fails under WDDM memory pressure, and fall back to live NVML memory info in CUDA `Device::memory_info` on transient `DeviceRefused` (without masking fatal errors such as `DeviceLost`).
- Replace the `ObservationError` panic in `DeviceLedgers` (`try_device_grant` / `try_read_after`) and `ExecutorDomain::observe_memory` with graceful degradation that preserves the previous truthful device estimate, still refreshes the shared `HostRam` ledger, defers device bank growth on stale readings, and schedules a prompt retry.
- Register per-device CUDA `RegisteredBlock` host-tier blocks with context-local `CU_MEMHOSTREGISTER_DEVICEMAP` (omitting `CU_MEMHOSTREGISTER_PORTABLE`) and refresh `HostRam` after `ShardedMeshExecutor::settle_streamed_banks` before sizing multi-GPU host tiers.

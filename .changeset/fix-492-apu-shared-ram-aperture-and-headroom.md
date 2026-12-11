---
"@magnitudedev/cli": patch
---

Fix APU / shared-RAM memory planning, kernel aperture discovery, and hardware display (#492):

- Reserve OS working-set headroom and driver/compaction `cache_reserve` in static catalog assessment (`MemoryBudget::stable`) on unwired unified-memory APUs, and keep `StoreReserveKind::UnwiredUnified` structural even when `reclaim_band == 0` or `/proc/zoneinfo` is unavailable.
- Exclude swap-backed `cold_reclaimable` pages from unwired-UMA runtime mandatory admission (`budget()`, `free()`, `room()`, `State::covers()`) to prevent Linux TTM / WDDM swap-out hangs.
- Read Linux `amdgpu` DRM sysfs `mem_info_vram_total` and `mem_info_gtt_total` during discovery so BIOS-carved VRAM is preserved alongside OS RAM and host-backed apertures are bounded by the kernel GTT ceiling; determine unified-host topology structurally from `DeviceMemory::Host` to prevent Windows `dedicated >= raw_total` split-brain.
- Fold integrated GPU BIOS carve-outs into the single `UnifiedMemory` domain in hardware projection (eliminating double-listing in `memoryDomains`) and project/display the active integrated GPU's `stable_capacity_bytes` aperture beside total unified RAM.

---
"@magnitudedev/cli": patch
---

Fix Windows WDDM and Linux unified-memory regressions causing premature `HostStaging` / `DeviceMemory` capacity exhaustion (#961, #954, #355): decouple WDDM large-pool BDA packing (`WDDM_TARGET_POOL_OBJECTS`) from `least_object` and cap unified WDDM shared-heap submit reserves at 512 MiB; scope Linux/macOS `remaining_pinned_os_reserve` away from commit-backed Windows WDDM host samples; enforce `cache_reserve + unit` below `--ram-max` (`user_cap`) on `UnwiredUnified` stores; and track unfaulted own GPU allocations on `UnwiredUnified` ledgers so lazy Linux RADV GTT faulting on Request 1 never fabricates a false `RiseShort`.

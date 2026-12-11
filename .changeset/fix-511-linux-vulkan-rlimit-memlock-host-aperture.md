---
"@magnitudedev/cli": patch
---

Fix Linux discrete Vulkan model load refusal under default `RLIMIT_MEMLOCK` (8 MiB under `systemd --user` and non-root containers) by removing POSIX `RLIMIT_MEMLOCK` clamping from `Device::host_tier_headroom()` and removing the dead `RLIMIT_MEMLOCK` probe/diagnostic, since neither Vulkan (`vkAllocateMemory` on `HOST_VISIBLE`/GTT heaps) nor CUDA (`cuMemHostRegister_v2`) uses POSIX `mlock(2)` (#511).

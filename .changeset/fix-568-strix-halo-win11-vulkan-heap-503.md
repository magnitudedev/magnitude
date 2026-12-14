---
"@magnitudedev/cli": patch
---

- Fix Windows 11 unified-memory Vulkan (e.g. AMD Strix Halo with VGM enabled) miscalculating free dedicated VRAM as unused supply once dedicated `DEVICE_LOCAL` memory is filled, preventing phantom elastic expert-bank growth into `Vulkan allocation refused` / HTTP 503 `overloaded` failures (#568).
- Report per-heap Vulkan overcommit and largest single-heap admissible room through `reconcile_driver_memory` and poll live unified Vulkan heap headroom per block during elastic bank growth so mid-growth WDDM budget drops or cross-heap fragmentation stop cleanly before refusing allocations (#568).
- Normalize unified-memory Vulkan `HeapReserve` submit/import refusals to `DeviceMemory` instead of `HostStaging` and escalate repeated mid-submit capacity relief (`1x`–`16x`) so multi-GiB WDDM budget shortfalls recover cleanly (#568).

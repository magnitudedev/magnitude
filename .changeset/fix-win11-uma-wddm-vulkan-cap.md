---
"@magnitudedev/cli": patch
---

Cap Windows WDDM unified Vulkan heap capacity, live headroom, and block admission by `DXGI Dedicated + min(SharedSystemMemory, host_total / 2)` so Intel Core Ultra iGPUs (Arc 140V, 140T, B390) with 57% Shared GPU Memory Override never cross the WDDM 50% + dedicated `VK_ERROR_DEVICE_LOST` residency cliff while preserving full AMD Strix Halo / VGM BIOS carve-outs.

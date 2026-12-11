---
"@magnitudedev/cli": patch
---

Account for Windows WDDM non-local (Shared GPU Memory) and Vulkan discrete non-device-local host-aperture ceilings and reserves in topology discovery, memory budgeting, execution planning, and model assessment so host-tier capacity, disk spill, and decode-speed estimates accurately reflect real usable host-tier memory.

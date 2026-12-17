---
"@magnitudedev/cli": patch
---

Enforce discrete VRAM reserve ceilings (including Windows WDDM VidMm local reserve and Linux CUDA/Vulkan headroom) during committed admission and elastic bank sizing by proactively reclaiming backed elastic bank slots and returning free pool blocks before device memory enters OS paging or OOM (#413).

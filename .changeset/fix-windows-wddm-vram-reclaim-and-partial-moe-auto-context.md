---
"@magnitudedev/cli": patch
---

Fix Windows WDDM VRAM accounting (`--vram-max` DXGI `CurrentUsage`, unified live cache reserve, startup fallback admission, and dense WDDM over-ceiling cache reclaim) and preserve >=80% device capacity for weights and expert banks when selecting Auto context on partial-offload MoE models.

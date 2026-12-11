---
"@magnitudedev/cli": patch
---

Fix Windows WDDM `ullAvailPageFile` virtual-commit collapse after large `cuMemAlloc` VRAM allocations by accounting for active auto-expandable pagefile capacity in `HostSample` supply and pressure (outside job-object commit limits), eliminating double subtraction of `windows_floor` when `free_zero < floor`, and bounding WDDM discrete elastic VRAM bank growth by live host commit headroom so fixed/disabled pagefile systems never trip post-load `FloorShort` unloads or commit-limit OOM (#460).

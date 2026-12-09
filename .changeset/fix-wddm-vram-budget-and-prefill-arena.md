---
"@magnitudedev/cli": patch
---

Reclaim expert-bank VRAM headroom on Windows WDDM CUDA and Vulkan GPUs by replacing the Linux TTM 75% double-reserve with a bounded `WddmLocal` reserve policy, adding a live per-slot DXGI headroom guard during bank growth, aligning planner/assessment elastic-bank sizing with runtime reserves, and bucketing `prefill_arena` workspaces by prompt length (#413).

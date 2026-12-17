---
"@magnitudedev/cli": patch
---

Align partial-offload streamed MoE decode speed estimates (`performance_held_slots_at_depth`) with the fit's placed served-context bank slots instead of projecting extra VRAM residency from a shallower comparison depth, while keeping short-context whole-resident depth projection and multi-sequence feasibility checks intact (#413).

---
"@magnitudedev/cli": patch
---

Fix a 0.3.55 Vulkan regression that disqualified Qualcomm Adreno GPUs at startup by splitting `inline_calls` into `InlineOnly` for Qualcomm Adreno (preserving canonical non-SSA loops) vs `InlineAndOptimize` for Mesa RADV and Intel ANV, and bump the Vulkan probe revision to 12 so affected Adreno devices automatically re-probe (#688).

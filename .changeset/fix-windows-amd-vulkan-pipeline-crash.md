---
"@magnitudedev/cli": patch
---

Fix Windows AMD Adrenalin (`amdvlk64.dll`) `0xC0000005` crash during Vulkan pipeline compilation by reverting global `inline_calls = true` on `AMD_PROPRIETARY` (keeping `merge_maximal_reconvergence_returns = true`) and scoping call inlining strictly to streaming landing shaders via `#pragma seismic_inline_calls`, while macro-inlining `routed_output_arrive_last` (#469, #473).

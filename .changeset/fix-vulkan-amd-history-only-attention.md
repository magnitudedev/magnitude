---
"@magnitudedev/cli": patch
---

Eliminate early returns in Vulkan `attention_span`, separate static `ATTENTION_FRESH` guards across Vulkan attention shaders, and prune unreachable functions and dead instructions on `AMD_PROPRIETARY` Vulkan (`SEAL_VERSION` 13) so history-only (`F=0`) attention pipelines (such as Gemma 4 12B) do not ship dead fresh-row barriers or synthetic `MergeReturn` switches into `amdvlk64.dll` LLPC (#355).

author: @thrgreenwald

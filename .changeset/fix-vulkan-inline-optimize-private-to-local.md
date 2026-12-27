---
"@magnitudedev/cli": patch
---

Remove `Passes::PrivateToLocal` from the shipped `InlineCalls::InlineAndOptimize` Vulkan SPIR-V pipeline so file-scope `Private` register-file arrays in `gemm.glsl` stay `Private` instead of turning into dynamically-indexed `Function`-scope arrays on Mesa RADV/ANV.

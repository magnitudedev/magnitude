---
"@magnitudedev/cli": patch
---

Fix Vulkan Memory Model cross-Shader-Array coherency and streamed MoE display freezes/qualification mismatches on AMD RDNA2/RDNA3 (#355):
- Emit `#pragma use_vulkan_memory_model` in generated Vulkan shader headers (`OpMemoryModel PhysicalStorageBuffer64 Vulkan`) and bump `SEAL_VERSION` from 14 to 15 so cached pipelines recompile under the Vulkan Memory Model, ensuring `coherent` buffers emit explicit `MakePointerAvailable`/`MakePointerVisible` operands across separate Shader Array GL1 caches.
- Upgrade `routed_output.comp` arrival barriers, `vulkan/lib/streaming/control.glsl` (`streaming_atomic_load` acquire semantics plus `MakeAvailable`/`MakeVisible` device fences/barriers), and `vulkan/lib/attention/prefill.glsl` to full VMM semantics.
- Eliminate the unnecessary 64-workgroup cross-Shader-Array `LAND_LEAD`/`LAND_HEARD` spin-lock in `streaming/land.hpp` on Vulkan (`SEISMIC_PARKS_IN_KERNELS == 0`), reading the final head count and landing entries directly without spinning.
- Add detailed byte-diff diagnostics (tensor kind, mismatching byte count, first offset, actual/expected/marker bytes) to `require_bytes` in bank qualification and add SPIR-V VMM formation tests across default, `AMD_PROPRIETARY`, and `MESA_RADV` driver targets.

author: @thrgreenwald

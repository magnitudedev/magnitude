---
"@magnitudedev/cli": patch
---

Fix Vulkan numerical corruption and false-negative cooperative-matrix probing on NVIDIA R570 drivers:
- Replace `vec4(unpack8(uint))` (8-bit `OpConvertUToF`) in Vulkan K8V4 KV-cache attention (`history.glsl`) and `packets.glsl`, and forbid 8-bit `OpConvertUToF` in `seismic-vulkan`'s SPIR-V contract (`seal::contract`), preventing NVIDIA R570 from miscompiling unsigned 8-bit unpacks as signed under `RoundingModeRTE 32`.
- Remove the subgroup-divergent early return before `subgroupBarrier()` in `wide_accumulators.glsl` and bump the Vulkan probe revision so NVIDIA R570 devices correctly pass `cooperative_matrix_f16` and `wide_accumulators` probing.

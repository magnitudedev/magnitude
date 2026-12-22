---
"@magnitudedev/cli": patch
---

Fix remaining Qualcomm Adreno X2-90 Vulkan miscompilation and 1,024-thread workgroup hang bugs (Issue #688):
- Replace `vec4(unpack8(int(word)))` (`OpConvertSToF` on `i8vec4`) in `packets_detail_signed_bytes` (`inference/seismic/native-library/vulkan/packets.glsl`) unconditionally with pure 32-bit IEEE-754 mantissa unpacking (`uintBitsToFloat(...) - 8388736.0`), eliminating the last 8-bit signed-to-float conversion site in Vulkan shaders (used by `Q8_0` and `Q6_K` embeddings, readouts, and GEMM/GEMV projections), forbid 8-bit `OpConvertSToF` in `seal::contract` alongside 8-bit `OpConvertUToF`, and bump `SEAL_VERSION` to 18.
- Cap effective `max_group_threads` to 512 on `QUALCOMM_PROPRIETARY` devices with fixed Wave64 or `maxComputeWorkgroupSubgroups <= 16` while keeping the Vulkan floor check against raw `maxComputeWorkGroupInvocations`, and parameterize/bound all remaining 1,024-thread Vulkan launches (`shape_rows_select` via `SELECT_WIDTH in [1024, 512]` with strided bitonic sort and `SEISMIC_SUBGROUPS`-bounded scans, `rows_topk`, `routed_scratch_request`, `per_layer_inputs`, and the `register_file` probe) so no default or tuned Vulkan kernel launches > 512 threads on Adreno X2-90.

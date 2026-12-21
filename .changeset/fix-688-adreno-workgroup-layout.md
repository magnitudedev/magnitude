---
"@magnitudedev/cli": patch
---

Fix Vulkan `compute_numerics` probe and single-view shader compilation failures (`VK_ERROR_UNKNOWN`) on Qualcomm Adreno X2-90 GPUs (Issue #688):
- Replace `GL_EXT_shared_memory_block` interface blocks in `compute_numerics_repack.glsl` and `compute_numerics_gemv.glsl` with plain spec-constant-sized `shared uint shared_u32[PROBE_SHARED_U32]` arrays (zero `WorkgroupMemoryExplicitLayoutKHR` / `Workgroup` `OpTypeStruct` blocks, which Adreno X2-90 QGLC rejects), remove unused subgroup built-ins (`GroupNonUniform` / `REQUIRE_FULL_SUBGROUPS`) and signed `int8_t` BDA loads from `compute_numerics_repack.glsl`, and bump `seismic_vulkan::probe::REVISION` to 10 so cached revision-9 probe failures re-run cleanly on upgrade.
- In `seismic-vulkan` formation (`clean` / `shipped`), remove unused interface variables before dead-variable elimination, lower 0- and 1-block 32-bit `Workgroup` shaders (e.g. `repack_weight`, `gated_delta_step`, `dense_expand_stage`, `sample_rows`, `shape_rows`) to plain `Workgroup` arrays without `WorkgroupMemoryExplicitLayoutKHR` or `Aliased`, prune unreferenced dead SPIR-V types (including dead `OpTypeFunction` declarations left by `EliminateDeadFunctions`), forbid signed `int8_t` `PhysicalStorageBuffer` loads/stores in `seal::contract`, and bump `SEAL_VERSION` to 17.

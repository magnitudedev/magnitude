---
"@magnitudedev/cli": patch
---

Use Device-scope `devicecoherent` loads and a workgroup-wide acquire fence when Vulkan streamed decode combine kernels (`routed_output_sited`, `routed_down_sited`) read recycled host-shared `site_output` buffers, use `streaming_load` for `SEISMIC_BUFFER_STEP` in `routed_copy`, and add offline Polaris RADV (Wave64, `!float16`, `!matrix`, `inline_calls`) SPIR-V formation regression coverage.

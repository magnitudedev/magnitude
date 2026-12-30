---
"@magnitudedev/cli": patch
---

Drop `shaderBufferInt64Atomics` from the Vulkan device admission floor and `vkCreateDevice`, replace the 64-bit buffer atomics in Vulkan streaming control (`streaming_load_u64_acquire` / `streaming_store_u64_release`) with `devicecoherent` 64-bit accesses and device-scope buffer fences, gate `GL_EXT_shader_atomic_int64` on `shared_int64_atomics`, and forbid `OpCapability Int64Atomics` in the Vulkan SPIR-V contract so Windows Intel Iris Xe (Gen12 / Xe-LP) GPUs pass Vulkan admission cleanly (#891).

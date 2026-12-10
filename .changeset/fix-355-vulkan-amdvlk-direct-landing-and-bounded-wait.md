---
"@magnitudedev/cli": patch
---

Fix Windows AMD Vulkan (`amdvlk64.dll` / LLPC on RDNA1/RDNA2) GPU hangs (`Kernel_141` TDR) and post-TDR 100% CPU hangs in streamed MoE expert landing (`routed_land` / `routed_round`): convert packed staged tiles directly via `NAME_place` (eliminating the 20 KiB LDS workgroup window, inner-loop barriers, per-item atomics, and `#pragma seismic_inline_calls` / `InlineExhaustive` SPIR-V bloat), read indirect dispatch grid dimensions from `SEISMIC_BUFFER_GRID` instead of `gl_NumWorkGroups`, and bound Vulkan timeline semaphore and fence waits to detect silent driver TDR stalls as `DeviceLost` ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

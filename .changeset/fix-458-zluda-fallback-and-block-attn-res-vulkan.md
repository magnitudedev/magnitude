---
"@magnitudedev/cli": patch
---

Probe required CUDA graph lifecycle operations during CUDA device admission so incomplete CUDA translation shims (such as ZLUDA returning `CUDA_ERROR_NOT_SUPPORTED` 801 on `cuGraphAddKernelNode_v2`) are rejected at discovery time and `devices = auto` cleanly falls back to Vulkan; share `seismic::Charges` directly via `Charges::share()` in `BoundBlockAttnRes` and `BoundRnnDraft` instead of reconstructing from `Contract::ALL` (fixing the `HostRam` missing-entry panic on Windows unified-memory Vulkan iGPUs); and honor `GATHER_LANES` in Vulkan `readout_project_rows_gather_choice` (fixing shortlist-refine qualification failures on Vulkan) (#458).

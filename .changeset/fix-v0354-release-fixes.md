---
"@magnitudedev/cli": patch
---

- Resolve shared-shard Hugging Face repositories (such as `magnitudedev/Qwen4-35B-A3B-Magnitude`) in Explore search and direct URL paste, keep `qwen4` search focused on Qwen4 instead of `4B` models, keep fitting catalog models visible in search when disk space is low, and surface disk-space shortfall notes below Magnitude Picks.
- Fix Windows AMD RDNA1 Vulkan `sampling distribution is nonfinite` errors on short prefills (`M=2..16`) and concurrent requests by replacing `routed_output`'s in-launch arrival join with the vectorized combine dispatch (#716, #863, #864).
- Add Linux AMD APU DRM sysfs VRAM/GTT pool accounting and Linux 7.x `GPUReclaim` clean-cache credit to prevent memory refusals and `amdgpu_vm_validate` crashes (#893, #865).
- Load Windows system GPU libraries (`vulkan-1.dll`, `nvcuda.dll`, `nvml.dll`) strictly from `System32` and harden default DLL search directories to prevent `0xC0000005` crashes from foreign DLLs on `PATH` (#862).
- Rebalance multi-GPU VRAM headroom, asymmetric Rank-0 promotion, and host-tier reclaim across heterogeneous and asymmetric multi-GPU setups (#854, #868, #877).
- Bound tool-schema grammar scratch memory and JSON-schema intersection budgets to prevent runaway auxiliary-process OOM on tool-enabled requests (#892).

---
"@magnitudedev/cli": patch
---

Add runtime Vulkan `float16_arithmetic` and `logical_subgroup_ops` capability probes (automatically falling back to software FP16 when hardware FP16 arithmetic fails bit-exact IEEE-754 verification, and re-running probes automatically when upgrading to a new probe revision on already-measured hosts) and reserve bounded submission/driver headroom on `DEVICE_LOCAL` heaps of multi-heap integrated APUs to prevent `amdgpu_cs_ioctl` OOM (`VK_ERROR_DEVICE_LOST`, #615).

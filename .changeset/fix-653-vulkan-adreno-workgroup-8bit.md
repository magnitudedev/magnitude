---
"@magnitudedev/cli": patch
---

Relax the Vulkan device admission floor so `workgroupMemoryExplicitLayout8BitAccess` is no longer required (only base, 16-bit, and scalar explicit workgroup layout are required, and 8-bit access is enabled in `vkCreateDevice` only when reported supported), remove the unused `seismic_shared_u8` (`uint8_t`) Vulkan group-memory view, and forbid `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR` in the Vulkan SPIR-V contract so Qualcomm Adreno X2-90 and other GPUs lacking 8-bit explicit workgroup layout can pass Vulkan admission and pipeline creation safely (#653).

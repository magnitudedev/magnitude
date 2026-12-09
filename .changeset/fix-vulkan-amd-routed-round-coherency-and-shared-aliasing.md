---
"@magnitudedev/cli": patch
---

Fix Vulkan streamed-MoE (`routed_round` / `routed_land`) qualification byte corruption on Windows AMD `AMD_PROPRIETARY` (`amdvlk64.dll` LLPC) GPUs: add `HOST | HOST_WRITE` synchronization to Vulkan batch/transfer leading barriers, read host-shared `conveyor` buffers via coherent `PhysicalStorageBuffer` loads (`MakePointerVisible | NonPrivatePointer`), eliminate cross-block `WorkgroupMemoryExplicitLayoutKHR` shared-memory type-punning by unifying window writes and `GlslShared` reads on `seismic_shared_u32`, and inline streaming barrier macros (#355).

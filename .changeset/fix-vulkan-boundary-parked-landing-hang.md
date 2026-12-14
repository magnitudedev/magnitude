---
"@magnitudedev/cli": patch
---

Eliminate unnecessary cross-workgroup atomics, device-scope memory barriers, workgroup barriers, shared memory, 64-bit atomics, `gl_WorkGroupID.y/z`, and duplicate `SpecId 0` `OpSpecConstantOp` division from Vulkan boundary-parked `routed_land` and `routed_round` shaders so they match `repack_weight.comp`'s barrier-free, atomic-free, LDS-free execution model, and harden Vulkan bounded timeline waits against post-TDR counter regression and out-of-range (`u64::MAX`) garbage (#355).

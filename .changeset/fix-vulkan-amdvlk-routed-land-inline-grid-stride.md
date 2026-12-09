---
"@magnitudedev/cli": patch
---

Fix Windows AMD Vulkan (`amdvlk64.dll`) routed-expert corruption and stalls by enabling call inlining on `AMD_PROPRIETARY`, replacing the Vulkan two-phase `LANDED` state machine with a uniform scalar grid-stride loop, unifying `routed_land`/`routed_round` onto a single `Workgroup` block with standard `barrier()`, and emitting member-level `devicecoherent` loads (#355).

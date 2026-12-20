---
"@magnitudedev/cli": patch
---

Fix Vulkan `logical_subgroup_ops` probe failure on Intel Arc Battlemage (B580, driver 32.0.101.9261) caused by an IGC codegen bug on `0xdead0000u | SEISMIC_LANE` in the out-of-bounds `subgroupShuffleDown` ternary fallback (#747):

- Replace the ternary `0xdead0000u | SEISMIC_LANE` fallback in `logical_subgroup_ops.glsl` with an explicit `if (SEISMIC_LANE + 5u < 32u)` guard over a plain 32-bit buffer-derived sentinel (`in_u32 + 10000u`), preserving full `subgroupShuffleDown` in-bounds verification and Wave32/Wave64 edge-lane isolation without triggering Intel IGC's 16-bit `gl_SubgroupInvocationID` bitwise-OR miscompile.
- Bump `seismic_vulkan::probe::REVISION` from 7 to 8 so cached revision-7 probe failures from `0.3.44` are invalidated and re-probed automatically on upgrade.

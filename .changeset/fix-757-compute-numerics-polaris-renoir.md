---
"@magnitudedev/cli": patch
---

Fix Vulkan `compute_numerics` probe false failures on AMD Polaris/Renoir Wave64 (`#757`) by aligning both probe stages strictly with Seismic's hardened single-block shared-memory and explicit byte-address BDA kernel contract (bumping `probe::REVISION` to 9), persisting exact compile/mismatch diagnostics on floor-probe failures, and marking floor-disqualified GPUs `Unavailable` in stored measurements so multi-GPU tuning never deadlocks on a failed peer GPU.

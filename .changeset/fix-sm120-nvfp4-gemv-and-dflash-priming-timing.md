---
"@magnitudedev/cli": patch
---

Fix two RTX 5090 (SM120) NVFP4 + DFlash2 decode regressions:
- Exclude one-time `HeadPhase::Priming` launches from `DraftController` round timing in the scheduler and isolate non-switching `TimedLaunch::Entry` launches (Round 1 priming and post-PLD catch-up) from steady-state `draft_costs[generated]` so multi-millisecond prompt-KV priming never poisons DFlash2's `draft_costs[7]` and clamps decoding to `generated=3`.
- Gate Ampere/Ada software-FP4 `KBlockPipe` (`NARROW_KBLOCK` unpaired branch, `NVFP4_KBLOCK`) and NVFP4 `SPLIT_KBLOCKS` in `projection.cuh` with `!FP4_MMA` so SM120 Blackwell hardware FP4 MMA (`FP4_MMA == 1`) keeps its spill-free `DoubleSuper` path without regressing SM 86/89.

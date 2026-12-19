---
"@magnitudedev/cli": patch
---

Speed up IQ2/IQ3 grid-quantized decode and multi-row speculative verification across CUDA and Metal:
- **CUDA (`projection.cuh`, `operator.cuh`, `packets.cuh`, `dense.seismic`)**:
  - Pre-convert 4-lane unsigned-magnitude grid tables (`IQ3_XXS`, `IQ3_S`) in shared memory (`OpBlockPoints`) and remove the obsolete `GEMV_ENTRIES` staging specialization on mixed INT8/grid projections.
  - Unify segmented `GemvResidency` (`gemv_segmented_residency_of`, capping segmented `GemvRecords` at 2 CTAs/SM) so `__launch_bounds__` and every segment's `GroupBarrier` (`FORCED_RES`) share one coherent residency without 64-register local spilling.
  - Gate segmented `gemv16` `__launch_bounds__(256, 2)` on `KSPLIT >= 2` and multi-wave grids (`grid > SMs`), prefetch superblock coefficients ahead of the 4-block inner loop in `gemv_entries_group`, admit 3-CTA/SM wave-3 residency (`ENTRIES_WAVE3`) for single unpaired `GemvEntries`, and raise the non-paired large-K `KSPLIT` default target for `K >= 4096`.
- **Metal (`projection.h`, `operator.h`, `forms.h`, `packets.h`, `dense.seismic`, `metal.decl`, `seismic-lang`)**:
  - Add paired `gemv_matrix_runs_body`, carried local-scale reconstruction (`CARRIED_BIT`), and single-owner FP16 `metal::select` sign decode (`Grid::signed_halves`) for unsigned-magnitude grids (`IQ2_XXS`, `IQ3_XXS`, `IQ3_S`).
  - Add Metal 4 tensor-op `TM=16` exact-scale verification GEMM (`gemm_accumulate_exact` with `SMALL_VERIFY` exactness gate and `SuperblockPacket` 256-column superblock accumulation, 8x fewer F32 flushes without FP16 overflow on large scales).

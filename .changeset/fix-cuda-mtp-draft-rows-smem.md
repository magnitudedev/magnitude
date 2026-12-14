---
"@magnitudedev/cli": patch
---

Fix CUDA `unspecified launch failure (719)` when built-in MTP heads run on models with dense 16-bit (`BF16`/`F16`) `nextn.eh_proj.weight` and `M * S > 16` (#569):

- Declare exact `GemmActiveShape::LAYOUT_BYTES` shared memory in `draft.seismic` for `draft_rows_gemm_small` (73,728 B for BF16/F16 `STAGE_DENSE`, 60,416 B for packed quants, 27,648 B for F32) and `draft_rows_gemm` (65,536 B for BF16/F16 `STAGE_DENSE`, 59,392 B for packed quants, 36,864 B for F32).
- Gate `draft_rows_gemm_small` on `device.shared_bytes_per_group >= 73728` when `CW` is 16-bit dense so 64 KiB-SMEM GPUs (such as Turing `sm_75`) fall through cleanly to `draft_rows_gemm` (65,536 B).

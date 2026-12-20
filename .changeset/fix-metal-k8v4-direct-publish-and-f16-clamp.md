---
"@magnitudedev/cli": patch
---

Fix intermittent non-finite attention decode outputs on Apple Silicon Metal 4 (`attention_decode_k8v4` and `attention_decode_shared`, Issue #718) and clamp BF16 decode query/fresh operands to F16 range:
- Stage `simdgroup_matrix` output fragments through each simdgroup's share of existing threadgroup memory via `simdgroup_store` and publish coalesced rows to `partials` (and `statistics` via lanes `0..7`) in Metal `decode_matrix` (`DIRECT`) and `decode_shared`, eliminating direct `output[...].thread_elements()[0/1]` scattered device stores that intermittently dropped upper-half-simdgroup (`lanes 16..31`, matrix rows `fm = 4..7`) writes on Apple M5 Pro / Metal 4 when active partition counts are high (`active >= 43`, e.g. Nano sparse attention `top_k = 2048` at `SPAN = 32` or 4,096 keys at `SPAN = 64`), leaking stale scratch `partials`/`statistics` into merge.
- Clamp BF16 queries and fresh K/V operands through `prefill_operand<KeyOperand>` (`[-65504.0f, 65504.0f]`) before converting to `half` in Metal `decode_matrix`, `decode_matrix_fresh`, and `decode_shared` so finite BF16 queries with `|q| > 65504` on unnormalized-query (`NQ = 0`) models do not overflow `half` to `±Inf`.

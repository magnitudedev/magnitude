---
"@magnitudedev/cli": patch
---

Fix three multi-GPU (`P >= 2`) speculative MTP execution bugs in `ShardedMeshExecutor`: protect unbound rank-0 optional drafter/vision VRAM (and reclaim streamed expert bank slots on rank 0 before lazy binding) so streamed multi-GPU models no longer OOM on first drafter import; advance chained MTP drafter recurrent/KV state with `OwnedStateAdvance::begin_rows` using `operation.row_count()` / `committed_rows()` / `acceptable_rows()` / `front_rows()` so multi-row chained drafting no longer panics on tape slot bounds or over-advances `head_seq.position()`; and bind static zero `[rows, 2]` `StepInputs.guesses` tensors in sharded streamed FFN graphs when rank 0 builds MTP front-row target graphs.

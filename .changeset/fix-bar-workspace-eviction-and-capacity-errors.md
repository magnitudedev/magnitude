---
"@magnitudedev/cli": patch
---

Fix runtime `bar shared_slot` VRAM exhaustion and unbounded graph cache growth on BlockAttnRes (Inkling 2) and RNN/DSpark drafter models (#370):
- Deduplicate and eagerly materialize BlockAttnRes fused projection weights at bind time with exact certify/prepare/bind parity, eliminating ~46–87 MiB of unbudgeted lazy allocations out of `constants_claim`.
- Pre-allocate a single shared `NativeExecutionArena` and 2-slot reusable `decode_bufs` at `BoundBlockAttnRes::bind`, binding prefill `shared_slot` and `decode_ring` slots via `new_slot_in` (zero standalone runtime `shared_slot` allocations) and removing the unbacked `576 MiB` elastic headroom inflation.
- Replace unbounded `bound_bar.families` accumulation with `BarFamilyCache` eviction across KV layout growths (evicting stale `layer_shapes`, inactive tail prefill families, and LRU-capping decode families) so device memory and recorded CUDA graphs stay strictly O(1).
- Attach arena `runtime_scratch` reserves directly to their owning claim in `Recorded::claim_arena` so graph `scratch` cannot steal `constants_claim`'s reserved floor.
- Apply the same pre-allocated workspace arena, exact budgeting, and KV-aware bounded cache eviction to `native_draft_rnn.rs`, and preserve typed `SubmitError::Capacity` / `RequestError::InsufficientMemory` so capacity refusals never misclassify as `DeviceLost` or unload the model.

author: @thrgreenwald

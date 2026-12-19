---
"@magnitudedev/cli": patch
---

Fix Apple Silicon Metal cross-threadgroup L1 cache coherency in streamed MoE landing launches (`routed_round` and `routed_land`), progressive readout threshold reduction, and FP16 prefill K/V operand clamping (Issue #606):
- Qualify `STREAMING_ATOMIC_WORDS`, `counters`, and `entries` as `coherent(device) device atomic_int *` on Metal and implement `streaming_atomic_load` / `streaming_atomic_store` via coherent L2/SLC RMWs (`atomic_fetch_add_explicit(..., 0)` / `atomic_exchange_explicit`) so non-poller threadgroups never observe stale per-core L1 cache lines for `counters` or cached `(from, to, leads)` `entries` during incremental streamed expert landing, preventing bank seed poisoning and intermittent post-prefill `sampling distribution is nonfinite` errors.
- Qualify `bounds` in `readout_refine_rows` / `progressive::publish` and `counter` in `arrive::last` as `coherent(device) device atomic_uint *` and use coherent L2/SLC RMWs for cross-threadgroup `bounds` read/reset.
- Clamp fresh prefill `keys` and `values` to `[-65504.0f, 65504.0f]` when converting non-F16 activations to `half` operands in Metal `attention.h` (matching `queries`).

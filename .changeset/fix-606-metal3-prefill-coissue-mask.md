---
"@magnitudedev/cli": patch
---

Fix Metal 3 `attention_prefill_k8v4` `COISSUE=1, DIRECT=1` nonfinite prefill bug (Issue #606):
- Guard `prefill_coissue::products` (`inference/engine/kernels/kernels/metal/lib/attention/attention.h`) on masked steps so out-of-range KV slab rows outside `[first, next)` and zero-probability gap rows are never loaded or multiplied (`0.0h * NaN/Inf = NaN`), leaving the unmasked pipelined fast path untouched.
- Guard all remaining Metal `attention_prefill*` value-accumulation paths against unseen tail/gap KV slab rows: `prefill_coissue::recompute` (`prefill_fragments::accumulate_masked`), `prefill_direct::windows` (`seen_mask`), and staged `prefill_windows` / `prefill_tensors` (`prefill_tile_seen`), plus explicit `-INFINITY` score guards before `fast::exp2`.
- Add threadgroup-scope release/acquire fences (`metal::atomic_thread_fence` with `mem_threadgroup`, `memory_order_seq_cst`, `thread_scope_threadgroup`) in `prefill_coissue::publish` and `prefill_coissue::await` for cross-simdgroup visibility between score and product simdgroups (and between 512-column window sibling score simdgroups).
- Floor `CHARGED` in `attention.seismic` and `prefill_window` (`metal/attention_prefill_k8v4.metal`) for `DIRECT`-eligible shapes at small `M` so `SPARE >= 256 + STATE` (`WINDOW >= 256`, `ROUND >= 256`) holds by construction for every `M >= 1` with zero underflow or division by zero.

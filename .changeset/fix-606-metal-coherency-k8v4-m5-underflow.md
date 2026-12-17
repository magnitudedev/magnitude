---
"@magnitudedev/cli": patch
---

Fix non-finite prefill outputs on Metal and across `AffineK8V4` attention: fence host-repointed `ExpertBank` slab growth at `next_unbegun` on Metal (`!plain_loads_read_host_writes`) and load Metal host-written slab address-table entries through `volatile coherent(system)` (`slab::address`/`slab::region`, `routed_land`/`routed_round`), enforce finite F16 decode range in `AffineK8V4` `affine_encode`/`quantize` across all backends (plus Metal BF16->F16 query clamping) so unnormalized BF16 values cannot overflow F16 decode to `±Inf` and trigger `0 * Inf = NaN`, and fix Metal 4 (`SEISMIC_HAS_TENSOR_OPS`) `gemm_tall_run` unsigned underflow when `m_rows < 16` (#606).

---
"@magnitudedev/cli": patch
---

Fix RTX 5090 (SM120) decode regressions and macOS Metal UMA bank-shrink / conveyor lease avalanche regressions:
- Gate the 4x `q`-unroll inside CUDA `KBlockPipe` (`projection.cuh`) off SM120 (`FP4_MMA`) and dense weights, eliminating the +24–44 register spike on paired narrow/wide GEMVs while preserving SM86/89 local block-scale folding.
- Restore `K / P <= 2048` for `KSPLIT == 4` in `dense.seismic` and lower the `GATHER_KSPLIT == 1` occupancy threshold from `4 * device.units` to `2 * device.units` in `routed.seismic` so 170-SM GPUs do not default into 2–4x slower split-K forms.
- Reserve a bounded Wave-2 `recount()` budget slice (`min(budget / 10, 6 s)`) in `Tuner` when provisional `follows` dependants exist so stale dependants still qualify instead of starving into unqualified `CanonicalFallback`.
- Relax `DriftDetector` `cold_to_warm_cliff` from `0.4` to `0.65` while a timing bucket is unproven (`count < COST_SAMPLES`) so a warm second sample evicts a cold first-ever capture before a transient blip can seal an inflated median.
- Exclude synchronous bank-shrink time from `IdleClass` `open_started` rebuild cost and track speculative multi-row `decode_rows` in `Served` for `value_cache` bank valuation.
- Reconcile own live `MTLDevice.currentAllocatedSize` out of `AGXAccelerator` `wire_count` before attributing `others_wired` in `HostGrant::Wired` so own Metal allocations are not double-counted against `execution_reserve()`.
- Remap cold experts into compact scratch slots `0..max_missing` under partial `Placer::Bank` UMA leases in `Scratch::compute_lease_records` / `claim_scratch` so small misses evict `O(missing)` records instead of avalanching across `0..lent`.

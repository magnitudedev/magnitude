---
"@magnitudedev/cli": patch
---

Fix macOS/Metal memory reconciliation errors (`magnitude_memory_reading` / `"Allocation and resident usage could not be reconciled."`), ~40–49% expert bank capping, and N-gram table collapse under desktop memory load (#614):

- Resolve `HostGrant::Wired` unwired shortfalls (`unwired = wired_own - ceiling.wired`) before computing `pageable`, `nonresident`, and `cold_supply` in `memory::ledger::State::read`, so compressed unwired Metal pages (`task_vm_info.compressed`) credit `nonresident` accurately instead of clamping to `0`.
- Default `others_wired` to `0` (not `ceiling.wired`) when `ceiling.wired < wired_own` before any prior `wired_others` reading, preventing our own GPU-wired allocations from halving `wired_grant`.
- Bound `cold_reclaimable` by physical RAM conservation (`immediate_used - resident`) whenever the process holds unwired/pageable resident pages and the OS cannot isolate `own_cold` (macOS), sharing that single-owner reconciliation across `State::cold_supply`, `live_wired_bank_headroom`, and `magnitude hardware` (`merge_resident`).
- Separate disk swap (`HostSample::swap_used`, macOS `vm.swapusage.xsu_used`) from in-RAM compression (`evicted_anon`) so normal macOS in-RAM compression of idle desktop apps under `Normal` pressure does not false-fire `step_compression_harm`, admit reconciled swap-free in-RAM `cold_reclaimable` for elastic Metal caches under `Normal` pressure (while preserving `Warn`/`Critical` vetoes, swap-growth guards, active-decompression thrash protection, and Linux/Windows swap exclusion), trim only the unbacked overshoot on multi-GB growth bursts without double-subtracting (`!step.harmed`), and exclude returning `bank_spare` from `held_non_yielding` so `Experts` shrinks never cascade-crush `CacheKind::Table`.

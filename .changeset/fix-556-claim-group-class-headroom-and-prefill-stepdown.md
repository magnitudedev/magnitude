---
"@magnitudedev/cli": patch
---

Fix persistent `claim_group_class` device memory refusals, un-reclaimed `dev_spare_cache` / prefix state pools, and wide-class eviction livelocks during sustained long-context sessions under tight VRAM (#556):
- Register already-allocated state-pool spare granules via `Ledger::cache_up_to_in_pool` (shrinking both `prefix` and `spare` before growing either) so retained prefixes never strand in `Holding::Pool` as un-reclaimable `dev_spare_cache` when `bank_free() == 0`.
- Admit mandatory 1-place `claim_group_class` through `Ledger::claim_at` (reclaiming all caches including `Prefix` and idle `Drafter` and spending guarantee room once cache is exhausted), return freed blocks from both `HistoryState` and `RecurrentState` pools in hybrid-model state reclaimers, and evict unregistered prefixes hidden inside `RequestSlot` during `grant_state_growth`.
- Step down oversized wide `GroupClass` (`places > 1`) to 1 place inside `ExecutorDomain::provision` on capacity shortfalls, release undersized warm `IdleClass` arenas before upgrading to a larger arena, and step down prefill chunk rows (proactively in `Service::select` / `plan_prompt` and reactively via `Provisioned::ShrinkPrefill`, down to the zero-arena `VERIFY_ROWS` decode floor) so long-context requests succeed instead of returning HTTP 503 when committed KV cache leaves less room than the full prefill arena.

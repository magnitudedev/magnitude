---
"@magnitudedev/cli": patch
---

Fix four streamed multi-GPU (`P >= 2`) inference performance regressions on large MoE models:

- **Step-scoped exchange pulsing & settled bank polling:** Scope `Pulse` beats (both synchronous submission activation and the background `expert-exchange-pulse` thread) to active in-flight step slots (`seq % table.slots()`, skipping multi-lane scratch tables during non-grouped decode), eliminating ~120 ms/tok of pinned-memory thrashing and lock contention at 262K context on both `P = 1` and `P >= 2`, and align `ShardedExecutionOwner::maybe_poll_streamed_banks` with single-GPU `Owner` cadence so settled banks are not re-polled on every token.
- **Full per-rank streamed bank pricing:** Run `measure_tier_copy`, `adopt_volumes`, `finalize_sites`, `BankPricing` / `LoadPricing`, and `WorkerCommand::Reprice` for every sharded rank (and wrap `measure_tier_copy` ledger allocations in `ledgers.changes().back(...)` so fresh GPUs without cached `TierCopy` records do not panic), enabling calibrated PCIe/DMA pricing and `LinkMover` async staging on all ranks.
- **EP expert ownership filtering:** Propagate static per-rank EP `owned_experts` ranges into `HostRecords`, `Directory`, `Telemetry`, `StepKeys`/`Rows`, `Prefetch`, and `LinkMover` so ranks never track, prefetch, or pollute calibration/history with experts owned by peer ranks.
- **Direct HostTier execution & MTP draft hints:** Enable `direct_tier` zero-copy HostTier fallback on `GeneralRouted` (`mode=0` on `front_reads`) and wire `notify_draft_window` / `notify_draft_tokens` across sharded ranks during MTP speculative decoding, eliminating Rank 1 Phase-A DMA stalls and VRAM overflows.

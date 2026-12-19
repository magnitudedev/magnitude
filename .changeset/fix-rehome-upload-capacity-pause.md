---
"@magnitudedev/cli": patch
---

Fix a worker crash (`Unloaded(Internal)`) when background elastic expert-bank rehoming (`execute_rehome`) encounters a transient `Upload` or `DeviceOnly` capacity refusal at zero allocatable headroom:
- Make `DeviceLedgers::with_transient_charges` use non-yielding unclaimed ledger charges (`Ledger::growing_unclaimed`) and add `Estimate::unclaimed_transient_room` so background rehome never silently yields live `Bank`/`Prefix`/`Drafter` cache and releases transient reservations immediately between batches.
- Pre-check `unclaimed_transient_room()` before `from_disk` batches, poll `stop` between regions, and classify typed capacity refusals across all three `execute_rehome` phases (`plan.moved`, `plan.from_host`, `plan.from_disk`) into a structured `RehomeHeadroomBlock` pause instead of poisoning `TierResize::Broken` (while preserving genuine fatal errors such as `DeviceLost` or corrupt artifacts).
- Gate retries in `ExpertBank::can_begin_rehome` on fresh ledger readings and sufficient `unclaimed_transient_room()` so paused rehome neither crashes the worker nor hot-spins.

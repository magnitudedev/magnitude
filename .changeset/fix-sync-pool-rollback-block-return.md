---
"@magnitudedev/cli": patch
---

Fix growth-failure rollback paths leaving rolled-back pool blocks asynchronously charged on the ledger and device until a background drop thread runs:

- Switch `StateStore` growth rollback paths (`rollback_history_growth`, `rollback_provision`, `add_history_slabs`, `add_bank_slabs`) and `StoredTable::resize` partial-growth rollback from asynchronous `Pool::return_freed` to `Pool::return_freed_sync`, ensuring freshly allocated blocks are physically dropped and uncharged before returning `AllocationCapacity` to callers that immediately retry or fall back (such as `GrowthChoice::Preferred -> Minimum` or `retry_with_vram_reclaim`).
- Make `Pool::return_empty_blocks()` drop already-ended empty blocks synchronously (`return_empty(false)`) and schedule `await_owed()` for any empty block still behind an active flight, preserving its infallible zero-GPU-work contract while preventing rolled-back expert-bank blocks from staying pinned under pressure.
- Update `magnitude-state` shrink/return unit tests that assert immediate `tally.held()` reduction to call `Pool::return_freed_sync` (matching the post-`939bc795f` async `Pool::return_freed` contract).

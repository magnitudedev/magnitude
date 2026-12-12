---
"@magnitudedev/cli": patch
---

Fix Apple Silicon Metal elastic expert-bank and auxiliary-table shrink/regrow thrashing (#532, #383):

- Enforce `Estimate::admits_growth()` per holding inside `experts::bank::derived::derive_with_device_reserve` so `BankHolding::Experts` can no longer steal `CacheKind::Table` bytes from `gate_growth` to ratchet forward every ~28 ms while `Boundary::step`'s 1 s macOS `host_statistics64` harm/compression window is open.
- Introduce single-owner `Estimate::startup_bank_room` shared by `ExecutorDomain::settle_bank_after_startup` and `ExpertBank::settle_device_bank_sync`: grows in one pass instead of 50–100 small chunked resizes, deducts already-claimed `CacheKind::Table` records, and reserves `prefill_idle_class_bytes` on unified Metal hosts so startup never overshoots into Request 1's prefill arena only to evict slots and lose `RunStage::Resident` on the first prompt.
- Add a `unit`-wide Schmitt-trigger `elastic_bank_hold_ceiling` (`Estimate::bank_hold_ceiling`) on wired unified Metal stores (`StoreReserveKind::WiredUnified`) for `external_over` shrink derivation and `reclaim_over_bank_ceiling`, reclaim yielding caches before shrinking the bank, defer synchronous `BankHolding::Table` growth until idle (`!serving`), and require partial table growth (`to < sat`) to gain at least `max(block_bytes, block_unit)` so ±18 MB macOS `others_wired` jitter no longer thrashes small embedding tables.
- Scale `Boundary::observe`'s `step_compression_harm` threshold to `step_growth / 2` (floored at `unit / 2`) so 1-slot XNU compressor-refill ratchets under scarcity cap immediately at `step.from`.

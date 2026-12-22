---
"@magnitudedev/cli": patch
---

Fix pressure-yielded adaptive drafters never restoring on partial expert banks (#789):
- Track `yielded_bank_slots` and `restore_bank_reclaim_bytes` in `RuntimeDrafterYield` and credit elastic partial-bank growth above `yielded_bank_slots` (capped to live `CacheKind::Bank` and drafter footprint, and `0` when the bank unlocked `Whole` residency) inside `drafter_fits_without_pressure()` so idle re-probe windows reopen cleanly once non-bank pressure clears.
- Reclaim up to `restore_bank_reclaim_bytes` from `Spare` / `Table` / `Bank` before `claim_growth` inside `try_bind_component(ReservationLane::Head)` (across both parked and unloaded runtime-yield restores) so restoring the drafter shrinks back elastic bank growth without evicting warm `IdleClass` (`GraphSlots`) or `Prefix` caches and without immediately re-tripping `reclaim_over_bank_ceiling`.

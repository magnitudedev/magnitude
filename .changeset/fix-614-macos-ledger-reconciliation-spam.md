---
"@magnitudedev/cli": patch
---

Eliminate leftover macOS/Metal `magnitude_memory_reading` ERROR log spam (`the ledger holds bytes in RAM that the store's use does not`) under unified RAM (#614):

- Unify per-process residency reconciliation into a single owner (`reconcile_own_residency`) shared by `State::read` and `Estimate::reconciled_cold_supply`, crediting exact per-process macOS compression (`task_vm_info.compressed`, `own_reclaimed.exact == true`) against advisory `HostGrant::Wired` (`MTLResidencySet`) allocations even when other apps' IOGPU memory (`others_iogpu`) masks a residency lapse behind `ceiling.wired >= wired_own` (`unwired == 0`).
- Enforce the physical RAM conservation bound (`cold_reclaimable <= immediate_used - (resident + stored)`) unconditionally in `reconcile_unobserved_cold_supply` and `State::cold_supply` (including when `pageable_resident == 0`), preventing 1 s `host_statistics64` snapshot skew and masked-lapse inactive pages from pushing `used < resident` while preserving genuine `accounting_violations` detection whenever `resident > immediate_used`.

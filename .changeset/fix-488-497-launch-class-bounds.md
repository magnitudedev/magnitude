---
"@magnitudedev/cli": patch
---

Fix concurrent launch grouping and single-request head transaction bounds (#488, #497):
- Extract single-owner launch-fit predicates (`draft_admits_launch`, `head_admits_launch`, `shared_head_admits_launch`) shared between graph-class preparation, kernel served-row bounds, and `ExecutorDomain::shares_launch`, preventing banked DSpark/MTP and wide-block DFlash concurrent launches from coalescing into unprepared graph classes (#488).
- Enforce launch-wide row, slot, selection, and exported-logits limits in `ExecutorDomain::shares_launch`, respect remaining row budget for pre-composed parked/pending work in `Service::reserve`, and cap every emitted `Operation::Head` to `max_launch_rows` across `FrontState` and `DrafterState` (#497).

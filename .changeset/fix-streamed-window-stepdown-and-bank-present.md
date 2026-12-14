---
"@magnitudedev/cli": patch
---

Fix two discrete-GPU streamed MoE executor bugs caught during release QA:

- Delegate `BankPaths::Unpriced -> Priced` ceiling promotion in `ExecutionPlanDraft::with_paths` to `bank_ceiling(..., Some(prices))` so priced read-ahead staging cleanly steps down `window_slots` under tight `WeightBound::Cap` / memory limits instead of failing with `PlanError::WeightBound`.
- Initialize `Placer::Tier` `BankRecords` from physically backed `bank.present(index)` instead of `plan.committed_records(index)` in `ExpertBank::watch()`, preventing `SIGABRT` invariant violations during startup settle or elastic growth on discrete CUDA and Vulkan streamed MoE loads.

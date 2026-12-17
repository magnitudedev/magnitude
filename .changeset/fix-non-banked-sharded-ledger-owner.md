---
"@magnitudedev/cli": patch
---

Fix a process-aborting `Changes::begin` ledger-owner panic on multi-GPU (`P >= 2`) models whose weights fit whole-resident without a streamed expert bank (such as Qwen 3.8 Flash Next 180B Q2_0 on 2× RTX 3090 with MTP enabled): retain `DeviceLedgers` unconditionally in `ResidencyStore` and `ResidentTarget` so `ShardedMeshExecutor` always registers execution-thread ledger `Owner` guards across every rank (and verifies lazy rank-0 drafter/vision component loaders share that owned ledger scope).

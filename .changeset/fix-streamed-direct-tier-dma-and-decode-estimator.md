---
"@magnitudedev/cli": patch
---

Fix streamed discrete-GPU decode throughput and estimator accuracy on tight-VRAM GPUs (e.g. RTX 3070 8 GB): route small/direct-tier experts via cost-driven `direct_tier_for_group` + `DecodeDmaMode::BankOnly`, fix `predecessor_selected` GPU completion timestamp and `Compute::wake_noticer` condvar wakeup, and unify streamed decode pricing with a CPU compute Roofline lower bound (#460).

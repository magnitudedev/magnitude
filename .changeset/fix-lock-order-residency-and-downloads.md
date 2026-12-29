---
"@magnitudedev/cli": patch
---

Unify catalog assessment and foreground model-load lock ordering to eliminate `IdleDrip` load stalls, ensure `release_packages` waits for worker retirement before deleting model files, serialize same-repo downloads without starving unrelated repositories or blocking cancellation, drain in-flight expert copy batches cleanly on shutdown, and bound per-volume IO thread-pool admission.

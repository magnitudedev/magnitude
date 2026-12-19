---
"@magnitudedev/cli": patch
---

Fix six stability, tuning, and tail-latency defects caught during overnight verification: keep full Wave-1 tuning budget alongside an additive bounded Wave-2 recount grace slice, make expert bank rehome slot permutation and host fills preemptible in <=16 MiB waves, preempt background measurement room sizing immediately while eliminating redundant ProgramSet builds and spurious IdleClass evictions, eliminate mid-swap HTTP 500s during SwappableRuntime device/root transitions, handle resident/in-flight experts on EP restriction without panicking, and align fused indexer query weights for gated selected-read attention.

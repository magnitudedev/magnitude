---
"@magnitudedev/cli": patch
---

Fix streamed-MoE decode throughput regression on Windows WDDM CUDA and reserve-bounded GPUs by eliminating continuous expert-bank grow/shrink thrashing: enforce `bank_budget` on expert-bank backing, continuously value `PrefixCache` and `GraphSlots` across hold and growth counterfactuals, and evict yielding caches cleanly before growth (#409).

---
"@magnitudedev/cli": patch
---

Restore `StateSlabsInner::protected_steps` preservation during synchronous state-pool reclaim (`shrink_and_return_state_pools` and `grant_state_growth` fallback prefix eviction) while matching `StateSlabs::settle`'s committed room (`unwritten_rows()`) so synchronous `Spare`/`Prefix` reclaim never unbacks live requests' reserved state slabs and never strands uncommitted spare blocks (#556).

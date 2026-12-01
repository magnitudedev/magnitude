---
"@magnitudedev/cli": patch
---

Prevent whole-bank MTP speculative decode from poisoning `T(0)` baseline timings or locking into slower passes by isolating cold/chained/re-anchor timings, accounting for flight-boundary observation overhead, and adding symmetric verify/plain backoff (#322).

author: @thrgreenwald

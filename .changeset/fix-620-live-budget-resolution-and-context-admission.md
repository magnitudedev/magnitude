---
"@magnitudedev/cli": patch
---

Fix live memory adaptation during model preview/load and request-state admission under memory pressure (#620): preserve baseline OS working-set headroom in macOS Metal static budgets, adapt `Auto` context rungs (preserving `Auto` speculative drafters down to 32K before shedding to standalone) when live RAM is below static capacity, stop transient OS memory jitter or elastic boundary caps from blocking mandatory request-state reservations, wait when backed reclaimers are busy between flights, and classify transient live OS shortages as retryable `503 insufficient_memory` instead of permanent `400 context_exceeds_memory`.

---
"@magnitudedev/cli": patch
---

Allow whole-bank resident MoE loads without a `StreamedVerifyPrior` to settle and periodically probe plain decode (`V(1)`) in `DraftController`, and batch `StreamedTable` missed-row gathers into a single multi-offset reader request per step.

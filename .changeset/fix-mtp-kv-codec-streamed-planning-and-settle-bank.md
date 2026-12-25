---
"@magnitudedev/cli": patch
---

Use the target KV codec (`AffineK8V4`) for causal MTP drafter attention across state layout, program planning, and assessment; retain the streamed embedding fallback for chained MTP; cap `max_drafting_slots` on streamed banks for all drafting methods; and reject infeasible mandatory bank floors directly in `settle_bank` / `settle_bank_at` before `budget.room` can saturate to zero.

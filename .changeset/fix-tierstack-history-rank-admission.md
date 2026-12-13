---
"@magnitudedev/cli": patch
---

Fix `TierStack::finish_step` half-life lock-in on working-set shifts (`experts::reuse::history`): gate simulated heap eviction/admission on `HistoryRank` so `h = ∞` no longer falsely records zero misses for lower-ranked entering experts and stalls VRAM expert promotions after topic/request shifts.

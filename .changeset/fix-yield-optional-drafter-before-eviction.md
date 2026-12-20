---
"@magnitudedev/cli": patch
---

Yield runtime-yieldable optional drafters (such as auto-bound DFlash2 / adaptive MTP) under device memory pressure before detaching warm prompt-group `IdleClass` (`CacheKind::GraphSlots`) buffers or evicting retained KV prefix cache (`CacheKind::Prefix`), while preserving explicitly user-pinned fixed draft budgets (`DraftWidths::Fixed`) and gating idle re-probe on headroom so tight VRAM caps avoid oscillation.

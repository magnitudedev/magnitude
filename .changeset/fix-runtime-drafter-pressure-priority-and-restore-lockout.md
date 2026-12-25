---
"@magnitudedev/cli": patch
---

Keep speculative drafters active under runtime memory pressure on elastic MoE models across 12–32 GB VRAM by shrinking elastic `CacheKind::Bank` slots above `floor`, stepping down optional multi-place prefill classes, and using transient `ParkReason::Prefill` before considering `ParkReason::RuntimeYield`, and prevent one-way permanent idle restore lockout when the expert bank grows into a pressure-yielded drafter's freed VRAM (`Whole` or `Partial`).

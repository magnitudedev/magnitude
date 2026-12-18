---
"@magnitudedev/cli": patch
---

Fix a planner panic (`invariant violated: a pass of PassLaunches(...) certifies to other bytes than it is priced at`) when loading streamed MoE models on 8 GB discrete CUDA GPUs at long contexts (e.g. `Qwen3.8 Flash Next Q2_0` at 64K–96K context on an RTX 5060):
- Key `StructuralCharge`'s cached load terms on the full `PreparedLoadKey` (including bank `ceiling`, `prefill_stage`, `sites`, `paths`, `places`, `window_slots`, `conveyor_records`, and shortlist) rather than `(slots, host_slots)` alone so tightening `effective_ceiling` across the 32-slot `vram_stage` threshold never returns stale `vram_stage_bytes()`.
- Route `StructuralCharge::at_pass` and `StructuralCharge::reusing_non_target` through the single-owner `StructuralCharge::with_graph` constructor (preserving `budget` and re-certifying drafter bounds when `pass_chunk_div` changes), eliminating field drift between pass-ladder pricing and `settle_bank_at` certification by construction.
- Include `may_hold_homes`, `places`, `mapped_bank`, `vram_stage_bytes`, and `sites` in `BankChargeKey` so `HeldCharges` never collides across structural bank transitions.

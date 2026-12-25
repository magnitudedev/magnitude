---
"@magnitudedev/cli": patch
---

Unify engine memory planner relaxation and phase-charge accounting: share the single-owner relaxation ladder (`drafting_slots_ladder`, `prefill_rows_ladder`, `decode_rows` cap, and `with_streamed_embedding`) between load placement and assessment, charge Phase B1b drafter head loading against `target_floor_dev` (and import the head before elastic bank growth), derive `device_overhead_bytes()` directly from `PhasePeaks` without disjoint head+vision weight underflow, and fall back to unload-on-vision when host RAM limits `head_park_host`.

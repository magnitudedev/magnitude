---
"@magnitudedev/cli": patch
---

Fix cold-cache tuning discovery starvation across large models and the SM120/SM121 `nvfp4g16@mma16` routed experts canonical default:
- Calibrate `Stage::Discovery` pricing in `inference/engine/executor/src/native/tuning/allocation.rs` against actual observed discovery time (separating wholly unpriced Point-0 discovery from zero-residual tail points and scaling under-priced priced discovery), account for active search-piece cost (`search_floor`) when ranking discovery against `Stage::Form`/`Stage::Measure` so high-share units complete and promote instead of starving in breadth-first discovery, and reset parallel-contended mandatory `census` compile observations (plus exclude `FormationClass::Kept` cache lookups from `Work::forming.unpriced`) so compile-cost outliers cannot strand unused tuning budget.
- Default stacked `nvfp4g16@mma16` `routed_experts` to `INT8 = 0` (`OPERAND = 0`) on `FP4_MMA` CUDA devices (SM120/SM121) while keeping `INT8 = 1` in the tuning search space and preserving SM86/SM89 defaults, cutting canonical `routed_experts [nvfp4g16@mma16]` latency on GB10 SM121 by 1.52× (`16,937.8 µs -> 11,142.7 µs`) and bumping `SEARCH_VERSION` to `49`.

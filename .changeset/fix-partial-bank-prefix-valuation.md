---
"@magnitudedev/cli": patch
---

Restrict `prior.decode_steps()` eviction-defense valuation in `ExecutorDomain::value_cache` strictly to whole-resident (`RunStage::Resident`) expert banks so partial streamed MoE banks with a warm host RAM tier price `Prefix` eviction on per-turn `prefix_bank_uses` and stop wiping deep active prefix caches.

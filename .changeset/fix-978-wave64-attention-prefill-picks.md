---
"@magnitudedev/cli": patch
---

Fix `attention_prefill_picks` violating the Vulkan kernel contract on Wave64 GPUs when `KS > 0` by replacing early `return;` exits inside `PREFILL_PICKS_INLINE`'s `do { ... } while (false)` macro with structured `if` blocks, and fix `uniformity::Analysis::steering` to report the lane-varying loop branch when preceded by a subgroup-uniform branch ([#978](https://github.com/magnitudedev/magnitude/issues/978)).

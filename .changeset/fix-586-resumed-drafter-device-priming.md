---
"@magnitudedev/cli": patch
---

- Fix ~14× prompt-processing slowdown when resuming from a post-generation prefix cache checkpoint (such as multi-turn agent loops replaying unchanged assistant `reasoning_content`) with DFlash / DFlash2 or MTP speculative drafters (#586).
- Flush any trailing host drafter rows (`pending` / `OpenFeature::Host`) before resumed prompt prefill begins and preserve on-device priming across skipped drafter rounds (`skipped > 0`) for DFlash, MTP, and fronting MTP across all backends (#586).

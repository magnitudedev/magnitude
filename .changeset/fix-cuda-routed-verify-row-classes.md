---
"@magnitudedev/cli": patch
---

Make CUDA routed MoE verification rows bit-identical to one-row decode, so drafting at temperature 0 returns the greedy answer whatever draft width the adaptive controller picks: the gathered launches read the per-choice `KSPLIT` and are `alike` the `choice` and `summed` launches (`GATHER_KSPLIT` removed).

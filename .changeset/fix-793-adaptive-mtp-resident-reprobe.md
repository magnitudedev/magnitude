---
"@magnitudedev/cli": patch
---

Fix adaptive speculative drafting on unbanked/resident models getting permanently locked into plain decode after warm-up: enable bounded exponential verify/draft re-probing (`64 -> 128 -> 256 -> 512` rounds) on resident targets, prevent proven-slow wider MoE widths from suppressing unproven narrower widths such as `V(2)`, allow modest (>5%) re-probe speedups to confirm immediately, and expire pre-yield timings when restoring yielded non-fusing drafters (#793).

---
"@magnitudedev/cli": patch
---

Admit CUDA CE DMA H2D VRAM raw staging for partial elastic expert banks and tighten unreachable `bank.ceiling` bounds to physically reachable device memory so streamed MoE models do not silently disable CE DMA or over-reserve unreachable home-slot ceilings (#413).

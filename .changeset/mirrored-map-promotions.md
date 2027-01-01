---
"@magnitudedev/cli": patch
---

Fixed a rare wrong answer on NVIDIA cards when a MoE model doesn't fit in VRAM: an expert moved back to VRAM while a prompt was being read could be left out of it.

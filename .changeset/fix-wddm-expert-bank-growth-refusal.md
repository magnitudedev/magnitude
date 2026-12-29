---
"@magnitudedev/cli": patch
---

Fix per-token expert-bank growth-refusal warning storms on tight-VRAM Windows (WDDM CUDA) GPUs by tracking per-pool block headroom accurately and avoiding futile retry loops when idle cache yields no space.

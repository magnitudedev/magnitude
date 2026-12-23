---
"@magnitudedev/cli": patch
---

Fix GLM-5.3-Flash failing to load on 3, 5, 6 or 7 CUDA GPUs by giving every GPU whole groups of four recurrent value heads.

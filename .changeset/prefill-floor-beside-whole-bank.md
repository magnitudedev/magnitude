---
"@magnitudedev/cli": patch
---

Mixture-of-experts models that just fit in GPU memory no longer read a prompt 16 tokens at a time when the memory left beside them runs out.

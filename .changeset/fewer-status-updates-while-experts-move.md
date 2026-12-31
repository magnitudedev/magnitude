---
"@magnitudedev/cli": patch
---

Mixture-of-experts models that fit in GPU memory and RAM together use less CPU while generating: an expert moving from the GPU to RAM no longer counts as on disk, which refreshed the model's status with every move.

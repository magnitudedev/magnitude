---
"@magnitudedev/cli": patch
---

Mixture-of-experts models that almost fit in GPU memory no longer read experts from disk when several requests run at once: their RAM copy is filled at load.

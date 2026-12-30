---
"@magnitudedev/cli": patch
---

Mixture-of-experts models that almost fit in GPU memory no longer read experts from disk when several requests run at once: RAM holds the experts the GPU has no room for.

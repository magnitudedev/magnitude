---
"@magnitudedev/cli": patch
---

A small RAM copy is enough for a mixture-of-experts model that almost fits in GPU memory: experts leaving the GPU are copied to RAM instead of being read from disk again.

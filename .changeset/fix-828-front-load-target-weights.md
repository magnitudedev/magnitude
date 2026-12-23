---
"@magnitudedev/cli": patch
---

Front-load oversized target weights (such as large vocabulary output heads) ahead of sequential weight import so transient device upload buffers no longer stack on top of resident weights, letting models like Glimmer 1.5 30B IQ3_XXS fit at 32K–96K on 12 GB GPUs (#828)

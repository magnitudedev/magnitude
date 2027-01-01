---
"@magnitudedev/cli": patch
---

Add `inference.cpuExperts` to `config.json`: `false` keeps the experts of a model larger than VRAM off the CPU, so equal requests at temperature 0 get equal answers.

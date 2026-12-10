---
"@magnitudedev/cli": patch
---

Bump `SEARCH_VERSION` from 47 to 48 to invalidate poisoned on-disk `ReferenceFallback` tuning cache records written by `0.3.20..0.3.23` prior to #417 (`412b2d975`), so affected users recover automatically on upgrade without manually clearing their kernel cache (#417).

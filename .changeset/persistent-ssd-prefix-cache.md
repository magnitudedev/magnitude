---
"@magnitudedev/cli": patch
---

Add an opt-in persistent SSD prefix checkpoint cache (`MAGNITUDE_PREFIX_CACHE_ENABLE=1`) with lazy flush (RAM eviction spill, idle debounce, graceful shutdown, and repeated-anchor persistence), compute-cost admission gating, global cross-model disk budget with value-aware eviction and TTL, free-space reserve floor protection, macOS APFS backup exclusion, and full `cache_salt` partition isolation.

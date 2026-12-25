---
"@magnitudedev/cli": patch
---

Fix startup catalog assessment RSS explosion during execution-plan relaxation: prune impossible relaxed rungs in O(1) using exact non-relaxable weight/state floors and step-specific deficit bounds before materializing Seismic graphs, build only the single form needed (`WholeStreamable`, `StreamedBank`, or `ResidentOnly`) without constructing unused whole/banked siblings, bound and evict transient `CONTEXT_BOUNDS_TARGET_CACHE` entries on `StructuralCharge` drop, and store transient relaxed rungs inside `ContextBoundsCacheScope` instead of retaining them permanently on `RelaxedFloorCache`.

---
"@magnitudedev/cli": patch
---

Fix idle `VisionGraphPool` slots leaking as unreclaimable component memory across image resolution classes and on vision unload/reclaim, and price max-class vision graph execution workspace/output in `Phase B2-Vision` assessment and startup vision headroom ([#416](https://github.com/magnitudedev/magnitude/issues/416)).

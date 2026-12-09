---
"@magnitudedev/cli": patch
---

Eliminate Desktop Chat cold-start flash and model-selector jitter by holding the startup loading skeleton until installed models finish initial assessment and servable models catch up, without ever blanking an already-settled chat view.

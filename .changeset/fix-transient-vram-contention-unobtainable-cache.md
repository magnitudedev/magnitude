---
"@magnitudedev/cli": patch
---

Fix transient VRAM contention during standing kernel measurement permanently caching `Record::Unobtainable` across restarts by preserving structured capacity-refusal provenance, releasing attempt markers and emitting `MeasureFailure::Busy` when `required <= physical_capacity`, and waking backed-off measurement retries immediately when `models load` is requested (#448).

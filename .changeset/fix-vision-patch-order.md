---
"@magnitudedev/cli": patch
---

Reorder vision patch pixels through `spatial.patch_order()` before running the vision tower so windowed vision encoders (such as Muse Glimmer 1.5) match the tower ordering assumed by their spatial controls and inverse `merge_order`, fixing garbled multimodal image perception.

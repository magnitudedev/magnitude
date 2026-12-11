---
"@magnitudedev/cli": patch
---

Log each inference worker line at the level the worker wrote it at instead of always as a warning, so `RUST_LOG` filters worker output (#415).

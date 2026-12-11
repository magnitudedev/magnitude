---
"@magnitudedev/cli": patch
---

Size Metal grouped routed-expert `tables` scratch by `min(max(E, X), B)` rather than `min(E, B)` so bounded-window streamed prefill (`window_slots < widest`) with `PACK` or `INT8` forms does not overflow `tables` into adjacent `NativeGraph` workspace buffers and corrupt activations into non-finite logits.

---
"@magnitudedev/cli": patch
---

Fix synchronous state-slab reclaim wiping live request reservations during tight-VRAM prefill admission (preventing spurious HTTP 503 `Overloaded` / `StateRows` refusals on RTX 4090 Q4_K_M + DFlash2) and eliminate ~8.8 ms/round streamed-decode CPU stalls in `observe_memory` (`StreamedLayers::step_seconds` zero-map live fast path and unified memoized `DecodePriceCache`).

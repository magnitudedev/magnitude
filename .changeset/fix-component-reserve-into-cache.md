---
"@magnitudedev/cli": patch
---

Fix startup invariant panic (`Claim::into_cache`) on RNN DSpark drafters (e.g. `inkling-2-small:gguf:iq2`) by stripping intentional unallocated runtime-scratch reserves (`reserved_floor`) when an optional component idles into cache and restoring them via `Claim::restore_reserve` when re-activated.

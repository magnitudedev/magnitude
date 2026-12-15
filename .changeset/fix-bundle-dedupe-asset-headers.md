---
"@magnitudedev/cli": patch
---

Store each `#line`-delimited piece of native kernel assets once in the checked bundle, instead of repeating every inlined header per kernel, shrinking the engine binaries.

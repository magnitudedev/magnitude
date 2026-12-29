---
"@magnitudedev/cli": patch
---

Defer `GatheredTable` second-level scale port registration until a scaled reader requests it, preventing unbound absent-scale constant ports in `stored_rows` (`NGramInput` / PLE / Engram) and `draft_rows` (`native_head`) graphs on Metal when all projections carry real scales and packing bounds (fixes #985).

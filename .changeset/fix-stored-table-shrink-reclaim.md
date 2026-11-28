---
"@magnitudedev/cli": patch
---

Fix quadratic slot-reclamation stalls and watchdog timeouts in `StoredTable` after banked table shrink via lock-free slab backing mirrors, O(1) unbacked-record clock skipping, cached timeline reads, and wait-free record/byte census queries.

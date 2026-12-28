---
"@magnitudedev/cli": patch
---

Floor `tier_copy_dma` `prefill_wait_progress` watchdog probes at `UNPRICED_PROGRESS` (60 s) so long-context prefill GPU compute does not false-positive against `Answers::longest` host I/O bounds (#972), and log `device_free_bytes` and `device_evictable_bytes` separately in the `"loaded"` memory record to disambiguate unallocated room from evictable cache (#865).

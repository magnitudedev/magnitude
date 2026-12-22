---
"@magnitudedev/cli": patch
---

Close the Metal prefill stall watchdog blind spot, size multi-place Metal command buffers cleanly, reduce idle worker poll CPU spin, and bound worker status timeouts and macOS exiting/zombie (`?E`) worker recovery so stalled Metal sessions fail fast and recover cleanly (#807)

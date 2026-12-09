---
"@magnitudedev/cli": patch
---

Shed excess inference API load with 503 past 16 concurrent requests instead of queueing unbounded work.

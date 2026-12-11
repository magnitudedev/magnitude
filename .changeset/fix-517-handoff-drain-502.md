---
"@magnitudedev/cli": patch
---

Drain in-flight inference requests before tearing down the local gateway on Headless <-> Desktop handoffs and cooperative stops, close HTTP listeners before stopping the inference engine so active requests do not fail with HTTP 502, and preserve resident local models across both Headless -> Desktop and Desktop -> Headless handoffs.

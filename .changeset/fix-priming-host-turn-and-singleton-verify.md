---
"@magnitudedev/cli": patch
---

Fix detached drafter priming latency leaking onto Round 1 verification (`host_turn` now opens only when a flight returns bindings) and add budgeted singleton verification confirmation probing in the adaptive draft controller so a single transient latency spike on a resident target can no longer permanently clamp draft verification width.

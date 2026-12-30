---
"@magnitudedev/cli": patch
---

Fix grammar binding failures (50,000-item mask limit) and production `derivre` simplification aborts for tools with unconstrained nested JSON values or overlapping `anyOf` branches (e.g. `{"anyOf": [{}, {"type": "null"}]}` or `anyOf` mixing closed and open objects/arrays) on NemoChonk, Qwen3/Qwen4, and other templates (#996).

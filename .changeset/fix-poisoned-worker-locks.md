---
"@magnitudedev/cli": patch
---

Recover the outbound and signal locks of the worker session from poisoning instead of failing every agent: a panic in one worker thread no longer unloads the model for every session (#441).

---
"@magnitudedev/cli": patch
---

Issue every read of a routed_combine row before its first use, so CUDA prefill no longer waits for the expert rows one by one.

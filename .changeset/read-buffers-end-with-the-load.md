---
"@magnitudedev/cli": patch
---

Models whose reads from disk end with loading no longer keep up to 128 MB of read buffers in RAM while they serve.

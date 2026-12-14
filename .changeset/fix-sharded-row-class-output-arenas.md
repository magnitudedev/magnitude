---
"@magnitudedev/cli": patch
---

Share colored row-class output arenas across sharded multi-GPU layers instead of allocating per-layer output slots (cutting M=512 prefill VRAM by ~44× on deep HyperConnections models), preserve prefill growth reserve across cached row classes, and map unrecovered sharded VRAM refusals to retryable HTTP 503 capacity errors.

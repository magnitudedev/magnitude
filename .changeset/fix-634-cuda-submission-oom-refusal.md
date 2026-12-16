---
"@magnitudedev/cli": patch
---

Classify CUDA stream, copy, and transfer `CUDA_ERROR_OUT_OF_MEMORY` failures as capacity refusals (`DeviceRefused`) instead of submission errors, and drain partial copy-only ordered moves on failure so pool block vacation defers cleanly under memory pressure instead of panicking cache reclaim (#634).

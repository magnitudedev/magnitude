---
"@magnitudedev/cli": patch
---

Fix Linux discrete CUDA double-subtracting competing GPU memory (`others`) in `bank_budget` by removing the stale global `CudaCtxTrack` reserve tracker and using the pure capacity-derived elastic headroom `(capacity / 32).clamp(256 MiB, 512 MiB).min(capacity / 4)`, restoring full VRAM utilization and dynamic bank growth when external GPU memory frees (#431).

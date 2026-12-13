---
"@magnitudedev/cli": patch
---

Allow pinning the inference engine loopback bind port via `MAGNITUDE_ENGINE_PORT` or `inference.enginePort` in `config.json` (defaults to `0` for an ephemeral port, #540).

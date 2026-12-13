---
"@magnitudedev/cli": patch
---

Surface typed CUDA admission rejection diagnostics across server logs, `--devices-config`, `PUT /api/v1/hardware/devices`, and `magnitude hardware`, accept backend names (such as `"cuda"`) in custom device configuration, preserve PTX JIT error logs in the CUDA graph support probe, and update the probe kernel PTX target from legacy `sm_50` to the `sm_80` baseline (#549).

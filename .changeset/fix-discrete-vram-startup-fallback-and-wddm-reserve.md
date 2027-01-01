---
"@magnitudedev/cli": patch
---

Restore elastic KV startup fallback for dense models on discrete GPUs (#1031, #1054) and right-size the live Windows WDDM dense resident VRAM reserve (`384–512 MiB` instead of `1 GiB`) so 6 GB Windows laptops and 16 GB Linux/Windows GPUs admit dense models without unnecessary out-of-VRAM refusals while preserving Shared GPU Memory protection and the full `1 GiB` reserve for streamed MoE banks.

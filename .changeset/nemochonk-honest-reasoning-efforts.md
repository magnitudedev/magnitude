---
"@magnitudedev/cli": patch
---

Stop synthesizing a `[THINK][/THINK]` prefill for `enable_thinking: false` on Mistral v15 (NemoChonk) templates so reasoning discovery honestly reports their native `["low", "high", "max"]` efforts and returns `CannotDisable` when reasoning is disabled, while preserving older Ministral 3 behavior.

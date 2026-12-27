---
"@magnitudedev/cli": patch
---

Gate `stray_reasoning_close` strictly on `reasoning_closed_in_prefix` in the `lfm2`, `kimi-k2`, `qwen3-coder`, and generic autoparser native chat parsers so fixed-thinking templates that ignore `enable_thinking` (such as `LFM2.5-1.2B-Thinking` and `Kimi-K2-Thinking`) no longer produce a distinct parser on `enable_thinking: false` or falsely report a disabled `"none"` reasoning mode (#918).

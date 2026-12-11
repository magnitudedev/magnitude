---
"@magnitudedev/cli": patch
---

Eliminate reasoning/content grammar ambiguities across the differential autoparser (`GLM-5.3-Flash`, `Laguna-S-2.1`, `Qwen3`, delimiter-only templates) and the `Ministral 3`, `MiniMax-M3`, and `DeepSeek` specialized parsers so recursive tool schemas (such as `"arguments": {"type": "object"}`) certify with zero character-level lexemes instead of degrading to character-level Earley rules and overflowing llguidance's 50,000-item mask limit ([#512](https://github.com/magnitudedev/magnitude/issues/512)).

---
"@magnitudedev/cli": patch
---

Consume optional stray leading reasoning-closing tags (such as `</think>`, `[/THINK]`, `<ctrl2>`, `</mm:think>`, `<channel|>`, or template-specific end-of-thought tags) when `enable_thinking` is disabled across the native PEG parsers (`chat-auto-parser-generator`, `qwen3-coder`, `ergo`, `ministral3`, `lfm2`, `minicpm5`, `deepseek`, `gemma4`, `minimax-m3`, `kimi-k2`) so stray closing tags no longer leak into `content` or break tool/JSON-schema parsing, while preserving streaming monotonicity, leading whitespace on normal replies, mid-content literal mentions, and `enable_thinking: true` behavior.

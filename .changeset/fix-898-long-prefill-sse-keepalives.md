---
"@magnitudedev/cli": patch
---

Emit periodic protocol-level SSE keepalive frames every 30s during long prefills across OpenAI Chat Completions, Anthropic Messages, and OpenAI Responses endpoints so streaming clients do not drop idle connections before first token (#898, #742).

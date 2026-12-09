---
"@magnitudedev/cli": patch
---

Propagate server shutdown to inference serving streams (Chat Completions, Responses HTTP/WebSocket, and Anthropic Messages) and bound `runtime.shutdown()` with a 10-second deadline (#433).

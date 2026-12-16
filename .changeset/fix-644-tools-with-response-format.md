---
"@magnitudedev/cli": patch
---

Support combining `tools` with `response_format` (`json_schema` and `json_object`) on `/inference/v1/chat/completions` and `/v1/responses` across all chat template handlers and the generic autoparser, composing `tool_calls | response_format` under `tool_choice: auto`, enforcing tool calls under `required`, and guarding output schema conformance on tool-call turns (#644).

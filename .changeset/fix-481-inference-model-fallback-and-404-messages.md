---
"@magnitudedev/cli": patch
---

Resolve omitted, generic (`local-model`, `local`, `default`, `auto`), and third-party harness model names (`claude-*`, `gpt-*`, etc.) on OpenAI (`/inference/v1/chat/completions`, `/inference/v1/responses`), Anthropic (`/inference/anthropic/v1/messages`, `/inference/anthropic/v1/messages/count_tokens`), and standalone engine endpoints to the currently active (loaded/loading/incoming) model — or to the sole servable installed model when none is loaded — while keeping explicit `hf:` / `local:` and catalog legacy model IDs strict, echoing the resolved canonical model ID in responses, and fixing HTTP 404 `model_not_found` error messages that previously echoed only the raw model name instead of explaining the failure and listing loaded/available models ([#481](https://github.com/magnitudedev/magnitude/issues/481)).

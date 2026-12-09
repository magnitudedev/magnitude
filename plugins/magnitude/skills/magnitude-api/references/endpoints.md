# Magnitude inference endpoints

Source of truth: https://docs.magnitude.dev/api/endpoints and https://docs.magnitude.dev/api/overview.

All paths are relative to `http://127.0.0.1:10100` (or the server address when network access is on).

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns `200` when the service is ready |
| `GET` | `/inference/v1/models` | List models available for inference |
| `POST` | `/inference/v1/chat/completions` | OpenAI Chat Completions (JSON or streaming) |
| `POST` | `/inference/v1/responses` | OpenAI Responses (JSON or streaming) |
| `POST` | `/inference/anthropic/v1/messages` | Anthropic Messages (`max_tokens` required) |
| `POST` | `/inference/anthropic/v1/messages/count_tokens` | Count input tokens for an Anthropic-format request |

## Anthropic Messages example

```sh
curl http://127.0.0.1:10100/inference/anthropic/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "MODEL_ID",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain prompt caching in one paragraph."}]
  }'
```

Use a current `anthropic-version` header as required by your client. The generated text is in
`content[0].text`. Supported inputs and features depend on the model; the application keeps
conversation history and executes any tools the model requests.

The API provides inference only. Download and manage models with the Magnitude app or the
`magnitude` CLI (`magnitude models …`).

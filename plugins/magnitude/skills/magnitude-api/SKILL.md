---
name: magnitude-api
description: Point OpenAI-compatible or Anthropic-compatible apps and agents at Magnitude's local inference API on port 10100, including remote/network access. Use when configuring custom base URLs, API keys, model IDs, or non-listed harnesses.
---

# Magnitude local API

Magnitude serves an HTTP inference API on port `10100` while Desktop or `magnitude serve` is running.
Supported harnesses use **Connections** / `magnitude connections connect`. Any other
OpenAI-compatible or Anthropic-compatible client can use the API directly.

Keep Magnitude running. Model IDs must be exact IDs from the models endpoint; display names are not
accepted. Magnitude loads a model on the first request, which takes longer than later requests.

## Base URLs (this computer)

| Client type | Base URL |
| --- | --- |
| OpenAI-compatible | `http://127.0.0.1:10100/inference/v1` |
| Anthropic-compatible | `http://127.0.0.1:10100/inference/anthropic` |

Clients append their own paths (`/chat/completions`, `/v1/messages`, …). If a client asks for a full
endpoint URL instead of a base URL, use the paths in `references/endpoints.md`.

API key on this computer: none required. If the client insists on a value, any value works.

## List models and call chat

```sh
curl http://127.0.0.1:10100/inference/v1/models

curl http://127.0.0.1:10100/inference/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MODEL_ID",
    "messages": [{"role": "user", "content": "Explain prompt caching in one paragraph."}],
    "max_tokens": 256
  }'
```

Streaming: add `"stream": true` (and `-N` with curl). Anthropic Messages require `max_tokens`; see
`references/endpoints.md`.

Opening `http://127.0.0.1:10100` opens the Magnitude app; `http://127.0.0.1:10100/inference` shows a
short text summary of these paths. Health: `GET /health`.

## Other devices, containers, WSL

1. On the server, enable network access (Desktop **Settings → Network**, or edit
   `~/.magnitude/config.json` — see `magnitude docs remote-access` and
   https://docs.magnitude.dev/api/network-access).
2. Allow inbound TCP `10100` on the firewall if needed.
3. Replace `127.0.0.1` with the server address. Send the configured API key as
   `Authorization: Bearer KEY` or `x-api-key: KEY`.
4. Network access exposes the inference API; to open the browser app from another computer, use an
   SSH tunnel as documented under remote access.

## Custom OpenAI-compatible providers inside Magnitude

To expose an external Chat Completions endpoint alongside local models, configure `providers` in
`~/.magnitude/config.json`. Schema and examples: `magnitude docs custom-endpoints`.

## Supported one-click harnesses

Prefer Connections when the agent is one of: `pi`, `opencode`, `hermes`, `openclaw`, `codex`,
`claude-code`, `oh-my-pi`, `cline`. Use this skill for everything else, or when the user wants raw
HTTP / SDK configuration. Product skill for the CLI: `magnitude`.

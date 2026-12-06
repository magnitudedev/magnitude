---
"@magnitudedev/cli": patch
---

Add per-model configurable context windows across the inference engine, CLI, Desktop app, and coding harness integrations, plus live compaction and routing fixes for Codex and Hermes:
- Allow pinning each local model to a specific context window or leaving it on Automatic (`magnitude models context <model> <auto | size>` and the Desktop Models context picker), with real-time per-tier memory, speed, drafter, and MoE residency previews across the half-step context ladder (including tight-fit contexts below 32K) and zero-disruption reload on active streams.
- Automatically resync all connected coding harnesses (Claude Code, Codex, OpenCode V1/V2, Pi, Hermes, Oh My Pi, Cline, OpenClaw) whenever a model's served context window or fitting model set changes.
- Support Codex `0.173.0+` / `0.174.0` `responses_compaction_v2` (`compaction_trigger`, `compaction` output items, replay closure, mid-conversation `developer`/`system` messages, WebSocket history reset, and local-to-OpenAI compaction portability in the Codex proxy).
- Add a dedicated `/inference/v1/proxies/hermes` proxy exposing local models under `magnitude-local/<id>` so Hermes `v0.23.6+` routes directly to Magnitude without `hf:`/`local:` provider-alias hijacking while preserving per-model `context_length` and `reasoning_overrides`.

author: @thrgreenwald

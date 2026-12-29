---
"@magnitudedev/cli": patch
---

Stop pinning `agent.reasoning_overrides` for reasoning-capable models in Hermes so Hermes's global `agent.reasoning_effort` and user-authored per-model overrides apply cleanly, while keeping `"none"` overrides only for non-reasoning models.

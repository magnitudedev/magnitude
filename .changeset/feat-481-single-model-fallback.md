---
"@magnitudedev/cli": patch
---

Resolve unmatched non-canonical serving model names (such as `local-model`, `default`, or `auto`) to the single active (`Ready`/`Loading`) model instance or sole installed local model on inference and host-chat routes, and list available local model IDs in `model_not_found` errors (#481).

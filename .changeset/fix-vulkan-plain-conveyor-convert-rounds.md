---
"@magnitudedev/cli": patch
---

Decouple Vulkan expert-bank prefill convert rounds (`round_records`) from `decode_rows` and bound `window_rounds <= 8`, eliminating the 0.5–5 GiB Vulkan `GraphCost::Chunked` Plain VRAM floor explosion and restoring `plain_floor <= drafted_floor` monotonicity on MoE models.

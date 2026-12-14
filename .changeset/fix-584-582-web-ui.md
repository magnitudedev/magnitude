---
"@magnitudedev/cli": patch
---

- Fix multi-GPU memory limits with a shared `vram` cap in `config.json` so setting one GPU to **Auto** and clicking **Apply** clears the shared `vram.maxBytes` fallback while preserving per-GPU caps on the remaining GPUs (#584).
- Preserve image, text, and PDF attachments (including image-only messages) when clicking **New chat** under a `context_length_exceeded` error, carrying over in-memory uploads or reloading stored attachments into the new chat composer draft (#582).

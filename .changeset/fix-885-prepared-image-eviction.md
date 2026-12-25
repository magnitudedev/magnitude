---
"@magnitudedev/cli": patch
---

Evict oldest images by estimated prepared pixel tensor bytes in `droppedImageIds` (with header dimension parsing across PNG, JPEG, WebP, GIF, and BMP) so long chats with full-size screenshots stay below the engine's 512 MiB `MAX_PREPARED_BYTES` limit (#885).

---
"@magnitudedev/cli": patch
---

Track attached image placements out-of-band via collision-free template sentinels and `TokenPlan::media_slots` across all multimodal adapters (`QwenInputAdapter`, `SequentialImageInput`, and MiniCPM-V `CanvasInput`) and preserve typed `media_marker` parts in Inkling 2's native template parser, so literal vision-token spellings (such as `<|vision_start|><|image_pad|><|vision_end|>`, `<img>`/`<image>`/`</img>`, or `<|content_image|><|unused_200054|><|end_message|>`) in text-only or mixed-image chats are never rejected with HTTP 400 `InputAlignment` or hijacked into image attachments ([#520](https://github.com/magnitudedev/magnitude/issues/520)).

---
"@magnitudedev/cli": patch
---

Enable multi-GPU sharding for multi-stream HyperConnections models with sublayer-tapping separate drafters (such as Qwen4 + DFlash2) by exporting rank 0's mixed sublayer inputs into draft taps, and fix double-counted pooled-VRAM multi-GPU streamed speed estimates and floor-speed scaling in assessment.

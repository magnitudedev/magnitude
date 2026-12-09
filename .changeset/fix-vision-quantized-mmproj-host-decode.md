---
"@magnitudedev/cli": patch
---

Fix vision requests hanging for minutes with 0% GPU utilization and wedging follow-up text requests on quantized multimodal projectors (such as `LFM3-VL-2B-Q8_0`, `Muse-Glimmer-30B`, and `Qwen4-35B-A3B`) by replacing the single-threaded scalar reference interpreter in host dequantization with multi-threaded SIMD `decode_f32_host` across all registered GGUF formats (#416).

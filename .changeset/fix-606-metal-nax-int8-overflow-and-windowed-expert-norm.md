---
"@magnitudedev/cli": patch
---

Fix non-finite outputs on Metal 4 NAX (M5) for quantized `INT8` projections (`mxfp4g32`, K-quants, etc.) when activations overflow FP16 scales (such as Ergo `ReluSquared` routed experts) by enabling the exact F32 exceptional-group fallback across all INT8-admitted weight formats and guarding biased `block_sums` overflow, and fix multi-window streamed `routed_expert_norm` dimensioning and active-window gating across all backends (#606).

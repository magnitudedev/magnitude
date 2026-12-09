---
"@magnitudedev/cli": patch
---

Support multi-GPU execution for `PostNorm`, `ScaledPostNorm`, and `GatedPostNorm` models (including Ergo) and enable pooled multi-GPU streamed-MoE admission backed by host RAM with accurate mixed-quantization and rank-0 auxiliary/shared-expert pricing (#412).

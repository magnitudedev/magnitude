---
"@magnitudedev/cli": patch
---

Add full Amazon Ergo (1.1T / 55B active MoE) family support and Magnitude-native `rht256` input-basis rotation across CPU, Metal, CUDA, and Vulkan:
- Add the `magnitude-family-ergo` family crate and registry wiring for Ergo's 64-layer hybrid attention (3:1 local 512-window SWA with interleaved RoPE / global NoPE), leading dense non-gated ReLU^2 layer, biased sigmoid top-8 MoE with per-expert and shared-expert output RMSNorm, and spherical gated post-norm residuals.
- Add cross-backend `gated_post_norm_residual`, `routed_expert_norm`, fused `routed_down_norm_combine`, and streamed plain-expansion `routed_up_part` kernels with import-time spherical skip/sigmoid folding and CPU-site 5-stage `NORM_COMBINE` support.
- Add fail-closed `magnitude.input_basis` (`rht256`) support with exact 256-lane SplitMix64 Sylvester FWHT kernels (`block_fwht_256` and fused `routed_experts_up` RHT across BF16 and INT8 paths) for high-fidelity 2-bit routed expert quants (`IQ2_XXS`, `IQ2_S`).
- Add native Ergo chat template parsing (`parsers/ergo.cpp`), Jinja `**kwargs` unpacking, the `ergo` tokenizer profile, and GGUF conversion for Ergo and `Ergo-DSpark` (`magnitude_conversion/ergo.py`).

author: @anerli

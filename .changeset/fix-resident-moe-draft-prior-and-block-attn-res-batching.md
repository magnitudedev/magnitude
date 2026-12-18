---
"@magnitudedev/cli": patch
---

Improve decode throughput on whole-bank resident MoE and quantized `BlockAttnRes` models (e.g., `Inkling-2-Mini` on macOS Apple Silicon UMA):
- Propagate live whole-bank residency (`!is_partial_expert_bank()`) into `DraftController` so whole-resident banked MoE models use `LaunchPrices` `.resident` verify priors (and live-anchored ratios once measurements arrive) to see the physical `M`-width unique-expert DRAM cliff immediately instead of blindly probing `K = 7` (`M = 8`), while partially-streamed banks continue to rely on `StreamedVerifyPrior`.
- Extend `BlockAttnRes` `SplitQkv` cross-pass controller batching (`dense_unscaled_group_compat`) and kernel preparation/attestation to homogeneous tile-aligned quantized weights (`Q8_0`, `Q6_K`, `Q4_K`, etc. with `OperandRecipe::Rounded` and `!is_planar()`), reducing each quantized `SplitQkv` visit from 12–15 serial launches down to 4 batched `Q=3`/`G=3` launches across Metal, CUDA, Vulkan, and CPU.

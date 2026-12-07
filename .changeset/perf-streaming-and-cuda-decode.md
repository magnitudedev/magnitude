---
"@magnitudedev/cli": patch
---

Major cross-backend streaming MoE, CUDA, Metal, Vulkan, and CPU performance improvements and macOS UMA memory stability:
- Accelerate streamed MoE decode and prefill on discrete CUDA via unified MoE flight, direct-tier VRAM table mirroring, async DMA overlap, batched GPU `repack_weight` bypassing CPU repack, prefill bubble elimination, and elimination of decode stored-table, memory-probe, and trace host stalls.
- Boost CUDA dense, routed, attention, and speculative decode throughput with narrow-MMA k-block pipelining, routed fast-exit, `M = 1..8` `stream_mix` saturation, packed FP4 operands, `M = 2..8` routed MoE and fused on-device DFlash2 verification, `K64`-fold INT32 S8 prefill GEMMs, and whole-step / 1-graph-per-rank CUDA prefill DAGs.
- Accelerate Apple Silicon Metal 4 (NAX dense, routed, and WorkList prefill) and Metal 3/4 attention prefill and routed MoE decode, and fix macOS wired Metal bank ratcheting, compressor blindness, and cap oscillation under memory pressure (#383).
- Accelerate Vulkan and CPU backends with tighter Vulkan submission boundaries, DMA overlap, discrete VRAM residency, faster Vulkan GEMM/routed/attention and cooperative-matrix `gated_delta_chunk` kernels, pipelined `rows8` VNNI single-row CPU decode, and vectorized L1D-blocked CPU Gated DeltaNet WY prefill.

author: @anerli

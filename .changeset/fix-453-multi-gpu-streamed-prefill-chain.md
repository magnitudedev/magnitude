---
"@magnitudedev/cli": patch
---

Enable elastic multi-place prompt-group `Chain` passes and pipelined Copy-Engine AllReduce in `ShardedMeshExecutor` for streamed MoE banks, so long prompts on multi-GPU setups sweep unresident experts across PCIe once per prompt group instead of once per 512-token chunk without stealing decode VRAM slots (#453).

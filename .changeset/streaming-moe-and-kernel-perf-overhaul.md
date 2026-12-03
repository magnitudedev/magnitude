---
"@magnitudedev/cli": patch
---

Major streamed MoE and GPU/CPU kernel performance overhaul: introduce a unified `BankPool` and horizon-valued serving heap, 1-PassSet `chunk_div` prefill, GPU cold-expert conversion with batched GPU `repack_weight` on discrete CUDA decode misses, overlap-priced copy-engine DMA staging and UMA conveyor, and PLD/PAV streamed draft-width pricing. Also accelerate CUDA routed/MXFP8/NVFP4/SM120/message-gate/attention/indexer prefill kernels, fuse `block_attn_res_mix_norm` and `rms_concat_project` across backends, add a vectorized x86-64 weight repacker, offload pool drops asynchronously, preserve hot decode/draft graphs across prefill handoffs, park drafter weights during wide prefill, and unify unwired-UMA memory accounting on the `HostRam` ledger.

author: @anerli

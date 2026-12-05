---
"@magnitudedev/cli": patch
---

Fix post-long-prefill decode collapse and prompt-group VRAM/host-RAM stranding on streamed MoE models (#194):
- Guard `ExecutorDomain::yield_state` with `StoreBindings::has_shrinkable` and `seismic::Pool::can_return_freed` so unvacatable `CacheKind::Spare` slabs in partially-occupied state pool blocks no longer call `Queue::conclude` on every flight boundary (eliminating per-token pipelined decode successor orphaning and `cuGraphExecKernelNodeSetParams` thrash that collapsed post-16k decode by 3–4×).
- Pause `Behind::Continuation` decode pipelining for a single quiet flight gap when an open `group_class` needs to close into `IdleClass` or a yielding `IdleClass` (`CacheKind::GraphSlots`) release is waiting for a quiet gap, so prompt-group buffers detach immediately at decode start and return VRAM/host RAM to the expert bank.
- Generalize `grow_expert_bank` and `value_cache` `CacheKind::GraphSlots` marginal valuation/eviction to `BankHolding::Host` on tiered discrete GPUs so host-tier expert slots can also reclaim yielding `IdleClass` host buffers.

author: @thrgreenwald

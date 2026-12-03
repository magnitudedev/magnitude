---
"@magnitudedev/cli": patch
---

Improve residency, GPU backend, and shutdown stability: preempt mid-load model switches with bounded shutdown and clean drop ordering, fix CUDA `MemoryGate` lost-wakeup and re-entrant host-gated flight deadlocks, and bound prefill submission chunks to prevent GPU watchdog timeouts. Also fix Vulkan workgroup-uniform loops, `slab_source_none` guards, and Mesa RADV NIR compile blowups; add a shared-memory barrier after `streaming_land`; eliminate execution-time `BarStepBuffers` allocations in `BlockAttnRes`; preserve ledger `reserved_floor` and architectural `.scale` tensors; park evicted idle drafter heads to host RAM on discrete GPUs; keep vision encoders evictable during text-only requests; and prevent Windows `PollWatcher` symlink junction loops.

author: @thrgreenwald

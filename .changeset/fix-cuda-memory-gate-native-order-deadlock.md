---
"@magnitudedev/cli": patch
---

Fix a CUDA AB-BA lock-order deadlock between `device.native.order` and `StackGrowth::memory_gate` during streamed MoE decode and concurrent expert-bank resize/compaction:

- Enforce strict lock order `device.native.order < StackGrowth::memory_gate`: remove `HostGatedDrainGuard` (`Context::changing_memory()`) from `moves::prepare`, `moves::try_prepare`, and `moves::submit_multi_domain` so slab table repoints (`Slots::point_many` / `SlabStore::add_slabs`) and slab compaction (`Slots::adopt`) never hold `memory_gate` while locking `device.native.order` against a compute submission entering `Context::begin_host_gated_flight()`.
- Unify `MoveSubmitMode` (`Normal`, `IfUnheld`, `NoHeldWait`) across CUDA and Vulkan: on CUDA, `Slots::adopt` Phase 2 (`IfUnheld`) performs its non-blocking `try_drain_host_gated_flights()` check atomically inside `device.native.order` and defers immediately if a host-gated flight is active, while ordinary table repoints (`Normal`, `NoHeldWait`) enqueue asynchronously without acquiring `memory_gate`.
- Prevent `begin_host_gated_flight()` from blocking behind `changing_memory_waiting` while another host-gated flight is already active (`active_host_gated > 0`), and enforce writer priority for pending `changing_memory()` operations cleanly outside allocation permits and `device.native.order` (`Device::wait_for_changing_memory`) so `NativeQueue::Fill` answerers can never stall behind a compute submitter.

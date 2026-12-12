---
"@magnitudedev/cli": patch
---

Fix early-decode `FILE_ANSWER` stalls (`worker_exited` / `land_decode_misses Phase B stalled >5s`) on streamed MoE models when an expert-bank or host-tier shrink compacts blocks beside a parked host-gated decode step (#527):

- Prevent `Slots::adopt` (`Pool::vacate_emptiest`) from enqueueing `MoveStep::Copy` slab compaction behind a parked host-gated compute submission on Vulkan (`Device::submit_with_if_unheld` / `DirectBatch::commit_if_unheld`) or blocking inside `device.native.order` on CUDA (`Device::try_drain_host_gated_flights`), deferring non-blocking compaction (`Pool::return_freed`) to the next idle flight boundary (`drain_owed`) so gate-answering consumers (`LandedRecord::convert` / `Records::hold` / `SiteRecords::weights` / `TransferInner::copy`) can never deadlock in `Tensor::wait_adopted()` behind the host gate they must open.
- Wake `vulkan::Inner::handover` whenever `release_queue` clears `queue.waiting` (even with an empty `queue.held`), skip `wait_held_room` on `Slots::adopt` Phase 4 table repoints, and wait on `DeviceInner::wait_host_gates_open()` outside `device.native.order` in `Pool::return_freed_sync`.

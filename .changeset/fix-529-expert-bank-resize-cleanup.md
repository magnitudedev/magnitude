---
"@magnitudedev/cli": patch
---

Fix `expert-bank-resize` panic during pool cleanup under Vulkan memory pressure (#529):

- Add batched `SlabStore::free_slabs` / `SlabTensor::free_slabs` and defer absent-slab address-table repoints onto `Slots::pending_absent` + `DeviceInner::pending_slab_repairs` when a device repoint (`moves::submit` / `vkQueueSubmit2`) fails under memory pressure or device loss, immediately releasing the freed slabs and granules so empty pool blocks can return to the OS/driver instead of trapping granules or panicking rollback/shrink paths.
- Flush any deferred absent-slab table repoints before subsequent compute submissions (`submit_after_transfers_inner`, `CompiledWholeStep::launch_with_timelines`), direct table reads (`SlabStore::table`), or piggybacked onto the next `point_many` / `add_slabs` / `adopt` so no GPU kernel can ever read a stale freed table entry.
- Batch `Stores::unclaim`, `Stores::free`, and `StoredTable` rollback/eviction onto `free_slabs`, return freshly emptied pool blocks infallibly (`Pool::return_empty_blocks`) on multi-group growth rollback, and defer pool block vacation cleanly in `Pool::return_freed` after returning empty blocks when compaction hits a capacity refusal.

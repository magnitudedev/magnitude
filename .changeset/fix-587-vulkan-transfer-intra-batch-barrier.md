---
"@magnitudedev/cli": patch
---

Fix Vulkan intra-batch transfer read-after-write hazard (`SYNC-HAZARD-READ-AFTER-WRITE` when seeding expert bank slots from scratch ring in `TransferQueue::copy_after` and `DirectBatch::transfer`) that could copy stale/corrupted expert weights into resident VRAM slots and trigger `sampling distribution is nonfinite` on Linux RADV/RDNA4 (#587), and guard boundary-parked Vulkan `DeviceLanding::converted` against releasing staging before submission completion.

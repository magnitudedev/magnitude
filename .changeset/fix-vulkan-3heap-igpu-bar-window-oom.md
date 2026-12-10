---
"@magnitudedev/cli": patch
---

Fix Vulkan OOM on 3-heap non-ReBAR iGPUs (e.g. Windows 11 Radeon 780M) where `granule_block` pinned to the 256 MiB BAR window (`heap[2]`) by excluding secondary BAR windows when a large `device_local` heap is present and routing unmapped unified `bank_stores` to `Contract::DeviceOnly` (#458).

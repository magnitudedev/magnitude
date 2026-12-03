---
"@magnitudedev/cli": patch
---

Fix four inference engine, Vulkan memory, and Windows NVMe I/O issues: prune dead split-K scratch partials on wide vocabulary projections across Vulkan, Metal, and CUDA while enforcing `max_allocation_bytes` across planning and DFlash drafting step-down (#355); bound Vulkan allocator `least_object` when drivers report `u32::MAX` (`maxMemoryAllocationCount`), align `BlockSize::absent`, remove double-counted `driver_bound` from shared-heap reserves, skip full passable heaps on dual-heap UMA, and surface refusal reasons (#347); open Windows `seismic-io` file handles with `FILE_FLAG_OVERLAPPED` and thread-local manual-reset events for true concurrent multi-QD NVMe reads (#334); and isolate unprobed storage volume shapes from other requests' adopted curves while prioritizing `decode` probes ahead of `loads` (#333).

author: @thrgreenwald

---
"@magnitudedev/cli": patch
---

Fix Linux unwired-UMA (e.g. NVIDIA DGX Spark / GB10) streamed expert-bank growth prematurely stopping or losing clean file-cache headroom by:
- separating sustained zero-allocation-in-flight quiet-interval PSI stall confirmation (`HostSample::psi_stall_us`, `GrowthMode::{Startup, Serving}`) from admissible capacity (with live `evicted_anon` swap deduction) and fixing `PsiTracker` so sub-10ms polls preserve the prior valid window instead of falling back to 10-second `avg10`;
- removing the broken `Mapped - Shmem` / `file_mapped - shmem` subtraction from Linux `clean_cache` (since `NR_FILE_MAPPED` includes non-LRU driver mappings like `cuMemAllocManaged` that wiped clean file LRU cache to 0) while excluding `active_file` on swapless hard cgroups alongside `oom_floor`.

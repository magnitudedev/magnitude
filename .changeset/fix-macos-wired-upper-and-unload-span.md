---
"@magnitudedev/cli": patch
---

Fix macOS auto-eject regression on tight-RAM Apple Silicon Macs (#685):
- Fix `live_wired_upper` in macOS host discovery (`seismic-discovery`) so it no longer double-subtracts `vm.page_purgeable_count` (already included in `vm.page_pageable_internal_count` on XNU), uses physical `hw.memsize` before `user_reserve`, and relies strictly on live sysctls, preventing `wire_count` from being crushed by 1–2 GiB at load time and dropping `wired_grant` when XNU purges volatile pages.
- Reconcile pending Metal `WiredRelease`s (already age-gated by `IOGPU_WIRE_RELEASE_LAG`) even on `settled = true` reads (`settle_startup_memory` / `settle_bank_after_startup`) and in `Estimate::live_wired_bank_headroom`, preventing startup temporary Metal buffer releases from being wiped into `others_wired` or stalling post-startup bank settlement.
- Require `FloorShort` persistence to span past two OS counter refresh windows (`2 * MACOS_STATISTICS_WINDOW` = 2 s on wired unified Metal, or `2 * counted_lag` on paged host stores) with no own Metal wired releases still reconciling in `AGXAccelerator`, and clear `Persistence` across `settled` startup/idle boundaries so transient 50 ms counter dips cannot auto-unload a loaded model.
- Prevent `paired()` in macOS discovery from newly latching `standing_pressure_floor` (or raising an already-decayed `file_floor`) on identical stale `vm_statistics64` snapshots past `STATISTICS_WINDOW`, while still advancing calm `Normal` decay and live kernel file-eviction draining.

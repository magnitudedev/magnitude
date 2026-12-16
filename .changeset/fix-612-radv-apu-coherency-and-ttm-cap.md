---
"@magnitudedev/cli": patch
---

Fix Vulkan RADV unified APU coherency and Linux TTM memory overcommit follow-ups on issue #612:
- Emit Device-scope `devicecoherent` (`MakePointerAvailable`/`MakePointerVisible` + `NonPrivatePointer`) on `routed_output_coherent_u16` and `routed_output_arrival_u32` in `vulkan/routed_output.comp` (matching `ROUTED_OUTPUT_ARRIVE_LAST`'s `gl_ScopeDevice` barriers and `lib/streaming/control.glsl`), and add per-core `SeqCst` write-combining buffer drains after `seismic-io` bounced reads into `vkMapMemory` sinks (`file.rs`, `uring.rs`) and `experts/site.rs` host writes.
- Enforce the Linux `amdgpu` DRM aggregate pool ceiling (`mem_info_vram_total + mem_info_gtt_total`) inside opened Vulkan `Memory` headroom and block admission so overlapping RADV APU heaps cannot double-count free TTM room or spill past `ttm.pages_limit`, reserve proportional GTT submission headroom on multi-heap unified APUs instead of collapsing to 34 MiB on 512 MiB carve-out APUs, and disable whole-model `startup_fallback` above live headroom on `UnwiredUnified` APUs.

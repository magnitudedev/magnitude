---
"@magnitudedev/cli": patch
---

Fix host OOM and misleading Vulkan heap refusals on Windows unified-memory APUs with asymmetric BIOS VRAM/RAM splits (e.g., Strix Halo 96 GB BIOS VRAM + 32 GB Windows OS RAM) by bounding combined dedicated+host supply by Windows virtual commit headroom, enforcing a separate OS-managed host-RAM budget (`unified_os_ram`) without double-counting shared `heap[0]`, stopping optional bank growth when physical OS RAM nears exhaustion even with large pagefiles, sizing parallel Vulkan/CUDA shader compiler workers to live OS RAM, and short-circuiting same-store and host-exhaustion Vulkan block refusals instead of falling through to `heap[0]` (#568).

---
"@magnitudedev/cli": patch
---

Separate Linux cgroup v2 `memory.high` from `memory.max` in host memory discovery, gate and back off discrete-GPU host-RAM bank passes during planning, and preserve Host RAM vs GPU VRAM store attribution in `memory_shortage` diagnostics (#156).

author: @thrgreenwald

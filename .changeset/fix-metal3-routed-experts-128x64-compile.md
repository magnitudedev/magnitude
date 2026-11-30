---
"@magnitudedev/cli": patch
---

Fix Metal 3 (`M1`-`M4`) routed-expert tuning shader compilation failures on `128x64` tiles (`projection.h` `threads == 64U * 2U` `static_assert`), restoring full NVFP4 MoE tuning on Metal 3 (#328).

author: @anerli

---
"@magnitudedev/cli": patch
---

Flush the CUDA compute stream immediately after host-gated graph launches on Windows WDDM so queued decode flights reach the GPU before later layers wait for slot reuse (#330).

author: @anerli

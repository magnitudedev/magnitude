---
"@magnitudedev/cli": patch
---

Fix Metal inference stability by periodically renewing `MTLResidencySet` while allocations are held (#318) and simplifying the mixed segmented ordered GEMV control flow graph to prevent `MTLCompilerService` crashes during kernel compilation (#288, #316).

author: @thrgreenwald

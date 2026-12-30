---
"@magnitudedev/cli": patch
---

Replace CPU-clock-dependent `HostCompute` spin limits with time-bounded `AdaptiveIdle` windows and bounded Windows `Events` waits to eliminate sub-millisecond decode wait stalls without idle CPU burn, and fix `cachedTokens` and 1-token `ServingUsageRecord` reporting in `@magnitudedev/agent`.

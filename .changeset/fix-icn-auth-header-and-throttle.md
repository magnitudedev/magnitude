---
"@magnitudedev/cli": patch
---

Return `WWW-Authenticate: Bearer realm="magnitude"` on ICN `401 Unauthorized` responses and apply per-peer exponential backoff throttling (`429 Too Many Requests` with `Retry-After`) after repeated failed auth attempts (#440).

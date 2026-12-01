---
"@magnitudedev/cli": patch
---

Add persistent SSD prefix checkpoint cache (KV, recurrent, and drafter head states) so retained prompts survive server restarts and RAM evictions while preserving `cache_salt` partition isolation.

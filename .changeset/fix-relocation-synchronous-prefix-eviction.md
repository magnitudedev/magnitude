---
"@magnitudedev/cli": patch
---

Fix multi-turn prefix-cache tail relocation failing under tight VRAM with `internal engine failure: only a blocked last page is relocated`: re-read `blocked_tails()` after `grant_state_growth` (whose synchronous `CacheKind::Prefix` reclaim can evict the retained checkpoint that was blocking the partial last page), and re-evaluate state-pool block growth across synchronous spare/prefix slab reclaim in `grant_state_growth` so freed in-block slabs are reused and shrunk spare slabs are accurately re-reserved.

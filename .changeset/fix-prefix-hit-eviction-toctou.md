---
"@magnitudedev/cli": patch
---

Fix a deterministic `HTTP 500: internal engine failure: residency: prefix hit is no longer cached` error when synchronous `CacheKind::Prefix` admission reclaim fires while opening a request that matched a cached prefix (such as multi-turn sessions under Windows WDDM VRAM reserve enforcement):
- Return borrowed `PrefixHit<'_, S>` views directly from `PrefixCache::lookup` and remove `PrefixCache::entry(hit)`, eliminating the `"prefix hit is no longer cached"` TOCTOU path by construction across both `Service::make_resident` and `admit_sharded_prefix`.
- Protect the prefix entry actively being opened (`PinnedPrefixes::opening` via `PrefixCache::evict_one_excluding` and an RAII guard) while its `Rc<ResumeState>` is pinned on the stack during `open_state_at`, preventing futile zero-byte eviction of the matched hit while allowing post-open relief to evict it cleanly if `open_state_at` fails with a capacity shortfall.
- Handle synchronous prefix eviction during `provision` before `StateCeiling` re-checks without asserting on empty unspared entries.

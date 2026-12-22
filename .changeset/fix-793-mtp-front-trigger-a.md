---
"@magnitudedev/cli": patch
---

Fix partial-bank `MTP-front` runtime drafter yield (`Trigger A`) prematurely killing speculative drafting mid-request (Issue #793):
- Add single-owner `Estimate::bank_growth_room_after_release` / `Estimate::hold_room_after_release` so `ExecutorDomain::bank_slots_after_drafter_yield()` accounts for bound committed drafter releases under real budget, cap, and `!admits_growth()` laws instead of hallucinating `freed_bytes.max(room_with_yield)` slots when the store is over ceiling or growth is gated.
- Gate `Whole`-cliff `GraphSlots`/`Prefix` coalition room in `bank_slots_after_drafter_yield()` so non-yielding caches are never credited mid-request and caches that already unlock `Whole` without the drafter are never attributed to a small MoE MTP head.
- Require at least one confirmed slow `TwoRowPricing` `plain_reprobe` (`plain_reprobe_interval > PLAIN_REPROBE_INTERVAL`) before mid-request Trigger A can irreversibly unload the drafter during an active stream, while preserving idle-boundary Trigger A yield at `plain_streak == 32`.

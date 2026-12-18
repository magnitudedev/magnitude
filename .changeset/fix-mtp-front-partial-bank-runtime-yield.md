---
"@magnitudedev/cli": patch
---

Fix `MTP-front` speculative drafting on partial-bank MoE hosts being prematurely killed by runtime drafter yield (`serving_heap` Trigger A):
- Guard `TwoRowPricing`-derived Trigger A yield in `ExecutorDomain::evaluate_drafter_yield()` so waiting for `Shadows` (`regime == None`) advances `reprobe_opened_at_steps` and never yields, and require an active `Form::Front(0)` decision, proven verify samples (`>= MIN_VERIFY_SAMPLES`), and no in-flight verify re-probe or `FrontEntry::Verify` re-anchor turn before yielding (preserving `#649` cold-SSD Trigger A yield at `plain_streak == 32`).
- Step `Shadows` progressively by available foresight (`depth 0` ready after 2 decode steps, `depth d` after `d` complete decode steps ahead) and pre-enable `shadows_needed` when opening a fronting or drafted partial-bank domain, eliminating the 17-step startup blind spot.
- Exclude untimed/resize-spanning steps and the first decode step immediately after `LaunchWork::Prompt` from poisoning `Passes::sums` and `Shadows::verify_delta`, gate `verify_stall` by `verify_samples >= MIN_VERIFY_SAMPLES`, clear only the re-probed verify depth on `plain_reprobe` improvement (preserving proven deeper depths), and synchronously invalidate stale `Shadows::verify_delta` via a monotonic epoch.
- Decouple unproven vs proven verify re-probe cadence (`UNPROVEN_PLAIN_REPROBE_INTERVAL = 4` with no backoff while `verify_samples < MIN_VERIFY_SAMPLES`, switching to `PLAIN_REPROBE_INTERVAL = 64 > RUNTIME_YIELD_PLAIN_STREAK = 32` once proven, backing off `64 -> 128 -> 256`).

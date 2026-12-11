---
"@magnitudedev/cli": patch
---

Admit speculative drafters (MTP / DFlash2) in Auto mode whenever they physically fit in memory rather than rejecting them statically pre-load, and overhaul runtime adaptive draft control and memory management so unprofitable drafting never slows down generation:
- Calibrate live plain decode speed (`V(1)`) on streamed MoEs with exponential backoff and prevent unmeasured or thrashing wider verification rounds from inflating assumed plain decode cost, plus add 2-pass `Switch::Leave` probing and unblock pipelined plain continuations (`plain_continuation_blocked`) for non-fronting drafters like DFlash2 so plain decode runs at full resident speed.
- Add physics-based runtime drafter memory yield (`ParkReason::RuntimeYield`) on partial expert banks: when drafting is unprofitable or its memory footprint costs more expert-bank slots than drafting gains, yield the drafter with zero VRAM/UMA reserve (parking to host RAM on discrete GPUs or unloading on Apple Silicon unified memory) so the expert bank expands immediately into the freed memory.
- Fix stale `held_step_seconds` valuation in `value_cache()`, persist learned `IdleClass` rebuild cost across evictions, track CUDA `record_nanos` in `GraphReplays`, and promote warm `IdleClass` before restoring a parked drafter head to eliminate multi-second TTFT sawtooth regressions ([#418](https://github.com/magnitudedev/magnitude/issues/418), [#499](https://github.com/magnitudedev/magnitude/issues/499)).

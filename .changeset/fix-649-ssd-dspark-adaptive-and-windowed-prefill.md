---
"@magnitudedev/cli": patch
---

Fix SSD-streamed MoE adaptive drafting, runtime drafter yielding, and finite-window prefill feature skipping (#649):
- Let `DraftController` read fresh mixed `F > 0` verify timings alongside pure `F == 0`, carry proven same-regime timings across power-of-2 context-class crossings, tighten unmeasured `V(1)` calibration on slow/marginal streamed verify, preserve proven streamed timings across transient post-resize `streamed_verify_prior()` gaps on partial expert banks, and check all reachable verify widths `1..=limit` in `has_proven_reachable_wider`.
- Allow Trigger A sustained-plain runtime drafter yield to fire cleanly at idle boundaries on partial expert banks (including banked drafters such as DSpark whose non-banked footprint is smaller than one target bank slot), preserving the last adaptive yield signal across request retirement and evaluating idle-boundary yield even when routine memory probes are deferred.
- Skip out-of-window `Demand::FEATURES` and drafter priming on non-closing prefill chunks strictly outside a finite-window drafter's receptive field (respecting planned prefix cache stops), restoring `windowed_tail` early-exit layers on long prompts with exact contiguous `skipped` accounting.

---
"@magnitudedev/cli": patch
---

Fix three real executor regressions and align five stale post-overhaul test fixtures across streamed MoE, expert residency, assessment, and dense kernels:
- Eliminate duplicate `Publish` timeline emission on CUDA `direct_tier` `GeneralRouted` unified decode (`operators/routed/graph.rs`).
- Preserve the completed group's actual last step sequence (rather than `Step::MAX`) in `Begun::after` (`experts/watcher/steps.rs`) so `is_future_read` protection and `refill_cache` invalidation remain intact across step retirement, and preserve `Ahead::Interest` target steps on `HostOverflow` restores (`experts/watcher/prefetch.rs`).
- Update stale post-overhaul fixtures and assertions in `native_target_graph` (`sinkhorn_graph_tests`), `experts::watcher::tests::front`, `assessment::executor_costs`, and `magnitude-kernels --test dense_general`.

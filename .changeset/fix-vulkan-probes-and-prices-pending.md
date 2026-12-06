---
"@magnitudedev/cli": patch
---

Fix Vulkan hardware probe interception (`seismic-probe`) and chat completions stuck at `prices_pending` on fresh caches and multi-volume model folders (#371):
- Serve `seismic-probe` invocations before CLI parsing via `seismic::is_probe_invocation()` and `magnitude_executor::main_with_setup`, restoring all Vulkan capability probes (including `cooperative_matrix_f16` and `wide_accumulators`) on fresh installs and cleared caches, backed by a `magnitude-inference seismic-probe` subprocess integration test.
- Prioritize blocking `Loads` storage/cost probes ahead of optional `Costs(Whole)` background refinement in `Outstanding::ordered()` so models on external folders/drives are measured immediately instead of waiting behind whole-walk refinement.
- Advance `SustainedClock::establish()` past early doubling stages already covered by a single pass so slow fallback kernels settle in a few passes instead of exhausting the measurement job budget.
- Track per-job progress via `SettleProgress` and `DeviceLock` release events so `run_priced` / `settle_prices` waits across progressing measurement jobs and only returns `prices_pending` when measurement actually stalls.

author: @thrgreenwald

---
"@magnitudedev/cli": patch
---

Fix remaining macOS Metal `?E` GPU wedge and shutdown race on Quit:

- Ignore process-group `SIGTERM`/`SIGINT` in serving inference workers (`Duty::Serving`) so ACN's group `SIGTERM` reaches the parent service and triggers graceful IPC `Shutdown` instead of killing active Metal/GPU workers mid-execution.
- Align the graceful drain and shutdown timeout cascade (`DRAIN_TIMEOUT` 6s < `GRACEFUL_EXIT` 8s < `RUNTIME_SHUTDOWN_TIMEOUT` 12s < ACN `gracefulShutdownTimeout` 15s < ACN shutdown step 18s) so heavy Metal prefill batches finish cleanly without premature `SIGKILL`.
- Signal `measurement_shutdown_tx` before retiring resident workers in `StoreRuntime::shutdown_compute()` and bias `measurement::run()` selects toward shutdown so worker retirement never wakes a blocking `read_stored()` scan or spawns a new measurement worker during shutdown.

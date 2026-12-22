---
"@magnitudedev/cli": patch
---

Fix remaining macOS Metal `?E` GPU wedge and shutdown race on Quit:

- Ignore process-group `SIGTERM`/`SIGINT` in serving inference workers (`Duty::Serving`) so ACN's group `SIGTERM` reaches the parent service and triggers graceful IPC `Shutdown` instead of killing active Metal/GPU workers mid-execution.
- Quiesce active Metal command queues before `libc::_exit` (`magnitude_executor::abort_for_process_exit` + `seismic::quiesce_for_process_exit` in `end_at_once`): stop live expert-streaming watchers and mark active/requested in-kernel exchange lanes `SLOT_FAILED` so already-committed streamed-MoE prefill command buffers skip remaining layers immediately, close every live `HoldQueue` (discarding uncommitted future command buffers behind host gates), and drain every live `MTLCommandQueue` under an exclusive queue lock so no Metal command buffer is still executing on AGX when the process terminates.
- Align the graceful drain and shutdown timeout cascade (`DRAIN_TIMEOUT` 2s < `GRACEFUL_EXIT` 8s < `RUNTIME_SHUTDOWN_TIMEOUT` 12s < ACN `gracefulShutdownTimeout` 15s < ACN shutdown step 18s) so normal decode drains in <50 ms and heavy multi-second Metal prefill cuts cleanly at ~2.2 s without premature `SIGKILL` or AGX wedges.
- Signal `measurement_shutdown_tx` before retiring resident workers in `StoreRuntime::shutdown_compute()` and bias `measurement::run()` selects toward shutdown so worker retirement never wakes a blocking `read_stored()` scan or spawns a new measurement worker during shutdown.
- Abort in-flight management HTTP handlers (including `POST /api/v1/instances` during model load) with HTTP `503` (`server_shutting_down`) as soon as graceful shutdown fires so `axum::serve` exits immediately instead of deadlocking `runtime.shutdown()` mid-load.

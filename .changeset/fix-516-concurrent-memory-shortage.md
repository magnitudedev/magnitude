---
"@magnitudedev/cli": patch
"@magnitudedev/desktop": patch
---

Fix concurrent `"0 bytes are required but 0 are available"` request failures under GPU memory pressure (#516):

- Enforce a positive relief shortfall (`lacks() >= 1`) by construction on `CapacityError`, introducing `CapacityError::unspecified` so unsized GPU driver memory refusals (such as Vulkan `vkQueueSubmit2` OOM / `VK_ERROR_OUT_OF_DEVICE_MEMORY` and Metal command-buffer OOM) trigger actual cache reclamation instead of planning a vacuous 0-byte relief no-op.
- Upgrade mid-submit capacity recovery in `Owner::advance` to match pre-submit provisioning: relieve cache first, split multi-request batches instead of failing all concurrent peers together, preempt lower-value requests when needed, and park behind progressing peers before refusing an isolated request.
- Classify unsized capacity refusals as retryable `RequestError::Overloaded` (HTTP 503 `overloaded`) and forbid formatting `"0 bytes are required but 0 are available"` across Seismic, executor, scheduler, and engine error surfaces.

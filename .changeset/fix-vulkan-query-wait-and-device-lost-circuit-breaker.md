---
"@magnitudedev/cli": patch
---

Fix Vulkan post-completion timestamp query hangs on GPU ring resets, propagate `DeviceLost` from `VulkanSubmission::observe`, and add a `DeviceLost` circuit breaker in `ModelResidency` (#571):

- Replace unbounded `VK_QUERY_RESULT_WAIT_BIT` in `DirectSubmission::timestamps` and `Stamps::seconds` with a single-owner `Inner::query_timestamps_after_completion` helper using non-blocking `VK_QUERY_RESULT_64_BIT` plus a 50 ms grace poll, tripping `ExecutionError::DeviceLost` immediately instead of stalling 120 seconds inside RADV after a GPU ring reset.
- Propagate `ExecutionError` out of `VulkanSubmission::observe()` into `finish()` and `completed()` instead of swallowing errors with `.ok()`, so the hung submission fails directly instead of misattributing `DeviceLost` to the next kernel or transfer.
- Add a single-owner consecutive `device_lost` circuit breaker in `ModelResidency` (allowing 1 transient recovery, tripping after 2 consecutive `device_lost` failures without a 30 s healthy run so automatic inference requests fail immediately with `retryable: false` and 0 worker spawns, and resetting on explicit manual reload or hardware/environment swap), and align `ModelUnavailable::Operation { code: "device_lost", .. }` to HTTP 500 while preserving `retryable`.

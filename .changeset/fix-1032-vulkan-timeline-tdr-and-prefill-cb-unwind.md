---
"@magnitudedev/cli": patch
---

Route all Vulkan timeline semaphore counter reads and waits through a single validator that immediately marks the logical device lost on `u64::MAX` or out-of-bound silent-TDR counter values, and defer/unwind `StepSubmitter` park registrations on mid-prefill command-buffer capacity refusals so retryable OOMs cannot leave phantom parks wedged.

---
"@magnitudedev/cli": patch
---

Fix idle ~950% CPU model re-assessment storm during background hardware measurement refinement, bound Vulkan integrated GPU matrix probes to prevent Intel i915/WDDM `VK_ERROR_DEVICE_LOST` GPU hangs, abort measurement walks immediately on `ExecutionError::DeviceLost`, and cap shared background assessment concurrency (#507).

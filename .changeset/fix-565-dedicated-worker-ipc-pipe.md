---
"@magnitudedev/cli": patch
---

Isolate binary worker IPC onto a dedicated inherited pipe handle/fd instead of `stdout` across Windows, Linux, and macOS, and redirect child `stdout` to the diagnostic `stderr` stream at spawn time so injected overlay/hook DLLs, implicit Vulkan layers, or GPU drivers writing to `stdout` (such as `b"Hook"` / `0x6b6f6f48` causing `frame of 1802465096 bytes exceeds 1073741824` and `409 device_unavailable`) are captured in worker diagnostics and can never corrupt IPC framing ([#565](https://github.com/magnitudedev/magnitude/issues/565)).

---
"@magnitudedev/cli": patch
---

Fix ~10x streamed-MoE decode slowdown on Windows by blocking `Parks::look` directly on `Timeline::wait` (`vkWaitSemaphores`) instead of sub-millisecond `Condvar::wait_timeout` (which quantized to Windows' 15.625 ms 64 Hz clock tick per layer), and request 1 ms timer resolution via `timeBeginPeriod(1)` in `seismic_io::waited_on()` on Windows.

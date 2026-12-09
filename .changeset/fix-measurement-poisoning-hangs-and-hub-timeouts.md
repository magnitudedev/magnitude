---
"@magnitudedev/cli": patch
---

Prevent permanent cross-upgrade measurement cache poisoning and `walk.probe` hangs on streamed (>VRAM) models: scope `Record::Unobtainable` and attempt markers to the engine build while preserving valid `Measured` records, capture worker diagnostics and active `PointKey` on hung/failed jobs, bound clock-stabilization descent loops and form `walk.probe` uncontended before background kernel compiles, surface unavailable measurements as `device_unavailable` instead of `load_preview_failed`, and add connect/request timeouts plus capped exponential retry backoff for Hub metadata checks (#424).

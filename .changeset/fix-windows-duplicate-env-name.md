---
"@magnitudedev/cli": patch
---

Collapse case-insensitive duplicate Windows environment variable names (such as `Path` and `PATH`) with last-entry-wins semantics in `windows_process` and preserve existing `Path` key casing when prepending the native runtime directory on Windows, preventing worker and measurement spawn failures.

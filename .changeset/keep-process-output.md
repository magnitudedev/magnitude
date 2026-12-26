---
"@magnitudedev/cli": patch
---

Keep a command's output when it exits before Magnitude reads it, so file searches no longer come back empty on a busy machine. On Windows, cleaning up after a command that has already failed no longer ends an unrelated program that was given the same process ID.

---
"@magnitudedev/cli": patch
---

Resolve checkpoint tool timestamps in the session's timezone: `checkpoint_rollback` and `checkpoint_changes` read the `HH:MM:SS` from a `---` separator as UTC, so anywhere but UTC they restored to the wrong checkpoint.

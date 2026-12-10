---
"@magnitudedev/cli": patch
---

Fix fatal macOS startup crash (`MacUpdateAdmissionFailed: The application installation could not be locked safely.`) for standard (non-admin) users launching `/Applications/Magnitude.app` (both Desktop and `magnitude serve`) when the bundle is owned by the user in a non-writable parent directory without an existing lock file, in a world-writable folder, or on filesystems rejecting directory `fsync`: shared startup admission now cleanly degrades to read-only (`NotOwner` / `NotWritable` / `UnsafeLocation` / `AdmissionUnavailable`) with in-place updates disabled while retaining shared `flock` protection when a valid lock file exists and keeping exclusive installer admission, active-updater busy refusal, and disk-image launch detection strict ([#496](https://github.com/magnitudedev/magnitude/issues/496)).

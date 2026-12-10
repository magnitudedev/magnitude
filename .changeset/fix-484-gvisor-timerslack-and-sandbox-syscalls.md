---
"@magnitudedev/cli": patch
---

Treat Linux `prctl(PR_SET_TIMERSLACK, 1)` refusals (`EINVAL`, `EPERM`, `EACCES`, `ENOSYS`, `EOPNOTSUPP`) in `seismic-io` as non-fatal — logging once and keeping the default thread timer slack — so model loading no longer aborts on gVisor and restricted container sandboxes, and apply the same sandbox-resilient fallback to best-effort `POSIX_FADV_RANDOM`, worker `RLIMIT_CORE`, sysfs volume UUID probing, and `getpwuid_r` `EACCES` (#484).

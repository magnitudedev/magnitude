---
"@magnitudedev/cli": patch
---

Fix Windows `magnitude update` and `install.ps1` `EPERM` failures when renaming `.staging-<version>` by waiting for the staged `--version` check process to exit cleanly, retrying transient Windows file-lock errors (`EPERM`/`EBUSY`/`EACCES`/`ENOTEMPTY`) with bounded backoff across staging/target/current swaps, and reporting an actionable error if a running Magnitude process or antivirus scanner keeps locking the folder.

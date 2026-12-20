---
"@magnitudedev/cli": patch
---

Harden Windows silent `/S` desktop auto-updates against transient NTFS file/directory locks, premature handoff before OS process exit, and low-disk-space failures:
- Retry transient Windows NTFS handle locks (`ERROR_ACCESS_DENIED`, `ERROR_SHARING_VIOLATION`, `ERROR_LOCK_VIOLATION`) with bounded backoff across `MagnitudeInstallGuard.dll` directory renames (`BeginReplacement`, `RollbackReplacement`, `RecoverReplacement`, `InstallCliLauncher`), `DELETE`-requested directory opens, and fresh-install stage publication (`CommitStage`).
- Add a pre-flight `CheckDiskSpace` check in `MagnitudeInstallGuard.dll` and `desktop.nsi` (plus mid-extraction fallback) using NSIS `SectionGetSize`, preserving distinct Win32 exit codes (`112` for `ERROR_DISK_FULL`, `32` for `ERROR_SHARING_VIOLATION`) in `.onInstFailed` and mapping them to actionable failure messages in both silent and foreground Windows updaters (as well as `ENOSPC` during update-helper staging).
- Pass the retiring desktop `ownerPid` through `WindowsUpdateHandoffRequest` and observe it via `WindowsProcessObserver` before acknowledging handoff readiness so the update helper waits for actual OS process termination after Electron closes its stdin pipe before invoking `magnitude-setup.exe /S`.

---
"@magnitudedev/cli": patch
---

Fix Windows Desktop silent auto-update failure handling, transient-lock retries, and diagnostics (#580):
- Retry transient NTFS sharing/lock errors across `MagnitudeInstallGuard.dll` inventory validation (`read_inventory`, `inspect_inventory_directory`, `open_installation_directory`), parent/stage opens, and CLI launcher staging, and allow `FILE_SHARE_DELETE` on read-only inventory/entry opens so antivirus scanners and retiring Electron child processes do not abort updates during pre-flight verification.
- Record exact installer and handoff diagnostics (timestamp, version, `$INSTDIR`, failing step, Win32 error code, and offending entry/detail) to `~/.magnitude/logs/update.log` via a new `LogInstallEvent` DLL export and structured handoff logging, and preserve distinct NSIS exit codes (`5`, `13`, `32`, `50`, `80`, `112`) mapped to actionable error messages.
- Surface actionable `InstallationFailed` error messages and version numbers in Settings -> About instead of hiding them behind generic retry copy.
- Automatically check for and download a newer channel release when retrying a previously failed channel update (`prepareInstall` in Desktop and foreground CLI maintenance) so users are not trapped retrying a stale broken installer after a fix ships.

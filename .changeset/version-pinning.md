---
"@magnitudedev/cli": patch
---

Add full-release version pinning and rollback across installers, CLI, Desktop UI, and `~/.magnitude/config.json` (#343):
- Store the pinned version in `~/.magnitude/config.json` (`pinnedVersion`), pausing automatic updates and idle background installs while keeping scheduled `/api/update?pinned=1` checks active, and automatically staging a target version when `config.json` is edited.
- Support `--version` / `MAGNITUDE_VERSION` in `install.sh` and `-Version` / `MAGNITUDE_VERSION` in `install.ps1` (for both CLI-only and Desktop installs, including Linux package downgrades and pre-pin release fallbacks).
- Add `magnitude update install <version>`, `magnitude update pin`, and `magnitude update unpin`, plus pinned state reporting in `magnitude status` and `magnitude update status`.
- Add **Settings → About → Release** dropdown with quick **`Revert to <previous>`** rollback (when a prior older release exists) and native confirmation dialog, plus paused **Settings → General → Automatic updates** with one-click **Unpin**.

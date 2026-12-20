---
"@magnitudedev/cli": patch
---

Fix the Windows desktop installer failing with error 3 (`ERROR_PATH_NOT_FOUND`) when installing to a custom folder on a fresh Windows profile where `%LOCALAPPDATA%\Programs` does not exist yet:
- Reuse the installer's reparse-safe `ensure_parent_directory` helper in `InstallCliLauncher` so missing parent directories of `%LOCALAPPDATA%\Programs\Magnitude CLI` are created with standard inherited ACLs (and junction/reparse parents are rejected) before creating and validating the private `Magnitude CLI` leaf directory.
- Trigger the `Desktop native ownership` (`windows-job-containment`) and `Hosted update acceptance` CI workflows on changes to `packages/release/native/**`, `packages/release/resources/windows/**`, `packages/release/scripts/build/windows-installer.ps1`, and `packages/release/scripts/test-windows-installer.ps1`.

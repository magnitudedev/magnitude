---
"@magnitudedev/cli": patch
---

Fix Windows installer release verification when pinning a specific version (`-Version` / `MAGNITUDE_VERSION`) by enabling Commander positional options on the root CLI program so `_verify-windows-installation --version <semver>` is not consumed by root `-v, --version`, and updating `install.ps1` to pass `--version=<semver>` as a single argument for compatibility with already-published 0.3.20–0.3.37 binaries.

---
"@magnitudedev/cli": patch
---

Detect Oh My Pi standalone release binaries on `PATH` (such as `omp-windows-x64.exe`, `omp-windows-arm64.exe`, `omp-darwin-*`, and `omp-linux-*`) as well as official installer locations (`$PI_INSTALL_DIR`, `%LOCALAPPDATA%\omp\omp.exe`, and `~/.local/bin/omp`), and update the Oh My Pi installation link and docs (#774).

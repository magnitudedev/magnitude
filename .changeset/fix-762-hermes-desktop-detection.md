---
"@magnitudedev/cli": patch
---

Detect Hermes Desktop v1.0.8 installations across macOS (`Hermes Agent.app` / `Hermes.app`), Windows (MSIX `WindowsApps` App Execution Aliases and unpacked installs), and Linux (unpacked AppImage payloads and `~/.local/bin`), including Windows MSIX reparse-point executable checks and legacy Windows `~/.hermes` config path fallback (#762).

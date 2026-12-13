---
"@magnitudedev/cli": patch
---

Enforce the Windows NSIS native-architecture guard (`CheckNativeArchitecture`) unconditionally in `desktop.nsi` before acquiring installation ownership so the Windows x64 installer rejects ARM64 hosts (directing users to the Windows ARM64 installer) rather than silently installing or overwriting native ARM64 installs under x64 emulation.

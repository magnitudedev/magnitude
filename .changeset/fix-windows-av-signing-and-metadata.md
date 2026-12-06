---
"@magnitudedev/cli": patch
---

Harden Windows code signing, PE metadata, and installer packaging to eliminate antivirus false positives and Smart App Control blocks (#335):
- Embed complete Windows PE `VS_VERSION_INFO` (`CompanyName = Magnitude AI Inc.`, proper `InternalName`/`OriginalFilename`), application icons, and Windows 10/11 `asInvoker` `RT_MANIFEST` across `magnitude-cli.exe`, `magnitude-service.exe`, `magnitude-inference.exe`, `magnitude-launcher.exe`, `desktop-host.node`, `MagnitudeInstallGuard.dll`, `Magnitude.exe`, and the NSIS installer/uninstaller.
- Authenticode-sign embedded `desktop-host.node` and `rg.exe` before Bun compiles them, sign all unsigned Electron helper DLLs (`dxcompiler.dll`, `ffmpeg.dll`, `libEGL.dll`, `libGLESv2.dll`, `vk_swiftshader.dll`, `vulkan-1.dll`) while preserving valid Microsoft signatures, stop obfuscating NSIS payloads as `000000.bin`, and enforce zero unsigned binaries in build/acceptance checks.
- Authenticode-sign `install.ps1` during install-script sync and add a WinGet 1.6.0 manifest generator (`MagnitudeAI.Magnitude`).

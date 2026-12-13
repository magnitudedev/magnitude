---
"@magnitudedev/cli": patch
---

Add native Windows ARM64 (`windows-arm64-msvc` / `aarch64-pc-windows-msvc`) support for Desktop, CLI, and inference engine—including bundled CUDA 13.5 NVRTC (`nvrtc64_130_0.dll` + `nvrtc-builtins64_135.dll`) targeting unified-memory Blackwell (`sm_121`, e.g. NVIDIA RTX Spark N1X), Vulkan 1.3, native ARM64 NEON/`i8mm` + Cranelift JIT CPU inference (`FlushInstructionCache` + Windows registry CPU brand discovery), native ARM64 `desktop-host.node` and `magnitude-launcher.exe`, NSIS installer native OS architecture guard (`IsWow64Process2`), auto-updater and `install.ps1` native OS architecture detection (immune to PowerShell 5.1 WOW64/Prism emulation), and parallel x64→arm64 cross-compilation with native `windows-11-arm` CI verification (#471).

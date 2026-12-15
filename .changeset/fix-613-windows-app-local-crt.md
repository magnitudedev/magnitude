---
"@magnitudedev/cli": patch
---

Place bundled Windows MSVC runtime DLLs in `bin/` beside `magnitude-inference.exe` so the Windows loader binds them ahead of older copies in `C:\Windows\System32`, and define `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` for Windows MSVC C++ builds to prevent `0xC0000005` startup crashes on machines with `MSVCP140.dll < 14.40` (#613).

---
"@magnitudedev/cli": patch
---

Remove the leading UTF-8 BOM from Authenticode-signed `install.ps1` so both documented Windows PowerShell one-liners (`irm https://magnitude.dev/install.ps1 | iex` and `& ([scriptblock]::Create((irm https://magnitude.dev/install.ps1))) -Desktop`) parse and execute cleanly in Windows PowerShell 5.1 and PowerShell 7, enforce pure-ASCII no-BOM invariants on render and sync, and automatically upgrade legacy BOM-prefixed landing scripts on release sync.

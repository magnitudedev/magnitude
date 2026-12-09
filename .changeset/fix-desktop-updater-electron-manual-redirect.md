---
"@magnitudedev/cli": patch
---

Fix Desktop in-app updater downloads failing with `"Could not download Magnitude ..."` across macOS, Windows, and Linux by executing `redirect: "manual"` requests through Electron's `net.request` (returning the real `3xx` `Response` and `Location` header instead of `net.fetch` throwing `Error: Redirect was cancelled`), while preserving Electron's proxy and Keychain authentication stack and logging underlying update transfer failures.

---
"@magnitudedev/cli": patch
---

Fix Windows service startup failure (`ERROR_INVALID_PARAMETER` / "Could not create the owned Windows process") when proxy or case-duplicate environment variables (such as `NO_PROXY` + `no_proxy` or `HTTP_PROXY` + `http_proxy`) are present (#419).

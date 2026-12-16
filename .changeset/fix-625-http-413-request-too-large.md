---
"@magnitudedev/cli": patch
---

Return HTTP 413 (`request_too_large` on Anthropic endpoints) for over-limit JSON request bodies instead of 400 (#436, #625).

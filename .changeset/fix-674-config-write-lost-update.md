---
"@magnitudedev/cli": patch
---

Fix config.json writes from different services overwriting each other, which could drop a model added during onboarding so its download was forgotten after a restart.

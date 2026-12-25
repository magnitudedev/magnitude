---
"@magnitudedev/cli": patch
---

Fix the agent skipping the middle of long files: when a read was cut to fit the context, it was told to continue after lines it had never been shown

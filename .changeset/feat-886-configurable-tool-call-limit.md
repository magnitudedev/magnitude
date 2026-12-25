---
"@magnitudedev/cli": patch
---

Make `maxToolCallsPerTurn` configurable (default 100, presets up to 1,000, custom `config.json` values, or Unlimited) in **Settings → Chat**, display the actual pause limit in the chat notice, and send a desktop notification when an agent turn pauses at the tool-call limit (#886).

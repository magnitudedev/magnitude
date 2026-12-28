---
"@magnitudedev/cli": patch
---

Fix Anthropic Messages ignoring `output_config.format`, so JSON schema output (Claude Code session titles, the Anthropic SDK's structured outputs) is enforced instead of returned as free text.

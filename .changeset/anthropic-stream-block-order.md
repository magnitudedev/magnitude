---
"@magnitudedev/cli": patch
---

Stop each streamed Anthropic Messages content block before the next one starts, as the Anthropic API does, so Anthropic SDK clients report each thinking, text and tool-use block when it ends instead of the last block repeated.

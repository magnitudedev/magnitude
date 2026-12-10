---
"@magnitudedev/cli": patch
---

Count the tokens an Anthropic Messages request reads from the prompt cache in the Usage page's input totals, and record cache hits for streamed Messages requests such as Claude Code's, so input, total tokens and the cached share match the same requests made over the OpenAI APIs.

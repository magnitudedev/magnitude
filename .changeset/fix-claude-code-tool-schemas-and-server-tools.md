---
"@magnitudedev/cli": patch
---

Accept ECMA-262 regex patterns (such as `\0` escapes in Claude Code's `Artifact` tool) in JSON schemas and ignore non-custom Anthropic server/built-in tool declarations (such as `web_search_*`) on local Anthropic Messages endpoints (#639).

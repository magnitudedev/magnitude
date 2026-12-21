---
"@magnitudedev/cli": patch
---

Scope each chat session to a working folder:

- Pick a working folder inline in the empty chat prompt (`What would you like to work on in <folder>?`) from recent folders, Home, or the native/in-app folder chooser; persist the immutable folder in session metadata (`meta.config.cwd`, defaulting legacy sessions to Home).
- Ground relative paths and default searches for agent tools (`read`, `write`, `edit`, `glob`, `grep`, `shell`), `@` file mentions (including recent-mention scoping), and the right-hand Files panel in the session's working folder while keeping explicit `~/...` and absolute paths outside it accessible.
- Group recent chats by folder in the left sidebar with collapsible folder headers and per-folder `+` triggers to start a new chat in that folder.

---
"@magnitudedev/cli": patch
---

Prevent unexpected macOS folder permission prompts when opening Chat or searching from the home folder:

- Defer `@` file-mention searches until `@` is actually typed in the Chat composer instead of scanning the home folder on mount.
- Keep empty `@` mentions at depth 1 and skip descending into `Desktop`, `Documents`, `Downloads`, and system/media folders (`Library`, `AppData`, `Applications`, `Movies`, `Music`, `Pictures`, `Public`) during implicit home-wide `@` and File Tree searches, while still matching their top-level folder names and rooting searches inside a folder when explicitly prefixed (e.g. `@Downloads/...`) or drilled into via `Tab`.
- Prune top-level home system and media folders before opening them during home-wide agent `glob` and `grep` searches while preserving explicit searches inside those folders.

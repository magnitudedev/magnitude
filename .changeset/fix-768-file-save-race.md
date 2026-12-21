---
"@magnitudedev/cli": patch
---

Serialize guarded file writes, moves, and removals per canonical path in the ACN file system manager so simultaneous saves from the same base version cannot silently overwrite each other instead of returning `FileChangedOnDisk`.

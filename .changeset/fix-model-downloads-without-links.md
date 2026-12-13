---
"@magnitudedev/cli": patch
---

Fix model downloads into a folder on an exFAT or FAT32 drive, which cannot link a snapshot entry to its blob: the verified blob is moved into the entry, after the snapshot is published, and recorded in `blobs/<key>.relocated`, so a download is stored once and a failed or interrupted publication never discards a downloaded blob. Snapshot resolution, package presence, retries and removals honour the record; only a second snapshot keeping the same content copies it, locally.

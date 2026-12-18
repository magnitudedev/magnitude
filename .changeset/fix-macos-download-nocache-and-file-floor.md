---
"@magnitudedev/cli": patch
---

Prevent multi-GB model downloads, copies, and integrity checks from flooding the OS file cache (macOS `F_NOCACHE` + `F_RDAHEAD=0` with 1 MiB buffered writes; Linux `POSIX_FADV_DONTNEED` after synced checkpoints and streamed reads), and fix macOS `file_floor()` so steady background file I/O cannot permanently latch gigabytes of clean file cache into `others`.

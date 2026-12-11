---
"@magnitudedev/cli": patch
---

Replace the 2-second `notify::PollWatcher` on Windows with a native IOCP `ReadDirectoryChangesW` watcher that opens watched directories in O(1) without directory traversal, passes `lpBytesReturned = NULL` for async calls, and drains all pending overlapped I/O via `CancelIoEx` before teardown; share a single ignored-directory predicate across model discovery and filesystem watching to skip OS volume/system directories (`$RECYCLE.BIN`, `System Volume Information`, `$WinREAgent`, `Config.Msi`, `Recovery`, `lost+found`) and hidden dot-directories; cap total visited entries during recursive model scans; offload async `rewatch()` setup via `spawn_blocking`; and stop `openLogFile` from appending past `maxBytes` when both rename and in-place truncate fail under an external file lock ([#502](https://github.com/magnitudedev/magnitude/issues/502)).

---
"@magnitudedev/cli": patch
---

Fix the model folder failing with `inventory I/O failed: Could not open model storage … failed to initialize model inventory` on Windows exFAT/FAT32 drives and SMB network shares: the shared on-disk store (`seismic_io::Store`) no longer requires NTFS POSIX rename/delete semantics. The volume's own `FILE_SUPPORTS_POSIX_UNLINK_RENAME` flag decides how a file readers hold open is replaced: atomically (NTFS, POSIX, unchanged) or by setting the old version aside first, which lockless readers read while the new one moves into place, and which a crash between the two renames leaves to be put back instead of lost: every writer, listing, hold and sweep of a record finds or restores that version first, and nothing a reader may hold open is deleted under its own name.

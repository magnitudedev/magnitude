---
"@magnitudedev/cli": patch
---

Fix model downloads into a folder on an exFAT or FAT32 drive, which cannot link a snapshot entry to its blob: the verified blob is moved into the entry, inside the snapshot's stage so the snapshot is published whole, and recorded in `blobs/<key>.relocated`, a file of the model store, so a download is stored once and a failed or interrupted publication never discards a downloaded blob. Snapshot resolution, package presence, retries and removals honour the record, and deleting a snapshot frees its entries' bytes even while another snapshot keeps the same content. Only a second snapshot keeping the same content copies it, locally, through the same space, cancellation and integrity checks as a download. On FAT32 a model with a file over 4 GiB is refused before it downloads, saying why.

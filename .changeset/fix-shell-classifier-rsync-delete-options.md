---
"@magnitudedev/cli": patch
---

Flag every rsync `--delete*` option as mass-destructive in `@magnitudedev/shell-classifier` so `--delete-excluded` and `--delete-missing-args` no longer classify as `normal`. The previous allowlist only covered `--delete`, `--delete-before`, `--delete-during`, `--delete-delay`, and `--delete-after`, so `rsync -a --delete-excluded --exclude=*.tmp src/ dst/` would silently bypass the mass-destructive tier even though it deletes excluded files from the destination.

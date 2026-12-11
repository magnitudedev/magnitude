---
"@magnitudedev/cli": patch
---

Cap the append-only diagnostics files (`sessions/<id>/logs.jsonl` and `traces/<id>/traces.jsonl`) at 10 MiB with a single rotated copy (`<file>.1`), so a long-running `magnitude serve` can no longer grow them until writes start failing with ENOSPC. Clearing a session's log removes its rotated copy as well ([#439](https://github.com/magnitudedev/magnitude/issues/439)).

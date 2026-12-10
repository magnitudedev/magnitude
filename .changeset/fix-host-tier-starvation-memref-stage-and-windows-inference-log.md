---
"@magnitudedev/cli": patch
---

Fix streamed `HostTier` starvation during active requests, stop clamping Linux CUDA `HostTier` to POSIX `RLIMIT_MEMLOCK`, restore dynamic staging and `vram_stage` allocation after banks grow from `floor=6`, and harden Windows `inference.log` rotation/reopen so transient file locks no longer mute logging (#413, #418).

---
"@magnitudedev/cli": patch
---

Move idle elastic expert-bank home rehoming and SSD fill off the inference scheduler thread onto the bank storage thread with per-batch preemption and live UMA supply guards so incoming chat prompts no longer stall behind multi-second background disk imports, fix `all_whole_published` whole-residency accounting below `max_slots`, stop runtime drafter yield from force-restoring and oscillating when the bank reaches whole residency, and report `Queued` progress before awaiting worker admission.

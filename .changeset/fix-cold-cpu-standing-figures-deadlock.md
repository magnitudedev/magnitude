---
"@magnitudedev/cli": patch
---

Fix a cold-start deadlock on CPU hosts (including fresh Docker containers) where an immediate `models load` paused background catalog assessments while waiting on standing-figure measurements that were waiting for those paused assessments to settle.

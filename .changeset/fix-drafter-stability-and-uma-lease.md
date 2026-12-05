---
"@magnitudedev/cli": patch
---

Fix cold-start drafter reloads and UMA partial-lease deadlocks:
- Settle automatic drafter admission against measured standing records before locking the load target, and keep in-flight and ready instances stable across background `Auto` drafter transitions without triggering unnecessary replacement reloads.
- Bound partial host-record leases to `seeded_from` and scope extension membership to `lent_claimed` so released or seeding bulk-extension records cannot deadlock subsequent passes on unified-memory devices.

author: @thrgreenwald

---
"@magnitudedev/cli": patch
---

Fix a worker crash (`head was bound before submission`) during prompt-end drafter seeding on multi-chunk prompts after a runtime drafter yield re-probe window opened at idle: stop chaining/pipelining planned chunks or continuations that require the optional drafter head while the head is unbound, refuse unbound-head claims in `claim_slots`, activate idle optional components before provisioning claims, and preserve an open prompt group class when restoring a parked drafter head.

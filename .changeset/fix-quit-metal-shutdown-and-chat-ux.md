---
"@magnitudedev/cli": patch
---

Fix shutdown hang and GPU teardown on Quit, and polish chat UX:

- Cancel active in-app agent turns before ACN shutdown drain so quitting during a model load or generation no longer hangs for 30 seconds.
- Gracefully unload and reap inference workers on service shutdown instead of force-killing active Metal/GPU workers mid-execution.
- Show "Stopping Magnitude…" instead of "Starting Magnitude…" while the desktop app is shutting down.
- Collapse single-action activity groups (a lone thought or tool call) to one disclosure level in chat.
- Add a native right-click context menu (Cut, Copy, Paste including images, Select All, spelling suggestions, Copy Link) in the desktop app.

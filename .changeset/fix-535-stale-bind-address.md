---
"@magnitudedev/cli": patch
---

Fix service crash-loops when `network.bind` in `config.json` points to an IP address that no longer exists on any local interface (#535):

- Classify HTTP socket bind failures via OS socket probes (`EADDRNOTAVAIL`, `EADDRINUSE`, `EACCES`) instead of surfacing Bun's generic `"Failed to start server. Is port 10100 in use?"` message for every failure.
- Fall back to loopback (`127.0.0.1`) with a clear warning when the configured `network.bind` address is unavailable (`EADDRNOTAVAIL`) so the desktop app and CLI still start and Settings → Network access remains reachable to select a valid interface.
- Surface the startup fallback warning cleanly in Settings → Network access and CLI server reach output while reporting zero external reachable addresses.

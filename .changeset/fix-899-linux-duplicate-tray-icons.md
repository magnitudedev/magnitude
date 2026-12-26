---
"@magnitudedev/cli": patch
---

Fix duplicate and leaking Linux tray icons on COSMIC and other StatusNotifierWatcher Wayland desktops by waiting for the Linux tray host check before creating the initial tray icon (#899).

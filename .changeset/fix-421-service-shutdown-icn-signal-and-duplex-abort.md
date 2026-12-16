---
"@magnitudedev/cli": patch
---

Fix clean service shutdown crashes on Linux/macOS: treat signal-terminated ICN exits during expected shutdown as clean retirement rather than unexpected crashes, give ICN a 3s graceful shutdown window before escalating to SIGKILL, and attach a baseline error listener to the Unix owned-control Duplex channel so tearing it down does not throw Bun's unhandled `AbortError` ([#421](https://github.com/magnitudedev/magnitude/issues/421)).

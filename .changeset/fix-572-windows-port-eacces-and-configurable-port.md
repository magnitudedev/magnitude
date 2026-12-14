---
"@magnitudedev/cli": patch
---

- Distinguish Windows `WSAEACCES` (10013) reserved port range failures (Hyper-V / WinNAT `excludedportrange`) from port-in-use conflicts when nothing is accepting connections on the service port, surfacing the OS error code, `netsh int ipv4 show excludedportrange protocol=tcp` hint, and port configuration options instead of falsely reporting the port as already in use (#572).
- Allow configuring the main Magnitude HTTP server port via `network.port` in `config.json` or the `MAGNITUDE_PORT` environment variable (defaults to `10100`), shared consistently across Desktop, CLI, and the ACN service (#572).

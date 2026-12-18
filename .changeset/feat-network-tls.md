---
"@magnitudedev/cli": patch
---

Serve network access over HTTPS: `network.tls` in config.json names PEM certificate and key files, and the address set in `network.bind` serves HTTPS with them while loopback stays plain HTTP for this computer.

# Remote access

Magnitude serves its inference API on port 10100 of the computer running it. By default only that computer can reach it.

## Base URLs

- OpenAI-compatible: `http://ADDRESS:10100/inference/v1`
- Anthropic-compatible: `http://ADDRESS:10100/inference/anthropic`

On the same computer, `ADDRESS` is `127.0.0.1` and no API key is needed. Send any value if the client requires one.

## From another device

Enable Network access in Magnitude Settings, or set `network.enabled`, `network.bind`, and `network.apiKey` in the server's configuration file, `~/.magnitude/config.json` (`%USERPROFILE%\.magnitude\config.json` on Windows):

```json
{
  "network": {
    "enabled": true,
    "bind": "100.64.1.5",
    "apiKey": "A_LONG_RANDOM_KEY"
  }
}
```

For `bind`, use an IP address assigned to the server, or omit it to serve every interface. Use a long, randomly generated key. Restart Magnitude after changes. The address can be on a local network or a private network such as Tailscale. Send the key as `Authorization: Bearer KEY` or `x-api-key: KEY`. By default on native installs, network access exposes only the inference endpoints (`/inference/v1` and `/inference/anthropic`); the browser app and `/rpc` stay loopback-only (open the app remotely through an SSH tunnel). To opt in to the remote web interface on a native install, also set `"remoteApp": true` under `network` (or enable **Remote web interface** in **Settings → Network**) and restart — remote browsers sign in with `network.apiKey` (always required even if `requireApiKey` is `false`), and host-level settings remain loopback-only. Bind to a private IP such as Tailscale (`100.x.y.z`) when enabling `remoteApp`. In Docker containers, `remoteApp` is always on and the network key signs in to the container's browser app at `:10100`.

To serve that address over HTTPS, add `"tls": { "certificate": "/path/to/cert.pem", "key": "/path/to/key.pem" }` under `network`: PEM files of the certificate (with its chain) and its private key, readable by the account running Magnitude. `bind` must then be that IP address: this computer's own clients keep using plain HTTP on `127.0.0.1`, so HTTPS gets a listener of its own. Other devices use `https://ADDRESS:10100` and must trust the certificate's issuer. Restart Magnitude after replacing the files.

Check the connection:

```sh
curl -H "Authorization: Bearer KEY" http://ADDRESS:10100/inference/v1/models
```

| Response | Meaning |
| --- | --- |
| Connection refused | Network access is off, or the chosen address does not include this network. |
| 401 | Missing or changed API key. |
| 421 | Hostname not accepted. Use an IP address, or the user adds the name to `network.allowedHosts` in that configuration file. |

## Remote inference server

On the remote computer, install the CLI only (see `magnitude docs headless`), turn on Network access
in its `~/.magnitude/config.json` as above, and run `magnitude serve`. To keep it serving after logout
and across restarts, set it up as a background service that starts at boot, as described in
`magnitude docs headless`; ask your user before doing that. `magnitude status` on the remote computer
shows the addresses other devices can use, never the key.

Without a background service, leave the terminal running `magnitude serve` open. Use another SSH
session for commands such as `magnitude models list` and `magnitude models load <model-id>`. Ctrl+C
stops it. While the desktop app is open on that computer, it serves instead, and `serve` waits until
the app quits.

For direct access, enable Network access and use the server address and API key in your client. To connect through SSH without enabling Network access, open a tunnel on your own computer:

```sh
ssh -N -L 10101:127.0.0.1:10100 user@server
```

Keep the tunnel running and use `http://127.0.0.1:10101/inference/v1` locally. No Magnitude API key
is needed through this loopback tunnel. Model management commands still run on the remote computer.

## Linux servers set up by older versions

A Linux server set up as a system service by an earlier version of Magnitude keeps working after it
updates: it still runs as `magnitude.service` under the `magnitude` account, with the same address, port and key.
Its data and configuration are in `/var/lib/magnitude/.magnitude/`, so its configuration file is
`/var/lib/magnitude/.magnitude/config.json`. Logs: `journalctl -u magnitude`. Other accounts can't use or
control that service with the `magnitude` command: `magnitude status` reports it as another account's.

## Updates on a server

A CLI-only install updates itself while `serve` runs, between requests, and clients reconnect when it
is back. See `magnitude docs headless`.

## WSL

Inside WSL on Windows, `127.0.0.1` is the Linux distribution, not Windows. With WSL mirrored networking, `http://127.0.0.1:10100` works. Otherwise use the Windows host address from `ip route show default | awk '{print $3}'` with Network access on and the API key.

## Docker

The `magnitudedev/magnitude` image runs `magnitude serve` and always accepts connections on every
interface with an API key. `MAGNITUDE_NETWORK_KEY` sets the key, and `MAGNITUDE_ALLOWED_HOSTS` adds host
names, comma-separated. Use the port the container publishes on its host, such as
`http://HOST:10100`, not the container's own `127.0.0.1`. Run commands inside it with
`docker exec <container> magnitude ...`.

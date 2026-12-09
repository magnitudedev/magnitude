---
name: magnitude
description: Operate Magnitude local inference through its headless CLI — serve, recommend and pull hardware-fit models, monitor acquisition and loading, and connect agent harnesses. Use for Magnitude service, model, setup, or harness requests.
---

# Magnitude

Magnitude profiles the local machine, assesses compatible model configurations, acquires and runs
selected models, and connects them to supported agent harnesses.

Magnitude is installed either as the desktop app, which includes the CLI, or as the CLI only. Both
have the same app for first-time setup and choosing models: the desktop app shows it in a window, and
with the CLI only it is in a browser while `magnitude serve` runs. Direct first-time setup to the app;
do not recreate an onboarding wizard or launch a terminal harness. For requested model operations,
use the headless commands and observe their reported progress.

If `magnitude` is not on `PATH`, install it:

```sh
curl -fsSL https://magnitude.dev/install.sh | sh     # macOS / Linux CLI only
irm https://magnitude.dev/install.ps1 | iex          # Windows PowerShell CLI only
```

Desktop installers: https://magnitude.dev/download. Docs: https://docs.magnitude.dev. Bundled agent
docs: `magnitude docs` (topics include `cli`, `headless`, `recommendations`, `custom-models`,
`remote-access`, `custom-endpoints`, `speculative-methods`).

## Running the service

Model and connection commands use a running service and never start one.

- When the user asks to open Magnitude or start guided setup, run `magnitude app open`. It shows the
  desktop app's window, which starts the service, or with the CLI only opens the app in a browser.
- Without a display (over SSH, or on a server), or when `app open` can't open anything, run
  `magnitude serve`. It works with either install and serves until stopped, so start it in its own
  terminal, or, after asking the user, in the background as described in `magnitude docs headless`.
  While the desktop app is open it serves instead, and `serve` waits.
- In a Docker container, the image already runs `magnitude serve`. The app and API are at the port
  the container publishes on its host, not at the container's own `127.0.0.1`.
- Check with `magnitude status`. Stop a foreground server with Ctrl+C.

## Models and hardware

- `magnitude hardware` shows detected GPUs, memory, and active model placement. On multi-GPU
  machines, `magnitude devices list` and `magnitude devices set <auto | device-numbers...>` inspect
  and control which devices local inference pools.
- `magnitude models recommend` lists the models that run well on this computer (optional
  `--country <ISO-3166-1-alpha-2>`, `--limit <count>`).
- `magnitude models pull <model-id>` downloads one. Accepts a Magnitude model ID, Hugging Face link,
  or `owner/repo[:QUANT]`. Options include `--drafter`, `--force`, and `--only projector|drafter`.
- Observe with `magnitude models list`, `magnitude models show <model>`, and `magnitude status`.
  Assessment, downloads, and loading are background work; observation commands return current state
  and never wait for them to settle.
- `magnitude models load <model-id>` / `magnitude models stop [model-id]` load or stop models.
- Every `hardware`, `models`, and `hf` command accepts `--json` for machine-readable output.
- For gated Hugging Face models: `magnitude hf login` (device code; works over SSH),
  `magnitude hf status`, `magnitude hf logout`.

See `references/cli.md` for the full non-interactive command list, and `magnitude docs recommendations`
/ `magnitude docs custom-models` for ranking evidence and adding models from Hugging Face or disk.

## Connections

- `magnitude connections list` inspects installed agents and connection state.
- `magnitude connections connect <harness>` connects an agent on this computer, with
  `--set-model <model-id>` to choose its model and `--install-skill` to install or refresh the
  bundled Magnitude skill. The desktop app's Connect does the same; in a browser, the app gives
  setup instructions instead.
- Harness IDs: `pi`, `opencode`, `hermes`, `openclaw`, `codex`, `claude-code`, `oh-my-pi`, `cline`.
- `magnitude connections sync [harness]` refreshes; `magnitude connections remove <harness>`
  disconnects.
- Connecting configures the agent; it does not launch it. Keep Magnitude running while the agent
  uses local models.

For other computers, containers, or WSL, read `magnitude docs remote-access`. For OpenAI/Anthropic
API clients that are not listed harnesses, use the `magnitude-api` skill.

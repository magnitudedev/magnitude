# Magnitude agent plugin

Agent skills for operating Magnitude, calling its local inference API, and contributing to this
repository. Listed from the agent-agnostic marketplace at
[`.agents/plugins/marketplace.json`](../../.agents/plugins/marketplace.json).

## Skills

| Skill | Purpose |
| --- | --- |
| `magnitude` | Headless CLI: serve, models, hardware, connections |
| `magnitude-api` | OpenAI/Anthropic-compatible API on port 10100 |
| `magnitude-contribute` | Monorepo contribution workflow and package boundaries |

## Install

From a checkout of this repo, or after publishing to GitHub:

```sh
# Agent-agnostic / Codex marketplace
codex plugin marketplace add magnitudedev/magnitude
codex plugin install magnitude@magnitude

# Claude Code (same plugin directory)
claude plugin marketplace add magnitudedev/magnitude
claude plugin install magnitude@magnitude
```

Local checkout:

```sh
codex plugin marketplace add ./path/to/magnitude
```

Then enable the `magnitude` plugin and use the skills above. Install the Magnitude app or CLI from
https://magnitude.dev before running product commands.

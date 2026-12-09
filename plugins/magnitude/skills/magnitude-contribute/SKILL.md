---
name: magnitude-contribute
description: Contribute to the Magnitude monorepo — engineering principles, package boundaries, CLI vs inference vs desktop ownership, mrig hardware checks, changesets, and PR expectations. Use when editing this repository or preparing a Magnitude contribution.
---

# Contribute to Magnitude

Magnitude runs AI models locally. Most deep work is the inference engine in `inference/` (Rust
engine, Seismic kernel language/compiler, native kernels for Metal/CUDA/Vulkan/CPU, and `mrig` for
hardware checks). Product surfaces live in `cli/`, `desktop/`, `web/`, `packages/`, and
`integrations/`.

Read `AGENTS.md` (symlinked as `CLAUDE.md`) and the nearest package `AGENTS.md` before changing a
subsystem. Human-written issue/PR descriptions are expected; see `CONTRIBUTING.md`.

## Engineering principles (always)

1. **Widest first** — fix the root cause and the class of issue, not one symptom; structure before detail.
2. **Minimal entropy** — one owner per responsibility; no competing implementations; logic must earn its existence.
3. **Correct by construction** — invalid states have no representation; treat impossible paths as panics/invariant violations, not soft guards layered on top.
4. **Strict upgrade** — every change is equal or better on correctness, performance, and cleanliness unless the requirements explicitly trade off.

## Where to work

| Area | Path | Notes |
| --- | --- | --- |
| Inference engine | `inference/` | See `inference/AGENTS.md`. Clippy blocks. Hardware work goes through `mrig`. |
| Headless CLI | `cli/` | See `cli/AGENTS.md`. Finite commands + `serve`; no TUI/chat onboarding. Import product APIs only from `@magnitudedev/client-common` and `@magnitudedev/sdk`. |
| Desktop | `desktop/` | Onboarding and visual interaction belong here, not the CLI. |
| Shared client logic | `packages/client-common/` | State ownership and Effect-scoped resources — read its `AGENTS.md` before CLI/desktop state changes. |
| Harness connections | `packages/harness-connections/` | Agent connect/skill install; bundled product skill is `magnitude-skill.md`. |
| Docs site | `docs/` | Mintlify MDX; public site https://docs.magnitude.dev. |
| Agent plugin / skills | `plugins/magnitude/`, `.agents/plugins/` | This marketplace contribution; keep skills grounded in real CLI/API docs. |

Package manager: Bun (`packageManager` in root `package.json`). Rust workspace under `inference/`.

## Checks and measurements

Hardware checks and measurements run only through `mrig`:

```sh
uv run --project inference/evaluation mrig --help
uv run --project inference/evaluation mrig … --purpose "…" --estimate …
```

Rules from root `AGENTS.md`:

- Run a check only when you need information to decide the next step (or verify a completed change).
- Cheapest check first: `read/reason → compile → unit test → kernel bench → model step → whole model`.
- Validate in batches; correctness before timing. Check `mrig runs` before starting duplicates.
- Inference: `mrig check` runs workspace clippy. Windows-touching code: `bun run check:windows` when applicable.

Repo scripts (from root `package.json`) that are commonly relevant:

- `bun run test` — Bun tests after version generation
- `bun run typecheck` — Turbo + release script typecheck
- `bun run icn:check` / `bun run icn:test` — Cargo check/test for the inference workspace
- `bun run icn:doctor` — service doctor
- `magnitude docs cli` (installed CLI) — product command contract agents should follow

Do not invent CLI flags or Cargo packages. Prefer reading existing docs and `--help` output.

## Changesets and PRs

`CONTRIBUTING.md` expects GitHub Issues/PRs with labels (`type:`, `os:`, `backend:` when relevant), a
human-written description, justification, and an explanation of testing. Implementation PRs that
touch versioned packages should include a patch changeset (`bun run changeset` / files under
`.changeset/`) with a brief single-line descriptor. Prefer targeted, clearly scoped bug fixes.

Do not add strawman unit tests that do not demonstrate a meaningful property of the system.

## Agent plugin layout (this repo)

- Marketplace: `.agents/plugins/marketplace.json` (agent-agnostic listing)
- Plugin: `plugins/magnitude/` with `.codex-plugin/plugin.json`, `.claude-plugin/plugin.json`, and
  `skills/*/SKILL.md`
- No `.cursor-plugin` directory

When extending skills, ground every command and URL in `docs/`, `cli/src/agent-docs/`, or
`magnitude --help` / `magnitude docs <topic>`.

See `references/workflow.md` for a short contribution checklist.

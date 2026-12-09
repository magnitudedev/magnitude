# Contribution checklist

1. Branch from current `main` (or the project's preferred base).
2. Read root `AGENTS.md` and the `AGENTS.md` for every package you touch.
3. Prefer the widest correct fix; keep a single owner for the responsibility you change.
4. Validate with the cheapest decisive check (`mrig` for hardware/engine paths; Bun/Cargo tests for
   the touched package).
5. Add a patch changeset when the change affects a versioned package.
6. Write a human PR description: why, approach, how you tested (prefer AI-manual or human-manual
   over empty unit tests).
7. Label issues with `type:`, `os:`, and `backend:` when they apply.

Useful entry points:

- Product CLI contract: `cli/src/agent-docs/topics/cli.md` / `magnitude docs cli`
- Inference workflow: `inference/AGENTS.md`
- CLI boundaries: `cli/AGENTS.md`
- Public docs: `docs/` → https://docs.magnitude.dev

# Contributing to Magnitude

Contributions should be conducted through GitHub Issues and PRs.

It is expected that contributions involve AI-generated content. However, to facilitate useful discussion, issues and PRs should include human-written descriptions. Ideally, designate human and AI written sections clearly.

Issues and PRs should be created to address a real, user-facing suggestion or concern - not arbitrary code quality or internal tooling problems, unless those actually affect you as a contributor and are pertinent to a contribution you are making.

## Issues

Issue titles are tagged automatically (`[Bug]`/`[Feature Request]`, `[Engine]`/`[Agent]`/`[Other]`, plus `[OS]` and `[Backend]` when applicable), so you don't need to add labels or title tags yourself. Instead, include the relevant details in the description so the issue can be triaged and reproduced:
- Your OS (`macOS`, `Windows`, or `Linux`), Magnitude version, and hardware (GPU / RAM) when relevant
- The model / quant involved, exact error message, and steps to reproduce
- **Full log files** from `~/.magnitude/logs` (`%USERPROFILE%\.magnitude\logs` on Windows, or `/data/.magnitude/logs` in Docker) — attach the complete files rather than short excerpts (each is size-capped; if you restarted after a crash, attach the `.1` rotated file too):
  - `inference.log` — model loading, GPU/backend, kernel compilation, memory, performance, or inference crashes
  - `service.log` — service startup, downloads, agent/API/connection issues, or worker supervision
  - `desktop.log` — desktop app UI, tray, window, or renderer issues
  - `update.log` — installer or in-app update failures (when present)

If you're unsure which log applies, attach `inference.log`, `service.log`, and `desktop.log`. Remove any private project data or prompts before sharing.

## Pull Requests

If a PR involves an implementation that is one-shot by an agent with no meaningful human steering or validation, it is preferable to submit an Issue instead.

Any PR should involve:
- Clear justification for the change and the implemented approach
- A corresponding patch changeset with a brief single-line descriptor
- A human written description somewhere, AI written portion optional
- Implementation that is aligned with codebase patterns and high quality
- Explanation of testing conducted - preferably "AI-manual" or even better "Human-manual" rather than strawman unit tests
- Do not include unit tests that do not demonstrate a meaningful property of the system

No particular domains of the codebase are necessarily on or off-limits for contributions, but targeted, clearly scoped changes that solve a specific bug are most likely to be accepted.

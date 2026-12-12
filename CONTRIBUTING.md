# Contributing to Magnitude

## Run from source on Linux

Install Git, the Bun version in [`package.json`](package.json), Rust via rustup,
and a C/C++ toolchain (for example, `build-essential` on Debian and Ubuntu).
Rustup uses the version pinned in [`rust-toolchain.toml`](rust-toolchain.toml).
For Desktop, use Node.js 24 and have the Electron system libraries installed.

Start at the root of a Git checkout.

```sh
bun run bootstrap
bun run dev:client --help
```

`bootstrap` installs the locked workspace dependencies. The help command checks
that the CLI loads before you build the inference engine.

Build the engine and run the CLI server in the foreground with this command.

```sh
bun run dev serve
```

The first build needs network access to resolve the model catalog and stage the
inference runtime. The server uses `~/.magnitude-desktop-dev` and port `11101`
by default. Press Ctrl+C to stop it.

For the development Desktop app, build the engine and set up Electron before
launching.

```sh
bun run icn:build
bun run desktop:setup
bun run desktop
```

See [Inference build and test](inference/README.md#build-and-test) for engine
checks and the local installation layout.

## Submitting changes

Contributions should be conducted through GitHub Issues and PRs.

It is expected that contributions involve AI-generated content. However, to facilate useful discussion, issues and PRs should include human-written descriptions. Ideally, designate human and AI written sections clearly.

Issues and PRs should be created to address a real, user-facing suggestion or concern - not arbitrary code quality or internal tooling problems, unless those actually affect you as a contributor and are pertinent to a contribution you are making.

Label every issue so it can be triaged:
- A type: `type: bug` or `type: feature request`
- The operating system it affects: `os: macos`, `os: windows`, or `os: linux`
- The inference backend it affects, when relevant: `backend: metal`, `backend: cuda`, `backend: vulkan`, or `backend: cpu`

Apply more than one `os:` or `backend:` label if the issue spans several, and leave them off if it is platform-independent.

If a PR involves an implementation that is one-shot by an agent with no meaningful human steering or validation, it is preferrable to submit an Issue instead.

Any PR should involve:
- Clear justification for the change and the implemented approach
- A corresponding patch changeset with a brief single-line descriptor
- A human written description somewhere, AI written portion optional
- Implementation that is aligned with codebase patterns and high quality
- Explanation of testing conducted - preferably "AI-manual" or even better "Human-manual" rather than strawman unit tests
- Do not include unit tests that do not demonstrate a meaningful property of the system

No particular domains of the codebase are necessarily on or off-limits for contributions, but targetted, clearly scoped changes that solve a specific bug are most likely to be accepted.

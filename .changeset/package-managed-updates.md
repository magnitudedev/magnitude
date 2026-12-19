---
"@magnitudedev/cli": patch
---

Let package managers disable the built-in updater at build time. A build made with `--define 'process.env.MAGNITUDE_UPDATES_MANAGED_BY="Homebrew"'` reports updates as unavailable, naming the package manager, instead of checking, downloading, or installing them.

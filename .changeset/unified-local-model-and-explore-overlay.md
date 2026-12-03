---
"@magnitudedev/cli": patch
---

Unify catalog and custom models into a single `LocalModel` model registry keyed by canonical `hf:` IDs with a read-only Explore overlay, enabling editing and swapping drafters on recommended models and automatically migrating legacy `<base>:<variant>` IDs across `config.json`, `serving-usage.sqlite`, and transcripts. Also unify Explore group slug resolution across `models show` and `models pull`, prevent `withheld` from coexisting with an active built-in drafter, deduplicate the `models show` Drafter row, resolve release bundle headers when assessing explicit drafters, and report active download outcomes on sync.

author: @thrgreenwald

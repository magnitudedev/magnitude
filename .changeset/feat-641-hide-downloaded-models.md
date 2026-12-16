---
"@magnitudedev/cli": patch
---

Allow hiding any downloaded model from model selection without deleting its files (#641):
- Allow `magnitude models hide <model-id>` and `HideModel` RPC to hide Magnitude-downloaded models (as well as externally found models) while keeping their files, drafters, and settings intact; clean up `models.hidden` when a hidden downloaded model is later removed.
- Add `--hidden` flag to `magnitude models list` alongside `--all` to show hidden models, and resolve explicit loads/inference requests for hidden models immediately in ICN without waiting on skipped background assessments (respecting pinned fixed context choices).
- Add `Hide model` to the row `⋯` menu for all downloaded models in the Desktop/Web UI, enrich the expandable `Hidden` disclosure below the model list with a `Hidden` badge, quant/size details, one-click `Show`, and optional deletion, and offer one-click `Show in Your models` in Explore for already-downloaded hidden models.

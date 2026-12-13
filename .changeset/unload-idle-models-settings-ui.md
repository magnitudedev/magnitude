---
"@magnitudedev/cli": patch
---

Add **Unload idle models** to **Settings → General** (15 minutes to 4 hours, or **Never**), with live updates that apply immediately without restarting the inference service or unloading the active model. Also supports `"modelIdleTimeoutMinutes": null` in `config.json` and `--model-idle-timeout-minutes 0` / `never` on the inference service CLI.

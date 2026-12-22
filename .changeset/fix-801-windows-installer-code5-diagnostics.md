---
"@magnitudedev/cli": patch
---

Fix Windows installer and daemon lock `code 5` failures by avoiding unconditional `WRITE_DAC` requests on private state directories, upgrading legacy ACLs safely via `OpenFileById`, and surfacing specific error diagnostics instead of misleading tray prompts (#801)

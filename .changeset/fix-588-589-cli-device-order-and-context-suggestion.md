---
"@magnitudedev/cli": patch
---

- Resolve `magnitude memory set --device N`, `magnitude memory show`, `magnitude hardware`, and UI GPU memory views through the same canonical active-first GPU ordering as `magnitude devices list` and `magnitude devices set`, preventing VRAM limits from being written to the wrong GPU when the active GPU is not at raw index 0 (#588).
- Format copy-pasteable CLI context arguments with binary `k`/`m` suffixes only for exact binary multiples and exact token counts otherwise (e.g. `131000` instead of `131k`), and list the exact copy-pasteable context sizes in `invalid_context_rung` errors so suggested context values always round-trip and pass validation (#589).

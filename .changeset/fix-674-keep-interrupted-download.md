---
"@magnitudedev/cli": patch
---

Keep an interrupted model download when the service starts without a network, so it resumes on a later start, and offer "Download" for an added model whose files aren't here instead of showing "Measuring…" forever ([#674](https://github.com/magnitudedev/magnitude/issues/674))

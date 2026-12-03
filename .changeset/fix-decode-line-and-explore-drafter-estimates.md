---
"@magnitudedev/cli": patch
---

Fix decode speed estimates across quantizations in Explore: stop applying the multi-row `DecodeLine` floor (measured at 4–8 rows) to single-row decode and `composition()`, restoring per-quant memory-bandwidth scaling, and compose a repository's preselected drafter consistently across all fitting quants instead of only the single recommended version.

author: @anerli

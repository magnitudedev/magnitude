---
"@magnitudedev/cli": patch
---

Unify `Auto` context selection across engine assessment, model loading, and the context picker to prefer the largest fully resident context window down to 64K before falling back to larger streamed context rungs (while continuing to admit tight-fit models down to 32K when no 64K+ rung fits).

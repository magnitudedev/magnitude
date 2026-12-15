---
"@magnitudedev/cli": patch
---

Fix Apple M5 Metal routed MXFP4 multi-row projections producing non-finite logits by chunking gathered up/shared rows by four and avoiding the MAXM = 8 GEMV instantiation on applegpu_g17s / msl-4.1.

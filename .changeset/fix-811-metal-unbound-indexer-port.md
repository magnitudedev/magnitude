---
"@magnitudedev/cli": patch
---

Fix Metal load failure (`native graph port 19 is unbound`) on `Q8_0` fused Lightning Indexer models (such as NemoChonk Nano MXFP4_MOE) by binding indexer query/key packing bounds in `attention_project` and respecting Metal's 31-buffer slot limit (#811)

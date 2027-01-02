---
"@magnitudedev/cli": patch
---

Speed up prompt processing on multiple GPUs by sizing sparse attention scores to visible blocks and reusing keys in the CUDA indexer.

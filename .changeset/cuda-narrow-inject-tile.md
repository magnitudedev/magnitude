---
"@magnitudedev/cli": patch
---

Split the rows of the hyper-connection inject tile over all warps on CUDA, so its four columns no longer take as long as a full block of `stream_mix_down`.

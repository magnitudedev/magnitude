---
"@magnitudedev/cli": patch
---

Skip unused decode rows in Vulkan recurrent conv/SiLU, enable LANES=8 for small-K dense GEMV, and guard MATRIX=1 in Vulkan attention decode on non-matrix GPUs.

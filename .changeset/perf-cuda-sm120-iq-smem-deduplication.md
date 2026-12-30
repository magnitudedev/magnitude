---
"@magnitudedev/cli": patch
---

Deduplicate and accurately size IQ1/IQ2/IQ3 shared-memory decode table reserves in CUDA projection kernels, improving Blackwell SM 12.0 occupancy and throughput.

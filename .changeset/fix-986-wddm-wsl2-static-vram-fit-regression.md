---
"@magnitudedev/cli": patch
---

Fix a VRAM fit regression (#986) where WSL2 CUDA GPUs were misclassified as Windows WDDM and a static `vram / 8` WDDM reserve haircut rejected 16 GB CUDA workloads that fit within physical VRAM and live DXGI headroom.

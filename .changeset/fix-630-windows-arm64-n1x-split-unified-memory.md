---
"@magnitudedev/cli": patch
---

Fix split-unified memory handling on Windows ARM64 RTX Spark N1X systems (and other split-carveout unified CUDA GPUs) so expert banks allocate from the dedicated GPU pool instead of exhausting host RAM, track live carve-out and WDDM commit headroom, and clamp `EFFECTIVE` unified memory by `--ram-max`.

---
"@magnitudedev/cli": patch
---

Fix multi-GPU streamed MoE VRAM budget parity between assessment and load planning so 2× 8 GB setups preserve exact per-rank banked overhead, match KV/head-state sizing, and report pooled multi-GPU shortages instead of falling back to single-card searches (#453).

---
"@magnitudedev/cli": patch
---

Fix a Metal shader compilation failure in `per_layer_gate_stage` (`no member named 'form' in 'projection::operands<0>'`) that prevented Gemma 4 E2B/E4B models with non-NVFP4/MXFP8 weights (such as `q4g32s@rows32`) from loading on Apple Silicon Macs (#367).

author: @thrgreenwald

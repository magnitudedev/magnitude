---
"@magnitudedev/cli": patch
---

Include sparse-indexer row-tiling chunk tags in `HeadGroupKey` so built-in MTP heads with selected reads (e.g., Qwen3.8-Flash-Next at 262K context) certify cleanly across the 128 MiB row-tile boundary.

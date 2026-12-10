---
"@magnitudedev/cli": patch
---

Fix streamed multi-GPU loading and generation on HyperConnections MoE models such as Qwen3.8 Flash Next across smaller-VRAM multi-GPU setups (e.g., 2× RTX 3060 12GB and RTX 3090 + RTX 3060) by permitting `S = 0` in `route_shared`, `routed_route_shared`, and `routed_route_streamed` for non-shared-owner ranks (#453, #483) and omitting unused HyperConnections stream-carry ports from sharded grouped prefill split graphs; and fix `run_priced` to settle pending standing/load measurements when a worker reports `PricesPending` after an un-pending preview instead of aborting with `409 prices_pending` (#412).

---
"@magnitudedev/cli": patch
---

Submit `PassLaunches::FLOOR` streamed MoE prefills directly (`direct_prefill_once = true`) on CUDA (`!graphs_update_in_flight()`), matching `pass > 1` so stepping down to the floor pass never increases mandatory `recorded_graph_bytes` VRAM or triggers prefill graph instantiation stalls.

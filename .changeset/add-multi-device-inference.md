---
"@magnitudedev/cli": patch
---

Add multi-device (multi-GPU) inference across the engine, service, CLI, and web UI (#354):
- Add cross-GPU topology link discovery, communication cost modeling, and a multi-device placement solver supporting automatic device subset selection (`AutoMesh`), tensor-parallel / expert-parallel sharded execution, data-parallel routing, and distributed streamed expert banks with sharded KV and recurrent state stores.
- Add whole-step CUDA prefill DAGs (1 graph per rank), static streamed expert parallelism, unrounded attention output and expert-ownership routed kernels, two-phase barriers, and rank-local admission.
- Expose multi-device selection, live runtime swap, and mesh placement previews through the service API, `magnitude devices` CLI subcommand, and web UI GPU picker and placement views.

author: @anerli

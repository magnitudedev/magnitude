---
"@magnitudedev/cli": patch
---

Propagate `manifest.memory_limits` through `Devices::discover_with_limits` across native/sharded load & search paths, `ShardedMeshExecutor::cached_catalog()`, and `prepared_key`; keep publishing mandatory canonical records (`Duration::ZERO` optional cutoff) when sharded tuning optional budget is exhausted so later ranks never stop `Unprepared` (#883); and remove the redundant `sharded_mesh_unsupported_output_form` wrapper alias.

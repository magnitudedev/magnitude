---
"@magnitudedev/cli": patch
---

Add multi-GPU (`ShardedMesh`, `P >= 2`) support for HyperConnections / Qwen3.8 Flash Next / GLM-5-Next architectures, accelerate whole-step decode with host-backed NGram tables, and fix multi-GPU compatibility gaps across model families (#453):

- **Multi-GPU HyperConnections, GatedDelta & QSA:** Enable `ShardedMesh` execution for `LowRankGated` and `Sinkhorn` `HyperConnections`, `HyperConnections` + `GatedDelta`, and source-0 Query-Selected Attention (QSA) with pre-collapse rank-0 MTP feature capture, while keeping `PickedPooledAttention` cleanly gated.
- **Whole-step CUDA graph timelines & decode performance:** Support dynamic `Wait`/`Signal` timeline updates inside `CompiledWholeStep` (`launch_with_timelines`) and enable parallel rank dispatch for `HyperConnections`, keeping `NGramInput` decode inside a single compiled graph (~31x lower host enqueue latency; up to 92 tok/s decode and 3,080 tok/s prefill on 2x RTX 3090 for `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0`).
- **Accurate multi-GPU cost modeling & architecture compatibility:** Exclude streamed `NGramInput` SSD tables from resident `non_routed_bpe`, account for `HyperConnections` weights and exact `GatedDelta` tensor sizes in `ModelGeometry`, unlock resident `ExpertOwned` sharding for `Ergo`, add per-layer `DenseFfn` sharding for heterogeneous MLP widths (e.g., Gemma 4 double-wide layers), pin `LiLiCorr` corrector weights to rank 0, fix `PlainRoute` + streamed `GeneralRouted` bias materialization, and expose image modality on multi-GPU VL models when `ShardedVisionRuntime` is active.

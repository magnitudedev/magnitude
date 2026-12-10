---
"@magnitudedev/cli": patch
---

Fix discrete CUDA `Records` pool leak (`Copies`/`ExpertTransport` and `DecodeReactor` reference cycles that could abort sequential streamed model reloads), allow unaligned row slicing for non-GEMM `ExpertOutputNorm` and recurrent weights on multi-GPU `ExpertOwned` loads, and enable streamed multi-GPU `GeneralRouted` execution over `LowRankGated` `HyperConnections` layers.

---
"@magnitudedev/cli": patch
---

Fix a WSL2 CUDA warm-up `SIGABRT` regression (#1034) on elastic streamed-MoE models by separating WDDM VidSch scheduling (`WddmMode::Paravirtual` / `Executor::uses_wddm_scheduler()`) from native Windows DXGI / VidMm memory accounting (`WddmMode::Native` / `Executor::is_wddm()`), disabling `decode_dma` (`DecodeReactor`) on WSL2 `/dev/dxg` while preserving non-WDDM `Fixed` VRAM reserve accounting (#986).

---
"@magnitudedev/cli": patch
---

Update `muse-glimmer-1.5-30b` in the release model catalog to ship the Magnitude Elastic (`EQ2`, `EQ3`, `EQ4`) quantization-aware distilled quants from `magnitudedev/Muse-Glimmer-1.5-30B-Magnitude`:

- Replace `magnitudedev/Muse-Glimmer-1.5-30B-GGUF` (`IQ2_XXS`, `IQ3_XXS`) and `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`INT4-Q4_K`) target variants with `gguf:eq2` (`EQ2`), `gguf:eq3` (`EQ3`), and `gguf:eq4` (`EQ4`), sharing `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` and Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` DFlash2 speculative drafter.
- Refresh `inference/catalog/models.lock.json` to pin `magnitudedev/Muse-Glimmer-1.5-30B-Magnitude` (`210099b7e775da3285f553360ec5b9f8058c2b86`) and remove the unreferenced `magnitudedev/Muse-Glimmer-1.5-30B-GGUF` pin.

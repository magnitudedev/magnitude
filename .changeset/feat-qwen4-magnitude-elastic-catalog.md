---
"@magnitudedev/cli": patch
---

Update `qwen4-35b-a3b` in the release model catalog to ship the Magnitude Elastic (`EQ1`–`EQ4`) quantization-aware distilled quants and `EQ4` DFlash2 speculative drafter from `magnitudedev/Qwen4-35B-A3B-Magnitude` alongside `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q8_K_XL` (`gguf:q8`):

- Replace `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ2_S`, `IQ3_XXS`), `magnitudedev/Qwen4-35B-A3B-GGUF` (`NVFP4`), and Unsloth `UD-Q6_K_XL` (`gguf:q6`) with `gguf:eq1` (`EQ1`), `gguf:eq2` (`EQ2`), `gguf:eq3` (`EQ3`), and `gguf:eq4` (`EQ4`), sharing `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` and `mmproj-BF16.gguf`.
- Switch `qwen4-35b-a3b` DFlash2 speculative decoding draft to `magnitudedev/Qwen4-35B-A3B-Magnitude` / `Qwen4-35B-A3B-DFlash2-EQ4.gguf`.
- Refresh `inference/catalog/models.lock.json` to pin `magnitudedev/Qwen4-35B-A3B-Magnitude` (`b4cfb3cf22711821c17ac72e336adafa63b1277a`) and remove the unreferenced Qwen4 repositories.

---
"@magnitudedev/cli": patch
---

Add the Mistral AI logo to the model catalog, strip trailing GGML unit dimensions when reading 4-D-padded `llama.cpp` GGUF headers (along with `bicubic_opencv` Pixtral `mmproj` and standalone MTP draft support), and add full `mistral5` GGUF dialect support (wide-residual logit transforms and head-major GDP row permutation) so community Mistral 5 / NemoChonk GGUFs run directly in Magnitude.

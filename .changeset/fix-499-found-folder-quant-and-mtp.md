---
"@magnitudedev/cli": patch
---

Fix found-folder split GGUF quantization labeling, `Variant of` catalog family display, and custom `qwen4exp` MTP drafter binding (#499): weigh only decoder body matrices (`blk.<n>.*`) across all weight shards when validating `general.file_type` (excluding top-level lookup tables such as `per_layer_token_embd.weight`), display the catalog family name and base group ID in `Variant of` instead of an arbitrary quant rung's `hf:` ID, and allow standalone `qwen4exp` MTP drafters that share target token tables without Unsloth's non-standard `qwen4exp.nextn_shared_target_tensors` metadata flag or that retain target `ple.*` / `vocab_size` metadata.

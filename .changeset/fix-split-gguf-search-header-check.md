---
"@magnitudedev/cli": patch
---

Fix Hugging Face search rejecting valid multi-shard split GGUF repositories (such as `oracomputing/Qwen4-35B-A3B-Ora-GGUF`) as unreadable when the first shard's shape metadata appears after `tokenizer.ggml.tokens` or fits inside the initial prefix read: avoid running `HeaderExtent::Whole` tensor-directory validation on a single split shard before full multi-shard inspection, and bump the search shape cache version (`model-file.v9`) to drop stale cached `Unreadable` results.

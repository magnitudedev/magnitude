---
"@magnitudedev/cli": patch
---

Add full Qwen4 support and register Qwen4 35B-A3B (`qwen4-35b-a3b`) in the release model catalog with calibrated NVFP4 weights, DFlash2 speculative decoding, BF16 vision projector, and Unsloth GGUF quants (Q2/Q3/Q6/Q8). Generalize dense FFN over hyper-connection streams across Metal, CUDA, Vulkan, and CPU; extend `qwen4exp` for dense variants, optional PLE n-gram tables, merged shared-input GGUF tensors, and QSA-selected MTP blocks; and add the `qwen4` tokenizer pre-type and compact `<think>` / tool role chat parsing.

author: @anerli

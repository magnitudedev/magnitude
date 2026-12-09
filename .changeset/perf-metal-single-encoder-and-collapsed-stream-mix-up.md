---
"@magnitudedev/cli": patch
---

Speed up Metal decode and prefill across Apple Silicon (up to +70% faster on M1 Ultra, beating `llama.cpp` by 1.26x on `Qwen4-35B-A3B`) by keeping one concurrent compute encoder open across `DirectBatch::group()` boundaries with in-encoder buffer barriers instead of tearing down/reopening an encoder per launch group, and by fusing Metal `stream_mix_up_collapsed` (#373).

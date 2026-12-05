---
"@magnitudedev/cli": patch
---

Fix pre-release QA issues across Vulkan, Linux worker allocation, Metal tuning, catalog downloads, and sharded local model paths:
- Run `DeadBranchElim` and `MergeReturn` before `InlineExhaustive` on Mesa RADV whenever a called helper has an early or loop return, eliminating 20+ minute SPIRV-Tools `PrettyPrint` shader compile hangs on models such as Inkling-2-Mini, Gemma 4 26B-A4B, and Qwen4-35B-A3B.
- Apply the `M_ARENA_MAX=2` glibc heap policy only to `serve`, not `inference-worker`, removing multi-core futex contention during parallel Linux shader compilation.
- Update the pinned revision for `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` in `models.lock.json` after the upstream repo rewrite so downloads no longer fail with HTTP 403.
- Fix unsigned underflow (`max(0, G - 8)`) in Metal `attention_decode_k8v4` `WIDE_BANDED` launch conditions for `G < 8` models (such as Gemma 4 E4B and Qwen3.5-4B) and reject `max(0, a - b)` at check time in `seismic-lang`.
- Resolve `InstalledModelPackage.path` to the snapshot root consistently and join relative components natively so `/api/v1/local-models` `primaryPath` no longer duplicates subdirectories on sharded Hugging Face packages.

author: @thrgreenwald

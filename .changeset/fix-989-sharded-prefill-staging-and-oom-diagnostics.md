---
"@magnitudedev/cli": patch
---

Fix multi-GPU (`P>=2`) CUDA out-of-memory during long prompts with MTP drafters by gating multi-place prompt chains when a drafter is active, switching prefill collective receive staging to `ranks - 1` buffers with automatic zero-VRAM `HostMapped` fallback and quiescent reclamation, enriching CUDA peer allocation errors with exact requested/free VRAM bytes, and surfacing byte-measured OOM refusals as `InsufficientMemory` / `ContextExceedsMemory` instead of `Overloaded`.

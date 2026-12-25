---
"@magnitudedev/cli": patch
---

Harden inference service model fit, drafter selection, and vision projector pairing:

- Validate GGUF projector compatibility (`clip.projector_type`, `clip.vision.projection_dim` vs `<arch>.embedding_length`, and model-specific flat-folder stems) before pairing `mmproj` files, preventing cross-architecture, cross-size, and text-only sibling mis-pairing (`H4`, `BUG-O4-3`).
- Recover cleanly when dense models hit `InsufficientMemory` and return `PlanError::Unstreamed` (`PreviewError::Unsupported`) on `PlanForm::Streamed`, keep mid-load recovery anchored monotonically on `ladder_root`, and prevent measured auto-drafter refreshes from re-attaching a drafter already shed for live headroom (`O8-B2`).
- Extend live memory fallback below the `32K` floor (`24K`–`4K`) with a text-only (`ProjectorSelection::Disabled`) rescue tail when `mmproj` pushes a load over budget, avoid premature `DoesNotFit` hard-refusal when tight-fit or fallback rescue exists, populate `tightFitContext` below fixed contexts, and clarify fixed-context shortfall messages (`O8-B7`, `O9-S3`, `O10`, `BUG-O4-1`).
- Discover local sibling drafters and honor explicit `other` drafter paths even for catalog and exact-catalog models, prefer smaller cached drafters (e.g. `DFlash2-EQ4` over `DFlash2-BF16`) instead of alphabetical order, avoid contaminating local fit state on `Reach::Hub` enrichment failures, and avoid charging phantom catalog `mmproj` bytes on external copies installed without a projector (`O9-S1`, `O9-S2`, `BUG-O4-4`).

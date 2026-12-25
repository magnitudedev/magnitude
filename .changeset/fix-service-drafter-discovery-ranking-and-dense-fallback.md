---
"@magnitudedev/cli": patch
---

Fix service drafter discovery, ranking, fixed-context fit messaging, and dense fallback recovery:

- Guard `record_local_fit_failed` on `reach == Reach::Local` so transient `Reach::Hub` enrichment errors never contaminate local drafter fit state.
- Remove the catalog/exact-catalog early return in drafter listing so local sibling drafters and explicit `other` drafter paths work uniformly for catalog models.
- Tiebreak cached drafters in `in_choice_order` by `size_bytes` so smaller cached drafters (e.g. `EQ4`) rank ahead of larger ones (`BF16`).
- Compute `tight_fit` context suggestions below `ContextChoice::Fixed` and clarify fixed-context `DoesNotFit` shortfall messages.
- Keep mid-load `InsufficientMemory` recovery monotonically anchored on `ladder_root` with `preview_streamed_only(...).ok()` for dense models and prevent measured auto-drafter refreshes from re-attaching a drafter already shed by live preview.

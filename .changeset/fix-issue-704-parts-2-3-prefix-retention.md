---
"@magnitudedev/cli": patch
---

Fix tight-VRAM prompt-group thrashing and prefill row over-crediting (#704 Parts 2 & 3): preserve warm `IdleClass` buffers in `open_group_capped` when multi-place upgrades do not fit reclaimable device/host room (or after a multi-place `provision_after_open` capacity step-down), and size `fitting_prefill_rows` from block-accurate `releasable_spare()` and `yielding_prefix()` rather than raw `CacheKind::Spare`.

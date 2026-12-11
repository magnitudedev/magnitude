---
"@magnitudedev/cli": patch
---

Fix misleading resource-shortage and capacity-exhaustion error messages (#504, #516):

- Separate byte-measured memory resources (`DeviceMemory`, `HostStaging`, `RequestState`) from count-measured execution resources (`Output`, `Workspace`, `StateRows`, `RecurrentBanks`, `Feature`) via `ResourceKind::measure()`, classifying non-byte execution slot exhaustions as `RequestError::Overloaded` (503 `overloaded`) instead of `InsufficientMemory` (`"2 bytes are required but 1 are available"`).
- Report cumulative load demand vs. store available memory (rather than an incremental chunk against `0 MB` remaining) when a startup allocation is refused mid-load.
- Carry the failing memory domain (`gpu_memory`, `system_memory`, `storage`) in `MemoryShortage::Blocked` across ICN/ACN/CLI/Desktop and format human-readable required/available sizes with actionable GPU VRAM guidance when another app or service is holding GPU memory.

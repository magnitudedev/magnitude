---
"@magnitudedev/cli": patch
---

Fix two decode performance bottlenecks affecting streamed-MoE and tool-enabled coding agents:
- Freeze load-time `baseline_resident` and `baseline_contended_dma` alongside `baseline_dma` in `GpuLines::bus_baseline()` and scale `DecodeDmaMode::BankOnly` in-place `contended_link` proportionally, preventing runtime block-OLS variance from flipping a suppressed CPU-site gate into a self-reinforcing positive-feedback spiral.
- Speed up tool-calling grammar decoding across all chat/XML model families with tag-aware `llguidance` slices (`[^<\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+` and `[^<\[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+`), zero-clone `O(1)` `Matcher::rollback` speculative mask preview with `Masked` reuse and unconstrained `None` fast path, cached `forced_tokens` / deduplicated per-round `proposal_selects`, and zero-allocation selection mask upload.

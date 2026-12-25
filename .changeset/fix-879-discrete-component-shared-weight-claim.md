---
"@magnitudedev/cli": patch
---

Claim optional component (`head` / `vision`) weights using their full `ClaimDemand` (`device` + `shared`) instead of flattening `device + shared` into a device-only claim, preventing a `Committed(Component)` `Claim::into_cache` panic on discrete GPUs for drafters with streamed embedding tables such as NVIDIA Nemotron-3.5-Lightning DFlash NVFP4 (#879).

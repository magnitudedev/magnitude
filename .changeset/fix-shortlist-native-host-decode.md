---
"@magnitudedev/cli": patch
---

Fix drafter loads hanging for hours on targets whose output layer has no fast host decoder (e.g. an IQ4_XS `output.weight` with DFlash2 on Vulkan) by decoding the draft shortlist through the CPU components' native row decode instead of the per-value reference interpreter.

author: @Neoryder

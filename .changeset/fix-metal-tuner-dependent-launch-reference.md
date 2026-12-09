---
"@magnitudedev/cli": patch
---

Fix Metal kernel tuner reference specialization mismatch on mixed-quant MoE models such as Inkling 2 Mini at 32K context by preserving distinct reference values on dependent launch parameters in `OnDevice::with_defaults_at` (#417).
